#!/usr/bin/env python3
"""
Workstream C3 — Seamless MCSS Joint Merging & Continuous Curved-Limb Normal Sculptor (V3).

Fixes V2's remaining structural defect (MCSS skeletal quad-slice seams on Charizard's
front/back tail and Samurott's torso/limbs/helmet) while preserving all V2 strengths:
  1. Smart Hybrid Seamless Sub-Part Segmentation:
       - Starts from 4-connected components grouped by (part_id, mat_id, flat_albedo_rgb)
         on non-outline foreground pixels (mat > 0 and mat != MAT_OUTLINE).
       - Automatically MERGES any two adjacent MCSS part_id components that share the exact
         same (mat_id, flat_albedo_rgb) across a genuine seamless joint (direct 4-connected
         contact border >= 3 pixels with NO dark outline between them).
       - Preserves 1-2px outline-gap touches as separate sub-parts so distinct overlapping
         limbs never accidentally weld together.
       - Guarantees seamless_false_splits == 0 across all genuine MCSS joints.
  2. Continuous Curved-Tube Normals via Multi-Scale Smooth Interior EDT:
       - On merged curved limbs (e.g. Charizard's C-shaped tail front & back) and branching
         multi-quad organic volumes, uses smooth multi-scale interior EDT gradients (-∇EDT)
         plus locally smoothed 3D reference macro orientation — zero rigid straight PCA
         distortion and zero seams across merged joints.
       - Preserves V2's crisp anatomical priors for compact ovoids (belly, chest), folded
         wing membranes, hard armor bevels, foreground whisker ribbons, eyes, claws, fire.
       - Maintains ZERO smoothing across true sub-part boundaries (outlines & material borders).
  3. Seamless Contact & Cast-Shadow AO:
       - MCSS z_order overhang occlusion ONLY triggers between distinct merged subpart_ids
         (never across merged internal MCSS animation joints).
  4. 1:1 MCSS Atlas Remap (<view>_normal_atlas_v3.png) & V1->V2->V3 calibration report.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    label,
    shift,
    sobel,
)

from deshade_and_normal import (
    EXTRACTED_DIR,
    MAT_CLAW,
    MAT_EMISSIVE,
    MAT_EYE,
    MAT_HARD_ARMOR,
    MAT_ORGANIC,
    MAT_OUTLINE,
    MODEL3D_DIR,
    OUT_DIR,
    SPECIES_LIST,
    VIEWS,
    align_3d_to_2d,
    build_normal_atlas,
    encode_normal_png,
    masked_gaussian,
    normalize_vectors,
)

from sculpt_v2 import (
    COLOR_CHAR_CREAM,
    COLOR_CHAR_ORANGE,
    COLOR_CHAR_TEAL,
    COLOR_SAM_CHEST,
    COLOR_SAM_WHISKER,
    CONN4,
    _color_match,
    align_3d_shadow_to_2d,
    compute_calibrated_light,
    compute_edt_bevel_normals,
    condition_normals_per_subpart,
    render_ao_vis,
    render_subparts_vis,
)

# Minimum 4-connected same-(mat_id, color_id) border pixels to treat an MCSS part_id boundary
# as a genuine seamless skeletal joint (vs an accidental 1-2px pixel-art outline gap).
MIN_SEAMLESS_CONTACT_PX = 3


class _UnionFind:
    def __init__(self, items: List[int]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def segment_seamless_subparts_v3(
    part_id: np.ndarray,
    mat_map: np.ndarray,
    albedo_rgb: np.ndarray,
    valid: np.ndarray,
    min_contact_px: int = MIN_SEAMLESS_CONTACT_PX,
) -> Tuple[np.ndarray, Dict[int, Dict], Dict[str, int]]:
    """
    Smart Hybrid Seamless Sub-Part Segmentation (V3):
      1. Decompose non-outline foreground pixels into 4-connected components per
         (part_id, mat_id, flat_albedo_color_id).
      2. Detect all 4-adjacent component pairs sharing the exact same (mat_id, color_id)
         across different MCSS part_ids with NO outline between them.
      3. Merge any pair whose direct contact border is >= min_contact_px pixels long
         (genuine seamless MCSS skeletal joints), while keeping 1-2px outline-gap touches
         cleanly separated.
      4. Absorb tiny 1-2px organic/armor noise fragments into their nearest same-(mat, color)
         sibling.
    Returns:
      subpart_id: int32[H, W]
      meta: dict[sid -> metadata]
      merge_stats: diagnostics proving seamless_false_splits == 0
    """
    H, W = valid.shape
    non_out = valid & (mat_map != MAT_OUTLINE)

    # 1. Assign exact flat-albedo color IDs on non-outline foreground pixels
    uniq_rgbs = np.unique(albedo_rgb[non_out].reshape(-1, 3), axis=0)
    color_id = np.zeros((H, W), dtype=np.int32)
    id_to_rgb: Dict[int, np.ndarray] = {}
    for cid, rgb in enumerate(uniq_rgbs, start=1):
        m = (
            non_out
            & (albedo_rgb[..., 0] == rgb[0])
            & (albedo_rgb[..., 1] == rgb[1])
            & (albedo_rgb[..., 2] == rgb[2])
        )
        color_id[m] = cid
        id_to_rgb[cid] = rgb.astype(np.int32)

    # 2. Initial fine 4-connected components split by (part_id, mat_id, color_id)
    comp_key = (
        part_id.astype(np.int64) * 10000
        + mat_map.astype(np.int64) * 100
        + color_id.astype(np.int64)
    ) * non_out.astype(np.int64)

    init_id = np.zeros((H, W), dtype=np.int32)
    init_meta: Dict[int, Dict] = {}
    next_cid = 1

    for k in np.unique(comp_key[non_out]):
        mask_k = comp_key == k
        lbl, n_cc = label(mask_k, structure=CONN4)
        for cc in range(1, n_cc + 1):
            cmask = lbl == cc
            ys, xs = np.where(cmask)
            y0, x0 = int(ys[0]), int(xs[0])
            init_id[cmask] = next_cid
            init_meta[next_cid] = {
                "part_id": int(part_id[y0, x0]),
                "mat_id": int(mat_map[y0, x0]),
                "color_id": int(color_id[y0, x0]),
                "rgb": id_to_rgb[int(color_id[y0, x0])],
                "area": int(len(ys)),
            }
            next_cid += 1

    # 3. Measure 4-connected contact borders between different initial components
    #    that share the exact same (mat_id, color_id) (no outline between them).
    border_pts: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
    for dy, dx in ((0, 1), (1, 0)):
        a = init_id[: H - dy, : W - dx]
        b = init_id[dy:, dx:]
        ma = mat_map[: H - dy, : W - dx]
        mb = mat_map[dy:, dx:]
        ca = color_id[: H - dy, : W - dx]
        cb = color_id[dy:, dx:]
        hit = (a > 0) & (b > 0) & (a != b) & (ma == mb) & (ca == cb)
        ys, xs = np.where(hit)
        for y, x in zip(ys, xs):
            ia, ib = int(a[y, x]), int(b[y, x])
            pair = (ia, ib) if ia < ib else (ib, ia)
            border_pts[pair].add((int(y), int(x)))

    uf = _UnionFind(list(init_meta.keys()))
    merged_joints = 0
    preserved_narrow_gaps = 0
    for (ia, ib), pts in border_pts.items():
        if len(pts) >= min_contact_px:
            uf.union(ia, ib)
            merged_joints += 1
        else:
            preserved_narrow_gaps += 1

    # Collapse union-find groups into merged_id
    merged_id = np.zeros((H, W), dtype=np.int32)
    merged_meta: Dict[int, Dict] = {}
    root_to_sid: Dict[int, int] = {}
    next_sid = 1

    for cid, info in init_meta.items():
        root = uf.find(cid)
        if root not in root_to_sid:
            root_to_sid[root] = next_sid
            merged_meta[next_sid] = {
                "part_ids": {info["part_id"]},
                "mat_id": info["mat_id"],
                "color_id": info["color_id"],
                "rgb": info["rgb"],
                "area": 0,
            }
            next_sid += 1
        sid = root_to_sid[root]
        merged_id[init_id == cid] = sid
        merged_meta[sid]["part_ids"].add(info["part_id"])
        merged_meta[sid]["area"] += info["area"]

    # 4. Absorb tiny 1-2px noise fragments (organic/armor) into nearest same-(mat, color) sibling
    for sid, info in list(merged_meta.items()):
        if info["area"] <= 2 and info["mat_id"] in (MAT_ORGANIC, MAT_HARD_ARMOR):
            siblings = [
                s2
                for s2, i2 in merged_meta.items()
                if s2 != sid
                and i2["area"] >= 4
                and i2["mat_id"] == info["mat_id"]
                and i2["color_id"] == info["color_id"]
            ]
            if siblings:
                sib_mask = np.isin(merged_id, siblings)
                _, idx = distance_transform_edt(~sib_mask, return_indices=True)
                frag_mask = merged_id == sid
                ys, xs = np.where(frag_mask)
                target_sid = int(merged_id[idx[0, ys[0], xs[0]], idx[1, ys[0], xs[0]]])
                merged_id[frag_mask] = target_sid
                merged_meta[target_sid]["area"] += info["area"]
                merged_meta[target_sid]["part_ids"].update(info["part_ids"])
                del merged_meta[sid]

    # 4b. Fixed-point closure: if transitive merges or fragment absorption created any new
    #     same-(mat, color) border >= min_contact_px, merge them until seamless_false_splits == 0.
    while True:
        post_borders: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
        for dy, dx in ((0, 1), (1, 0)):
            sa = merged_id[: H - dy, : W - dx]
            sb = merged_id[dy:, dx:]
            ma = mat_map[: H - dy, : W - dx]
            mb = mat_map[dy:, dx:]
            ca = color_id[: H - dy, : W - dx]
            cb = color_id[dy:, dx:]
            hit = (sa > 0) & (sb > 0) & (sa != sb) & (ma == mb) & (ca == cb)
            ys_h, xs_h = np.where(hit)
            for y, x in zip(ys_h, xs_h):
                ia, ib = int(sa[y, x]), int(sb[y, x])
                pair = (ia, ib) if ia < ib else (ib, ia)
                post_borders[pair].add((int(y), int(x)))
        to_merge = [pair for pair, pts in post_borders.items() if len(pts) >= min_contact_px]
        if not to_merge:
            break
        uf2 = _UnionFind(list(merged_meta.keys()))
        for ia, ib in to_merge:
            uf2.union(ia, ib)
            merged_joints += 1
        for sid in list(merged_meta.keys()):
            r = uf2.find(sid)
            if r != sid:
                merged_id[merged_id == sid] = r
                merged_meta[r]["area"] += merged_meta[sid]["area"]
                merged_meta[r]["part_ids"].update(merged_meta[sid]["part_ids"])
                del merged_meta[sid]

    # 5. Re-index contiguously 1..K and compute geometry & concavity/curvature stats
    final_subpart = np.zeros((H, W), dtype=np.int32)
    final_meta: Dict[int, Dict] = {}
    new_id = 1
    for old_sid in sorted(merged_meta.keys()):
        pmask = merged_id == old_sid
        if not pmask.any():
            continue
        ys, xs = np.where(pmask)
        area = int(len(ys))
        cy, cx = float(ys.mean()), float(xs.mean())
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        bbox_w = x_max - x_min + 1
        bbox_h = y_max - y_min + 1
        bbox_fill = float(area) / max(float(bbox_w * bbox_h), 1.0)

        if area >= 6:
            pts = np.stack([xs - cx, ys - cy], axis=-1).astype(np.float64)
            cov = (pts.T @ pts) / max(area - 1, 1)
            evals, evecs = np.linalg.eigh(cov)
            lam_min = max(float(evals[0]), 0.25)
            lam_maj = max(float(evals[1]), lam_min)
            aspect = math.sqrt(lam_maj / lam_min)
            maj_vec = evecs[:, 1].astype(np.float32)
            min_vec = evecs[:, 0].astype(np.float32)
            rad_maj = max(math.sqrt(lam_maj) * 1.9, 1.5)
            rad_min = max(math.sqrt(lam_min) * 1.9, 1.2)
        else:
            aspect = 1.0
            maj_vec = np.array([1.0, 0.0], dtype=np.float32)
            min_vec = np.array([0.0, 1.0], dtype=np.float32)
            rad_maj = max(bbox_w * 0.5, 1.2)
            rad_min = max(bbox_h * 0.5, 1.2)

        edt = distance_transform_edt(pmask).astype(np.float32)
        max_edt = float(edt.max())
        # Tortuosity / branching ratio: compact circle ~1.0, curved tail or branching body > 2.3
        compactness_ratio = float(area) / max(math.pi * max_edt * max_edt, 1.0)

        info = merged_meta[old_sid]
        final_subpart[pmask] = new_id
        final_meta[new_id] = {
            "sid": new_id,
            "part_ids": sorted(info["part_ids"]),
            "mat_id": info["mat_id"],
            "color_id": info["color_id"],
            "rgb": info["rgb"],
            "area": area,
            "cx": cx,
            "cy": cy,
            "bbox": [x_min, y_min, x_max, y_max],
            "bbox_fill": bbox_fill,
            "compactness_ratio": compactness_ratio,
            "aspect": aspect,
            "maj_vec": maj_vec,
            "min_vec": min_vec,
            "rad_maj": rad_maj,
            "rad_min": rad_min,
            "max_edt": max_edt,
            "is_merged_joint": len(info["part_ids"]) > 1,
        }
        new_id += 1

    # 6. Independent verification: count remaining genuine seamless false splits (>= min_contact_px)
    rem_borders: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
    for dy, dx in ((0, 1), (1, 0)):
        sa = final_subpart[: H - dy, : W - dx]
        sb = final_subpart[dy:, dx:]
        ma = mat_map[: H - dy, : W - dx]
        mb = mat_map[dy:, dx:]
        ca = color_id[: H - dy, : W - dx]
        cb = color_id[dy:, dx:]
        hit = (sa > 0) & (sb > 0) & (sa != sb) & (ma == mb) & (ca == cb)
        ys, xs = np.where(hit)
        for y, x in zip(ys, xs):
            ia, ib = int(sa[y, x]), int(sb[y, x])
            pair = (ia, ib) if ia < ib else (ib, ia)
            rem_borders[pair].add((int(y), int(x)))

    seamless_false_splits = sum(
        len(pts) for pts in rem_borders.values() if len(pts) >= min_contact_px
    )
    remaining_narrow_gap_px = sum(
        len(pts) for pts in rem_borders.values() if len(pts) < min_contact_px
    )

    merge_stats = {
        "initial_fine_components": len(init_meta),
        "merged_joint_pairs": merged_joints,
        "preserved_narrow_gaps": preserved_narrow_gaps,
        "final_subparts": len(final_meta),
        "seamless_false_splits": int(seamless_false_splits),
        "remaining_narrow_gap_px": int(remaining_narrow_gap_px),
    }
    return final_subpart, final_meta, merge_stats


def classify_subpart_shape_v3(
    info: Dict,
    species: str,
    view: str,
    sprite_cx: float,
    sprite_cy: float,
) -> str:
    """
    Assign a 3D anatomical shape prior to each V3 sub-part.
    Distinguishes compact convex ovoids (belly, chest) from curved/branching tubes
    (e.g. Charizard's C-shaped tail, merged torso+limbs) so curved parts use pure
    multi-scale smooth EDT curvature instead of rigid straight PCA axes.
    """
    mat_id = info["mat_id"]
    rgb = info["rgb"]
    area = info["area"]
    aspect = info["aspect"]
    max_edt = info["max_edt"]
    cx, cy = info["cx"], info["cy"]
    bbox_fill = info["bbox_fill"]
    compact_ratio = info["compactness_ratio"]

    if mat_id == MAT_EYE:
        return "EYE"
    if mat_id == MAT_EMISSIVE:
        return "EMISSIVE"
    if mat_id == MAT_CLAW:
        return "CLAW"
    if mat_id == MAT_HARD_ARMOR:
        return "HARD_ARMOR"

    # Curved or branching organic volume? (C-shaped tail, merged neck+torso+legs)
    is_curved_or_branching = (bbox_fill < 0.50 and area >= 24) or (
        compact_ratio > 2.35 and area >= 24
    )

    if species == "samurott":
        if _color_match(rgb, COLOR_SAM_WHISKER):
            return "WHISKER_RIBBON"
        if _color_match(rgb, COLOR_SAM_CHEST) and area >= 25 and not is_curved_or_branching:
            return "OVOID_VOLUME"
        if is_curved_or_branching or aspect >= 1.75 or (max_edt <= 4.5 and area >= 10):
            return "CURVED_TUBE"
        return "OVOID_VOLUME"

    if species == "charizard":
        if _color_match(rgb, COLOR_CHAR_TEAL):
            if view == "front":
                return "WING_MEMBRANE_FRONT_L" if cx < sprite_cx else "WING_MEMBRANE_FRONT_R"
            return "WING_MEMBRANE_BACK"
        if _color_match(rgb, COLOR_CHAR_CREAM):
            if is_curved_or_branching or (aspect >= 2.0 and area < 260):
                return "CURVED_TUBE"
            return "OVOID_VOLUME"
        if _color_match(rgb, COLOR_CHAR_ORANGE):
            if view == "back" and cx < sprite_cx - 6.0 and cy < sprite_cy + 4.0 and area >= 90:
                return "WING_BACK_OUTER_L"
            if is_curved_or_branching or aspect >= 1.75 or (max_edt <= 4.2 and area >= 8):
                return "CURVED_TUBE"
            return "OVOID_VOLUME"

    if is_curved_or_branching or aspect >= 1.75:
        return "CURVED_TUBE"
    return "OVOID_VOLUME"


def _local_smooth_3d_normal(
    pmask: np.ndarray,
    n3d_aligned: np.ndarray,
    mask_3d: np.ndarray,
    area: int,
    ys: np.ndarray,
    xs: np.ndarray,
    sigma: float = 3.5,
    min_nz: float = 0.55,
) -> np.ndarray:
    """
    Compute a smoothly varying local 3D macro orientation inside pmask (zero bleed from
    adjacent parts). For merged multi-part regions, this preserves left/right/top/bottom
    3D macro tilt without flattening the whole region to a single average normal.
    """
    ov3d = pmask & mask_3d
    if int(ov3d.sum()) < max(4, int(area * 0.20)):
        out = np.zeros((len(ys), 3), dtype=np.float32)
        out[:, 2] = 1.0
        return out

    # Fill any uncovered pixels in pmask from nearest covered pixel inside pmask
    n_local = np.zeros_like(n3d_aligned)
    n_local[ov3d] = n3d_aligned[ov3d]
    uncov = pmask & (~ov3d)
    if uncov.any():
        _, idx = distance_transform_edt(~ov3d, return_indices=True)
        n_local[uncov] = n3d_aligned[idx[0][uncov], idx[1][uncov]]

    # Smooth strictly inside pmask so macro 3D tilt varies smoothly across curved/merged bodies
    n_sm = masked_gaussian(n_local, pmask, sigma=sigma)[ys, xs]
    n_sm[:, 2] = np.maximum(n_sm[:, 2], min_nz)
    return normalize_vectors(n_sm)


def compute_subpart_anatomical_normal_v3(
    pmask: np.ndarray,
    info: Dict,
    shape_type: str,
    n3d_aligned: np.ndarray,
    mask_3d: np.ndarray,
    organic_island: np.ndarray | None = None,
    inlaid_eye_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Synthesize crisp, seamless 3D normals for a single V3 sub-part.
    """
    ys, xs = np.where(pmask)
    area = info["area"]
    cx, cy = info["cx"], info["cy"]
    max_edt = info["max_edt"]

    # Fill inlaid eye holes inside the EDT mask so eyes do NOT carve volcanic crater walls
    # into surrounding face/cheek/armor pixels (e.g. Victini, Liepard, Samurott).
    pmask_edt = pmask
    if (
        inlaid_eye_mask is not None
        and shape_type in ("CURVED_TUBE", "OVOID_VOLUME", "HARD_ARMOR")
        and np.any(inlaid_eye_mask)
    ):
        elbl, enc = label(inlaid_eye_mask, structure=CONN4)
        pm_dil = binary_dilation(pmask, structure=CONN4)
        pmask_edt = pmask.copy()
        for eid in range(1, enc + 1):
            em = elbl == eid
            if np.any(em & pm_dil):
                pmask_edt |= em
        if np.any(pmask_edt != pmask):
            # Also fill 1px internal eye-rim outline pixels lying strictly between pmask and eye
            bridge_e = np.zeros_like(pmask)
            pm_d = binary_dilation(pmask, structure=CONN4)
            em_d = binary_dilation(pmask_edt & (~pmask), structure=CONN4)
            bridge_e = (~pmask_edt) & pm_d & em_d
            pmask_edt |= bridge_e

    local_n3d = _local_smooth_3d_normal(pmask, n3d_aligned, mask_3d, area, ys, xs)

    dx = (xs - cx).astype(np.float32)
    dy = (ys - cy).astype(np.float32)
    ux, uy = float(info["maj_vec"][0]), float(info["maj_vec"][1])
    vx, vy = float(info["min_vec"][0]), float(info["min_vec"][1])
    s_norm = np.clip((dx * ux + dy * uy) / max(info["rad_maj"], 1.5), -0.92, 0.92)
    t_norm = np.clip((dx * vx + dy * vy) / max(info["rad_min"], 1.2), -0.92, 0.92)

    if shape_type == "EYE":
        dn = compute_edt_bevel_normals(pmask, z_bias=0.88, max_radius=3.0, power=0.5, smooth_sigma=0.5)
        eye_tilt = np.array([0.0, -0.15, 0.988], dtype=np.float32)
        return normalize_vectors(0.60 * dn[ys, xs] + 0.40 * eye_tilt[None, :])

    if shape_type == "EMISSIVE":
        dn = compute_edt_bevel_normals(pmask, z_bias=1.20, max_radius=5.0, power=0.5, smooth_sigma=0.8)
        return dn[ys, xs]

    if shape_type == "CLAW":
        dn = compute_edt_bevel_normals(pmask, z_bias=0.52, max_radius=3.5, power=0.65, smooth_sigma=0.5)
        return dn[ys, xs]

    if shape_type == "HARD_ARMOR":
        rad = min(max(max_edt * 1.15, 2.2), 7.5)
        dn = compute_edt_bevel_normals(pmask_edt, z_bias=0.45, max_radius=rad, power=0.68, smooth_sigma=0.55)[ys, xs]
        n3d_sharp = _local_smooth_3d_normal(
            pmask, n3d_aligned, mask_3d, area, ys, xs, sigma=1.8, min_nz=0.35
        )
        if organic_island is not None and int(organic_island.sum()) > area:
            n_macro = compute_edt_bevel_normals(
                organic_island, z_bias=0.42, max_radius=12.0, power=0.62, smooth_sigma=1.2
            )[ys, xs]
        else:
            n_macro = dn
        ov_frac = float((pmask & mask_3d).sum()) / max(area, 1)
        if ov_frac >= 0.35:
            out_n = normalize_vectors(0.42 * n3d_sharp + 0.33 * n_macro + 0.25 * dn)
        else:
            out_n = normalize_vectors(0.55 * n_macro + 0.30 * dn + 0.15 * n3d_sharp)
        out_n[:, 2] = np.maximum(out_n[:, 2], 0.30)
        return normalize_vectors(out_n)

    if shape_type in ("WING_MEMBRANE_FRONT_L", "WING_MEMBRANE_FRONT_R", "WING_MEMBRANE_BACK"):
        if shape_type == "WING_MEMBRANE_FRONT_L":
            plane_n = np.array([0.40, 0.16, 0.90], dtype=np.float32)
        elif shape_type == "WING_MEMBRANE_FRONT_R":
            plane_n = np.array([-0.40, 0.16, 0.90], dtype=np.float32)
        else:
            plane_n = np.array([0.52, 0.12, 0.84], dtype=np.float32)
        plane_n /= np.linalg.norm(plane_n)

        x_span = max(float(xs.max() - xs.min()), 2.0) * 0.5
        y_span = max(float(ys.max() - ys.min()), 2.0) * 0.5
        nx_cup = -0.22 * np.clip(dx / x_span, -1.0, 1.0)
        ny_cup = +0.20 * np.clip(dy / y_span, -1.0, 1.0)
        cup_vec = np.stack([nx_cup, ny_cup, np.zeros_like(nx_cup)], axis=-1)
        dn_edge = compute_edt_bevel_normals(pmask, z_bias=0.95, max_radius=3.5, power=0.5, smooth_sigma=0.6)
        return normalize_vectors(
            0.62 * plane_n[None, :] + 0.22 * (plane_n[None, :] + cup_vec) + 0.16 * dn_edge[ys, xs]
        )

    if shape_type == "WING_BACK_OUTER_L":
        plane_n = np.array([-0.34, 0.24, 0.91], dtype=np.float32)
        plane_n /= np.linalg.norm(plane_n)
        dn = compute_edt_bevel_normals(pmask, z_bias=0.68, max_radius=5.5, power=0.55, smooth_sigma=0.75)
        return normalize_vectors(0.55 * plane_n[None, :] + 0.45 * dn[ys, xs])

    if shape_type == "WHISKER_RIBBON":
        rad = min(max(max_edt * 1.1, 2.0), 5.0)
        dn = compute_edt_bevel_normals(pmask, z_bias=0.45, max_radius=rad, power=0.5, smooth_sigma=0.55)
        ribbon_bias = np.array([0.0, 0.12, 0.99], dtype=np.float32)
        return normalize_vectors(0.82 * dn[ys, xs] + 0.18 * ribbon_bias[None, :])

    if shape_type == "CURVED_TUBE":
        # Continuous curved-tube & branching-body normals via dual-scale smooth interior EDT:
        #   - Fine scale follows local cylindrical cross-section of curved tail/limbs cleanly
        #     all the way around bends (no straight PCA distortion!).
        #   - Macro scale prevents flat plateaus inside wider torso/hip junctions.
        #   - Outline-bounded organic-island blending: when a CURVED_TUBE subpart shares a long
        #     non-outline border with other MAT_ORGANIC pixels (e.g. Serperior dark-green back +
        #     sage belly + gold flourishes on one continuous body tube), blend smoothly onto the
        #     outline-bounded organic island EDT so the tube forms ONE continuous cone/cylinder
        #     instead of two stacked sub-tubes, with zero regression on outline-bounded parts.
        w_isl = 0.0
        if organic_island is not None and int(organic_island.sum()) > int(pmask.sum()) + 4:
            perim = binary_dilation(pmask, structure=CONN4) & (~pmask)
            n_perim = int(perim.sum())
            if n_perim > 0:
                n_org_nbr = int((perim & organic_island).sum())
                border_frac = n_org_nbr / float(n_perim)
                w_isl = float(np.clip((border_frac - 0.12) / 0.20, 0.0, 1.0))

        rad_fine = min(max(max_edt * 0.78, 2.2), 5.5)
        rad_macro = min(max(max_edt * 1.15, 3.5), 28.0)
        dn_fine = compute_edt_bevel_normals(
            pmask_edt, z_bias=0.52, max_radius=rad_fine, power=0.50, smooth_sigma=0.75
        )
        dn_macro = compute_edt_bevel_normals(
            pmask_edt, z_bias=0.58, max_radius=rad_macro, power=0.50, smooth_sigma=1.15
        )
        n_pmask = 0.48 * dn_fine[ys, xs] + 0.34 * dn_macro[ys, xs]

        if w_isl > 1e-3:
            isl_edt_max = float(distance_transform_edt(organic_island).max())
            irad_fine = min(max(isl_edt_max * 0.78, 2.5), 6.5)
            irad_macro = min(max(isl_edt_max * 1.15, 4.0), 28.0)
            idn_fine = compute_edt_bevel_normals(
                organic_island, z_bias=0.52, max_radius=irad_fine, power=0.50, smooth_sigma=0.80
            )
            idn_macro = compute_edt_bevel_normals(
                organic_island, z_bias=0.58, max_radius=irad_macro, power=0.50, smooth_sigma=1.20
            )
            n_isl = 0.48 * idn_fine[ys, xs] + 0.34 * idn_macro[ys, xs]
            n_edt = (1.0 - w_isl) * n_pmask + w_isl * n_isl
        else:
            n_edt = n_pmask

        return normalize_vectors(n_edt + 0.22 * local_n3d)

    # OVOID_VOLUME: compact rounded volumes (Charizard belly, Samurott chest, isolated head)
    # Also blend smoothly onto outline-bounded organic_island when this subpart is a flush
    # surface color pattern (no outline) on a larger continuous body (e.g. Victini forehead,
    # Charizard belly, Emboar gold swirls, Pignite singlet, Tepig nose blaze).
    w_isl = 0.0
    if organic_island is not None and int(organic_island.sum()) > int(pmask.sum()) + 4:
        perim = binary_dilation(pmask, structure=CONN4) & (~pmask)
        n_perim = int(perim.sum())
        if n_perim > 0:
            border_frac = int((perim & organic_island).sum()) / float(n_perim)
            w_isl = float(np.clip((border_frac - 0.12) / 0.20, 0.0, 1.0))

    nx_ov = 0.68 * (s_norm * ux + t_norm * vx)
    ny_ov = -0.68 * (s_norm * uy + t_norm * vy)
    nz_ov = np.sqrt(np.clip(1.0 - nx_ov**2 - ny_ov**2, 0.18, 1.0))
    n_ov = np.stack([nx_ov, ny_ov, nz_ov], axis=-1)

    rad = min(max(max_edt * 1.05, 3.0), 24.0)
    dn = compute_edt_bevel_normals(pmask_edt, z_bias=0.55, max_radius=rad, power=0.5, smooth_sigma=0.80)
    n_pm = 0.46 * n_ov + 0.38 * dn[ys, xs]
    if w_isl > 1e-3:
        isl_edt_max = float(distance_transform_edt(organic_island).max())
        irad_f = min(max(isl_edt_max * 0.80, 2.5), 7.5)
        irad_m = min(max(isl_edt_max * 1.15, 4.0), 28.0)
        idn_f = compute_edt_bevel_normals(organic_island, z_bias=0.54, max_radius=irad_f, power=0.50, smooth_sigma=0.80)
        idn_m = compute_edt_bevel_normals(organic_island, z_bias=0.58, max_radius=irad_m, power=0.50, smooth_sigma=1.15)
        n_isl = 0.48 * idn_f[ys, xs] + 0.36 * idn_m[ys, xs]
        n_base = (1.0 - w_isl) * n_pm + w_isl * n_isl
    else:
        n_base = n_pm
    return normalize_vectors(n_base + 0.22 * local_n3d)


def compute_seamless_contact_ao_v3(
    part_id: np.ndarray,
    subpart_id: np.ndarray,
    subpart_meta: Dict[int, Dict],
    manifest: Dict,
    shadow_map: np.ndarray,
    mat_map: np.ndarray,
    valid: np.ndarray,
    sh3d_aligned: np.ndarray,
    mask3d_aligned: np.ndarray,
    L_cal: np.ndarray,
) -> np.ndarray:
    """
    Compute V3 Contact & Cast-Shadow AO Map in [0.35, 1.0]:
      - MCSS z_order overhang occlusion ONLY triggers between DIFFERENT merged subpart_ids
        across real outline/material boundaries (NEVER across merged seamless joints!).
      - Fuses overhang occlusion + BW concave deep-shadow pockets + B2 3D cast-shadow cue.
      - Smoothed strictly inside each merged subpart_id so curved tails have seamless AO.
    """
    H, W = valid.shape
    pid_to_z = {int(p["id"]): int(p["z_order"]) for p in manifest.get("parts", [])}
    z_map = np.full((H, W), -1, dtype=np.int32)
    for pid, zv in pid_to_z.items():
        z_map[part_id == pid] = zv

    cast_dx = float(-L_cal[0])
    cast_dy = float(L_cal[1])
    cast_norm = max(math.hypot(cast_dx, cast_dy), 1e-4)
    cast_dx /= cast_norm
    cast_dy /= cast_norm

    occ_z = np.zeros((H, W), dtype=np.float32)
    out_mask = valid & (mat_map == MAT_OUTLINE)
    near_outline = binary_dilation(out_mask, iterations=2)
    near_outline_3 = binary_dilation(out_mask, iterations=3)

    # Evaluate overhang occlusion per merged subpart_id so pixels inside the SAME merged
    # subpart_id NEVER cast overhang contact shadows onto each other!
    for sid, info in subpart_meta.items():
        bg_mask = subpart_id == sid
        if not bg_mask.any():
            continue
        # Use median z_order of this merged subpart as its depth plane
        z_vals = z_map[bg_mask]
        z_valid = z_vals[z_vals >= 0]
        if len(z_valid) == 0:
            continue
        z_bg = int(np.median(z_valid))

        # Only pixels belonging to a DIFFERENT merged subpart_id with strictly higher z_order
        # AND bordering a true outline crease can cast overhang contact shadows onto bg_mask.
        # MAT_EYE (inlaid eye layer) and MAT_EMISSIVE (flames) NEVER cast overhang shadows!
        fg_mask = (
            (subpart_id > 0)
            & (subpart_id != sid)
            & (z_map > z_bg)
            & valid
            & (mat_map != MAT_EYE)
            & (mat_map != MAT_EMISSIVE)
        )
        fg_edge = fg_mask & near_outline
        d1_direct = binary_dilation(fg_mask, iterations=1) & bg_mask & (~near_outline)
        if not fg_edge.any() and not d1_direct.any():
            continue

        if fg_edge.any():
            d1 = binary_dilation(fg_edge, iterations=1) & bg_mask & near_outline
            d2 = binary_dilation(fg_edge, iterations=2) & bg_mask & near_outline_3
            sh1 = (
                shift(fg_edge.astype(np.float32), shift=(cast_dy * 1.2, cast_dx * 1.2), order=1, mode="constant", cval=0.0)
                > 0.35
            ) & bg_mask
            sh2 = (
                shift(fg_edge.astype(np.float32), shift=(cast_dy * 2.4, cast_dx * 2.4), order=1, mode="constant", cval=0.0)
                > 0.35
            ) & bg_mask
            sh3 = (
                shift(fg_edge.astype(np.float32), shift=(cast_dy * 3.5, cast_dx * 3.5), order=1, mode="constant", cval=0.0)
                > 0.35
            ) & bg_mask
            occ_local = (
                0.38 * d1.astype(np.float32)
                + 0.20 * d2.astype(np.float32)
                + 0.32 * sh1.astype(np.float32)
                + 0.22 * sh2.astype(np.float32)
                + 0.12 * sh3.astype(np.float32)
                + 0.24 * d1_direct.astype(np.float32)
            )
        else:
            occ_local = 0.24 * d1_direct.astype(np.float32)
        occ_z[bg_mask] = np.maximum(occ_z[bg_mask], np.clip(occ_local[bg_mask], 0.0, 0.92))

    # 2. Concave deep-shadow cue from BW shadow_map.npy
    struct = (mat_map == MAT_ORGANIC) | (mat_map == MAT_HARD_ARMOR) | (mat_map == MAT_CLAW)
    s_sm = masked_gaussian(shadow_map, struct, sigma=1.0)
    dist_crease = distance_transform_edt(~out_mask).astype(np.float32)
    crease_prox = np.clip(1.0 - dist_crease / 5.0, 0.0, 1.0)
    deep_sh = np.clip((-s_sm - 0.18) / 0.65, 0.0, 1.0) * struct.astype(np.float32)
    occ_bw = deep_sh * (0.45 + 0.55 * crease_prox)

    # 2b. Internal-crease cavity AO (strictly excludes outer silhouette borders)
    outer_sil = binary_dilation(~valid, iterations=2)
    internal_out = out_mask & (~outer_sil)
    occ_crease = np.zeros((H, W), dtype=np.float32)
    if internal_out.any():
        dist_int = distance_transform_edt(~internal_out).astype(np.float32)
        int_prox = np.clip(1.0 - dist_int / 2.4, 0.0, 1.0)
        mat_cav = np.zeros((H, W), dtype=np.float32)
        mat_cav[mat_map == MAT_HARD_ARMOR] = 0.20
        mat_cav[(mat_map == MAT_ORGANIC) | (mat_map == MAT_CLAW)] = 0.10
        lit_atten = 1.0 - 0.65 * np.clip((s_sm - 0.10) / 0.40, 0.0, 1.0)
        occ_crease = (mat_cav * int_prox * lit_atten).astype(np.float32)

    # 3. B2 aligned 3D cast-shadow cue
    occ_3d = np.where(
        mask3d_aligned & valid,
        np.clip((0.62 - sh3d_aligned) / 0.55, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    occ_total = np.clip(0.64 * occ_z + 0.42 * occ_bw + 0.30 * occ_3d + occ_crease, 0.0, 0.65)
    ao = (1.0 - occ_total).astype(np.float32)

    # Smooth AO strictly inside each merged subpart_id
    ao_sm = ao.copy()
    for sid, info in subpart_meta.items():
        pmask = subpart_id == sid
        if info["area"] >= 6:
            sm_p = masked_gaussian(ao, pmask, sigma=0.75)
            ao_sm[pmask] = sm_p[pmask]

    non_out = valid & (mat_map != MAT_OUTLINE)
    if out_mask.any() and non_out.any():
        _, idx = distance_transform_edt(~non_out, return_indices=True)
        ao_sm[out_mask] = ao_sm[idx[0][out_mask], idx[1][out_mask]]

    ao_sm[(mat_map == MAT_EMISSIVE) | (mat_map == MAT_EYE)] = 1.0
    ao_sm[~valid] = 1.0
    return np.clip(ao_sm, 0.35, 1.0).astype(np.float32)


def unify_same_color_materials(mat_map: np.ndarray, albedo_rgb: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Universal Rule: Same-Color Continuous Material Integrity.
    If a MAT_HARD_ARMOR (2) connected component directly borders a MAT_ORGANIC (1)
    pixel sharing the EXACT same flat de-shaded RGB with NO dark outline between them
    (e.g. Charizard's skin-covered orange horns seamlessly growing out of its skull),
    reclassify that component to MAT_ORGANIC (1) so no artificial normal/AO/shader seam
    is introduced across continuous skin/scales.
    Distinctly colored armor/shells (e.g. Samurott's cream-gold armor on blue skin)
    have different RGB and remain 100% untouched as MAT_HARD_ARMOR (2).
    """
    out = mat_map.copy()
    armor_mask = out == MAT_HARD_ARMOR
    if not np.any(armor_mask):
        return out, 0
    labeled, n_comp = label(armor_mask, structure=CONN4)
    reclassified_px = 0
    for cid in range(1, n_comp + 1):
        cmask = labeled == cid
        dil = binary_dilation(cmask, structure=CONN4) & (~cmask) & (out == MAT_ORGANIC)
        if not np.any(dil):
            continue
        # Compare dominant RGB of this armor component vs touching organic neighbors
        c_rgb = np.median(albedo_rgb[cmask], axis=0).astype(np.int32)
        n_rgbs = albedo_rgb[dil].astype(np.int32)
        same_col = np.all(np.abs(n_rgbs - c_rgb[None, :]) <= 2, axis=-1)
        if int(np.sum(same_col)) >= 2:
            out[cmask] = MAT_ORGANIC
            reclassified_px += int(np.sum(cmask))
    return out, reclassified_px


def smooth_normals_coherence(
    nrm: np.ndarray,
    subpart_id: np.ndarray,
    mat_map: np.ndarray,
    valid: np.ndarray,
    dot_thresh: float = 0.90,
) -> np.ndarray:
    """Edge-preserving 1-pass 3x3 bilateral normal coherence inside each (subpart, material).

    Smooths tiny 3D resampling / facet ripples (±0.02..0.04) that cause 1px cel-band
    speckles on curved surfaces (e.g. Samurott back in Sunset), while strictly blocking
    smoothing across subpart boundaries, material borders, or sharp creases/bevels
    (dot(N_p, N_q) < dot_thresh, ~25.8 deg at 0.90).
    """
    H, W, _ = nrm.shape
    out = nrm.astype(np.float32).copy()
    struct = valid & np.isin(mat_map, (MAT_ORGANIC, MAT_HARD_ARMOR, MAT_CLAW)) & (subpart_id > 0)
    if not np.any(struct):
        return out

    acc = np.where(struct[..., None], out, 0.0).astype(np.float32)
    wsum = struct.astype(np.float32)

    offsets = (
        (-1, 0, 0.45), (1, 0, 0.45), (0, -1, 0.45), (0, 1, 0.45),
        (-1, -1, 0.22), (-1, 1, 0.22), (1, -1, 0.22), (1, 1, 0.22),
    )
    for dy, dx, kw in offsets:
        y0 = max(0, -dy)
        y1 = min(H, H - dy)
        x0 = max(0, -dx)
        x1 = min(W, W - dx)

        p_ok = struct[y0:y1, x0:x1]
        q_ok = struct[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        same_sp = subpart_id[y0:y1, x0:x1] == subpart_id[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        same_mat = mat_map[y0:y1, x0:x1] == mat_map[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        np_v = out[y0:y1, x0:x1]
        nq_v = out[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        dot_pq = np.sum(np_v * nq_v, axis=-1)
        accept = p_ok & q_ok & same_sp & same_mat & (dot_pq >= dot_thresh)
        if np.any(accept):
            w = accept.astype(np.float32) * kw
            acc[y0:y1, x0:x1] += nq_v * w[..., None]
            wsum[y0:y1, x0:x1] += w

    smoothed = acc / np.maximum(wsum[..., None], 1e-6)
    out[struct] = normalize_vectors(smoothed[struct])
    out[valid, 2] = np.maximum(out[valid, 2], 0.30)
    out[valid] = normalize_vectors(out[valid])
    return out


def process_view_v3(
    species: str,
    view: str,
    b2_summary: Dict,
    multiview_3d: Dict | None = None,
) -> Dict:
    ext_dir = EXTRACTED_DIR / species
    m3d_dir = MODEL3D_DIR / species
    m3d_v2_dir = m3d_dir / "v2"
    v1_dir = OUT_DIR / species
    v2_dir = v1_dir / "v2"
    out_dir = v1_dir / "v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load upstream verified inputs
    atlas_idx = np.load(ext_dir / f"{view}_atlas_idx.npy")
    atlas_coords = np.load(ext_dir / f"{view}_atlas_coords.npy")
    part_id = np.load(ext_dir / f"{view}_part_id.npy")
    manifest = json.load(open(ext_dir / f"{view}_manifest.json"))

    ref_normal = np.load(m3d_dir / f"{view}_ref_normal.npy")
    ref_depth = np.load(m3d_dir / f"{view}_ref_depth.npy")
    ref_mask = np.load(m3d_dir / f"{view}_ref_mask.npy")
    ref_part_mat = np.load(m3d_dir / f"{view}_ref_part_mat.npy")
    sh3d_matched = np.load(m3d_v2_dir / f"{view}_3d_shadow_matched.npy")

    albedo_rgba = np.array(Image.open(v1_dir / f"{view}_albedo_deshaded.png").convert("RGBA"))
    shadow_map = np.load(v1_dir / f"{view}_shadow_map.npy")
    mat_map_raw = np.load(v1_dir / f"{view}_material_map.npy")
    mat_map, unified_mat_px = unify_same_color_materials(mat_map_raw, albedo_rgba[..., :3])
    np.save(out_dir / f"{view}_material_map_v3.npy", mat_map)
    n_v1 = np.load(v1_dir / f"{view}_normal_assembled.npy")
    v1_light = json.load(open(v1_dir / f"{view}_light_analysis.json"))
    v2_cal_path = v2_dir / f"{view}_calibration_v2.json"
    v2_cal = json.load(open(v2_cal_path)) if v2_cal_path.is_file() else None

    valid = atlas_coords[..., 0] >= 0
    H, W = valid.shape
    yy, xx = np.mgrid[0:H, 0:W]
    sprite_cx = float(xx[valid].mean())
    sprite_cy = float(yy[valid].mean())

    # 1. Align 3D reference & 3D matched shadow to 2D sprite bbox (or use Step A+ Multi-View ±12° fused bank)
    if multiview_3d is not None:
        n3d_aligned = multiview_3d["n3d"]
        mask_3d_aligned = multiview_3d["mask_3d"]
        sh3d_aligned = multiview_3d["sh3d"]
        mask3d_sh = multiview_3d["mask_sh"]
        iou_3d = float(multiview_3d.get("iou_3d", 0.0))
    else:
        struct_align = (mat_map == MAT_ORGANIC) | (mat_map == MAT_HARD_ARMOR) | (mat_map == MAT_CLAW)
        n3d_aligned, _, mask_3d_aligned, _, iou_3d = align_3d_to_2d(
            ref_normal, ref_depth, ref_mask, ref_part_mat, valid,
            sh3d=sh3d_matched, shadow_2d=shadow_map, struct_mask=struct_align,
        )
        sh3d_aligned, mask3d_sh = align_3d_shadow_to_2d(
            sh3d_matched, ref_mask, valid,
            shadow_2d=shadow_map, struct_mask=struct_align,
        )

    # Step C Anti-Infection Confidence Gate: measure real 3D cast-shadow correlation vs 2D shadow_map
    # and gate occ_3d continuously by conf_3d = clip(r_3d_sh / 0.20, 0, 1) so divergent 3D never infects AO.
    struct_gate = (mat_map == MAT_ORGANIC) | (mat_map == MAT_HARD_ARMOR) | (mat_map == MAT_CLAW)
    sh_ov = struct_gate & mask3d_sh
    if int(sh_ov.sum()) > 16 and float(sh3d_aligned[sh_ov].std()) > 1e-4 and float(shadow_map[sh_ov].std()) > 1e-4:
        r_3d_sh = float(np.corrcoef(sh3d_aligned[sh_ov], shadow_map[sh_ov])[0, 1])
        if math.isnan(r_3d_sh):
            r_3d_sh = 0.0
    else:
        r_3d_sh = 0.0
    conf_3d = float(np.clip(r_3d_sh / 0.20, 0.0, 1.0))
    sh3d_gated = (0.65 * (1.0 - conf_3d) + sh3d_aligned * conf_3d).astype(np.float32)

    # 2. Smart Hybrid Seamless Sub-Part Segmentation (V3)
    subpart_id, subpart_meta, merge_stats = segment_seamless_subparts_v3(
        part_id, mat_map, albedo_rgba[..., :3], valid
    )
    assert merge_stats["seamless_false_splits"] == 0, (
        f"Unexpected seamless_false_splits={merge_stats['seamless_false_splits']} in {species}/{view}"
    )

    # 3. Per-subpart 3D anatomical normal synthesis (continuous curved tubes + crisp separation)
    n_anat = np.zeros((H, W, 3), dtype=np.float32)
    n_anat[..., 2] = 1.0
    shape_counts: Dict[str, int] = {}

    # Bridge 1px strictly-internal decorative outline pixels AND inlaid MAT_EYE holes
    # so eyes never carve volcanic EDT craters into the face/head volume!
    bg_near = binary_dilation(~valid, structure=np.ones((3, 3), dtype=bool))
    inlaid_eye = (mat_map == MAT_EYE) & (~bg_near)
    org_m = mat_map == MAT_ORGANIC
    org_plus_eye = org_m | inlaid_eye
    in_out = (mat_map == MAT_OUTLINE) & (~bg_near)
    bridge_v = np.zeros((H, W), dtype=bool)
    bridge_h = np.zeros((H, W), dtype=bool)
    bridge_v[1:-1, :] = (
        in_out[1:-1, :]
        & org_plus_eye[:-2, :]
        & org_plus_eye[2:, :]
        & (part_id[:-2, :] == part_id[2:, :])
    )
    bridge_h[:, 1:-1] = (
        in_out[:, 1:-1]
        & org_plus_eye[:, :-2]
        & org_plus_eye[:, 2:]
        & (part_id[:, :-2] == part_id[:, 2:])
    )
    # Include inlaid eye components that touch MAT_ORGANIC of the same part_id
    eye_for_org = np.zeros((H, W), dtype=bool)
    if np.any(inlaid_eye):
        org_dil = binary_dilation(org_m, structure=CONN4)
        elbl, enc = label(inlaid_eye, structure=CONN4)
        for eid in range(1, enc + 1):
            em = elbl == eid
            if np.any(em & org_dil):
                eye_for_org |= em
    organic_volume = org_m | eye_for_org | bridge_v | bridge_h
    org_lbl, _ = label(organic_volume, structure=CONN4)

    arm_m = mat_map == MAT_HARD_ARMOR
    arm_plus_eye = arm_m | inlaid_eye
    bridge_v_a = np.zeros((H, W), dtype=bool)
    bridge_h_a = np.zeros((H, W), dtype=bool)
    bridge_v_a[1:-1, :] = (
        in_out[1:-1, :]
        & arm_plus_eye[:-2, :]
        & arm_plus_eye[2:, :]
        & (part_id[:-2, :] == part_id[2:, :])
    )
    bridge_h_a[:, 1:-1] = (
        in_out[:, 1:-1]
        & arm_plus_eye[:, :-2]
        & arm_plus_eye[:, 2:]
        & (part_id[:, :-2] == part_id[:, 2:])
    )
    eye_for_arm = np.zeros((H, W), dtype=bool)
    if np.any(inlaid_eye):
        arm_dil = binary_dilation(arm_m, structure=CONN4)
        elbl, enc = label(inlaid_eye, structure=CONN4)
        for eid in range(1, enc + 1):
            em = elbl == eid
            if np.any(em & arm_dil):
                eye_for_arm |= em
    armor_volume = arm_m | eye_for_arm | bridge_v_a | bridge_h_a
    armor_lbl, _ = label(armor_volume, structure=CONN4)

    for sid, info in subpart_meta.items():
        pmask = subpart_id == sid
        stype = classify_subpart_shape_v3(info, species, view, sprite_cx, sprite_cy)
        info["shape_type"] = stype
        shape_counts[stype] = shape_counts.get(stype, 0) + 1
        org_isl = None
        if info["mat_id"] == MAT_ORGANIC and stype in ("CURVED_TUBE", "OVOID_VOLUME"):
            ys_p, xs_p = np.where(pmask)
            oid = int(org_lbl[ys_p[0], xs_p[0]])
            if oid > 0:
                org_isl = org_lbl == oid
        elif info["mat_id"] == MAT_HARD_ARMOR and stype == "HARD_ARMOR":
            ys_p, xs_p = np.where(pmask)
            aid = int(armor_lbl[ys_p[0], xs_p[0]])
            if aid > 0:
                org_isl = armor_lbl == aid
        n_anat[pmask] = compute_subpart_anatomical_normal_v3(
            pmask, info, stype, n3d_aligned, mask_3d_aligned,
            organic_island=org_isl, inlaid_eye_mask=inlaid_eye,
        )

    # 4. Calibrate canonical top-front light L_cal & strongly condition normals per sub-part
    b2_view_info = b2_summary["views"][view]
    L_cal, az_deg, el_deg, r_pre = compute_calibrated_light(
        n_anat, shadow_map, mat_map, b2_view_info
    )

    corrector_weight = 0.56
    n_v3 = condition_normals_per_subpart(
        n_anat,
        subpart_id,
        subpart_meta,
        shadow_map,
        mat_map,
        valid,
        L_cal,
        corrector_weight=corrector_weight,
    )

    # Edge-preserving intra-subpart normal coherence (eliminates resampling ripples / band speckles)
    n_v3 = smooth_normals_coherence(n_v3, subpart_id, mat_map, valid, dot_thresh=0.90)

    # Strict unit-length & positive-Z invariants
    norms = np.linalg.norm(n_v3[valid], axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4), f"Non-unit normals in {species}/{view}"
    assert float(n_v3[valid, 2].min()) >= 0.299, f"Low Nz in {species}/{view}: {n_v3[valid, 2].min()}"

    # 5. Seamless Contact & Cast-Shadow AO Map (zero false AO across merged MCSS joints + Step C gated 3D)
    ao_v3 = compute_seamless_contact_ao_v3(
        part_id,
        subpart_id,
        subpart_meta,
        manifest,
        shadow_map,
        mat_map,
        valid,
        sh3d_gated,
        mask3d_sh,
        L_cal,
    )
    assert float(ao_v3.min()) >= 0.349 and float(ao_v3.max()) <= 1.001

    # 6. Remap 1:1 back to 256x128 MCSS atlas
    atlas_v3_rgba = build_normal_atlas(atlas_idx, atlas_coords, valid, n_v3, mat_map, species)

    # 7. Quantitative V1 -> V2 -> V3 metrics
    struct = (mat_map == MAT_ORGANIC) | (mat_map == MAT_HARD_ARMOR) | (mat_map == MAT_CLAW)
    L_v1 = np.array(v1_light["deduced_light_dir"], dtype=np.float32)
    r_v1_raw = float(np.corrcoef(n_v1[struct] @ L_v1, shadow_map[struct])[0, 1])
    r_v3_raw = float(np.corrcoef(n_v3[struct] @ L_cal, shadow_map[struct])[0, 1])
    s_smooth = masked_gaussian(shadow_map, struct, sigma=1.15)
    r_v3_smooth = float(np.corrcoef(n_v3[struct] @ L_cal, s_smooth[struct])[0, 1])

    nx_std = float(n_v3[struct, 0].std())
    ny_std = float(n_v3[struct, 1].std())
    ao_mean = float(ao_v3[valid].mean())
    ao_p10 = float(np.percentile(ao_v3[valid], 10))

    # 8. Save all V3 outputs
    np.save(out_dir / f"{view}_subparts_v3.npy", subpart_id.astype(np.int32))
    Image.fromarray(render_subparts_vis(subpart_id, mat_map, valid), mode="RGBA").save(
        out_dir / f"{view}_subparts_v3_vis.png"
    )

    np.save(out_dir / f"{view}_normal_v3.npy", n_v3.astype(np.float32))
    Image.fromarray(encode_normal_png(n_v3, valid), mode="RGBA").save(
        out_dir / f"{view}_normal_v3.png"
    )

    np.save(out_dir / f"{view}_ao_v3.npy", ao_v3.astype(np.float32))
    Image.fromarray(render_ao_vis(ao_v3, valid), mode="RGBA").save(
        out_dir / f"{view}_ao_v3.png"
    )

    Image.fromarray(atlas_v3_rgba, mode="RGBA").save(out_dir / f"{view}_normal_atlas_v3.png")

    cal_report = {
        "species": species,
        "view": view,
        "L_cal": [round(float(x), 4) for x in L_cal],
        "L_cal_azimuth_deg": round(az_deg, 2),
        "L_cal_elevation_deg": round(el_deg, 2),
        "b2_best_match": b2_view_info["best_match"],
        "corrector_weight": corrector_weight,
        "min_seamless_contact_px": MIN_SEAMLESS_CONTACT_PX,
        "v2_subpart_count": int(v2_cal["subpart_count"]) if v2_cal else 0,
        "v3_subpart_count": len(subpart_meta),
        "merge_stats": merge_stats,
        "seamless_false_splits": merge_stats["seamless_false_splits"],
        "shape_prior_counts": shape_counts,
        "iou_3d_2d": round(float(iou_3d), 4),
        "step_c_r_3d_sh": round(float(r_3d_sh), 4),
        "step_c_conf_3d": round(float(conf_3d), 3),
        "multiview_subparts": multiview_3d.get("subpart_counts") if multiview_3d else None,
        "metrics": {
            "v1_pearson_r_raw": round(r_v1_raw, 4),
            "v2_pearson_r_raw": round(float(v2_cal["metrics"]["v2_pearson_r_raw_vs_L_cal"]), 4) if v2_cal else 0.0,
            "v2_pearson_r_smooth": round(float(v2_cal["metrics"]["v2_pearson_r_smooth_vs_L_cal"]), 4) if v2_cal else 0.0,
            "v3_pearson_r_pre_conditioning": round(r_pre, 4),
            "v3_pearson_r_raw_vs_L_cal": round(r_v3_raw, 4),
            "v3_pearson_r_smooth_vs_L_cal": round(r_v3_smooth, 4),
            "v3_nx_std": round(nx_std, 4),
            "v3_ny_std": round(ny_std, 4),
            "v3_nz_min": round(float(n_v3[valid, 2].min()), 4),
            "ao_mean": round(ao_mean, 4),
            "ao_p10": round(ao_p10, 4),
            "ao_min": round(float(ao_v3[valid].min()), 4),
        },
    }
    with open(out_dir / f"{view}_calibration_v3.json", "w") as f:
        json.dump(cal_report, f, indent=2)

    return cal_report


def main() -> None:
    print("=== Workstream C3: Seamless MCSS Joint Merging & Curved-Limb Normal Sculptor (V3) ===")
    for species in SPECIES_LIST:
        b2_summary = json.load(open(MODEL3D_DIR / species / "v2" / "shadow_match_summary.json"))
        for view in VIEWS:
            rep = process_view_v3(species, view, b2_summary)
            m = rep["metrics"]
            ms = rep["merge_stats"]
            print(
                f"[{species:9s}/{view:5s}] subparts V2->V3: {rep['v2_subpart_count']:2d} -> {rep['v3_subpart_count']:2d} "
                f"(merged={ms['merged_joint_pairs']:2d}, kept_narrow={ms['preserved_narrow_gaps']:2d}, "
                f"false_splits={ms['seamless_false_splits']}) | "
                f"L_cal=az{rep['L_cal_azimuth_deg']:+5.1f}°,el{rep['L_cal_elevation_deg']:+4.1f}° | "
                f"r(V1->V2->V3 raw): {m['v1_pearson_r_raw']:.3f} -> {m['v2_pearson_r_raw']:.3f} -> {m['v3_pearson_r_raw_vs_L_cal']:.3f} "
                f"(smooth={m['v3_pearson_r_smooth_vs_L_cal']:.3f}) | "
                f"std(Nx,Ny)=({m['v3_nx_std']:.3f},{m['v3_ny_std']:.3f}) | "
                f"AO mean={m['ao_mean']:.3f}"
            )


if __name__ == "__main__":
    main()
