#!/usr/bin/env python3
"""
Stage 4b (V5 Full-Atlas) — Per-Cell NCEC Atlas Processor & Open->Closed Eye Transfer.

Operates directly in 256x128 MCSS atlas space using the exact NCEC body/eye rects
decoded from NARC a/0/0/4 (+8 front / +17 back), matching aletheia's mcss.c:

  1. Seeds all Frame-0 3D-guided V4 pixels 1:1 from atlas_coords.npy.
  2. Pass 1 (NCEC Open/Closed Eye `mepachi`):
     - Deduplicates unique (es, et, ew, eh) eye rects.
     - Isolates exact open-vs-closed delta pixels (`eye_delta`).
     - Promotes open-eye sclera/iris pixels sharing palette indices with body/tusks
       to MAT_EYE while protecting dark eye borders as MAT_OUTLINE.
     - Copies ALL non-delta opaque pixels (`op_idx == cl_idx`) 1:1 identically from
       open eye -> closed eye (zero normal/AO seam jump during blink).
     - Smoothly interpolates closed-eyelid normals/AO from surrounding non-delta
       open-eye face pixels and preserves dark eyelid strokes (85% pigment + subtle
       concave crease AO + downward micro-tilt).
  3. Pass 2 (NCEC Body Cells — moving mouths, limbs, alternate poses, flames):
     - Deduplicates unique (bs, bt, bw, bh) rects.
     - Runs border-preserving de-shading per cell (respecting each cell's own silhouette!).
     - Partially F0-covered cells extrapolate F0 3D normals/AO + blend curved local EDT
       dome at newly exposed outer edges.
     - Fully non-F0 cells compute per-subpart smooth interior EDT dome conditioned on
       L_cal and smoothed shadow_map, plus concave AO and Stage 4 micro-details.
  4. Pass 3 (Remaining opaque atlas islands outside NCEC):
     - Processes identically to fully non-F0 cells so 100.0% of opaque atlas texels
       are covered with unit normals (Nz >= 0.30) and AO in [0.35, 1.0].

Outputs under out/lighting/<species>/v5_atlas/:
  - <view>_atlas_albedo_v5.png
  - <view>_atlas_normal_v5.npy & <view>_atlas_normal_v5.png
  - <view>_atlas_ao_v5.npy
  - <view>_atlas_mat_v5.npy
  - <view>_atlas_border_debug.png
  - <view>_atlas_report.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    label,
    shift,
    sobel,
)

from deshade_and_normal import (
    MAT_CLAW,
    MAT_EMISSIVE,
    MAT_EYE,
    MAT_HARD_ARMOR,
    MAT_ORGANIC,
    MAT_OUTLINE,
    apply_border_preserving_deshade,
    deshade_from_config,
    masked_gaussian,
    normalize_vectors,
)
from paths import OUT_EXTRACTED, OUT_LIGHTING
from preserve_micro_details import (
    apply_micro_details,
    detect_structural_micro_details,
)
from sculpt_v3 import smooth_normals_coherence, unify_same_color_materials

_CONN4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _encode_nrm_rgba(nrm: np.ndarray, valid: np.ndarray) -> np.ndarray:
    rgba = np.zeros((*valid.shape, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(np.round((nrm[..., 0] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(np.round((nrm[..., 1] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(np.round((nrm[..., 2] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    rgba[valid, 3] = 255
    rgba[~valid] = 0
    return rgba


def _compute_cell_dome_and_ao(
    cell_valid: np.ndarray,
    cell_sh: np.ndarray,
    cell_mat: np.ndarray,
    l_cal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth interior EDT dome conditioned on L_cal & smoothed shadow map, per connected subpart."""
    h, w = cell_valid.shape
    nrm = np.zeros((h, w, 3), dtype=np.float32)
    nrm[..., 2] = 1.0
    ao = np.ones((h, w), dtype=np.float32)
    if not np.any(cell_valid):
        return nrm, ao

    l_vec = np.asarray(l_cal, dtype=np.float32)
    ln = float(np.linalg.norm(l_vec))
    l_vec = l_vec / max(ln, 1e-6)

    out_mask = cell_valid & (cell_mat == MAT_OUTLINE)
    interior = cell_valid & (cell_mat != MAT_OUTLINE)
    struct = (cell_mat == MAT_ORGANIC) | (cell_mat == MAT_HARD_ARMOR) | (cell_mat == MAT_CLAW)
    sh_sm = masked_gaussian(cell_sh, struct, sigma=1.0) if np.any(struct) else cell_sh

    # Bridge 1px strictly-internal decorative outlines AND inlaid MAT_EYE holes
    # (excluding 1px outer cell silhouette) so non-F0 body/head cells form smooth crater-free domes.
    bg_near = binary_dilation(~cell_valid, structure=np.ones((3, 3), dtype=bool))
    inlaid_eye = (cell_mat == MAT_EYE) & (~bg_near)
    in_out = out_mask & (~bg_near)
    org_m = cell_mat == MAT_ORGANIC
    arm_m = cell_mat == MAT_HARD_ARMOR
    org_e = org_m | inlaid_eye
    arm_e = arm_m | inlaid_eye
    br_org_v = np.zeros((h, w), dtype=bool)
    br_org_h = np.zeros((h, w), dtype=bool)
    br_arm_v = np.zeros((h, w), dtype=bool)
    br_arm_h = np.zeros((h, w), dtype=bool)
    if h >= 3:
        br_org_v[1:-1, :] = in_out[1:-1, :] & org_e[:-2, :] & org_e[2:, :]
        br_arm_v[1:-1, :] = in_out[1:-1, :] & arm_e[:-2, :] & arm_e[2:, :]
    if w >= 3:
        br_org_h[:, 1:-1] = in_out[:, 1:-1] & org_e[:, :-2] & org_e[:, 2:]
        br_arm_h[:, 1:-1] = in_out[:, 1:-1] & arm_e[:, :-2] & arm_e[:, 2:]
    bridged_interior = interior | inlaid_eye | br_org_v | br_org_h | br_arm_v | br_arm_h

    # Process connected interior components so unrelated patches in a rect don't merge into one giant dome
    work_mask = bridged_interior if np.any(bridged_interior) else cell_valid
    lbl, nc = label(work_mask, structure=_CONN4)
    for cid in range(1, nc + 1):
        cm_full = lbl == cid
        cm = cm_full & (interior if np.any(interior) else cell_valid)
        area = int(cm.sum())
        if area < 4:
            if area > 0:
                nrm[cm] = (0.0, 0.0, 1.0)
            continue
        pad_cm = np.pad(cm_full, 2, mode="constant", constant_values=False)
        d = distance_transform_edt(pad_cm).astype(np.float32)
        d_max = max(float(d.max()), 2.5)
        u = np.clip(d / d_max, 0.0, 1.0)
        dome_h = np.sqrt(np.clip(1.0 - (1.0 - u) ** 2, 0.0, 1.0)) * pad_cm.astype(np.float32)
        sigma = max(0.85, min(2.0, d_max * 0.22))
        h_sm = gaussian_filter(dome_h, sigma=sigma, mode="constant", cval=0.0)
        gx = (sobel(h_sm, axis=1) / 8.0)[2:-2, 2:-2]
        gy = (sobel(h_sm, axis=0) / 8.0)[2:-2, 2:-2]
        u_in = u[2:-2, 2:-2]

        # Material-distinct dome curvature calibrated to Frame-0 Nz distribution (zero flattening pop)
        is_hard_px = cell_mat == MAT_HARD_ARMOR
        grad_scale = np.where(is_hard_px, 1.65, 1.45).astype(np.float32)
        nz_base = np.where(is_hard_px, 0.56, 0.64).astype(np.float32) + 0.24 * u_in
        nx = -gx * grad_scale
        ny = gy * grad_scale
        n_base = np.stack([nx, ny, nz_base], axis=-1)
        n_base = normalize_vectors(n_base)

        # Shadow conditioning toward L_cal matching sculpt_v3.py weight
        cm_struct = cm & struct
        if np.any(cm_struct):
            ndotl = np.sum(n_base * l_vec[None, None, :], axis=-1, keepdims=True)
            l_tan = normalize_vectors(l_vec[None, None, :] - ndotl * n_base)
            delta_s = np.clip(sh_sm - 0.15, -0.75, 0.75)[..., None] * 0.52
            n_cond = normalize_vectors(n_base + delta_s * l_tan)
            nrm[cm_struct] = n_cond[cm_struct]
            cm_other = cm & (~cm_struct)
            if np.any(cm_other):
                nrm[cm_other] = n_base[cm_other]
        else:
            nrm[cm] = n_base[cm]

        # Concave BW deep-shadow AO matching sculpt_v3.py
        dist_edge = distance_transform_edt(cm_full).astype(np.float32)
        edge_prox = np.clip(1.0 - dist_edge / 4.0, 0.0, 1.0)
        deep_sh = np.clip((-sh_sm - 0.18) / 0.65, 0.0, 1.0)
        occ_bw = 0.42 * deep_sh * (0.45 + 0.55 * edge_prox)
        occ = np.clip(occ_bw, 0.0, 0.65)
        ao[cm] = np.clip(1.0 - occ[cm], 0.35, 1.0)

    # Internal-crease cavity AO matching sculpt_v3.py (strictly excludes 2px outer cell silhouette)
    outer_sil = binary_dilation(~cell_valid, iterations=2)
    internal_out = out_mask & (~outer_sil)
    if np.any(internal_out):
        dist_int = distance_transform_edt(~internal_out).astype(np.float32)
        int_prox = np.clip(1.0 - dist_int / 2.4, 0.0, 1.0)
        mat_cav = np.zeros((h, w), dtype=np.float32)
        mat_cav[cell_mat == MAT_HARD_ARMOR] = 0.20
        mat_cav[(cell_mat == MAT_ORGANIC) | (cell_mat == MAT_CLAW)] = 0.10
        lit_atten = 1.0 - 0.65 * np.clip((sh_sm - 0.10) / 0.40, 0.0, 1.0)
        occ_crease = (mat_cav * int_prox * lit_atten).astype(np.float32)
        ao[cell_valid] = np.clip(
            1.0 - np.clip((1.0 - ao[cell_valid]) + occ_crease[cell_valid], 0.0, 0.65),
            0.35,
            1.0,
        )

    # Edge-preserving intra-component normal coherence matching sculpt_v3.py
    if np.any(interior):
        nrm = smooth_normals_coherence(nrm, lbl.astype(np.int32), cell_mat, cell_valid, dot_thresh=0.90)

    # Outlines inherit nearest interior normal/AO so silhouette rim matches seamlessly
    if np.any(out_mask) and np.any(interior):
        _, idx = distance_transform_edt(~interior, return_indices=True)
        nrm[out_mask] = nrm[idx[0][out_mask], idx[1][out_mask]]
        ao[out_mask] = ao[idx[0][out_mask], idx[1][out_mask]]

    # Eyes & emissives stay clean, flat-forward & unoccluded
    em_mask = cell_valid & (cell_mat == MAT_EMISSIVE)
    if np.any(em_mask):
        nrm[em_mask] = (0.0, 0.0, 1.0)
        ao[em_mask] = 1.0
    eye_mask = cell_valid & (cell_mat == MAT_EYE)
    if np.any(eye_mask):
        eye_n = np.array([0.0, 0.04, 0.999], dtype=np.float32)
        nrm[eye_mask] = normalize_vectors(0.60 * eye_n + 0.40 * nrm[eye_mask])
        ao[eye_mask] = 1.0

    # Clamp Nz >= 0.30 and unit-normalize
    nrm[cell_valid, 2] = np.maximum(nrm[cell_valid, 2], 0.30)
    nrm[cell_valid] = normalize_vectors(nrm[cell_valid])
    ao[cell_valid] = np.clip(ao[cell_valid], 0.35, 1.0)
    nrm[~cell_valid] = (0.0, 0.0, 1.0)
    ao[~cell_valid] = 1.0
    return nrm, ao


def _apply_multi_mc_contact_ao(
    atlas_ao: np.ndarray,
    atlas_mat: np.ndarray,
    atlas_idx: np.ndarray,
    atlas_alb: np.ndarray,
    non_f0_mask: np.ndarray,
    eye_closed_mask: np.ndarray,
    mcss_anim: dict[str, Any],
    l_cal: np.ndarray,
) -> int:
    """
    Compute real assembled z_order overhang contact AO (matching sculpt_v3.py) across
    ALL multi-cell groups (NMCR) and their alternate cell variants, applying strictly to
    non-F0 atlas pixels (never touches F0 pixels, closed-eye transfers, eyes, or emissives).
    """
    nmcr = mcss_anim.get("nmcr") or []
    nanr = mcss_anim.get("nanr") or []
    cells = (mcss_anim.get("ncec") or {}).get("cells") or []
    if not nmcr or not cells:
        return 0

    target_atlas = (
        non_f0_mask
        & (~eye_closed_mask)
        & (atlas_mat != MAT_EYE)
        & (atlas_mat != MAT_EMISSIVE)
        & (atlas_idx > 0)
    )
    if not np.any(target_atlas):
        return 0

    ah, aw = atlas_idx.shape
    l_vec = np.asarray(l_cal, dtype=np.float32)
    cast_dx = float(-l_vec[0])
    cast_dy = float(l_vec[1])
    cast_norm = max(math.hypot(cast_dx, cast_dy), 1e-4)
    cast_dx /= cast_norm
    cast_dy /= cast_norm

    W, H, cx, cy = 128, 128, 64, 104
    occ_sum = np.zeros((ah, aw), dtype=np.float32)
    occ_cnt = np.zeros((ah, aw), dtype=np.int32)

    for mc_nodes in nmcr:
        if not mc_nodes:
            continue
        # Gather frame-0 cell per node + any alternate cell indices used in that node's NANR
        node_cell_lists: list[list[int]] = []
        max_len = 1
        for nd in mc_nodes:
            anm_i = int(nd.get("anm_idx", 0))
            frames = (nanr[anm_i].get("frames") if 0 <= anm_i < len(nanr) else None) or []
            seen: list[int] = []
            for fr in frames:
                ci = int(fr.get("cell", 0))
                if 0 <= ci < len(cells) and ci not in seen:
                    seen.append(ci)
            if not seen:
                seen = [0]
            node_cell_lists.append(seen)
            if len(seen) > max_len:
                max_len = len(seen)

        # Evaluate layout pass 0 (default cells) + alternate passes for swapping cells
        for p_idx in range(max_len):
            valid_c = np.zeros((H, W), dtype=bool)
            z_map = np.full((H, W), -1, dtype=np.int32)
            ay_map = np.full((H, W), -1, dtype=np.int32)
            ax_map = np.full((H, W), -1, dtype=np.int32)
            mat_c = np.zeros((H, W), dtype=np.uint8)
            alb_c = np.zeros((H, W, 3), dtype=np.int16)
            has_target_cell = False

            # NMCR nodes are front-to-back -> iterate back-to-front assigning increasing z_order
            n_nodes = len(mc_nodes)
            for z_val, ni in enumerate(range(n_nodes - 1, -1, -1)):
                nd = mc_nodes[ni]
                cl = node_cell_lists[ni]
                ci = cl[p_idx] if p_idx < len(cl) else cl[0]
                rec = cells[ci]
                anm_i = int(nd.get("anm_idx", 0))
                fr0 = (nanr[anm_i]["frames"][0] if (0 <= anm_i < len(nanr) and nanr[anm_i].get("frames")) else {"px": 0, "py": 0})
                bx = cx + float(nd.get("x", 0)) + float(fr0.get("px", 0))
                by = cy + float(nd.get("y", 0)) + float(fr0.get("py", 0))
                quads = [rec["body"]]
                if rec.get("eye") and rec["eye"].get("w", 0) > 0 and rec["eye"].get("h", 0) > 0:
                    quads.append(rec["eye"])
                for q in quads:
                    w, h, s0, t0 = int(q["w"]), int(q["h"]), int(q["s"]), int(q["t"])
                    if w <= 0 or h <= 0:
                        continue
                    dx0 = int(round(bx + float(q["x"])))
                    dy0 = int(round(by - float(q["y"])))
                    for py in range(h):
                        ay = t0 + py
                        dy = dy0 + py
                        if ay < 0 or ay >= ah or dy < 0 or dy >= H:
                            continue
                        row_idx = atlas_idx[ay, max(0, s0) : min(aw, s0 + w)]
                        if not np.any(row_idx > 0):
                            continue
                        for px in range(w):
                            ax = s0 + px
                            dx = dx0 + px
                            if ax < 0 or ax >= aw or dx < 0 or dx >= W:
                                continue
                            if atlas_idx[ay, ax] == 0:
                                continue
                            valid_c[dy, dx] = True
                            z_map[dy, dx] = z_val
                            ay_map[dy, dx] = ay
                            ax_map[dy, dx] = ax
                            mat_c[dy, dx] = atlas_mat[ay, ax]
                            alb_c[dy, dx] = atlas_alb[ay, ax, :3].astype(np.int16)
                            if target_atlas[ay, ax]:
                                has_target_cell = True

            if not has_target_cell:
                continue

            out_mask = valid_c & (mat_c == MAT_OUTLINE)
            near_outline = binary_dilation(out_mask, iterations=2)
            near_outline_3 = binary_dilation(out_mask, iterations=3)
            occ_z = np.zeros((H, W), dtype=np.float32)

            uniq_z = sorted(int(z) for z in np.unique(z_map[valid_c]) if z >= 0)
            for zv in uniq_z:
                bg_mask = (z_map == zv) & valid_c
                if not np.any(bg_mask):
                    continue
                fg_mask = (
                    (z_map > zv)
                    & valid_c
                    & (mat_c != MAT_EYE)
                    & (mat_c != MAT_EMISSIVE)
                )
                if not np.any(fg_mask):
                    continue
                fg_edge = fg_mask & near_outline
                d1_direct = binary_dilation(fg_mask, iterations=1) & bg_mask & (~near_outline)
                # Exclude seamless MCSS joints where bg touches fg of the same material & flat albedo
                if np.any(d1_direct):
                    same_joint = np.zeros((H, W), dtype=bool)
                    for sdy, sdx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        y0_d, y1_d = max(0, -sdy), min(H, H - sdy)
                        x0_d, x1_d = max(0, -sdx), min(W, W - sdx)
                        y0_s, y1_s = max(0, sdy), min(H, H + sdy)
                        x0_s, x1_s = max(0, sdx), min(W, W + sdx)
                        hit_j = (
                            d1_direct[y0_d:y1_d, x0_d:x1_d]
                            & fg_mask[y0_s:y1_s, x0_s:x1_s]
                            & (mat_c[y0_d:y1_d, x0_d:x1_d] == mat_c[y0_s:y1_s, x0_s:x1_s])
                            & (np.abs(alb_c[y0_d:y1_d, x0_d:x1_d] - alb_c[y0_s:y1_s, x0_s:x1_s]).max(axis=-1) <= 2)
                        )
                        same_joint[y0_d:y1_d, x0_d:x1_d] |= hit_j
                    d1_direct &= ~same_joint
                if not np.any(fg_edge) and not np.any(d1_direct):
                    continue
                if np.any(fg_edge):
                    d1 = binary_dilation(fg_edge, iterations=1) & bg_mask & near_outline
                    d2 = binary_dilation(fg_edge, iterations=2) & bg_mask & near_outline_3
                    sh1 = (shift(fg_edge.astype(np.float32), shift=(cast_dy * 1.2, cast_dx * 1.2), order=1, mode="constant", cval=0.0) > 0.35) & bg_mask
                    sh2 = (shift(fg_edge.astype(np.float32), shift=(cast_dy * 2.4, cast_dx * 2.4), order=1, mode="constant", cval=0.0) > 0.35) & bg_mask
                    sh3 = (shift(fg_edge.astype(np.float32), shift=(cast_dy * 3.5, cast_dx * 3.5), order=1, mode="constant", cval=0.0) > 0.35) & bg_mask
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

            # Scatter occ_z back strictly to non-F0 target atlas pixels
            ys_c, xs_c = np.where(valid_c)
            ays = ay_map[ys_c, xs_c]
            axs = ax_map[ys_c, xs_c]
            keep = target_atlas[ays, axs]
            if np.any(keep):
                np.add.at(occ_sum, (ays[keep], axs[keep]), occ_z[ys_c[keep], xs_c[keep]])
                np.add.at(occ_cnt, (ays[keep], axs[keep]), 1)

    touched = target_atlas & (occ_cnt > 0)
    if not np.any(touched):
        return 0
    occ_z_mean = occ_sum[touched] / occ_cnt[touched].astype(np.float32)
    occ_cur = 1.0 - atlas_ao[touched]
    atlas_ao[touched] = np.clip(1.0 - np.clip(occ_cur + 0.64 * occ_z_mean, 0.0, 0.65), 0.35, 1.0)

    # Lightly smooth strictly inside non-F0 target pixels so F0 & eyes never change
    ao_sm = masked_gaussian(atlas_ao, target_atlas, sigma=0.75)
    atlas_ao[target_atlas] = np.clip(ao_sm[target_atlas], 0.35, 1.0)
    return int(touched.sum())


def _render_border_debug(
    vanilla_atlas: np.ndarray,
    albedo_v5: np.ndarray,
    normal_v5: np.ndarray,
    valid_atlas: np.ndarray,
    case_a_atlas: np.ndarray,
    case_b_atlas: np.ndarray,
    open_eye_mask: np.ndarray,
    closed_eye_mask: np.ndarray,
    non_f0_cell_mask: np.ndarray,
    species: str,
    view: str,
) -> Image.Image:
    ah, aw = valid_atlas.shape
    scale = 2
    pw, ph = aw * scale, ah * scale
    pad, hdr = 10, 22
    W = pw * 2 + pad * 3
    H = (ph + hdr) * 2 + pad * 3
    canvas = Image.new("RGB", (W, H), (20, 24, 32))
    draw = ImageDraw.Draw(canvas)

    # Build overlay image
    overlay = albedo_v5.copy()
    fg = overlay[..., 3] > 0
    overlay[fg, :3] = (overlay[fg, :3].astype(np.float32) * 0.48).astype(np.uint8)
    overlay[non_f0_cell_mask, :3] = np.array([235, 200, 60], dtype=np.uint8)    # Yellow: non-F0 cells
    overlay[open_eye_mask, :3] = np.array([60, 230, 110], dtype=np.uint8)       # Green: open eye rects
    overlay[closed_eye_mask, :3] = np.array([230, 75, 220], dtype=np.uint8)     # Magenta: closed eye transfer
    overlay[case_a_atlas, :3] = np.array([40, 235, 255], dtype=np.uint8)        # Cyan: Case A lit sel-out saved
    overlay[case_b_atlas, :3] = np.array([255, 130, 40], dtype=np.uint8)        # Orange: Case B shadow border lifted

    nrm_rgba = _encode_nrm_rgba(normal_v5, valid_atlas)
    panels = [
        (0, 0, f"{species}/{view} Vanilla Atlas 256x128", vanilla_atlas),
        (1, 0, "De-Shaded V5 Full Atlas (Border-Preserved)", albedo_v5),
        (0, 1, "Normal V5 Full Atlas (100% texel coverage)", nrm_rgba),
        (1, 1, "Overlay: Cyan=A | Orange=B | Grn=OpenEye | Mag=Blink | Yel=Anim", overlay),
    ]
    for col, row, title, arr in panels:
        x0 = pad + col * (pw + pad)
        y0 = pad + row * (ph + hdr + pad)
        draw.text((x0 + 2, y0 + 2), title, fill=(215, 225, 240))
        im = Image.fromarray(arr, mode="RGBA").resize((pw, ph), Image.Resampling.NEAREST)
        canvas.paste(im, (x0, y0 + hdr), im)
    return canvas


def process_full_atlas(species: str, view: str, cfg: dict[str, Any]) -> dict[str, Any]:
    ext_dir = OUT_EXTRACTED / species
    l1_dir = OUT_LIGHTING / species
    v3_dir = l1_dir / "v3"
    v4_dir = l1_dir / "v4_detail"
    out_dir = l1_dir / "v5_atlas"
    out_dir.mkdir(parents=True, exist_ok=True)

    atlas_idx = np.load(ext_dir / f"{view}_atlas_idx.npy")  # (128, 256)
    coords = np.load(ext_dir / f"{view}_atlas_coords.npy")  # (H, W, 2)
    vanilla_atlas = np.array(Image.open(ext_dir / f"{view}_atlas.png").convert("RGBA"), dtype=np.uint8)
    anim_p = ext_dir / f"{view}_mcss_anim.json"
    mcss_anim = json.loads(anim_p.read_text(encoding="utf-8")) if anim_p.is_file() else {}
    palette = mcss_anim.get("palette_rgb") or json.loads((ext_dir / f"{view}_palette.json").read_text(encoding="utf-8"))
    pal_arr = np.array(palette, dtype=np.float32)
    pal_luma = _luma(pal_arr)

    deshade_cfg = cfg.get("deshade", {})
    cfg_mat_lut = np.full(len(palette), MAT_ORGANIC, dtype=np.uint8)
    for k_str, spec in deshade_cfg.get("entries", {}).items():
        ki = int(k_str)
        if 0 <= ki < len(palette):
            cfg_mat_lut[ki] = int(spec.get("mat", MAT_ORGANIC))

    # Load Frame-0 V4 results
    f0_valid = coords[..., 0] >= 0
    f0_alb = np.array(Image.open(v4_dir / f"{view}_albedo_detail_v4.png").convert("RGBA"), dtype=np.uint8)
    f0_nrm = np.load(v4_dir / f"{view}_normal_v4.npy").astype(np.float32)
    f0_ao = np.load(v4_dir / f"{view}_ao_v4.npy").astype(np.float32)
    f0_mat = np.load(v3_dir / f"{view}_material_map_v3.npy").astype(np.uint8)
    cal = json.loads((v3_dir / f"{view}_calibration_v3.json").read_text(encoding="utf-8"))
    l_cal = np.array(cal["L_cal"], dtype=np.float32)

    ah, aw = atlas_idx.shape
    opaque = atlas_idx > 0

    atlas_alb = np.zeros((ah, aw, 4), dtype=np.uint8)
    atlas_nrm = np.zeros((ah, aw, 3), dtype=np.float32)
    atlas_nrm[..., 2] = 1.0
    atlas_ao = np.ones((ah, aw), dtype=np.float32)
    atlas_mat = np.zeros((ah, aw), dtype=np.uint8)

    covered = np.zeros((ah, aw), dtype=bool)
    f0_cov = np.zeros((ah, aw), dtype=bool)
    case_a_atlas = np.zeros((ah, aw), dtype=bool)
    case_b_atlas = np.zeros((ah, aw), dtype=bool)
    open_eye_mask = np.zeros((ah, aw), dtype=bool)
    closed_eye_mask = np.zeros((ah, aw), dtype=bool)
    eye_closed_final = np.zeros((ah, aw), dtype=bool)
    non_f0_cell_mask = np.zeros((ah, aw), dtype=bool)

    # Scatter Frame-0 3D-guided V4 pixels 1:1
    ay = coords[f0_valid, 0]
    ax = coords[f0_valid, 1]
    in_b = (ay >= 0) & (ay < ah) & (ax >= 0) & (ax < aw)
    ay, ax = ay[in_b], ax[in_b]
    ys_f0, xs_f0 = np.where(f0_valid)
    ys_f0, xs_f0 = ys_f0[in_b], xs_f0[in_b]

    atlas_alb[ay, ax] = f0_alb[ys_f0, xs_f0]
    atlas_nrm[ay, ax] = f0_nrm[ys_f0, xs_f0]
    atlas_ao[ay, ax] = f0_ao[ys_f0, xs_f0]
    atlas_mat[ay, ax] = f0_mat[ys_f0, xs_f0]
    f0_cov[ay, ax] = True
    covered[ay, ax] = True

    ncec = mcss_anim.get("ncec") or {"cells": []}
    eye_rects: list[tuple[int, int, int, int]] = []
    seen_eye: set[tuple[int, int, int, int]] = set()
    body_rects: list[tuple[int, int, int, int]] = []
    seen_body: set[tuple[int, int, int, int]] = set()
    for cell in ncec.get("cells", []):
        eq = cell.get("eye", {})
        if eq.get("w", 0) > 0 and eq.get("h", 0) > 0:
            rt = (int(eq["s"]), int(eq["t"]), int(eq["w"]), int(eq["h"]))
            if rt not in seen_eye:
                seen_eye.add(rt)
                eye_rects.append(rt)
        bq = cell.get("body", {})
        if bq.get("w", 0) > 0 and bq.get("h", 0) > 0:
            rt = (int(bq["s"]), int(bq["t"]), int(bq["w"]), int(bq["h"]))
            if rt not in seen_body:
                seen_body.add(rt)
                body_rects.append(rt)

    # Track border preservation stats across all non-F0 cells + F0 report
    l1_report = json.loads((l1_dir / f"{view}_light_analysis.json").read_text(encoding="utf-8"))
    f0_border_stats = l1_report.get("border_stats", {})
    atlas_case_a_total = 0
    atlas_case_b_total = 0
    eye_delta_total = 0
    eye_promoted_px = 0
    eye_identical_copied_px = 0

    # --- PASS 1: NCEC Open/Closed Eye (`mepachi`) Processing ---
    for es, et, ew, eh in eye_rects:
        if et < 0 or es < 0 or es + ew > aw or et + 2 * eh > ah:
            continue
        op_idx = atlas_idx[et : et + eh, es : es + ew]
        cl_idx = atlas_idx[et + eh : et + 2 * eh, es : es + ew]
        op_valid = op_idx > 0
        cl_valid = cl_idx > 0
        eye_delta = (op_idx != cl_idx) & (op_valid | cl_valid)
        open_eye_mask[et : et + eh, es : es + ew] |= op_valid
        closed_eye_mask[et + eh : et + 2 * eh, es : es + ew] |= cl_valid
        eye_delta_total += int(eye_delta.sum())

        # Ensure any uncovered opaque pixels in open_rect are de-shaded cleanly first
        op_uncov = op_valid & (~covered[et : et + eh, es : es + ew])
        if np.any(op_uncov):
            o_alb, o_sh, o_mat = deshade_from_config(op_idx, op_valid, palette, deshade_cfg, preserve_borders=False)
            o_alb, o_sh, o_mat, ob = apply_border_preserving_deshade(
                op_idx, op_valid, palette, o_alb, o_sh, o_mat, deshade_cfg
            )
            o_mat, _ = unify_same_color_materials(o_mat, o_alb[..., :3])
            o_nrm, o_ao = _compute_cell_dome_and_ao(op_valid, o_sh, o_mat, l_cal)
            case_a_atlas[et : et + eh, es : es + ew][op_uncov] |= ob["case_a_mask"][op_uncov]
            case_b_atlas[et : et + eh, es : es + ew][op_uncov] |= ob["case_b_mask"][op_uncov]
            atlas_case_a_total += int((ob["case_a_mask"] & op_uncov).sum())
            atlas_case_b_total += int((ob["case_b_mask"] & op_uncov).sum())
            atlas_alb[et : et + eh, es : es + ew][op_uncov] = o_alb[op_uncov]
            atlas_nrm[et : et + eh, es : es + ew][op_uncov] = o_nrm[op_uncov]
            atlas_ao[et : et + eh, es : es + ew][op_uncov] = o_ao[op_uncov]
            atlas_mat[et : et + eh, es : es + ew][op_uncov] = o_mat[op_uncov]
            covered[et : et + eh, es : es + ew][op_uncov] = True

        # Open-eye precision cleanup on eye_delta pixels (protects Emboar & shared-palette eyes)
        op_delta = eye_delta & op_valid
        if np.any(op_delta):
            op_counts = np.bincount(op_idx[op_delta].ravel(), minlength=16)
            cl_counts = np.bincount(cl_idx[eye_delta & cl_valid].ravel(), minlength=16) if np.any(eye_delta & cl_valid) else np.zeros(16, dtype=np.int64)
            dys, dxs = np.where(op_delta)
            for ry, rx in zip(dys.tolist(), dxs.tolist()):
                idx_v = int(op_idx[ry, rx])
                luma_v = float(pal_luma[idx_v])
                c_mat = int(cfg_mat_lut[idx_v])
                if c_mat == MAT_OUTLINE or luma_v < 45.0:
                    atlas_alb[et + ry, es + rx, :3] = pal_arr[idx_v].astype(np.uint8)
                    atlas_alb[et + ry, es + rx, 3] = 255
                    atlas_mat[et + ry, es + rx] = MAT_OUTLINE
                    atlas_ao[et + ry, es + rx] = 1.0
                elif int(op_counts[idx_v]) > int(cl_counts[idx_v]):
                    cur_n = atlas_nrm[et + ry, es + rx]
                    eye_n = np.array([0.0, 0.05, 0.9987], dtype=np.float32)
                    bl = 0.60 * eye_n + 0.40 * cur_n
                    bl[2] = max(float(bl[2]), 0.85)
                    bl = bl / max(float(np.linalg.norm(bl)), 1e-6)
                    atlas_alb[et + ry, es + rx, :3] = pal_arr[idx_v].astype(np.uint8)
                    atlas_alb[et + ry, es + rx, 3] = 255
                    atlas_mat[et + ry, es + rx] = MAT_EYE
                    atlas_ao[et + ry, es + rx] = 1.0
                    atlas_nrm[et + ry, es + rx] = bl
                    eye_promoted_px += 1

        # Closed-eye exact transfer (open -> closed)
        op_alb_s = atlas_alb[et : et + eh, es : es + ew]
        op_nrm_s = atlas_nrm[et : et + eh, es : es + ew]
        op_ao_s = atlas_ao[et : et + eh, es : es + ew]
        op_mat_s = atlas_mat[et : et + eh, es : es + ew]

        same_mask = (op_idx == cl_idx) & cl_valid
        # 1:1 exact copy for identical pixels -> GUARANTEES zero seam jump!
        atlas_alb[et + eh : et + 2 * eh, es : es + ew][same_mask] = op_alb_s[same_mask]
        atlas_nrm[et + eh : et + 2 * eh, es : es + ew][same_mask] = op_nrm_s[same_mask]
        atlas_ao[et + eh : et + 2 * eh, es : es + ew][same_mask] = op_ao_s[same_mask]
        atlas_mat[et + eh : et + 2 * eh, es : es + ew][same_mask] = op_mat_s[same_mask]
        eye_identical_copied_px += int(same_mask.sum())

        # Changed eyelid pixels
        cl_delta = eye_delta & cl_valid
        if np.any(cl_delta):
            c_alb, c_sh, c_mat = deshade_from_config(cl_idx, cl_valid, palette, deshade_cfg, preserve_borders=False)
            c_alb, c_sh, c_mat, cb = apply_border_preserving_deshade(
                cl_idx, cl_valid, palette, c_alb, c_sh, c_mat, deshade_cfg
            )
            c_mat, _ = unify_same_color_materials(c_mat, c_alb[..., :3])
            # Interpolate face normal & AO smoothly from surrounding non-delta open-eye pixels
            src_mask = same_mask & (op_mat_s != MAT_EYE) & (op_mat_s != MAT_OUTLINE)
            if not np.any(src_mask):
                src_mask = same_mask
            if np.any(src_mask):
                _, (ny_i, nx_i) = distance_transform_edt(~src_mask, return_indices=True)
                interp_nrm = op_nrm_s[ny_i, nx_i].copy()
                interp_ao = op_ao_s[ny_i, nx_i].copy()
                interp_nrm = masked_gaussian(interp_nrm, cl_valid, sigma=1.2)
                interp_ao = masked_gaussian(interp_ao, cl_valid, sigma=1.2)
                interp_nrm[..., 2] = np.maximum(interp_nrm[..., 2], 0.35)
                interp_nrm = normalize_vectors(interp_nrm)
            else:
                interp_nrm, interp_ao = _compute_cell_dome_and_ao(cl_valid, c_sh, c_mat, l_cal)

            dys, dxs = np.where(cl_delta)
            for ry, rx in zip(dys.tolist(), dxs.tolist()):
                idx_v = int(cl_idx[ry, rx])
                luma_v = float(pal_luma[idx_v])
                sh_v = float(c_sh[ry, rx])
                cm_v = int(c_mat[ry, rx])
                px_alb = c_alb[ry, rx].copy()
                px_nrm = interp_nrm[ry, rx].copy()
                px_ao = float(interp_ao[ry, rx])
                px_mat = cm_v
                # Dark closed-eyelid line preservation
                if cm_v == MAT_OUTLINE or luma_v < 85.0 or sh_v <= -0.45:
                    bl_rgb = 0.85 * pal_arr[idx_v] + 0.15 * px_alb[:3].astype(np.float32)
                    px_alb[:3] = np.clip(np.round(bl_rgb), 0, 255).astype(np.uint8)
                    px_alb[3] = 255
                    px_ao = float(np.clip(px_ao * 0.84, 0.45, 1.0))
                    px_nrm[1] -= 0.12
                    px_nrm[2] = max(float(px_nrm[2]), 0.35)
                    px_nrm = px_nrm / max(float(np.linalg.norm(px_nrm)), 1e-6)
                atlas_alb[et + eh + ry, es + rx] = px_alb
                atlas_nrm[et + eh + ry, es + rx] = px_nrm
                atlas_ao[et + eh + ry, es + rx] = float(np.clip(px_ao, 0.35, 1.0))
                atlas_mat[et + eh + ry, es + rx] = px_mat

            case_a_atlas[et + eh : et + 2 * eh, es : es + ew][cl_delta] |= cb["case_a_mask"][cl_delta]
            case_b_atlas[et + eh : et + 2 * eh, es : es + ew][cl_delta] |= cb["case_b_mask"][cl_delta]
            atlas_case_a_total += int((cb["case_a_mask"] & cl_delta).sum())
            atlas_case_b_total += int((cb["case_b_mask"] & cl_delta).sum())

        eye_closed_final[et + eh : et + 2 * eh, es : es + ew][cl_valid] = True
        covered[et + eh : et + 2 * eh, es : es + ew][cl_valid] = True

    # --- PASS 2: NCEC Body Cells (moving mouths, limbs, alternate poses) ---
    body_cells_processed = 0
    for bs, bt, bw, bh in body_rects:
        y0, x0 = max(0, bt), max(0, bs)
        y1, x1 = min(ah, bt + bh), min(aw, bs + bw)
        if y1 <= y0 or x1 <= x0:
            continue
        cell_idx = atlas_idx[y0:y1, x0:x1]
        cell_valid = cell_idx > 0
        cell_f0 = f0_cov[y0:y1, x0:x1]
        cell_eye_cl = eye_closed_final[y0:y1, x0:x1]
        cell_uncov = cell_valid & (~covered[y0:y1, x0:x1]) & (~cell_eye_cl)
        if not np.any(cell_uncov):
            continue

        c_alb, c_sh, c_mat = deshade_from_config(cell_idx, cell_valid, palette, deshade_cfg, preserve_borders=False)
        c_alb, c_sh, c_mat, cb = apply_border_preserving_deshade(
            cell_idx, cell_valid, palette, c_alb, c_sh, c_mat, deshade_cfg
        )
        c_mat, _ = unify_same_color_materials(c_mat, c_alb[..., :3])

        dome_nrm, dome_ao = _compute_cell_dome_and_ao(cell_valid, c_sh, c_mat, l_cal)

        # Case 2a: Partially Frame-0 covered cell (sliding/rotating limb)
        if np.any(cell_f0 & cell_valid):
            f0_mat_slice = atlas_mat[y0:y1, x0:x1]
            src_f0 = (
                cell_f0
                & cell_valid
                & (f0_mat_slice != MAT_OUTLINE)
                & (f0_mat_slice != MAT_EYE)
                & (f0_mat_slice != MAT_EMISSIVE)
            )
            if not np.any(src_f0):
                src_f0 = cell_f0 & cell_valid
            _, (ny_i, nx_i) = distance_transform_edt(~src_f0, return_indices=True)
            ext_nrm = atlas_nrm[y0:y1, x0:x1][ny_i, nx_i].copy()
            ext_ao = atlas_ao[y0:y1, x0:x1][ny_i, nx_i].copy()
            ext_nrm = masked_gaussian(ext_nrm, cell_valid, sigma=1.3)
            ext_ao = masked_gaussian(ext_ao, cell_valid, sigma=1.3)
            ext_nrm = normalize_vectors(ext_nrm)
            # Blend smooth local dome near newly exposed outer edges (dist_to_edge <= 3px)
            dist_edge = distance_transform_edt(cell_valid).astype(np.float32)
            w_dome = np.clip((3.5 - dist_edge) / 3.5, 0.0, 1.0)[..., None] * 0.65
            c_nrm = normalize_vectors((1.0 - w_dome) * ext_nrm + w_dome * dome_nrm)
            c_ao = np.clip(0.75 * ext_ao + 0.25 * dome_ao, 0.35, 1.0).astype(np.float32)
        else:
            # Case 2b: Fully non-Frame-0 cell (alternate mouth/head/arm/pose)
            c_nrm, c_ao = dome_nrm, dome_ao

        # Apply Stage 4 structural micro-details to non-Frame-0 cell too!
        c_van = vanilla_atlas[y0:y1, x0:x1]
        creases, brow_ridge, armor_bevel = detect_structural_micro_details(c_sh, c_mat, albedo_rgb=c_alb[..., :3])
        c_alb, c_nrm, c_ao = apply_micro_details(
            c_van, c_alb, c_nrm, c_ao, c_mat, creases, brow_ridge, armor_bevel, shadow_map=c_sh
        )
        c_nrm[cell_valid, 2] = np.maximum(c_nrm[cell_valid, 2], 0.30)
        c_nrm[cell_valid] = normalize_vectors(c_nrm[cell_valid])
        c_ao[cell_valid] = np.clip(c_ao[cell_valid], 0.35, 1.0)

        atlas_alb[y0:y1, x0:x1][cell_uncov] = c_alb[cell_uncov]
        atlas_nrm[y0:y1, x0:x1][cell_uncov] = c_nrm[cell_uncov]
        atlas_ao[y0:y1, x0:x1][cell_uncov] = c_ao[cell_uncov]
        atlas_mat[y0:y1, x0:x1][cell_uncov] = c_mat[cell_uncov]
        non_f0_cell_mask[y0:y1, x0:x1][cell_uncov] = True
        case_a_atlas[y0:y1, x0:x1][cell_uncov] |= cb["case_a_mask"][cell_uncov]
        case_b_atlas[y0:y1, x0:x1][cell_uncov] |= cb["case_b_mask"][cell_uncov]
        atlas_case_a_total += int((cb["case_a_mask"] & cell_uncov).sum())
        atlas_case_b_total += int((cb["case_b_mask"] & cell_uncov).sum())
        covered[y0:y1, x0:x1][cell_uncov] = True
        body_cells_processed += 1

    # --- PASS 3: Any remaining opaque atlas islands outside NCEC ---
    rem_mask = opaque & (~covered)
    rem_islands = 0
    if np.any(rem_mask):
        lbl, nc = label(rem_mask, structure=_CONN4)
        for cid in range(1, nc + 1):
            cm = lbl == cid
            ys, xs = np.where(cm)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            sub_idx = np.where(cm[y0:y1, x0:x1], atlas_idx[y0:y1, x0:x1], 0).astype(np.uint8)
            sub_val = cm[y0:y1, x0:x1]
            c_alb, c_sh, c_mat = deshade_from_config(sub_idx, sub_val, palette, deshade_cfg, preserve_borders=False)
            c_alb, c_sh, c_mat, cb = apply_border_preserving_deshade(
                sub_idx, sub_val, palette, c_alb, c_sh, c_mat, deshade_cfg
            )
            c_mat, _ = unify_same_color_materials(c_mat, c_alb[..., :3])
            c_nrm, c_ao = _compute_cell_dome_and_ao(sub_val, c_sh, c_mat, l_cal)
            c_van = vanilla_atlas[y0:y1, x0:x1]
            creases, brow_ridge, armor_bevel = detect_structural_micro_details(c_sh, c_mat, albedo_rgb=c_alb[..., :3])
            c_alb, c_nrm, c_ao = apply_micro_details(
                c_van, c_alb, c_nrm, c_ao, c_mat, creases, brow_ridge, armor_bevel, shadow_map=c_sh
            )
            c_nrm[sub_val, 2] = np.maximum(c_nrm[sub_val, 2], 0.30)
            c_nrm[sub_val] = normalize_vectors(c_nrm[sub_val])
            c_ao[sub_val] = np.clip(c_ao[sub_val], 0.35, 1.0)
            atlas_alb[y0:y1, x0:x1][sub_val] = c_alb[sub_val]
            atlas_nrm[y0:y1, x0:x1][sub_val] = c_nrm[sub_val]
            atlas_ao[y0:y1, x0:x1][sub_val] = c_ao[sub_val]
            atlas_mat[y0:y1, x0:x1][sub_val] = c_mat[sub_val]
            non_f0_cell_mask[y0:y1, x0:x1][sub_val] = True
            case_a_atlas[y0:y1, x0:x1][sub_val] |= cb["case_a_mask"][sub_val]
            case_b_atlas[y0:y1, x0:x1][sub_val] |= cb["case_b_mask"][sub_val]
            atlas_case_a_total += int((cb["case_a_mask"] & sub_val).sum())
            atlas_case_b_total += int((cb["case_b_mask"] & sub_val).sum())
            covered[y0:y1, x0:x1][sub_val] = True
            rem_islands += 1

    # --- PASS 4: Multi-MC z_order contact AO on non-F0 animated cells ---
    multi_mc_ao_px = _apply_multi_mc_contact_ao(
        atlas_ao, atlas_mat, atlas_idx, atlas_alb, non_f0_cell_mask, eye_closed_final, mcss_anim, l_cal
    )

    # Strict invariants over ALL opaque atlas pixels
    cov_pct = 100.0 * float((covered & opaque).sum()) / max(int(opaque.sum()), 1)
    assert cov_pct == 100.0, f"{species}/{view} V5 atlas coverage={cov_pct:.2f}% (<100%)"
    norms = np.linalg.norm(atlas_nrm[opaque], axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4), f"{species}/{view} V5 atlas non-unit normals"
    nz_min = float(atlas_nrm[opaque, 2].min())
    assert nz_min >= 0.299, f"{species}/{view} V5 atlas Nz_min={nz_min}"
    ao_min, ao_max = float(atlas_ao[opaque].min()), float(atlas_ao[opaque].max())
    assert 0.349 <= ao_min and ao_max <= 1.001, f"{species}/{view} V5 atlas AO=[{ao_min},{ao_max}]"

    # Zero-diff blink check on identical pixels
    max_eye_nrm_diff = 0.0
    max_eye_ao_diff = 0.0
    for es, et, ew, eh in eye_rects:
        if et < 0 or es < 0 or es + ew > aw or et + 2 * eh > ah:
            continue
        op_idx = atlas_idx[et : et + eh, es : es + ew]
        cl_idx = atlas_idx[et + eh : et + 2 * eh, es : es + ew]
        same = (op_idx == cl_idx) & (cl_idx > 0)
        if np.any(same):
            dn = float(np.max(np.abs(atlas_nrm[et : et + eh, es : es + ew][same] - atlas_nrm[et + eh : et + 2 * eh, es : es + ew][same])))
            da = float(np.max(np.abs(atlas_ao[et : et + eh, es : es + ew][same] - atlas_ao[et + eh : et + 2 * eh, es : es + ew][same])))
            max_eye_nrm_diff = max(max_eye_nrm_diff, dn)
            max_eye_ao_diff = max(max_eye_ao_diff, da)
    assert max_eye_nrm_diff == 0.0 and max_eye_ao_diff == 0.0, (
        f"{species}/{view} eye transfer diff nrm={max_eye_nrm_diff} ao={max_eye_ao_diff}"
    )

    # Save V5 atlas outputs
    Image.fromarray(atlas_alb, mode="RGBA").save(out_dir / f"{view}_atlas_albedo_v5.png")
    np.save(out_dir / f"{view}_atlas_normal_v5.npy", atlas_nrm.astype(np.float32))
    Image.fromarray(_encode_nrm_rgba(atlas_nrm, opaque), mode="RGBA").save(out_dir / f"{view}_atlas_normal_v5.png")
    np.save(out_dir / f"{view}_atlas_ao_v5.npy", atlas_ao.astype(np.float32))
    np.save(out_dir / f"{view}_atlas_mat_v5.npy", atlas_mat.astype(np.uint8))

    dbg = _render_border_debug(
        vanilla_atlas,
        atlas_alb,
        atlas_nrm,
        opaque,
        case_a_atlas,
        case_b_atlas,
        open_eye_mask & opaque,
        closed_eye_mask & opaque,
        non_f0_cell_mask,
        species,
        view,
    )
    dbg.save(out_dir / f"{view}_atlas_border_debug.png")

    report = {
        "species": species,
        "view": view,
        "opaque_atlas_px": int(opaque.sum()),
        "f0_covered_px": int((f0_cov & opaque).sum()),
        "coverage_pct": round(cov_pct, 2),
        "nz_min": round(nz_min, 4),
        "ao_range": [round(ao_min, 4), round(ao_max, 4)],
        "border_f0_case_a_lit_selout_px": int(f0_border_stats.get("case_a_lit_selout_px", 0)),
        "border_f0_case_b_shadow_lifted_px": int(f0_border_stats.get("case_b_shadow_lifted_px", 0)),
        "border_atlas_case_a_lit_selout_px": atlas_case_a_total,
        "border_atlas_case_b_shadow_lifted_px": atlas_case_b_total,
        "ncec_eye_rects": len(eye_rects),
        "ncec_eye_delta_px": eye_delta_total,
        "ncec_eye_promoted_px": eye_promoted_px,
        "ncec_eye_identical_copied_px": eye_identical_copied_px,
        "max_eye_identical_nrm_diff": max_eye_nrm_diff,
        "max_eye_identical_ao_diff": max_eye_ao_diff,
        "ncec_body_cells_processed": body_cells_processed,
        "remaining_non_ncec_islands": rem_islands,
        "multi_mc_contact_ao_px": multi_mc_ao_px,
    }
    (out_dir / f"{view}_atlas_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
