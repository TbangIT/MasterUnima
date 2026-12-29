#!/usr/bin/env python3
"""
Workstream C2 — Anatomical Part-Separated Normal Map & Shadow-Conditioned Sculptor (V2).

Addresses all 4 V1 structural flaws:
  1. Fine, isolated anatomical sub-part segmentation (split by MCSS part_id, material_id,
     de-shaded albedo color region, AND internal pixel-art outline seams mat == 6).
     Zero cross-part normal smoothing so every limb, neck, armor plate, whisker, wing,
     and belly sits on a distinct 3D plane with crisp contour roll-off.
  2. Low-res 2D pixel-adapted 3D shape priors per anatomical class:
       - Samurott hard armor plates & helmet: convex beveled plate / ridge profile
       - Samurott whiskers: raised foreground cylindrical ribbons
       - Charizard semi-open front wing membranes: recessed concave folded planes (L vs R)
       - Charizard back outer wing: angled outer wing-back plane with upper bone ridge
       - Elongated limbs / neck / tail / wing-bones: PCA-oriented 3D cylinders
       - Broad volumes (belly, chest, torso, head): full 3D parametric ellipsoid + EDT roll-off
  3. Strong per-part shadow-map conditioning (weight ~0.55) calibrated against canonical
     top-front light L_cal (informed by Workstream B2 shadow_match_summary.json).
  4. Separate Contact & Cast-Shadow AO Map (<view>_ao_v2.npy in [0.35, 1.0]) fusing
     MCSS z_order overhang occlusion + BW concave deep-shadow pockets + B2 3D cast shadows.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    label,
    map_coordinates,
    shift,
    sobel,
    zoom,
)

# Reuse shared constants & helpers from V1
from deshade_and_normal import (
    ATLAS_MAT_ALPHA,
    EXTRACTED_DIR,
    MAT_CLAW,
    MAT_EMISSIVE,
    MAT_EYE,
    MAT_HARD_ARMOR,
    MAT_ORGANIC,
    MAT_OUTLINE,
    MAT_TRANSPARENT,
    MODEL3D_DIR,
    OUT_DIR,
    SPECIES_LIST,
    VIEWS,
    align_3d_to_2d,
    build_normal_atlas,
    compute_3d_to_2d_transform,
    encode_normal_png,
    masked_gaussian,
    normalize_vectors,
)

# 4-connectivity structure so diagonal pixels don't leak across 1px pixel-art outlines
CONN4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)

# Canonical flat albedo colors from V1 de-shader (for semantic sub-part recognition)
COLOR_SAM_WHISKER = np.array([248, 248, 250], dtype=np.int32)
COLOR_SAM_CHEST = np.array([131, 164, 164], dtype=np.int32)
COLOR_SAM_BLUE = np.array([32, 90, 156], dtype=np.int32)
COLOR_SAM_ARMOR = np.array([202, 182, 112], dtype=np.int32)

COLOR_CHAR_ORANGE = np.array([238, 131, 41], dtype=np.int32)
COLOR_CHAR_CREAM = np.array([238, 222, 123], dtype=np.int32)
COLOR_CHAR_TEAL = np.array([32, 115, 148], dtype=np.int32)


def _color_match(rgb: np.ndarray, ref: np.ndarray, tol: int = 8) -> bool:
    return int(np.abs(rgb.astype(np.int32) - ref).max()) <= tol


def segment_anatomical_subparts(
    part_id: np.ndarray,
    mat_map: np.ndarray,
    albedo_rgb: np.ndarray,
    valid: np.ndarray,
) -> Tuple[np.ndarray, Dict[int, Dict]]:
    """
    Strictly decompose non-outline foreground pixels into isolated anatomical sub-parts
    bounded by:
      - MCSS part_id changes
      - semantic material_id changes
      - flat de-shaded albedo color changes (e.g. belly vs orange torso, teal wing vs orange rim)
      - internal pixel-art outline seams (mat_map == MAT_OUTLINE) using 4-connectivity
    Returns:
      subpart_id: int32[H, W], 0 for background/outline, 1..K for isolated sub-parts
      meta: dict mapping sid -> metadata dict
    """
    H, W = valid.shape
    non_out = valid & (mat_map != MAT_OUTLINE)

    # Map unique albedo RGBs on non-outline pixels to integer color IDs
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

    # Composite key for strict anatomical separation
    comp_key = (
        part_id.astype(np.int64) * 10000
        + mat_map.astype(np.int64) * 100
        + color_id.astype(np.int64)
    ) * non_out.astype(np.int64)

    subpart_id = np.zeros((H, W), dtype=np.int32)
    raw_meta: Dict[int, Dict] = {}
    next_sid = 1

    for k in np.unique(comp_key[non_out]):
        mask_k = comp_key == k
        lbl, n_cc = label(mask_k, structure=CONN4)
        for cc in range(1, n_cc + 1):
            cmask = lbl == cc
            ys, xs = np.where(cmask)
            y0, x0 = int(ys[0]), int(xs[0])
            subpart_id[cmask] = next_sid
            raw_meta[next_sid] = {
                "part_id": int(part_id[y0, x0]),
                "mat_id": int(mat_map[y0, x0]),
                "color_id": int(color_id[y0, x0]),
                "rgb": id_to_rgb[int(color_id[y0, x0])],
                "area": int(len(ys)),
            }
            next_sid += 1

    # Absorb tiny 1-2px noise fragments (except eyes/claws/emissive) into nearest same-(part_id, mat_id, color_id) sibling
    for sid, info in list(raw_meta.items()):
        if info["area"] <= 2 and info["mat_id"] in (MAT_ORGANIC, MAT_HARD_ARMOR):
            # Find sibling sub-parts with same (part_id, mat_id, color_id) and area >= 4
            siblings = [
                s2
                for s2, i2 in raw_meta.items()
                if s2 != sid
                and i2["area"] >= 4
                and i2["part_id"] == info["part_id"]
                and i2["mat_id"] == info["mat_id"]
                and i2["color_id"] == info["color_id"]
            ]
            if siblings:
                sib_mask = np.isin(subpart_id, siblings)
                _, idx = distance_transform_edt(~sib_mask, return_indices=True)
                frag_mask = subpart_id == sid
                ys, xs = np.where(frag_mask)
                target_sid = int(subpart_id[idx[0, ys[0], xs[0]], idx[1, ys[0], xs[0]]])
                subpart_id[frag_mask] = target_sid
                raw_meta[target_sid]["area"] += info["area"]
                del raw_meta[sid]

    # Re-index sub-part IDs contiguously 1..K and compute full geometry stats
    final_subpart = np.zeros((H, W), dtype=np.int32)
    final_meta: Dict[int, Dict] = {}
    new_id = 1
    for old_sid in sorted(raw_meta.keys()):
        pmask = subpart_id == old_sid
        if not pmask.any():
            continue
        ys, xs = np.where(pmask)
        area = int(len(ys))
        cy, cx = float(ys.mean()), float(xs.mean())
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())

        # PCA orientation & aspect ratio
        if area >= 6:
            pts = np.stack([xs - cx, ys - cy], axis=-1).astype(np.float64)
            cov = (pts.T @ pts) / max(area - 1, 1)
            evals, evecs = np.linalg.eigh(cov)
            # Largest eigenvalue is index 1
            lam_min = max(float(evals[0]), 0.25)
            lam_maj = max(float(evals[1]), lam_min)
            aspect = math.sqrt(lam_maj / lam_min)
            maj_vec = evecs[:, 1].astype(np.float32)  # (ux, uy) in image coords
            min_vec = evecs[:, 0].astype(np.float32)  # (vx, vy)
            rad_maj = max(math.sqrt(lam_maj) * 1.9, 1.5)
            rad_min = max(math.sqrt(lam_min) * 1.9, 1.2)
        else:
            aspect = 1.0
            maj_vec = np.array([1.0, 0.0], dtype=np.float32)
            min_vec = np.array([0.0, 1.0], dtype=np.float32)
            rad_maj = max((x_max - x_min + 1) * 0.5, 1.2)
            rad_min = max((y_max - y_min + 1) * 0.5, 1.2)

        edt = distance_transform_edt(pmask).astype(np.float32)
        max_edt = float(edt.max())

        final_subpart[pmask] = new_id
        info = raw_meta[old_sid]
        final_meta[new_id] = {
            "sid": new_id,
            "part_id": info["part_id"],
            "mat_id": info["mat_id"],
            "rgb": info["rgb"],
            "area": area,
            "cx": cx,
            "cy": cy,
            "bbox": [x_min, y_min, x_max, y_max],
            "aspect": aspect,
            "maj_vec": maj_vec,
            "min_vec": min_vec,
            "rad_maj": rad_maj,
            "rad_min": rad_min,
            "max_edt": max_edt,
        }
        new_id += 1

    return final_subpart, final_meta


def classify_subpart_shape(
    info: Dict,
    species: str,
    view: str,
    sprite_cx: float,
    sprite_cy: float,
) -> str:
    """Assign a 3D anatomical shape prior to each isolated sub-part."""
    mat_id = info["mat_id"]
    rgb = info["rgb"]
    area = info["area"]
    aspect = info["aspect"]
    max_edt = info["max_edt"]
    cx, cy = info["cx"], info["cy"]

    if mat_id == MAT_EYE:
        return "EYE"
    if mat_id == MAT_EMISSIVE:
        return "EMISSIVE"
    if mat_id == MAT_CLAW:
        return "CLAW"
    if mat_id == MAT_HARD_ARMOR:
        return "HARD_ARMOR"

    # Organic material sub-classifications by species & anatomy
    if species == "samurott":
        if _color_match(rgb, COLOR_SAM_WHISKER):
            return "WHISKER_RIBBON"
        if _color_match(rgb, COLOR_SAM_CHEST) and area >= 25:
            return "OVOID_VOLUME"
        if aspect >= 1.75 or (max_edt <= 4.2 and area >= 10):
            return "CYLINDER_LIMB"
        return "OVOID_VOLUME"

    if species == "charizard":
        if _color_match(rgb, COLOR_CHAR_TEAL):
            if view == "front":
                return "WING_MEMBRANE_FRONT_L" if cx < sprite_cx else "WING_MEMBRANE_FRONT_R"
            return "WING_MEMBRANE_BACK"
        if _color_match(rgb, COLOR_CHAR_CREAM):
            # Large belly vs elongated tail underside
            if aspect >= 2.1 and area < 260:
                return "CYLINDER_LIMB"
            return "OVOID_VOLUME"
        if _color_match(rgb, COLOR_CHAR_ORANGE):
            # Back view outer left wing membrane (upper-left broad wing surface)
            if view == "back" and cx < sprite_cx - 6.0 and cy < sprite_cy + 4.0 and area >= 90:
                return "WING_BACK_OUTER_L"
            if aspect >= 1.80 or (max_edt <= 3.8 and area >= 8):
                return "CYLINDER_LIMB"
            return "OVOID_VOLUME"

    return "CYLINDER_LIMB" if aspect >= 1.8 else "OVOID_VOLUME"


def compute_edt_bevel_normals(
    pmask: np.ndarray,
    z_bias: float = 0.70,
    max_radius: float = 8.0,
    power: float = 0.5,
    smooth_sigma: float = 0.75,
) -> np.ndarray:
    """
    Compute crisp per-part EDT height-field normals strictly inside pmask.
    power=0.5 -> spherical dome; power=0.72 -> crisp beveled armor plate.
    """
    H, W = pmask.shape
    out = np.zeros((H, W, 3), dtype=np.float32)
    out[..., 2] = 1.0
    if not pmask.any():
        return out

    dist = distance_transform_edt(pmask).astype(np.float32)
    local_max = max(float(dist.max()), 1.2)
    radius = min(local_max, max_radius)
    u = np.clip(dist / radius, 0.0, 1.0)
    height = np.power(np.clip(1.0 - (1.0 - u) ** 2, 0.0, 1.0), power) * pmask.astype(np.float32)
    if smooth_sigma > 0.0:
        height = gaussian_filter(height, sigma=smooth_sigma, mode="constant", cval=0.0)

    gx = sobel(height, axis=1) / 8.0
    gy = sobel(height, axis=0) / 8.0

    # +Nx right, +Ny up (image +y is down)
    out[..., 0] = -gx
    out[..., 1] = gy
    out[..., 2] = z_bias
    out = normalize_vectors(out)
    out[~pmask] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return out


def compute_subpart_anatomical_normal(
    pmask: np.ndarray,
    info: Dict,
    shape_type: str,
    n3d_aligned: np.ndarray,
    mask_3d: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
) -> np.ndarray:
    """
    Synthesize crisp, low-res-pixel-adapted 3D normals for a single isolated sub-part.
    """
    H, W = pmask.shape
    ys, xs = np.where(pmask)
    area = info["area"]
    cx, cy = info["cx"], info["cy"]
    max_edt = info["max_edt"]

    # Local 3D reference macro orientation (averaged softly over this part's 3D overlap so
    # adjacent 3D parts never smear into this part!)
    ov3d = pmask & mask_3d
    has_3d = int(ov3d.sum()) >= max(4, int(area * 0.25))
    if has_3d:
        mean_n3d = normalize_vectors(n3d_aligned[ov3d].mean(axis=0, keepdims=True))[0]
        # Keep macro tilt moderate so 3D pose mismatch never flips a part away from camera
        mean_n3d[2] = max(float(mean_n3d[2]), 0.55)
        mean_n3d = mean_n3d / max(float(np.linalg.norm(mean_n3d)), 1e-8)
    else:
        mean_n3d = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # Local PCA coordinates (s = along major axis, t = across minor axis)
    dx = (xs - cx).astype(np.float32)
    dy = (ys - cy).astype(np.float32)
    ux, uy = float(info["maj_vec"][0]), float(info["maj_vec"][1])
    vx, vy = float(info["min_vec"][0]), float(info["min_vec"][1])
    s_norm = np.clip((dx * ux + dy * uy) / max(info["rad_maj"], 1.5), -0.92, 0.92)
    t_norm = np.clip((dx * vx + dy * vy) / max(info["rad_min"], 1.2), -0.92, 0.92)

    n_part = np.zeros((len(ys), 3), dtype=np.float32)

    if shape_type == "EYE":
        dn = compute_edt_bevel_normals(pmask, z_bias=0.88, max_radius=3.0, power=0.5, smooth_sigma=0.5)
        eye_tilt = np.array([0.0, -0.15, 0.988], dtype=np.float32)
        n_part = normalize_vectors(0.60 * dn[ys, xs] + 0.40 * eye_tilt[None, :])

    elif shape_type == "EMISSIVE":
        dn = compute_edt_bevel_normals(pmask, z_bias=1.20, max_radius=5.0, power=0.5, smooth_sigma=0.8)
        n_part = dn[ys, xs]

    elif shape_type == "CLAW":
        dn = compute_edt_bevel_normals(pmask, z_bias=0.52, max_radius=3.5, power=0.65, smooth_sigma=0.5)
        n_part = dn[ys, xs]

    elif shape_type == "HARD_ARMOR":
        # Crisp beveled hard plate: pronounced medial ridge + sharp edge bevel
        rad = min(max(max_edt * 1.15, 2.2), 7.0)
        dn = compute_edt_bevel_normals(pmask, z_bias=0.48, max_radius=rad, power=0.72, smooth_sigma=0.55)
        # Mild parametric plate camber along PCA axes (gives continuous specular roll across plate)
        nx_cam = 0.38 * (s_norm * ux + t_norm * vx)
        ny_cam = -0.38 * (s_norm * uy + t_norm * vy)
        nz_cam = np.sqrt(np.clip(1.0 - nx_cam**2 - ny_cam**2, 0.16, 1.0))
        n_cam = np.stack([nx_cam, ny_cam, nz_cam], axis=-1)
        # Blend crisp EDT bevel (68%) + plate camber (18%) + macro 3D plate orientation (14%)
        n_part = normalize_vectors(0.68 * dn[ys, xs] + 0.18 * n_cam + 0.14 * mean_n3d[None, :])

    elif shape_type in ("WING_MEMBRANE_FRONT_L", "WING_MEMBRANE_FRONT_R", "WING_MEMBRANE_BACK"):
        # Semi-open wing membrane: tilted folded plane + gentle concave cup + crisp recessed edge bevel
        if shape_type == "WING_MEMBRANE_FRONT_L":
            # Viewer's left wing angled back-and-left -> inner teal membrane faces inward-right & slightly up
            plane_n = np.array([0.40, 0.16, 0.90], dtype=np.float32)
        elif shape_type == "WING_MEMBRANE_FRONT_R":
            # Viewer's right wing angled back-and-right -> inner teal membrane faces inward-left & slightly up
            plane_n = np.array([-0.40, 0.16, 0.90], dtype=np.float32)
        else:
            # Back-view right-wing inner teal sliver
            plane_n = np.array([0.52, 0.12, 0.84], dtype=np.float32)
        plane_n /= np.linalg.norm(plane_n)

        # Gentle concave cup curvature (inverted subtle parabolic camber toward the wing center)
        x_span = max(float(xs.max() - xs.min()), 2.0) * 0.5
        y_span = max(float(ys.max() - ys.min()), 2.0) * 0.5
        nx_cup = -0.22 * np.clip(dx / x_span, -1.0, 1.0)
        ny_cup = +0.20 * np.clip(dy / y_span, -1.0, 1.0)  # concave: top points slightly down, bottom slightly up
        cup_vec = np.stack([nx_cup, ny_cup, np.zeros_like(nx_cup)], axis=-1)

        # Crisp edge bevel right at the membrane border so it visually separates from the orange wing-bone
        dn_edge = compute_edt_bevel_normals(pmask, z_bias=0.95, max_radius=3.5, power=0.5, smooth_sigma=0.6)
        n_part = normalize_vectors(0.62 * plane_n[None, :] + 0.22 * (plane_n[None, :] + cup_vec) + 0.16 * dn_edge[ys, xs])

    elif shape_type == "WING_BACK_OUTER_L":
        # Charizard back view: outer orange back of left wing angled back-and-left with upper bone ridge
        plane_n = np.array([-0.34, 0.24, 0.91], dtype=np.float32)
        plane_n /= np.linalg.norm(plane_n)
        dn = compute_edt_bevel_normals(pmask, z_bias=0.68, max_radius=5.5, power=0.55, smooth_sigma=0.75)
        n_part = normalize_vectors(0.55 * plane_n[None, :] + 0.45 * dn[ys, xs])

    elif shape_type == "WHISKER_RIBBON":
        # Foreground sculpted whisker ribbons: strong cylindrical cross-section + crisp edge separation
        rad = min(max(max_edt * 1.1, 2.0), 5.0)
        dn = compute_edt_bevel_normals(pmask, z_bias=0.45, max_radius=rad, power=0.5, smooth_sigma=0.55)
        # Slight upward-forward ribbon tilt so whiskers catch key light cleanly in front of neck
        ribbon_bias = np.array([0.0, 0.12, 0.99], dtype=np.float32)
        n_part = normalize_vectors(0.82 * dn[ys, xs] + 0.18 * ribbon_bias[None, :])

    elif shape_type == "CYLINDER_LIMB":
        # True 3D cylindrical normal: strong cross-sectional curvature perpendicular to limb axis
        # + gentle longitudinal curvature + crisp EDT contour roll-off!
        rad = min(max(max_edt * 1.15, 2.2), 6.5)
        dn = compute_edt_bevel_normals(pmask, z_bias=0.50, max_radius=rad, power=0.5, smooth_sigma=0.65)
        # Cylindrical parametric component: strong along minor axis (t_norm), weak along major axis (s_norm)
        nx_cyl = 0.62 * (t_norm * vx) + 0.18 * (s_norm * ux)
        ny_cyl = -0.62 * (t_norm * vy) - 0.18 * (s_norm * uy)
        nz_cyl = np.sqrt(np.clip(1.0 - nx_cyl**2 - ny_cyl**2, 0.18, 1.0))
        n_cyl = np.stack([nx_cyl, ny_cyl, nz_cyl], axis=-1)
        n_part = normalize_vectors(0.58 * dn[ys, xs] + 0.28 * n_cyl + 0.14 * mean_n3d[None, :])

    else:
        # OVOID_VOLUME: broad rounded volumes (Charizard belly, Samurott chest, head, torso)
        # Combine continuous parametric ellipsoid normal (no flat interior plateau!) + EDT contour roll-off
        nx_ov = 0.68 * (s_norm * ux + t_norm * vx)
        ny_ov = -0.68 * (s_norm * uy + t_norm * vy)
        nz_ov = np.sqrt(np.clip(1.0 - nx_ov**2 - ny_ov**2, 0.18, 1.0))
        n_ov = np.stack([nx_ov, ny_ov, nz_ov], axis=-1)

        rad = min(max(max_edt * 0.95, 3.0), 9.0)
        dn = compute_edt_bevel_normals(pmask, z_bias=0.55, max_radius=rad, power=0.5, smooth_sigma=0.80)

        # Blend: 46% parametric ovoid + 38% crisp EDT contour roll-off + 16% macro 3D orientation
        n_part = normalize_vectors(0.46 * n_ov + 0.38 * dn[ys, xs] + 0.16 * mean_n3d[None, :])

    return n_part


def compute_calibrated_light(
    n_anat: np.ndarray,
    shadow_map: np.ndarray,
    mat_map: np.ndarray,
    b2_view_info: Dict,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Derive the canonical calibration light L_cal in camera space, guided by Workstream B2's
    matched 3D sun direction and refined over the canonical top-front hemisphere
    (elevation in [25°, 58°], azimuth in [-52°, +52°]) to best track the BW shadow map.
    """
    struct = (mat_map == MAT_ORGANIC) | (mat_map == MAT_HARD_ARMOR) | (mat_map == MAT_CLAW)
    s_smooth = masked_gaussian(shadow_map, struct, sigma=1.2)
    N = n_anat[struct]
    y = s_smooth[struct]
    y_c = y - float(y.mean())
    y_norm = float(np.linalg.norm(y_c)) + 1e-8

    # B2 camera-relative prior direction
    cam_az = float(b2_view_info["camera"]["az"])
    sun_az = float(b2_view_info["best_sun_az"])
    sun_el = float(b2_view_info["best_sun_el"])
    d_az_b2 = ((sun_az - cam_az + 180.0) % 360.0) - 180.0
    d_az_b2 = float(np.clip(d_az_b2, -52.0, 52.0))
    el_b2 = float(np.clip(sun_el - float(b2_view_info["camera"]["el"]), 25.0, 55.0))

    # Search canonical top-front hemisphere with mild prior pull toward B2 matched light
    az_grid = np.linspace(-52.0, 52.0, 53)
    el_grid = np.linspace(25.0, 58.0, 34)
    az_m, el_m = np.meshgrid(np.radians(az_grid), np.radians(el_grid))
    L_cand = np.stack(
        [np.cos(el_m) * np.sin(az_m), np.sin(el_m), np.cos(el_m) * np.cos(az_m)],
        axis=-1,
    ).reshape(-1, 3).astype(np.float32)

    dots = N @ L_cand.T
    dots_c = dots - dots.mean(axis=0, keepdims=True)
    corrs = (y_c @ dots_c) / (y_norm * np.linalg.norm(dots_c, axis=0) + 1e-8)

    # Mild angular regularization toward B2 prior (keeps canonical top-front consistency)
    az_flat = np.degrees(az_m).reshape(-1)
    el_flat = np.degrees(el_m).reshape(-1)
    prior_pen = 0.0004 * (((az_flat - d_az_b2) / 30.0) ** 2 + ((el_flat - el_b2) / 20.0) ** 2)
    best_idx = int(np.argmax(corrs - prior_pen))
    L_cal = L_cand[best_idx]
    az_deg = float(az_flat[best_idx])
    el_deg = float(el_flat[best_idx])
    r_pre = float(corrs[best_idx])
    return L_cal, az_deg, el_deg, r_pre


def condition_normals_per_subpart(
    n_anat: np.ndarray,
    subpart_id: np.ndarray,
    subpart_meta: Dict[int, Dict],
    shadow_map: np.ndarray,
    mat_map: np.ndarray,
    valid: np.ndarray,
    L_cal: np.ndarray,
    corrector_weight: float = 0.56,
) -> np.ndarray:
    """
    Strongly condition each isolated sub-part's 3D normals against its own interior-smoothed
    BW shadow map along L_cal's tangent plane, with ZERO cross-part smoothing.
    Outlines (mat == MAT_OUTLINE) inherit from their nearest non-outline neighbor.
    """
    H, W = valid.shape
    struct = (mat_map == MAT_ORGANIC) | (mat_map == MAT_HARD_ARMOR) | (mat_map == MAT_CLAW)

    # Global linear fit of shadow_map vs dot(n_anat, L_cal) over structural pixels
    ndotl_all = np.sum(n_anat * L_cal[None, None, :], axis=-1)
    s_struct_sm = masked_gaussian(shadow_map, struct, sigma=1.15)
    A = np.column_stack([ndotl_all[struct], np.ones(int(struct.sum()), dtype=np.float32)])
    ab, _, _, _ = np.linalg.lstsq(A, s_struct_sm[struct], rcond=None)
    alpha, beta = float(ab[0]), float(ab[1])
    # Ensure positive slope so brighter shadow_map always tilts normal TOWARD L_cal
    alpha = max(alpha, 0.35)

    n_out = n_anat.copy()

    for sid, info in subpart_meta.items():
        pmask = subpart_id == sid
        mat_id = info["mat_id"]
        if mat_id not in (MAT_ORGANIC, MAT_HARD_ARMOR, MAT_CLAW):
            continue

        # Smooth shadow_map STRICTLY inside this isolated sub-part (removes 1px dithering, zero bleed!)
        if info["area"] >= 6:
            s_part = masked_gaussian(shadow_map, pmask, sigma=1.15)
        else:
            s_part = shadow_map

        n_p = n_anat[pmask]  # (K, 3)
        ndotl_p = n_p @ L_cal  # (K,)
        s_pred = alpha * ndotl_p + beta
        delta_s = np.clip(s_part[pmask] - s_pred, -0.90, 0.90)

        # Tangent projection of L_cal onto local tangent plane of n_p
        l_tan = L_cal[None, :] - ndotl_p[:, None] * n_p
        l_tan = normalize_vectors(l_tan)

        # Slightly stronger weight on large organic volumes & hard armor so macro shading locks in cleanly
        w_part = corrector_weight
        if mat_id == MAT_HARD_ARMOR:
            w_part = corrector_weight * 1.05

        n_corr = normalize_vectors(n_p + (w_part * delta_s[:, None]) * l_tan)
        n_out[pmask] = n_corr

        # Gentle interior-only smoothing strictly inside pmask (ZERO cross-part bleed!)
        if info["area"] >= 8:
            sm_p = masked_gaussian(n_out, pmask, sigma=0.65)
            n_out[pmask] = normalize_vectors(sm_p[pmask])

    # Assign outline pixels (mat == MAT_OUTLINE) from their nearest non-outline interior pixel
    non_out = valid & (mat_map != MAT_OUTLINE)
    out_mask = valid & (mat_map == MAT_OUTLINE)
    if out_mask.any() and non_out.any():
        _, nearest_idx = distance_transform_edt(~non_out, return_indices=True)
        n_out[out_mask] = n_out[nearest_idx[0][out_mask], nearest_idx[1][out_mask]]

    # Enforce Nz >= 0.30 and unit length on all foreground pixels
    n_out[..., 2] = np.maximum(n_out[..., 2], 0.30)
    n_out = normalize_vectors(n_out)
    n_out[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return n_out


def align_3d_shadow_to_2d(
    sh3d: np.ndarray,
    ref_mask: np.ndarray,
    valid_2d: np.ndarray,
    shadow_2d: np.ndarray | None = None,
    struct_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align Workstream B2's 256x256 3D matched shadow map using the exact same guarded transform."""
    H, W = valid_2d.shape
    sy, sx, ty, tx, _, is_override = compute_3d_to_2d_transform(
        ref_mask, valid_2d, sh3d=sh3d, shadow_2d=shadow_2d, struct_mask=struct_mask
    )

    if not is_override:
        ys2, xs2 = np.where(valid_2d)
        y2_0, y2_1 = int(ys2.min()), int(ys2.max()) + 1
        x2_0, x2_1 = int(xs2.min()), int(xs2.max()) + 1
        h2, w2 = y2_1 - y2_0, x2_1 - x2_0

        ys3, xs3 = np.where(ref_mask)
        y3_0, y3_1 = int(ys3.min()), int(ys3.max()) + 1
        x3_0, x3_1 = int(xs3.min()), int(xs3.max()) + 1

        crop_s = sh3d[y3_0:y3_1, x3_0:x3_1].astype(np.float32)
        crop_m = ref_mask[y3_0:y3_1, x3_0:x3_1].astype(np.float32)
        zy, zx = h2 / crop_m.shape[0], w2 / crop_m.shape[1]

        m_res = zoom(crop_m, (zy, zx), order=1)[:h2, :w2]
        s_res = zoom(crop_s * crop_m, (zy, zx), order=1)[:h2, :w2]
        s_res = np.where(m_res > 0.25, s_res / np.maximum(m_res, 0.25), 1.0)

        aligned_s = np.ones((H, W), dtype=np.float32)
        aligned_m = np.zeros((H, W), dtype=bool)
        aligned_s[y2_0:y2_1, x2_0:x2_1] = np.clip(s_res, 0.0, 1.0)
        aligned_m[y2_0:y2_1, x2_0:x2_1] = m_res > 0.45
        return aligned_s, aligned_m

    cy_vec = (np.arange(H, dtype=np.float32) - ty) / max(sy, 1e-6)
    cx_vec = (np.arange(W, dtype=np.float32) - tx) / max(sx, 1e-6)
    gy, gx = np.meshgrid(cy_vec, cx_vec, indexing="ij")

    ref_m_f = ref_mask.astype(np.float32)
    m_res = map_coordinates(ref_m_f, [gy, gx], order=1, mode="constant", cval=0.0)
    s_num = map_coordinates(sh3d.astype(np.float32) * ref_m_f, [gy, gx], order=1, mode="constant", cval=0.0)
    s_res = np.where(m_res > 0.25, s_num / np.maximum(m_res, 0.25), 1.0)

    aligned_s = np.clip(s_res, 0.0, 1.0).astype(np.float32)
    aligned_m = m_res > 0.45
    return aligned_s, aligned_m


def compute_contact_and_cast_ao(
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
    Compute per-pixel Contact & Cast-Shadow AO Map in [0.35, 1.0] (1.0 = unoccluded):
      1. MCSS z_order overhang contact shadow (1..3px soft occlusion on lower-z parts adjacent
         to or underneath higher-z foreground parts, biased along -L_cal).
      2. Concave deep-shadow pockets from BW shadow_map.npy (near internal creases/boundaries).
      3. Workstream B2 aligned 3D cast-shadow cue (3d_shadow_matched.npy).
    """
    H, W = valid.shape
    # Build z_order map per pixel
    pid_to_z = {int(p["id"]): int(p["z_order"]) for p in manifest.get("parts", [])}
    z_map = np.full((H, W), -1, dtype=np.int32)
    for pid, zv in pid_to_z.items():
        z_map[part_id == pid] = zv

    # 1. MCSS z_order overhang contact shadow
    # Light comes from (Lx, Ly) in normal coords -> image cast direction is (-Lx, +Ly)
    cast_dx = float(-L_cal[0])
    cast_dy = float(L_cal[1])  # +Ly (top light) casts shadows DOWN (+y in image coords)
    cast_norm = max(math.hypot(cast_dx, cast_dy), 1e-4)
    cast_dx /= cast_norm
    cast_dy /= cast_norm

    occ_z = np.zeros((H, W), dtype=np.float32)
    out_mask = valid & (mat_map == MAT_OUTLINE)
    # Real overlapping part boundaries have an outline crease nearby; smooth internal
    # MCSS articulation seams (e.g. mid-tail) have no outline between segments.
    near_outline = binary_dilation(out_mask, iterations=2)

    uniq_z = sorted([z for z in np.unique(z_map[valid]) if z >= 0])
    for zv in uniq_z:
        fg_mask = (z_map > zv) & valid
        bg_mask = (z_map == zv) & valid
        if not fg_mask.any() or not bg_mask.any():
            continue
        # Only cast strong overhang shadows from foreground pixels that border a real seam/outline
        fg_edge = fg_mask & near_outline
        if not fg_edge.any():
            continue
        # Symmetric 1-2px contact crease
        d1 = binary_dilation(fg_edge, iterations=1) & bg_mask & near_outline
        d2 = binary_dilation(fg_edge, iterations=2) & bg_mask & binary_dilation(out_mask, iterations=3)
        # Directional overhang shadow shifted 1..3px along cast direction
        sh1 = (shift(fg_edge.astype(np.float32), shift=(cast_dy * 1.2, cast_dx * 1.2), order=1, mode="constant", cval=0.0) > 0.35) & bg_mask
        sh2 = (shift(fg_edge.astype(np.float32), shift=(cast_dy * 2.4, cast_dx * 2.4), order=1, mode="constant", cval=0.0) > 0.35) & bg_mask
        sh3 = (shift(fg_edge.astype(np.float32), shift=(cast_dy * 3.5, cast_dx * 3.5), order=1, mode="constant", cval=0.0) > 0.35) & bg_mask

        occ_local = (
            0.28 * d1.astype(np.float32)
            + 0.14 * d2.astype(np.float32)
            + 0.28 * sh1.astype(np.float32)
            + 0.20 * sh2.astype(np.float32)
            + 0.12 * sh3.astype(np.float32)
        )
        occ_z[bg_mask] = np.maximum(occ_z[bg_mask], np.clip(occ_local[bg_mask], 0.0, 0.85))

    # 2. Concave deep-shadow cue from BW shadow_map.npy
    struct = (mat_map == MAT_ORGANIC) | (mat_map == MAT_HARD_ARMOR) | (mat_map == MAT_CLAW)
    s_sm = masked_gaussian(shadow_map, struct, sigma=1.0)
    # Distance to internal outline creases (mat == MAT_OUTLINE)
    out_mask = valid & (mat_map == MAT_OUTLINE)
    dist_crease = distance_transform_edt(~out_mask).astype(np.float32)
    crease_prox = np.clip(1.0 - dist_crease / 5.0, 0.0, 1.0)
    # Deep shadow pixels (-0.30 and below) near creases or occluded zones
    deep_sh = np.clip((-s_sm - 0.18) / 0.65, 0.0, 1.0) * struct.astype(np.float32)
    occ_bw = deep_sh * (0.45 + 0.55 * crease_prox)

    # 3. B2 aligned 3D cast-shadow cue
    occ_3d = np.where(
        mask3d_aligned & valid,
        np.clip((0.62 - sh3d_aligned) / 0.55, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    # Fuse occlusion cues cleanly
    occ_total = np.clip(0.52 * occ_z + 0.36 * occ_bw + 0.24 * occ_3d, 0.0, 0.65)
    ao = (1.0 - occ_total).astype(np.float32)

    # Smooth AO lightly strictly inside each sub-part so contact shadows don't bleed onto foreground parts
    ao_sm = ao.copy()
    for sid, info in subpart_meta.items():
        pmask = subpart_id == sid
        if info["area"] >= 6:
            sm_p = masked_gaussian(ao, pmask, sigma=0.75)
            ao_sm[pmask] = sm_p[pmask]

    # Assign outline pixels from nearest non-outline neighbor
    non_out = valid & (mat_map != MAT_OUTLINE)
    if out_mask.any() and non_out.any():
        _, idx = distance_transform_edt(~non_out, return_indices=True)
        ao_sm[out_mask] = ao_sm[idx[0][out_mask], idx[1][out_mask]]

    # Emissive fire & crisp eyes stay fully unoccluded (1.0)
    ao_sm[(mat_map == MAT_EMISSIVE) | (mat_map == MAT_EYE)] = 1.0
    ao_sm[~valid] = 1.0
    ao_sm = np.clip(ao_sm, 0.35, 1.0).astype(np.float32)
    return ao_sm


def render_subparts_vis(
    subpart_id: np.ndarray,
    mat_map: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """High-contrast deterministic color visualization of isolated anatomical sub-parts."""
    H, W = valid.shape
    vis = np.zeros((H, W, 4), dtype=np.uint8)
    # Golden-angle HSV palette so adjacent IDs have distinct, vivid colors
    for sid in np.unique(subpart_id[subpart_id > 0]):
        hue = (sid * 0.61803398875) % 1.0
        sat = 0.72 + 0.20 * ((sid % 3) / 2.0)
        val = 0.85 if (sid % 2 == 0) else 0.96
        h6 = hue * 6.0
        i = int(h6) % 6
        f = h6 - int(h6)
        p = val * (1.0 - sat)
        q = val * (1.0 - f * sat)
        t = val * (1.0 - (1.0 - f) * sat)
        if i == 0:
            r, g, b = val, t, p
        elif i == 1:
            r, g, b = q, val, p
        elif i == 2:
            r, g, b = p, val, t
        elif i == 3:
            r, g, b = p, q, val
        elif i == 4:
            r, g, b = t, p, val
        else:
            r, g, b = val, p, q
        vis[subpart_id == sid] = (int(r * 255), int(g * 255), int(b * 255), 255)

    # Crisp dark outlines so separation is visually obvious
    vis[valid & (mat_map == MAT_OUTLINE)] = (20, 18, 28, 255)
    vis[~valid] = (0, 0, 0, 0)
    return vis


def render_ao_vis(ao_map: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Grayscale RGBA8 visualization of AO map (0.35..1.0 mapped to 0..255 for clear visual QC)."""
    H, W = valid.shape
    vis = np.zeros((H, W, 4), dtype=np.uint8)
    # Map [0.35, 1.0] -> [30, 255] so contact shadows read clearly at a glance
    g = np.clip(np.round(((ao_map - 0.35) / 0.65) * 225.0 + 30.0), 0, 255).astype(np.uint8)
    vis[..., 0] = g
    vis[..., 1] = g
    vis[..., 2] = g
    vis[valid, 3] = 255
    vis[~valid] = (0, 0, 0, 0)
    return vis


def process_view_v2(species: str, view: str, b2_summary: Dict) -> Dict:
    ext_dir = EXTRACTED_DIR / species
    m3d_dir = MODEL3D_DIR / species
    m3d_v2_dir = m3d_dir / "v2"
    v1_dir = OUT_DIR / species
    out_dir = v1_dir / "v2"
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
    mat_map = np.load(v1_dir / f"{view}_material_map.npy")
    n_v1 = np.load(v1_dir / f"{view}_normal_assembled.npy")
    v1_light = json.load(open(v1_dir / f"{view}_light_analysis.json"))

    valid = atlas_coords[..., 0] >= 0
    H, W = valid.shape
    yy, xx = np.mgrid[0:H, 0:W]
    sprite_cx = float(xx[valid].mean())
    sprite_cy = float(yy[valid].mean())

    # 1. Align 3D reference & 3D matched shadow to 2D sprite bbox
    n3d_aligned, _, mask_3d_aligned, _, iou_3d = align_3d_to_2d(
        ref_normal, ref_depth, ref_mask, ref_part_mat, valid
    )
    sh3d_aligned, mask3d_sh = align_3d_shadow_to_2d(sh3d_matched, ref_mask, valid)

    # 2. Fine, isolated anatomical sub-part segmentation
    subpart_id, subpart_meta = segment_anatomical_subparts(
        part_id, mat_map, albedo_rgba[..., :3], valid
    )

    # 3. Per-subpart 3D anatomical normal synthesis (zero cross-part bleed!)
    n_anat = np.zeros((H, W, 3), dtype=np.float32)
    n_anat[..., 2] = 1.0
    shape_counts: Dict[str, int] = {}

    for sid, info in subpart_meta.items():
        pmask = subpart_id == sid
        stype = classify_subpart_shape(info, species, view, sprite_cx, sprite_cy)
        info["shape_type"] = stype
        shape_counts[stype] = shape_counts.get(stype, 0) + 1
        n_p = compute_subpart_anatomical_normal(
            pmask, info, stype, n3d_aligned, mask_3d_aligned, yy, xx
        )
        n_anat[pmask] = n_p

    # 4. Calibrate canonical top-front light L_cal & strongly condition normals per sub-part
    b2_view_info = b2_summary["views"][view]
    L_cal, az_deg, el_deg, r_pre = compute_calibrated_light(
        n_anat, shadow_map, mat_map, b2_view_info
    )

    corrector_weight = 0.56
    n_v2 = condition_normals_per_subpart(
        n_anat,
        subpart_id,
        subpart_meta,
        shadow_map,
        mat_map,
        valid,
        L_cal,
        corrector_weight=corrector_weight,
    )

    # Verify strict unit-length & positive-Z invariants
    norms = np.linalg.norm(n_v2[valid], axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4), f"Non-unit normals in {species}/{view}"
    assert float(n_v2[valid, 2].min()) >= 0.299, f"Low Nz in {species}/{view}: {n_v2[valid, 2].min()}"

    # 5. Compute Contact & Cast-Shadow AO Map
    ao_v2 = compute_contact_and_cast_ao(
        part_id,
        subpart_id,
        subpart_meta,
        manifest,
        shadow_map,
        mat_map,
        valid,
        sh3d_aligned,
        mask3d_sh,
        L_cal,
    )
    assert float(ao_v2.min()) >= 0.349 and float(ao_v2.max()) <= 1.001

    # 6. Remap 1:1 back to 256x128 MCSS atlas
    atlas_v2_rgba = build_normal_atlas(atlas_idx, atlas_coords, valid, n_v2, mat_map, species)

    # 7. Quantitative V1 vs V2 correlation metrics against original BW shadow_map
    struct = (mat_map == MAT_ORGANIC) | (mat_map == MAT_HARD_ARMOR) | (mat_map == MAT_CLAW)
    L_v1 = np.array(v1_light["deduced_light_dir"], dtype=np.float32)
    r_v1_raw = float(np.corrcoef(n_v1[struct] @ L_v1, shadow_map[struct])[0, 1])
    r_v1_cal = float(np.corrcoef(n_v1[struct] @ L_cal, shadow_map[struct])[0, 1])
    r_v2_raw = float(np.corrcoef(n_v2[struct] @ L_cal, shadow_map[struct])[0, 1])
    s_smooth = masked_gaussian(shadow_map, struct, sigma=1.15)
    r_v2_smooth = float(np.corrcoef(n_v2[struct] @ L_cal, s_smooth[struct])[0, 1])

    # Also measure normal-field diversity (std of Nx, Ny) to prove genuine 3D curvature is preserved
    nx_std = float(n_v2[struct, 0].std())
    ny_std = float(n_v2[struct, 1].std())
    ao_mean = float(ao_v2[valid].mean())
    ao_p10 = float(np.percentile(ao_v2[valid], 10))

    # 8. Save all V2 outputs
    np.save(out_dir / f"{view}_subparts_v2.npy", subpart_id.astype(np.int32))
    Image.fromarray(render_subparts_vis(subpart_id, mat_map, valid), mode="RGBA").save(
        out_dir / f"{view}_subparts_v2_vis.png"
    )

    np.save(out_dir / f"{view}_normal_v2.npy", n_v2.astype(np.float32))
    Image.fromarray(encode_normal_png(n_v2, valid), mode="RGBA").save(
        out_dir / f"{view}_normal_v2.png"
    )

    np.save(out_dir / f"{view}_ao_v2.npy", ao_v2.astype(np.float32))
    Image.fromarray(render_ao_vis(ao_v2, valid), mode="RGBA").save(
        out_dir / f"{view}_ao_v2.png"
    )

    Image.fromarray(atlas_v2_rgba, mode="RGBA").save(out_dir / f"{view}_normal_atlas_v2.png")

    cal_report = {
        "species": species,
        "view": view,
        "L_cal": [round(float(x), 4) for x in L_cal],
        "L_cal_azimuth_deg": round(az_deg, 2),
        "L_cal_elevation_deg": round(el_deg, 2),
        "b2_best_match": b2_view_info["best_match"],
        "corrector_weight": corrector_weight,
        "subpart_count": len(subpart_meta),
        "shape_prior_counts": shape_counts,
        "iou_3d_2d": round(float(iou_3d), 4),
        "metrics": {
            "v1_pearson_r_raw_vs_v1_light": round(r_v1_raw, 4),
            "v1_pearson_r_raw_vs_L_cal": round(r_v1_cal, 4),
            "v2_pearson_r_pre_conditioning": round(r_pre, 4),
            "v2_pearson_r_raw_vs_L_cal": round(r_v2_raw, 4),
            "v2_pearson_r_smooth_vs_L_cal": round(r_v2_smooth, 4),
            "v2_nx_std": round(nx_std, 4),
            "v2_ny_std": round(ny_std, 4),
            "v2_nz_min": round(float(n_v2[valid, 2].min()), 4),
            "ao_mean": round(ao_mean, 4),
            "ao_p10": round(ao_p10, 4),
            "ao_min": round(float(ao_v2[valid].min()), 4),
        },
    }
    with open(out_dir / f"{view}_calibration_v2.json", "w") as f:
        json.dump(cal_report, f, indent=2)

    return cal_report


def main() -> None:
    print("=== Workstream C2: Anatomical Part-Separated Normal Map & AO Sculptor (V2) ===")
    for species in SPECIES_LIST:
        b2_summary = json.load(open(MODEL3D_DIR / species / "v2" / "shadow_match_summary.json"))
        for view in VIEWS:
            rep = process_view_v2(species, view, b2_summary)
            m = rep["metrics"]
            print(
                f"[{species:9s}/{view:5s}] subparts={rep['subpart_count']:2d} | "
                f"L_cal=az{rep['L_cal_azimuth_deg']:+5.1f}°,el{rep['L_cal_elevation_deg']:+4.1f}° | "
                f"r(V1->V2 raw): {m['v1_pearson_r_raw_vs_v1_light']:.3f} -> {m['v2_pearson_r_raw_vs_L_cal']:.3f} "
                f"(smooth={m['v2_pearson_r_smooth_vs_L_cal']:.3f}) | "
                f"std(Nx,Ny)=({m['v2_nx_std']:.3f},{m['v2_ny_std']:.3f}) | "
                f"AO mean={m['ao_mean']:.3f} p10={m['ao_p10']:.3f}"
            )


if __name__ == "__main__":
    main()
