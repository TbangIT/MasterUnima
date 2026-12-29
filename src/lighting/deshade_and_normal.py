#!/usr/bin/env python3
"""
Workstream C — Palette De-Shader, Empirical Light Estimator & 3D-Guided Normal Map Sculptor.

Consumes Workstream A (BW MCSS extracted sprites) and Workstream B (3DS 3D model projections)
for Samurott (#503) and Charizard (#6), both front and back views, and produces:
  - <view>_albedo_deshaded.png
  - <view>_shadow_map.png & <view>_shadow_map.npy
  - <view>_material_map.png & <view>_material_map.npy
  - <view>_normal_assembled.png & <view>_normal_assembled.npy
  - <view>_normal_atlas.png
  - <view>_light_analysis.json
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
    sobel,
    zoom,
)

ROOT = Path(__file__).resolve().parents[2]
EXTRACTED_DIR = ROOT / "out" / "extracted"
MODEL3D_DIR = ROOT / "out" / "model3d"
OUT_DIR = ROOT / "out" / "lighting"

SPECIES_LIST = ["samurott", "charizard", "serperior"]
VIEWS = ["front", "back"]

# Contract material IDs:
MAT_TRANSPARENT = 0
MAT_ORGANIC = 1
MAT_HARD_ARMOR = 2
MAT_CLAW = 3
MAT_EYE = 4
MAT_EMISSIVE = 5
MAT_OUTLINE = 6

# Contract alpha channel material codes for 256x128 normal_atlas.png:
ATLAS_MAT_ALPHA = {
    MAT_TRANSPARENT: 0,
    MAT_ORGANIC: 0,
    MAT_OUTLINE: 0,
    MAT_HARD_ARMOR: 96,
    MAT_CLAW: 128,
    MAT_EYE: 160,
    MAT_EMISSIVE: 240,
}

# Color-coded visualization palette for material_map.png:
MAT_VIS_COLORS = {
    MAT_TRANSPARENT: (0, 0, 0, 0),
    MAT_ORGANIC: (70, 170, 95, 255),      # green: organic matte
    MAT_HARD_ARMOR: (230, 185, 65, 255),  # gold: hard armor / shell / horn
    MAT_CLAW: (235, 235, 245, 255),       # bright white-gray: claw / tooth
    MAT_EYE: (70, 185, 245, 255),         # cyan: eye / sclera / iris
    MAT_EMISSIVE: (255, 85, 30, 255),     # fiery orange-red: emissive flame
    MAT_OUTLINE: (35, 30, 45, 255),       # dark charcoal: pixel-art outline
}


def normalize_vectors(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Unit-normalize a (..., 3) float32 vector field."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    out = np.where(norm > eps, v / np.maximum(norm, eps), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    return out.astype(np.float32)


def masked_gaussian(field: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized convolution Gaussian smoothing restricted strictly to mask."""
    m = mask.astype(np.float32)
    w = gaussian_filter(m, sigma=sigma, mode="constant", cval=0.0)
    if field.ndim == 2:
        num = gaussian_filter(field * m, sigma=sigma, mode="constant", cval=0.0)
        return np.where(w > 1e-6, num / np.maximum(w, 1e-6), field)
    out = np.empty_like(field, dtype=np.float32)
    for c in range(field.shape[-1]):
        num = gaussian_filter(field[..., c] * m, sigma=sigma, mode="constant", cval=0.0)
        out[..., c] = np.where(w > 1e-6, num / np.maximum(w, 1e-6), field[..., c])
    return out


def compute_dome_normals(mask: np.ndarray, z_bias: float = 0.75, max_radius: float = 10.0) -> np.ndarray:
    """Compute smooth hemisphere/pill 3D normals from a binary mask using distance transform."""
    H, W = mask.shape
    normals = np.zeros((H, W, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    if not mask.any():
        return normals

    dist = distance_transform_edt(mask).astype(np.float32)
    # Local adaptive radius so thin parts (whiskers, claws, horns) still get crisp curvature
    local_max = max(float(dist.max()), 1.5)
    radius = min(local_max, max_radius)
    u = np.clip(dist / radius, 0.0, 1.0)
    # Smooth dome profile h(u) = sqrt(1 - (1 - u)^2)
    height = np.sqrt(np.clip(1.0 - (1.0 - u) ** 2, 0.0, 1.0)) * mask.astype(np.float32)
    height_smooth = gaussian_filter(height, sigma=0.9, mode="constant", cval=0.0)

    # Image coords: +x right (+Nx), +y down (-Ny)
    # Convex surface: left edge has dh/dx > 0 -> Nx < 0 => Nx = -dh/dx
    #                 top edge has dh/dy > 0 -> Ny > 0 => Ny = +dh/dy
    gx = sobel(height_smooth, axis=1) / 8.0
    gy = sobel(height_smooth, axis=0) / 8.0

    normals[..., 0] = -gx
    normals[..., 1] = gy
    normals[..., 2] = z_bias
    normals = normalize_vectors(normals)
    normals[~mask] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return normals


def compute_part_aware_dome(part_id: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute MCSS part-aware local 3D bevel/dome normals so overlapping limbs/armor separate cleanly."""
    H, W = part_id.shape
    # Global silhouette dome provides macro cohesion across adjacent seam-split parts
    global_dome = compute_dome_normals(valid, z_bias=0.80, max_radius=14.0)
    part_dome = np.zeros((H, W, 3), dtype=np.float32)
    part_dome[..., 2] = 1.0

    for pid in np.unique(part_id[valid]):
        pmask = part_id == pid
        area = int(pmask.sum())
        if area < 4:
            part_dome[pmask] = global_dome[pmask]
            continue
        radius = min(max(math.sqrt(area) * 0.45, 2.5), 10.0)
        dn = compute_dome_normals(pmask, z_bias=0.72, max_radius=radius)
        part_dome[pmask] = dn[pmask]

    # Blend 65% part-local dome + 35% global silhouette dome
    blended = normalize_vectors(0.65 * part_dome + 0.35 * global_dome)
    blended[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return blended


def compute_3d_to_2d_transform(
    ref_mask: np.ndarray,
    valid_2d: np.ndarray,
    sh3d: np.ndarray | None = None,
    shadow_2d: np.ndarray | None = None,
    struct_mask: np.ndarray | None = None,
) -> Tuple[float, float, float, float, float, bool]:
    """
    Compute robust 3D->2D affine scale+translation (sy, sx, ty, tx, iou, is_override) where 2D pixel
    (y2, x2) samples 3D pixel ((y2 - ty) / sy, (x2 - tx) / sx).

    Evaluates:
      0. Exact endpoint-aligned tight-bbox baseline matching scipy.ndimage.zoom.
      1. Core-mass percentile candidates ((5,95), (8,92), (12,88)), anisotropic + isotropic.
      2. Deterministic local refinement around top 2 unique candidates.
    Non-regression guards:
      - Requires IoU gain >= +0.025 over exact tight-bbox baseline.
      - When sh3d and shadow_2d are provided, rejects any candidate whose 3D->2D
        shadow Pearson r drops by more than 0.02 relative to baseline (protects
        curved thin silhouettes like liepard_back).
      - Returns is_override=False on fallback so callers run the bit-exact zoom() path.
    """
    H, W = valid_2d.shape
    ys2, xs2 = np.where(valid_2d)
    y2_0, y2_1 = int(ys2.min()), int(ys2.max()) + 1
    x2_0, x2_1 = int(xs2.min()), int(xs2.max()) + 1
    h2, w2 = max(y2_1 - y2_0, 1), max(x2_1 - x2_0, 1)

    ys3, xs3 = np.where(ref_mask)
    y3_0, y3_1 = int(ys3.min()), int(ys3.max()) + 1
    x3_0, x3_1 = int(xs3.min()), int(xs3.max()) + 1
    h3, w3 = max(y3_1 - y3_0, 1), max(x3_1 - x3_0, 1)

    sy_b = (h2 - 1) / max(h3 - 1, 1) if h2 > 1 else 1.0
    sx_b = (w2 - 1) / max(w3 - 1, 1) if w2 > 1 else 1.0
    ty_b = y2_0 - y3_0 * sy_b
    tx_b = x2_0 - x3_0 * sx_b
    base_ratio = sy_b / max(sx_b, 1e-6)

    ref_m_f = ref_mask.astype(np.float32)
    area_2d = int(valid_2d.sum())

    def _eval_iou(sy: float, sx: float, ty: float, tx: float) -> float:
        if sy <= 1e-4 or sx <= 1e-4:
            return 0.0
        # Exact target bbox that can contain non-zero warped ref_mask or valid_2d
        my0 = max(0, int(math.floor(y3_0 * sy + ty)) - 1)
        my1 = min(H, int(math.ceil(y3_1 * sy + ty)) + 1)
        mx0 = max(0, int(math.floor(x3_0 * sx + tx)) - 1)
        mx1 = min(W, int(math.ceil(x3_1 * sx + tx)) + 1)
        if my1 <= my0 or mx1 <= mx0:
            return 0.0
        cy_vec = (np.arange(my0, my1, dtype=np.float32) - ty) / sy
        cx_vec = (np.arange(mx0, mx1, dtype=np.float32) - tx) / sx
        gy, gx = np.meshgrid(cy_vec, cx_vec, indexing="ij")
        m_w = map_coordinates(ref_m_f, [gy, gx], order=1, mode="constant", cval=0.0) > 0.45
        sub_v = valid_2d[my0:my1, mx0:mx1]
        inter = int((m_w & sub_v).sum())
        area_m = int(m_w.sum())
        union = area_2d + area_m - inter
        return float(inter / max(union, 1))

    base_iou = _eval_iou(sy_b, sx_b, ty_b, tx_b)
    candidates: List[Tuple[float, float, float, float, float]] = [(base_iou, sy_b, sx_b, ty_b, tx_b)]

    my2, mx2 = float(np.median(ys2)), float(np.median(xs2))
    my3, mx3 = float(np.median(ys3)), float(np.median(xs3))

    def _aspect_ok(sy: float, sx: float) -> bool:
        ratio = (sy / max(sx, 1e-6)) / max(base_ratio, 1e-6)
        return 0.72 <= ratio <= 1.38

    for p_lo, p_hi in ((5, 95), (8, 92), (12, 88)):
        py2_0, py2_1 = float(np.percentile(ys2, p_lo)), float(np.percentile(ys2, p_hi))
        px2_0, px2_1 = float(np.percentile(xs2, p_lo)), float(np.percentile(xs2, p_hi))
        py3_0, py3_1 = float(np.percentile(ys3, p_lo)), float(np.percentile(ys3, p_hi))
        px3_0, px3_1 = float(np.percentile(xs3, p_lo)), float(np.percentile(xs3, p_hi))
        ch2, cw2 = max(py2_1 - py2_0, 1.0), max(px2_1 - px2_0, 1.0)
        ch3, cw3 = max(py3_1 - py3_0, 1.0), max(px3_1 - px3_0, 1.0)

        sy = ch2 / ch3
        sx = cw2 / cw3
        if _aspect_ok(sy, sx):
            ty = py2_0 - py3_0 * sy
            tx = px2_0 - px3_0 * sx
            candidates.append((_eval_iou(sy, sx, ty, tx), sy, sx, ty, tx))

        s_iso = math.sqrt(sy * sx)
        if _aspect_ok(s_iso, s_iso):
            ty_iso = my2 - my3 * s_iso
            tx_iso = mx2 - mx3 * s_iso
            candidates.append((_eval_iou(s_iso, s_iso, ty_iso, tx_iso), s_iso, s_iso, ty_iso, tx_iso))

    # Deduplicate and pick top 2 unique seeds for local refinement
    candidates.sort(key=lambda c: c[0], reverse=True)
    seeds: List[Tuple[float, float, float, float, float]] = []
    for cand in candidates:
        if all(
            abs(cand[1] - s[1]) > 0.015 or abs(cand[2] - s[2]) > 0.015
            or abs(cand[3] - s[3]) > 1.5 or abs(cand[4] - s[4]) > 1.5
            for s in seeds
        ):
            seeds.append(cand)
        if len(seeds) >= 2:
            break

    best = (base_iou, sy_b, sx_b, ty_b, tx_b)
    for _, sy0, sx0, ty0, tx0 in seeds:
        # Center of this seed in 2D canvas
        c3y, c3x = 0.5 * (y3_0 + y3_1), 0.5 * (x3_0 + x3_1)
        c2y, c2x = c3y * sy0 + ty0, c3x * sx0 + tx0
        for sm in (0.94, 1.00, 1.06, 1.12):
            sy_r, sx_r = sy0 * sm, sx0 * sm
            if not _aspect_ok(sy_r, sx_r):
                continue
            ty_c = c2y - c3y * sy_r
            tx_c = c2x - c3x * sx_r
            for dy in (-3.0, -1.0, 0.0, 1.0, 3.0):
                for dx in (-3.0, -1.0, 0.0, 1.0, 3.0):
                    sc = _eval_iou(sy_r, sx_r, ty_c + dy, tx_c + dx)
                    if sc > best[0]:
                        best = (sc, sy_r, sx_r, ty_c + dy, tx_c + dx)

    # Non-regression guards: require >= +0.025 IoU gain over exact tight-bbox baseline
    # and forbid shadow-correlation drops > 0.02 when shadow maps are supplied.
    if best[0] >= base_iou + 0.025:
        if sh3d is not None and shadow_2d is not None:
            eval_base = struct_mask if struct_mask is not None else valid_2d
            sh3_f = sh3d.astype(np.float32)

            def _eval_shadow_r(sy: float, sx: float, ty: float, tx: float) -> float | None:
                cy_v = (np.arange(H, dtype=np.float32) - ty) / max(sy, 1e-6)
                cx_v = (np.arange(W, dtype=np.float32) - tx) / max(sx, 1e-6)
                gy, gx = np.meshgrid(cy_v, cx_v, indexing="ij")
                m_w = map_coordinates(ref_m_f, [gy, gx], order=1, mode="constant", cval=0.0)
                s_num = map_coordinates(sh3_f * ref_m_f, [gy, gx], order=1, mode="constant", cval=0.0)
                s_w = np.where(m_w > 0.25, s_num / np.maximum(m_w, 0.25), 1.0)
                ov = eval_base & (m_w > 0.45)
                if int(ov.sum()) < 16:
                    return None
                a, b = s_w[ov], shadow_2d[ov]
                if float(a.std()) <= 1e-4 or float(b.std()) <= 1e-4:
                    return None
                r = float(np.corrcoef(a, b)[0, 1])
                return 0.0 if np.isnan(r) else r

            r_base = _eval_shadow_r(sy_b, sx_b, ty_b, tx_b)
            r_cand = _eval_shadow_r(best[1], best[2], best[3], best[4])
            if r_base is not None and r_cand is not None and r_cand < r_base - 0.02:
                return float(sy_b), float(sx_b), float(ty_b), float(tx_b), float(base_iou), False

        return float(best[1]), float(best[2]), float(best[3]), float(best[4]), float(best[0]), True
    return float(sy_b), float(sx_b), float(ty_b), float(tx_b), float(base_iou), False


def align_3d_to_2d(
    ref_normal: np.ndarray,
    ref_depth: np.ndarray,
    ref_mask: np.ndarray,
    ref_part_mat: np.ndarray,
    valid_2d: np.ndarray,
    sh3d: np.ndarray | None = None,
    shadow_2d: np.ndarray | None = None,
    struct_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Align 3DS 3D reference normal/depth/mask/part_mat to the 2D sprite using core-mass
    robust IoU alignment (non-regression guarded against tight-bbox baseline and
    optional shadow correlation), then extrapolate smoothly across missing 2D pixels.
    """
    H, W = valid_2d.shape
    sy, sx, ty, tx, _, is_override = compute_3d_to_2d_transform(
        ref_mask, valid_2d, sh3d=sh3d, shadow_2d=shadow_2d, struct_mask=struct_mask
    )

    if not is_override:
        # Bit-exact tight-bbox scipy.ndimage.zoom fallback (0.0000 drift vs baseline)
        ys2, xs2 = np.where(valid_2d)
        y2_0, y2_1 = int(ys2.min()), int(ys2.max()) + 1
        x2_0, x2_1 = int(xs2.min()), int(xs2.max()) + 1
        h2, w2 = y2_1 - y2_0, x2_1 - x2_0

        ys3, xs3 = np.where(ref_mask)
        y3_0, y3_1 = int(ys3.min()), int(ys3.max()) + 1
        x3_0, x3_1 = int(xs3.min()), int(xs3.max()) + 1

        crop_n = ref_normal[y3_0:y3_1, x3_0:x3_1]
        crop_d = ref_depth[y3_0:y3_1, x3_0:x3_1]
        crop_m = ref_mask[y3_0:y3_1, x3_0:x3_1].astype(np.float32)
        crop_p = ref_part_mat[y3_0:y3_1, x3_0:x3_1]

        zy, zx = h2 / crop_m.shape[0], w2 / crop_m.shape[1]
        m_res = zoom(crop_m, (zy, zx), order=1)[:h2, :w2]
        mask_3d_box = m_res > 0.45

        d_res = zoom(crop_d * crop_m, (zy, zx), order=1)[:h2, :w2]
        d_res = np.where(m_res > 0.2, d_res / np.maximum(m_res, 0.2), 0.0)

        n_res = np.zeros((h2, w2, 3), dtype=np.float32)
        for c in range(3):
            nc = zoom(crop_n[..., c] * crop_m, (zy, zx), order=1)[:h2, :w2]
            n_res[..., c] = np.where(m_res > 0.2, nc / np.maximum(m_res, 0.2), 0.0)
        n_res[..., 2] = np.where(mask_3d_box, n_res[..., 2], 1.0)
        n_res = normalize_vectors(n_res)
        p_res = zoom(crop_p, (zy, zx), order=0)[:h2, :w2].astype(np.uint8)

        aligned_mask = np.zeros((H, W), dtype=bool)
        aligned_depth = np.zeros((H, W), dtype=np.float32)
        aligned_normal = np.zeros((H, W, 3), dtype=np.float32)
        aligned_normal[..., 2] = 1.0
        aligned_part_mat = np.zeros((H, W), dtype=np.uint8)

        aligned_mask[y2_0:y2_1, x2_0:x2_1] = mask_3d_box
        aligned_depth[y2_0:y2_1, x2_0:x2_1] = d_res
        aligned_normal[y2_0:y2_1, x2_0:x2_1] = n_res
        aligned_part_mat[y2_0:y2_1, x2_0:x2_1] = p_res
    else:
        cy_vec = (np.arange(H, dtype=np.float32) - ty) / max(sy, 1e-6)
        cx_vec = (np.arange(W, dtype=np.float32) - tx) / max(sx, 1e-6)
        gy, gx = np.meshgrid(cy_vec, cx_vec, indexing="ij")

        ref_m_f = ref_mask.astype(np.float32)
        m_res = map_coordinates(ref_m_f, [gy, gx], order=1, mode="constant", cval=0.0)
        aligned_mask = m_res > 0.45

        d_num = map_coordinates(ref_depth * ref_m_f, [gy, gx], order=1, mode="constant", cval=0.0)
        aligned_depth = np.where(m_res > 0.2, d_num / np.maximum(m_res, 0.2), 0.0).astype(np.float32)

        aligned_normal = np.zeros((H, W, 3), dtype=np.float32)
        for c in range(3):
            nc = map_coordinates(ref_normal[..., c] * ref_m_f, [gy, gx], order=1, mode="constant", cval=0.0)
            aligned_normal[..., c] = np.where(m_res > 0.2, nc / np.maximum(m_res, 0.2), 0.0)
        aligned_normal[..., 2] = np.where(aligned_mask, aligned_normal[..., 2], 1.0)
        aligned_normal = normalize_vectors(aligned_normal)

        aligned_part_mat = map_coordinates(ref_part_mat, [gy, gx], order=0, mode="constant", cval=0).astype(np.uint8)

    inter = int((aligned_mask & valid_2d).sum())
    union = int((aligned_mask | valid_2d).sum())
    iou = inter / max(union, 1)

    # Distance-field nearest-foreground extrapolation for 2D opaque pixels outside aligned_mask
    extrap_normal = aligned_normal.copy()
    extrap_depth = aligned_depth.copy()
    extrap_part = aligned_part_mat.copy()

    if aligned_mask.any():
        dist_out, nearest_idx = distance_transform_edt(~aligned_mask, return_indices=True)
        ny_idx, nx_idx = nearest_idx[0], nearest_idx[1]
        missing = valid_2d & (~aligned_mask)
        extrap_normal[missing] = aligned_normal[ny_idx[missing], nx_idx[missing]]
        extrap_depth[missing] = aligned_depth[ny_idx[missing], nx_idx[missing]]
        extrap_part[missing] = aligned_part_mat[ny_idx[missing], nx_idx[missing]]
        # Smooth the extrapolated normals gently so there are no Voronoi seams
        if missing.any():
            sm = masked_gaussian(extrap_normal, valid_2d, sigma=1.2)
            blend = np.clip(dist_out / 5.0, 0.0, 1.0)[..., None]
            extrap_normal = np.where(
                missing[..., None],
                normalize_vectors((1.0 - 0.5 * blend) * extrap_normal + (0.5 * blend) * sm),
                extrap_normal,
            )

    extrap_normal[~valid_2d] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return extrap_normal, extrap_depth, aligned_mask, extrap_part, float(iou)


def deshade_and_classify_samurott(
    asm_idx: np.ndarray,
    valid: np.ndarray,
    palette: List[List[int]],
    view: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact palette-ramp de-shading, signed shadow map, and semantic material map for Samurott (#503).
    """
    H, W = asm_idx.shape
    albedo = np.zeros((H, W, 4), dtype=np.uint8)
    shadow = np.zeros((H, W), dtype=np.float32)
    mat = np.zeros((H, W), dtype=np.uint8)

    # Base flat colors for each material ramp:
    BASE_ARMOR = np.array(palette[3], dtype=np.uint8)   # exact lit NCLR cream-gold shell/armor
    BASE_BLUE = np.array([32, 90, 156], dtype=np.uint8)      # vibrant Samurott blue body
    BASE_CHEST = np.array([131, 164, 164], dtype=np.uint8)   # blue-gray chest / tail fin
    BASE_WHISKER = np.array([248, 248, 250], dtype=np.uint8) # white fur/mustache
    BASE_CLAW = np.array([74, 74, 74], dtype=np.uint8)       # dark keratin toes/claws
    BASE_NOSE = np.array([213, 82, 98], dtype=np.uint8)      # red nose

    yy, xx = np.mgrid[0:H, 0:W]

    # Identify red eye iris vs red nose (idx 6, 7)
    red_mask = (asm_idx == 6) | (asm_idx == 7)
    if view == "front":
        nose_mask = red_mask & (xx <= 18)
        eye_iris_mask = red_mask & (~nose_mask)
    else:
        nose_mask = np.zeros((H, W), dtype=bool)
        eye_iris_mask = red_mask

    # Identify white pixels (idx 12): eye sclera vs armor specular gleam vs white whiskers
    white_mask = asm_idx == 12
    eye_sclera_mask = white_mask & binary_dilation(eye_iris_mask, iterations=2)

    armor_core = (asm_idx == 3) | (asm_idx == 4) | (asm_idx == 5)
    # Check connected components of remaining white pixels
    rem_white = white_mask & (~eye_sclera_mask)
    labeled_w, num_w = label(rem_white)
    armor_spec_mask = np.zeros((H, W), dtype=bool)
    whisker_white_mask = np.zeros((H, W), dtype=bool)
    for cid in range(1, num_w + 1):
        comp = labeled_w == cid
        dil = binary_dilation(comp) & (~comp)
        armor_neighbors = int((dil & armor_core).sum())
        total_neighbors = max(int((dil & valid).sum()), 1)
        cy = float(yy[comp].mean())
        # Specular gleams on Samurott's leg armor plates or top of helmet shell are tiny blobs surrounded by armor
        if (armor_neighbors / total_neighbors >= 0.55 and int(comp.sum()) <= 18) or cy >= 48.0:
            armor_spec_mask |= comp
        else:
            whisker_white_mask |= comp

    # Identify idx 10 (blue-gray): mustache shadow (connected to white whiskers) vs chest/tail fin
    idx10_mask = asm_idx == 10
    mustache_shadow10 = np.zeros((H, W), dtype=bool)
    labeled_10, num_10 = label(idx10_mask)
    whisker_dil = binary_dilation(whisker_white_mask, iterations=2)
    for cid in range(1, num_10 + 1):
        comp = labeled_10 == cid
        if (comp & whisker_dil).any() and float(yy[comp].mean()) < 49.0:
            mustache_shadow10 |= comp
    chest_lit_mask = idx10_mask & (~mustache_shadow10)

    # Identify idx 14 (dark gray): claws/toes on feet (y >= 65) vs anti-aliased whisker outline
    idx14_mask = asm_idx == 14
    claw_mask = idx14_mask & (yy >= 65)
    outline_gray_mask = idx14_mask & (~claw_mask)

    # Populate albedo, shadow, and material map
    # 1. Pure black outline (idx 15), colored armor outline (idx 5), gray whisker outline
    out_black = asm_idx == 15
    out_armor = asm_idx == 5
    albedo[out_black, :3] = palette[15]
    mat[out_black] = MAT_OUTLINE

    albedo[out_armor, :3] = palette[5]
    shadow[out_armor] = -0.80
    mat[out_armor] = MAT_OUTLINE

    albedo[outline_gray_mask, :3] = palette[14]
    mat[outline_gray_mask] = MAT_OUTLINE

    # 2. Hard matte armor (idx 3, 4, and armor specular gleams from idx 12)
    m3 = asm_idx == 3
    m4 = asm_idx == 4
    albedo[m3, :3] = BASE_ARMOR
    shadow[m3] = 0.45
    mat[m3] = MAT_HARD_ARMOR

    albedo[m4, :3] = BASE_ARMOR
    shadow[m4] = -0.35
    mat[m4] = MAT_HARD_ARMOR

    albedo[armor_spec_mask, :3] = BASE_ARMOR
    shadow[armor_spec_mask] = 1.00
    mat[armor_spec_mask] = MAT_HARD_ARMOR

    # 3. Blue body (idx 8 lit, idx 9 shadow)
    m8 = asm_idx == 8
    m9 = asm_idx == 9
    albedo[m8, :3] = BASE_BLUE
    shadow[m8] = 0.50
    mat[m8] = MAT_ORGANIC

    albedo[m9, :3] = BASE_BLUE
    shadow[m9] = -0.55
    mat[m9] = MAT_ORGANIC

    # 4. Chest & tail-fin blue-gray (chest_lit_mask, idx 11 shadow)
    m11 = asm_idx == 11
    albedo[chest_lit_mask, :3] = BASE_CHEST
    shadow[chest_lit_mask] = 0.40
    mat[chest_lit_mask] = MAT_ORGANIC

    albedo[m11, :3] = BASE_CHEST
    shadow[m11] = -0.60
    mat[m11] = MAT_ORGANIC

    # 5. White whiskers/mustache (whisker_white_mask, idx 13 shadow, mustache_shadow10)
    m13 = asm_idx == 13
    albedo[whisker_white_mask, :3] = BASE_WHISKER
    shadow[whisker_white_mask] = 0.45
    mat[whisker_white_mask] = MAT_ORGANIC

    albedo[m13, :3] = BASE_WHISKER
    shadow[m13] = -0.50
    mat[m13] = MAT_ORGANIC

    albedo[mustache_shadow10, :3] = BASE_WHISKER
    shadow[mustache_shadow10] = -0.60
    mat[mustache_shadow10] = MAT_ORGANIC

    # 6. Claws/toes
    albedo[claw_mask, :3] = BASE_CLAW
    shadow[claw_mask] = 0.0
    mat[claw_mask] = MAT_CLAW

    # 7. Nose & Eye (preserve eye details!)
    albedo[nose_mask, :3] = BASE_NOSE
    shadow[nose_mask] = 0.20
    mat[nose_mask] = MAT_ORGANIC

    albedo[eye_iris_mask, :3] = palette[6]
    shadow[eye_iris_mask] = 0.0
    mat[eye_iris_mask] = MAT_EYE

    albedo[eye_sclera_mask, :3] = palette[12]
    shadow[eye_sclera_mask] = 0.0
    mat[eye_sclera_mask] = MAT_EYE

    albedo[valid, 3] = 255
    return albedo, shadow, mat


def deshade_and_classify_charizard(
    asm_idx: np.ndarray,
    valid: np.ndarray,
    palette: List[List[int]],
    view: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact palette-ramp de-shading, signed shadow map, and semantic material map for Charizard (#6).
    """
    H, W = asm_idx.shape
    albedo = np.zeros((H, W, 4), dtype=np.uint8)
    shadow = np.zeros((H, W), dtype=np.float32)
    mat = np.zeros((H, W), dtype=np.uint8)

    BASE_ORANGE = np.array([238, 131, 41], dtype=np.uint8)   # vibrant Charizard orange
    BASE_CREAM = np.array([238, 222, 123], dtype=np.uint8)   # cream belly / tail underside
    BASE_TEAL = np.array([32, 115, 148], dtype=np.uint8)     # teal inner wing membrane
    BASE_CLAW = np.array([245, 245, 248], dtype=np.uint8)    # sharp white claws / fangs
    BASE_MOUTH = np.array([215, 65, 35], dtype=np.uint8)     # inner mouth red-orange

    yy, xx = np.mgrid[0:H, 0:W]

    # 1. Emissive tail flame (idx 13, 14, and idx 15 in upper flame zone y <= 34)
    flame_mask = (asm_idx == 13) | (asm_idx == 14) | ((asm_idx == 15) & (yy <= 34))
    mouth_mask = (asm_idx == 15) & (yy > 34)

    # 2. Teal inner wing vs tiny teal eye iris (idx 11)
    idx11_mask = asm_idx == 11
    labeled_11, num_11 = label(idx11_mask)
    eye_iris_mask = np.zeros((H, W), dtype=bool)
    wing_lit_mask = np.zeros((H, W), dtype=bool)
    white_gray = (asm_idx == 2) | (asm_idx == 3)
    for cid in range(1, num_11 + 1):
        comp = labeled_11 == cid
        touches_white = (binary_dilation(comp, iterations=2) & white_gray).any()
        if int(comp.sum()) <= 10 and touches_white:
            eye_iris_mask |= comp
        else:
            wing_lit_mask |= comp

    # 3. Eye sclera vs Claws/Fangs (idx 2, 3, 4)
    eye_sclera_mask = white_gray & binary_dilation(eye_iris_mask, iterations=2)
    claw2_mask = (asm_idx == 2) & (~eye_sclera_mask)
    claw3_mask = (asm_idx == 3) & (~eye_sclera_mask)
    claw4_mask = asm_idx == 4

    # 4. Disambiguate idx 6 ([238, 180, 90]): shaded cream belly/tail vs orange body highlight!
    idx6_mask = asm_idx == 6
    idx5_mask = asm_idx == 5
    labeled_6, num_6 = label(idx6_mask)
    belly_shadow6_mask = np.zeros((H, W), dtype=bool)
    orange_hi6_mask = np.zeros((H, W), dtype=bool)
    for cid in range(1, num_6 + 1):
        comp = labeled_6 == cid
        dil = binary_dilation(comp, iterations=2)
        touches_cream = (dil & idx5_mask).any()
        cy = float(yy[comp].mean())
        # Any component touching cream belly/tail (idx 5) or lower tail underside is shaded cream
        if touches_cream or (cy > 60.0 and int(comp.sum()) >= 12):
            belly_shadow6_mask |= comp
        else:
            orange_hi6_mask |= comp

    # 5. Outlines (idx 1 black, idx 9 dark brown-red colored outline)
    out_black = asm_idx == 1
    out_brown = asm_idx == 9
    albedo[out_black, :3] = palette[1]
    mat[out_black] = MAT_OUTLINE

    albedo[out_brown, :3] = palette[9]
    shadow[out_brown] = -0.80
    mat[out_brown] = MAT_OUTLINE

    # 6. Orange body (idx 7 lit/base, idx 8 shadow, orange_hi6_mask highlight)
    m7 = asm_idx == 7
    m8 = asm_idx == 8
    albedo[m7, :3] = BASE_ORANGE
    shadow[m7] = 0.45
    mat[m7] = MAT_ORGANIC

    albedo[m8, :3] = BASE_ORANGE
    shadow[m8] = -0.55
    mat[m8] = MAT_ORGANIC

    albedo[orange_hi6_mask, :3] = BASE_ORANGE
    shadow[orange_hi6_mask] = 0.90
    mat[orange_hi6_mask] = MAT_ORGANIC

    # 7. Charizard's dual backward-swept horns (hard matte surface, mat=2)
    # Tightly scoped to the dual horns protruding above the skull (excluding forehead and wings)
    if eye_iris_mask.any():
        ey_min = int(yy[eye_iris_mask].min())
        ex_mean = float(xx[eye_iris_mask].mean())
        if view == "front":
            horn_box = (yy >= ey_min - 17) & (yy <= ey_min - 6) & (xx >= ex_mean - 3) & (xx <= ex_mean + 10)
        else:
            horn_box = (yy >= ey_min - 16) & (yy <= ey_min - 6) & (xx >= ex_mean - 11) & (xx <= ex_mean - 3)
        horn_mask = horn_box & (m7 | m8 | orange_hi6_mask)
        mat[horn_mask] = MAT_HARD_ARMOR

    # 8. Cream belly & tail underside (idx 5 lit, belly_shadow6_mask shadow)
    albedo[idx5_mask, :3] = BASE_CREAM
    shadow[idx5_mask] = 0.45
    mat[idx5_mask] = MAT_ORGANIC

    albedo[belly_shadow6_mask, :3] = BASE_CREAM
    shadow[belly_shadow6_mask] = -0.55
    mat[belly_shadow6_mask] = MAT_ORGANIC

    # 9. Teal inner wing membrane (wing_lit_mask, idx 12 shadow)
    m12 = asm_idx == 12
    albedo[wing_lit_mask, :3] = BASE_TEAL
    shadow[wing_lit_mask] = 0.50
    mat[wing_lit_mask] = MAT_ORGANIC

    albedo[m12, :3] = BASE_TEAL
    shadow[m12] = -0.55
    mat[m12] = MAT_ORGANIC

    # 10. Claws & fangs
    albedo[claw2_mask, :3] = BASE_CLAW
    shadow[claw2_mask] = 0.45
    mat[claw2_mask] = MAT_CLAW

    albedo[claw3_mask, :3] = BASE_CLAW
    shadow[claw3_mask] = -0.10
    mat[claw3_mask] = MAT_CLAW

    albedo[claw4_mask, :3] = BASE_CLAW
    shadow[claw4_mask] = -0.75
    mat[claw4_mask] = MAT_CLAW

    # 11. Eye (preserve iris & sclera)
    albedo[eye_iris_mask, :3] = palette[11]
    shadow[eye_iris_mask] = 0.0
    mat[eye_iris_mask] = MAT_EYE

    for idx_val in (2, 3):
        em = eye_sclera_mask & (asm_idx == idx_val)
        albedo[em, :3] = palette[idx_val]
    shadow[eye_sclera_mask] = 0.0
    mat[eye_sclera_mask] = MAT_EYE

    # 12. Inner mouth
    albedo[mouth_mask, :3] = BASE_MOUTH
    shadow[mouth_mask] = -0.50
    mat[mouth_mask] = MAT_ORGANIC

    # 13. Emissive tail flame (preserve exact fire gradient!)
    for idx_val in (13, 14, 15):
        fm = flame_mask & (asm_idx == idx_val)
        albedo[fm, :3] = palette[idx_val]
    shadow[flame_mask] = 0.0
    mat[flame_mask] = MAT_EMISSIVE

    albedo[valid, 3] = 255
    return albedo, shadow, mat


def deshade_and_classify_serperior(
    asm_idx: np.ndarray,
    valid: np.ndarray,
    palette: List[List[int]],
    view: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact palette-ramp de-shading, signed shadow map, and semantic material map for Serperior (#497).
    """
    H, W = asm_idx.shape
    albedo = np.zeros((H, W, 4), dtype=np.uint8)
    shadow = np.zeros((H, W), dtype=np.float32)
    mat = np.zeros((H, W), dtype=np.uint8)

    BASE_DARK_GREEN = np.array([24, 148, 70], dtype=np.uint8)   # vibrant dark-green back/collar/tail leaves
    BASE_SAGE_GREEN = np.array([152, 206, 152], dtype=np.uint8) # pale sage-green belly/underside/crests
    BASE_GOLD = np.array([252, 200, 38], dtype=np.uint8)        # royal gold collar trim & body scrolls
    BASE_WHITE = np.array([248, 248, 250], dtype=np.uint8)      # crisp white face & throat

    # 1. Pixel-art outlines: black (1), blue-gray snout/eyeliner (2), olive-gold (5), deep forest green (8)
    for out_idx, sh_val in ((1, 0.0), (2, -0.50), (5, -0.75), (8, -0.80)):
        om = asm_idx == out_idx
        albedo[om, :3] = palette[out_idx]
        shadow[om] = sh_val
        mat[om] = MAT_OUTLINE

    # 2. Dark green body / royal collar / 3-leaf tail (idx 10 lit, idx 9 shadow)
    m10 = asm_idx == 10
    m9 = asm_idx == 9
    albedo[m10, :3] = BASE_DARK_GREEN
    shadow[m10] = 0.48
    mat[m10] = MAT_ORGANIC

    albedo[m9, :3] = BASE_DARK_GREEN
    shadow[m9] = -0.52
    mat[m9] = MAT_ORGANIC

    # 3. Sage / pale green underside, belly & head crests (idx 12 lit, idx 11 shadow)
    m12 = asm_idx == 12
    m11 = asm_idx == 11
    albedo[m12, :3] = BASE_SAGE_GREEN
    shadow[m12] = 0.48
    mat[m12] = MAT_ORGANIC

    albedo[m11, :3] = BASE_SAGE_GREEN
    shadow[m11] = -0.52
    mat[m11] = MAT_ORGANIC

    # 4. Royal gold flourishes & collar trim (idx 7 lit, idx 6 shadow)
    m7 = asm_idx == 7
    m6 = asm_idx == 6
    albedo[m7, :3] = BASE_GOLD
    shadow[m7] = 0.50
    mat[m7] = MAT_ORGANIC

    albedo[m6, :3] = BASE_GOLD
    shadow[m6] = -0.50
    mat[m6] = MAT_ORGANIC

    # 5. White face & throat (idx 13 lit, idx 3 shadow)
    m13 = asm_idx == 13
    m3 = asm_idx == 3
    albedo[m13, :3] = BASE_WHITE
    shadow[m13] = 0.45
    mat[m13] = MAT_ORGANIC

    albedo[m3, :3] = BASE_WHITE
    shadow[m3] = -0.55
    mat[m3] = MAT_ORGANIC

    # 6. Regal red-orange eyes (idx 14 upper/pupil, idx 15 bright iris — preserve exact pigment)
    for eye_idx in (14, 15):
        em = asm_idx == eye_idx
        albedo[em, :3] = palette[eye_idx]
        shadow[em] = 0.0
        mat[em] = MAT_EYE

    # Fallback for any unused index (e.g. idx 4 if ever present in alt frames)
    rem = valid & (mat == MAT_TRANSPARENT)
    if rem.any():
        for i_val in np.unique(asm_idx[rem]):
            rm = rem & (asm_idx == i_val)
            albedo[rm, :3] = palette[int(i_val)]
            mat[rm] = MAT_ORGANIC

    albedo[valid, 3] = 255
    return albedo, shadow, mat


def estimate_light_direction(
    n_struct: np.ndarray,
    shadow_map: np.ndarray,
    mat_map: np.ndarray,
    mask_3d: np.ndarray,
    species: str,
    view: str,
    iou_3d_2d: float,
) -> Tuple[np.ndarray, float, float, float, np.ndarray, List[str]]:
    """
    Empirically estimate the original artist's unit light vector L_orig by maximizing Pearson
    correlation between dot(N_struct, L) and the extracted pixel-art shadow map over the
    front hemisphere (Lz >= 0), then fitting linear scale/offset for residual analysis.
    """
    valid_struct = (mat_map == MAT_ORGANIC) | (mat_map == MAT_HARD_ARMOR)
    fit_mask = valid_struct & (mask_3d if int((valid_struct & mask_3d).sum()) >= 200 else True)
    # Smooth shadow_map gently so 1px pixel-art dithering doesn't inflate variance
    s_smooth = masked_gaussian(shadow_map, valid_struct, sigma=1.4)

    N = n_struct[fit_mask]  # (K, 3)
    y = s_smooth[fit_mask]  # (K,)
    y_c = y - float(y.mean())
    y_norm = float(np.linalg.norm(y_c)) + 1e-8

    # Coarse-to-fine search over unit front hemisphere (azimuth in [-85, 85], elevation in [-45, 85])
    az_grid = np.linspace(-85.0, 85.0, 69)
    el_grid = np.linspace(-45.0, 85.0, 53)
    az_m, el_m = np.meshgrid(np.radians(az_grid), np.radians(el_grid))
    L_cand = np.stack(
        [np.cos(el_m) * np.sin(az_m), np.sin(el_m), np.cos(el_m) * np.cos(az_m)],
        axis=-1,
    ).reshape(-1, 3).astype(np.float32)

    dots = N @ L_cand.T  # (K, M)
    dots_c = dots - dots.mean(axis=0, keepdims=True)
    corrs = (y_c @ dots_c) / (y_norm * np.linalg.norm(dots_c, axis=0) + 1e-8)
    best_idx = int(np.argmax(corrs))
    L_orig = L_cand[best_idx]
    best_r = max(0.0, float(corrs[best_idx]))
    r2 = best_r * best_r

    # Linear fit y ≈ alpha * (N · L_orig) + beta for residual/corrector computation
    ndotl = N @ L_orig
    A_lin = np.column_stack([ndotl, np.ones(len(ndotl), dtype=np.float32)])
    ab, _, _, _ = np.linalg.lstsq(A_lin, y, rcond=None)
    alpha, beta = float(ab[0]), float(ab[1])
    coeffs = np.array([alpha * L_orig[0], alpha * L_orig[1], alpha * L_orig[2], beta], dtype=np.float32)
    y_pred = alpha * ndotl + beta

    # Azimuth: atan2(lx, lz) -> negative = light from left, positive = light from right, 0 = front
    # Elevation: asin(ly) -> positive = light from above
    az_deg = math.degrees(math.atan2(float(L_orig[0]), float(L_orig[2])))
    el_deg = math.degrees(math.asin(float(np.clip(L_orig[1], -1.0, 1.0))))

    # Compute empirical discrepancy notes comparing pixel art shading vs 3D geometry
    notes: List[str] = []
    notes.append(
        f"3D-to-2D silhouette overlap IoU = {iou_3d_2d:.3f} ({int(fit_mask.sum())} structural pixels fitted, Pearson r = {best_r:.3f})."
    )
    if r2 < 0.15:
        notes.append(
            "Moderate 3D-vs-pixel-art R² reflects classic Gen 5 'pillow + ambient-occlusion' stylization "
            "(bright front-facing silhouette centers and dark cast-shadow pockets under limbs/wings/chins rather than pure Lambertian N·L)."
        )

    residuals = np.zeros_like(shadow_map)
    residuals[fit_mask] = y - y_pred
    H, W = shadow_map.shape
    yy, xx = np.mgrid[0:H, 0:W]
    y_mid = float(yy[fit_mask].mean())
    x_mid = float(xx[fit_mask].mean())

    top_res = float(residuals[fit_mask & (yy < y_mid)].mean()) if (fit_mask & (yy < y_mid)).any() else 0.0
    bot_res = float(residuals[fit_mask & (yy >= y_mid)].mean()) if (fit_mask & (yy >= y_mid)).any() else 0.0
    left_res = float(residuals[fit_mask & (xx < x_mid)].mean()) if (fit_mask & (xx < x_mid)).any() else 0.0
    right_res = float(residuals[fit_mask & (xx >= x_mid)].mean()) if (fit_mask & (xx >= x_mid)).any() else 0.0

    if abs(top_res - bot_res) > 0.08:
        brighter = "upper body/head" if top_res > bot_res else "lower body"
        notes.append(
            f"Artist stylized vertical bias: {brighter} is painted brighter than pure 3D N·L predicts (Δ={abs(top_res - bot_res):.2f})."
        )
    if abs(left_res - right_res) > 0.08:
        brighter = "left side" if left_res > right_res else "right side"
        notes.append(
            f"Artist stylized horizontal bias: {brighter} receives extra rim/key lift compared to 3D geometry (Δ={abs(left_res - right_res):.2f})."
        )

    if species == "samurott":
        armor_mask = fit_mask & (mat_map == MAT_HARD_ARMOR)
        body_mask = fit_mask & (mat_map == MAT_ORGANIC)
        if armor_mask.any() and body_mask.any():
            a_mean = float(shadow_map[armor_mask].mean())
            b_mean = float(shadow_map[body_mask].mean())
            notes.append(
                f"Samurott shell/armor mean shading ({a_mean:+.2f}) vs organic blue body ({b_mean:+.2f}); "
                "pixel art adds crisp white specular gleams on leg plates and strong under-chin/belly occlusion."
            )
    elif species == "charizard":
        if view == "back":
            notes.append(
                "Pose divergence: BW back sprite curls Charizard's tail high between the wings, whereas 3DS idle mesh extends the tail low-left; "
                "extrapolated tail region relies on MCSS part-aware 3D dome normals + shadow corrector."
            )
        else:
            notes.append(
                "Charizard front pixel art uses stylized bright orange highlights along wing edges and brow ridge, "
                "and deep under-wing/torso cast shadow that exceeds pure local 3D N·L."
            )

    return L_orig, az_deg, el_deg, r2, coeffs, notes


def sculpt_final_normals(
    n3d: np.ndarray,
    mask_3d: np.ndarray,
    part_id: np.ndarray,
    valid: np.ndarray,
    shadow_map: np.ndarray,
    mat_map: np.ndarray,
    L_orig: np.ndarray,
    coeffs: np.ndarray,
    corrector_weight: float = 0.22,
) -> np.ndarray:
    """
    Fuse aligned 3D macro normals + MCSS part-aware 3D dome relief + soft shadow-map corrector,
    then smooth gently inside each MCSS part without bleeding across part boundaries.
    """
    H, W = valid.shape
    n_part = compute_part_aware_dome(part_id, valid)

    # Smooth transition weight between 3D overlap (high 3D weight) and pose-extrapolated regions (higher part-dome weight)
    dist_outside_3d = distance_transform_edt(~mask_3d).astype(np.float32)
    w_3d = np.where(mask_3d, 0.72, 0.72 * np.exp(-dist_outside_3d / 5.0)).astype(np.float32)
    w_3d = np.clip(w_3d, 0.22, 0.72)
    w_part = 1.0 - w_3d

    n_base = normalize_vectors(w_3d[..., None] * n3d + w_part[..., None] * n_part)

    # Soft shadow-map corrector: only apply on structural surfaces (organic, armor, claw) using smoothed shadow map
    struct_mask = (mat_map == MAT_ORGANIC) | (mat_map == MAT_HARD_ARMOR) | (mat_map == MAT_CLAW)
    s_smooth = masked_gaussian(shadow_map, struct_mask, sigma=1.15)
    # Predicted shading from base normal using fitted linear coefficients
    s_pred = (
        coeffs[0] * n_base[..., 0]
        + coeffs[1] * n_base[..., 1]
        + coeffs[2] * n_base[..., 2]
        + coeffs[3]
    )
    delta_s = np.clip(s_smooth - s_pred, -0.75, 0.75) * struct_mask.astype(np.float32)

    # Tangent projection of L_orig onto the local tangent plane of n_base
    ndotl = np.sum(n_base * L_orig[None, None, :], axis=-1, keepdims=True)
    l_tan = L_orig[None, None, :] - ndotl * n_base
    l_tan = normalize_vectors(l_tan)

    n_corrected = normalize_vectors(n_base + (corrector_weight * delta_s[..., None]) * l_tan)

    # Subtle eyelid overhang normal tilt on eye pixels (slight downward/forward inset feel)
    eye_mask = mat_map == MAT_EYE
    if eye_mask.any():
        eye_n = np.array([0.0, -0.18, 0.98], dtype=np.float32)
        eye_n /= np.linalg.norm(eye_n)
        n_corrected[eye_mask] = normalize_vectors(0.55 * n_corrected[eye_mask] + 0.45 * eye_n)

    # Part-aware gentle smoothing (NEVER bleed normals across MCSS part boundaries!)
    n_smooth = n_corrected.copy()
    for pid in np.unique(part_id[valid]):
        pmask = part_id == pid
        if int(pmask.sum()) >= 6:
            sm_p = masked_gaussian(n_corrected, pmask, sigma=0.75)
            n_smooth[pmask] = sm_p[pmask]

    # Clamp Nz >= 0.25 and unit-normalize every opaque pixel
    n_smooth[..., 2] = np.maximum(n_smooth[..., 2], 0.25)
    n_final = normalize_vectors(n_smooth)
    n_final[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return n_final


def fallback_atlas_material(species: str, idx: int) -> int:
    """Fallback palette-based material classification for non-frame-0 atlas texels."""
    if idx == 0:
        return MAT_TRANSPARENT
    if species == "samurott":
        if idx in (3, 4):
            return MAT_HARD_ARMOR
        if idx in (5, 15):
            return MAT_OUTLINE
        if idx in (6, 7):
            return MAT_EYE
        if idx == 14:
            return MAT_CLAW
        return MAT_ORGANIC
    elif species == "serperior":
        if idx in (1, 2, 5, 8):
            return MAT_OUTLINE
        if idx in (14, 15):
            return MAT_EYE
        return MAT_ORGANIC
    else:
        if idx in (1, 9):
            return MAT_OUTLINE
        if idx in (2, 3, 4):
            return MAT_CLAW
        if idx in (13, 14, 15):
            return MAT_EMISSIVE
        return MAT_ORGANIC


def build_normal_atlas(
    atlas_idx: np.ndarray,
    atlas_coords: np.ndarray,
    valid: np.ndarray,
    n_assembled: np.ndarray,
    mat_assembled: np.ndarray,
    species: str,
) -> np.ndarray:
    """
    Remap assembled normals & material IDs 1:1 back onto the 256x128 MCSS atlas,
    and cleanly fill any non-frame-0 animation islands with per-island dome normals + material codes.
    """
    AH, AW = atlas_idx.shape  # (128, 256)
    atlas_n = np.zeros((AH, AW, 3), dtype=np.float32)
    atlas_n[..., 2] = 1.0
    atlas_mat = np.zeros((AH, AW), dtype=np.uint8)
    visited = np.zeros((AH, AW), dtype=bool)

    # 1:1 scatter from assembled frame-0 pixels
    ys, xs = np.where(valid)
    ay = atlas_coords[ys, xs, 0]
    ax = atlas_coords[ys, xs, 1]
    in_bounds = (ay >= 0) & (ay < AH) & (ax >= 0) & (ax < AW)
    ys, xs, ay, ax = ys[in_bounds], xs[in_bounds], ay[in_bounds], ax[in_bounds]

    atlas_n[ay, ax] = n_assembled[ys, xs]
    atlas_mat[ay, ax] = mat_assembled[ys, xs]
    visited[ay, ax] = True

    # Fill any non-frame-0 opaque atlas texels (alternate eyes, mouths, flames, limb frames)
    atlas_opaque = atlas_idx > 0
    unvisited = atlas_opaque & (~visited)
    if unvisited.any():
        labeled_u, num_u = label(unvisited)
        for cid in range(1, num_u + 1):
            comp = labeled_u == cid
            area = int(comp.sum())
            radius = min(max(math.sqrt(area) * 0.45, 2.0), 8.0)
            dn = compute_dome_normals(comp, z_bias=0.78, max_radius=radius)
            dn[..., 2] = np.maximum(dn[..., 2], 0.35)
            dn = normalize_vectors(dn)
            atlas_n[comp] = dn[comp]

            # Assign palette-based material IDs
            cys, cxs = np.where(comp)
            for cy, cx in zip(cys, cxs):
                atlas_mat[cy, cx] = fallback_atlas_material(species, int(atlas_idx[cy, cx]))

    # Encode RGBA8: RGB = normal, A = contract material code
    rgba = np.zeros((AH, AW, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(np.round((atlas_n[..., 0] + 1.0) * 127.5), 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(np.round((atlas_n[..., 1] + 1.0) * 127.5), 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(np.round((atlas_n[..., 2] + 1.0) * 127.5), 0, 255).astype(np.uint8)
    for m_id, a_code in ATLAS_MAT_ALPHA.items():
        rgba[atlas_mat == m_id, 3] = a_code
    return rgba


def render_shadow_vis(shadow_map: np.ndarray, mat_map: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Color-coded shadow map visualization: cool blue (-1), neutral gray (0), warm yellow (+1), dark outline."""
    H, W = shadow_map.shape
    vis = np.zeros((H, W, 4), dtype=np.uint8)
    s = np.clip(shadow_map, -1.0, 1.0)

    # Cool blue [40, 85, 195] -> Neutral gray [135, 135, 140] -> Warm yellow [255, 225, 75]
    neg = np.clip(-s, 0.0, 1.0)
    pos = np.clip(s, 0.0, 1.0)

    r = 135.0 * (1.0 - neg - pos) + 40.0 * neg + 255.0 * pos
    g = 135.0 * (1.0 - neg - pos) + 85.0 * neg + 225.0 * pos
    b = 140.0 * (1.0 - neg - pos) + 195.0 * neg + 75.0 * pos

    vis[..., 0] = np.clip(np.round(r), 0, 255).astype(np.uint8)
    vis[..., 1] = np.clip(np.round(g), 0, 255).astype(np.uint8)
    vis[..., 2] = np.clip(np.round(b), 0, 255).astype(np.uint8)
    vis[valid, 3] = 255

    # Highlight outlines and emissive clearly
    vis[mat_map == MAT_OUTLINE] = (25, 22, 32, 255)
    vis[mat_map == MAT_EMISSIVE] = (255, 110, 30, 255)
    vis[~valid] = (0, 0, 0, 0)
    return vis


def render_material_vis(mat_map: np.ndarray) -> np.ndarray:
    """Color-coded semantic material visualization."""
    H, W = mat_map.shape
    vis = np.zeros((H, W, 4), dtype=np.uint8)
    for m_id, rgba in MAT_VIS_COLORS.items():
        vis[mat_map == m_id] = rgba
    return vis


def encode_normal_png(normals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Encode unit normal map as RGBA8 PNG with transparent background."""
    H, W = valid.shape
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(np.round((normals[..., 0] + 1.0) * 127.5), 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(np.round((normals[..., 1] + 1.0) * 127.5), 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(np.round((normals[..., 2] + 1.0) * 127.5), 0, 255).astype(np.uint8)
    rgba[valid, 3] = 255
    rgba[~valid] = (0, 0, 0, 0)
    return rgba


_CONN4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_CONN8 = np.ones((3, 3), dtype=bool)


def _color_luma(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _cosine_sim_rgb(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-5 or nb < 1e-5:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def apply_border_preserving_deshade(
    idx_map: np.ndarray,
    valid: np.ndarray,
    palette: List[List[int]],
    albedo: np.ndarray,
    shadow: np.ndarray,
    mat: np.ndarray,
    deshade_cfg: Dict | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Conservative spatial border-preserving de-shading (Stage 3a).

    Case A (lit-side 1px sel-out border, "bordo in chiaro"):
      A shadow-ramp pixel sitting on the 1px outer silhouette adjacent to a
      brighter interior pixel of the SAME de-shaded ramp is partially rescued
      from de-shading: 0.72 * original_border_rgb + 0.28 * lit_base_rgb,
      protected as MAT_OUTLINE with shadow=-0.35.

    Case B (shadowed-side 1px colored border, "bordo in ombra"):
      A colored (non-black/charcoal, luma >= 36) MAT_OUTLINE pixel on the 1px
      outer silhouette whose 4-connected interior structural neighbors are ALL
      in shadow (<= -0.25) is gently lifted toward a hue-consistent neutral
      border tone from the palette: 0.55 * original + 0.45 * neutral_target.
      Skipped if no conservative ramp sibling exists.
    """
    H, W = idx_map.shape
    alb_out = albedo.copy()
    sh_out = shadow.copy()
    mat_out = mat.copy()

    case_a_mask = np.zeros((H, W), dtype=bool)
    case_b_mask = np.zeros((H, W), dtype=bool)

    if not np.any(valid):
        return alb_out, sh_out, mat_out, {
            "case_a_lit_selout_px": 0,
            "case_b_shadow_lifted_px": 0,
            "case_a_mask": case_a_mask,
            "case_b_mask": case_b_mask,
        }

    pal_arr = np.array(palette, dtype=np.float32)
    n_pal = len(pal_arr)
    pal_luma = _color_luma(pal_arr)

    cfg_base_rgb = pal_arr.copy()
    cfg_mat = np.full(n_pal, MAT_ORGANIC, dtype=np.uint8)
    cfg_shadow = np.zeros(n_pal, dtype=np.float32)
    entries = (deshade_cfg or {}).get("entries", {})
    for idx_str, spec in entries.items():
        idx_val = int(idx_str)
        if not (0 <= idx_val < n_pal):
            continue
        base_rgb = spec.get("base_rgb", "palette")
        if base_rgb == "palette":
            cfg_base_rgb[idx_val] = pal_arr[idx_val]
        elif isinstance(base_rgb, str) and base_rgb.startswith("lit:"):
            ref_idx = int(base_rgb.split(":", 1)[1])
            if 0 <= ref_idx < n_pal:
                cfg_base_rgb[idx_val] = pal_arr[ref_idx]
        else:
            cfg_base_rgb[idx_val] = np.array(base_rgb, dtype=np.float32)
        cfg_mat[idx_val] = int(spec.get("mat", MAT_ORGANIC))
        cfg_shadow[idx_val] = float(spec.get("shadow", 0.0))

    outer1 = valid & binary_dilation(~valid, structure=_CONN4)
    interior = valid & (~outer1)
    struct_mats = (mat_out == MAT_ORGANIC) | (mat_out == MAT_HARD_ARMOR) | (mat_out == MAT_CLAW)

    # --- Case A: Lit-side 1px sel-out border ---
    cand_a = outer1 & struct_mats & (sh_out <= -0.15)
    seed_a = np.zeros((H, W), dtype=bool)
    ys_a, xs_a = np.where(cand_a)
    for y, x in zip(ys_a.tolist(), xs_a.tolist()):
        idx_p = int(idx_map[y, x])
        base_p = cfg_base_rgb[idx_p]
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and interior[ny, nx]:
                idx_n = int(idx_map[ny, nx])
                if float(np.max(np.abs(cfg_base_rgb[idx_n] - base_p))) <= 4.0 and sh_out[ny, nx] >= 0.15:
                    seed_a[y, x] = True
                    break

    case_a_mask = seed_a.copy()
    if np.any(seed_a):
        # 1-pass curve continuation along same (idx_map, mat) on outer1
        near_seed_a = binary_dilation(seed_a, structure=_CONN8) & cand_a & (~seed_a)
        ys_c, xs_c = np.where(near_seed_a)
        for y, x in zip(ys_c.tolist(), xs_c.tolist()):
            idx_p = int(idx_map[y, x])
            mat_p = int(mat_out[y, x])
            base_p = cfg_base_rgb[idx_p]
            # Verify 8-connected seed shares exact (idx, mat)
            same_seed = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and seed_a[ny, nx]:
                        if int(idx_map[ny, nx]) == idx_p and int(mat_out[ny, nx]) == mat_p:
                            same_seed = True
                            break
                if same_seed:
                    break
            if not same_seed:
                continue
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and interior[ny, nx]:
                    idx_n = int(idx_map[ny, nx])
                    if float(np.max(np.abs(cfg_base_rgb[idx_n] - base_p))) <= 4.0 and sh_out[ny, nx] >= 0.0:
                        case_a_mask[y, x] = True
                        break

    if np.any(case_a_mask):
        ys_f, xs_f = np.where(case_a_mask)
        for y, x in zip(ys_f.tolist(), xs_f.tolist()):
            idx_p = int(idx_map[y, x])
            blended = 0.72 * pal_arr[idx_p] + 0.28 * cfg_base_rgb[idx_p]
            alb_out[y, x, :3] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
            mat_out[y, x] = MAT_OUTLINE
            sh_out[y, x] = -0.35

    # --- Case B: Shadowed-side 1px colored border ---
    # Strictly excludes black/charcoal structural outlines (pal_luma < 36.0)
    cand_b = outer1 & (mat_out == MAT_OUTLINE) & (~case_a_mask) & (sh_out <= -0.50)
    ys_b, xs_b = np.where(cand_b)
    for y, x in zip(ys_b.tolist(), xs_b.tolist()):
        idx_p = int(idx_map[y, x])
        lp = float(pal_luma[idx_p])
        if lp < 36.0:
            continue
        nbr_struct = []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and interior[ny, nx] and struct_mats[ny, nx]:
                nbr_struct.append((ny, nx))
        if not nbr_struct:
            continue
        if not all(float(sh_out[ny, nx]) <= -0.25 for ny, nx in nbr_struct):
            continue
        # Representative interior base RGB
        ref_ny, ref_nx = nbr_struct[0]
        base_rgb = cfg_base_rgb[int(idx_map[ref_ny, ref_nx])]
        base_luma = float(_color_luma(base_rgb))
        # Find conservative neutral border target in palette
        best_j = -1
        best_dl = 1e9
        for j in range(1, n_pal):
            if j == idx_p:
                continue
            lj = float(pal_luma[j])
            dl = lj - lp
            if not (12.0 <= dl <= 42.0):
                continue
            if lj >= base_luma - 12.0:
                continue
            cs_p = _cosine_sim_rgb(pal_arr[j], pal_arr[idx_p])
            cs_b = _cosine_sim_rgb(pal_arr[j], base_rgb)
            if cs_p >= 0.92 or cs_b >= 0.90:
                if dl < best_dl:
                    best_dl = dl
                    best_j = j
        if best_j >= 0:
            lifted = 0.55 * pal_arr[idx_p] + 0.45 * pal_arr[best_j]
            alb_out[y, x, :3] = np.clip(np.round(lifted), 0, 255).astype(np.uint8)
            case_b_mask[y, x] = True

    border_stats = {
        "case_a_lit_selout_px": int(case_a_mask.sum()),
        "case_b_shadow_lifted_px": int(case_b_mask.sum()),
        "case_a_mask": case_a_mask,
        "case_b_mask": case_b_mask,
    }
    return alb_out, sh_out, mat_out, border_stats


def deshade_from_config(
    asm_idx: np.ndarray,
    valid: np.ndarray,
    palette: List[List[int]],
    deshade_cfg: Dict,
    preserve_borders: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Declarative JSON-driven palette de-shading (zero Python code edits for new species)."""
    H, W = asm_idx.shape
    albedo = np.zeros((H, W, 4), dtype=np.uint8)
    shadow = np.zeros((H, W), dtype=np.float32)
    mat = np.zeros((H, W), dtype=np.uint8)
    entries = deshade_cfg.get("entries", {})
    for idx_str, spec in entries.items():
        idx_val = int(idx_str)
        m = asm_idx == idx_val
        if not np.any(m):
            continue
        base_rgb = spec.get("base_rgb", "palette")
        if base_rgb == "palette":
            rgb = palette[idx_val]
        elif isinstance(base_rgb, str) and base_rgb.startswith("lit:"):
            rgb = palette[int(base_rgb.split(":", 1)[1])]
        else:
            rgb = base_rgb
        albedo[m, :3] = np.array(rgb, dtype=np.uint8)
        shadow[m] = float(spec.get("shadow", 0.0))
        mat[m] = int(spec.get("mat", MAT_ORGANIC))
    rem = valid & (mat == MAT_TRANSPARENT)
    if np.any(rem):
        for i_val in np.unique(asm_idx[rem]):
            rm = rem & (asm_idx == i_val)
            albedo[rm, :3] = palette[int(i_val)]
            mat[rm] = MAT_ORGANIC
    albedo[valid, 3] = 255
    if preserve_borders:
        albedo, shadow, mat, _ = apply_border_preserving_deshade(
            asm_idx, valid, palette, albedo, shadow, mat, deshade_cfg
        )
    return albedo, shadow, mat


def process_view(species: str, view: str, cfg: Dict | None = None) -> Dict:
    ext_dir = EXTRACTED_DIR / species
    m3d_dir = MODEL3D_DIR / species
    out_dir = OUT_DIR / species
    out_dir.mkdir(parents=True, exist_ok=True)

    palette = json.load(open(ext_dir / f"{view}_palette.json"))
    atlas_idx = np.load(ext_dir / f"{view}_atlas_idx.npy")
    atlas_coords = np.load(ext_dir / f"{view}_atlas_coords.npy")
    part_id = np.load(ext_dir / f"{view}_part_id.npy")

    ref_normal = np.load(m3d_dir / f"{view}_ref_normal.npy")
    ref_depth = np.load(m3d_dir / f"{view}_ref_depth.npy")
    ref_mask = np.load(m3d_dir / f"{view}_ref_mask.npy")
    ref_part_mat = np.load(m3d_dir / f"{view}_ref_part_mat.npy")

    valid = atlas_coords[..., 0] >= 0
    asm_idx = np.zeros(valid.shape, dtype=np.uint8)
    asm_idx[valid] = atlas_idx[atlas_coords[valid, 0], atlas_coords[valid, 1]]

    # 1. Align 3D reference to 2D sprite silhouette
    n3d_aligned, depth_aligned, mask_3d_aligned, part_mat_aligned, iou = align_3d_to_2d(
        ref_normal, ref_depth, ref_mask, ref_part_mat, valid
    )

    # 2. De-shade albedo, extract shadow map, classify semantic materials
    deshade_cfg = (cfg or {}).get("deshade", {})
    border_stats_summary = {"case_a_lit_selout_px": 0, "case_b_shadow_lifted_px": 0}
    if deshade_cfg.get("mode") == "declarative":
        albedo, shadow_map, mat_map = deshade_from_config(
            asm_idx, valid, palette, deshade_cfg, preserve_borders=False
        )
        albedo, shadow_map, mat_map, bstats = apply_border_preserving_deshade(
            asm_idx, valid, palette, albedo, shadow_map, mat_map, deshade_cfg
        )
        border_stats_summary = {
            "case_a_lit_selout_px": bstats["case_a_lit_selout_px"],
            "case_b_shadow_lifted_px": bstats["case_b_shadow_lifted_px"],
        }
    elif species == "samurott":
        albedo, shadow_map, mat_map = deshade_and_classify_samurott(asm_idx, valid, palette, view)
    elif species == "charizard":
        albedo, shadow_map, mat_map = deshade_and_classify_charizard(asm_idx, valid, palette, view)
    elif species == "serperior":
        albedo, shadow_map, mat_map = deshade_and_classify_serperior(asm_idx, valid, palette, view)
    else:
        raise ValueError(f"Unsupported species without declarative deshade config: {species}")

    # 3. Empirical light vector regression against aligned 3D + silhouette-registered structural normals
    corrector_weight = 0.22
    n_glob = compute_dome_normals(valid, z_bias=0.75, max_radius=14.0)
    n_struct = normalize_vectors(0.65 * n3d_aligned + 0.35 * n_glob)
    L_orig, az_deg, el_deg, r2, coeffs, notes = estimate_light_direction(
        n_struct, shadow_map, mat_map, mask_3d_aligned, species, view, iou
    )

    # 4. Sculpt final 3D-guided + part-aware + shadow-corrected normal map
    n_final = sculpt_final_normals(
        n3d_aligned,
        mask_3d_aligned,
        part_id,
        valid,
        shadow_map,
        mat_map,
        L_orig,
        coeffs,
        corrector_weight=corrector_weight,
    )

    # Verify unit-length & positive Z invariants
    norms = np.linalg.norm(n_final[valid], axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4), f"Non-unit normals in {species}/{view}: [{norms.min()}, {norms.max()}]"
    assert float(n_final[valid, 2].min()) > 0.0, f"Non-positive Nz in {species}/{view}"

    # 5. Remap 1:1 back to 256x128 MCSS atlas
    atlas_rgba = build_normal_atlas(atlas_idx, atlas_coords, valid, n_final, mat_map, species)

    # 6. Write all contract artifacts
    Image.fromarray(albedo, mode="RGBA").save(out_dir / f"{view}_albedo_deshaded.png")

    np.save(out_dir / f"{view}_shadow_map.npy", shadow_map.astype(np.float32))
    Image.fromarray(render_shadow_vis(shadow_map, mat_map, valid), mode="RGBA").save(
        out_dir / f"{view}_shadow_map.png"
    )

    np.save(out_dir / f"{view}_material_map.npy", mat_map.astype(np.uint8))
    Image.fromarray(render_material_vis(mat_map), mode="RGBA").save(
        out_dir / f"{view}_material_map.png"
    )

    np.save(out_dir / f"{view}_normal_assembled.npy", n_final.astype(np.float32))
    Image.fromarray(encode_normal_png(n_final, valid), mode="RGBA").save(
        out_dir / f"{view}_normal_assembled.png"
    )

    Image.fromarray(atlas_rgba, mode="RGBA").save(out_dir / f"{view}_normal_atlas.png")

    light_report = {
        "species": species,
        "view": view,
        "deduced_light_dir": [round(float(x), 4) for x in L_orig],
        "deduced_azimuth_deg": round(float(az_deg), 2),
        "deduced_elevation_deg": round(float(el_deg), 2),
        "r2_original_vs_3d": round(float(r2), 4),
        "corrector_weight_used": corrector_weight,
        "border_stats": border_stats_summary,
        "pixel_art_discrepancy_notes": notes,
    }
    with open(out_dir / f"{view}_light_analysis.json", "w") as f:
        json.dump(light_report, f, indent=2)

    return light_report


def main() -> None:
    print("=== Workstream C: Palette De-Shader, Light Estimator & 3D-Guided Normal Sculptor ===")
    for species in SPECIES_LIST:
        for view in VIEWS:
            report = process_view(species, view)
            print(
                f"[{species:9s} {view:5s}] "
                f"L_orig={report['deduced_light_dir']} "
                f"az={report['deduced_azimuth_deg']:+6.2f}° "
                f"el={report['deduced_elevation_deg']:+6.2f}° "
                f"R²={report['r2_original_vs_3d']:.4f}"
            )


if __name__ == "__main__":
    main()
