#!/usr/bin/env python3
"""
Unified Luminance-Aware V5 Anime Cel-Shading Reference Shader (with Perceptual Paletti).

Single source of truth shared 1:1 between:
  - Python 2x4 studio sheets (src/render/cel_render_v4_hybrid.py)
  - Animated HTML5 viewer (src/render/build_pilot_animated_demo.py)
  - Future GLSL / HLSL shaders in eidos

Global guarantees:
  1. Strictly per-pixel + 2px alpha-silhouette mask (zero CPU-only neighbor cleanup loops).
  2. Crisp smoothstep(soft=0.022) band transitions (eliminates 1px jitter).
  3. Hue-safe shadow tinting: prevents cool blue/purple shadows from turning warm yellows/golds
     (Emboar swirls, Liepard spots, Samurott gold armor, Victini fur) olive-green.
  4. Explicit perceptual "paletti" (proportional darkening floor & brightening ceiling per pixel
     luminance) with ZERO flat additive gray washout:
       - Zekrom dark armor keeps crisp staircase definition even in Night/Sunset.
       - Emboar jet-black matte fur stays rich dark charcoal without chalky gray washout.
       - Reshiram near-white feathers retain highlight headroom and crisp white balance.
       - Outlines (mat=6) stay razor-sharp and untouched by paletti/rim/bloom.
  5. Crisp dual-lobe separable emissive bloom: zero spill onto MAT_OUTLINE (6) / MAT_EYE (4),
     tighter body spill & gentler air halo so flames glow without fogging faces.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

# Canonical V5 presets (identical in Python, HTML5 JS, and future eidos GLSL/HLSL)
PRESETS_V5: dict[str, dict[str, Any]] = {
    "fixed": {
        "name": "Fixed",
        "az": 0.0,
        "el": 55.0,
        "w_match": 0.35,
        "bright": 1.04,
        "ao_weight": 0.28,
        "bloom_mult": 0.35,
        "light": (1.02, 1.02, 1.00),
        "shadow": (0.81, 0.79, 0.85),
        "deep": (0.69, 0.67, 0.76),
        "rim": None,
        "rim_str": 0.0,
    },
    "day": {
        "name": "Day",
        "az": 48.0,
        "el": 35.0,
        "w_match": 0.25,
        "bright": 1.00,
        "ao_weight": 0.26,
        "bloom_mult": 0.25,
        "light": (1.00, 0.99, 0.96),
        "shadow": (0.79, 0.77, 0.82),
        "deep": (0.67, 0.65, 0.73),
        "rim": None,
        "rim_str": 0.0,
    },
    "sunset": {
        "name": "Sunset",
        "az": 35.0,
        "el": 14.0,
        "w_match": 0.25,
        "bright": 1.00,
        "ao_weight": 0.26,
        "bloom_mult": 0.70,
        "light": (0.98, 0.85, 0.70),
        "shadow": (0.62, 0.54, 0.65),
        "deep": (0.53, 0.46, 0.56),
        "rim": (1.02, 0.76, 0.48),
        "rim_str": 0.07,
    },
    "night": {
        "name": "Night",
        "az": -38.0,
        "el": 44.0,
        "w_match": 0.25,
        "bright": 1.00,
        "ao_weight": 0.26,
        "bloom_mult": 1.00,
        "light": (0.76, 0.82, 0.94),
        "shadow": (0.49, 0.53, 0.71),
        "deep": (0.41, 0.45, 0.61),
        "rim": (0.78, 0.88, 1.05),
        "rim_str": 0.07,
    },
    "matched": {
        "name": "Matched",
        "az": 0.0,
        "el": 30.0,
        "w_match": 1.00,
        "bright": 1.00,
        "ao_weight": 0.26,
        "bloom_mult": 0.25,
        "light": (1.00, 1.00, 0.99),
        "shadow": (0.79, 0.77, 0.82),
        "deep": (0.67, 0.65, 0.73),
        "rim": None,
        "rim_str": 0.0,
    },
}

DEFAULT_DIR_LIGHT_ON = True
DEFAULT_DIR_LIGHT_STR = 0.045
DEFAULT_BLOOM_ON = True
DEFAULT_BLOOM_SCALE = 0.40


def clamp01(x: np.ndarray | float) -> np.ndarray | float:
    if isinstance(x, np.ndarray):
        return np.clip(x, 0.0, 1.0)
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def smoothstep(e0: float, e1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = clamp01((x - e0) / (e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def az_el_to_vec(az_deg: float, el_deg: float) -> np.ndarray:
    a = math.radians(az_deg)
    e = math.radians(el_deg)
    ce = math.cos(e)
    v = np.array([math.sin(a) * ce, math.sin(e), math.cos(a) * ce], dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / (n if n > 1e-8 else 1.0)


def _normalize_vec(v: Any) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    return arr / (n if n > 1e-8 else 1.0)


def compute_near_sil(alpha: np.ndarray) -> np.ndarray:
    """Compute exact 2px alpha-silhouette mask matching JS shadeBuffer:
    0 = interior, 1 = on border or 4-adjacent to transparent, 2 = within 2px cardinal / 1px diagonal.
    """
    h, w = alpha.shape
    opaque = alpha > 0
    near_sil = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            if not opaque[y, x]:
                continue
            if (
                x == 0
                or y == 0
                or x == w - 1
                or y == h - 1
                or not opaque[y, x - 1]
                or not opaque[y, x + 1]
                or not opaque[y - 1, x]
                or not opaque[y + 1, x]
            ):
                near_sil[y, x] = 1
            elif (
                x == 1
                or y == 1
                or x == w - 2
                or y == h - 2
                or not opaque[y, x - 2]
                or not opaque[y, x + 2]
                or not opaque[y - 2, x]
                or not opaque[y + 2, x]
                or not opaque[y - 1, x - 1]
                or not opaque[y - 1, x + 1]
                or not opaque[y + 1, x - 1]
                or not opaque[y + 1, x + 1]
            ):
                near_sil[y, x] = 2
    return near_sil


def _gauss_kernel(radius: int, sigma_scale: float) -> np.ndarray:
    sigma = max(0.8, radius * sigma_scale)
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(xs * xs) / (2.0 * sigma * sigma)).astype(np.float32)
    k /= float(k.sum())
    return k


def _blur_separable_em(
    em_u8: np.ndarray,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
    radius: int,
    sigma_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact separable Gaussian blur over premultiplied emissive RGBA matching JS blurSeparable."""
    h, w, _ = em_u8.shape
    kern = _gauss_kernel(radius, sigma_scale)
    ea = em_u8[..., 3].astype(np.float32) / 255.0
    pr = (em_u8[..., 0].astype(np.float32) / 255.0) * ea
    pg = (em_u8[..., 1].astype(np.float32) / 255.0) * ea
    pb = (em_u8[..., 2].astype(np.float32) / 255.0) * ea

    tmp_r = np.zeros((bh, bw), dtype=np.float32)
    tmp_g = np.zeros((bh, bw), dtype=np.float32)
    tmp_b = np.zeros((bh, bw), dtype=np.float32)
    row_r = pr[y0 : y0 + bh, :]
    row_g = pg[y0 : y0 + bh, :]
    row_b = pb[y0 : y0 + bh, :]
    for ki, d in enumerate(range(-radius, radius + 1)):
        kw = float(kern[ki])
        sx0 = x0 + d
        sx1 = sx0 + bw
        dst0 = max(0, -sx0)
        dst1 = bw - max(0, sx1 - w)
        src0 = max(0, sx0)
        src1 = min(w, sx1)
        if src1 > src0:
            tmp_r[:, dst0:dst1] += row_r[:, src0:src1] * kw
            tmp_g[:, dst0:dst1] += row_g[:, src0:src1] * kw
            tmp_b[:, dst0:dst1] += row_b[:, src0:src1] * kw

    out_r = np.zeros((bh, bw), dtype=np.float32)
    out_g = np.zeros((bh, bw), dtype=np.float32)
    out_b = np.zeros((bh, bw), dtype=np.float32)
    for ki, d in enumerate(range(-radius, radius + 1)):
        kw = float(kern[ki])
        sy0 = d
        sy1 = bh + d
        dst0 = max(0, -sy0)
        dst1 = bh - max(0, sy1 - bh)
        src0 = max(0, sy0)
        src1 = min(bh, sy1)
        if src1 > src0:
            out_r[dst0:dst1, :] += tmp_r[src0:src1, :] * kw
            out_g[dst0:dst1, :] += tmp_g[src0:src1, :] * kw
            out_b[dst0:dst1, :] += tmp_b[src0:src1, :] * kw
    return out_r, out_g, out_b


def apply_colored_bloom_v5(
    out_rgba: np.ndarray,
    em_rgba: np.ndarray,
    nrm: np.ndarray,
    radius: int,
    strength: float,
    tod_mult: float,
    mat_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int, int] | None]:
    """Crisp true-color dual-lobe separable bloom with normal-facing bounce (exact JS parity).

    Protects MAT_OUTLINE (6) and MAT_EYE (4) from bloom spill so faces, eyebrows, and dark
    flame borders remain razor-sharp.
    """
    out = out_rgba.copy()
    gain = float(strength) * float(tod_mult)
    if radius <= 0 or gain <= 0.005:
        return out, None, None

    em_mask = em_rgba[..., 3] > 0
    if not np.any(em_mask):
        return out, None, None

    h, w, _ = out.shape
    ys, xs = np.nonzero(em_mask)
    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    wgt = em_rgba[em_mask, 3].astype(np.float32) / 255.0
    sum_w = float(wgt.sum())
    em_color = (
        (
            int(round(float((em_rgba[em_mask, 0].astype(np.float32) * wgt).sum()) / sum_w)),
            int(round(float((em_rgba[em_mask, 1].astype(np.float32) * wgt).sum()) / sum_w)),
            int(round(float((em_rgba[em_mask, 2].astype(np.float32) * wgt).sum()) / sum_w)),
        )
        if sum_w > 0.0
        else None
    )

    r_tight = max(2, int(round(radius * 0.6)))
    r_wide = max(8, int(radius) * 2)
    x0 = max(0, min_x - r_wide)
    x1 = min(w - 1, max_x + r_wide)
    y0 = max(0, min_y - r_wide)
    y1 = min(h - 1, max_y + r_wide)
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1

    t_r, t_g, t_b = _blur_separable_em(em_rgba, x0, y0, bw, bh, r_tight, 0.55)
    w_r, w_g, w_b = _blur_separable_em(em_rgba, x0, y0, bw, bh, r_wide, 0.45)

    e_field = np.maximum(np.maximum(0.5 * t_r + 0.5 * w_r, 0.5 * t_g + 0.5 * w_g), 0.5 * t_b + 0.5 * w_b)
    br = 0.65 * t_r + 0.65 * w_r
    bg = 0.65 * t_g + 0.65 * w_g
    bb = 0.65 * t_b + 0.65 * w_b
    max_b = np.maximum(np.maximum(br, bg), bb)

    idx_xm = np.maximum(np.arange(bw) - 1, 0)
    idx_xp = np.minimum(np.arange(bw) + 1, bw - 1)
    idx_ym = np.maximum(np.arange(bh) - 1, 0)
    idx_yp = np.minimum(np.arange(bh) + 1, bh - 1)
    gx = e_field[:, idx_xp] - e_field[:, idx_xm]
    gy = -(e_field[idx_yp, :] - e_field[idx_ym, :])
    g_len = np.hypot(gx, gy)
    dz = g_len * 0.65
    inv_g = 1.0 / np.maximum(np.hypot(g_len, dz), 1e-8)

    sub_nrm = nrm[y0 : y1 + 1, x0 : x1 + 1]
    dot_f = sub_nrm[..., 0] * (gx * inv_g) + sub_nrm[..., 1] * (gy * inv_g) + sub_nrm[..., 2] * (dz * inv_g)
    facing = np.where(g_len > 1e-4, np.maximum(0.25, dot_f), 0.65).astype(np.float32)

    sub_out = out[y0 : y1 + 1, x0 : x1 + 1]
    sub_em_a = em_rgba[y0 : y1 + 1, x0 : x1 + 1, 3]
    hit_b = max_b > 0.002
    if mat_map is not None:
        sub_mat = mat_map[y0 : y1 + 1, x0 : x1 + 1]
        can_spill = (sub_mat != 6) & (sub_mat != 4)
    else:
        can_spill = np.ones_like(hit_b)
    opaque_hit = hit_b & (sub_out[..., 3] > 0) & can_spill
    if np.any(opaque_hit):
        k = np.where(sub_em_a > 0, gain * 0.20, gain * 0.65 * facing).astype(np.float32)
        sr = np.round(np.clip(sub_out[..., 0].astype(np.float32) / 255.0 + br * k, 0.0, 1.0) * 255.0).astype(np.uint8)
        sg = np.round(np.clip(sub_out[..., 1].astype(np.float32) / 255.0 + bg * k, 0.0, 1.0) * 255.0).astype(np.uint8)
        sb = np.round(np.clip(sub_out[..., 2].astype(np.float32) / 255.0 + bb * k, 0.0, 1.0) * 255.0).astype(np.uint8)
        sub_out[..., 0] = np.where(opaque_hit, sr, sub_out[..., 0])
        sub_out[..., 1] = np.where(opaque_hit, sg, sub_out[..., 1])
        sub_out[..., 2] = np.where(opaque_hit, sb, sub_out[..., 2])
        out[y0 : y1 + 1, x0 : x1 + 1] = sub_out

    bloom_img = np.zeros((h, w, 4), dtype=np.uint8)
    a_halo = np.clip((np.maximum(max_b, 0.0) ** 0.85) * gain * 0.85, 0.0, 1.0)
    halo_hit = hit_b & (a_halo > 0.012)
    if np.any(halo_hit):
        norm = 1.0 / (max_b + 0.06)
        sub_bl = bloom_img[y0 : y1 + 1, x0 : x1 + 1]
        sub_bl[halo_hit, 0] = np.round(np.clip(br[halo_hit] * norm[halo_hit], 0.0, 1.0) * 255.0).astype(np.uint8)
        sub_bl[halo_hit, 1] = np.round(np.clip(bg[halo_hit] * norm[halo_hit], 0.0, 1.0) * 255.0).astype(np.uint8)
        sub_bl[halo_hit, 2] = np.round(np.clip(bb[halo_hit] * norm[halo_hit], 0.0, 1.0) * 255.0).astype(np.uint8)
        sub_bl[halo_hit, 3] = np.round(a_halo[halo_hit] * 255.0).astype(np.uint8)
        bloom_img[y0 : y1 + 1, x0 : x1 + 1] = sub_bl

    return out, bloom_img, em_color


def composite_screen_bloom(
    base_rgba: np.ndarray,
    bloom_rgba: np.ndarray,
    sigma: float = 1.4,
    mat_map: np.ndarray | None = None,
) -> np.ndarray:
    """Composite crisp atmospheric screen-blended bloom halo onto a flat RGBA sheet image.

    Suppresses halo haze over MAT_OUTLINE (6), MAT_EYE (4), and non-emissive opaque body
    pixels so flames glow cleanly into the surrounding air without fogging out faces.
    """
    bf = bloom_rgba.astype(np.float32) / 255.0
    ba = bf[..., 3]
    pm = bf[..., :3] * ba[..., None]
    if sigma > 0.05:
        pm_r = gaussian_filter(pm[..., 0], sigma=sigma, mode="constant", cval=0.0)
        pm_g = gaussian_filter(pm[..., 1], sigma=sigma, mode="constant", cval=0.0)
        pm_b = gaussian_filter(pm[..., 2], sigma=sigma, mode="constant", cval=0.0)
        ba_b = gaussian_filter(ba, sigma=sigma, mode="constant", cval=0.0)
        pm = np.stack([pm_r, pm_g, pm_b], axis=-1)
        ba = ba_b

    base = base_rgba.astype(np.float32) / 255.0
    base_rgb = base[..., :3]
    base_a = base[..., 3]

    if mat_map is not None:
        halo_mult = np.where(
            base_a <= 0.01,
            1.0,
            np.where(
                mat_map == 5,
                1.0,
                np.where((mat_map == 6) | (mat_map == 4), 0.0, 0.35),
            ),
        ).astype(np.float32)
    else:
        halo_mult = np.where(base_a <= 0.01, 1.0, 0.35).astype(np.float32)

    ba_eff = ba * halo_mult
    pm_eff = pm * halo_mult[..., None]

    screened = 1.0 - (1.0 - base_rgb) * (1.0 - np.clip(pm_eff, 0.0, 1.0))
    out_a = np.clip(base_a + ba_eff * (1.0 - base_a), 0.0, 1.0)
    out_rgb = np.where(
        base_a[..., None] > 0.01,
        base_rgb * (1.0 - ba_eff[..., None]) + screened * ba_eff[..., None],
        np.where(out_a[..., None] > 1e-4, pm_eff / np.maximum(out_a[..., None], 1e-4), 0.0),
    )
    out = np.zeros_like(base_rgba, dtype=np.uint8)
    out[..., :3] = np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.round(out_a * 255.0), 0, 255).astype(np.uint8)
    return out


def shade_sprite_v5(
    albedo_rgba: np.ndarray,
    normal: np.ndarray,
    ao: np.ndarray,
    mat_map: np.ndarray,
    l_cal: Any,
    preset_key: str = "day",
    l_dyn: Any | None = None,
    w_match: float | None = None,
    ao_weight: float | None = None,
    bright: float | None = None,
    dir_light_on: bool = DEFAULT_DIR_LIGHT_ON,
    dir_light_str: float = DEFAULT_DIR_LIGHT_STR,
    emissive_rgba: np.ndarray | None = None,
    bloom_on: bool = DEFAULT_BLOOM_ON,
    bloom_radius: int = 0,
    bloom_strength: float = 0.0,
    bloom_scale: float = DEFAULT_BLOOM_SCALE,
    bg_mode: str = "studio",
    return_bloom: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray | None, tuple[int, int, int] | None]:
    """Unified luminance-aware V5 cel shader with explicit paletti (1:1 parity with JS shadeBuffer)."""
    p = PRESETS_V5[preset_key]
    h, w, _ = albedo_rgba.shape
    alpha = albedo_rgba[..., 3]
    valid = alpha > 0

    alb = albedo_rgba[..., :3].astype(np.float32) / 255.0
    nrm = np.asarray(normal, dtype=np.float32)
    ao_f = np.clip(np.asarray(ao, dtype=np.float32), 0.0, 1.0)
    L_cal = _normalize_vec(l_cal)
    L_dyn = _normalize_vec(l_dyn) if l_dyn is not None else az_el_to_vec(p["az"], p["el"])

    wm = float(p["w_match"] if w_match is None else w_match)
    ao_w = float(p["ao_weight"] if ao_weight is None else ao_weight)
    br_k = float(p["bright"] if bright is None else bright)

    e = _normalize_vec(wm * L_cal + (1.0 - wm) * L_dyn)
    ez_pos = float(clamp01(max(0.15, min(0.98, float(e[2])))))
    t_mid = 0.20 + 0.56 * ez_pos
    t_deep = max(0.04, t_mid - 0.26)
    t_catch = min(0.93, t_mid + 0.20)
    soft = 0.0

    l_col = np.array([p["light"][0] * br_k, p["light"][1] * br_k, p["light"][2] * br_k], dtype=np.float32)
    s_col = np.array(p["shadow"], dtype=np.float32)
    ds_col = np.array(p["deep"], dtype=np.float32)
    l_luma = float(0.299 * l_col[0] + 0.587 * l_col[1] + 0.114 * l_col[2])
    s_luma = max(0.001, float(0.299 * s_col[0] + 0.587 * s_col[1] + 0.114 * s_col[2]))
    ds_luma = max(0.001, float(0.299 * ds_col[0] + 0.587 * ds_col[1] + 0.114 * ds_col[2]))

    back_rim_amt = float(smoothstep(0.35, -0.55, float(L_dyn[2]))) * (1.0 - wm * 0.65)
    rim_col = (
        np.array(p["rim"], dtype=np.float32)
        if p["rim"] is not None
        else np.array([l_col[0] * 1.15, l_col[1] * 1.12, l_col[2] * 1.06], dtype=np.float32)
    )
    if bg_mode == "indoor":
        key_col = np.array([0.68, 0.98, 1.08], dtype=np.float32)
    elif bg_mode == "outdoor_night":
        key_col = np.array([0.70, 0.88, 1.15], dtype=np.float32)
    else:
        key_col = l_col

    near_sil = compute_near_sil(alpha)
    out_rgb = np.zeros((h, w, 3), dtype=np.float32)

    # Material 6: outlines (zero paletti, zero rim, zero bloom)
    m6 = valid & (mat_map == 6)
    if np.any(m6):
        out_rgb[m6] = alb[m6] * (0.74 + 0.26 * s_col)[None, :]

    # Material 5: emissive (100% self-lit)
    m5 = valid & (mat_map == 5)
    if np.any(m5):
        out_rgb[m5] = np.clip(alb[m5] * 1.05, 0.0, 1.0)

    # Material 4: eyes
    m4 = valid & (mat_map == 4)
    if np.any(m4):
        lid = (0.91 + 0.09 * smoothstep(-0.25, 0.45, nrm[m4, 1]))[..., None]
        out_rgb[m4] = alb[m4] * lid * (0.80 + 0.20 * l_col)[None, :]

    # Materials 1, 2, 3: hue-safe shadows, proportional perceptual paletti, material-strict catchlight & rim
    ms = valid & np.isin(mat_map, (1, 2, 3))
    if np.any(ms):
        a_s = alb[ms]
        n_s = nrm[ms]
        ao_s = ao_f[ms]
        m_s = mat_map[ms]
        ns_s = near_sil[ms]

        nx, ny, nz = n_s[:, 0], n_s[:, 1], n_s[:, 2]
        s_hyb = wm * (nx * L_cal[0] + ny * L_cal[1] + nz * L_cal[2]) + (1.0 - wm) * (
            nx * L_dyn[0] + ny * L_dyn[1] + nz * L_dyn[2]
        )
        sh = s_hyb * ((1.0 - ao_w) + ao_w * ao_s)

        luma = 0.299 * a_s[:, 0] + 0.587 * a_s[:, 1] + 0.114 * a_s[:, 2]
        dark_t = 1.0 - smoothstep(0.06, 0.38, luma)
        hi_w = smoothstep(0.76, 0.96, luma)
        is_hard = (m_s == 2) | (m_s == 3)

        off = np.where(m_s == 2, 0.025, np.where(m_s == 3, 0.010, 0.0)).astype(np.float32)
        if soft <= 0.0:
            w_shad = (sh >= t_deep + off).astype(np.float32)[..., None]
            w_lit = (sh >= t_mid + off).astype(np.float32)[..., None]
            w_catch = (sh >= t_catch).astype(np.float32)[..., None]
        else:
            w_shad = smoothstep(t_deep + off - soft, t_deep + off + soft, sh)[..., None]
            w_lit = smoothstep(t_mid + off - soft, t_mid + off + soft, sh)[..., None]
            w_catch = smoothstep(t_catch - soft, t_catch + soft, sh)[..., None]

        # Hue-safe shadow tinting (prevents pure yellows/golds turning olive-green under cool shadows)
        warm_y = smoothstep(0.08, 0.35, a_s[:, 0] - a_s[:, 2]) * smoothstep(0.28, 0.65, a_s[:, 1])
        wy_k = (warm_y * 0.60)[..., None]
        s_neu = np.array([s_luma * 1.04, s_luma * 0.96, s_luma * 0.92], dtype=np.float32)[None, :]
        ds_neu = np.array([ds_luma * 1.04, ds_luma * 0.96, ds_luma * 0.92], dtype=np.float32)[None, :]
        s_safe = s_col[None, :] + (s_neu - s_col[None, :]) * wy_k
        ds_safe = ds_col[None, :] + (ds_neu - ds_col[None, :]) * wy_k

        # Explicit proportional darkening floor (ZERO flat additive gray washout!)
        deep_min = 0.45 + 0.30 * dark_t
        shad_min = 0.58 + 0.28 * dark_t
        dl = np.maximum(0.299 * ds_safe[:, 0] + 0.587 * ds_safe[:, 1] + 0.114 * ds_safe[:, 2], 1e-4)
        sl = np.maximum(0.299 * s_safe[:, 0] + 0.587 * s_safe[:, 1] + 0.114 * s_safe[:, 2], 1e-4)
        ds_eff = ds_safe * np.maximum(1.0, deep_min / dl)[..., None]
        s_eff = s_safe * np.maximum(1.0, shad_min / sl)[..., None]

        sat_deep = np.where(m_s == 1, 1.04, np.where(m_s == 2, 1.025, 1.00)).astype(np.float32)[..., None]
        sat_shad = np.where(m_s == 1, 1.035, np.where(m_s == 2, 1.02, 1.00)).astype(np.float32)[..., None]
        hi_shad_scale = (1.0 - 0.06 * hi_w).astype(np.float32)[..., None]

        luma_c = luma[..., None]
        alb_deep = np.clip(luma_c + (a_s - luma_c) * sat_deep, 0.0, 1.0)
        alb_shad = np.clip(luma_c + (a_s - luma_c) * sat_shad, 0.0, 1.0)
        c_deep = alb_deep * ds_eff * hi_shad_scale
        c_shad = alb_shad * s_eff * hi_shad_scale

        # Proportional lit band lifting on dark materials (keeps Night dark armor crisp)
        l_min = 0.80 + 0.16 * dark_t
        l_dark_boost = np.maximum(1.0, l_min / max(l_luma, 1e-4))
        dark_boost_w = dark_t * np.where(is_hard, 0.85, 0.45)
        l_scale = 1.0 + (l_dark_boost - 1.0) * dark_boost_w
        l_col_lit = l_col[None, :] * l_scale[..., None]

        l_neu = (0.65 * l_col + 0.35 * l_luma)[None, :]
        l_col_eff = l_col_lit + (l_neu - l_col_lit) * (hi_w * 0.35)[..., None]
        lit_headroom = (1.0 - 0.06 * hi_w)[..., None]
        c_lit = a_s * l_col_eff * lit_headroom

        # Material-strict catchlight (hard armor/claws gleam; dark matte fur stays rich!)
        catch_amt = np.where(
            is_hard,
            0.0285 + 0.021 * dark_t + 0.011 * hi_w,
            0.013 * hi_w,
        ).astype(np.float32)[..., None]
        c_catch = c_lit + catch_amt * l_col_eff

        rgb = c_deep + (c_shad - c_deep) * w_shad
        rgb = rgb + (c_lit - rgb) * w_lit
        rgb = rgb + (c_catch - rgb) * w_catch

        # Material-distinct grazing rim (Dir Light)
        if dir_light_on and dir_light_str > 0.001:
            mat_rim_mult = np.where(is_hard, 1.25 + 0.35 * dark_t, 0.55).astype(np.float32)
            lxy_len = float(math.hypot(float(L_dyn[0]), float(L_dyn[1])))
            lx2 = float(L_dyn[0]) / lxy_len if lxy_len > 0.08 else float(L_dyn[0])
            ly2 = float(L_dyn[1]) / lxy_len if lxy_len > 0.08 else float(L_dyn[1])
            dir_xy = np.maximum(0.0, nx * lx2 + ny * ly2)

            sil_mult = np.where(ns_s == 1, 1.15, np.where(ns_s == 2, 0.85, 0.0)).astype(np.float32)
            sil_rim = np.where((ns_s > 0) & (dir_xy > 0.04), (dir_xy ** 0.95) * sil_mult, 0.0)
            graze = smoothstep(0.03, 0.24, 1.0 - np.maximum(0.0, nz))
            ridge_pow = np.where(is_hard, 1.05, 1.30).astype(np.float32)
            ridge_mul = np.where(is_hard, 1.30, 1.05).astype(np.float32)
            ridge_rim = graze * (dir_xy ** ridge_pow) * ridge_mul
            rim_raw = np.maximum(sil_rim, ridge_rim) * smoothstep(0.38, 0.82, ao_s)
            rim_mask = smoothstep(0.12, 0.50, rim_raw)
            k_amt = (rim_mask * float(dir_light_str) * 0.78 * mat_rim_mult)[..., None]
            rgb = rgb + key_col[None, :] * k_amt * (0.76 + 0.24 * a_s)

        # Atmosphere / Backlight 2px silhouette rim
        has_ns = ns_s > 0
        if np.any(has_ns):
            if p["rim"] is not None:
                n_dot_e = nx * e[0] + ny * e[1]
                base_rim = np.where((n_dot_e > 0.14) & (sh > 0.20), float(p["rim_str"]), 0.0)
            else:
                base_rim = np.zeros_like(sh)
            dyn_rim = back_rim_amt * 0.15 if back_rim_amt > 0.01 else 0.0
            tr = np.where(has_ns, np.maximum(base_rim, dyn_rim), 0.0).astype(np.float32)[..., None]
            rgb = rgb + tr * rim_col[None, :] * (0.38 + 0.62 * a_s)

        # Final global hue-preserving luminance guardrail clamp (Paletti)
        y_cur = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        y_min = luma * (0.41 + 0.30 * dark_t)
        y_max = np.minimum(1.0, luma * (1.12 - 0.18 * hi_w) + np.where(is_hard, 0.05, 0.02))
        scale_clamp = np.ones_like(y_cur)
        lo_hit = (y_cur > 1e-4) & (y_cur < y_min)
        hi_hit = (y_cur > 1e-4) & (y_cur > y_max)
        scale_clamp = np.where(lo_hit, y_min / np.maximum(y_cur, 1e-4), scale_clamp)
        scale_clamp = np.where(hi_hit, y_max / np.maximum(y_cur, 1e-4), scale_clamp)
        rgb = rgb * scale_clamp[..., None]

        out_rgb[ms] = rgb

    out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    out_rgba[valid, :3] = np.round(np.clip(out_rgb[valid], 0.0, 1.0) * 255.0).astype(np.uint8)
    out_rgba[valid, 3] = 255

    bloom_img = None
    em_color = None
    if (
        bloom_on
        and bloom_scale > 0.001
        and emissive_rgba is not None
        and bloom_radius > 0
        and bloom_strength > 0.0
    ):
        out_rgba, bloom_img, em_color = apply_colored_bloom_v5(
            out_rgba,
            emissive_rgba,
            nrm,
            radius=int(bloom_radius),
            strength=float(bloom_strength) * float(bloom_scale),
            tod_mult=float(p["bloom_mult"]),
            mat_map=mat_map,
        )

    if return_bloom:
        return out_rgba, bloom_img, em_color
    return out_rgba
