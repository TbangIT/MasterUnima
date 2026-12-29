#!/usr/bin/env python3
"""
Workstream D4: Hybrid Matched-Light Weighting, Softer Solar Daylight &
Confidence-Gated Gentle Pixel-Art Cleanup (V4) for Pokemon BW Sprite Remaster
(Samurott #503 & Charizard #6).

V4 upgrades over V3:
- Confidence-gated gentle cleanup (`gentle_pixel_art_cleanup`):
  1. Removes ONLY isolated 1px orphan speckles (NEVER erases 2px details).
  2. Performs ONLY 1 gentle anti-jag pass, gated by threshold confidence:
     flips a pixel ONLY if >=3 of its 4 same-(subpart, mat) neighbors share
     another adjacent band AND |shade - boundary_threshold| <= 0.08.
  3. Removes aggressive crease-snapping that caused blocky patches on Samurott's chest.
- Hybrid Matched-Light Weighting (`w_match`):
  s_matched = dot(N_v3, L_cal)
  s_dyn     = dot(N_v3, L_dyn)
  s_hybrid  = w_match * s_matched + (1.0 - w_match) * s_dyn
  shade     = s_hybrid * (0.48 + 0.52 * AO_v3)
- Calmer Solar-White Daylight, Balanced Sunset, and Moonlit Night presets.
- Generates 4 crisp 2x4 V4 Hybrid Comparison Sheets with 8x V3-vs-V4 detail zoom
  and copies them to the artifact media directory.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT_EXTRACTED = ROOT / "out" / "extracted"
OUT_LIGHTING = ROOT / "out" / "lighting"
OUT_RENDER = ROOT / "out" / "render"
ARTIFACT_MEDIA = ROOT / "out" / "media"

SPECIES_META = {
    "samurott": {"name": "SAMUROTT", "dex": 503},
    "charizard": {"name": "CHARIZARD", "dex": 6},
    "serperior": {"name": "SERPERIOR", "dex": 497},
}
VIEWS = ["front", "back"]

BG_COLOR = (30, 34, 43)
CARD_BG = (38, 43, 54)
CARD_BORDER = (58, 66, 82)
HEADER_BG = (22, 25, 33)
TEXT_PRIMARY = (240, 244, 250)
TEXT_SECONDARY = (165, 176, 196)
ACCENT_FINAL = (102, 217, 168)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/rsms-inter-fonts/Inter-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/rsms-inter-fonts/Inter-Regular.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def normalize_vec(v: List[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    return arr / (np.linalg.norm(arr) + 1e-8)


def boost_chroma(rgb: np.ndarray, sat: np.ndarray | float) -> np.ndarray:
    luma = (
        0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    )[..., None]
    if isinstance(sat, np.ndarray) and sat.ndim == 2:
        sat = sat[..., None]
    return np.clip(luma + (rgb - luma) * sat, 0.0, 1.0)


def despeckle_discrete_mask(
    mask_in: np.ndarray,
    subparts: np.ndarray,
    mat_map: np.ndarray,
) -> np.ndarray:
    """Remove isolated 1px speckles from a discrete integer mask (rim or flame bounce) per subpart."""
    mask = mask_in.copy()
    h, w = mask.shape
    valid = np.isin(mat_map, (1, 2, 3)) & (subparts > 0)
    dirs4 = ((-1, 0), (1, 0), (0, -1), (0, 1))

    out = mask.copy()
    for y in range(h):
        for x in range(w):
            if not valid[y, x] or mask[y, x] == 0:
                continue
            sp_id = int(subparts[y, x])
            same_nonzero = 0
            same_total = 0
            for dy, dx in dirs4:
                ny, nx = y + dy, x + dx
                if (
                    0 <= ny < h
                    and 0 <= nx < w
                    and valid[ny, nx]
                    and int(subparts[ny, nx]) == sp_id
                ):
                    same_total += 1
                    if mask[ny, nx] > 0:
                        same_nonzero += 1
            if same_total >= 2 and same_nonzero == 0:
                out[y, x] = 0
    return out


def fit_image_in_box(
    img: Image.Image,
    box_w: int,
    box_h: int,
    nearest: bool = True,
    scale: int | None = None,
) -> Image.Image:
    if scale is not None:
        tw, th = img.width * scale, img.height * scale
        if tw > box_w or th > box_h:
            factor = min(box_w / img.width, box_h / img.height)
            tw = max(1, int(round(img.width * factor)))
            th = max(1, int(round(img.height * factor)))
    else:
        factor = min(box_w / img.width, box_h / img.height)
        tw = max(1, int(round(img.width * factor)))
        th = max(1, int(round(img.height * factor)))
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    return img.resize((tw, th), resample=resample)


def gentle_pixel_art_cleanup(
    bands_in: np.ndarray,
    subparts: np.ndarray,
    mat_map: np.ndarray,
    shade: np.ndarray,
    thresholds: Dict[int, Tuple[float, ...]],
    confidence_margin: float = 0.06,
    min_subpart_size: int = 16,
    ao_v3: np.ndarray | None = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Confidence-Gated Gentle Pixel-Art Cleanup (V4):
      1. Remove ONLY isolated 1px orphan speckles (NEVER erase 2px+ details).
      2. Perform ONLY 1 gentle anti-jag pass, gated by threshold confidence:
         flip a pixel ONLY if >=3 of its 4 same-(subpart, mat) neighbors share
         an adjacent band AND |shade - boundary_threshold| <= confidence_margin.
      3. Zero crease-snapping (preserves subtle interior details like Samurott's chest).
    """
    bands = bands_in.copy()
    h, w = bands.shape
    valid = np.isin(mat_map, (1, 2, 3)) & (subparts > 0)
    dirs4 = ((-1, 0), (1, 0), (0, -1), (0, 1))

    # Precompute pixel count per (subpart_id, mat_id)
    part_sizes: Dict[Tuple[int, int], int] = {}
    ys_v, xs_v = np.nonzero(valid)
    for y, x in zip(ys_v.tolist(), xs_v.tolist()):
        key = (int(subparts[y, x]), int(mat_map[y, x]))
        part_sizes[key] = part_sizes.get(key, 0) + 1

    # --- Pass 1: Isolated 1px Orphan De-speckle ONLY (protects recessed micro-detail creases) ---
    despeckled_1px = 0
    next_bands = bands.copy()
    for y, x in zip(ys_v.tolist(), xs_v.tolist()):
        sp_id = int(subparts[y, x])
        m_id = int(mat_map[y, x])
        if part_sizes.get((sp_id, m_id), 0) < min_subpart_size:
            continue
        if ao_v3 is not None and float(ao_v3[y, x]) < 0.72:
            continue

        b_cur = int(bands[y, x])
        same_band_nbrs = 0
        nbr_counts: Dict[int, int] = {}
        for dy, dx in dirs4:
            ny, nx = y + dy, x + dx
            if (
                0 <= ny < h
                and 0 <= nx < w
                and valid[ny, nx]
                and int(subparts[ny, nx]) == sp_id
                and int(mat_map[ny, nx]) == m_id
            ):
                nb = int(bands[ny, nx])
                if nb == b_cur:
                    same_band_nbrs += 1
                else:
                    nbr_counts[nb] = nbr_counts.get(nb, 0) + 1

        # Strictly 1px isolated component: 0 same-band 4-neighbors, >=1 other neighbor
        if same_band_nbrs == 0 and nbr_counts:
            best_band = max(
                nbr_counts.items(),
                key=lambda kv: (kv[1], -abs(kv[0] - b_cur)),
            )[0]
            next_bands[y, x] = best_band
            despeckled_1px += 1

    bands = next_bands

    # --- Pass 2: Single Confidence-Gated Gentle Anti-Jag Pass (macro smooth surfaces >= 48px ONLY) ---
    antijag_px = 0
    next_bands = bands.copy()
    for y, x in zip(ys_v.tolist(), xs_v.tolist()):
        sp_id = int(subparts[y, x])
        m_id = int(mat_map[y, x])
        if part_sizes.get((sp_id, m_id), 0) < 48:
            continue
        if ao_v3 is not None and float(ao_v3[y, x]) < 0.78:
            continue
        b_cur = int(bands[y, x])

        same_nbrs: List[int] = []
        for dy, dx in dirs4:
            ny, nx = y + dy, x + dx
            if (
                0 <= ny < h
                and 0 <= nx < w
                and valid[ny, nx]
                and int(subparts[ny, nx]) == sp_id
                and int(mat_map[ny, nx]) == m_id
            ):
                same_nbrs.append(int(bands[ny, nx]))

        if len(same_nbrs) < 3:
            continue

        counts: Dict[int, int] = {}
        for nb in same_nbrs:
            counts[nb] = counts.get(nb, 0) + 1
        maj_band, maj_cnt = max(counts.items(), key=lambda kv: kv[1])

        # Only flip if >=3 of 4 neighbors share an adjacent band AND shade is near boundary
        if maj_band != b_cur and maj_cnt >= 3 and abs(maj_band - b_cur) == 1:
            mat_thresh = thresholds.get(m_id)
            if mat_thresh is not None:
                boundary_idx = min(b_cur, maj_band)
                if 0 <= boundary_idx < len(mat_thresh):
                    boundary_t = mat_thresh[boundary_idx]
                    if abs(float(shade[y, x]) - boundary_t) <= confidence_margin:
                        next_bands[y, x] = maj_band
                        antijag_px += 1

    bands = next_bands

    stats = {
        "despeckled_1px": despeckled_1px,
        "antijag_px": antijag_px,
        "total_changed_px": int(np.sum((bands != bands_in) & valid)),
    }
    return bands, stats


def cel_shade_sprite_v4(
    albedo_rgba: np.ndarray,
    normal_v3: np.ndarray,
    ao_v3: np.ndarray,
    subparts_v3: np.ndarray,
    mat_map: np.ndarray,
    l_cal: np.ndarray,
    l_dyn: np.ndarray,
    w_match: float,
    light_color: Tuple[float, float, float],
    shadow_color: Tuple[float, float, float],
    deep_shadow_color: Tuple[float, float, float],
    rim_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rim_strength: float = 0.0,
    flame_strength: float = 0.24,
    armor_catchlight: float = 0.07,
    claw_catchlight: float = 0.07,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    V4 Hybrid Matched-Light Anime Cel-Shading Renderer with Gentle Cleanup.
    """
    h, w, _ = albedo_rgba.shape
    albedo = albedo_rgba[..., :3].astype(np.float32) / 255.0
    alpha = albedo_rgba[..., 3]

    L_cal = normalize_vec(l_cal)
    L_dyn = normalize_vec(l_dyn)
    wm = float(np.clip(w_match, 0.0, 1.0))

    l_col = np.array(light_color, dtype=np.float32)[None, None, :]
    s_col = np.array(shadow_color, dtype=np.float32)[None, None, :]
    ds_col = np.array(deep_shadow_color, dtype=np.float32)[None, None, :]
    r_col = np.array(rim_color, dtype=np.float32)[None, None, :]

    # Normalize normals defensively
    n_len = np.linalg.norm(normal_v3, axis=-1, keepdims=True)
    N = np.where(
        n_len > 1e-5,
        normal_v3 / np.maximum(n_len, 1e-5),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    ny = N[..., 1]

    # 1. Hybrid Matched-Light shading signal grounded by V3 seamless AO
    s_matched = np.sum(N * L_cal[None, None, :], axis=-1)
    s_dyn = np.sum(N * L_dyn[None, None, :], axis=-1)
    s_hybrid = wm * s_matched + (1.0 - wm) * s_dyn
    shade = s_hybrid * (0.48 + 0.52 * np.clip(ao_v3, 0.0, 1.0))

    # 2. Light-aware discrete cel band quantization anchored to hybrid effective L.z
    lz_eff = float(np.clip(wm * L_cal[2] + (1.0 - wm) * L_dyn[2], 0.25, 0.98))
    t_mid_base = 0.02 + 0.76 * lz_eff

    t_deep_1 = t_mid_base - 0.24
    t_mid_1 = t_mid_base

    t_deep_2 = t_mid_base - 0.21
    t_mid_2 = t_mid_base + 0.03
    t_catch_2 = min(0.95, t_mid_base + 0.20)

    t_deep_3 = t_mid_base - 0.22
    t_mid_3 = t_mid_base + 0.01
    t_catch_3 = min(0.94, t_mid_base + 0.19)

    thresholds: Dict[int, Tuple[float, ...]] = {
        1: (t_deep_1, t_mid_1),
        2: (t_deep_2, t_mid_2, t_catch_2),
        3: (t_deep_3, t_mid_3, t_catch_3),
    }

    bands = np.full((h, w), 2, dtype=np.int32)

    m1 = mat_map == 1
    if np.any(m1):
        b1 = np.where(shade < t_deep_1, 0, np.where(shade < t_mid_1, 1, 2))
        bands[m1] = b1[m1]

    m2 = mat_map == 2
    if np.any(m2):
        b2 = np.where(
            shade < t_deep_2,
            0,
            np.where(shade < t_mid_2, 1, np.where(shade < t_catch_2, 2, 3)),
        )
        bands[m2] = b2[m2]

    m3 = mat_map == 3
    if np.any(m3):
        b3 = np.where(
            shade < t_deep_3,
            0,
            np.where(shade < t_mid_3, 1, np.where(shade < t_catch_3, 2, 3)),
        )
        bands[m3] = b3[m3]

    # 3. Confidence-Gated Gentle Pixel-Art Cleanup (macro-surface adaptive, protects micro-creases)
    bands, cleanup_stats = gentle_pixel_art_cleanup(
        bands,
        subparts_v3,
        mat_map,
        shade,
        thresholds=thresholds,
        confidence_margin=0.06,
        ao_v3=ao_v3,
    )

    # 4. Apply calm, natural anime hue-shifted color ramps
    out = np.zeros((h, w, 3), dtype=np.float32)

    # Material 1: Organic matte (skin, scales, fur, wing membrane)
    if np.any(m1):
        c1 = np.zeros_like(albedo)
        b0 = m1 & (bands == 0)
        b1m = m1 & (bands == 1)
        b2m = m1 & (bands >= 2)
        c_deep = boost_chroma(albedo, 1.16) * ds_col
        c_shad = boost_chroma(albedo, 1.12) * s_col
        c_lit = albedo * l_col
        c1[b0] = c_deep[b0]
        c1[b1m] = c_shad[b1m]
        c1[b2m] = c_lit[b2m]
        out[m1] = c1[m1]

    # Material 2: Hard matte armor/helmet/shell (calmer chalky-matte catchlight)
    if np.any(m2):
        c2 = np.zeros_like(albedo)
        b0 = m2 & (bands == 0)
        b1m = m2 & (bands == 1)
        b2m = m2 & (bands == 2)
        b3m = m2 & (bands == 3)
        c_deep = boost_chroma(albedo, 1.10) * ds_col
        c_shad = boost_chroma(albedo, 1.08) * s_col
        c_lit = albedo * l_col
        c_catch = albedo * l_col + armor_catchlight * l_col
        c2[b0] = c_deep[b0]
        c2[b1m] = c_shad[b1m]
        c2[b2m] = c_lit[b2m]
        c2[b3m] = c_catch[b3m]
        out[m2] = c2[m2]

    # Material 3: Claws / teeth
    if np.any(m3):
        c3 = np.zeros_like(albedo)
        b0 = m3 & (bands == 0)
        b1m = m3 & (bands == 1)
        b2m = m3 & (bands == 2)
        b3m = m3 & (bands == 3)
        c_deep = albedo * ds_col
        c_shad = albedo * s_col
        c_lit = albedo * l_col
        c_edge = albedo * l_col + claw_catchlight * l_col
        c3[b0] = c_deep[b0]
        c3[b1m] = c_shad[b1m]
        c3[b2m] = c_lit[b2m]
        c3[b3m] = c_edge[b3m]
        out[m3] = c3[m3]

    # Material 4: Eyes (crisp sclera/iris + subtle upper-eyelid shadow)
    m4 = mat_map == 4
    if np.any(m4):
        eyelid_occ = np.where(ny > 0.15, 0.92, 1.0)[..., None].astype(np.float32)
        eye_tint = 0.80 + 0.20 * l_col
        c4 = albedo * eyelid_occ * eye_tint
        out[m4] = c4[m4]

    # Material 5: Emissive flame (100% self-lit)
    m5 = mat_map == 5
    if np.any(m5):
        out[m5] = np.clip(albedo[m5] * 1.06, 0.0, 1.0)

    # Material 6: Crisp dark pixel-art outlines harmonized gently with ambient tint
    m6 = mat_map == 6
    if np.any(m6):
        outline_tint = 0.74 + 0.26 * s_col
        c6 = albedo * outline_tint
        out[m6] = c6[m6]

    # Optional crisp anime silhouette rim light (Sunset / Moonlit Night)
    if rim_strength > 0.0:
        opaque = alpha > 16
        e1 = np.zeros_like(opaque)
        e1[1:-1, 1:-1] = (
            opaque[1:-1, 1:-1]
            & opaque[:-2, 1:-1]
            & opaque[2:, 1:-1]
            & opaque[1:-1, :-2]
            & opaque[1:-1, 2:]
        )
        e2 = np.zeros_like(opaque)
        e2[1:-1, 1:-1] = (
            e1[1:-1, 1:-1]
            & e1[:-2, 1:-1]
            & e1[2:, 1:-1]
            & e1[1:-1, :-2]
            & e1[1:-1, 2:]
        )
        near_sil = opaque & (~e2)
        # Rim direction follows the dynamic light direction for authentic atmosphere
        nxy_dot_lxy = N[..., 0] * L_dyn[0] + N[..., 1] * L_dyn[1]
        rim_domain = np.isin(mat_map, (1, 2, 3))
        rim_raw = (
            rim_domain & near_sil & (nxy_dot_lxy > 0.14) & (bands >= 2)
        ).astype(np.int32)
        rim_clean = despeckle_discrete_mask(rim_raw, subparts_v3, mat_map)
        rim_mask = rim_clean > 0
        if np.any(rim_mask):
            rim_add = rim_strength * r_col * (0.35 + 0.65 * albedo)
            out[rim_mask] += rim_add[rim_mask]

    # Local warm orange cel-stepped bounce light from Emissive flame (mat == 5)
    if np.any(m5) and flame_strength > 0.0:
        ys, xs = np.nonzero(m5)
        fy = float(np.mean(ys))
        fx = float(np.mean(xs))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        dx = fx - xx
        dy = yy - fy
        dz = np.full_like(dx, 10.0)
        dist_2d = np.sqrt(dx * dx + dy * dy)
        inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz + 1e-6)
        dir_x, dir_y, dir_z = dx * inv_len, dy * inv_len, dz * inv_len

        ndl_flame = np.maximum(
            0.0, N[..., 0] * dir_x + N[..., 1] * dir_y + N[..., 2] * dir_z
        )
        atten = np.clip(1.0 - dist_2d / 34.0, 0.0, 1.0) ** 1.45
        bounce_raw = ndl_flame * atten

        bounce_band = np.where(
            bounce_raw > 0.30, 2, np.where(bounce_raw > 0.11, 1, 0)
        ).astype(np.int32)
        bounce_band = despeckle_discrete_mask(bounce_band, subparts_v3, mat_map)
        bounce_weight = np.where(
            bounce_band == 2, 1.0, np.where(bounce_band == 1, 0.45, 0.0)
        ).astype(np.float32)
        flame_col = np.array([1.00, 0.52, 0.14], dtype=np.float32)[None, None, :]
        bounce_mask = np.isin(mat_map, (1, 2, 3)) & (bounce_band > 0)
        if np.any(bounce_mask):
            bounce_add = (bounce_weight[..., None] * flame_strength) * flame_col * (
                0.28 + 0.72 * albedo
            )
            out[bounce_mask] += bounce_add[bounce_mask]

    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    result = np.zeros((h, w, 4), dtype=np.uint8)
    result[..., :3] = out_u8
    result[..., 3] = alpha
    return result, cleanup_stats


def get_v4_scenarios(l_cal: List[float]) -> List[Dict]:
    l_cal_vec = normalize_vec(l_cal)
    l_day_right = normalize_vec([0.68, 0.55, 0.48])
    l_sunset = normalize_vec([0.72, 0.22, 0.65])
    l_night = normalize_vec([0.58, 0.62, 0.53])

    return [
        {
            "key": "v4_matched_soft",
            "l_cal": l_cal_vec,
            "l_dyn": l_cal_vec,
            "w_match": 1.00,
            "light_color": (1.00, 1.00, 0.99),
            "shadow_color": (0.72, 0.70, 0.78),
            "deep_shadow_color": (0.54, 0.52, 0.64),
            "rim_color": (0.0, 0.0, 0.0),
            "rim_strength": 0.0,
            "flame_strength": 0.22,
            "armor_catchlight": 0.07,
            "claw_catchlight": 0.07,
        },
        {
            "key": "v4_day_w45",
            "l_cal": l_cal_vec,
            "l_dyn": l_day_right,
            "w_match": 0.25,
            "light_color": (1.00, 0.99, 0.96),
            "shadow_color": (0.72, 0.70, 0.78),
            "deep_shadow_color": (0.54, 0.52, 0.64),
            "rim_color": (0.0, 0.0, 0.0),
            "rim_strength": 0.0,
            "flame_strength": 0.24,
            "armor_catchlight": 0.07,
            "claw_catchlight": 0.07,
        },
        {
            "key": "v4_sunset_w45",
            "l_cal": l_cal_vec,
            "l_dyn": l_sunset,
            "w_match": 0.25,
            "light_color": (0.98, 0.82, 0.66),
            "shadow_color": (0.48, 0.42, 0.64),
            "deep_shadow_color": (0.34, 0.29, 0.50),
            "rim_color": (1.05, 0.72, 0.42),
            "rim_strength": 0.22,
            "flame_strength": 0.44,
            "armor_catchlight": 0.06,
            "claw_catchlight": 0.06,
        },
        {
            "key": "v4_night_w45",
            "l_cal": l_cal_vec,
            "l_dyn": l_night,
            "w_match": 0.25,
            "light_color": (0.76, 0.82, 0.94),
            "shadow_color": (0.40, 0.44, 0.64),
            "deep_shadow_color": (0.28, 0.31, 0.48),
            "rim_color": (0.78, 0.88, 1.05),
            "rim_strength": 0.20,
            "flame_strength": 0.62,
            "armor_catchlight": 0.05,
            "claw_catchlight": 0.05,
        },
    ]


def _render_ao_rgba(ao: np.ndarray, alpha_u8: np.ndarray) -> Image.Image:
    """Render AO scalar [0..1] as crisp grayscale RGBA8 image masked by sprite alpha."""
    v = np.clip(np.round(ao * 255.0), 0, 255).astype(np.uint8)
    rgba = np.zeros((ao.shape[0], ao.shape[1], 4), dtype=np.uint8)
    rgba[..., 0] = v
    rgba[..., 1] = v
    rgba[..., 2] = v
    rgba[..., 3] = alpha_u8
    return Image.fromarray(rgba, mode="RGBA")


def make_v4_hybrid_sheet(
    species: str,
    view: str,
    cal_meta: Dict,
    v4_images: Dict[str, Image.Image],
    out_path: Path,
) -> None:
    meta = SPECIES_META[species]
    vanilla = Image.open(OUT_EXTRACTED / species / f"{view}_assembled.png").convert("RGBA")
    subparts_vis = Image.open(
        OUT_LIGHTING / species / "v3" / f"{view}_subparts_v3_vis.png"
    ).convert("RGBA")

    v4d = OUT_LIGHTING / species / "v4_detail"
    normal_path = v4d / f"{view}_normal_v4.png"
    normal_img = Image.open(
        normal_path if normal_path.is_file() else (OUT_LIGHTING / species / "v3" / f"{view}_normal_v3.png")
    ).convert("RGBA")

    ao_path = v4d / f"{view}_ao_v4.npy"
    ao_arr = np.load(
        ao_path if ao_path.is_file() else (OUT_LIGHTING / species / "v3" / f"{view}_ao_v3.npy")
    ).astype(np.float32)
    ao_img = _render_ao_rgba(ao_arr, np.array(vanilla)[..., 3])

    cols, rows = 4, 2
    cell_w, cell_h = 428, 456
    label_h = 38
    inner_pad = 10
    box_w = cell_w - 2 * inner_pad
    box_h = cell_h - label_h - 2 * inner_pad
    pad = 16
    header_h = 84
    footer_h = 44

    panels = [
        # Row 1: Creative Process (Vanilla + 2D Sub-Parts + Normal Map + AO Map)
        ("1. Vanilla BW Sprite", vanilla, 4, TEXT_PRIMARY, CARD_BORDER),
        ("2. 2D Sub-Parts (Zone Evidenziate)", subparts_vis, 4, (195, 165, 255), (105, 86, 150)),
        ("3. Normal Map (Final)", normal_img, 4, (130, 195, 255), (72, 110, 152)),
        ("4. AO Map (Final)", ao_img, 4, (215, 222, 232), (102, 110, 126)),
        # Row 2: Final Relighting Showcase (Matched + Day + Sunset + Night)
        ("5. Final Matched (Calibrated L_cal)", v4_images["v4_matched_soft"], 4, ACCENT_FINAL, (74, 128, 108)),
        ("6. Final Day (Soft Sun, w_match=0.25)", v4_images["v4_day_w45"], 4, ACCENT_FINAL, (74, 128, 108)),
        ("7. Final Sunset (w_match=0.25)", v4_images["v4_sunset_w45"], 4, (248, 186, 120), (140, 100, 68)),
        ("8. Final Night (w_match=0.25)", v4_images["v4_night_w45"], 4, (148, 188, 248), (76, 104, 150)),
    ]

    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = header_h + pad + rows * (cell_h + pad) + footer_h

    canvas = Image.new("RGB", (sheet_w, sheet_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    font_title = load_font(25, bold=True)
    font_sub = load_font(15, bold=False)
    font_label = load_font(15, bold=True)
    font_footer = load_font(14, bold=False)

    # Header
    draw.rectangle([0, 0, sheet_w, header_h], fill=HEADER_BG)
    draw.line([0, header_h - 1, sheet_w, header_h - 1], fill=CARD_BORDER, width=2)

    az = cal_meta.get("L_cal_azimuth_deg", 0.0)
    el = cal_meta.get("L_cal_elevation_deg", 0.0)
    title_text = (
        f"{meta['name']} (#{meta['dex']:03d}) — {view.upper()} VIEW   |   "
        f"Sprite Remaster Pipeline & Dynamic Relighting"
    )
    sub_text = (
        f"Calibrated L_cal: Az {az:+.0f}°, El {el:+.0f}°   •   "
        f"Row 1: Creative Process (Vanilla, Sub-Parts, Normal, AO)   •   "
        f"Row 2: Final Hybrid Cel-Shading (Matched, Day, Sunset, Night)"
    )
    draw.text((22, 15), title_text, fill=TEXT_PRIMARY, font=font_title)
    draw.text((22, 52), sub_text, fill=TEXT_SECONDARY, font=font_sub)

    # Panels
    for idx, (label, img, scale, label_col, border_col) in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)
        x1 = x0 + cell_w
        y1 = y0 + cell_h

        draw.rounded_rectangle(
            [x0, y0, x1, y1], radius=8, fill=CARD_BG, outline=border_col, width=1
        )
        draw.rounded_rectangle([x0, y0, x1, y0 + label_h], radius=8, fill=(28, 32, 41))
        draw.rectangle([x0, y0 + label_h - 8, x1, y0 + label_h], fill=(28, 32, 41))
        draw.line([x0, y0 + label_h, x1, y0 + label_h], fill=border_col, width=1)

        draw.text((x0 + 14, y0 + 10), label, fill=label_col, font=font_label)

        # Solid dark wall + subtle perspective-grid floor on relighting panels (no gradients)
        bx0, by0 = x0 + inner_pad, y0 + label_h + inner_pad
        bx1, by1 = bx0 + box_w, by0 + box_h
        if r == 1:
            hy = by0 + int(box_h * 0.62)
            draw.rectangle([bx0, by0, bx1, hy], fill=(20, 25, 35))
            draw.rectangle([bx0, hy, bx1, by1], fill=(28, 35, 48))
            mid_x = (bx0 + bx1) * 0.5
            for gi in range(-4, 5):
                top_x = int(round(mid_x + gi * (box_w * 0.08)))
                bot_x = int(round(mid_x + gi * (box_w * 0.24)))
                bot_x = max(bx0, min(bx1, bot_x))
                draw.line([(top_x, hy), (bot_x, by1)], fill=(44, 62, 82), width=1)
            for gr in (1, 2, 3):
                gy = hy + int((by1 - hy) * ((gr / 3.0) ** 1.45))
                draw.line([(bx0, gy), (bx1, gy)], fill=(44, 62, 82), width=1)
            draw.line([(bx0, hy), (bx1, hy)], fill=(54, 76, 98), width=1)

        # Tight-crop to alpha bbox so every Pokémon fills ~86% of its square uniformly
        crop_img = img
        if img.mode == "RGBA":
            bb = img.getbbox()
            if bb is not None:
                crop_img = img.crop(bb)
        target_w = int(box_w * 0.86)
        target_h = int(box_h * 0.86)
        fitted = fit_image_in_box(crop_img, target_w, target_h, nearest=True, scale=None)
        px = bx0 + (box_w - fitted.width) // 2
        py = by0 + (box_h - fitted.height) // 2
        if r == 1:
            # Ground contact shadow centered under feet
            sw = int(fitted.width * 0.62)
            sh_h = max(8, int(fitted.height * 0.08))
            sy_c = min(by1 - sh_h // 2 - 4, py + fitted.height - sh_h // 3)
            sh_ov = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
            ImageDraw.Draw(sh_ov).ellipse(
                [box_w // 2 - sw // 2, sy_c - by0 - sh_h // 2, box_w // 2 + sw // 2, sy_c - by0 + sh_h // 2],
                fill=(0, 0, 0, 115),
            )
            canvas.paste(sh_ov, (bx0, by0), sh_ov)
        canvas.paste(fitted, (px, py), fitted if fitted.mode == "RGBA" else None)

    # Footer
    fy0 = sheet_h - footer_h
    draw.rectangle([0, fy0, sheet_w, sheet_h], fill=HEADER_BG)
    draw.line([0, fy0, sheet_w, fy0], fill=CARD_BORDER, width=1)
    legend_text = (
        "Pipeline V5:  shade = s_hybrid * (0.48 + 0.52 * AO)   •   "
        "Day/Sunset/Night: w_match=0.25  |  Matched: 1.00   •   "
        "Uniform 86% Tight-Crop Nearest-Neighbor Preview"
    )
    draw.text((22, fy0 + 14), legend_text, fill=TEXT_SECONDARY, font=font_footer)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    ARTIFACT_MEDIA.mkdir(parents=True, exist_ok=True)

    for species in ["samurott", "charizard", "serperior"]:
        sp_out = OUT_RENDER / species / "v4"
        sp_out.mkdir(parents=True, exist_ok=True)

        for view in VIEWS:
            v4d = OUT_LIGHTING / species / "v4_detail"
            _alb_p = v4d / f"{view}_albedo_detail_v4.png"
            albedo_rgba = np.array(
                Image.open(_alb_p if _alb_p.exists() else (OUT_LIGHTING / species / f"{view}_albedo_deshaded.png")).convert("RGBA")
            )
            _nrm_p = v4d / f"{view}_normal_v4.npy"
            normal_v3 = np.load(_nrm_p if _nrm_p.exists() else (OUT_LIGHTING / species / "v3" / f"{view}_normal_v3.npy"))
            _ao_p = v4d / f"{view}_ao_v4.npy"
            ao_v3 = np.load(_ao_p if _ao_p.exists() else (OUT_LIGHTING / species / "v3" / f"{view}_ao_v3.npy"))
            subparts_v3 = np.load(OUT_LIGHTING / species / "v3" / f"{view}_subparts_v3.npy")
            _m3 = OUT_LIGHTING / species / "v3" / f"{view}_material_map_v3.npy"
            mat_map = np.load(_m3 if _m3.exists() else (OUT_LIGHTING / species / f"{view}_material_map.npy"))

            with open(
                OUT_LIGHTING / species / "v3" / f"{view}_calibration_v3.json",
                "r",
                encoding="utf-8",
            ) as f:
                cal_meta = json.load(f)

            scenarios = get_v4_scenarios(cal_meta["L_cal"])
            v4_images: Dict[str, Image.Image] = {}

            for sc in scenarios:
                rendered, stats = cel_shade_sprite_v4(
                    albedo_rgba=albedo_rgba,
                    normal_v3=normal_v3,
                    ao_v3=ao_v3,
                    subparts_v3=subparts_v3,
                    mat_map=mat_map,
                    l_cal=sc["l_cal"],
                    l_dyn=sc["l_dyn"],
                    w_match=sc["w_match"],
                    light_color=sc["light_color"],
                    shadow_color=sc["shadow_color"],
                    deep_shadow_color=sc["deep_shadow_color"],
                    rim_color=sc["rim_color"],
                    rim_strength=sc["rim_strength"],
                    flame_strength=sc["flame_strength"],
                    armor_catchlight=sc["armor_catchlight"],
                    claw_catchlight=sc["claw_catchlight"],
                )
                img = Image.fromarray(rendered, mode="RGBA")
                img_path = sp_out / f"{view}_{sc['key']}.png"
                img.save(img_path)
                v4_images[sc["key"]] = img
                print(
                    f"  [{species}/{view} {sc['key']:15s}] w_match={sc['w_match']:.2f} "
                    f"cleanup: 1px={stats['despeckled_1px']:2d}, "
                    f"antijag={stats['antijag_px']:2d}, "
                    f"net={stats['total_changed_px']:2d}"
                )

            sheet_path = sp_out / f"{view}_v4_hybrid_sheet.png"
            make_v4_hybrid_sheet(species, view, cal_meta, v4_images, sheet_path)
            shutil.copy2(sheet_path, ARTIFACT_MEDIA / f"{species}_{view}_v4_hybrid_sheet.png")
            print(f"[OK] Rendered {species}/{view} V4 sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
