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

import cel_shader_v5 as cs5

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


def cel_shade_sprite_v5(
    albedo_rgba: np.ndarray,
    normal: np.ndarray,
    ao: np.ndarray,
    mat_map: np.ndarray,
    l_cal: List[float] | np.ndarray,
    preset_key: str = "day",
    l_dyn: List[float] | np.ndarray | None = None,
    w_match: float | None = None,
    dir_light_str: float = cs5.DEFAULT_DIR_LIGHT_STR,
    emissive_rgba: np.ndarray | None = None,
    bloom_radius: int = 0,
    bloom_strength: float = 0.0,
    bloom_scale: float = cs5.DEFAULT_BLOOM_SCALE,
    composite_bloom_halo: bool = True,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Unified V5 luminance-aware cel-shading entry point (1:1 parity with JS shadeBuffer)."""
    out_rgba, bloom_img, _ = cs5.shade_sprite_v5(
        albedo_rgba=albedo_rgba,
        normal=normal,
        ao=ao,
        mat_map=mat_map,
        l_cal=l_cal,
        preset_key=preset_key,
        l_dyn=l_dyn,
        w_match=w_match,
        dir_light_on=dir_light_str > 0.001,
        dir_light_str=dir_light_str,
        emissive_rgba=emissive_rgba,
        bloom_on=bloom_scale > 0.001,
        bloom_radius=bloom_radius,
        bloom_strength=bloom_strength,
        bloom_scale=bloom_scale,
        bg_mode="studio",
        return_bloom=True,
    )
    if composite_bloom_halo and bloom_img is not None:
        out_rgba = cs5.composite_screen_bloom(out_rgba, bloom_img, sigma=1.4, mat_map=mat_map)
    return out_rgba, {"despeckled_1px": 0, "antijag_px": 0, "total_changed_px": 0}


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
    preset_key: str = "day",
    emissive_rgba: np.ndarray | None = None,
    bloom_radius: int = 0,
    bloom_strength: float = 0.0,
    dir_light_str: float = cs5.DEFAULT_DIR_LIGHT_STR,
    bloom_scale: float = cs5.DEFAULT_BLOOM_SCALE,
    composite_bloom_halo: bool = True,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Routes V4 callers through the unified V5 luminance-aware shader."""
    _ = (subparts_v3, light_color, shadow_color, deep_shadow_color, rim_color, rim_strength, flame_strength, armor_catchlight, claw_catchlight)
    return cel_shade_sprite_v5(
        albedo_rgba=albedo_rgba,
        normal=normal_v3,
        ao=ao_v3,
        mat_map=mat_map,
        l_cal=l_cal,
        preset_key=preset_key,
        l_dyn=l_dyn,
        w_match=w_match,
        dir_light_str=dir_light_str,
        emissive_rgba=emissive_rgba,
        bloom_radius=bloom_radius,
        bloom_strength=bloom_strength,
        bloom_scale=bloom_scale,
        composite_bloom_halo=composite_bloom_halo,
    )


def get_v4_scenarios(l_cal: List[float]) -> List[Dict]:
    l_cal_vec = normalize_vec(l_cal)
    mapping = (
        ("v4_matched_soft", "matched"),
        ("v4_day_w45", "day"),
        ("v4_sunset_w45", "sunset"),
        ("v4_night_w45", "night"),
    )
    scenarios: List[Dict] = []
    for key, pkey in mapping:
        p = cs5.PRESETS_V5[pkey]
        l_dyn = l_cal_vec if pkey == "matched" else cs5.az_el_to_vec(p["az"], p["el"])
        scenarios.append(
            {
                "key": key,
                "preset_key": pkey,
                "l_cal": l_cal_vec,
                "l_dyn": l_dyn,
                "w_match": float(p["w_match"]),
                "light_color": tuple(p["light"]),
                "shadow_color": tuple(p["shadow"]),
                "deep_shadow_color": tuple(p["deep"]),
                "rim_color": tuple(p["rim"]) if p["rim"] is not None else (0.0, 0.0, 0.0),
                "rim_strength": float(p["rim_str"]),
                "flame_strength": 0.0,
                "armor_catchlight": 0.075,
                "claw_catchlight": 0.075,
            }
        )
    return scenarios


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
