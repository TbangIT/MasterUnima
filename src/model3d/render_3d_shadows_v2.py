#!/usr/bin/env python3
"""Workstream B2: Real 3D Directional Shadow Renders via Jolteon (Untextured Clay).

Renders untextured matte white clay meshes (<species>_clean.obj, zero 3DS textures)
for Samurott and Charizard (front & back) in Jolteon (`engine="fast"`, 384x384)
with low ambient fill + crisp directional `sun_light` across 3 camera-relative
key light directions, compares them against the extracted BW pixel-art
`shadow_map.npy`, composes auto-cropped 3-panel contact strips, and exports
aligned 256x256 float32 3D shadow maps for Workstream C2.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
MODEL3D_DIR = ROOT / "out" / "model3d"
LIGHTING_DIR = ROOT / "out" / "lighting"
MEDIA_DIR = ROOT / "out" / "media"
sys.path.insert(0, str(ROOT / "src"))
from paths import resolve_jolteon
JOLTEON_BIN = resolve_jolteon()

RENDER_RES = 384
OUT_MAP_SIZE = 256

# Exact BW front & back camera angles from analyze_3d_models.py (Z-up, model faces -Y)
CAMERAS: dict[str, dict[str, dict[str, float]]] = {
    "samurott": {
        "front": {"az": 28.0, "el": 12.0},
        "back": {"az": -146.0, "el": 14.0},
    },
    "charizard": {
        "front": {"az": 28.0, "el": 12.0},
        "back": {"az": -146.0, "el": 14.0},
    },
    "serperior": {
        "front": {"az": 28.0, "el": 12.0},
        "back": {"az": -146.0, "el": 14.0},
    },
}

# 3 camera-relative directional sun lights:
# In Jolteon Z-up orbit convention, increasing az moves to camera-RIGHT,
# decreasing az moves to camera-LEFT.
LIGHT_RIGS: list[dict[str, Any]] = [
    {
        "name": "light_front_top",
        "label": "Front-Top-Right (Canon)",
        "d_az": 18.0,
        "el": 52.0,
        "power": 7.5,
        "angle": 0.45,
    },
    {
        "name": "light_left_top",
        "label": "Camera-Left-Top",
        "d_az": -48.0,
        "el": 48.0,
        "power": 7.5,
        "angle": 0.45,
    },
    {
        "name": "light_right_top",
        "label": "Camera-Right-Top",
        "d_az": 52.0,
        "el": 48.0,
        "power": 7.5,
        "angle": 0.45,
    },
]

ENV_PRESET = "studio_soft"
ENV_EV = -2.2
SUN_TEMP = 5800


def wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def render_jolteon_shadow(
    obj_path: Path,
    out_png: Path,
    cam_az: float,
    cam_el: float,
    sun_az: float,
    sun_el: float,
    sun_power: float,
    sun_angle: float,
) -> str:
    """Invoke `jolteon eval` on an untextured matte clay mesh with directional sun shadows."""
    script = (
        f'hero = import("{obj_path}", as="hero") '
        f'| mat("clay", base=(0.82, 0.82, 0.84), metallic=0.0, rough=0.92)\n'
        f'rig = env("{ENV_PRESET}", ev={ENV_EV:.2f}) '
        f'+ sun_light("sun", az={sun_az:.1f}, el={sun_el:.1f}, '
        f'power={sun_power:.2f}, temp={SUN_TEMP}, angle={sun_angle:.2f})\n'
        f'cam = camera(fov=4) | frame(hero, fill=0.82, az={cam_az:.1f}, el={cam_el:.1f})\n'
        f'render(engine="fast", res=({RENDER_RES}, {RENDER_RES}), '
        f'tone="agx", transparent=true, strict=false)\n'
    )
    with tempfile.NamedTemporaryFile("w", suffix=".jolt", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        script_path = Path(tf.name)
    try:
        cmd = [
            str(JOLTEON_BIN),
            "eval",
            str(script_path),
            "--backend",
            "cpu",
            "--no-strict",
            "--out",
            str(out_png),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"jolteon eval failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")
        return proc.stdout.strip()
    finally:
        script_path.unlink(missing_ok=True)


def alpha_bbox(rgba: np.ndarray, thresh: int = 16) -> tuple[int, int, int, int]:
    """Return tight (x0, y0, x1, y1) bounding box of foreground alpha."""
    ys, xs = np.where(rgba[:, :, 3] > thresh)
    if len(xs) == 0:
        return 0, 0, rgba.shape[1], rgba.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def extract_luminance_and_mask(png_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load RGBA PNG -> (rgba_uint8, lum_float32[0..1], fg_mask_bool)."""
    rgba = np.asarray(Image.open(png_path).convert("RGBA"), dtype=np.uint8)
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    fg = rgba[:, :, 3] > 16
    return rgba, lum, fg


def score_against_bw_shadow(
    jolt_lum: np.ndarray,
    jolt_fg: np.ndarray,
    bw_shadow_path: Path,
) -> dict[str, float]:
    """Compute Pearson correlation and dark-shadow IoU between 3D clay luminance and BW shadow_map."""
    if not bw_shadow_path.is_file():
        return {"pearson_r": 0.0, "shadow_iou": 0.0, "overlap_px": 0.0}

    bw = np.load(bw_shadow_path).astype(np.float32)
    bw_fg = bw != 0.0
    if not np.any(bw_fg) or not np.any(jolt_fg):
        return {"pearson_r": 0.0, "shadow_iou": 0.0, "overlap_px": 0.0}

    # Crop both to tight foreground bounding boxes and resize onto a common 128x128 grid
    grid = 128
    bys, bxs = np.where(bw_fg)
    bw_crop = bw[bys.min() : bys.max() + 1, bxs.min() : bxs.max() + 1]
    bw_fg_crop = bw_fg[bys.min() : bys.max() + 1, bxs.min() : bxs.max() + 1]

    jys, jxs = np.where(jolt_fg)
    j_crop = jolt_lum[jys.min() : jys.max() + 1, jxs.min() : jxs.max() + 1]
    j_fg_crop = jolt_fg[jys.min() : jys.max() + 1, jxs.min() : jxs.max() + 1]

    bw_res = np.asarray(Image.fromarray(bw_crop, mode="F").resize((grid, grid), Image.Resampling.BILINEAR))
    bw_mask = np.asarray(
        Image.fromarray((bw_fg_crop * 255).astype(np.uint8)).resize((grid, grid), Image.Resampling.NEAREST)
    ) > 127

    j_res = np.asarray(Image.fromarray(j_crop, mode="F").resize((grid, grid), Image.Resampling.BILINEAR))
    j_mask = np.asarray(
        Image.fromarray((j_fg_crop * 255).astype(np.uint8)).resize((grid, grid), Image.Resampling.NEAREST)
    ) > 127

    overlap = bw_mask & j_mask
    n_ov = int(overlap.sum())
    if n_ov < 32:
        return {"pearson_r": 0.0, "shadow_iou": 0.0, "overlap_px": float(n_ov)}

    a = j_res[overlap]
    b = bw_res[overlap]
    a_std = float(a.std())
    b_std = float(b.std())
    pearson_r = float(np.corrcoef(a, b)[0, 1]) if (a_std > 1e-6 and b_std > 1e-6) else 0.0

    # Compare shadowed regions: BW negative values vs 3D clay bottom quantile matching BW shadow fraction
    bw_dark = b < -0.05
    dark_frac = float(np.clip(bw_dark.mean(), 0.15, 0.65))
    j_thresh = float(np.quantile(a, dark_frac))
    j_dark = a <= j_thresh
    inter = int((bw_dark & j_dark).sum())
    union = int((bw_dark | j_dark).sum())
    shadow_iou = float(inter / max(union, 1))

    return {
        "pearson_r": round(pearson_r, 4),
        "shadow_iou": round(shadow_iou, 4),
        "overlap_px": float(n_ov),
    }


def build_aligned_shadow_map(
    jolt_lum: np.ndarray,
    jolt_fg: np.ndarray,
    ref_mask_path: Path,
    size: int = OUT_MAP_SIZE,
) -> np.ndarray:
    """Project normalized 3D clay shading scalar [0..1] into the 256x256 ref_mask bounding box."""
    out = np.zeros((size, size), dtype=np.float32)
    if not np.any(jolt_fg):
        return out

    # Normalize foreground luminance robustly to [0.05, 1.0] so 0.0 strictly means background
    fg_vals = jolt_lum[jolt_fg]
    lo = float(np.percentile(fg_vals, 1.0))
    hi = float(np.percentile(fg_vals, 99.0))
    span = max(hi - lo, 1e-4)
    norm_lum = np.clip((jolt_lum - lo) / span, 0.0, 1.0)
    norm_lum = np.where(jolt_fg, 0.05 + 0.95 * norm_lum, 0.0).astype(np.float32)

    jys, jxs = np.where(jolt_fg)
    crop_lum = norm_lum[jys.min() : jys.max() + 1, jxs.min() : jxs.max() + 1]
    crop_fg = jolt_fg[jys.min() : jys.max() + 1, jxs.min() : jxs.max() + 1]

    # Align to ref_mask bbox if available, else center at 84% fill
    if ref_mask_path.is_file():
        ref_mask = np.load(ref_mask_path).astype(bool)
        rys, rxs = np.where(ref_mask)
        if len(rxs) > 0:
            x0, x1 = int(rxs.min()), int(rxs.max()) + 1
            y0, y1 = int(rys.min()), int(rys.max()) + 1
            tw, th = x1 - x0, y1 - y0
            res_lum = np.asarray(
                Image.fromarray(crop_lum, mode="F").resize((tw, th), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            res_fg = np.asarray(
                Image.fromarray((crop_fg * 255).astype(np.uint8)).resize((tw, th), Image.Resampling.NEAREST)
            ) > 127
            out[y0:y1, x0:x1] = np.where(res_fg, res_lum, 0.0)
            return out

    # Fallback: aspect-preserving fit into 84% of canvas
    ch, cw = crop_lum.shape
    scale = (size * 0.84) / max(cw, ch)
    tw, th = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    x0 = (size - tw) // 2
    y0 = (size - th) // 2
    res_lum = np.asarray(Image.fromarray(crop_lum, mode="F").resize((tw, th), Image.Resampling.BILINEAR))
    res_fg = np.asarray(
        Image.fromarray((crop_fg * 255).astype(np.uint8)).resize((tw, th), Image.Resampling.NEAREST)
    ) > 127
    out[y0 : y0 + th, x0 : x0 + tw] = np.where(res_fg, res_lum, 0.0)
    return out


def compose_contact_strip(
    panels: list[tuple[np.ndarray, str, str, bool]],
    out_png: Path,
    panel_size: int = 320,
) -> None:
    """Compose a tightly auto-cropped 3-panel clay shadow contact strip on a dark neutral bg."""
    header_h = 34
    footer_h = 26
    pad = 12
    total_w = len(panels) * panel_size + (len(panels) + 1) * pad
    total_h = header_h + panel_size + footer_h + pad

    bg_color = (22, 24, 30)
    panel_bg = (34, 37, 46)
    canvas = Image.new("RGB", (total_w, total_h), bg_color)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Compute shared tight bounding box across all 3 panels so framing is identical
    x0 = min(alpha_bbox(p[0])[0] for p in panels)
    y0 = min(alpha_bbox(p[0])[1] for p in panels)
    x1 = max(alpha_bbox(p[0])[2] for p in panels)
    y1 = max(alpha_bbox(p[0])[3] for p in panels)
    cw, ch = max(x1 - x0, 1), max(y1 - y0, 1)

    inner = int(panel_size * 0.90)
    scale = min(inner / cw, inner / ch)
    tw = max(1, int(round(cw * scale)))
    th = max(1, int(round(ch * scale)))

    for idx, (rgba, title, subtitle, is_best) in enumerate(panels):
        px = pad + idx * (panel_size + pad)
        py = header_h

        # Panel background + highlight border for best BW match
        border_col = (90, 210, 140) if is_best else (62, 68, 82)
        border_w = 3 if is_best else 1
        draw.rectangle([px, py, px + panel_size - 1, py + panel_size - 1], fill=panel_bg, outline=border_col, width=border_w)

        crop = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA").resize((tw, th), Image.Resampling.LANCZOS)
        ox = px + (panel_size - tw) // 2
        oy = py + (panel_size - th) // 2
        canvas.paste(crop, (ox, oy), crop)

        title_col = (120, 240, 170) if is_best else (230, 234, 242)
        tag = f"{title} [BEST MATCH]" if is_best else title
        draw.text((px + 6, 10), tag, fill=title_col, font=font)
        draw.text((px + 6, py + panel_size + 6), subtitle, fill=(175, 182, 198), font=font)

    canvas.save(out_png)


def process_species_view(species: str, view: str, cam: dict[str, float]) -> dict[str, Any]:
    sp_dir = MODEL3D_DIR / species
    obj_path = sp_dir / f"{species}_clean.obj"
    v2_dir = sp_dir / "v2"
    v2_dir.mkdir(parents=True, exist_ok=True)

    bw_shadow_path = LIGHTING_DIR / species / f"{view}_shadow_map.npy"
    ref_mask_path = sp_dir / f"{view}_ref_mask.npy"

    results: list[dict[str, Any]] = []
    panel_data: list[tuple[np.ndarray, str, str, dict[str, Any]]] = []

    for rig in LIGHT_RIGS:
        sun_az = wrap_deg(cam["az"] + rig["d_az"])
        sun_el = rig["el"]
        out_png = v2_dir / f"{view}_jolteon_shadow_{rig['name']}.png"

        telemetry = render_jolteon_shadow(
            obj_path=obj_path,
            out_png=out_png,
            cam_az=cam["az"],
            cam_el=cam["el"],
            sun_az=sun_az,
            sun_el=sun_el,
            sun_power=rig["power"],
            sun_angle=rig["angle"],
        )
        rgba, lum, fg = extract_luminance_and_mask(out_png)
        metrics = score_against_bw_shadow(lum, fg, bw_shadow_path)

        entry = {
            "light_name": rig["name"],
            "label": rig["label"],
            "cam_az": cam["az"],
            "cam_el": cam["el"],
            "sun_az": sun_az,
            "sun_el": sun_el,
            "sun_power": rig["power"],
            "sun_angle": rig["angle"],
            "env_preset": ENV_PRESET,
            "env_ev": ENV_EV,
            "png": str(out_png),
            "metrics": metrics,
            "telemetry_summary": telemetry.splitlines()[0] if telemetry else "",
        }
        results.append(entry)
        panel_data.append((rgba, rig["label"], f"az={sun_az:+.0f} el={sun_el:.0f} | r={metrics['pearson_r']:+.3f} IoU={metrics['shadow_iou']:.3f}", entry))
        print(
            f"  [{species}:{view}] {rig['name']:15s} sun=({sun_az:+6.1f}, {sun_el:4.1f}) "
            f"r={metrics['pearson_r']:+.4f} IoU={metrics['shadow_iou']:.4f}"
        )

    # Pick best light by Pearson correlation (tie-break by shadow IoU)
    best_idx = max(
        range(len(results)),
        key=lambda i: (results[i]["metrics"]["pearson_r"], results[i]["metrics"]["shadow_iou"]),
    )
    best = results[best_idx]

    # Save aligned 256x256 float32 3D shadow map from the best-matched light
    _, best_lum, best_fg = extract_luminance_and_mask(Path(best["png"]))
    shadow_map_256 = build_aligned_shadow_map(best_lum, best_fg, ref_mask_path, size=OUT_MAP_SIZE)
    matched_npy = v2_dir / f"{view}_3d_shadow_matched.npy"
    np.save(matched_npy, shadow_map_256.astype(np.float32))

    # Save quick grayscale PNG preview of the 256x256 matched 3D shadow map
    preview_u8 = np.clip(shadow_map_256 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(preview_u8, mode="L").save(v2_dir / f"{view}_3d_shadow_matched.png")

    # Compose tightly auto-cropped 3-panel contact strip
    strip_png = v2_dir / f"{species}_{view}_3d_shadows_strip.png"
    compose_contact_strip(
        [(p[0], p[1], p[2], idx == best_idx) for idx, p in enumerate(panel_data)],
        strip_png,
    )

    # Copy front contact strip to parent brain media directory for V2 report embedding
    if view == "front":
        MEDIA_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(strip_png, MEDIA_DIR / strip_png.name)

    return {
        "species": species,
        "view": view,
        "camera": cam,
        "best_match": best["light_name"],
        "best_sun_az": best["sun_az"],
        "best_sun_el": best["sun_el"],
        "matched_npy": str(matched_npy),
        "contact_strip": str(strip_png),
        "lights": results,
    }


def main() -> int:
    for species, views in CAMERAS.items():
        print(f"\n=== Rendering 3D Directional Clay Shadows: {species} ===")
        summary: dict[str, Any] = {"species": species, "views": {}}
        for view, cam in views.items():
            summary["views"][view] = process_species_view(species, view, cam)
        out_json = MODEL3D_DIR / species / "v2" / "shadow_match_summary.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"  Wrote {out_json}")

    print("\nAll V2 Jolteon directional 3D shadow renders completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
