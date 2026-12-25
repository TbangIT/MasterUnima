#!/usr/bin/env python3
"""
Stage C4 — Zero-Hallucination Structural Micro-Detail Preservation (V4.1)

Distinguishes genuine 1px anatomical micro-details (armor plate separation grooves,
shell ridges, brow ridges/sopracciglia, pectoral dashes) from broad hardcoded
directional shadows/highlights — purely from the real sprite pixels (zero hallucination):

  1. Structural Creases (1px Valley Detector):
       - Dark-ramp pixels (sh <= -0.30) that are NOT interior to a 3x3 shadow blob,
         flanked on opposite sides (N&S, E&W, NE&SW, or NW&SE) by mid/lit pixels of
         the SAME material, forming a connected curve >= 2px (rejects 1px dither).
  2. Structural Micro-Ridges (Eye-Brow & Armor-Bevel Crest Detector):
       - True highlight-ramp pixels (sh >= 0.70, thin) hugging either an eye socket
         (<= 3px from MAT_EYE, e.g. Charizard's brow ridge) OR a hard-armor plate
         groove/edge (MAT_HARD_ARMOR, e.g. Samurott's gauntlet & helmet bevel sheen).

Applies details in a physically honest, relightable way:
  - Produces <view>_albedo_detail_v4.png (clean flat albedo + subtle anatomical grooves/brow)
  - Refines <view>_normal_v4.npy & <view>_ao_v4.npy with concave groove AO + micro-bevel normals
  - Remaps 1:1 back to 256x128 <view>_normal_atlas_v4.png for eidos
  - Exports <view>_micro_detail_vis.png for transparent visual verification.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, label

from deshade_and_normal import (
    EXTRACTED_DIR,
    MAT_EYE,
    MAT_HARD_ARMOR,
    MAT_ORGANIC,
    MAT_OUTLINE,
    MAT_EMISSIVE,
    OUT_DIR,
    SPECIES_LIST,
    VIEWS,
    build_normal_atlas,
    encode_normal_png,
    normalize_vectors,
)

CONN4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
CONN8 = np.ones((3, 3), dtype=np.int32)


def detect_structural_micro_details(
    shadow_map: np.ndarray,
    mat_map: np.ndarray,
    albedo_rgb: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (creases_mask, brow_ridge_mask, armor_bevel_mask) as bool[H, W].
    100% generalizable across any Pokémon species; zero species-specific coordinates.

    Uses local relative shadow contrast (nbr_shadow - px_shadow >= 0.30) within the same
    material AND flat albedo color (|ΔRGB| <= 12) so 3-tone ramps (e.g. Emboar back swirls/legs)
    and shadow-dominant back views (e.g. Samurott back armor) recover every 1px anatomical crease
    without falsely firing across color boundaries (e.g. Servine green/cream flank).
    """
    H, W = shadow_map.shape
    interior = (mat_map > 0) & (mat_map != MAT_OUTLINE) & (mat_map != MAT_EMISSIVE) & (mat_map != MAT_EYE)

    # 1. 1px Structural Valley Creases via local relative shadow contrast
    valley = np.zeros((H, W), dtype=bool)
    for dy, dx in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        y0p, y1p = max(0, -dy), min(H, H - dy)
        x0p, x1p = max(0, -dx), min(W, W - dx)
        y0n, y1n = max(0, dy), min(H, H + dy)
        x0n, x1n = max(0, dx), min(W, W + dx)

        sh_pos = np.full((H, W), -9.0, dtype=np.float32)
        sh_neg = np.full((H, W), -9.0, dtype=np.float32)
        ok_pos = np.zeros((H, W), dtype=bool)
        ok_neg = np.zeros((H, W), dtype=bool)

        sh_pos[y0p:y1p, x0p:x1p] = shadow_map[y0p + dy : y1p + dy, x0p + dx : x1p + dx]
        ok_pos[y0p:y1p, x0p:x1p] = (
            interior[y0p + dy : y1p + dy, x0p + dx : x1p + dx]
            & (mat_map[y0p:y1p, x0p:x1p] == mat_map[y0p + dy : y1p + dy, x0p + dx : x1p + dx])
        )
        sh_neg[y0n:y1n, x0n:x1n] = shadow_map[y0n - dy : y1n - dy, x0n - dx : x1n - dx]
        ok_neg[y0n:y1n, x0n:x1n] = (
            interior[y0n - dy : y1n - dy, x0n - dx : x1n - dx]
            & (mat_map[y0n:y1n, x0n:x1n] == mat_map[y0n - dy : y1n - dy, x0n - dx : x1n - dx])
        )
        if albedo_rgb is not None:
            alb_i = albedo_rgb.astype(np.int16)
            dp = np.abs(alb_i[y0p:y1p, x0p:x1p] - alb_i[y0p + dy : y1p + dy, x0p + dx : x1p + dx]).max(axis=-1) <= 12
            dn = np.abs(alb_i[y0n:y1n, x0n:x1n] - alb_i[y0n - dy : y1n - dy, x0n - dx : x1n - dx]).max(axis=-1) <= 12
            ok_pos[y0p:y1p, x0p:x1p] &= dp
            ok_neg[y0n:y1n, x0n:x1n] &= dn

        is_darker_both = (
            interior
            & (shadow_map <= -0.30)
            & ok_pos
            & ok_neg
            & ((sh_pos - shadow_map) >= 0.30)
            & ((sh_neg - shadow_map) >= 0.30)
        )
        valley |= is_darker_both

    # Restrict to thin (1-2px) dark features so broad shadow patches never trigger
    dark = interior & (shadow_map <= -0.30)
    deep_dark = interior & (shadow_map <= -0.55)
    thin_dark = (dark & (~binary_erosion(dark, structure=CONN8))) | (
        deep_dark & (~binary_erosion(deep_dark, structure=CONN8))
    )
    valley &= thin_dark

    # Also catch 1px eye-rim / eyelid pixels: thin_dark touching MAT_EYE (4-connected)
    # and bordering a brighter interior neighbor (kept strictly in Stage 4 so normals stay smooth!)
    mid_or_lit = interior & (shadow_map >= -0.10)
    eye_adj4 = binary_dilation(mat_map == MAT_EYE, structure=CONN4)
    lit_adj4 = binary_dilation(mid_or_lit, structure=CONN4)
    eye_rim = thin_dark & eye_adj4 & lit_adj4
    valley |= eye_rim

    # Also catch 1px horizontal/vertical armor-plate separation lines that touch an outline
    # on one side and midtone armor on the other (common at the ends of gauntlet plate seams)
    armor_thin_dark = thin_dark & (mat_map == MAT_HARD_ARMOR)
    near_valley_armor = binary_dilation(valley & (mat_map == MAT_HARD_ARMOR), structure=CONN8)
    valley |= armor_thin_dark & near_valley_armor

    # Reject isolated 1px dither noise & purely diagonal checkerboard dither dots:
    # - Armor plate grooves & eye-adjacent creases: 8-connected >= 2px (captures crisp diagonal shell ridges)
    # - General organic creases: 4-connected >= 2px (rejects checkerboard dither pixels on tails/limbs)
    near_eye = binary_dilation(mat_map == MAT_EYE, iterations=3)
    creases = eye_rim.copy()
    hi_prio = valley & ((mat_map == MAT_HARD_ARMOR) | near_eye)
    lbl8, nc8 = label(hi_prio, structure=CONN8)
    for cid in range(1, nc8 + 1):
        cm = lbl8 == cid
        if int(cm.sum()) >= 2:
            creases |= cm
    org_only = valley & (~hi_prio)
    lbl4, nc4 = label(org_only, structure=CONN4)
    for cid in range(1, nc4 + 1):
        cm = lbl4 == cid
        if int(cm.sum()) >= 2:
            creases |= cm

    # 1b. Deep-Tone 1-2px Structural Lineart Preservation (hysteresis-free continuous strokes):
    # In 3-tone BW sprites (e.g. Emboar gold swirls & flame rims, Pignite gold belt, Samurott
    # back armor grooves), the deepest ramp tone (shadow <= -0.60) often forms 1-2px continuous
    # inner lineart that touches another color or outline on one side (so 2-sided valley breaks
    # the curve into dots). Any connected deep-tone component with >=85% thin pixels (not a broad
    # shadow patch) and >=2px touching a brighter same-color neighbor is preserved intact.
    deep_int = interior & (shadow_map <= -0.60)
    if np.any(deep_int):
        # Group per (mat_id, quantized albedo) so adjacent deep lines of different colors stay distinct
        if albedo_rgb is not None:
            q = (albedo_rgb.astype(np.int32) // 16)
            color_key = (mat_map.astype(np.int32) << 18) | (q[..., 0] << 12) | (q[..., 1] << 6) | q[..., 2]
        else:
            color_key = mat_map.astype(np.int32)
        for ck in np.unique(color_key[deep_int]):
            sub_deep = deep_int & (color_key == ck)
            dlbl, dnc = label(sub_deep, structure=CONN8)
            for cid in range(1, dnc + 1):
                cm = dlbl == cid
                n = int(cm.sum())
                if n < 2:
                    continue
                thin_frac = float((cm & (~binary_erosion(cm, structure=CONN8))).sum()) / n
                if thin_frac < 0.85:
                    continue
                nbr = binary_dilation(cm, structure=CONN8) & (~cm) & interior & (color_key == ck)
                c_sh = float(shadow_map[cm].mean())
                if np.any(nbr & ((shadow_map - c_sh) >= 0.30)):
                    creases |= cm

    # 2. Structural Micro-Ridges (true highlight palette entries: sh >= 0.70)
    hi = interior & (shadow_map >= 0.70)
    thick_hi = binary_erosion(hi, structure=CONN8)
    thin_hi = hi & (~thick_hi)

    # 2a. Eye-brow / orbital crest (within 3px of MAT_EYE)
    brow_ridge = thin_hi & near_eye

    # 2b. Hard-armor bevel sheen (thin highlight on MAT_HARD_ARMOR — NOT broad organic glare!)
    armor_bevel = thin_hi & (mat_map == MAT_HARD_ARMOR) & (~brow_ridge)

    return creases, brow_ridge, armor_bevel


def apply_micro_details(
    vanilla_rgba: np.ndarray,
    deshaded_rgba: np.ndarray,
    normal_v3: np.ndarray,
    ao_v3: np.ndarray,
    mat_map: np.ndarray,
    creases: np.ndarray,
    brow_ridge: np.ndarray,
    armor_bevel: np.ndarray,
    shadow_map: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Injects structural micro-details honestly into albedo, normal, and AO:
      - Deep-tone lineart creases (sh <= -0.60): 85% original dark pigment in albedo + concave AO (0.78)
        so gold swirls, flame rims, and deep armor grooves stay crisp and unbroken under all lights.
      - Standard creases: 68% subtle groove pigment (armor 72%, organic 62%) + concave AO (0.80..0.84)
        + slight opposing micro-bevel normal tilt along the groove.
      - Brow ridge: 48% warm crest pigment in albedo + gentle upward-outward normal crest (+0.16 Ny, +0.10 Nz).
      - Armor bevel: 32% subtle matte-sheen edge pigment in albedo + crisp bevel normal crest (+0.14 Ny)
        so dynamic light catches the shell plate edge cleanly without baking a plastic white dot!
    """
    albedo = deshaded_rgba.astype(np.float32).copy()
    van = vanilla_rgba.astype(np.float32)

    # Albedo micro-detail blending (strictly preserving alpha)
    deep_creases = creases & (shadow_map <= -0.60) if shadow_map is not None else np.zeros_like(creases)
    armor_creases = creases & (~deep_creases) & (mat_map == MAT_HARD_ARMOR)
    org_creases = creases & (~deep_creases) & (mat_map != MAT_HARD_ARMOR)

    albedo[deep_creases, :3] = 0.15 * albedo[deep_creases, :3] + 0.85 * van[deep_creases, :3]
    albedo[armor_creases, :3] = 0.28 * albedo[armor_creases, :3] + 0.72 * van[armor_creases, :3]
    albedo[org_creases, :3] = 0.38 * albedo[org_creases, :3] + 0.62 * van[org_creases, :3]
    albedo[brow_ridge, :3] = 0.52 * albedo[brow_ridge, :3] + 0.48 * van[brow_ridge, :3]
    albedo[armor_bevel, :3] = 0.68 * albedo[armor_bevel, :3] + 0.32 * van[armor_bevel, :3]
    albedo_u8 = np.clip(np.round(albedo), 0, 255).astype(np.uint8)

    # AO micro-groove occlusion (concave anatomical grooves stay subtly recessed under all lights)
    ao = ao_v3.astype(np.float32).copy()
    ao[deep_creases] = np.clip(ao[deep_creases] * 0.78, 0.35, 1.0)
    ao[armor_creases] = np.clip(ao[armor_creases] * 0.78, 0.35, 1.0)
    ao[org_creases] = np.clip(ao[org_creases] * 0.84, 0.35, 1.0)
    ao[brow_ridge] = np.clip(ao[brow_ridge] * 1.06, 0.35, 1.0)
    ao[armor_bevel] = np.clip(ao[armor_bevel] * 1.05, 0.35, 1.0)

    # Normal micro-bevel refinement (true 3D groove & ridge curvature)
    nrm = normal_v3.astype(np.float32).copy()
    H, W = mat_map.shape

    # Pixels immediately ABOVE a crease tilt slightly down (-Ny) into the groove;
    # pixels immediately BELOW a crease tilt slightly up (+Ny) catching top light (classic plate bevel!)
    if np.any(creases):
        above = np.zeros((H, W), dtype=bool)
        below = np.zeros((H, W), dtype=bool)
        above[:-1, :] = creases[1:, :] & (~creases[:-1, :]) & (mat_map[:-1, :] == mat_map[1:, :])
        below[1:, :] = creases[:-1, :] & (~creases[1:, :]) & (mat_map[1:, :] == mat_map[:-1, :])
        nrm[above, 1] -= 0.14
        nrm[below, 1] += 0.18
        nrm[creases, 1] -= 0.16

    # Brow & armor bevel crests tilt gently upward-forward to catch directional light naturally
    if np.any(brow_ridge):
        nrm[brow_ridge, 1] += 0.18
        nrm[brow_ridge, 2] += 0.10
    if np.any(armor_bevel):
        nrm[armor_bevel, 1] += 0.14
        nrm[armor_bevel, 2] += 0.10

    valid = mat_map > 0
    nrm[valid] = normalize_vectors(nrm[valid])
    nrm[valid, 2] = np.maximum(nrm[valid, 2], 0.30)
    nrm[valid] = normalize_vectors(nrm[valid])

    return albedo_u8, nrm, ao


def render_detail_vis(
    deshaded_rgba: np.ndarray,
    creases: np.ndarray,
    brow_ridge: np.ndarray,
    armor_bevel: np.ndarray,
) -> Image.Image:
    vis = deshaded_rgba.copy()
    # Dim base slightly so highlighted micro-details pop unmistakably
    fg = vis[..., 3] > 0
    vis[fg, :3] = (vis[fg, :3].astype(np.float32) * 0.55).astype(np.uint8)
    vis[creases, :3] = np.array([40, 230, 255], dtype=np.uint8)      # Cyan = 1px structural creases
    vis[brow_ridge, :3] = np.array([255, 220, 40], dtype=np.uint8)   # Yellow = eye-brow ridge
    vis[armor_bevel, :3] = np.array([255, 110, 220], dtype=np.uint8) # Magenta = armor plate bevel
    return Image.fromarray(vis, mode="RGBA")


def process_view(species: str, view: str) -> Dict:
    ext_dir = EXTRACTED_DIR / species
    v1_dir = OUT_DIR / species
    v3_dir = v1_dir / "v3"
    out_dir = v1_dir / "v4_detail"
    out_dir.mkdir(parents=True, exist_ok=True)

    vanilla_rgba = np.array(Image.open(ext_dir / f"{view}_assembled.png").convert("RGBA"))
    deshaded_rgba = np.array(Image.open(v1_dir / f"{view}_albedo_deshaded.png").convert("RGBA"))
    atlas_idx = np.load(ext_dir / f"{view}_atlas_idx.npy")
    atlas_coords = np.load(ext_dir / f"{view}_atlas_coords.npy")
    shadow_map = np.load(v1_dir / f"{view}_shadow_map.npy")
    mat_map = np.load(v3_dir / f"{view}_material_map_v3.npy")
    normal_v3 = np.load(v3_dir / f"{view}_normal_v3.npy")
    ao_v3 = np.load(v3_dir / f"{view}_ao_v3.npy")

    creases, brow_ridge, armor_bevel = detect_structural_micro_details(
        shadow_map, mat_map, albedo_rgb=deshaded_rgba[..., :3]
    )
    albedo_v4, normal_v4, ao_v4 = apply_micro_details(
        vanilla_rgba, deshaded_rgba, normal_v3, ao_v3, mat_map, creases, brow_ridge, armor_bevel,
        shadow_map=shadow_map,
    )

    valid = atlas_coords[..., 0] >= 0
    norms = np.linalg.norm(normal_v4[valid], axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert float(normal_v4[valid, 2].min()) >= 0.299

    Image.fromarray(albedo_v4, mode="RGBA").save(out_dir / f"{view}_albedo_detail_v4.png")
    np.save(out_dir / f"{view}_normal_v4.npy", normal_v4)
    Image.fromarray(encode_normal_png(normal_v4, valid), mode="RGBA").save(out_dir / f"{view}_normal_v4.png")
    np.save(out_dir / f"{view}_ao_v4.npy", ao_v4)
    render_detail_vis(deshaded_rgba, creases, brow_ridge, armor_bevel).save(
        out_dir / f"{view}_micro_detail_vis.png"
    )

    atlas_arr = build_normal_atlas(atlas_idx, atlas_coords, valid, normal_v4, mat_map, species)
    Image.fromarray(atlas_arr, mode="RGBA").save(out_dir / f"{view}_normal_atlas_v4.png")

    stats = {
        "species": species,
        "view": view,
        "creases_total_px": int(creases.sum()),
        "creases_armor_px": int((creases & (mat_map == MAT_HARD_ARMOR)).sum()),
        "creases_organic_px": int((creases & (mat_map != MAT_HARD_ARMOR)).sum()),
        "brow_ridge_px": int(brow_ridge.sum()),
        "armor_bevel_px": int(armor_bevel.sum()),
    }
    (out_dir / f"{view}_micro_detail_stats.json").write_text(json.dumps(stats, indent=2))
    print(
        f"[{species:9s}/{view:5s}] creases={stats['creases_total_px']:3d} "
        f"(armor={stats['creases_armor_px']:2d}, org={stats['creases_organic_px']:2d}) | "
        f"brow_ridge={stats['brow_ridge_px']:2d} | armor_bevel={stats['armor_bevel_px']:2d}"
    )
    return stats


def main() -> None:
    print("=== Stage C4: Zero-Hallucination Structural Micro-Detail Preservation ===")
    for sp in SPECIES_LIST:
        for vw in VIEWS:
            process_view(sp, vw)


if __name__ == "__main__":
    main()
