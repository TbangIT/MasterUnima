#!/usr/bin/env python3
"""
Workstream D2: Pixel-Art-Aware Anime Cel-Shading Renderer & V2 Comparison Sheets
for the Pokemon BW Sprite Remaster pipeline (Samurott #503 & Charizard #6).

V2 upgrades over V1:
- Consumes Workstream C2's part-separated normal maps (`normal_v2.npy`),
  3D contact/cast AO (`ao_v2.npy`), and anatomical sub-parts (`subparts_v2.npy`).
- Computes continuous shading signal: shade = dot(N_v2, L) * (0.45 + 0.55 * ao_v2)
  with light-aware cel thresholds anchored to L.z (1:1 portable to HLSL).
- Runs a dedicated Pixel-Art Morphological Beauty Pass (`pixel_art_cel_cleanup`)
  strictly per (subpart_id, material_id):
    1. Connected-component de-speckle (removes 1px & 2px orphan dots)
    2. Anti-jag curve smoothing (snaps 1px L-protrusions & orphan notches)
    3. Crease-snapping (snaps 1px lit slivers trapped next to dark outlines mat==6)
    4. Final 1px de-speckle pass
- Rich anime hue-shifted color ramps (zero muddy gray/olive, zero plastic gloss).
- Generates 4 V2 Pipeline Comparison Sheets (including direct V1-vs-V2 panels)
  and 2 V2 MCSS Atlas Comparison Sheets.
"""

from __future__ import annotations

import json
import shutil
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT_EXTRACTED = ROOT / "out" / "extracted"
OUT_MODEL3D = ROOT / "out" / "model3d"
OUT_LIGHTING = ROOT / "out" / "lighting"
OUT_RENDER = ROOT / "out" / "render"
ARTIFACT_MEDIA = ROOT / "out" / "media"

SPECIES_META = {
    "samurott": {"name": "SAMUROTT", "dex": 503},
    "charizard": {"name": "CHARIZARD", "dex": 6},
    "serperior": {"name": "SERPERIOR", "dex": 497},
}
VIEWS = ["front", "back"]

# Studio dark-slate palette for contact sheets
BG_COLOR = (30, 34, 43)       # #1E222B
CARD_BG = (38, 43, 54)        # #262B36
CARD_BORDER = (58, 66, 82)    # #3A4252
HEADER_BG = (22, 25, 33)      # #161921
TEXT_PRIMARY = (240, 244, 250)
TEXT_SECONDARY = (165, 176, 196)
ACCENT_V2 = (102, 217, 168)   # Mint-teal accent for V2 cel panels
ACCENT_V1 = (235, 170, 95)    # Warm amber accent for V1 Old comparison panel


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


def _despeckle_components(
    bands: np.ndarray,
    subparts: np.ndarray,
    mat_map: np.ndarray,
    shade: np.ndarray,
    max_orphan_size: int = 2,
    min_subpart_size: int = 6,
) -> int:
    """Remove 4-connected orphan band clusters (size <= max_orphan_size) strictly within each (subpart, mat)."""
    h, w = bands.shape
    valid = np.isin(mat_map, (1, 2, 3)) & (subparts > 0)

    # Precompute pixel count per (subpart_id, mat_id)
    part_sizes: Dict[Tuple[int, int], int] = {}
    ys_v, xs_v = np.nonzero(valid)
    for y, x in zip(ys_v.tolist(), xs_v.tolist()):
        key = (int(subparts[y, x]), int(mat_map[y, x]))
        part_sizes[key] = part_sizes.get(key, 0) + 1

    visited = np.zeros((h, w), dtype=bool)
    changed = 0
    dirs4 = ((-1, 0), (1, 0), (0, -1), (0, 1))

    for y in range(h):
        for x in range(w):
            if not valid[y, x] or visited[y, x]:
                continue
            sp_id = int(subparts[y, x])
            m_id = int(mat_map[y, x])
            b_val = int(bands[y, x])

            # BFS for 4-connected component of identical (sp_id, m_id, b_val)
            comp: List[Tuple[int, int]] = []
            q = deque([(y, x)])
            visited[y, x] = True
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for dy, dx in dirs4:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                        if (
                            valid[ny, nx]
                            and int(subparts[ny, nx]) == sp_id
                            and int(mat_map[ny, nx]) == m_id
                            and int(bands[ny, nx]) == b_val
                        ):
                            visited[ny, nx] = True
                            q.append((ny, nx))

            p_size = part_sizes.get((sp_id, m_id), 0)
            # Only remove orphans inside subparts large enough to have meaningful shading structure
            size_limit = max_orphan_size
            if b_val == 3 and p_size >= 8:
                # 1px catchlight speckles look noisy; 2px+ catchlights are intentional crests
                size_limit = max(size_limit, 1)

            if len(comp) <= size_limit and p_size >= min_subpart_size:
                comp_set = set(comp)
                nbr_counts: Dict[int, int] = {}
                for cy, cx in comp:
                    for dy, dx in dirs4:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and (ny, nx) not in comp_set:
                            if (
                                valid[ny, nx]
                                and int(subparts[ny, nx]) == sp_id
                                and int(mat_map[ny, nx]) == m_id
                            ):
                                nb = int(bands[ny, nx])
                                nbr_counts[nb] = nbr_counts.get(nb, 0) + 1

                if nbr_counts:
                    # Pick most frequent neighbor band; break ties by smallest |nb - b_val|
                    best_band = max(
                        nbr_counts.items(),
                        key=lambda kv: (kv[1], -abs(kv[0] - b_val)),
                    )[0]
                    if best_band != b_val:
                        for cy, cx in comp:
                            bands[cy, cx] = best_band
                        changed += len(comp)

    return changed


def pixel_art_cel_cleanup(
    bands_in: np.ndarray,
    subparts: np.ndarray,
    mat_map: np.ndarray,
    shade: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Pixel-Art Morphological Beauty Pass ("bellezza della pixel art")
    operating strictly within each isolated (subpart_id, material_id):
      1. De-speckle: eliminate 1px and 2px orphan dots
      2. Anti-Jag Curve Smoothing: snap pixels differing from >=3 of 4-connected
         same-part neighbors (plus 1px corner dots) so shadow terminators form
         clean, deliberate hand-pixeled curves
      3. Crease-Snapping: if a lit band stops 1px shy of a dark internal outline
         (mat == 6) with shadow on both sides, snap cleanly to the crease
      4. Final 1px de-speckle pass
    """
    bands = bands_in.copy()
    h, w = bands.shape
    valid = np.isin(mat_map, (1, 2, 3)) & (subparts > 0)
    dirs4 = ((-1, 0), (1, 0), (0, -1), (0, 1))

    # --- Pass 1: Connected-Component De-speckle (1px & 2px orphans) ---
    despeckled = _despeckle_components(
        bands, subparts, mat_map, shade, max_orphan_size=2, min_subpart_size=6
    )

    # --- Pass 2: Anti-Jag Curve Smoothing (2 iterations) ---
    antijag_total = 0
    for _ in range(2):
        next_bands = bands.copy()
        iter_changed = 0
        for y in range(h):
            for x in range(w):
                if not valid[y, x]:
                    continue
                sp_id = int(subparts[y, x])
                m_id = int(mat_map[y, x])
                b_cur = int(bands[y, x])

                same_nbrs: List[int] = []
                nbr_coords: List[Tuple[int, int]] = []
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
                        nbr_coords.append((dy, dx))

                n_nbr = len(same_nbrs)
                if n_nbr >= 3:
                    counts: Dict[int, int] = {}
                    for nb in same_nbrs:
                        counts[nb] = counts.get(nb, 0) + 1
                    maj_band, maj_cnt = max(counts.items(), key=lambda kv: kv[1])
                    if maj_band != b_cur and maj_cnt >= 3:
                        next_bands[y, x] = maj_band
                        iter_changed += 1
                elif n_nbr == 2:
                    # 1px corner protrusion on a subpart boundary: both 4-neighbors
                    # AND their shared diagonal neighbor belong to the same other band
                    if same_nbrs[0] == same_nbrs[1] and same_nbrs[0] != b_cur:
                        d0, d1 = nbr_coords[0], nbr_coords[1]
                        if d0[0] + d1[0] != 0 or d0[1] + d1[1] != 0:  # orthogonal corner
                            diag_y, diag_x = y + d0[0] + d1[0], x + d0[1] + d1[1]
                            if (
                                0 <= diag_y < h
                                and 0 <= diag_x < w
                                and valid[diag_y, diag_x]
                                and int(subparts[diag_y, diag_x]) == sp_id
                                and int(mat_map[diag_y, diag_x]) == m_id
                                and int(bands[diag_y, diag_x]) == same_nbrs[0]
                            ):
                                next_bands[y, x] = same_nbrs[0]
                                iter_changed += 1

        bands = next_bands
        antijag_total += iter_changed
        if iter_changed == 0:
            break

    # --- Pass 3: Crease-Snapping next to dark internal outlines (mat == 6) ---
    crease_snapped = 0
    next_bands = bands.copy()
    for y in range(h):
        for x in range(w):
            if not valid[y, x] or int(bands[y, x]) != 2:
                continue
            sp_id = int(subparts[y, x])
            m_id = int(mat_map[y, x])

            snap = False
            for dy, dx in dirs4:
                oy, ox = y + dy, x + dx
                by, bx = y - dy, x - dx
                fy, fx = y + 2 * dy, x + 2 * dx
                if not (0 <= oy < h and 0 <= ox < w and int(mat_map[oy, ox]) == 6):
                    continue
                # Must have shadow immediately behind in the same subpart
                if not (
                    0 <= by < h
                    and 0 <= bx < w
                    and valid[by, bx]
                    and int(subparts[by, bx]) == sp_id
                    and int(mat_map[by, bx]) == m_id
                    and int(bands[by, bx]) <= 1
                ):
                    continue
                # And shadow on the other side of the dark internal outline
                if (
                    0 <= fy < h
                    and 0 <= fx < w
                    and valid[fy, fx]
                    and int(bands[fy, fx]) <= 1
                ):
                    snap = True
                    break

            if snap:
                next_bands[y, x] = 1
                crease_snapped += 1
    bands = next_bands

    # --- Pass 4: Final 1px de-speckle ---
    despeckled += _despeckle_components(
        bands, subparts, mat_map, shade, max_orphan_size=1, min_subpart_size=5
    )

    stats = {
        "despeckled_px": despeckled,
        "antijag_px": antijag_total,
        "crease_snapped_px": crease_snapped,
        "total_changed_px": int(np.sum((bands != bands_in) & valid)),
    }
    return bands, stats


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


def cel_shade_sprite_v2(
    albedo_rgba: np.ndarray,
    normal_v2: np.ndarray,
    ao_v2: np.ndarray,
    subparts_v2: np.ndarray,
    mat_map: np.ndarray,
    light_dir: np.ndarray,
    light_color: Tuple[float, float, float],
    shadow_color: Tuple[float, float, float],
    deep_shadow_color: Tuple[float, float, float],
    rim_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rim_strength: float = 0.0,
    flame_strength: float = 0.24,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    V2 Pixel-Art-Aware Anime Cel-Shading Renderer.

    Material IDs:
      0: transparent
      1: organic matte (skin, scales, fur, wing membrane) -> 3-band cel (0,1,2), ZERO specular
      2: hard matte armor/helmet/shell -> 3-band cel + chalky-matte stepped catchlight (+11% lift)
      3: claws/teeth/keratin -> 3-band cel + clean lit edge (+10% lift)
      4: eyes -> crisp sclera/iris with subtle upper-eyelid shadow
      5: emissive flame -> 100% self-lit + pixel-art-cleaned cel-stepped warm orange bounce light
      6: dark outlines -> crisp, unwashed dark pixel-art outlines gently ambient-harmonized
    """
    h, w, _ = albedo_rgba.shape
    albedo = albedo_rgba[..., :3].astype(np.float32) / 255.0
    alpha = albedo_rgba[..., 3]

    L = normalize_vec(light_dir)
    l_col = np.array(light_color, dtype=np.float32)[None, None, :]
    s_col = np.array(shadow_color, dtype=np.float32)[None, None, :]
    ds_col = np.array(deep_shadow_color, dtype=np.float32)[None, None, :]
    r_col = np.array(rim_color, dtype=np.float32)[None, None, :]

    # Normalize normals defensively
    n_len = np.linalg.norm(normal_v2, axis=-1, keepdims=True)
    N = np.where(
        n_len > 1e-5,
        normal_v2 / np.maximum(n_len, 1e-5),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    ndl = np.sum(N * L[None, None, :], axis=-1)
    nz = N[..., 2]
    ny = N[..., 1]

    # 1. Continuous shading signal grounded by 3D contact/cast AO
    shade = ndl * (0.45 + 0.55 * np.clip(ao_v2, 0.0, 1.0))

    # 2. Light-aware discrete cel band quantization (anchored to L.z for HLSL parity)
    lz = float(np.clip(L[2], 0.25, 0.98))
    t_mid_base = 0.02 + 0.76 * lz

    bands = np.full((h, w), 2, dtype=np.int32)

    # Organic matte (mat == 1): bands 0, 1, 2 (ZERO specular)
    m1 = mat_map == 1
    if np.any(m1):
        t_deep_1 = t_mid_base - 0.24
        t_mid_1 = t_mid_base
        b1 = np.where(shade < t_deep_1, 0, np.where(shade < t_mid_1, 1, 2))
        bands[m1] = b1[m1]

    # Hard armor/helmet/shell (mat == 2): bands 0, 1, 2, 3 (matte catchlight crest)
    m2 = mat_map == 2
    if np.any(m2):
        t_deep_2 = t_mid_base - 0.21
        t_mid_2 = t_mid_base + 0.03
        t_catch_2 = min(0.95, t_mid_base + 0.20)
        b2 = np.where(
            shade < t_deep_2,
            0,
            np.where(shade < t_mid_2, 1, np.where(shade < t_catch_2, 2, 3)),
        )
        bands[m2] = b2[m2]

    # Claws / teeth (mat == 3): bands 0, 1, 2, 3 (clean lit edge)
    m3 = mat_map == 3
    if np.any(m3):
        t_deep_3 = t_mid_base - 0.22
        t_mid_3 = t_mid_base + 0.01
        t_catch_3 = min(0.94, t_mid_base + 0.19)
        b3 = np.where(
            shade < t_deep_3,
            0,
            np.where(shade < t_mid_3, 1, np.where(shade < t_catch_3, 2, 3)),
        )
        bands[m3] = b3[m3]

    # 3. Pixel-Art Morphological Beauty Pass (strictly per subpart & material)
    bands, cleanup_stats = pixel_art_cel_cleanup(bands, subparts_v2, mat_map, shade)

    # 4. Apply rich anime hue-shifted color ramps
    out = np.zeros((h, w, 3), dtype=np.float32)

    # Material 1: Organic matte
    if np.any(m1):
        c1 = np.zeros_like(albedo)
        b0 = m1 & (bands == 0)
        b1m = m1 & (bands == 1)
        b2m = m1 & (bands >= 2)
        c_deep = boost_chroma(albedo, 1.18) * ds_col
        c_shad = boost_chroma(albedo, 1.14) * s_col
        c_lit = albedo * l_col
        c1[b0] = c_deep[b0]
        c1[b1m] = c_shad[b1m]
        c1[b2m] = c_lit[b2m]
        out[m1] = c1[m1]

    # Material 2: Hard matte armor/helmet/shell (+11% flat chalky-matte catchlight)
    if np.any(m2):
        c2 = np.zeros_like(albedo)
        b0 = m2 & (bands == 0)
        b1m = m2 & (bands == 1)
        b2m = m2 & (bands == 2)
        b3m = m2 & (bands == 3)
        c_deep = boost_chroma(albedo, 1.12) * ds_col
        c_shad = boost_chroma(albedo, 1.10) * s_col
        c_lit = albedo * l_col
        c_catch = albedo * l_col + 0.11 * l_col
        c2[b0] = c_deep[b0]
        c2[b1m] = c_shad[b1m]
        c2[b2m] = c_lit[b2m]
        c2[b3m] = c_catch[b3m]
        out[m2] = c2[m2]

    # Material 3: Claws / teeth (+10% clean lit edge)
    if np.any(m3):
        c3 = np.zeros_like(albedo)
        b0 = m3 & (bands == 0)
        b1m = m3 & (bands == 1)
        b2m = m3 & (bands == 2)
        b3m = m3 & (bands == 3)
        c_deep = albedo * ds_col
        c_shad = albedo * s_col
        c_lit = albedo * l_col
        c_edge = albedo * l_col + 0.10 * l_col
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

    # Optional crisp pixel-art-cleaned anime silhouette rim light (Sunset / Twilight)
    if rim_strength > 0.0:
        opaque = alpha > 16
        # 2px silhouette-hugging band via two 4-connected erosions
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
        # Also include pixels adjacent to dark outer/silhouette outline (mat == 6 touching transparent)
        near_sil = opaque & (~e2)
        nxy_dot_lxy = N[..., 0] * L[0] + N[..., 1] * L[1]
        rim_domain = np.isin(mat_map, (1, 2, 3))
        rim_raw = (
            rim_domain & near_sil & (nxy_dot_lxy > 0.14) & (bands >= 2)
        ).astype(np.int32)
        rim_clean = despeckle_discrete_mask(rim_raw, subparts_v2, mat_map)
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

        # Discrete 2-band cel-stepped bounce + pixel-art de-speckle
        bounce_band = np.where(bounce_raw > 0.30, 2, np.where(bounce_raw > 0.11, 1, 0)).astype(
            np.int32
        )
        bounce_band = despeckle_discrete_mask(bounce_band, subparts_v2, mat_map)
        bounce_weight = np.where(bounce_band == 2, 1.0, np.where(bounce_band == 1, 0.45, 0.0)).astype(
            np.float32
        )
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


def get_lighting_scenarios_v2(l_cal: List[float]) -> List[Dict]:
    return [
        {
            "key": "L1_matched",
            "label": "7. V2 Cel: Matched Light",
            "light_dir": normalize_vec(l_cal),
            "light_color": (1.03, 1.01, 0.96),
            "shadow_color": (0.70, 0.64, 0.84),
            "deep_shadow_color": (0.52, 0.46, 0.72),
            "rim_color": (0.0, 0.0, 0.0),
            "rim_strength": 0.0,
            "flame_strength": 0.22,
        },
        {
            "key": "L2_left",
            "label": "8. V2 Cel: Left-Top",
            "light_dir": normalize_vec([-0.68, 0.55, 0.48]),
            "light_color": (1.03, 1.01, 0.96),
            "shadow_color": (0.70, 0.64, 0.84),
            "deep_shadow_color": (0.52, 0.46, 0.72),
            "rim_color": (0.0, 0.0, 0.0),
            "rim_strength": 0.0,
            "flame_strength": 0.24,
        },
        {
            "key": "L3_right",
            "label": "9. V2 Cel: Right-Top",
            "light_dir": normalize_vec([0.68, 0.55, 0.48]),
            "light_color": (1.03, 1.01, 0.96),
            "shadow_color": (0.70, 0.64, 0.84),
            "deep_shadow_color": (0.52, 0.46, 0.72),
            "rim_color": (0.0, 0.0, 0.0),
            "rim_strength": 0.0,
            "flame_strength": 0.24,
        },
        {
            "key": "L4_sunset",
            "label": "10. V2 Cel: Sunset/Night",
            "light_dir": normalize_vec([0.72, 0.22, 0.65]),
            "light_color": (1.12, 0.86, 0.68),
            "shadow_color": (0.50, 0.42, 0.69),
            "deep_shadow_color": (0.35, 0.29, 0.55),
            "rim_color": (1.24, 0.78, 0.40),
            "rim_strength": 0.36,
            "flame_strength": 0.52,
        },
    ]


def crop_to_content(img: Image.Image, pad_ratio: float = 0.08) -> Image.Image:
    """Tightly auto-crop an RGBA or uniform-background render around its foreground silhouette."""
    arr = np.array(img.convert("RGBA"))
    alpha_mask = arr[..., 3] > 16
    if np.all(alpha_mask):
        bg = arr[0, 0, :3].astype(np.int16)
        diff = np.abs(arr[..., :3].astype(np.int16) - bg[None, None, :]).max(axis=-1)
        fg = diff > 10
    else:
        fg = alpha_mask
    ys, xs = np.nonzero(fg)
    if len(xs) == 0:
        return img
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    pad = int(round(max(bw, bh) * pad_ratio))
    cx0 = max(0, x0 - pad)
    cy0 = max(0, y0 - pad)
    cx1 = min(img.width, x1 + pad)
    cy1 = min(img.height, y1 + pad)
    return img.crop((cx0, cy0, cx1, cy1))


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


def make_pipeline_v2_sheet(
    species: str,
    view: str,
    cal_meta: Dict,
    shadow_summary: Dict,
    cel_images: Dict[str, Image.Image],
    out_path: Path,
) -> None:
    meta = SPECIES_META[species]
    best_match = shadow_summary["views"][view]["best_match"]
    jolteon_path = OUT_MODEL3D / species / "v2" / f"{view}_jolteon_shadow_{best_match}.png"

    vanilla = Image.open(OUT_EXTRACTED / species / f"{view}_assembled.png").convert("RGBA")
    jolteon_3d = crop_to_content(Image.open(jolteon_path).convert("RGBA"), pad_ratio=0.07)
    subparts_vis = Image.open(OUT_LIGHTING / species / "v2" / f"{view}_subparts_v2_vis.png").convert("RGBA")
    ao_vis = Image.open(OUT_LIGHTING / species / "v2" / f"{view}_ao_v2.png").convert("RGBA")
    normal_v2_vis = Image.open(OUT_LIGHTING / species / "v2" / f"{view}_normal_v2.png").convert("RGBA")
    v1_old = Image.open(OUT_RENDER / species / f"{view}_cel_L1_original.png").convert("RGBA")

    panels = [
        ("1. Vanilla BW Sprite", vanilla, True, 4, TEXT_PRIMARY),
        ("2. Jolteon 3D Shadows", jolteon_3d, False, None, TEXT_PRIMARY),
        ("3. Sub-Parts V2", subparts_vis, True, 4, TEXT_PRIMARY),
        ("4. Contact/Cast AO V2", ao_vis, True, 4, TEXT_PRIMARY),
        ("5. Normal Map V2 (Separated)", normal_v2_vis, True, 4, TEXT_PRIMARY),
        ("6. V1 Cel (Old)", v1_old, True, 4, ACCENT_V1),
        ("7. V2 Cel: Matched Light", cel_images["L1_matched"], True, 4, ACCENT_V2),
        ("8. V2 Cel: Left-Top", cel_images["L2_left"], True, 4, ACCENT_V2),
        ("9. V2 Cel: Right-Top", cel_images["L3_right"], True, 4, ACCENT_V2),
        ("10. V2 Cel: Sunset/Night", cel_images["L4_sunset"], True, 4, ACCENT_V2),
    ]

    cols, rows = 5, 2
    cell_w, cell_h = 428, 456
    label_h = 38
    pad = 16
    header_h = 84
    footer_h = 44

    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = header_h + pad + rows * (cell_h + pad) + footer_h

    canvas = Image.new("RGB", (sheet_w, sheet_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    font_title = load_font(26, bold=True)
    font_sub = load_font(15, bold=False)
    font_label = load_font(16, bold=True)
    font_footer = load_font(14, bold=False)

    # Header banner
    draw.rectangle([0, 0, sheet_w, header_h], fill=HEADER_BG)
    draw.line([0, header_h - 1, sheet_w, header_h - 1], fill=CARD_BORDER, width=2)

    title_text = f"{meta['name']} (#{meta['dex']:03d}) — {view.upper()} VIEW   |   Pokemon BW Sprite Remaster V2"
    az = cal_meta.get("L_cal_azimuth_deg", 0.0)
    el = cal_meta.get("L_cal_elevation_deg", 0.0)
    m = cal_meta.get("metrics", {})
    r_v1 = m.get("v1_pearson_r_raw_vs_v1_light", 0.0)
    r_v2 = m.get("v2_pearson_r_raw_vs_L_cal", 0.0)
    sub_n = cal_meta.get("subpart_count", 0)
    sub_text = (
        f"Calibrated L_cal: Az {az:+.0f}°, El {el:+.0f}°   •   "
        f"3D Match: {best_match}   •   "
        f"Shadow Correlation r: V1 {r_v1:.2f} -> V2 {r_v2:.2f}   •   "
        f"Sub-Parts: {sub_n}   •   "
        f"Pixel-Art Cel Cleanup (De-speckle + Anti-Jag + Crease-Snap)"
    )
    draw.text((22, 15), title_text, fill=TEXT_PRIMARY, font=font_title)
    draw.text((22, 52), sub_text, fill=TEXT_SECONDARY, font=font_sub)

    # Panels
    for idx, (label, img, nearest, scale, label_col) in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)
        x1 = x0 + cell_w
        y1 = y0 + cell_h

        border_col = (74, 128, 108) if idx >= 6 else ((130, 102, 68) if idx == 5 else CARD_BORDER)
        draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=CARD_BG, outline=border_col, width=1)
        draw.rounded_rectangle([x0, y0, x1, y0 + label_h], radius=8, fill=(28, 32, 41))
        draw.rectangle([x0, y0 + label_h - 8, x1, y0 + label_h], fill=(28, 32, 41))
        draw.line([x0, y0 + label_h, x1, y0 + label_h], fill=border_col, width=1)

        draw.text((x0 + 14, y0 + 10), label, fill=label_col, font=font_label)

        inner_pad = 10
        box_w = cell_w - 2 * inner_pad
        box_h = cell_h - label_h - 2 * inner_pad
        fitted = fit_image_in_box(img, box_w, box_h, nearest=nearest, scale=scale)
        px = x0 + inner_pad + (box_w - fitted.width) // 2
        py = y0 + label_h + inner_pad + (box_h - fitted.height) // 2
        canvas.paste(fitted, (px, py), fitted if fitted.mode == "RGBA" else None)

    # Footer
    fy0 = sheet_h - footer_h
    draw.rectangle([0, fy0, sheet_w, sheet_h], fill=HEADER_BG)
    draw.line([0, fy0, sheet_w, fy0], fill=CARD_BORDER, width=1)
    legend_text = (
        "V2 Cel Pipeline:  shade = dot(N_v2, L) * (0.45 + 0.55 * AO_v2)   •   "
        "Per-Subpart Morphological Cleanup (Zero Part Bleed)   •   "
        "Zero Plastic Specular (Chalky-Matte Armor Catchlight Only)   •   "
        "4× Nearest-Neighbor Studio Preview"
    )
    draw.text((22, fy0 + 14), legend_text, fill=TEXT_SECONDARY, font=font_footer)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def make_atlas_v2_sheet(species: str, out_path: Path) -> None:
    """
    256x128 V2 MCSS Atlas Comparison Sheet (Front & Back rows, 2x nearest-neighbor):
      Col 1: Vanilla MCSS Atlas
      Col 2: Normal Map V2 Atlas RGB (properly masked by atlas_idx > 0)
      Col 3: Atlas Material Channel (Alpha codes 0/96/128/160/240 color-coded)
    """
    meta = SPECIES_META[species]
    mat_code_colors = {
        0: (70, 150, 220),    # Organic matte
        96: (235, 175, 65),   # Hard armor / shell / horn
        128: (240, 235, 120), # Claw / tooth
        160: (90, 230, 210),  # Eye
        240: (255, 95, 45),   # Emissive flame
    }

    scale = 2
    panel_w = 256 * scale
    panel_h = 128 * scale
    cell_w = panel_w + 24
    cell_h = panel_h + 52
    label_h = 36
    pad = 16
    header_h = 80
    footer_h = 46

    cols, rows = 3, 2
    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = header_h + pad + rows * (cell_h + pad) + footer_h

    canvas = Image.new("RGB", (sheet_w, sheet_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    font_title = load_font(24, bold=True)
    font_sub = load_font(15, bold=False)
    font_label = load_font(15, bold=True)
    font_footer = load_font(14, bold=False)

    draw.rectangle([0, 0, sheet_w, header_h], fill=HEADER_BG)
    draw.line([0, header_h - 1, sheet_w, header_h - 1], fill=CARD_BORDER, width=2)
    draw.text(
        (22, 14),
        f"{meta['name']} (#{meta['dex']:03d}) — MCSS 256×128 V2 Atlas Comparison (2× Nearest-Neighbor)",
        fill=TEXT_PRIMARY,
        font=font_title,
    )
    draw.text(
        (22, 48),
        "1:1 UV-mapped MCSS sprite atlas: Vanilla 4bpp Texture  vs  Part-Separated V2 Normal Atlas RGB (masked by atlas_idx > 0)  vs  Material Channel (A)",
        fill=TEXT_SECONDARY,
        font=font_sub,
    )

    for r, view in enumerate(VIEWS):
        atlas_vanilla = Image.open(OUT_EXTRACTED / species / f"{view}_atlas.png").convert("RGBA")
        atlas_idx = np.load(OUT_EXTRACTED / species / f"{view}_atlas_idx.npy")
        normal_atlas_v2 = np.array(
            Image.open(OUT_LIGHTING / species / "v2" / f"{view}_normal_atlas_v2.png").convert("RGBA")
        )

        opaque_mask = atlas_idx > 0

        norm_vis_arr = np.zeros((128, 256, 4), dtype=np.uint8)
        norm_vis_arr[..., :3] = normal_atlas_v2[..., :3]
        norm_vis_arr[..., 3] = np.where(opaque_mask, 255, 0).astype(np.uint8)
        norm_vis_img = Image.fromarray(norm_vis_arr, mode="RGBA")

        mat_a = normal_atlas_v2[..., 3]
        mat_vis_arr = np.zeros((128, 256, 4), dtype=np.uint8)
        for code, rgb in mat_code_colors.items():
            m = opaque_mask & (mat_a == code)
            mat_vis_arr[m, 0] = rgb[0]
            mat_vis_arr[m, 1] = rgb[1]
            mat_vis_arr[m, 2] = rgb[2]
            mat_vis_arr[m, 3] = 255
        unmapped = opaque_mask & (mat_vis_arr[..., 3] == 0)
        mat_vis_arr[unmapped] = (200, 120, 220, 255)
        mat_vis_img = Image.fromarray(mat_vis_arr, mode="RGBA")

        row_items = [
            (f"{view.upper()} — Vanilla MCSS Atlas (256×128)", atlas_vanilla),
            (f"{view.upper()} — Normal Map V2 Atlas RGB (Masked)", norm_vis_img),
            (f"{view.upper()} — Material Code Channel (Alpha)", mat_vis_img),
        ]

        for c, (label, img) in enumerate(row_items):
            x0 = pad + c * (cell_w + pad)
            y0 = header_h + pad + r * (cell_h + pad)
            x1 = x0 + cell_w
            y1 = y0 + cell_h

            draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=CARD_BG, outline=CARD_BORDER, width=1)
            draw.rounded_rectangle([x0, y0, x1, y0 + label_h], radius=8, fill=(28, 32, 41))
            draw.rectangle([x0, y0 + label_h - 8, x1, y0 + label_h], fill=(28, 32, 41))
            draw.line([x0, y0 + label_h, x1, y0 + label_h], fill=CARD_BORDER, width=1)
            draw.text((x0 + 12, y0 + 9), label, fill=TEXT_PRIMARY, font=font_label)

            scaled = img.resize((panel_w, panel_h), resample=Image.Resampling.NEAREST)
            px = x0 + 12
            py = y0 + label_h + 8
            draw.rectangle(
                [px - 1, py - 1, px + panel_w, py + panel_h],
                fill=(20, 23, 30),
                outline=(50, 56, 70),
            )
            canvas.paste(scaled, (px, py), scaled)

    fy0 = sheet_h - footer_h
    draw.rectangle([0, fy0, sheet_w, sheet_h], fill=HEADER_BG)
    draw.line([0, fy0, sheet_w, fy0], fill=CARD_BORDER, width=1)

    swatches = [
        ("A=0: Organic Matte", mat_code_colors[0]),
        ("A=96: Hard Armor/Shell/Horn", mat_code_colors[96]),
        ("A=128: Claws/Teeth", mat_code_colors[128]),
        ("A=160: Eyes", mat_code_colors[160]),
        ("A=240: Emissive Flame", mat_code_colors[240]),
    ]
    cx = 22
    draw.text((cx, fy0 + 14), "Alpha Material Codes:", fill=TEXT_PRIMARY, font=font_footer)
    cx += 168
    for text, rgb in swatches:
        draw.rectangle([cx, fy0 + 14, cx + 16, fy0 + 30], fill=rgb, outline=(220, 225, 235))
        draw.text((cx + 22, fy0 + 14), text, fill=TEXT_SECONDARY, font=font_footer)
        cx += 22 + int(draw.textlength(text, font=font_footer)) + 26

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    ARTIFACT_MEDIA.mkdir(parents=True, exist_ok=True)

    for species in ["samurott", "charizard"]:
        sp_out = OUT_RENDER / species / "v2"
        sp_out.mkdir(parents=True, exist_ok=True)

        with open(OUT_MODEL3D / species / "v2" / "shadow_match_summary.json", "r", encoding="utf-8") as f:
            shadow_summary = json.load(f)

        for view in VIEWS:
            albedo_rgba = np.array(
                Image.open(OUT_LIGHTING / species / f"{view}_albedo_deshaded.png").convert("RGBA")
            )
            normal_v2 = np.load(OUT_LIGHTING / species / "v2" / f"{view}_normal_v2.npy")
            ao_v2 = np.load(OUT_LIGHTING / species / "v2" / f"{view}_ao_v2.npy")
            subparts_v2 = np.load(OUT_LIGHTING / species / "v2" / f"{view}_subparts_v2.npy")
            mat_map = np.load(OUT_LIGHTING / species / f"{view}_material_map.npy")

            with open(OUT_LIGHTING / species / "v2" / f"{view}_calibration_v2.json", "r", encoding="utf-8") as f:
                cal_meta = json.load(f)

            scenarios = get_lighting_scenarios_v2(cal_meta["L_cal"])
            cel_images: Dict[str, Image.Image] = {}

            for sc in scenarios:
                rendered, stats = cel_shade_sprite_v2(
                    albedo_rgba=albedo_rgba,
                    normal_v2=normal_v2,
                    ao_v2=ao_v2,
                    subparts_v2=subparts_v2,
                    mat_map=mat_map,
                    light_dir=sc["light_dir"],
                    light_color=sc["light_color"],
                    shadow_color=sc["shadow_color"],
                    deep_shadow_color=sc["deep_shadow_color"],
                    rim_color=sc["rim_color"],
                    rim_strength=sc["rim_strength"],
                    flame_strength=sc["flame_strength"],
                )
                img = Image.fromarray(rendered, mode="RGBA")
                img_path = sp_out / f"{view}_cel_{sc['key']}.png"
                img.save(img_path)
                cel_images[sc["key"]] = img
                print(
                    f"  [{species}/{view} {sc['key']:10s}] cleanup: "
                    f"despeckle={stats['despeckled_px']:3d}, "
                    f"antijag={stats['antijag_px']:3d}, "
                    f"crease={stats['crease_snapped_px']:2d}, "
                    f"net_changed={stats['total_changed_px']:3d}"
                )

            sheet_path = sp_out / f"{view}_pipeline_v2_sheet.png"
            make_pipeline_v2_sheet(species, view, cal_meta, shadow_summary, cel_images, sheet_path)
            shutil.copy2(sheet_path, ARTIFACT_MEDIA / f"{species}_{view}_pipeline_v2_sheet.png")
            print(f"[OK] Rendered {species}/{view} V2 sheet -> {sheet_path}")

        atlas_sheet_path = sp_out / f"{species}_atlas_v2_sheet.png"
        make_atlas_v2_sheet(species, atlas_sheet_path)
        shutil.copy2(atlas_sheet_path, ARTIFACT_MEDIA / f"{species}_atlas_v2_sheet.png")
        print(f"[OK] Composed V2 atlas sheet -> {atlas_sheet_path}")


if __name__ == "__main__":
    main()
