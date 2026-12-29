#!/usr/bin/env python3
"""
Stage 4c (V5 Emissive Zones) — Semantic Light-Zone Isolation & Bloom Mask Export.

Reads declarative `emissive_zones` from configs/<species>.json (written by the agent
per Pokémon after inspecting its anatomy/cells) and isolates true light-emitting regions
directly in 256x128 MCSS atlas space:

  - Marks bright emissive pixels as MAT_EMISSIVE (5) with exact original vanilla RGB
    and AO = 1.0, writing RGBA(vanilla_rgb, 255) into <view>_atlas_emissive_v5.png.
  - Marks optional soft/rim emissive pixels (e.g. dark-red flame contour) as
    MAT_EMISSIVE (5) with exact vanilla RGB and AO = 1.0, writing alpha=90 (~35%)
    so flame rims glow gently without washing out or shifting hue at night.
  - STRICT INVARIANT: ZERO normal map pixels are modified! Emission is rendered
    purely via lightweight colored separable bloom (no ray tracing, no normal bending).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from deshade_and_normal import MAT_EMISSIVE
from paths import OUT_EXTRACTED, OUT_LIGHTING


def process_emissive_zones(species: str, view: str, cfg: dict[str, Any]) -> dict[str, Any]:
    ext_dir = OUT_EXTRACTED / species
    v5_dir = OUT_LIGHTING / species / "v5_atlas"

    atlas_idx = np.load(ext_dir / f"{view}_atlas_idx.npy")  # (128, 256)
    vanilla_atlas = np.array(Image.open(ext_dir / f"{view}_atlas.png").convert("RGBA"), dtype=np.uint8)
    anim_p = ext_dir / f"{view}_mcss_anim.json"
    mcss_anim = json.loads(anim_p.read_text(encoding="utf-8")) if anim_p.is_file() else {}
    ncec_cells = (mcss_anim.get("ncec") or {}).get("cells", [])

    atlas_alb = np.array(Image.open(v5_dir / f"{view}_atlas_albedo_v5.png").convert("RGBA"), dtype=np.uint8)
    atlas_nrm = np.load(v5_dir / f"{view}_atlas_normal_v5.npy").astype(np.float32)
    atlas_ao = np.load(v5_dir / f"{view}_atlas_ao_v5.npy").astype(np.float32)
    atlas_mat = np.load(v5_dir / f"{view}_atlas_mat_v5.npy").astype(np.uint8)

    normal_before = atlas_nrm.copy()
    ah, aw = atlas_idx.shape
    opaque = atlas_idx > 0
    emissive_rgba = np.zeros((ah, aw, 4), dtype=np.uint8)

    zones = cfg.get("emissive_zones", [])
    bloom_radius = 0
    bloom_strength = 0.0
    bright_total = np.zeros((ah, aw), dtype=bool)
    soft_total = np.zeros((ah, aw), dtype=bool)
    zone_reports: list[dict[str, Any]] = []

    for zone in zones:
        mode = zone.get("mode", "palette")
        region_mask = np.zeros((ah, aw), dtype=bool)
        if mode == "cells":
            cell_ids = zone.get(f"{view}_cells", [])
            for ci in cell_ids:
                if 0 <= int(ci) < len(ncec_cells):
                    bq = ncec_cells[int(ci)].get("body", {})
                    bw, bh = int(bq.get("w", 0)), int(bq.get("h", 0))
                    bs, bt = int(bq.get("s", 0)), int(bq.get("t", 0))
                    if bw > 0 and bh > 0:
                        y0, y1 = max(0, bt), min(ah, bt + bh)
                        x0, x1 = max(0, bs), min(aw, bs + bw)
                        if y1 > y0 and x1 > x0:
                            region_mask[y0:y1, x0:x1] = True
            region_mask &= opaque
        else:
            region_mask = opaque.copy()

        bright_idxs = [int(i) for i in zone.get("palette_indices", [])]
        soft_idxs = [int(i) for i in zone.get("soft_palette_indices", [])]
        bright_m = region_mask & np.isin(atlas_idx, bright_idxs) if bright_idxs else np.zeros((ah, aw), dtype=bool)
        soft_m = (region_mask & np.isin(atlas_idx, soft_idxs) & (~bright_m)) if soft_idxs else np.zeros((ah, aw), dtype=bool)

        if np.any(bright_m):
            atlas_mat[bright_m] = MAT_EMISSIVE
            atlas_alb[bright_m] = vanilla_atlas[bright_m]
            atlas_ao[bright_m] = 1.0
            emissive_rgba[bright_m, :3] = vanilla_atlas[bright_m, :3]
            emissive_rgba[bright_m, 3] = 255
            bright_total |= bright_m

        if np.any(soft_m):
            atlas_mat[soft_m] = MAT_EMISSIVE
            atlas_alb[soft_m] = vanilla_atlas[soft_m]
            atlas_ao[soft_m] = 1.0
            emissive_rgba[soft_m, :3] = vanilla_atlas[soft_m, :3]
            emissive_rgba[soft_m, 3] = 90
            soft_total |= soft_m

        bloom_radius = max(bloom_radius, int(zone.get("bloom_radius", 4)))
        bloom_strength = max(bloom_strength, float(zone.get("bloom_strength", 0.35)))
        zone_reports.append(
            {
                "name": str(zone.get("name", "unnamed")),
                "mode": mode,
                "bright_px": int(bright_m.sum()),
                "soft_px": int(soft_m.sum()),
            }
        )

    # Backwards-compatible fallback for any pre-existing MAT_EMISSIVE pixels not in zones
    fallback_m = opaque & (atlas_mat == MAT_EMISSIVE) & (~bright_total) & (~soft_total)
    if np.any(fallback_m):
        emissive_rgba[fallback_m, :3] = vanilla_atlas[fallback_m, :3]
        emissive_rgba[fallback_m, 3] = 255
        bright_total |= fallback_m
        if bloom_radius == 0:
            bloom_radius = 4
            bloom_strength = 0.35

    # Strict invariant: ZERO normal map perturbation
    assert np.array_equal(atlas_nrm, normal_before), f"{species}/{view}: emissive_zones modified normals!"

    # Save updated atlas maps + emissive mask + report
    Image.fromarray(atlas_alb, mode="RGBA").save(v5_dir / f"{view}_atlas_albedo_v5.png")
    np.save(v5_dir / f"{view}_atlas_ao_v5.npy", atlas_ao.astype(np.float32))
    np.save(v5_dir / f"{view}_atlas_mat_v5.npy", atlas_mat.astype(np.uint8))
    Image.fromarray(emissive_rgba, mode="RGBA").save(v5_dir / f"{view}_atlas_emissive_v5.png")

    report = {
        "species": species,
        "view": view,
        "emissive_bright_px": int(bright_total.sum()),
        "emissive_soft_px": int(soft_total.sum()),
        "bloom_radius": bloom_radius,
        "bloom_strength": round(bloom_strength, 3),
        "normals_untouched": True,
        "zones": zone_reports,
    }
    (v5_dir / f"{view}_emissive_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
