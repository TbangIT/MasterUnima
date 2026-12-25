#!/usr/bin/env python3
"""
Export Eidos Sprite Remaster (.esr) binary packs for all ready Pokémon in sprite_remaster/configs/*.json.

Each <monsno>_<front|back>.esr contains:
  Header (52 bytes, little-endian):
    4s  magic            = b"ESR1"
    I   monsno
    I   is_back          (0=front, 1=back)
    H   atlas_w          (256)
    H   atlas_h          (128)
    H   asm_w            (assembled frame-0 width)
    H   asm_h            (assembled frame-0 height)
    Q   atlas_alpha_hash (FNV-1a 64-bit over 256x128 opaque bitmask for O(1) runtime lookup)
    3f  l_cal            (calibrated L_cal vector)
    2f  flame_uv         (emissive centroid in [0..1], or -1,-1 if none)
  Payloads (raw RGBA8, directly uploadable to GPU):
    1. atlas_albedo  (256 * 128 * 4 bytes) — de-shaded + V4 micro-detail albedo mapped to MCSS atlas
    2. atlas_nrm_ao  (256 * 128 * 4 bytes) — R=Nx, G=Ny, B=AO, A=mat_id_code
    3. asm_albedo    (asm_w * asm_h * 4 bytes) — assembled frame-0 albedo (for eidos_spots)
    4. asm_nrm_ao    (asm_w * asm_h * 4 bytes) — assembled frame-0 R=Nx, G=Ny, B=AO, A=mat_id_code
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
MAT_CODE = {1: 0, 6: 0, 2: 96, 3: 128, 4: 160, 5: 240}


def fnv1a_64_alpha(opaque_mask: np.ndarray) -> int:
    """Deterministic FNV-1a 64-bit hash over flat boolean opaque mask (1 byte per texel: 0 or 1)."""
    h = 0xCBF29CE484222325
    prime = 0x100000001B3
    mask64 = 0xFFFFFFFFFFFFFFFF
    for b in opaque_mask.astype(np.uint8).tobytes():
        h ^= b
        h = (h * prime) & mask64
    return h


def pack_nrm_ao(normal: np.ndarray, ao: np.ndarray, mat: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pack (Nx, Ny, AO, mat_code) into RGBA8."""
    h, w = valid.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    nx = np.clip(np.round((normal[..., 0] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    ny = np.clip(np.round((normal[..., 1] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    ao_u8 = np.clip(np.round(ao * 255.0), 0, 255).astype(np.uint8)
    mc = np.zeros((h, w), dtype=np.uint8)
    for k, v in MAT_CODE.items():
        mc[mat == k] = v
    out[..., 0] = np.where(valid, nx, 128)
    out[..., 1] = np.where(valid, ny, 128)
    out[..., 2] = np.where(valid, ao_u8, 255)
    out[..., 3] = np.where(valid, mc, 0)
    return out


def export_species_view(
    species: str, monsno: int, view: str, out_dir: Path, suffix: str = ""
) -> Path | None:
    ext_dir = ROOT / "out" / "extracted" / species
    l1_dir = ROOT / "out" / "lighting" / species
    v3_dir = l1_dir / "v3"
    v4_dir = l1_dir / "v4_detail"

    cal_p = v3_dir / f"{view}_calibration_v3.json"
    if not cal_p.is_file():
        return None

    coords = np.load(ext_dir / f"{view}_atlas_coords.npy")  # (H, W, 2) -> (ay, ax)
    atlas_idx = np.load(ext_dir / f"{view}_atlas_idx.npy")  # (128, 256)
    valid = coords[..., 0] >= 0

    alb_p = v4_dir / f"{view}_albedo_detail_v4.png"
    asm_albedo = np.array(
        Image.open(alb_p if alb_p.exists() else (l1_dir / f"{view}_albedo_deshaded.png")).convert("RGBA"),
        dtype=np.uint8,
    )
    nrm_p = v4_dir / f"{view}_normal_v4.npy"
    normal = np.load(nrm_p if nrm_p.exists() else (v3_dir / f"{view}_normal_v3.npy")).astype(np.float32)
    ao_p = v4_dir / f"{view}_ao_v4.npy"
    ao = np.load(ao_p if ao_p.exists() else (v3_dir / f"{view}_ao_v3.npy")).astype(np.float32)
    mat_p = v3_dir / f"{view}_material_map_v3.npy"
    mat = np.load(mat_p if mat_p.exists() else (l1_dir / f"{view}_material_map.npy")).astype(np.uint8)
    cal = json.loads(cal_p.read_text(encoding="utf-8"))

    asm_h, asm_w = valid.shape
    asm_nrm_ao = pack_nrm_ao(normal, ao, mat, valid)

    # Scatter 1:1 to 256x128 MCSS atlas
    atlas_h, atlas_w = atlas_idx.shape  # 128, 256
    atlas_albedo = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)
    atlas_nrm_ao = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)
    atlas_nrm_ao[..., 0] = 128
    atlas_nrm_ao[..., 1] = 128
    atlas_nrm_ao[..., 2] = 255

    # Default opaque atlas pixels to vanilla palette colors if any cell wasn't covered in frame-0
    manifest = json.loads((ext_dir / f"{view}_manifest.json").read_text(encoding="utf-8"))
    pal = np.array(manifest["palette_rgb"], dtype=np.uint8)
    opaque_atlas = atlas_idx > 0
    atlas_albedo[opaque_atlas, :3] = pal[atlas_idx[opaque_atlas]]
    atlas_albedo[opaque_atlas, 3] = 255

    ay = coords[valid, 0]
    ax = coords[valid, 1]
    atlas_albedo[ay, ax] = asm_albedo[valid]
    atlas_nrm_ao[ay, ax] = asm_nrm_ao[valid]

    alpha_hash = fnv1a_64_alpha(opaque_atlas)
    l_cal = [float(x) for x in cal["L_cal"]]
    em_ys, em_xs = np.where(mat == 5)
    flame_uv = (float(np.mean(em_xs)) / max(asm_w, 1), float(np.mean(em_ys)) / max(asm_h, 1)) if len(em_xs) > 0 else (-1.0, -1.0)

    is_back = 1 if view == "back" else 0
    header = struct.pack(
        "<4sIIHHHHQ3f2f",
        b"ESR1",
        int(monsno),
        is_back,
        atlas_w,
        atlas_h,
        asm_w,
        asm_h,
        alpha_hash,
        l_cal[0],
        l_cal[1],
        l_cal[2],
        flame_uv[0],
        flame_uv[1],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{monsno}{suffix}_{view}.esr"
    with out_path.open("wb") as f:
        f.write(header)
        f.write(atlas_albedo.tobytes())
        f.write(atlas_nrm_ao.tobytes())
        f.write(asm_albedo.tobytes())
        f.write(asm_nrm_ao.tobytes())
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Export .esr binary sprite remaster packs for eidos.")
    ap.add_argument("--out", type=Path, default=ROOT.parent / "eidos_data" / "remaster", help="Output directory")
    args = ap.parse_args()

    count = 0
    for cfg_p in sorted((ROOT / "configs").glob("*.json")):
        c = json.loads(cfg_p.read_text(encoding="utf-8"))
        sp, monsno = c["species"], int(c["monsno"])
        suffix = "_f" if c.get("female", False) else ""
        for view in ("front", "back"):
            p = export_species_view(sp, monsno, view, args.out, suffix=suffix)
            if p is not None:
                count += 1
    print(f"Exported {count} .esr packs -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
