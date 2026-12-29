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
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, sobel

ROOT = Path(__file__).resolve().parent
MAT_CODE = {1: 0, 6: 48, 2: 96, 3: 128, 4: 160, 5: 240}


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


def build_palette_luts(
    pal: np.ndarray, cfg: dict | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-palette-index (deshaded_rgb, mat_id, shadow) LUTs from species config."""
    n_pal = len(pal)
    deshaded_rgb = pal.copy().astype(np.uint8)
    luma = 0.299 * pal[:, 0] + 0.587 * pal[:, 1] + 0.114 * pal[:, 2]
    mat_lut = np.where(luma < 45.0, 6, 1).astype(np.uint8)
    shadow_lut = np.zeros(n_pal, dtype=np.float32)

    if cfg:
        deshade = cfg.get("deshade", {})
        if deshade.get("mode") == "declarative":
            for k_str, entry in deshade.get("entries", {}).items():
                idx = int(k_str)
                if not (0 <= idx < n_pal):
                    continue
                mat_lut[idx] = int(entry.get("mat", 1))
                shadow_lut[idx] = float(entry.get("shadow", 0.0))
                base_rgb = entry.get("base_rgb", "palette")
                if base_rgb == "palette":
                    deshaded_rgb[idx] = pal[idx]
                elif isinstance(base_rgb, str) and base_rgb.startswith("lit:"):
                    ref_idx = int(base_rgb.split(":", 1)[1])
                    if 0 <= ref_idx < n_pal:
                        deshaded_rgb[idx] = pal[ref_idx]
                elif isinstance(base_rgb, (list, tuple)) and len(base_rgb) == 3:
                    deshaded_rgb[idx] = np.clip(np.round(base_rgb), 0, 255).astype(np.uint8)

    return deshaded_rgb, mat_lut, shadow_lut


def export_species_view(
    species: str,
    monsno: int,
    view: str,
    out_dir: Path,
    suffix: str = "",
    cfg: dict | None = None,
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
    v5_dir = l1_dir / "v5_atlas"
    v5_alb_p = v5_dir / f"{view}_atlas_albedo_v5.png"
    v5_nrm_p = v5_dir / f"{view}_atlas_normal_v5.npy"
    v5_ao_p = v5_dir / f"{view}_atlas_ao_v5.npy"
    v5_mat_p = v5_dir / f"{view}_atlas_mat_v5.npy"
    opaque_atlas = atlas_idx > 0
    l_cal = [float(x) for x in cal["L_cal"]]

    if v5_alb_p.is_file() and v5_nrm_p.is_file() and v5_ao_p.is_file() and v5_mat_p.is_file():
        atlas_albedo = np.array(Image.open(v5_alb_p).convert("RGBA"), dtype=np.uint8)
        a_nrm = np.load(v5_nrm_p).astype(np.float32)
        a_ao = np.load(v5_ao_p).astype(np.float32)
        a_mat = np.load(v5_mat_p).astype(np.uint8)
        atlas_nrm_ao = pack_nrm_ao(a_nrm, a_ao, a_mat, opaque_atlas)
        atlas_h, atlas_w = atlas_idx.shape
    else:
        atlas_h, atlas_w = atlas_idx.shape  # 128, 256
        atlas_albedo = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)
        atlas_nrm_ao = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)
        atlas_nrm_ao[..., 0] = 128
        atlas_nrm_ao[..., 1] = 128
        atlas_nrm_ao[..., 2] = 255

        # Fill opaque atlas pixels: de-shade + 2D-sculpt non-Frame-0 animation cells,
        # then scatter exact V4 3D-guided Frame-0 pixels onto (ay, ax) without ever overwriting them.
        manifest = json.loads((ext_dir / f"{view}_manifest.json").read_text(encoding="utf-8"))
        pal = np.array(manifest["palette_rgb"], dtype=np.uint8)

        ay = coords[valid, 0]
        ax = coords[valid, 1]
        covered_f0 = np.zeros((atlas_h, atlas_w), dtype=bool)
        covered_f0[ay, ax] = True
        uncov = opaque_atlas & ~covered_f0

        # Scatter exact V4 3D-guided Frame-0 pixels onto (ay, ax) first.
        atlas_albedo[ay, ax] = asm_albedo[valid]
        atlas_nrm_ao[ay, ax] = asm_nrm_ao[valid]

    uncov_used = not (v5_alb_p.is_file() and v5_nrm_p.is_file() and v5_ao_p.is_file() and v5_mat_p.is_file())
    if uncov_used and np.any(uncov):
        deshaded_rgb, mat_lut, shadow_lut = build_palette_luts(pal, cfg)
        atlas_mat = np.zeros((atlas_h, atlas_w), dtype=np.uint8)
        atlas_mat[opaque_atlas] = mat_lut[atlas_idx[opaque_atlas]]
        shadow_2d = np.zeros((atlas_h, atlas_w), dtype=np.float32)
        shadow_2d[opaque_atlas] = shadow_lut[atlas_idx[opaque_atlas]]

        atlas_albedo[uncov, :3] = deshaded_rgb[atlas_idx[uncov]]
        atlas_albedo[uncov, 3] = 255

        # Decode Frame-0 normals & AO for seamless inpainting into occluded parts of partially-covered cells.
        f0_nx = (atlas_nrm_ao[..., 0].astype(np.float32) / 255.0) * 2.0 - 1.0
        f0_ny = (atlas_nrm_ao[..., 1].astype(np.float32) / 255.0) * 2.0 - 1.0
        f0_nz = np.sqrt(np.clip(1.0 - f0_nx * f0_nx - f0_ny * f0_ny, 0.0, 1.0))
        f0_ao = atlas_nrm_ao[..., 2].astype(np.float32) / 255.0

        interior_mask = opaque_atlas & (atlas_mat != 6)
        l_vec = np.array(l_cal, dtype=np.float32)

        nrm_uncov = np.zeros((atlas_h, atlas_w, 3), dtype=np.float32)
        nrm_uncov[..., 2] = 1.0
        ao_uncov = np.ones((atlas_h, atlas_w), dtype=np.float32)

        # Process each atlas island independently to avoid bleeding across cells:
        #   1. Partially-covered cell (has Frame-0 pixels + occluded pixels): extrapolate
        #      the cell's own 3D-guided normals/AO into the occluded hole -> zero cutout seams.
        #   2. Tiny rectangular overlay patch (area <= 140 px and fill_ratio >= 0.78, e.g.
        #      blinking eyelid/mouth patch): flat front-facing normals to blend into the face.
        #   3. All other uncovered animation cells (e.g. Cofagrigus closed, Sandile walk/body
        #      cells, alternate limbs/heads): per-component normalized 3D ellipsoidal dome
        #      + palette shadow bias so they get full dynamic Day/Sunset/Night cel-shading.
        comp_map, n_comp = label(opaque_atlas)
        for cid in range(1, n_comp + 1):
            cmask = comp_map == cid
            c_uncov = cmask & uncov
            if not np.any(c_uncov):
                continue
            ys, xs = np.where(cmask)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            sub_cm = cmask[y0:y1, x0:x1]
            sub_u = c_uncov[y0:y1, x0:x1]
            c_cov = cmask & covered_f0
            if np.any(c_cov):
                sub_cov = c_cov[y0:y1, x0:x1]
                _, (ny_i, nx_i) = distance_transform_edt(~sub_cov, return_indices=True)
                sx = f0_nx[y0:y1, x0:x1][ny_i, nx_i]
                sy = f0_ny[y0:y1, x0:x1][ny_i, nx_i]
                sz = f0_nz[y0:y1, x0:x1][ny_i, nx_i]
                sao = f0_ao[y0:y1, x0:x1][ny_i, nx_i]
                w_m = sub_cm.astype(np.float32)
                w_blur = np.maximum(gaussian_filter(w_m, sigma=1.5, mode="constant", cval=0.0), 1e-6)
                sx = gaussian_filter(sx * w_m, sigma=1.5, mode="constant", cval=0.0) / w_blur
                sy = gaussian_filter(sy * w_m, sigma=1.5, mode="constant", cval=0.0) / w_blur
                sz = gaussian_filter(sz * w_m, sigma=1.5, mode="constant", cval=0.0) / w_blur
                sao = gaussian_filter(sao * w_m, sigma=1.5, mode="constant", cval=0.0) / w_blur
                slen = np.sqrt(sx * sx + sy * sy + sz * sz)
                sx = np.where(slen > 1e-6, sx / np.maximum(slen, 1e-6), 0.0)
                sy = np.where(slen > 1e-6, sy / np.maximum(slen, 1e-6), 0.0)
                sz = np.where(slen > 1e-6, sz / np.maximum(slen, 1e-6), 1.0)
                nrm_uncov[y0:y1, x0:x1, 0][sub_u] = sx[sub_u]
                nrm_uncov[y0:y1, x0:x1, 1][sub_u] = sy[sub_u]
                nrm_uncov[y0:y1, x0:x1, 2][sub_u] = sz[sub_u]
                ao_uncov[y0:y1, x0:x1][sub_u] = np.clip(sao[sub_u], 0.45, 1.0)
            else:
                area = int(sub_cm.sum())
                bbox_area = max((y1 - y0) * (x1 - x0), 1)
                fill_ratio = float(area) / float(bbox_area)
                if area <= 140 and fill_ratio >= 0.78:
                    # Solid rectangular overlay patch (blink eyelid, mouth patch).
                    nrm_uncov[y0:y1, x0:x1, 0][sub_u] = 0.0
                    nrm_uncov[y0:y1, x0:x1, 1][sub_u] = 0.0
                    nrm_uncov[y0:y1, x0:x1, 2][sub_u] = 1.0
                    ao_uncov[y0:y1, x0:x1][sub_u] = 1.0
                else:
                    # Full normalized ellipsoidal 3D dome across the whole cell.
                    sub_int = interior_mask[y0:y1, x0:x1] & sub_cm
                    if not np.any(sub_int):
                        sub_int = sub_cm
                    # Pad by 2px so borders drop cleanly to 0 for Sobel gradient.
                    pad_int = np.pad(sub_int, 2, mode="constant", constant_values=False)
                    d_sub = distance_transform_edt(pad_int).astype(np.float32)
                    d_max = max(float(d_sub.max()), 3.0)
                    u_sub = np.clip(d_sub / d_max, 0.0, 1.0)
                    dome_h = np.sqrt(np.clip(1.0 - (1.0 - u_sub) ** 2, 0.0, 1.0)) * pad_int.astype(np.float32)
                    sigma = max(1.0, min(2.2, d_max * 0.18))
                    h_sm = gaussian_filter(dome_h, sigma=sigma, mode="constant", cval=0.0)
                    gx = (sobel(h_sm, axis=1) / 8.0)[2:-2, 2:-2]
                    gy = (sobel(h_sm, axis=0) / 8.0)[2:-2, 2:-2]
                    u_in = u_sub[2:-2, 2:-2]
                    sub_sh = shadow_2d[y0:y1, x0:x1]
                    nx_c = -gx * 2.2 + 0.45 * sub_sh * l_vec[0]
                    ny_c = gy * 2.2 + 0.45 * sub_sh * l_vec[1]
                    nz_c = 0.48 + 0.28 * u_in + 0.15 * sub_sh * l_vec[2]
                    nlen = np.sqrt(nx_c * nx_c + ny_c * ny_c + nz_c * nz_c)
                    nx_c = np.where(nlen > 1e-6, nx_c / np.maximum(nlen, 1e-6), 0.0)
                    ny_c = np.where(nlen > 1e-6, ny_c / np.maximum(nlen, 1e-6), 0.0)
                    nz_c = np.maximum(np.where(nlen > 1e-6, nz_c / np.maximum(nlen, 1e-6), 1.0), 0.25)
                    nlen2 = np.sqrt(nx_c * nx_c + ny_c * ny_c + nz_c * nz_c)
                    nrm_uncov[y0:y1, x0:x1, 0][sub_u] = (nx_c / np.maximum(nlen2, 1e-6))[sub_u]
                    nrm_uncov[y0:y1, x0:x1, 1][sub_u] = (ny_c / np.maximum(nlen2, 1e-6))[sub_u]
                    nrm_uncov[y0:y1, x0:x1, 2][sub_u] = (nz_c / np.maximum(nlen2, 1e-6))[sub_u]
                    ao_c = np.clip(0.58 + 0.42 * u_in + 0.18 * sub_sh, 0.38, 1.0)
                    ao_uncov[y0:y1, x0:x1][sub_u] = ao_c[sub_u]

        flat_mask = (atlas_mat == 6) | (atlas_mat == 4) | (atlas_mat == 5)
        nrm_uncov[flat_mask] = (0.0, 0.0, 1.0)
        ao_uncov[flat_mask] = 1.0

        uncov_nrm_ao = pack_nrm_ao(nrm_uncov, ao_uncov, atlas_mat, uncov)
        atlas_nrm_ao[uncov] = uncov_nrm_ao[uncov]

    alpha_hash = fnv1a_64_alpha(opaque_atlas)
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
            p = export_species_view(sp, monsno, view, args.out, suffix=suffix, cfg=c)
            if p is not None:
                count += 1
    print(f"Exported {count} .esr packs -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
