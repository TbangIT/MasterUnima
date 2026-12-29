#!/usr/bin/env python3
"""Workstream A: Gen 5 (Pokemon Black/White) MCSS Sprite & Assembly Extractor.

Decodes raw 256x128 linear 4bpp MCSS texture atlases and assembles exact frame-0
idle battle sprites from NARC a/0/0/4 (NCGR + NCLR + NCER + NANR + NMCR),
recording exact per-pixel (atlas_y, atlas_x) back-projection coordinates and
MCSS part IDs, and cross-checking against the 96x96 static OAM-tiled NCGR.
"""

from __future__ import annotations

import argparse
import colorsys
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_NARC_PATHS = (
    Path("/home/tbang/poketest/eidos_data/data/a/0/0/4"),
    Path.home() / ".local/share/eidos/extract-IRBO/data/a/0/0/4",
)
DEFAULT_OUT_DIR = Path("/home/tbang/poketest/sprite_remaster/out/extracted")

TARGET_SPECIES: dict[str, int] = {
    "samurott": 503,
    "charizard": 6,
    "serperior": 497,
}

OAM_DIMS: dict[tuple[int, int], tuple[int, int]] = {
    (0, 0): (8, 8),
    (0, 1): (16, 16),
    (0, 2): (32, 32),
    (0, 3): (64, 64),
    (1, 0): (16, 8),
    (1, 1): (32, 8),
    (1, 2): (32, 16),
    (1, 3): (64, 32),
    (2, 0): (8, 16),
    (2, 1): (8, 32),
    (2, 2): (16, 32),
    (2, 3): (32, 64),
}


def read_narc(path: Path) -> list[bytes]:
    """Read all member blobs from a Nitro NARC archive."""
    data = path.read_bytes()
    if data[:4] != b"NARC":
        raise ValueError(f"Not a NARC archive: {path}")
    pos = 16
    if data[pos : pos + 4] != b"BTAF":
        raise ValueError("Missing FATB/BTAF section")
    fatb_size = struct.unpack_from("<I", data, pos + 4)[0]
    nfiles = struct.unpack_from("<I", data, pos + 8)[0]
    entries = [
        struct.unpack_from("<II", data, pos + 12 + i * 8) for i in range(nfiles)
    ]
    pos += fatb_size
    if data[pos : pos + 4] != b"BTNF":
        raise ValueError("Missing FNTB/BTNF section")
    pos += struct.unpack_from("<I", data, pos + 4)[0]
    if data[pos : pos + 4] != b"GMIF":
        raise ValueError("Missing FIMG/GMIF section")
    gmif_data = pos + 8
    return [data[gmif_data + s : gmif_data + e] for s, e in entries]


def decompress_lz(buf: bytes) -> bytes:
    """Decompress Nintendo DS LZ10 (0x10) or LZ11 (0x11) streams; pass through raw."""
    if not buf:
        return b""
    tag = buf[0]
    if tag == 0x10:
        out_len = buf[1] | (buf[2] << 8) | (buf[3] << 16)
        out = bytearray()
        i = 4
        while len(out) < out_len and i < len(buf):
            flags = buf[i]
            i += 1
            for bit in range(7, -1, -1):
                if len(out) >= out_len:
                    break
                if flags & (1 << bit):
                    b1, b2 = buf[i], buf[i + 1]
                    i += 2
                    length = ((b1 >> 4) & 0xF) + 3
                    disp = (((b1 & 0xF) << 8) | b2) + 1
                    for _ in range(length):
                        out.append(out[-disp])
                else:
                    out.append(buf[i])
                    i += 1
        return bytes(out)
    if tag == 0x11:
        out_len = buf[1] | (buf[2] << 8) | (buf[3] << 16)
        i = 4
        if out_len == 0:
            out_len = struct.unpack_from("<I", buf, 4)[0]
            i = 8
        out = bytearray()
        while len(out) < out_len and i < len(buf):
            flags = buf[i]
            i += 1
            for bit in range(7, -1, -1):
                if len(out) >= out_len:
                    break
                if flags & (1 << bit):
                    b1 = buf[i]
                    i += 1
                    top = b1 >> 4
                    if top == 0:
                        b2, b3 = buf[i], buf[i + 1]
                        i += 2
                        length = (((b1 & 0xF) << 4) | (b2 >> 4)) + 0x11
                        disp = (((b2 & 0xF) << 8) | b3) + 1
                    elif top == 1:
                        b2, b3, b4 = buf[i], buf[i + 1], buf[i + 2]
                        i += 3
                        length = (
                            ((b1 & 0xF) << 12) | (b2 << 4) | (b3 >> 4)
                        ) + 0x111
                        disp = (((b3 & 0xF) << 8) | b4) + 1
                    else:
                        b2 = buf[i]
                        i += 1
                        length = top + 1
                        disp = (((b1 & 0xF) << 8) | b2) + 1
                    for _ in range(length):
                        out.append(out[-disp])
                else:
                    out.append(buf[i])
                    i += 1
        return bytes(out)
    return buf


def decode_nclr(buf: bytes) -> list[list[int]]:
    """Decode a 16-color BGR555 Nitro NCLR palette into [[r, g, b], ...]."""
    if buf[:4] != b"RLCN" or buf[16:20] != b"TTLP":
        raise ValueError("Invalid NCLR header")
    _fmt, _ext, _size, ofs = struct.unpack_from("<IIII", buf, 24)
    raw = buf[24 + ofs : 24 + ofs + 32]
    palette: list[list[int]] = []
    for i in range(16):
        bgr555 = struct.unpack_from("<H", raw, i * 2)[0]
        r = ((bgr555 >> 0) & 31) * 255 // 31
        g = ((bgr555 >> 5) & 31) * 255 // 31
        b = ((bgr555 >> 10) & 31) * 255 // 31
        palette.append([r, g, b])
    return palette


def decode_ncgr_linear(buf: bytes) -> np.ndarray:
    """Decode a linear (bitmap) 4bpp NCGR (256x128 MCSS atlas) to uint8[H, W]."""
    if buf[:4] != b"RGCN" or buf[16:20] != b"RAHC":
        raise ValueError("Invalid NCGR header")
    ny, nx, _fmt, _mx, _my, char_fmt, data_size, data_ofs = struct.unpack_from(
        "<HHIHHIII", buf, 24
    )
    if char_fmt != 1:
        raise ValueError(f"Expected linear NCGR (char_fmt=1), got {char_fmt}")
    raw = buf[24 + data_ofs : 24 + data_ofs + data_size]
    arr = np.frombuffer(raw, dtype=np.uint8)
    nib = np.empty(len(arr) * 2, dtype=np.uint8)
    nib[0::2] = arr & 0xF
    nib[1::2] = (arr >> 4) & 0xF
    return nib.reshape(ny * 8, nx * 8)


def decode_ncgr_static_96(buf: bytes) -> np.ndarray:
    """Decode a Gen 5 96x96 1D OAM-tiled 4bpp static NCGR to uint8[96, 96]."""
    if buf[:4] != b"RGCN" or buf[16:20] != b"RAHC":
        raise ValueError("Invalid static NCGR header")
    ny, nx, _fmt, _mx, _my, _cf, data_size, data_ofs = struct.unpack_from(
        "<HHIHHIII", buf, 24
    )
    if (nx * 8, ny * 8) != (96, 96):
        raise ValueError(f"Expected 96x96 static NCGR, got {nx*8}x{ny*8}")
    raw = buf[24 + data_ofs : 24 + data_ofs + data_size]
    arr = np.frombuffer(raw, dtype=np.uint8)
    nib = np.empty(len(arr) * 2, dtype=np.uint8)
    nib[0::2] = arr & 0xF
    nib[1::2] = (arr >> 4) & 0xF
    tiles = nib.reshape(144, 8, 8)
    img = np.zeros((96, 96), dtype=np.uint8)

    def place(t0: int, x0: int, y0: int, tw: int, th: int) -> None:
        block = (
            tiles[t0 : t0 + tw * th]
            .reshape(th, tw, 8, 8)
            .transpose(0, 2, 1, 3)
            .reshape(th * 8, tw * 8)
        )
        img[y0 : y0 + th * 8, x0 : x0 + tw * 8] = block

    place(0, 0, 0, 8, 8)
    place(64, 64, 0, 4, 8)
    place(96, 0, 64, 8, 4)
    place(128, 64, 64, 4, 4)
    return img


def parse_ncer(buf: bytes) -> list[list[dict[str, int]]]:
    """Parse NCER cell bank into per-cell OAM lists."""
    if buf[:4] != b"RECN" or buf[16:20] != b"KBEC":
        raise ValueError("Invalid NCER header")
    cebk = 24
    n_cells, bank_attr, cell_ofs, _map_mode = struct.unpack_from("<HHII", buf, cebk)
    cell_stride = 16 if (bank_attr & 1) else 8
    oam_base = cebk + cell_ofs + n_cells * cell_stride
    cells: list[list[dict[str, int]]] = []
    for c in range(n_cells):
        n_oams, _ro_attr, oam_ofs = struct.unpack_from(
            "<HHI", buf, cebk + cell_ofs + c * cell_stride
        )
        oams: list[dict[str, int]] = []
        for o in range(n_oams):
            a0, a1, a2 = struct.unpack_from("<HHH", buf, oam_base + oam_ofs + o * 6)
            y = a0 & 0xFF
            if y >= 128:
                y -= 256
            x = a1 & 0x1FF
            if x >= 256:
                x -= 512
            rs = (a0 >> 8) & 1
            dbl = (a0 >> 9) & 1
            shape = (a0 >> 14) & 3
            size = (a1 >> 14) & 3
            w, h = OAM_DIMS[(shape, size)]
            if rs and dbl:
                x += w // 2
                y += h // 2
            hflip = 0 if rs else ((a1 >> 12) & 1)
            vflip = 0 if rs else ((a1 >> 13) & 1)
            tile = a2 & 0x3FF
            oams.append(
                {
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "tx": (tile % 32) * 8,
                    "ty": (tile // 32) * 8,
                    "hflip": hflip,
                    "vflip": vflip,
                }
            )
        cells.append(oams)
    return cells


def parse_nanr_frame0(buf: bytes) -> list[dict[str, Any]]:
    """Parse frame-0 transform and cell index for each NANR cell animation."""
    if buf[:4] != b"RNAN" or buf[16:20] != b"KNBA":
        raise ValueError("Invalid NANR header")
    abnk = 24
    n_anms, _n_frames, anm_ofs, frame_ofs, data_ofs = struct.unpack_from(
        "<HHIII", buf, abnk
    )
    anms: list[dict[str, Any]] = []
    for a in range(n_anms):
        _nf, _sf, dt, _at, _pm, fo = struct.unpack_from(
            "<HHHHII", buf, abnk + anm_ofs + a * 16
        )
        d_ofs, _dur = struct.unpack_from("<IH", buf, abnk + frame_ofs + fo)
        if dt == 0:
            idx = struct.unpack_from("<H", buf, abnk + data_ofs + d_ofs)[0]
            anms.append({"cell": idx, "rot": 0.0, "sx": 1.0, "sy": 1.0, "px": 0, "py": 0})
        elif dt == 1:
            idx, rot, sx, sy = struct.unpack_from("<HHii", buf, abnk + data_ofs + d_ofs)
            px, py = struct.unpack_from("<hh", buf, abnk + data_ofs + d_ofs + 12)
            anms.append(
                {
                    "cell": idx,
                    "rot": rot * (2.0 * math.pi / 65536.0),
                    "sx": sx / 4096.0,
                    "sy": sy / 4096.0,
                    "px": px,
                    "py": py,
                }
            )
        elif dt == 2:
            idx, _pad, px, py = struct.unpack_from(
                "<HHhh", buf, abnk + data_ofs + d_ofs
            )
            anms.append({"cell": idx, "rot": 0.0, "sx": 1.0, "sy": 1.0, "px": px, "py": py})
        else:
            raise ValueError(f"Unsupported NANR dataType {dt}")
    return anms


def parse_nmcr_mc0(buf: bytes) -> list[dict[str, int]]:
    """Parse node list for multi-cell 0 (idle pose) from NMCR."""
    if buf[:4] != b"RCMN" or buf[16:20] != b"KBCM":
        raise ValueError("Invalid NMCR header")
    mcbk = 24
    _n_mc, _n_nodes, mc_ofs, node_ofs = struct.unpack_from("<HHII", buf, mcbk)
    cnt, _unk, n_idx = struct.unpack_from("<HHI", buf, mcbk + mc_ofs)
    nodes: list[dict[str, int]] = []
    for i in range(cnt):
        anm_idx, nx, ny, flag = struct.unpack_from(
            "<HhhH", buf, mcbk + node_ofs + n_idx + i * 8
        )
        nodes.append({"anm_idx": anm_idx, "x": nx, "y": ny, "flag": flag})
    return nodes


def parse_ncec(buf: bytes) -> dict[str, Any]:
    """Parse MCSS NCEC cell table (body + mepachi eye quads) matching aletheia mcss.c."""
    if len(buf) < 12:
        raise ValueError("Invalid NCEC buffer")
    cnt, size_x, size_y, ofs_x, ofs_y = struct.unpack_from("<IHHhh", buf, 0)
    cells: list[dict[str, dict[str, Any]]] = []
    for c in range(cnt):
        v = struct.unpack_from("<12i", buf, 12 + c * 48)
        cells.append(
            {
                "body": {
                    "x": v[0] / 256.0,
                    "y": v[1] / 256.0,
                    "w": v[2] >> 12,
                    "h": v[3] >> 12,
                    "s": v[4] >> 12,
                    "t": v[5] >> 12,
                },
                "eye": {
                    "x": v[6] / 256.0,
                    "y": v[7] / 256.0,
                    "w": v[8] >> 12,
                    "h": v[9] >> 12,
                    "s": v[10] >> 12,
                    "t": v[11] >> 12,
                },
            }
        )
    return {
        "count": int(cnt),
        "size_x": int(size_x),
        "size_y": int(size_y),
        "ofs_x": int(ofs_x),
        "ofs_y": int(ofs_y),
        "cells": cells,
    }


def parse_nanr_all(buf: bytes) -> list[dict[str, Any]]:
    """Parse ALL cell animations and keyframes from NANR."""
    if buf[:4] != b"RNAN" or buf[16:20] != b"KNBA":
        raise ValueError("Invalid NANR header")
    abnk = 24
    n_anms, _n_frames, anm_ofs, frame_ofs, data_ofs = struct.unpack_from(
        "<HHIII", buf, abnk
    )
    out: list[dict[str, Any]] = []
    for a in range(n_anms):
        nf, loop_start, dt, _at, play_mode, fo = struct.unpack_from(
            "<HHHHII", buf, abnk + anm_ofs + a * 16
        )
        frames: list[dict[str, Any]] = []
        total_dur = 0
        for f in range(nf):
            d_ofs, dur = struct.unpack_from("<IH", buf, abnk + frame_ofs + fo + f * 8)
            total_dur += int(dur)
            if dt == 0:
                idx = struct.unpack_from("<H", buf, abnk + data_ofs + d_ofs)[0]
                frames.append(
                    {
                        "cell": int(idx),
                        "dur": int(dur),
                        "rot": 0.0,
                        "sx": 1.0,
                        "sy": 1.0,
                        "px": 0,
                        "py": 0,
                    }
                )
            elif dt == 1:
                idx, rot, sx, sy = struct.unpack_from(
                    "<HHii", buf, abnk + data_ofs + d_ofs
                )
                px, py = struct.unpack_from("<hh", buf, abnk + data_ofs + d_ofs + 12)
                frames.append(
                    {
                        "cell": int(idx),
                        "dur": int(dur),
                        "rot": round(rot * (2.0 * math.pi / 65536.0), 6),
                        "sx": round(sx / 4096.0, 6),
                        "sy": round(sy / 4096.0, 6),
                        "px": int(px),
                        "py": int(py),
                    }
                )
            elif dt == 2:
                idx, _pad, px, py = struct.unpack_from(
                    "<HHhh", buf, abnk + data_ofs + d_ofs
                )
                frames.append(
                    {
                        "cell": int(idx),
                        "dur": int(dur),
                        "rot": 0.0,
                        "sx": 1.0,
                        "sy": 1.0,
                        "px": int(px),
                        "py": int(py),
                    }
                )
            else:
                raise ValueError(f"Unsupported NANR dataType {dt}")
        out.append(
            {
                "loop_start": int(loop_start),
                "play_mode": int(play_mode),
                "data_type": int(dt),
                "total_dur": int(total_dur),
                "frames": frames,
            }
        )
    return out


def parse_nmcr_all(buf: bytes) -> list[list[dict[str, int]]]:
    """Parse ALL multi-cells (0..n_mc-1) from NMCR (ordered front-to-back)."""
    if buf[:4] != b"RCMN" or buf[16:20] != b"KBCM":
        raise ValueError("Invalid NMCR header")
    mcbk = 24
    n_mc, _n_nodes, mc_ofs, node_ofs = struct.unpack_from("<HHII", buf, mcbk)
    mcs: list[list[dict[str, int]]] = []
    for m in range(n_mc):
        cnt, _unk, n_idx = struct.unpack_from("<HHI", buf, mcbk + mc_ofs + m * 8)
        nodes: list[dict[str, int]] = []
        for i in range(cnt):
            anm_idx, nx, ny, flag = struct.unpack_from(
                "<HhhH", buf, mcbk + node_ofs + n_idx + i * 8
            )
            nodes.append(
                {
                    "anm_idx": int(anm_idx),
                    "x": int(nx),
                    "y": int(ny),
                    "flag": int(flag),
                }
            )
        mcs.append(nodes)
    return mcs


def parse_nmar(buf: bytes) -> list[dict[str, Any]]:
    """Parse multi-cell animation sequences from NMAR (RAMN/ABNK)."""
    if not buf or buf[:4] != b"RAMN":
        return []
    abnk = 24
    n_anms, _n_frames, anm_ofs, frame_ofs, data_ofs = struct.unpack_from(
        "<HHIII", buf, abnk
    )
    seqs: list[dict[str, Any]] = []
    for a in range(n_anms):
        nf, loop_start, dt, _at, play_mode, fo = struct.unpack_from(
            "<HHHHII", buf, abnk + anm_ofs + a * 16
        )
        frames: list[dict[str, int]] = []
        total_dur = 0
        for f in range(nf):
            d_ofs, dur = struct.unpack_from("<IH", buf, abnk + frame_ofs + fo + f * 8)
            mc_idx = struct.unpack_from("<H", buf, abnk + data_ofs + d_ofs)[0]
            frames.append({"mc": int(mc_idx), "dur": int(dur)})
            total_dur += int(dur)
        seqs.append(
            {
                "loop_start": int(loop_start),
                "play_mode": int(play_mode),
                "data_type": int(dt),
                "total_dur": int(total_dur),
                "frames": frames,
            }
        )
    return seqs


def index_to_rgba(idx_map: np.ndarray, palette: list[list[int]]) -> np.ndarray:
    """Convert a palette-index array (0 = transparent) to RGBA8 uint8[H, W, 4]."""
    lut = np.zeros((16, 4), dtype=np.uint8)
    for i in range(1, 16):
        lut[i, :3] = palette[i]
        lut[i, 3] = 255
    return lut[idx_map]


def assemble_frame0(
    atlas: np.ndarray,
    cells: list[list[dict[str, int]]],
    anms: list[dict[str, Any]],
    nodes: list[dict[str, int]],
    margin: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Assemble frame-0 idle battle sprite with exact atlas coordinate tracking.

    Returns:
        assembled_idx: uint8[H, W]
        atlas_coords: int16[H, W, 2] storing (atlas_y, atlas_x) or (-1, -1)
        part_id: int16[H, W] storing part id (z_order, 0=backmost) or -1
        parts_meta: list of per-part dicts matching contracts.md
    """
    canvas_size = 256
    cx = cy = canvas_size // 2
    idx_canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    coords_canvas = np.full((canvas_size, canvas_size, 2), -1, dtype=np.int16)
    part_canvas = np.full((canvas_size, canvas_size), -1, dtype=np.int16)

    # Nodes in NMCR are front-to-back (index 0 is topmost). Draw back-to-front so
    # z_order 0 = backmost and higher z_order overwrites lower z_order.
    raw_part_records: list[dict[str, Any]] = []
    n_nodes = len(nodes)
    for z_order, node_i in enumerate(range(n_nodes - 1, -1, -1)):
        node = nodes[node_i]
        anm = anms[node["anm_idx"]]
        c_idx = anm["cell"]
        rot = anm["rot"]
        sx, sy = anm["sx"], anm["sy"]
        base_x = cx + node["x"] + anm["px"]
        base_y = cy + node["y"] + anm["py"]

        has_affine = (
            abs(rot) > 1e-6 or abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4
        )
        oams = cells[c_idx]
        for oam in reversed(oams):
            ox, oy = oam["x"], oam["y"]
            w, h = oam["w"], oam["h"]
            tx, ty = oam["tx"], oam["ty"]
            hf, vf = oam["hflip"], oam["vflip"]

            ys_local = np.arange(h, dtype=np.int16)
            xs_local = np.arange(w, dtype=np.int16)
            ay_src = ty + (ys_local[::-1] if vf else ys_local)
            ax_src = tx + (xs_local[::-1] if hf else xs_local)
            ay_grid, ax_grid = np.meshgrid(ay_src, ax_src, indexing="ij")
            atlas_h, atlas_w = atlas.shape
            in_atlas = (
                (ay_grid >= 0)
                & (ay_grid < atlas_h)
                & (ax_grid >= 0)
                & (ax_grid < atlas_w)
            )
            patch = np.zeros_like(ay_grid, dtype=np.uint8)
            patch[in_atlas] = atlas[ay_grid[in_atlas], ax_grid[in_atlas]]

            if not has_affine:
                dx = base_x + ox
                dy = base_y + oy
                mask = patch != 0
                if not np.any(mask):
                    continue
                idx_canvas[dy : dy + h, dx : dx + w][mask] = patch[mask]
                coords_canvas[dy : dy + h, dx : dx + w, 0][mask] = ay_grid[mask]
                coords_canvas[dy : dy + h, dx : dx + w, 1][mask] = ax_grid[mask]
                part_canvas[dy : dy + h, dx : dx + w][mask] = z_order
            else:
                cos_r, sin_r = math.cos(rot), math.sin(rot)
                # Compute transformed bounding box around cell pivot (base_x, base_y)
                corners = [
                    (ox, oy),
                    (ox + w, oy),
                    (ox, oy + h),
                    (ox + w, oy + h),
                ]
                tc = [
                    (
                        (u * sx) * cos_r - (v * sy) * sin_r,
                        (u * sx) * sin_r + (v * sy) * cos_r,
                    )
                    for u, v in corners
                ]
                x0 = max(0, int(math.floor(base_x + min(p[0] for p in tc))) - 1)
                x1 = min(canvas_size, int(math.ceil(base_x + max(p[0] for p in tc))) + 1)
                y0 = max(0, int(math.floor(base_y + min(p[1] for p in tc))) - 1)
                y1 = min(canvas_size, int(math.ceil(base_y + max(p[1] for p in tc))) + 1)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                rx = xx - base_x
                ry = yy - base_y
                # Inverse transform
                u = (rx * cos_r + ry * sin_r) / sx - ox
                v = (-rx * sin_r + ry * cos_r) / sy - oy
                ui = np.floor(u + 0.5).astype(np.int32)
                vi = np.floor(v + 0.5).astype(np.int32)
                in_b = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
                if not np.any(in_b):
                    continue
                p_vals = np.zeros_like(ui, dtype=np.uint8)
                p_vals[in_b] = patch[vi[in_b], ui[in_b]]
                mask = in_b & (p_vals != 0)
                if not np.any(mask):
                    continue
                idx_canvas[y0:y1, x0:x1][mask] = p_vals[mask]
                coords_canvas[y0:y1, x0:x1, 0][mask] = ay_grid[vi[mask], ui[mask]]
                coords_canvas[y0:y1, x0:x1, 1][mask] = ax_grid[vi[mask], ui[mask]]
                part_canvas[y0:y1, x0:x1][mask] = z_order

        raw_part_records.append(
            {"z_order": z_order, "node_index": node_i, "cell_index": c_idx}
        )

    ys, xs = np.where(idx_canvas != 0)
    if len(ys) == 0:
        raise RuntimeError("Assembled sprite is completely empty")
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(canvas_size, int(ys.max()) + 1 + margin)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(canvas_size, int(xs.max()) + 1 + margin)

    assembled_idx = idx_canvas[y0:y1, x0:x1].copy()
    atlas_coords = coords_canvas[y0:y1, x0:x1].copy()
    part_id = part_canvas[y0:y1, x0:x1].copy()

    # Build final per-part metadata (based on visible pixels in assembled sprite)
    parts_meta: list[dict[str, Any]] = []
    for rec in raw_part_records:
        z = rec["z_order"]
        pmask = part_id == z
        px_count = int(np.sum(pmask))
        if px_count == 0:
            continue
        pys, pxs = np.where(pmask)
        ays = atlas_coords[pmask, 0]
        axs = atlas_coords[pmask, 1]
        parts_meta.append(
            {
                "id": z,
                "z_order": z,
                "atlas_bbox": [
                    int(axs.min()),
                    int(ays.min()),
                    int(axs.max()) + 1,
                    int(ays.max()) + 1,
                ],
                "assembled_bbox": [
                    int(pxs.min()),
                    int(pys.min()),
                    int(pxs.max()) + 1,
                    int(pys.max()) + 1,
                ],
                "pixel_count": px_count,
            }
        )

    return assembled_idx, atlas_coords, part_id, parts_meta


def make_parts_visualization(part_id: np.ndarray) -> np.ndarray:
    """Create an RGBA8 color-coded visualization of assembled parts by z-order."""
    h, w = part_id.shape
    vis = np.zeros((h, w, 4), dtype=np.uint8)
    unique_ids = [int(pid) for pid in np.unique(part_id) if pid >= 0]
    n = max(1, len(unique_ids))
    for i, pid in enumerate(unique_ids):
        hue = (i * 0.61803398875) % 1.0  # golden-ratio hue spacing
        sat = 0.80
        val = 0.65 + 0.35 * (i / max(1, n - 1))  # brighter = higher z-order
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        mask = part_id == pid
        vis[mask, 0] = int(round(r * 255))
        vis[mask, 1] = int(round(g * 255))
        vis[mask, 2] = int(round(b * 255))
        vis[mask, 3] = 255
    return vis


def compare_with_static(
    assembled_idx: np.ndarray, static_96: np.ndarray
) -> dict[str, Any]:
    """Align assembled sprite to 96x96 static NCGR and compute IoU & exact pixel match."""
    ys_s, xs_s = np.where(static_96 != 0)
    ys_a, xs_a = np.where(assembled_idx != 0)
    ah, aw = assembled_idx.shape

    # Embed assembled_idx into a padded canvas so 96x96 crops never go out of bounds
    pad = 96
    padded = np.zeros((ah + 2 * pad, aw + 2 * pad), dtype=np.uint8)
    padded[pad : pad + ah, pad : pad + aw] = assembled_idx

    dy0 = int(ys_a.min()) + pad - int(ys_s.min())
    dx0 = int(xs_a.min()) + pad - int(xs_s.min())
    m_s = static_96 != 0
    s_count = int(np.sum(m_s))

    best_iou = 0.0
    best_exact = 0.0
    best_shift = (0, 0)
    for ddy in range(-8, 9):
        for ddx in range(-8, 9):
            sy, sx = dy0 + ddy, dx0 + ddx
            crop = padded[sy : sy + 96, sx : sx + 96]
            m_a = crop != 0
            inter = int(np.sum(m_s & m_a))
            union = int(np.sum(m_s | m_a))
            iou = inter / union if union else 0.0
            if iou > best_iou:
                best_iou = iou
                best_exact = float(np.sum((static_96 == crop) & m_s)) / max(1, s_count)
                best_shift = (sx - pad, sy - pad)

    return {
        "static_iou": round(best_iou, 6),
        "static_exact_match": round(best_exact, 6),
        "best_shift_xy": [best_shift[0], best_shift[1]],
    }


def extract_species_view(
    narc_files: list[bytes],
    species: str,
    monsno: int,
    view: str,
    out_dir: Path,
    female: bool = False,
) -> dict[str, Any]:
    """Extract all Workstream A contract outputs for one species and view."""
    base = monsno * 20
    off = 0 if view == "front" else 9
    static_slot = base + off + (1 if female and len(narc_files[base + off + 1]) > 0 else 0)
    atlas_slot = base + off + (3 if female and len(narc_files[base + off + 3]) > 0 else 2)

    static_96 = decode_ncgr_static_96(decompress_lz(narc_files[static_slot]))
    atlas_idx = decode_ncgr_linear(decompress_lz(narc_files[atlas_slot]))
    ncer = decompress_lz(narc_files[base + off + 4])
    nanr = decompress_lz(narc_files[base + off + 5])
    nmcr = decompress_lz(narc_files[base + off + 6])
    nmar = decompress_lz(narc_files[base + off + 7])
    raw_ncec = narc_files[base + off + 8]
    # Uncompressed NCEC with count==16 (0x10) or count==17 (0x11) collides with LZ10/LZ11 magic byte
    is_raw_ncec = (
        len(raw_ncec) >= 16
        and struct.unpack_from("<I", raw_ncec, 0)[0] * 48 + 16 == len(raw_ncec)
    )
    ncec = raw_ncec if is_raw_ncec else decompress_lz(raw_ncec)
    palette = decode_nclr(decompress_lz(narc_files[base + 18]))

    cells = parse_ncer(ncer)
    anms = parse_nanr_frame0(nanr)
    nodes = parse_nmcr_mc0(nmcr)
    mcss_anim = {
        "species": species,
        "monsno": int(monsno),
        "view": view,
        "palette_rgb": palette,
        "ncec": parse_ncec(ncec) if ncec else None,
        "nanr": parse_nanr_all(nanr),
        "nmcr": parse_nmcr_all(nmcr),
        "nmar": parse_nmar(nmar),
    }

    assembled_idx, atlas_coords, part_id, parts_meta = assemble_frame0(
        atlas_idx, cells, anms, nodes, margin=8
    )
    validation = compare_with_static(assembled_idx, static_96)

    # Verify atlas_coords back-projection matches assembled_idx 100%
    opaque = assembled_idx != 0
    reproj = atlas_idx[atlas_coords[opaque, 0], atlas_coords[opaque, 1]]
    if not np.array_equal(reproj, assembled_idx[opaque]):
        raise RuntimeError(f"Back-projection mismatch for {species}/{view}")

    species_dir = out_dir / species
    species_dir.mkdir(parents=True, exist_ok=True)

    atlas_rgba = index_to_rgba(atlas_idx, palette)
    assembled_rgba = index_to_rgba(assembled_idx, palette)
    parts_vis_rgba = make_parts_visualization(part_id)

    Image.fromarray(atlas_rgba, mode="RGBA").save(species_dir / f"{view}_atlas.png")
    np.save(species_dir / f"{view}_atlas_idx.npy", atlas_idx.astype(np.uint8))
    (species_dir / f"{view}_palette.json").write_text(
        json.dumps(palette, indent=2) + "\n", encoding="utf-8"
    )
    Image.fromarray(assembled_rgba, mode="RGBA").save(
        species_dir / f"{view}_assembled.png"
    )
    np.save(species_dir / f"{view}_atlas_coords.npy", atlas_coords.astype(np.int16))
    np.save(species_dir / f"{view}_part_id.npy", part_id.astype(np.int16))
    Image.fromarray(parts_vis_rgba, mode="RGBA").save(
        species_dir / f"{view}_parts_vis.png"
    )

    h, w = assembled_idx.shape
    manifest = {
        "species": species,
        "monsno": monsno,
        "view": view,
        "atlas_size": [int(atlas_idx.shape[1]), int(atlas_idx.shape[0])],
        "assembled_size": [int(w), int(h)],
        "palette_rgb": palette,
        "parts": parts_meta,
        "validation": validation,
    }
    (species_dir / f"{view}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (species_dir / f"{view}_mcss_anim.json").write_text(
        json.dumps(mcss_anim, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    return manifest


def resolve_narc_path(cli_path: str | None) -> Path:
    if cli_path:
        p = Path(cli_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"NARC not found at {p}")
    for candidate in DEFAULT_NARC_PATHS:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find a/0/0/4 NARC in any of: {[str(p) for p in DEFAULT_NARC_PATHS]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract BW MCSS atlases and assembled frame-0 battle sprites."
    )
    parser.add_argument("--narc", type=str, default=None, help="Path to NARC a/0/0/4")
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT_DIR, help="Output directory"
    )
    args = parser.parse_args()

    narc_path = resolve_narc_path(args.narc)
    narc_files = read_narc(narc_path)
    print(f"Loaded NARC {narc_path} ({len(narc_files)} members)")

    for species, monsno in TARGET_SPECIES.items():
        for view in ("front", "back"):
            m = extract_species_view(narc_files, species, monsno, view, args.out)
            v = m["validation"]
            print(
                f"  {species:10s} {view:5s}: assembled={m['assembled_size'][0]}x{m['assembled_size'][1]}, "
                f"parts={len(m['parts']):2d}, static_IoU={v['static_iou']:.4f}, "
                f"exact_match={v['static_exact_match']:.4f}"
            )


if __name__ == "__main__":
    main()
