#!/usr/bin/env python3
"""Atomic zero-token inspection CLI for onboarding a new Pokémon species.

Extracts ONLY the requested species from NARC a/0/0/4, extracts ONLY the base
Collada .DAE from a 3DS X/Y zip (skipping shiny/normal PNGs, FBX, SMD, Mega*),
runs deterministic T-pose / pose-mismatch detection, prints a compact ~25-line
diagnostic table, and renders a single 512x256 `pose_check.png` (2D vs 3D).

Usage:
  python3 inspect_species.py --species serperior --monsno 497 [--zip /path/to/model.zip]
"""

from __future__ import annotations

import argparse
import colorsys
import json
import math
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parent
for sub in ("src", "src/extractor", "src/model3d", "src/lighting"):
    sys.path.insert(0, str(ROOT / sub))

import analyze_3d_models as m3d
import auto_pose as apose
import deshade_and_normal as dn
import extract_bw_sprites as ext
from paths import CONFIGS_DIR, OUT_EXTRACTED, OUT_MODEL3D, RAW_3DS_DIR, resolve_narc
from pose_dae import _node_local_matrix


def extract_base_dae_from_zip(zip_path: Path, species: str) -> Path:
    """Extract ONLY the base-form .DAE from a 3DS X/Y Models Resource archive."""
    dest_root = RAW_3DS_DIR / species
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        daes = [n for n in zf.namelist() if n.lower().endswith(".dae") and not n.endswith("/")]
        if not daes:
            raise FileNotFoundError(f"No .DAE found in {zip_path}")
        # Prefer base form (no 'mega' in filename)
        base_daes = [d for d in daes if "mega" not in Path(d).name.lower()]
        chosen = sorted(base_daes or daes, key=len)[0]
        target = dest_root / chosen
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(zf.read(chosen))
        return target


def find_existing_dae(species: str) -> Path | None:
    sp_dir = RAW_3DS_DIR / species
    if not sp_dir.is_dir():
        return None
    daes = [p for p in sp_dir.rglob("*.DAE")] + [p for p in sp_dir.rglob("*.dae")]
    base = [p for p in daes if "mega" not in p.name.lower()]
    return sorted(base or daes, key=lambda p: len(p.name))[0] if (base or daes) else None


def inspect_dae_geometries_and_joints(dae_path: Path, species: str = "") -> tuple[list[tuple[str, int, bool]], list[str]]:
    tree = ET.parse(dae_path)
    root = tree.getroot()
    ns = {"c": root.tag.split("}")[0].strip("{")}
    prop_tokens = ("_lvine", "_rvine", "vine_", "lsword", "rsword", "weapon", "effect", "beam", "prop", "auraskin")
    geos: list[tuple[str, int, bool]] = []
    for g in root.findall(".//c:library_geometries/c:geometry", ns):
        name = g.attrib.get("name", g.attrib.get("id", "mesh"))
        tris = sum(int(t.attrib.get("count", 0)) for t in g.findall(".//c:triangles", ns))
        tris += sum(int(t.attrib.get("count", 0)) for t in g.findall(".//c:polylist", ns))
        low = name.lower()
        is_main_species = bool(species) and low == species.lower()
        is_prop = (not is_main_species) and any(tok in low for tok in prop_tokens) and "sheathed" not in low
        geos.append((name, tris, is_prop))

    joint_lines: list[str] = []
    key_prefixes = ("Waist", "Spine", "Neck", "Head", "LArm", "RArm", "LShoulder", "RShoulder", "Tail")

    def walk(el: ET.Element, parent_M: np.ndarray) -> None:
        M = parent_M @ _node_local_matrix(el)
        name = el.attrib.get("name", "")
        if el.attrib.get("type") == "JOINT" and any(name.startswith(k) for k in key_prefixes):
            p = M[:3, 3]
            lx, ly, lz = M[:3, 0].round(1), M[:3, 1].round(1), M[:3, 2].round(1)
            joint_lines.append(
                f"  {name:10s} pos=({p[0]:6.1f},{p[1]:6.1f},{p[2]:6.1f}) lX={lx.tolist()} lY={ly.tolist()} lZ={lz.tolist()}"
            )
        for ch in el.findall("c:node", ns):
            walk(ch, M)

    for vs in root.findall(".//c:library_visual_scenes/c:visual_scene", ns):
        for n in vs.findall("c:node", ns):
            walk(n, np.eye(4))
    return geos, joint_lines


def save_pose_check(species: str, front_3d_png: Path, back_3d_png: Path) -> Path:
    """Save one compact 512x256 side-by-side strip: 2D Front | 3D Front | 2D Back | 3D Back."""
    ext_dir = OUT_EXTRACTED / species
    panels = [
        ("2D Front", Image.open(ext_dir / "front_assembled.png").convert("RGBA"), True),
        ("3D Front", Image.open(front_3d_png).convert("RGBA"), False),
        ("2D Back", Image.open(ext_dir / "back_assembled.png").convert("RGBA"), True),
        ("3D Back", Image.open(back_3d_png).convert("RGBA"), False),
    ]
    cw, ch = 128, 256
    canvas = Image.new("RGB", (cw * 4, ch), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    for i, (title, im, nearest) in enumerate(panels):
        bbox = im.getbbox()
        if bbox:
            im = im.crop(bbox)
        scale = min((cw - 12) / max(im.width, 1), (ch - 36) / max(im.height, 1))
        tw, th = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
        res = im.resize((tw, th), Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
        ox = i * cw + (cw - tw) // 2
        oy = 26 + (ch - 32 - th) // 2
        canvas.paste(res, (ox, oy), res)
        draw.text((i * cw + 8, 6), title, fill=(210, 220, 235))
        if i > 0:
            draw.line([(i * cw, 0), (i * cw, ch)], fill=(55, 62, 78), width=1)
    out_p = OUT_MODEL3D / species / "pose_check.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p)
    return out_p


def _detect_ncec_eye_indices(species: str) -> set[int]:
    """Find NCLR palette indices whose pixels change between NCEC open and closed eye rects."""
    eye_idxs: set[int] = set()
    ext_dir = OUT_EXTRACTED / species
    for view in ("front", "back"):
        anim_p = ext_dir / f"{view}_mcss_anim.json"
        idx_p = ext_dir / f"{view}_atlas_idx.npy"
        if not anim_p.is_file() or not idx_p.is_file():
            continue
        anim = json.loads(anim_p.read_text(encoding="utf-8"))
        atlas_idx = np.load(idx_p)
        ah, aw = atlas_idx.shape
        seen: set[tuple[int, int, int, int]] = set()
        for cell in anim.get("ncec", {}).get("cells", []):
            eye = cell.get("eye")
            if not eye or eye.get("w", 0) <= 0 or eye.get("h", 0) <= 0:
                continue
            es, et, ew, eh = int(eye["s"]), int(eye["t"]), int(eye["w"]), int(eye["h"])
            key = (es, et, ew, eh)
            if key in seen or et + 2 * eh > ah or es + ew > aw:
                continue
            seen.add(key)
            op = atlas_idx[et : et + eh, es : es + ew]
            cl = atlas_idx[et + eh : et + 2 * eh, es : es + ew]
            delta = (op != cl) & (op > 0)
            for idx_v in np.unique(op[delta]):
                if int(idx_v) > 0:
                    eye_idxs.add(int(idx_v))
    return eye_idxs


def _analyze_palette(
    pal: list[list[int]],
    idx_maps: dict[str, np.ndarray],
    valid_maps: dict[str, np.ndarray],
    eye_idxs: set[int],
) -> list[dict]:
    bg_dil_f = binary_dilation(~valid_maps["front"])
    rows: list[dict] = []
    for i in range(1, 16):
        cf = int((idx_maps["front"] == i).sum())
        cb = int((idx_maps["back"] == i).sum())
        if cf == 0 and cb == 0:
            continue
        r, g, b = pal[i][0], pal[i][1], pal[i][2]
        bg_pct = 100.0 * float(((idx_maps["front"] == i) & bg_dil_f).sum()) / max(cf, 1)
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        h, s, _ = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        hue_deg = h * 360.0
        tags: list[str] = []
        if bg_pct >= 35.0 or luma < 45.0:
            tags.append("OUTLINE?")
        elif luma < 75.0:
            tags.append("CREASE?")
        if i in eye_idxs:
            tags.append("EYE?")
        if luma >= 155.0 and s >= 0.55 and i not in eye_idxs and "OUTLINE?" not in tags:
            tags.append("EMISSIVE?")
        rows.append({
            "idx": i, "rgb": [r, g, b], "front": cf, "back": cb,
            "bg_pct": bg_pct, "luma": luma, "hue": hue_deg, "sat": s,
            "tags": tags, "ramp": -1,
        })

    # Group interior non-outline colors into HSV hue ramps (hue diff <= 28°, sat diff <= 0.35)
    ramps: list[dict] = []
    for row in sorted(rows, key=lambda x: -x["luma"]):
        if "OUTLINE?" in row["tags"] or "CREASE?" in row["tags"] or row["sat"] < 0.16:
            continue
        placed = False
        for ri, rp in enumerate(ramps):
            dh = abs(row["hue"] - rp["hue"])
            dh = min(dh, 360.0 - dh)
            if dh <= 28.0 and abs(row["sat"] - rp["sat"]) <= 0.35:
                row["ramp"] = ri
                rp["members"].append(row)
                placed = True
                break
        if not placed:
            row["ramp"] = len(ramps)
            ramps.append({"hue": row["hue"], "sat": row["sat"], "members": [row]})
    return rows


def _write_draft_config(
    species: str,
    monsno: int,
    female: bool,
    dae_rel: str | None,
    keep_geos: list[str],
    pal_rows: list[dict],
    cam_f: dict,
    cam_b: dict,
    force: bool = False,
) -> Path:
    cfg_p = CONFIGS_DIR / f"{species}.json"
    if cfg_p.is_file() and not force:
        print(f"  [INIT-CONFIG] skipped (already exists: {cfg_p.name}; pass --force to overwrite)")
        return cfg_p

    # Determine brightest member per ramp for lit:<idx> mapping
    ramp_lit: dict[int, int] = {}
    for row in pal_rows:
        rp = row["ramp"]
        if rp >= 0 and (rp not in ramp_lit or row["luma"] > next(r["luma"] for r in pal_rows if r["idx"] == ramp_lit[rp])):
            ramp_lit[rp] = row["idx"]

    entries: dict[str, dict] = {}
    emissive_idxs: list[int] = []
    for row in pal_rows:
        idx_s = str(row["idx"])
        tags = row["tags"]
        if "OUTLINE?" in tags:
            entries[idx_s] = {"mat": 6, "shadow": -0.70 if row["luma"] >= 45.0 else 0.0, "base_rgb": "palette"}
        elif "CREASE?" in tags:
            entries[idx_s] = {"mat": 6, "shadow": -0.70, "base_rgb": "palette"}
        elif "EYE?" in tags:
            entries[idx_s] = {"mat": 4, "shadow": 0.0, "base_rgb": "palette"}
        elif "EMISSIVE?" in tags:
            entries[idx_s] = {"mat": 5, "shadow": 0.0, "base_rgb": "palette"}
            emissive_idxs.append(row["idx"])
        else:
            rp = row["ramp"]
            lit_idx = ramp_lit.get(rp, row["idx"]) if rp >= 0 else row["idx"]
            if lit_idx != row["idx"]:
                lit_luma = next(r["luma"] for r in pal_rows if r["idx"] == lit_idx)
                sh = round(max(-0.85, min(0.85, (row["luma"] - lit_luma) / 70.0)), 2)
                entries[idx_s] = {"mat": 1, "shadow": sh, "base_rgb": f"lit:{lit_idx}"}
            else:
                entries[idx_s] = {"mat": 1, "shadow": 0.45, "base_rgb": "palette"}

    cfg: dict = {
        "species": species,
        "display_name": species.replace("_f", " (F)").title(),
        "monsno": int(monsno),
        "female": bool(female),
        "dae_rel": dae_rel or f"{species}/{monsno}.glb",
        "include_geos": keep_geos,
        "camera_mode": "auto",
        "pose_mode": "auto",
        "camera_front": {"azimuth_deg": float(cam_f.get("az", 28.0)), "elevation_deg": float(cam_f.get("el", 12.0))},
        "camera_back": {"azimuth_deg": float(cam_b.get("az", -146.0)), "elevation_deg": float(cam_b.get("el", 14.0))},
        "deshade": {"mode": "declarative", "entries": entries},
    }
    if emissive_idxs:
        cfg["emissive_zones"] = [
            {
                "name": "auto_emissive_draft",
                "mode": "palette",
                "palette_indices": emissive_idxs,
                "bloom_radius": 4,
                "bloom_strength": 0.38,
            }
        ]
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"  [INIT-CONFIG] wrote draft -> {cfg_p} ({len(entries)} entries, emissive={emissive_idxs})")
    return cfg_p


def main() -> int:
    ap = argparse.ArgumentParser(description="Compact zero-bloat Pokémon species inspector.")
    ap.add_argument("--species", required=True, help="Lowercase species name (e.g. serperior)")
    ap.add_argument("--monsno", type=int, required=True, help="National Dex number (e.g. 497)")
    ap.add_argument("--zip", type=Path, default=None, help="Optional 3DS X/Y model .zip")
    ap.add_argument(
        "--source",
        choices=("auto", "glb", "dae"),
        default="auto",
        help="3D model source: auto (local DAE/GLB or auto-download GLB), glb (Pokemon-3D-api/assets), dae (local only)",
    )
    ap.add_argument("--narc", type=str, default=None, help="Optional path to BW NARC a/0/0/4")
    ap.add_argument("--female", action="store_true", help="Extract female gender variant slots (+1/+3, +10/+12)")
    ap.add_argument("--init-config", action="store_true", help="Write draft configs/<species>.json from detected ramps/eyes/emissives")
    ap.add_argument("--force", action="store_true", help="Overwrite existing config when used with --init-config")
    args = ap.parse_args()

    species = args.species.lower()
    narc_path = resolve_narc(args.narc)
    narc_files = ext.read_narc(narc_path)

    print(f"=== INSPECT: {species} (#{args.monsno:03d}{' F' if args.female else ''}) ===")
    idx_maps = {}
    valid_maps = {}
    pal = None
    for view in ("front", "back"):
        m = ext.extract_species_view(narc_files, species, args.monsno, view, OUT_EXTRACTED, female=args.female)
        v = m["validation"]
        print(f"  [2D {view:5s}] size={m['assembled_size'][0]}x{m['assembled_size'][1]} parts={len(m['parts']):2d} static_IoU={v['static_iou']:.4f}")
        sp_dir = OUT_EXTRACTED / species
        coords = np.load(sp_dir / f"{view}_atlas_coords.npy")
        atlas_idx = np.load(sp_dir / f"{view}_atlas_idx.npy")
        valid = coords[..., 0] >= 0
        im = np.zeros(valid.shape, dtype=np.uint8)
        im[valid] = atlas_idx[coords[valid, 0], coords[valid, 1]]
        idx_maps[view] = im
        valid_maps[view] = valid
        pal = m["palette_rgb"]

    eye_idxs = _detect_ncec_eye_indices(species)
    pal_rows = _analyze_palette(pal, idx_maps, valid_maps, eye_idxs)
    print("\n--- NCLR 16-Color Palette Table (Grouped Ramps + Eye/Emissive Hints) ---")
    for row in pal_rows:
        tag_str = " ".join(row["tags"]) if row["tags"] else (f"RAMP#{row['ramp']}" if row["ramp"] >= 0 else "NEUTRAL")
        print(
            f"  idx {row['idx']:2d}: rgb={row['rgb']!s:15s} front={row['front']:4d} back={row['back']:4d} "
            f"bg={row['bg_pct']:3.0f}% L={row['luma']:5.1f}  [{tag_str}]"
        )

    if args.zip:
        dae_path = extract_base_dae_from_zip(args.zip, species)
    elif args.source == "glb":
        from load_glb import download_pokemon_3d_glb

        glb_name = f"{args.monsno}_f.glb" if args.female else f"{args.monsno}.glb"
        dae_path = download_pokemon_3d_glb(args.monsno, RAW_3DS_DIR / species / glb_name, female=args.female)
    else:
        dae_path = find_existing_dae(species)
        if dae_path is None and args.source == "auto":
            from load_glb import download_pokemon_3d_glb

            glb_name = f"{args.monsno}_f.glb" if args.female else f"{args.monsno}.glb"
            glb_local = RAW_3DS_DIR / species / glb_name
            try:
                dae_path = download_pokemon_3d_glb(args.monsno, glb_local, female=args.female)
            except Exception as exc:
                print(f"\n[3D] Auto-download GLB failed ({exc}); pass --zip /path/to/3ds_model.zip.")
                return 0
    if dae_path is None:
        print("\n[3D] No .DAE/.GLB found (pass --zip /path/to/3ds_model.zip or --source glb).")
        return 0

    rel_dae = dae_path.relative_to(RAW_3DS_DIR)
    if dae_path.suffix.lower() in (".glb", ".gltf"):
        from load_glb import inspect_glb_geometries

        geos, joint_lines = inspect_glb_geometries(dae_path, species=species)
        print(f"\n--- 3D glTF (.GLB): {rel_dae} ---")
    else:
        geos, joint_lines = inspect_dae_geometries_and_joints(dae_path, species=species)
        print(f"\n--- 3D Collada (.DAE): {rel_dae} ---")
    for gname, gtris, is_prop in geos:
        tag = " [EXCLUDE PROP?]" if is_prop else " [KEEP]"
        print(f"  geo: {gname:26s} tris={gtris:5d}{tag}")

    keep_geos = {g for g, _, is_prop in geos if not is_prop} or None
    mesh = m3d.parse_dae(dae_path, keep_geos)
    sp_3d = OUT_MODEL3D / species
    sp_3d.mkdir(parents=True, exist_ok=True)

    # Step A + Step A0 zero-token bounded camera sweep & 90°-orientation recovery
    a0 = apose.recover_global_orientation(mesh, valid_maps["front"], valid_maps["back"])
    if a0["recovered"]:
        mesh = apose.apply_root_rotation(mesh, a0["R_root"])
        print(f"  [STEP A0 ORIENT] auto-rotated ({a0['label']}) -> front IoU={a0['front']['iou']:.3f}, back IoU={a0['back']['iou']:.3f}")
    sw_f = a0["front"]
    sw_b = a0["back"]
    mismatch = sw_f["pose_mismatch"]

    obj_p = sp_3d / f"{species}_inspect.obj"
    m3d.write_obj(mesh, obj_p)

    j_f = sp_3d / f"{species}_inspect_front.png"
    j_b = sp_3d / f"{species}_inspect_back.png"
    m3d.run_jolteon_render(obj_p, j_f, sw_f["az"], sw_f["el"])
    m3d.run_jolteon_render(obj_p, j_b, sw_b["az"], sw_b["el"])
    pose_png = save_pose_check(species, j_f, j_b)

    print(
        f"  [STEP A SWEEP] front=({sw_f['az']:+.0f}°,{sw_f['el']:+.0f}° IoU={sw_f['iou']:.3f} Ch={sw_f['chamfer']:.2f}px Asp={sw_f['asp_sim']:.2f} fg={100*sw_f['fg_cov']:.1f}%) | "
        f"back=({sw_b['az']:+.0f}°,{sw_b['el']:+.0f}° IoU={sw_b['iou']:.3f}) | "
        f"POSE_MISMATCH={'YES (Step B Hybrid auto-triggered)' if mismatch else 'NO (Step A+ sufficient)'}"
    )
    print(f"  [VISUAL] {pose_png}")
    if args.init_config:
        _write_draft_config(
            species=species,
            monsno=args.monsno,
            female=args.female,
            dae_rel=str(rel_dae),
            keep_geos=sorted(keep_geos) if keep_geos else [],
            pal_rows=pal_rows,
            cam_f=sw_f,
            cam_b=sw_b,
            force=args.force,
        )
    if mismatch and joint_lines:
        print("\n--- Rigged Key Joints (World Bind Pose) ---")
        for ln in joint_lines[:24]:
            print(ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
