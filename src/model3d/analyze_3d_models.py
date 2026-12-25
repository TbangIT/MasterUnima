#!/usr/bin/env python3
"""Workstream B: 3DS 3D Model Analyzer (Hullyeah + Jolteon + Vectorized Normal/Depth Rasterizer).

Converts 3DS Pokémon X/Y Collada (.DAE) models for Charizard (#0006) and Samurott (#0503)
into clean Z-up multi-material OBJs, runs Hullyeah clay/zebra diagnostics + audit,
runs Jolteon CPU studio renders at Gen 5 BW front & back camera angles, and rasterizes
exact 256x256 camera-space 3D normal maps, depth maps, masks, and material ID maps.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pose_dae import _node_local_matrix, apply_dae_skin_pose

ROOT = Path(__file__).resolve().parents[2]
RAW_3DS_DIR = ROOT / "out" / "model3d" / "raw_3ds"
OUT_DIR = ROOT / "out" / "model3d"
sys.path.insert(0, str(ROOT / "src"))
from paths import resolve_hullyeah, resolve_jolteon
HULLYEAH_BIN = resolve_hullyeah()
JOLTEON_BIN = resolve_jolteon()

RASTER_SIZE = 256

# Species configurations:
# - dae_rel: relative path under RAW_3DS_DIR
# - include_geos: optional whitelist of geometry names (excludes Samurott's ground-lying unsheathed swords)
# - material_roles: maps clean material name -> semantic role (body|armor|eye|claw|flame|wing)
# - camera_front / camera_back: Gen 5 BW battle sprite angles in Z-up space where model faces -Y.
#   azimuth_deg: angle around +Z from -Y toward +X (0 = straight front at -Y, +28 = front-left BW view,
#   +180 = straight back at +Y, -148 = back-right BW view where head faces away-right).
SPECIES_CONFIG: dict[str, dict[str, Any]] = {
    "charizard": {
        "monsno": 6,
        "dae_rel": "charizard/Pokemon XY/Charizard/Charizard_ColladaMax.DAE",
        "img_prefix": "pm0006_00_",
        "include_geos": None,  # Single unified Charizard-mesh
        "camera_front": {"azimuth_deg": 28.0, "elevation_deg": 12.0},
        "camera_back": {"azimuth_deg": -146.0, "elevation_deg": 14.0},
        "anatomy_notes": [
            "BodyA: orange torso, cream belly, neck, thighs/feet, tail base, and white hand/foot claws.",
            "BodyB: head, dual backward-swept horns, inner mouth/fangs, wing arms, and teal wing membranes.",
            "Eye: inset eyes with upper/lower eyelid rims.",
            "FireCoreA & FireStenA: layered emissive tail flame (inner core + outer stencil flame shell).",
            "Wings attach high on upper back behind shoulders; tail curves back (+Y) and upward to the flame tip.",
        ],
    },
    "samurott": {
        "monsno": 503,
        "dae_rel": "samurott/Pokemon XY/Samurott/Samurott_OpenCollada.DAE",
        "img_prefix": "pm0503_00_",
        "include_geos": {
            "Samurott",
            "Samurott_LSwordSheathed",
            "Samurott_RSwordSheathed",
        },
        "camera_front": {"azimuth_deg": 28.0, "elevation_deg": 12.0},
        "camera_back": {"azimuth_deg": -146.0, "elevation_deg": 14.0},
        "anatomy_notes": [
            "BodyA: quadruped blue sea-lion body, long white mustache/whiskers, red nose, dark claws, and tail fin.",
            "BodyB: hard matte cream/beige keratin armor — spiked helmet shell with forward horn, layered foreleg gauntlets, rear leg plates, and tail collar.",
            "SeamitarL_Sheathed & SeamitarR_Sheathed: dual seamitar blades sheathed vertically inside the foreleg gauntlets (unsheathed ground-pose LSword/RSword geometries excluded from idle mesh).",
            "Eye: sharp browed eyes framed beneath the helmet visor rim.",
        ],
    },
    "serperior": {
        "monsno": 497,
        "dae_rel": "serperior/Pokemon XY/Serperior/Serperior_OpenCollada.DAE",
        "img_prefix": "pm0497_00_",
        "include_geos": {
            "Serperior",
        },
        "pose_euler_deg": {
            # Lay Waist horizontal on ground so Spine1..2 form the front coil & Tail1..8 form the rear coil
            "Waist": (0.0, 75.0, 0.0),
            # Spine1..3 curve up from horizontal ground coil into regal upright S-neck
            "Spine1": (0.0, 28.0, 0.0),
            "Spine2": (0.0, 32.0, 0.0),
            "Spine3": (0.0, 22.0, 0.0),
            "Spine4": (0.0, -8.0, 0.0),
            "Neck": (0.0, -6.0, 0.0),
            "Head": (0.0, 12.0, 0.0),
            # Swept-back royal head crests
            "LFeelerA1": (0.0, 38.0, 0.0),
            "RFeelerA1": (0.0, 38.0, 0.0),
            # Fold tiny leaf-hands tightly behind the back
            "LArm": (0.0, 128.0, -68.0),
            "LForeArm": (0.0, 30.0, 0.0),
            "RArm": (0.0, -128.0, 68.0),
            "RForeArm": (0.0, -30.0, 0.0),
            # Tight coiled base looping behind torso with 3-leaf tail tip curling gracefully upward
            "Tail1": (0.0, -14.0, -28.0),
            "Tail2": (0.0, -4.0, -26.0),
            "Tail3": (0.0, 0.0, 34.0),
            "Tail4": (0.0, 0.0, 44.0),
            "Tail5": (0.0, 0.0, 42.0),
            "Tail6": (0.0, 0.0, 36.0),
            "Tail7": (0.0, 0.0, 26.0),
            "Tail8": (0.0, -12.0, 16.0),
            "Tail9": (0.0, -22.0, 0.0),
            "Tail10": (0.0, -28.0, 0.0),
            "Tail11": (0.0, -30.0, 0.0),
            "Tail12": (0.0, -28.0, 0.0),
            "Tail13": (0.0, -22.0, 0.0),
            "Tail14": (0.0, -14.0, 0.0),
            "Tail15": (0.0, -10.0, 0.0),
        },
        "camera_front": {"azimuth_deg": 28.0, "elevation_deg": 12.0},
        "camera_back": {"azimuth_deg": -146.0, "elevation_deg": 14.0},
        "anatomy_notes": [
            "BodyA: sinuous legless royal serpent body — white head/face, dual swept green-and-gold head crests, flaring dark-green royal collar, tiny folded leaf-hands behind back, sage-green underside, gold scroll flourishes, and three-leaf tail tip (attack LVine/RVine geometries excluded).",
            "Eye: sharp regal red-orange eyes set beneath the swept green brow ridge.",
        ],
    },
}


def classify_material(mat_name: str, tex_paths: list[str], geo_name: str) -> tuple[str, str]:
    """Return (clean_name, role) where role in {body, armor, eye, claw, flame, wing}."""
    joined = " ".join(tex_paths).lower()
    geo_low = geo_name.lower()

    if "lswordsheathed" in geo_low:
        return "SeamitarL_Sheathed", "armor"
    if "rswordsheathed" in geo_low:
        return "SeamitarR_Sheathed", "armor"

    if "eye" in joined or "eye" in mat_name.lower():
        return "Eye", "eye"
    if "firecore" in joined:
        return "FireCoreA", "flame"
    if "firesten" in joined:
        return "FireStenA", "flame"
    if "pm0503" in joined and "bodyb" in joined:
        return "BodyB_Armor", "armor"
    if "pm0006" in joined and "bodyb" in joined:
        return "BodyB_HeadWings", "wing"
    if "bodya" in joined or "bodya" in mat_name.lower():
        return "BodyA", "body"
    if "bodyb" in joined or "bodyb" in mat_name.lower():
        return "BodyB", "armor"
    return mat_name, "body"


def _collect_geo_world_transforms(root: ET.Element, ns: dict[str, str]) -> dict[str, np.ndarray]:
    """Map Collada geometry ID -> accumulated 4x4 world transform (M_node @ BSM) from <library_visual_scenes>."""
    ctrl_to_geo: dict[str, str] = {}
    ctrl_to_bsm: dict[str, np.ndarray] = {}
    for ctrl in root.findall(".//c:library_controllers/c:controller", ns):
        cid = ctrl.attrib.get("id", "")
        skin = ctrl.find("c:skin", ns)
        if cid and skin is not None:
            ctrl_to_geo[cid] = skin.attrib.get("source", "").lstrip("#")
            bsm_el = skin.find("c:bind_shape_matrix", ns)
            if bsm_el is not None and bsm_el.text:
                ctrl_to_bsm[cid] = np.fromstring(bsm_el.text, sep=" ", dtype=np.float64).reshape(4, 4)

    geo_world: dict[str, np.ndarray] = {}

    def walk(el: ET.Element, parent_M: np.ndarray) -> None:
        M = parent_M @ _node_local_matrix(el)
        for ig in el.findall("c:instance_geometry", ns):
            gid = ig.attrib.get("url", "").lstrip("#")
            if gid and gid not in geo_world:
                geo_world[gid] = M
        for ic in el.findall("c:instance_controller", ns):
            cid = ic.attrib.get("url", "").lstrip("#")
            gid = ctrl_to_geo.get(cid, "")
            if gid and gid not in geo_world:
                bsm = ctrl_to_bsm.get(cid)
                geo_world[gid] = M @ bsm if bsm is not None else M
        for ch in el.findall("c:node", ns):
            walk(ch, M)

    for vs in root.findall(".//c:library_visual_scenes/c:visual_scene", ns):
        for n in vs.findall("c:node", ns):
            walk(n, np.eye(4, dtype=np.float64))
    return geo_world


def _extract_primitive_triangles(prim: ET.Element, ns: dict[str, str], stride: int) -> np.ndarray | None:
    """Extract int32[N_tris, 3, stride] from either Collada <triangles> or <polylist>."""
    p_el = prim.find("c:p", ns)
    if p_el is None or not p_el.text:
        return None
    flat = np.fromstring(p_el.text, sep=" ", dtype=np.int32)
    tag = prim.tag.split("}")[-1]
    if tag == "triangles":
        return flat.reshape(-1, 3, stride)
    if tag == "polylist":
        vc_el = prim.find("c:vcount", ns)
        if vc_el is None or not vc_el.text:
            return flat.reshape(-1, 3, stride)
        vcounts = np.fromstring(vc_el.text, sep=" ", dtype=np.int32)
        if np.all(vcounts == 3):
            return flat.reshape(-1, 3, stride)
        verts_all = flat.reshape(-1, stride)
        tris: list[np.ndarray] = []
        cur = 0
        for vc in vcounts:
            c = int(vc)
            if c == 3:
                tris.append(verts_all[cur : cur + 3])
            elif c > 3:
                v0 = verts_all[cur]
                for k in range(1, c - 1):
                    tris.append(np.stack([v0, verts_all[cur + k], verts_all[cur + k + 1]], axis=0))
            cur += c
        return np.stack(tris, axis=0) if tris else None
    return None


def parse_dae(
    dae_path: Path,
    include_geos: set[str] | None,
    pose_euler_deg: dict[str, tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Parse Collada .DAE directly in pure Python -> unified Z-up meter mesh.

    Supports both <triangles> and <polylist> primitives and applies <visual_scene>
    instance transforms so Y-up Blender exports under a 90° X-rotated Armature stand
    upright in Z-up space automatically.
    """
    if dae_path.suffix.lower() in (".glb", ".gltf"):
        from load_glb import parse_glb

        return parse_glb(dae_path, include_geos=include_geos)

    tree = ET.parse(dae_path)
    root = tree.getroot()
    ns_uri = root.tag.split("}")[0].strip("{")
    ns = {"c": ns_uri}
    geo_world_mats = _collect_geo_world_transforms(root, ns)

    # Resolve material -> texture paths
    images = {
        im.attrib["id"]: (im.find("c:init_from", ns).text or "").strip()
        for im in root.findall(".//c:library_images/c:image", ns)
        if im.find("c:init_from", ns) is not None
    }
    effects: dict[str, list[str]] = {}
    for ef in root.findall(".//c:library_effects/c:effect", ns):
        inits = [el.text.strip() for el in ef.findall(".//c:init_from", ns) if el.text]
        effects[ef.attrib["id"]] = [images.get(x, x) for x in inits]

    mat_to_tex: dict[str, list[str]] = {}
    for m in root.findall(".//c:library_materials/c:material", ns):
        ie = m.find("c:instance_effect", ns)
        eid = ie.attrib["url"].lstrip("#") if ie is not None else ""
        tex = effects.get(eid, [])
        if "id" in m.attrib:
            mat_to_tex[m.attrib["id"]] = tex
        if "name" in m.attrib:
            mat_to_tex[m.attrib["name"]] = tex

    all_pos: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []

    # Per-triangle arrays of indices into unified pos/nrm/uv arrays
    tri_pos_idx: list[np.ndarray] = []
    tri_nrm_idx: list[np.ndarray] = []
    tri_uv_idx: list[np.ndarray] = []
    tri_mat_id: list[np.ndarray] = []

    materials_meta: list[dict[str, Any]] = []
    mat_key_to_id: dict[str, int] = {}

    pos_offset = 0
    nrm_offset = 0
    uv_offset = 0

    for geo in root.findall(".//c:library_geometries/c:geometry", ns):
        geo_name = geo.attrib.get("name", geo.attrib.get("id", "mesh"))
        if include_geos is not None and geo_name not in include_geos:
            continue

        mesh = geo.find("c:mesh", ns)
        if mesh is None:
            continue

        sources: dict[str, np.ndarray] = {}
        for src in mesh.findall("c:source", ns):
            fa = src.find("c:float_array", ns)
            acc = src.find("c:technique_common/c:accessor", ns)
            if fa is not None and fa.text:
                stride = int(acc.attrib.get("stride", "3")) if acc is not None else 3
                arr = np.fromstring(fa.text, sep=" ", dtype=np.float32).reshape(-1, stride)
                sources[src.attrib["id"]] = arr

        verts_el = mesh.find("c:vertices", ns)
        pos_src_id = verts_el.find("c:input[@semantic='POSITION']", ns).attrib["source"].lstrip("#")
        verts_id = verts_el.attrib["id"]
        pos_arr = sources[pos_src_id][:, :3].copy()

        # Apply <visual_scene> world transform for this geometry (fixes 90° Y-up Blender exports!)
        gid = geo.attrib.get("id", "")
        M_w = geo_world_mats.get(gid)
        apply_scene_xform = (M_w is not None) and (not np.allclose(M_w, np.eye(4), atol=1e-5))
        if apply_scene_xform and not pose_euler_deg:
            pos_h = np.concatenate([pos_arr.astype(np.float64), np.ones((len(pos_arr), 1), dtype=np.float64)], axis=1)
            pos_arr = (pos_h @ M_w.T)[:, :3].astype(np.float32)
            R3_it = np.linalg.inv(M_w[:3, :3]).T
        else:
            R3_it = None

        all_pos.append(pos_arr)

        # Track normal/uv source offsets per geometry
        local_nrm_map: dict[str, int] = {}
        local_uv_map: dict[str, int] = {}

        prim_elems = mesh.findall("c:triangles", ns) + mesh.findall("c:polylist", ns)
        for prim in prim_elems:
            mat_sym = prim.attrib.get("material", "default")
            tex_paths = mat_to_tex.get(mat_sym, [])
            clean_name, role = classify_material(mat_sym, tex_paths, geo_name)
            if clean_name not in mat_key_to_id:
                mid = len(materials_meta) + 1
                mat_key_to_id[clean_name] = mid
                materials_meta.append(
                    {
                        "id": mid,
                        "name": clean_name,
                        "source_material": mat_sym,
                        "source_geometry": geo_name,
                        "role": role,
                        "textures": tex_paths,
                    }
                )
            mid = mat_key_to_id[clean_name]

            inputs = prim.findall("c:input", ns)
            max_off = max(int(inp.attrib["offset"]) for inp in inputs)
            stride = max_off + 1

            indices = _extract_primitive_triangles(prim, ns, stride)
            if indices is None or len(indices) == 0:
                continue
            n_tris = indices.shape[0]

            v_off = None
            n_off = None
            t_off = None
            n_src = None
            t_src = None
            for inp in inputs:
                sem = inp.attrib["semantic"]
                off = int(inp.attrib["offset"])
                sid = inp.attrib["source"].lstrip("#")
                if sem == "VERTEX" and sid == verts_id:
                    v_off = off
                elif sem == "NORMAL":
                    n_off = off
                    n_src = sid
                elif sem == "TEXCOORD" and t_off is None:
                    t_off = off
                    t_src = sid

            tri_pos_idx.append(indices[:, :, v_off] + pos_offset)

            if n_src is not None and n_src in sources:
                if n_src not in local_nrm_map:
                    local_nrm_map[n_src] = nrm_offset
                    n_arr = sources[n_src][:, :3].copy()
                    if R3_it is not None:
                        n_arr = (n_arr.astype(np.float64) @ R3_it.T).astype(np.float32)
                    all_nrm.append(n_arr)
                    nrm_offset += len(n_arr)
                tri_nrm_idx.append(indices[:, :, n_off] + local_nrm_map[n_src])
            else:
                tri_nrm_idx.append(np.full((n_tris, 3), -1, dtype=np.int32))

            if t_src is not None and t_src in sources:
                if t_src not in local_uv_map:
                    local_uv_map[t_src] = uv_offset
                    t_arr = sources[t_src][:, :2]
                    all_uv.append(t_arr)
                    uv_offset += len(t_arr)
                tri_uv_idx.append(indices[:, :, t_off] + local_uv_map[t_src])
            else:
                tri_uv_idx.append(np.full((n_tris, 3), -1, dtype=np.int32))

            tri_mat_id.append(np.full(n_tris, mid, dtype=np.uint8))

        pos_offset += len(pos_arr)

    positions = np.vstack(all_pos).astype(np.float32)
    normals = np.vstack(all_nrm).astype(np.float32) if all_nrm else np.zeros((0, 3), dtype=np.float32)
    uvs = np.vstack(all_uv).astype(np.float32) if all_uv else np.zeros((0, 2), dtype=np.float32)
    tri_pos_arr = np.vstack(tri_pos_idx)
    tri_nrm_arr = np.vstack(tri_nrm_idx)
    tri_uv_arr = np.vstack(tri_uv_idx)
    tri_mat_arr = np.concatenate(tri_mat_id)

    if pose_euler_deg:
        # Apply Collada LBS skin pose on the first included geometry (in raw DAE units before centering)
        first_geo = next(
            g
            for g in root.findall(".//c:library_geometries/c:geometry", ns)
            if include_geos is None or g.attrib.get("name", g.attrib.get("id", "mesh")) in include_geos
        )
        positions, normals = apply_dae_skin_pose(
            dae_path,
            first_geo.attrib["id"],
            positions,
            normals,
            tri_pos_arr,
            tri_nrm_arr,
            pose_euler_deg,
        )

    # Convert cm -> meters (3DS ColladaMax stores 1 unit = 1 cm), center XY, ground Z=0
    positions *= 0.01
    bmin = positions.min(axis=0)
    bmax = positions.max(axis=0)
    center_xy = 0.5 * (bmin[:2] + bmax[:2])
    positions[:, 0] -= center_xy[0]
    positions[:, 1] -= center_xy[1]
    positions[:, 2] -= bmin[2]

    # Normalize normals safely
    if len(normals) > 0:
        lens = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(lens > 1e-8, normals / np.maximum(lens, 1e-8), np.array([0, 0, 1], dtype=np.float32))

    return {
        "positions": positions,
        "normals": normals,
        "uvs": uvs,
        "tri_pos": tri_pos_arr,
        "tri_nrm": tri_nrm_arr,
        "tri_uv": tri_uv_arr,
        "tri_mat": tri_mat_arr,
        "materials": materials_meta,
    }


def write_obj(mesh: dict[str, Any], obj_path: Path) -> None:
    """Export clean multi-material Z-up Wavefront OBJ preserving named part groups."""
    pos = mesh["positions"]
    nrm = mesh["normals"]
    uv = mesh["uvs"]
    tri_pos = mesh["tri_pos"]
    tri_nrm = mesh["tri_nrm"]
    tri_uv = mesh["tri_uv"]
    tri_mat = mesh["tri_mat"]
    mat_by_id = {m["id"]: m["name"] for m in mesh["materials"]}

    lines: list[str] = [
        f"# Clean Z-up normalized multi-part OBJ ({obj_path.stem})",
        f"# Vertices: {len(pos)}, Triangles: {len(tri_pos)}",
    ]
    for v in pos:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for vt in uv:
        lines.append(f"vt {vt[0]:.6f} {vt[1]:.6f}")
    for vn in nrm:
        lines.append(f"vn {vn[0]:.6f} {vn[1]:.6f} {vn[2]:.6f}")

    # Group faces by material ID
    for mid, mname in mat_by_id.items():
        idxs = np.where(tri_mat == mid)[0]
        if len(idxs) == 0:
            continue
        lines.append(f"g {mname}")
        lines.append(f"usemtl {mname}")
        for ti in idxs:
            vp = tri_pos[ti] + 1
            vt = tri_uv[ti] + 1
            vn = tri_nrm[ti] + 1
            if vt[0] > 0 and vn[0] > 0:
                lines.append(
                    f"f {vp[0]}/{vt[0]}/{vn[0]} {vp[1]}/{vt[1]}/{vn[1]} {vp[2]}/{vt[2]}/{vn[2]}"
                )
            elif vn[0] > 0:
                lines.append(f"f {vp[0]}//{vn[0]} {vp[1]}//{vn[1]} {vp[2]}//{vn[2]}")
            else:
                lines.append(f"f {vp[0]} {vp[1]} {vp[2]}")

    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_hullyeah(obj_path: Path, studio_png: Path, zebra_png: Path) -> dict[str, Any]:
    """Run hullyeah audit + 4-view studio clay PNG + 4-view zebra PNG."""
    cmd = [
        str(HULLYEAH_BIN),
        "eval",
        "--in",
        str(obj_path),
        "--no-strict",
        "--json",
        "-e",
        "audit()",
        "--png",
        str(studio_png),
        "--zebra",
        str(zebra_png),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"hullyeah failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"raw_stdout": proc.stdout.strip(), "raw_stderr": proc.stderr.strip()}


def run_jolteon_render(obj_path: Path, out_png: Path, az_deg: float, el_deg: float) -> str:
    """Run jolteon fast CPU studio render at exact camera azimuth/elevation."""
    # Jolteon's --az 0 places camera on +Y looking toward origin (or -Y? Verified below:
    # Jolteon standard spherical orbit uses x = r*cos(el)*sin(az), y = -r*cos(el)*cos(az), z = r*sin(el)
    # when az=0 is front -Y. We pass az_deg directly and verify visually!).
    cmd = [
        str(JOLTEON_BIN),
        "render",
        str(obj_path),
        "--mode",
        "fast",
        "--backend",
        "cpu",
        "--res",
        "512x512",
        "--env",
        "studio_3point",
        "--az",
        f"{az_deg:.1f}",
        "--el",
        f"{el_deg:.1f}",
        "--lens",
        "500",
        "--fill",
        "0.76",
        "--transparent",
        "--no-strict",
        "--out",
        str(out_png),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"jolteon failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")
    return proc.stdout.strip()


def build_camera_basis(az_deg: float, el_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (right, up, cam_dir) unit vectors in Z-up world space.

    Convention (model faces -Y, +Z up):
    - az_deg = 0: camera on -Y axis looking toward +Y.
    - az_deg > 0: camera orbits toward +X (model's left), so model faces LEFT on screen (BW front).
    - az_deg = -146: camera behind model toward -X/+Y (model's back-right), so model faces AWAY-RIGHT (BW back).
    - cam_dir points FROM target TOWARD camera (+Z in camera space).
    """
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    # Direction from origin toward camera
    cam_dir = np.array(
        [
            math.cos(el) * math.sin(az),
            -math.cos(el) * math.cos(az),
            math.sin(el),
        ],
        dtype=np.float32,
    )
    cam_dir /= np.linalg.norm(cam_dir)
    forward = -cam_dir  # view direction from camera toward origin
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    return right, up, cam_dir


def rasterize_orthographic(
    mesh: dict[str, Any],
    az_deg: float,
    el_deg: float,
    size: int = RASTER_SIZE,
    fill: float = 0.84,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized NumPy Z-buffered barycentric triangle rasterizer.

    Returns:
      normal_map: float32[size, size, 3] camera-space unit normals (+X right, +Y up, +Z toward camera), 0 on bg
      depth_map:  float32[size, size] normalized depth (1.0 closest, 0.0 background)
      mask:       bool[size, size] silhouette mask
      part_mat:   uint8[size, size] material ID per pixel (0 = background)
    """
    pos = mesh["positions"]
    nrm = mesh["normals"]
    tri_pos = mesh["tri_pos"]
    tri_nrm = mesh["tri_nrm"]
    tri_mat = mesh["tri_mat"]

    right, up, cam_dir = build_camera_basis(az_deg, el_deg)
    # Camera basis matrix: rows are [right, up, cam_dir] -> maps world xyz to cam (+X right, +Y up, +Z toward cam)
    R = np.stack([right, up, cam_dir], axis=0)  # (3, 3)

    # Center mesh bounding box in camera space
    bmin = pos.min(axis=0)
    bmax = pos.max(axis=0)
    center = 0.5 * (bmin + bmax)

    pos_cam = (pos - center) @ R.T  # (V, 3)
    nrm_cam = nrm @ R.T if len(nrm) > 0 else np.zeros((0, 3), dtype=np.float32)

    # Orthographic framing with uniform scale so silhouette fills `fill` of canvas
    xmin, ymin = pos_cam[:, 0].min(), pos_cam[:, 1].min()
    xmax, ymax = pos_cam[:, 0].max(), pos_cam[:, 1].max()
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    scale = (size * fill) / span

    # Map to pixel coordinates: x right, y DOWN (image row 0 = top = +Y cam)
    px = (pos_cam[:, 0] - cx) * scale + 0.5 * size
    py = 0.5 * size - (pos_cam[:, 1] - cy) * scale
    pz = pos_cam[:, 2]

    # Triangle vertex arrays
    p0x, p1x, p2x = px[tri_pos[:, 0]], px[tri_pos[:, 1]], px[tri_pos[:, 2]]
    p0y, p1y, p2y = py[tri_pos[:, 0]], py[tri_pos[:, 1]], py[tri_pos[:, 2]]
    p0z, p1z, p2z = pz[tri_pos[:, 0]], pz[tri_pos[:, 1]], pz[tri_pos[:, 2]]

    # Precompute face normals as fallback if vertex normals missing
    v0 = pos_cam[tri_pos[:, 0]]
    v1 = pos_cam[tri_pos[:, 1]]
    v2 = pos_cam[tri_pos[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(face_n, axis=1, keepdims=True)
    face_n = np.where(fn_len > 1e-8, face_n / np.maximum(fn_len, 1e-8), np.array([0, 0, 1], dtype=np.float32))

    # Signed area * 2 in screen space
    denom = (p1y - p2y) * (p0x - p2x) + (p2x - p1x) * (p0y - p2y)

    zbuf = np.full((size, size), -np.inf, dtype=np.float32)
    nbuf = np.zeros((size, size, 3), dtype=np.float32)
    mbuf = np.zeros((size, size), dtype=np.uint8)

    # Bounding boxes per triangle
    min_x = np.clip(np.floor(np.minimum(np.minimum(p0x, p1x), p2x)).astype(np.int32), 0, size - 1)
    max_x = np.clip(np.ceil(np.maximum(np.maximum(p0x, p1x), p2x)).astype(np.int32), 0, size - 1)
    min_y = np.clip(np.floor(np.minimum(np.minimum(p0y, p1y), p2y)).astype(np.int32), 0, size - 1)
    max_y = np.clip(np.ceil(np.maximum(np.maximum(p0y, p1y), p2y)).astype(np.int32), 0, size - 1)

    has_vn = len(nrm_cam) > 0
    for i in range(len(tri_pos)):
        d = float(denom[i])
        if abs(d) < 1e-6:
            continue
        x0, x1 = int(min_x[i]), int(max_x[i])
        y0, y1 = int(min_y[i]), int(max_y[i])
        if x1 < x0 or y1 < y0:
            continue

        xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        inv_d = 1.0 / d
        w0 = ((p1y[i] - p2y[i]) * (gx - p2x[i]) + (p2x[i] - p1x[i]) * (gy - p2y[i])) * inv_d
        w1 = ((p2y[i] - p0y[i]) * (gx - p2x[i]) + (p0x[i] - p2x[i]) * (gy - p2y[i])) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        z_interp = w0 * p0z[i] + w1 * p1z[i] + w2 * p2z[i]
        sub_z = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        hit = inside & (z_interp > sub_z)
        if not np.any(hit):
            continue

        sub_z[hit] = z_interp[hit]
        mbuf[y0 : y1 + 1, x0 : x1 + 1][hit] = tri_mat[i]

        if has_vn and tri_nrm[i, 0] >= 0:
            n0 = nrm_cam[tri_nrm[i, 0]]
            n1 = nrm_cam[tri_nrm[i, 1]]
            n2 = nrm_cam[tri_nrm[i, 2]]
            n_interp = (
                w0[hit, None] * n0[None, :]
                + w1[hit, None] * n1[None, :]
                + w2[hit, None] * n2[None, :]
            )
        else:
            n_interp = np.broadcast_to(face_n[i], (int(hit.sum()), 3)).copy()

        # Ensure two-sided shells face camera (+Z)
        flip = n_interp[:, 2] < 0.0
        if np.any(flip):
            n_interp[flip] = -n_interp[flip]
        nlen = np.linalg.norm(n_interp, axis=1, keepdims=True)
        n_interp = np.where(nlen > 1e-8, n_interp / np.maximum(nlen, 1e-8), np.array([0, 0, 1], dtype=np.float32))
        nbuf[y0 : y1 + 1, x0 : x1 + 1][hit] = n_interp

    mask = mbuf > 0
    depth_map = np.zeros((size, size), dtype=np.float32)
    if np.any(mask):
        z_fg = zbuf[mask]
        z_min = float(z_fg.min())
        z_max = float(z_fg.max())
        if z_max > z_min + 1e-6:
            # Map foreground depth to [0.05, 1.0] (1.0 = closest to camera, 0.0 = background)
            depth_map[mask] = 0.05 + 0.95 * (z_fg - z_min) / (z_max - z_min)
        else:
            depth_map[mask] = 1.0

    return nbuf, depth_map, mask, mbuf


def save_normal_png(normal_map: np.ndarray, mask: np.ndarray, out_png: Path) -> None:
    """Save camera-space normal map as RGBA8 PNG (R=(Nx+1)/2, G=(Ny+1)/2, B=(Nz+1)/2, A=mask)."""
    h, w, _ = normal_map.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.array([128, 128, 255], dtype=np.uint8)
    if np.any(mask):
        n_rgb = np.clip((normal_map[mask] * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rgba[mask, :3] = n_rgb
        rgba[mask, 3] = 255
    Image.fromarray(rgba, mode="RGBA").save(out_png)


def inspect_3ds_textures(dae_path: Path, prefix: str) -> dict[str, Any]:
    """Inventory 3DS albedo, normal, ID, and mask textures in images/."""
    img_dir = dae_path.parent / "images"
    info: dict[str, Any] = {}
    if not img_dir.is_dir():
        return info
    for fname in sorted(os.listdir(img_dir)):
        if not fname.startswith(prefix) or not fname.lower().endswith(".png"):
            continue
        p = img_dir / fname
        with Image.open(p) as im:
            info[fname] = {"size": list(im.size), "mode": im.mode}
    return info


def process_species(species: str, cfg: dict[str, Any]) -> None:
    print(f"\n=== Processing {species} (#{cfg['monsno']}) ===")
    sp_out = OUT_DIR / species
    sp_out.mkdir(parents=True, exist_ok=True)

    dae_path = RAW_3DS_DIR / cfg["dae_rel"]
    if not dae_path.is_file():
        raise FileNotFoundError(f"Missing DAE: {dae_path}")

    mesh = parse_dae(dae_path, cfg["include_geos"], cfg.get("pose_euler_deg"))
    pos = mesh["positions"]
    bmin = pos.min(axis=0).round(5).tolist()
    bmax = pos.max(axis=0).round(5).tolist()
    print(f"  Parsed DAE: {len(pos)} verts, {len(mesh['tri_pos'])} tris, bounds={bmin}..{bmax}")

    obj_path = sp_out / f"{species}_clean.obj"
    write_obj(mesh, obj_path)
    print(f"  Wrote {obj_path.name}")

    # Hullyeah diagnostics
    studio_png = sp_out / f"{species}_hullyeah_studio.png"
    zebra_png = sp_out / f"{species}_hullyeah_zebra.png"
    hullyeah_audit = run_hullyeah(obj_path, studio_png, zebra_png)
    print(f"  Hullyeah studio & zebra done.")

    # Jolteon renders at BW front & back camera angles
    cam_front = cfg["camera_front"]
    cam_back = cfg["camera_back"]
    jolt_front = sp_out / f"{species}_jolteon_front.png"
    jolt_back = sp_out / f"{species}_jolteon_back.png"
    jolt_front_log = run_jolteon_render(obj_path, jolt_front, cam_front["azimuth_deg"], cam_front["elevation_deg"])
    jolt_back_log = run_jolteon_render(obj_path, jolt_back, cam_back["azimuth_deg"], cam_back["elevation_deg"])
    print(f"  Jolteon front: {jolt_front_log.splitlines()[0] if jolt_front_log else 'ok'}")
    print(f"  Jolteon back:  {jolt_back_log.splitlines()[0] if jolt_back_log else 'ok'}")

    # Vectorized 256x256 camera-space normal / depth / mask / material ID rasterization
    for view, cam in [("front", cam_front), ("back", cam_back)]:
        nrm_map, depth_map, mask, part_mat = rasterize_orthographic(
            mesh, cam["azimuth_deg"], cam["elevation_deg"], size=RASTER_SIZE
        )
        np.save(sp_out / f"{view}_ref_normal.npy", nrm_map.astype(np.float32))
        np.save(sp_out / f"{view}_ref_depth.npy", depth_map.astype(np.float32))
        np.save(sp_out / f"{view}_ref_mask.npy", mask.astype(bool))
        np.save(sp_out / f"{view}_ref_part_mat.npy", part_mat.astype(np.uint8))
        save_normal_png(nrm_map, mask, sp_out / f"{view}_ref_normal.png")
        fg_pct = 100.0 * float(mask.mean())
        print(f"  Rasterized {view}: fg={fg_pct:.1f}%, mats={np.unique(part_mat[mask]).tolist()}")

    # Write anatomy_3d.json
    anatomy = {
        "species": species,
        "monsno": cfg["monsno"],
        "mesh_stats": {
            "verts": int(len(pos)),
            "tris": int(len(mesh["tri_pos"])),
            "bounds_min": bmin,
            "bounds_max": bmax,
        },
        "materials": mesh["materials"],
        "camera_front": cam_front,
        "camera_back": cam_back,
        "hullyeah_audit": hullyeah_audit,
        "textures_3ds": inspect_3ds_textures(dae_path, cfg["img_prefix"]),
        "anatomy_notes": cfg["anatomy_notes"],
    }
    anatomy_path = sp_out / "anatomy_3d.json"
    anatomy_path.write_text(json.dumps(anatomy, indent=2) + "\n", encoding="utf-8")
    print(f"  Wrote {anatomy_path.name}")


def main() -> int:
    for species, cfg in SPECIES_CONFIG.items():
        process_species(species, cfg)
    print("\nAll 3D reference assets generated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
