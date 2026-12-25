#!/usr/bin/env python3
"""Zero-Token 3D Camera Sweep (Step A) & Hybrid Progressive Kinematic Solver (Step B).

Provides:
  - `apply_world_pose_ops` / `parse_dae_with_world_ops`: Collada LBS posing using
    World Z-up primitives (`world_rot`, `bend_chain`, `mirror_lr`) with current-frame
    conversion (`R_cur.T @ R_w @ R_cur`) and inverse-transpose normal skinning.
  - `FastSkinnedRig`: pre-parsed Collada rig (~4ms per pose evaluation).
  - `sweep_camera_bounded`: Step A bounded Gen 5 3/4 camera sweep
    (`front: az in [+12°..+48°]`, `back: az in [-160°..-122°]`, `el in {4°, 12°, 20°}`).
  - `solve_hybrid_pose`: Step B Hybrid 6-stage root-to-tip solver starting from 0° T-pose:
      1. Global Core (`Waist` + `Spine`) with `head_is_upright` guard
      2. Global Head pitch (auto-compensates residual Waist+Spine pitch)
      3. Masked Isolated Small Appendages (`Crests` + `Arms`)
      4. Global Tail Base (`Tail1..mid`)
      5. Global Tail Tip (`Tail_mid..end`, capped ±90° to prevent twist artifacts)
      6. Bounded Camera Sweep (Front & Back)
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt, zoom

import analyze_3d_models as m3d
from pose_dae import _node_local_matrix, _rot_axis_angle

WORLD_AXES: dict[str, tuple[float, float, float]] = {
    "X": (1.0, 0.0, 0.0),  # +X = model-left  (+X pitch tilts +Z toward -Y forward)
    "Y": (0.0, 1.0, 0.0),  # +Y = model-back  (+Y roll tilts +Z toward +X)
    "Z": (0.0, 0.0, 1.0),  # +Z = world-up    (+Z yaw turns -Y toward +X)
}

# Safe Gen 5 BW 3/4 camera sweep bounds (prevents flat-back or extreme-profile drift)
FRONT_AZ_RANGE = range(12, 50, 4)
BACK_AZ_RANGE = range(-160, -120, 4)
EL_CANDIDATES = (4.0, 12.0, 20.0)


def expand_joint_chain(spec: list[str]) -> list[str]:
    """Expand ['Tail1', 'Tail8'] -> ['Tail1', ..., 'Tail8'], or return explicit list."""
    if len(spec) == 2:
        m0 = re.match(r"^([A-Za-z_]+?)(\d+)$", spec[0])
        m1 = re.match(r"^([A-Za-z_]+?)(\d+)$", spec[1])
        if m0 and m1 and m0.group(1) == m1.group(1):
            pref = m0.group(1)
            a, b = int(m0.group(2)), int(m1.group(2))
            step = 1 if b >= a else -1
            return [f"{pref}{i}" for i in range(a, b + step, step)]
    return list(spec)


def _expand_world_ops(ops: list[dict[str, Any]]) -> dict[str, list[tuple[tuple[float, float, float], float]]]:
    joint_world_rots: dict[str, list[tuple[tuple[float, float, float], float]]] = {}

    def add_rot(jn: str, axis: str, deg: float) -> None:
        if abs(deg) > 1e-6:
            joint_world_rots.setdefault(jn, []).append((WORLD_AXES[axis.upper()], float(deg)))

    for op in ops:
        kind = op["op"]
        if kind == "world_rot":
            add_rot(op["joint"], op["axis"], op["deg"])
        elif kind == "bend_chain":
            chain = expand_joint_chain(op["joints"])
            per_j = float(op["total_deg"]) / max(len(chain), 1)
            for jn in chain:
                add_rot(jn, op["axis"], per_j)
        elif kind == "mirror_lr":
            lj = op["left_joint"]
            rj = op.get("right_joint") or ("R" + lj[1:] if lj.startswith("L") else lj)
            ax = op["axis"].upper()
            deg = float(op["deg"])
            add_rot(lj, ax, deg)
            add_rot(rj, ax, deg if ax == "X" else -deg)
        else:
            raise ValueError(f"Unsupported pose op: {kind}")
    return joint_world_rots


def apply_world_pose_ops(
    dae_path: Path,
    geo_id: str,
    positions: np.ndarray,
    normals: np.ndarray,
    tri_pos: np.ndarray,
    tri_nrm: np.ndarray,
    ops: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply World-Space posing ops to positions & normals via Collada LBS (inverse-transpose normals)."""
    tree = ET.parse(dae_path)
    root = tree.getroot()
    ns = {"c": root.tag.split("}")[0].strip("{")}
    joint_world_rots = _expand_world_ops(ops)

    posed_world_by_key: dict[str, np.ndarray] = {}

    def walk_posed(el: ET.Element, parent_M: np.ndarray) -> None:
        local_M = _node_local_matrix(el)
        name = el.attrib.get("name", "")
        sid = el.attrib.get("sid", "")
        if name in joint_world_rots:
            R_cur = (parent_M @ local_M)[:3, :3]
            R_w_tot = np.eye(3, dtype=np.float64)
            for (ax, ay, az), deg in joint_world_rots[name]:
                R_w_tot = _rot_axis_angle(ax, ay, az, deg)[:3, :3] @ R_w_tot
            delta_local = np.eye(4, dtype=np.float64)
            delta_local[:3, :3] = R_cur.T @ R_w_tot @ R_cur
            local_M = local_M @ delta_local
        world_M = parent_M @ local_M
        if sid:
            posed_world_by_key[sid] = world_M
        if name:
            posed_world_by_key[name] = world_M
        for ch in el.findall("c:node", ns):
            walk_posed(ch, world_M)

    for vs in root.findall(".//c:library_visual_scenes/c:visual_scene", ns):
        for n in vs.findall("c:node", ns):
            walk_posed(n, np.eye(4, dtype=np.float64))

    target_skin = next(
        s for s in root.findall(".//c:library_controllers/c:controller/c:skin", ns)
        if s.attrib.get("source", "").lstrip("#") == geo_id
    )
    bsm_el = target_skin.find("c:bind_shape_matrix", ns)
    BSM = (
        np.array([float(x) for x in bsm_el.text.split()], dtype=np.float64).reshape(4, 4)
        if (bsm_el is not None and bsm_el.text)
        else np.eye(4, dtype=np.float64)
    )
    skin_sources = {s.attrib["id"]: s for s in target_skin.findall("c:source", ns)}

    joint_names: list[str] = []
    inv_bind_mats = np.zeros((0, 4, 4), dtype=np.float64)
    for inp in target_skin.find("c:joints", ns).findall("c:input", ns):
        sem = inp.attrib["semantic"]
        src = skin_sources[inp.attrib["source"].lstrip("#")]
        if sem == "JOINT":
            na = src.find("c:Name_array", ns)
            if na is None:
                na = src.find("c:IDREF_array", ns)
            joint_names = na.text.split()
        elif sem == "INV_BIND_MATRIX":
            inv_bind_mats = np.fromstring(src.find("c:float_array", ns).text, sep=" ", dtype=np.float64).reshape(-1, 4, 4)

    skin_mats = np.zeros((len(joint_names), 4, 4), dtype=np.float64)
    for j, jkey in enumerate(joint_names):
        W_j = posed_world_by_key.get(jkey)
        skin_mats[j] = (W_j @ inv_bind_mats[j] @ BSM) if W_j is not None else np.eye(4)

    vw_el = target_skin.find("c:vertex_weights", ns)
    j_off, w_off, w_src_id = 0, 1, None
    for inp in vw_el.findall("c:input", ns):
        if inp.attrib["semantic"] == "JOINT":
            j_off = int(inp.attrib["offset"])
        elif inp.attrib["semantic"] == "WEIGHT":
            w_off = int(inp.attrib["offset"])
            w_src_id = inp.attrib["source"].lstrip("#")
    weights_arr = np.fromstring(skin_sources[w_src_id].find("c:float_array", ns).text, sep=" ", dtype=np.float64)
    vcount = np.fromstring(vw_el.find("c:vcount", ns).text, sep=" ", dtype=np.int32)
    v_pairs = np.fromstring(vw_el.find("c:v", ns).text, sep=" ", dtype=np.int32)

    n_verts = len(positions)
    blended_M = np.zeros((n_verts, 4, 4), dtype=np.float64)
    cur = 0
    for vi in range(n_verts):
        cnt = int(vcount[vi])
        if cnt == 0:
            blended_M[vi] = np.eye(4)
            continue
        w_sum = 0.0
        acc = np.zeros((4, 4), dtype=np.float64)
        for _ in range(cnt):
            ji, wi = int(v_pairs[cur + j_off]), int(v_pairs[cur + w_off])
            cur += 2
            w = float(weights_arr[wi])
            if ji >= 0 and w > 0.0:
                acc += w * skin_mats[ji]
                w_sum += w
        blended_M[vi] = (acc / w_sum) if w_sum > 1e-8 else np.eye(4)

    pos_h = np.concatenate([positions.astype(np.float64), np.ones((n_verts, 1))], axis=1)
    new_pos = np.einsum("vij,vj->vi", blended_M, pos_h)[:, :3].astype(np.float32)

    new_nrm = normals.copy()
    if len(normals) > 0 and len(tri_nrm) > 0:
        nrm_to_vert = np.full(len(normals), -1, dtype=np.int32)
        valid_tn = tri_nrm >= 0
        nrm_to_vert[tri_nrm[valid_tn]] = tri_pos[valid_tn]
        mapped = nrm_to_vert >= 0
        if np.any(mapped):
            R3 = blended_M[nrm_to_vert[mapped], :3, :3]
            R3_it = np.linalg.inv(R3).transpose(0, 2, 1)
            n_out = np.einsum("nij,nj->ni", R3_it, normals[mapped].astype(np.float64))
            lens = np.linalg.norm(n_out, axis=1, keepdims=True)
            n_out = np.where(lens > 1e-8, n_out / np.maximum(lens, 1e-8), np.array([0.0, 0.0, 1.0]))
            new_nrm[mapped] = n_out.astype(np.float32)

    return new_pos, new_nrm


def parse_dae_with_world_ops(
    dae_path: Path,
    include_geos: set[str] | None,
    ops: list[dict[str, Any]],
) -> dict[str, Any]:
    """Parse DAE, apply World-Space posing ops across ALL included geometries, then center & ground Z=0."""
    mesh = m3d.parse_dae(dae_path, include_geos, pose_euler_deg=None)
    if not ops:
        return mesh
    if dae_path.suffix.lower() in (".glb", ".gltf"):
        rig = FastSkinnedRig(dae_path, include_geos)
        if not rig.has_skin:
            return mesh
        pos_all, nrm_all = rig.skin_positions_and_normals(ops)
        mesh["positions"] = pos_all
        if nrm_all is not None and len(nrm_all) == len(mesh["normals"]):
            mesh["normals"] = nrm_all
        return mesh
    tree = ET.parse(dae_path)
    root = tree.getroot()
    ns = {"c": root.tag.split("}")[0].strip("{")}
    geo_world_mats = m3d._collect_geo_world_transforms(root, ns)

    skin_by_geo: dict[str, ET.Element] = {}
    for s in root.findall(".//c:library_controllers/c:controller/c:skin", ns):
        gid = s.attrib.get("source", "").lstrip("#")
        if gid:
            skin_by_geo[gid] = s

    posed_positions: list[np.ndarray] = []
    new_nrm = mesh["normals"].copy()
    tri_pos = mesh["tri_pos"]
    tri_nrm = mesh["tri_nrm"]
    pos_offset = 0

    for geo in root.findall(".//c:library_geometries/c:geometry", ns):
        gname = geo.attrib.get("name", geo.attrib.get("id", "mesh"))
        if include_geos is not None and gname not in include_geos:
            continue
        mesh_el = geo.find("c:mesh", ns)
        if mesh_el is None:
            continue
        sources = {}
        for src in mesh_el.findall("c:source", ns):
            fa = src.find("c:float_array", ns)
            acc = src.find("c:technique_common/c:accessor", ns)
            if fa is not None and fa.text:
                stride = int(acc.attrib.get("stride", "3")) if acc is not None else 3
                sources[src.attrib["id"]] = np.fromstring(fa.text, sep=" ", dtype=np.float32).reshape(-1, stride)
        verts_el = mesh_el.find("c:vertices", ns)
        pos_raw = sources[verts_el.find("c:input[@semantic='POSITION']", ns).attrib["source"].lstrip("#")][:, :3]
        n_v = len(pos_raw)
        gid = geo.attrib["id"]

        if gid in skin_by_geo:
            # Extract local triangle slice referencing [pos_offset, pos_offset + n_v)
            in_g = (tri_pos >= pos_offset) & (tri_pos < pos_offset + n_v)
            local_tp = np.where(in_g, tri_pos - pos_offset, -1)
            local_tn = np.where(in_g, tri_nrm, -1)
            p_posed, new_nrm = apply_world_pose_ops(dae_path, gid, pos_raw, new_nrm, local_tp, local_tn, ops)
            posed_positions.append(p_posed)
        else:
            M_w = geo_world_mats.get(gid, np.eye(4, dtype=np.float64))
            pos_h = np.concatenate([pos_raw.astype(np.float64), np.ones((n_v, 1), dtype=np.float64)], axis=1)
            posed_positions.append((pos_h @ M_w.T)[:, :3].astype(np.float32))
        pos_offset += n_v

    pos_all = np.vstack(posed_positions).astype(np.float32) * 0.01
    bmin, bmax = pos_all.min(axis=0), pos_all.max(axis=0)
    cxy = 0.5 * (bmin[:2] + bmax[:2])
    pos_all[:, 0] -= cxy[0]
    pos_all[:, 1] -= cxy[1]
    pos_all[:, 2] -= bmin[2]
    mesh["positions"] = pos_all
    mesh["normals"] = new_nrm
    return mesh


class FastSkinnedRig:
    """Pre-parsed multi-geometry Collada rig for ~4ms vectorized vertex skinning during Step B."""

    def __init__(self, dae_path: Path, include_geos: set[str] | None) -> None:
        self.dae_path = dae_path
        self.include_geos = include_geos
        self.is_glb = dae_path.suffix.lower() in (".glb", ".gltf")
        self.base_mesh = m3d.parse_dae(dae_path, include_geos, pose_euler_deg=None)

        if self.is_glb:
            from load_glb import load_glb_rig_data

            gdata = load_glb_rig_data(dae_path, include_geos)
            self.nodes = gdata["nodes"]
            self.joint_names_all = gdata["joint_names_all"]
            self.parts = gdata["parts"]
            self.has_skin = gdata["has_skin"]
            self.key_to_node = {}
            for idx, (_, name, sid, _) in enumerate(self.nodes):
                if sid:
                    self.key_to_node[sid] = idx
                if name:
                    self.key_to_node[name] = idx
            return

        tree = ET.parse(dae_path)
        root = tree.getroot()
        ns = {"c": root.tag.split("}")[0].strip("{")}
        geo_world_mats = m3d._collect_geo_world_transforms(root, ns)

        self.nodes: list[tuple[int, str, str, np.ndarray]] = []
        self.joint_names_all: list[str] = []

        def walk(el: ET.Element, parent_idx: int) -> None:
            idx = len(self.nodes)
            name = el.attrib.get("name", "")
            sid = el.attrib.get("sid", "")
            self.nodes.append((parent_idx, name, sid, _node_local_matrix(el)))
            if el.attrib.get("type") == "JOINT" and name:
                self.joint_names_all.append(name)
            for ch in el.findall("c:node", ns):
                walk(ch, idx)

        for vs in root.findall(".//c:library_visual_scenes/c:visual_scene", ns):
            for n in vs.findall("c:node", ns):
                walk(n, -1)

        self.key_to_node: dict[str, int] = {}
        for idx, (_, name, sid, _) in enumerate(self.nodes):
            if sid:
                self.key_to_node[sid] = idx
            if name:
                self.key_to_node[name] = idx

        skin_by_geo: dict[str, ET.Element] = {}
        for s in root.findall(".//c:library_controllers/c:controller/c:skin", ns):
            gid = s.attrib.get("source", "").lstrip("#")
            if gid:
                skin_by_geo[gid] = s

        # Build per-geometry skinning descriptors matching parse_dae's exact vertex concatenation order
        self.parts: list[dict[str, Any]] = []
        self.has_skin = False
        for geo in root.findall(".//c:library_geometries/c:geometry", ns):
            gname = geo.attrib.get("name", geo.attrib.get("id", "mesh"))
            if include_geos is not None and gname not in include_geos:
                continue
            mesh_el = geo.find("c:mesh", ns)
            if mesh_el is None:
                continue
            sources = {}
            for src in mesh_el.findall("c:source", ns):
                fa = src.find("c:float_array", ns)
                acc = src.find("c:technique_common/c:accessor", ns)
                if fa is not None and fa.text:
                    stride = int(acc.attrib.get("stride", "3")) if acc is not None else 3
                    sources[src.attrib["id"]] = np.fromstring(fa.text, sep=" ", dtype=np.float32).reshape(-1, stride)
            verts_el = mesh_el.find("c:vertices", ns)
            pos_raw = sources[verts_el.find("c:input[@semantic='POSITION']", ns).attrib["source"].lstrip("#")][:, :3].astype(np.float64)
            pos_h = np.concatenate([pos_raw, np.ones((len(pos_raw), 1), dtype=np.float64)], axis=1)
            gid = geo.attrib["id"]
            skin = skin_by_geo.get(gid)

            if skin is None:
                self.parts.append({
                    "has_skin": False,
                    "pos_h": pos_h,
                    "scene_M": geo_world_mats.get(gid, np.eye(4, dtype=np.float64)),
                })
                continue

            self.has_skin = True
            bsm_el = skin.find("c:bind_shape_matrix", ns)
            BSM = (
                np.array([float(x) for x in bsm_el.text.split()], dtype=np.float64).reshape(4, 4)
                if (bsm_el is not None and bsm_el.text)
                else np.eye(4, dtype=np.float64)
            )
            skin_sources = {s.attrib["id"]: s for s in skin.findall("c:source", ns)}
            skin_joint_keys: list[str] = []
            inv_bind_mats = np.zeros((0, 4, 4), dtype=np.float64)
            for inp in skin.find("c:joints", ns).findall("c:input", ns):
                sem = inp.attrib["semantic"]
                src = skin_sources[inp.attrib["source"].lstrip("#")]
                if sem == "JOINT":
                    na = src.find("c:Name_array", ns)
                    if na is None:
                        na = src.find("c:IDREF_array", ns)
                    skin_joint_keys = na.text.split()
                elif sem == "INV_BIND_MATRIX":
                    inv_bind_mats = np.fromstring(src.find("c:float_array", ns).text, sep=" ", dtype=np.float64).reshape(-1, 4, 4)

            skin_node_indices = [self.key_to_node.get(k, -1) for k in skin_joint_keys]
            inv_bind_bsm = np.einsum("jik,kl->jil", inv_bind_mats, BSM)

            vw_el = skin.find("c:vertex_weights", ns)
            j_off, w_off, w_src_id = 0, 1, None
            for inp in vw_el.findall("c:input", ns):
                if inp.attrib["semantic"] == "JOINT":
                    j_off = int(inp.attrib["offset"])
                elif inp.attrib["semantic"] == "WEIGHT":
                    w_off = int(inp.attrib["offset"])
                    w_src_id = inp.attrib["source"].lstrip("#")
            weights_arr = np.fromstring(skin_sources[w_src_id].find("c:float_array", ns).text, sep=" ", dtype=np.float64)
            vcount = np.fromstring(vw_el.find("c:vcount", ns).text, sep=" ", dtype=np.int32)
            v_pairs = np.fromstring(vw_el.find("c:v", ns).text, sep=" ", dtype=np.int32)

            n_v = len(pos_raw)
            max_inf = max(int(vcount.max()), 1)
            vw_j = np.zeros((n_v, max_inf), dtype=np.int32)
            vw_w = np.zeros((n_v, max_inf), dtype=np.float64)
            cur = 0
            for vi in range(n_v):
                cnt = int(vcount[vi])
                ws = 0.0
                for k in range(cnt):
                    ji, wi = int(v_pairs[cur + j_off]), int(v_pairs[cur + w_off])
                    cur += 2
                    w = float(weights_arr[wi])
                    if ji >= 0 and w > 0.0:
                        vw_j[vi, k] = ji
                        vw_w[vi, k] = w
                        ws += w
                if ws > 1e-8:
                    vw_w[vi] /= ws

            self.parts.append({
                "has_skin": True,
                "pos_h": pos_h,
                "skin_joint_keys": skin_joint_keys,
                "skin_node_indices": skin_node_indices,
                "inv_bind_bsm": inv_bind_bsm,
                "vw_j": vw_j,
                "vw_w": vw_w,
            })
        self.last_world_mats: list[np.ndarray] = []

    def discover_chains(self) -> dict[str, list[str]]:
        def sorted_prefix(pref: str) -> list[str]:
            matches = []
            for jn in self.joint_names_all:
                m = re.match(rf"^{pref}(\d+)$", jn)
                if m:
                    matches.append((int(m.group(1)), jn))
            matches.sort()
            return [jn for _, jn in matches]

        return {
            "waist": ["Waist"] if "Waist" in self.joint_names_all else [],
            "spine": sorted_prefix("Spine"),
            "tail": sorted_prefix("Tail"),
            "larm": ["LArm"] if "LArm" in self.joint_names_all else [],
            "head": ["Head"] if "Head" in self.joint_names_all else [],
            "lfeeler_a": ["LFeelerA1"] if "LFeelerA1" in self.joint_names_all else [],
        }

    def classify_vertex_groups(self) -> dict[str, np.ndarray]:
        sid_to_name = {sid: name for _, name, sid, _ in self.nodes if sid and name}
        crests_all: list[np.ndarray] = []
        arms_all: list[np.ndarray] = []
        for part in self.parts:
            n_v = len(part["pos_h"])
            if not part["has_skin"]:
                crests_all.append(np.zeros(n_v, dtype=bool))
                arms_all.append(np.zeros(n_v, dtype=bool))
                continue
            dom_j = part["vw_j"][np.arange(n_v), np.argmax(part["vw_w"], axis=1)]
            keys = part["skin_joint_keys"]
            names = [sid_to_name.get(keys[j], keys[j]) for j in dom_j]
            crests_all.append(np.array([n in ("LFeelerA1", "RFeelerA1") for n in names], dtype=bool))
            arms_all.append(np.array(["Arm" in n for n in names], dtype=bool))
        return {
            "crests": np.concatenate(crests_all) if crests_all else np.zeros(0, dtype=bool),
            "arms": np.concatenate(arms_all) if arms_all else np.zeros(0, dtype=bool),
        }

    def skin_positions(self, ops: list[dict[str, Any]]) -> np.ndarray:
        joint_world_rots = _expand_world_ops(ops)
        world_mats = [np.eye(4, dtype=np.float64)] * len(self.nodes)
        for idx, (pidx, name, _, local_M) in enumerate(self.nodes):
            pM = world_mats[pidx] if pidx >= 0 else np.eye(4, dtype=np.float64)
            wM = pM @ local_M
            if name in joint_world_rots:
                R_cur = wM[:3, :3]
                R_w = np.eye(3, dtype=np.float64)
                for (ax, ay, az), deg in joint_world_rots[name]:
                    R_w = _rot_axis_angle(ax, ay, az, deg)[:3, :3] @ R_w
                delta = np.eye(4, dtype=np.float64)
                try:
                    delta[:3, :3] = np.linalg.inv(R_cur) @ R_w @ R_cur
                except np.linalg.LinAlgError:
                    delta[:3, :3] = R_cur.T @ R_w @ R_cur
                wM = pM @ (local_M @ delta)
            world_mats[idx] = wM
        self.last_world_mats = world_mats

        part_pos: list[np.ndarray] = []
        for part in self.parts:
            if not part["has_skin"]:
                p = (part["pos_h"] @ part["scene_M"].T)[:, :3].astype(np.float32)
                part_pos.append(p)
                continue
            s_idx = part["skin_node_indices"]
            inv_b = part["inv_bind_bsm"]
            skin_mats = np.empty((len(s_idx), 4, 4), dtype=np.float64)
            for j, nidx in enumerate(s_idx):
                skin_mats[j] = (world_mats[nidx] @ inv_b[j]) if nidx >= 0 else np.eye(4)
            blended = np.einsum("vk,vkij->vij", part["vw_w"], skin_mats[part["vw_j"]])
            p = np.einsum("vij,vj->vi", blended, part["pos_h"])[:, :3].astype(np.float32)
            part_pos.append(p)

        pos = np.vstack(part_pos)
        bmin, bmax = pos.min(axis=0), pos.max(axis=0)
        if self.is_glb:
            ext = float(np.max(bmax - bmin))
            if ext > 1e-6:
                pos = pos / ext
            bmin, bmax = pos.min(axis=0), pos.max(axis=0)
        else:
            pos = pos * 0.01
            bmin, bmax = pos.min(axis=0), pos.max(axis=0)
        cxy = 0.5 * (bmin[:2] + bmax[:2])
        pos[:, 0] -= cxy[0]
        pos[:, 1] -= cxy[1]
        pos[:, 2] -= bmin[2]
        return pos

    def skin_positions_and_normals(self, ops: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray | None]:
        """Skin both positions and normals (inverse-transpose of blended 3x3) for GLB/DAE final export."""
        pos = self.skin_positions(ops)
        world_mats = self.last_world_mats
        part_nrm: list[np.ndarray] = []
        for part in self.parts:
            n_raw = part.get("nrm_raw")
            if n_raw is None:
                return pos, None
            if not part["has_skin"]:
                R3 = part["scene_M"][:3, :3]
                try:
                    R3_it = np.linalg.inv(R3).T
                except np.linalg.LinAlgError:
                    R3_it = R3
                n_w = (n_raw @ R3_it.T).astype(np.float32)
                part_nrm.append(n_w)
                continue
            s_idx = part["skin_node_indices"]
            inv_b = part["inv_bind_bsm"]
            skin_mats = np.empty((len(s_idx), 4, 4), dtype=np.float64)
            for j, nidx in enumerate(s_idx):
                skin_mats[j] = (world_mats[nidx] @ inv_b[j]) if nidx >= 0 else np.eye(4)
            blended = np.einsum("vk,vkij->vij", part["vw_w"], skin_mats[part["vw_j"]])
            B3 = blended[:, :3, :3]
            try:
                B3_it = np.transpose(np.linalg.inv(B3), (0, 2, 1))
            except np.linalg.LinAlgError:
                B3_it = B3
            n_w = np.einsum("vij,vj->vi", B3_it, n_raw).astype(np.float32)
            part_nrm.append(n_w)
        nrm = np.vstack(part_nrm).astype(np.float32)
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(lens > 1e-8, nrm / np.maximum(lens, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        return pos, nrm

    def head_is_upright(self) -> bool:
        h_idx = self.key_to_node.get("Head", -1)
        w_idx = self.key_to_node.get("Waist", -1)
        if h_idx < 0 or w_idx < 0:
            return True
        h_M = self.last_world_mats[h_idx]
        w_M = self.last_world_mats[w_idx]
        zs = [float(m[2, 3]) for m in self.last_world_mats]
        z_margin = 0.03 * max(max(zs) - min(zs), 1e-3)
        hx = h_M[:3, 0]
        hx_z = float(hx[2] / max(float(np.linalg.norm(hx)), 1e-8))
        return (float(h_M[2, 3]) > float(w_M[2, 3]) + z_margin) and (hx_z > 0.35)


def fit_center_64(mask_bin: np.ndarray, grid: int = 64) -> np.ndarray:
    ys, xs = np.where(mask_bin)
    if len(ys) == 0:
        return np.zeros((grid, grid), dtype=bool)
    crop = mask_bin[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    ch, cw = crop.shape
    sc = (grid - 4) / max(ch, cw)
    nh, nw = max(1, int(round(ch * sc))), max(1, int(round(cw * sc)))
    res = zoom(crop.astype(np.float32), (nh / ch, nw / cw), order=1)[:nh, :nw] > 0.45
    out = np.zeros((grid, grid), dtype=bool)
    oy, ox = (grid - nh) // 2, (grid - nw) // 2
    out[oy : oy + nh, ox : ox + nw] = res
    return out


def eval_pose_chamfer(
    pos: np.ndarray,
    tri_pos: np.ndarray,
    az_deg: float,
    el_deg: float,
    target_64: np.ndarray,
    edt_target: np.ndarray,
    asp_2d: float,
) -> dict[str, float]:
    """Vectorized 64x64 Chamfer + IoU + Aspect similarity evaluator (~2ms)."""
    grid = 64
    right, up, cam_dir = m3d.build_camera_basis(az_deg, el_deg)
    R = np.stack([right, up, cam_dir], axis=0)
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    pos_cam = (pos - center) @ R.T

    xmin, ymin = float(pos_cam[:, 0].min()), float(pos_cam[:, 1].min())
    xmax, ymax = float(pos_cam[:, 0].max()), float(pos_cam[:, 1].max())
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    scale = (grid - 4) / span

    v0, v1, v2 = pos_cam[tri_pos[:, 0], :2], pos_cam[tri_pos[:, 1], :2], pos_cam[tri_pos[:, 2], :2]
    pts = np.concatenate([pos_cam[:, :2], 0.5 * (v0 + v1), 0.5 * (v1 + v2), 0.5 * (v2 + v0), (v0 + v1 + v2) / 3.0], axis=0)
    px = np.clip(np.floor((pts[:, 0] - cx) * scale + 0.5 * grid).astype(np.int32), 0, grid - 1)
    py = np.clip(np.floor(0.5 * grid - (pts[:, 1] - cy) * scale).astype(np.int32), 0, grid - 1)

    mask_3d = np.zeros((grid, grid), dtype=bool)
    mask_3d[py, px] = True
    mask_3d = binary_fill_holes(binary_closing(mask_3d, iterations=1))

    ys3, xs3 = np.where(mask_3d)
    if len(ys3) == 0:
        return {"loss": 999.0, "chamfer": 99.0, "iou": 0.0, "asp_sim": 0.0, "log_asp": 9.9, "fg_cov": 0.0}

    asp_3d = (xs3.max() - xs3.min() + 1) / max(ys3.max() - ys3.min() + 1, 1)
    log_asp = abs(math.log(max(asp_3d, 1e-4) / max(asp_2d, 1e-4)))
    asp_sim = math.exp(-log_asp)

    edt_3d = distance_transform_edt(~mask_3d)
    chamfer = 0.5 * (float(edt_target[mask_3d].mean()) + float(edt_3d[target_64].mean()))
    inter = int((mask_3d & target_64).sum())
    union = int((mask_3d | target_64).sum())
    iou = inter / max(union, 1)
    loss = chamfer - 5.0 * iou + 3.5 * log_asp
    return {
        "loss": round(loss, 4),
        "chamfer": round(chamfer, 3),
        "iou": round(iou, 4),
        "asp_sim": round(asp_sim, 4),
        "log_asp": round(log_asp, 4),
        "fg_cov": round(float(mask_3d.mean()), 4),
    }


def _eval_masked_outside_loss(
    pos: np.ndarray,
    vert_mask: np.ndarray,
    az_deg: float,
    el_deg: float,
    edt_full: np.ndarray,
    grid: int = 64,
) -> float:
    right, up, cam_dir = m3d.build_camera_basis(az_deg, el_deg)
    R = np.stack([right, up, cam_dir], axis=0)
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    pos_cam_all = (pos - center) @ R.T
    xmin, ymin = float(pos_cam_all[:, 0].min()), float(pos_cam_all[:, 1].min())
    xmax, ymax = float(pos_cam_all[:, 0].max()), float(pos_cam_all[:, 1].max())
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    scale = (grid - 4) / max(xmax - xmin, ymax - ymin, 1e-6)

    sub = pos_cam_all[vert_mask]
    px = np.clip(np.floor((sub[:, 0] - cx) * scale + 0.5 * grid).astype(np.int32), 0, grid - 1)
    py = np.clip(np.floor(0.5 * grid - (sub[:, 1] - cy) * scale).astype(np.int32), 0, grid - 1)
    m = np.zeros((grid, grid), dtype=bool)
    m[py, px] = True
    m = binary_closing(m, iterations=1)
    return float(edt_full[m].mean()) if np.any(m) else 999.0


def sweep_camera_bounded(
    pos: np.ndarray,
    tri_pos: np.ndarray,
    valid_2d: np.ndarray,
    view: str,
) -> dict[str, Any]:
    """Step A: Zero-token bounded Gen 5 3/4 camera sweep (front [+12..+48], back [-160..-122])."""
    ys2, xs2 = np.where(valid_2d)
    asp_2d = (xs2.max() - xs2.min() + 1) / max(ys2.max() - ys2.min() + 1, 1)
    target_64 = fit_center_64(valid_2d, grid=64)
    edt_t = distance_transform_edt(~target_64)

    az_range = FRONT_AZ_RANGE if view == "front" else BACK_AZ_RANGE
    best: dict[str, Any] = {"loss": 999.0, "az": 28.0 if view == "front" else -146.0, "el": 12.0}
    for az in az_range:
        for el in EL_CANDIDATES:
            m = eval_pose_chamfer(pos, tri_pos, float(az), el, target_64, edt_t, asp_2d)
            if m["loss"] < best["loss"]:
                best = {"az": float(az), "el": float(el), **m}
    best["pose_mismatch"] = bool((best["log_asp"] > 0.45) or (best["fg_cov"] < 0.08) or (best["iou"] < 0.42))
    return best


def _generate_24_cube_rotations() -> list[tuple[str, np.ndarray]]:
    """Return all 24 right-handed 90°-multiple 3x3 rotations (octahedral group O, det=+1)."""
    axes = [
        ("+X", np.array([1.0, 0.0, 0.0])),
        ("-X", np.array([-1.0, 0.0, 0.0])),
        ("+Y", np.array([0.0, 1.0, 0.0])),
        ("-Y", np.array([0.0, -1.0, 0.0])),
        ("+Z", np.array([0.0, 0.0, 1.0])),
        ("-Z", np.array([0.0, 0.0, -1.0])),
    ]
    rots: list[tuple[str, np.ndarray]] = []
    for up_lbl, up_v in axes:
        for fwd_lbl, fwd_v in axes:
            if abs(float(np.dot(up_v, fwd_v))) > 0.5:
                continue
            # Internal convention: +X=left, +Y=back (-Y=front), +Z=up -> right-handed basis [X, Y, Z]
            # R maps input vectors to canonical Z-up (-Y front): rows are [X_in, Y_in, Z_in]
            y_in = -fwd_v
            x_in = np.cross(y_in, up_v)
            R = np.stack([x_in, y_in, up_v], axis=0).astype(np.float64)
            if float(np.linalg.det(R)) > 0.5:
                label = f"up={up_lbl},fwd={fwd_lbl}"
                rots.append((label, R))
    return rots


def apply_root_rotation(mesh: dict[str, Any], R_root: np.ndarray) -> dict[str, Any]:
    """Apply a 3x3 orthogonal rotation to mesh positions & normals, then re-center XY and ground Z=0."""
    out = dict(mesh)
    pos = (mesh["positions"].astype(np.float64) @ R_root.T).astype(np.float32)
    bmin, bmax = pos.min(axis=0), pos.max(axis=0)
    cxy = 0.5 * (bmin[:2] + bmax[:2])
    pos[:, 0] -= cxy[0]
    pos[:, 1] -= cxy[1]
    pos[:, 2] -= bmin[2]
    out["positions"] = pos
    if mesh.get("normals") is not None and len(mesh["normals"]) > 0:
        nrm = (mesh["normals"].astype(np.float64) @ R_root.T).astype(np.float32)
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(lens > 1e-8, nrm / np.maximum(lens, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        out["normals"] = nrm
    return out


def recover_global_orientation(
    mesh: dict[str, Any],
    valid_f: np.ndarray,
    valid_b: np.ndarray,
) -> dict[str, Any]:
    """Step A0: Zero-token global 90°-orientation recovery, triggered ONLY when canonical Step A reports POSE_MISMATCH.

    Evaluates all 24 orthogonal 3D orientations jointly on Front + Back silhouettes and accepts a rotation
    only if it improves joint mean IoU by >= +0.10 AND joint loss by >= 0.50 (preventing false flips on
    upright long-tailed models like Liepard).
    """
    pos0 = mesh["positions"]
    tri_pos = mesh["tri_pos"]
    sw_f0 = sweep_camera_bounded(pos0, tri_pos, valid_f, "front")
    sw_b0 = sweep_camera_bounded(pos0, tri_pos, valid_b, "back")

    if not sw_f0["pose_mismatch"]:
        return {
            "recovered": False,
            "label": "identity",
            "R_root": np.eye(3, dtype=np.float64),
            "front": sw_f0,
            "back": sw_b0,
        }

    # Coarse screen over 24 orthogonal orientations jointly on Front + Back
    ys_f, xs_f = np.where(valid_f)
    asp_f = (xs_f.max() - xs_f.min() + 1) / max(ys_f.max() - ys_f.min() + 1, 1)
    t64_f = fit_center_64(valid_f, grid=64)
    edt_f = distance_transform_edt(~t64_f)

    ys_b, xs_b = np.where(valid_b)
    asp_b = (xs_b.max() - xs_b.min() + 1) / max(ys_b.max() - ys_b.min() + 1, 1)
    t64_b = fit_center_64(valid_b, grid=64)
    edt_b = distance_transform_edt(~t64_b)

    coarse_f_az = (16.0, 28.0, 44.0)
    coarse_b_az = (-156.0, -140.0, -124.0)
    coarse_el = (4.0, 16.0)

    scored: list[tuple[float, str, np.ndarray]] = []
    for label, R in _generate_24_cube_rotations():
        if np.allclose(R, np.eye(3)):
            continue
        pos_r = (pos0.astype(np.float64) @ R.T).astype(np.float32)
        bf = min(
            (eval_pose_chamfer(pos_r, tri_pos, az, el, t64_f, edt_f, asp_f)["loss"] for az in coarse_f_az for el in coarse_el)
        )
        bb = min(
            (eval_pose_chamfer(pos_r, tri_pos, az, el, t64_b, edt_b, asp_b)["loss"] for az in coarse_b_az for el in coarse_el)
        )
        scored.append((0.5 * (bf + bb), label, R))

    scored.sort(key=lambda x: x[0])

    # Full Step A refinement on top-3 candidates
    base_iou = 0.5 * (sw_f0["iou"] + sw_b0["iou"])
    base_loss = 0.5 * (sw_f0["loss"] + sw_b0["loss"])
    best_cand: dict[str, Any] | None = None
    best_joint_loss = base_loss

    for _, label, R in scored[:3]:
        pos_r = (pos0.astype(np.float64) @ R.T).astype(np.float32)
        sf = sweep_camera_bounded(pos_r, tri_pos, valid_f, "front")
        sb = sweep_camera_bounded(pos_r, tri_pos, valid_b, "back")
        j_iou = 0.5 * (sf["iou"] + sb["iou"])
        j_loss = 0.5 * (sf["loss"] + sb["loss"])
        if (
            j_iou >= base_iou + 0.10
            and j_loss <= base_loss - 0.50
            and sf["iou"] >= sw_f0["iou"] + 0.05
            and sb["iou"] >= sw_b0["iou"] - 0.02
            and j_loss < best_joint_loss
        ):
            best_joint_loss = j_loss
            best_cand = {"recovered": True, "label": label, "R_root": R, "front": sf, "back": sb}

    if best_cand is not None:
        return best_cand
    return {
        "recovered": False,
        "label": "identity",
        "R_root": np.eye(3, dtype=np.float64),
        "front": sw_f0,
        "back": sw_b0,
    }


def _solve_single_view_ops(
    rig: FastSkinnedRig,
    tri_pos: np.ndarray,
    chains: dict[str, list[str]],
    vgroups: dict[str, np.ndarray],
    valid_2d: np.ndarray,
    az_cur: float,
    el_cur: float,
) -> list[dict[str, Any]]:
    """Run 5-stage Hybrid Kinematic Solver (Global Core/Head/Tail + Masked Crests/Arms) for one 2D view."""
    ys2, xs2 = np.where(valid_2d)
    asp_2d = (xs2.max() - xs2.min() + 1) / max(ys2.max() - ys2.min() + 1, 1)
    target_64 = fit_center_64(valid_2d, grid=64)
    edt_full = distance_transform_edt(~target_64)

    ops: list[dict[str, Any]] = []

    # 1. Global Core (Waist + Spine) with head_is_upright guard
    w_best_deg, s_best_deg = 0.0, 0.0
    if chains["waist"] and chains["spine"]:
        sp_end = chains["spine"][min(2, len(chains["spine"]) - 1)]
        best_s1 = (999.0, 0.0, 0.0)
        for w_deg in (-60, -30, 0, 30, 60, 75, 90):
            for s_deg in (-90, -75, -60, -45, -30, 0, 30):
                cand = [
                    {"op": "world_rot", "joint": "Waist", "axis": "X", "deg": float(w_deg)},
                    {"op": "bend_chain", "joints": [chains["spine"][0], sp_end], "axis": "X", "total_deg": float(s_deg)},
                ]
                pos_c = rig.skin_positions(cand)
                if not rig.head_is_upright():
                    continue
                m = eval_pose_chamfer(pos_c, tri_pos, az_cur, el_cur, target_64, edt_full, asp_2d)
                if m["loss"] < best_s1[0]:
                    best_s1 = (m["loss"], float(w_deg), float(s_deg))
        w_best_deg, s_best_deg = best_s1[1], best_s1[2]
        ops.extend([
            {"op": "world_rot", "joint": "Waist", "axis": "X", "deg": w_best_deg},
            {"op": "bend_chain", "joints": [chains["spine"][0], sp_end], "axis": "X", "total_deg": s_best_deg},
        ])

    # 2. Global Head Pitch (auto-level residual pitch + sweep)
    if chains["head"]:
        res_p = -(w_best_deg + s_best_deg)
        best_hd = (999.0, res_p)
        for h_off in (-30, -20, -10, 0, 10, 20):
            h_deg = res_p + float(h_off)
            cand = ops + [{"op": "world_rot", "joint": "Head", "axis": "X", "deg": h_deg}]
            pos_c = rig.skin_positions(cand)
            if not rig.head_is_upright():
                continue
            m = eval_pose_chamfer(pos_c, tri_pos, az_cur, el_cur, target_64, edt_full, asp_2d)
            score = m["loss"] + 0.002 * abs(h_off + 15.0)
            if score < best_hd[0]:
                best_hd = (score, h_deg)
        ops.append({"op": "world_rot", "joint": "Head", "axis": "X", "deg": best_hd[1]})

    # 3. Masked Isolated Small Appendages (Crests + Arms ONLY)
    if chains["lfeeler_a"] and np.any(vgroups["crests"]):
        best_cr = (999.0, 0.0)
        for f_deg in (-50, -35, -20, -10, 0):
            cand = ops + [{"op": "mirror_lr", "left_joint": "LFeelerA1", "axis": "X", "deg": float(f_deg)}]
            loss = _eval_masked_outside_loss(rig.skin_positions(cand), vgroups["crests"], az_cur, el_cur, edt_full)
            if loss < best_cr[0]:
                best_cr = (loss, float(f_deg))
        if best_cr[1] != 0.0:
            ops.append({"op": "mirror_lr", "left_joint": "LFeelerA1", "axis": "X", "deg": best_cr[1]})

    if chains["larm"] and np.any(vgroups["arms"]):
        best_arm = (999.0, 0.0, 0.0)
        for az_a in (-130, -110, -90, 0, 90, 110, 130):
            for ay_a in (-45, 0, 45):
                cand = ops + [
                    {"op": "mirror_lr", "left_joint": "LArm", "axis": "Z", "deg": float(az_a)},
                    {"op": "mirror_lr", "left_joint": "LArm", "axis": "Y", "deg": float(ay_a)},
                ]
                loss = _eval_masked_outside_loss(rig.skin_positions(cand), vgroups["arms"], az_cur, el_cur, edt_full)
                if loss < best_arm[0]:
                    best_arm = (loss, float(az_a), float(ay_a))
        ops.extend([
            {"op": "mirror_lr", "left_joint": "LArm", "axis": "Z", "deg": best_arm[1]},
            {"op": "mirror_lr", "left_joint": "LArm", "axis": "Y", "deg": best_arm[2]},
        ])

    # 4 & 5. Global Tail Base + Tail Tip (capped ±90° to prevent twist artifacts)
    t_chain = chains["tail"]
    if len(t_chain) >= 4:
        mid = len(t_chain) // 2
        best_tb = (999.0, 0.0, 0.0)
        for tz in (-240, -180, -120, -60, 0, 60, 120, 180, 240):
            for tx in (-45, 0, 45):
                cand = ops + [
                    {"op": "bend_chain", "joints": [t_chain[0], t_chain[mid - 1]], "axis": "Z", "total_deg": float(tz)},
                    {"op": "bend_chain", "joints": [t_chain[0], t_chain[mid - 1]], "axis": "X", "total_deg": float(tx)},
                ]
                m = eval_pose_chamfer(rig.skin_positions(cand), tri_pos, az_cur, el_cur, target_64, edt_full, asp_2d)
                if m["loss"] < best_tb[0]:
                    best_tb = (m["loss"], float(tz), float(tx))
        ops.extend([
            {"op": "bend_chain", "joints": [t_chain[0], t_chain[mid - 1]], "axis": "Z", "total_deg": best_tb[1]},
            {"op": "bend_chain", "joints": [t_chain[0], t_chain[mid - 1]], "axis": "X", "total_deg": best_tb[2]},
        ])

        best_tt = (999.0, "X", 0.0)
        for ax in ("X", "Y", "Z"):
            for deg in (-90, -60, -30, 0, 30, 60, 90):
                cand = ops + [{"op": "bend_chain", "joints": [t_chain[mid], t_chain[-1]], "axis": ax, "total_deg": float(deg)}]
                m = eval_pose_chamfer(rig.skin_positions(cand), tri_pos, az_cur, el_cur, target_64, edt_full, asp_2d)
                if m["loss"] < best_tt[0]:
                    best_tt = (m["loss"], ax, float(deg))
        ops.append({"op": "bend_chain", "joints": [t_chain[mid], t_chain[-1]], "axis": best_tt[1], "total_deg": best_tt[2]})

    return ops


def solve_hybrid_pose(
    dae_path: Path,
    include_geos: set[str] | None,
    valid_2d_front: np.ndarray,
    valid_2d_back: np.ndarray,
) -> dict[str, Any]:
    """Step B Hybrid: 6-stage Zero-Token Progressive Solver (Global Macro + Masked Limbs/Crests).

    If the Back sprite has a divergent 2D pose (back IoU < 0.42 after Front posing),
    automatically runs a dedicated Back Step B pass and keeps it only if IoU improves by > +0.03.
    """
    rig = FastSkinnedRig(dae_path, include_geos)
    tri_pos = rig.base_mesh["tri_pos"]
    if not rig.has_skin:
        cam_f = sweep_camera_bounded(rig.base_mesh["positions"], tri_pos, valid_2d_front, "front")
        cam_b = sweep_camera_bounded(rig.base_mesh["positions"], tri_pos, valid_2d_back, "back")
        return {"ops": [], "ops_back": [], "camera_front": cam_f, "camera_back": cam_b}

    chains = rig.discover_chains()
    vgroups = rig.classify_vertex_groups()

    ops = _solve_single_view_ops(rig, tri_pos, chains, vgroups, valid_2d_front, 28.0, 12.0)

    # 6. Final Bounded Camera Sweep (Front & Back)
    pos_final = rig.skin_positions(ops)
    cam_f = sweep_camera_bounded(pos_final, tri_pos, valid_2d_front, "front")
    cam_b = sweep_camera_bounded(pos_final, tri_pos, valid_2d_back, "back")

    ops_back: list[dict[str, Any]] = []
    if cam_b["iou"] < 0.42:
        cand_ops_b = _solve_single_view_ops(rig, tri_pos, chains, vgroups, valid_2d_back, -146.0, 12.0)
        pos_b = rig.skin_positions(cand_ops_b)
        cam_b2 = sweep_camera_bounded(pos_b, tri_pos, valid_2d_back, "back")
        if cam_b2["iou"] > cam_b["iou"] + 0.03:
            ops_back = cand_ops_b
            cam_b = cam_b2

    return {"ops": ops, "ops_back": ops_back, "camera_front": cam_f, "camera_back": cam_b}
