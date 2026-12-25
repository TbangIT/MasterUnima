#!/usr/bin/env python3
"""Pure-Python Collada (.DAE) Linear Blend Skinning (LBS) poser.

Allows posing rigged 3DS X/Y models (e.g. Serperior's straight vertical T-pose)
into their Gen 5 BW battle idle pose without Blender, preserving exact vertex
normals and multi-material topology.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def _rot_axis_angle(ax: float, ay: float, az: float, deg: float) -> np.ndarray:
    r = math.radians(deg)
    v = np.array([ax, ay, az], dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12 or abs(deg) < 1e-9:
        return np.eye(4, dtype=np.float64)
    x, y, z = v / n
    c, s = math.cos(r), math.sin(r)
    t = 1.0 - c
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
    return M


def _euler_xyz_mat(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Local XYZ intrinsic rotation matrix (4x4)."""
    M = np.eye(4, dtype=np.float64)
    if abs(rz_deg) > 1e-9:
        M = M @ _rot_axis_angle(0.0, 0.0, 1.0, rz_deg)
    if abs(ry_deg) > 1e-9:
        M = M @ _rot_axis_angle(0.0, 1.0, 0.0, ry_deg)
    if abs(rx_deg) > 1e-9:
        M = M @ _rot_axis_angle(1.0, 0.0, 0.0, rx_deg)
    return M


def _node_local_matrix(el: ET.Element) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    for ch in el:
        tag = ch.tag.split("}")[-1]
        if not ch.text:
            continue
        if tag == "matrix":
            vals = [float(x) for x in ch.text.split()]
            M = M @ np.array(vals, dtype=np.float64).reshape(4, 4)
        elif tag == "translate":
            tx, ty, tz = [float(x) for x in ch.text.split()]
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [tx, ty, tz]
            M = M @ T
        elif tag == "rotate":
            ax, ay, az, deg = [float(x) for x in ch.text.split()]
            M = M @ _rot_axis_angle(ax, ay, az, deg)
        elif tag == "scale":
            sx, sy, sz = [float(x) for x in ch.text.split()]
            M = M @ np.diag([sx, sy, sz, 1.0])
    return M


def apply_dae_skin_pose(
    dae_path: Path,
    geo_id: str,
    positions: np.ndarray,
    normals: np.ndarray,
    tri_pos: np.ndarray,
    tri_nrm: np.ndarray,
    pose_euler_deg: Dict[str, Tuple[float, float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Collada LBS pose to positions (V, 3) and vertex normals (N, 3) in raw DAE units.

    `pose_euler_deg` maps joint name (or sid) -> (rx_deg, ry_deg, rz_deg) applied in the
    joint's local frame after its bind transform.
    """
    tree = ET.parse(dae_path)
    root = tree.getroot()
    ns_uri = root.tag.split("}")[0].strip("{")
    ns = {"c": ns_uri}

    # Find matching <skin source="#geo_id">
    target_skin = None
    for skin in root.findall(".//c:library_controllers/c:controller/c:skin", ns):
        if skin.attrib.get("source", "").lstrip("#") == geo_id:
            target_skin = skin
            break
    if target_skin is None:
        raise ValueError(f"No skin controller found for geometry #{geo_id} in {dae_path}")

    # Bind shape matrix
    bsm_el = target_skin.find("c:bind_shape_matrix", ns)
    if bsm_el is not None and bsm_el.text:
        BSM = np.array([float(x) for x in bsm_el.text.split()], dtype=np.float64).reshape(4, 4)
    else:
        BSM = np.eye(4, dtype=np.float64)

    # Parse skin sources
    skin_sources: Dict[str, ET.Element] = {
        s.attrib["id"]: s for s in target_skin.findall("c:source", ns)
    }

    joints_el = target_skin.find("c:joints", ns)
    joint_names: list[str] = []
    inv_bind_mats: np.ndarray = np.zeros((0, 4, 4), dtype=np.float64)
    for inp in joints_el.findall("c:input", ns):
        sem = inp.attrib["semantic"]
        src = skin_sources[inp.attrib["source"].lstrip("#")]
        if sem == "JOINT":
            na = src.find("c:Name_array", ns)
            if na is None:
                na = src.find("c:IDREF_array", ns)
            joint_names = na.text.split()
        elif sem == "INV_BIND_MATRIX":
            fa = src.find("c:float_array", ns)
            inv_bind_mats = np.fromstring(fa.text, sep=" ", dtype=np.float64).reshape(-1, 4, 4)

    # Walk visual_scene to compute posed world matrices for every joint (indexed by sid & name)
    posed_world_by_key: Dict[str, np.ndarray] = {}

    def walk(el: ET.Element, parent_M: np.ndarray) -> None:
        local_M = _node_local_matrix(el)
        name = el.attrib.get("name", "")
        sid = el.attrib.get("sid", "")
        rot_tuple = pose_euler_deg.get(name) or pose_euler_deg.get(sid)
        if rot_tuple is not None:
            local_M = local_M @ _euler_xyz_mat(*rot_tuple)
        world_M = parent_M @ local_M
        if sid:
            posed_world_by_key[sid] = world_M
        if name:
            posed_world_by_key[name] = world_M
        for ch in el.findall("c:node", ns):
            walk(ch, world_M)

    for vs in root.findall(".//c:library_visual_scenes/c:visual_scene", ns):
        for n in vs.findall("c:node", ns):
            walk(n, np.eye(4, dtype=np.float64))

    # Build per-joint skinning matrix M_j = World_posed_j @ InvBind_j @ BSM
    n_joints = len(joint_names)
    skin_mats = np.zeros((n_joints, 4, 4), dtype=np.float64)
    for j, jkey in enumerate(joint_names):
        W_j = posed_world_by_key.get(jkey)
        if W_j is None:
            skin_mats[j] = np.eye(4, dtype=np.float64)
        else:
            skin_mats[j] = W_j @ inv_bind_mats[j] @ BSM

    # Parse vertex_weights
    vw_el = target_skin.find("c:vertex_weights", ns)
    w_src_id = None
    j_off = 0
    w_off = 1
    for inp in vw_el.findall("c:input", ns):
        sem = inp.attrib["semantic"]
        off = int(inp.attrib["offset"])
        if sem == "JOINT":
            j_off = off
        elif sem == "WEIGHT":
            w_off = off
            w_src_id = inp.attrib["source"].lstrip("#")
    weights_arr = np.fromstring(
        skin_sources[w_src_id].find("c:float_array", ns).text, sep=" ", dtype=np.float64
    )
    vcount = np.fromstring(vw_el.find("c:vcount", ns).text, sep=" ", dtype=np.int32)
    v_pairs = np.fromstring(vw_el.find("c:v", ns).text, sep=" ", dtype=np.int32)

    n_verts = len(positions)
    blended_M = np.zeros((n_verts, 4, 4), dtype=np.float64)
    cursor = 0
    for vi in range(n_verts):
        cnt = int(vcount[vi])
        if cnt == 0:
            blended_M[vi] = np.eye(4, dtype=np.float64)
            continue
        w_sum = 0.0
        acc = np.zeros((4, 4), dtype=np.float64)
        for _ in range(cnt):
            ji = int(v_pairs[cursor + j_off])
            wi = int(v_pairs[cursor + w_off])
            cursor += 2
            w = float(weights_arr[wi])
            if ji >= 0 and w > 0.0:
                acc += w * skin_mats[ji]
                w_sum += w
        if w_sum > 1e-8:
            blended_M[vi] = acc / w_sum
        else:
            blended_M[vi] = np.eye(4, dtype=np.float64)

    # Transform vertex positions
    pos_h = np.concatenate([positions.astype(np.float64), np.ones((n_verts, 1), dtype=np.float64)], axis=1)
    new_pos = np.einsum("vij,vj->vi", blended_M, pos_h)[:, :3].astype(np.float32)

    # Transform vertex normals using the associated vertex's 3x3 skinning matrix
    new_nrm = normals.copy()
    if len(normals) > 0 and len(tri_nrm) > 0:
        nrm_to_vert = np.full(len(normals), -1, dtype=np.int32)
        valid_tn = tri_nrm >= 0
        nrm_to_vert[tri_nrm[valid_tn]] = tri_pos[valid_tn]
        mapped = nrm_to_vert >= 0
        if np.any(mapped):
            R3 = blended_M[nrm_to_vert[mapped], :3, :3]
            n_in = normals[mapped].astype(np.float64)
            n_out = np.einsum("nij,nj->ni", R3, n_in)
            lens = np.linalg.norm(n_out, axis=1, keepdims=True)
            n_out = np.where(lens > 1e-8, n_out / np.maximum(lens, 1e-8), np.array([0.0, 0.0, 1.0]))
            new_nrm[mapped] = n_out.astype(np.float32)

    return new_pos, new_nrm
