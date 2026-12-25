#!/usr/bin/env python3
"""
Pure-Python glTF 2.0 Binary (.glb) Loader with KHR_draco_mesh_compression (DracoPy)
and auto-downloader for https://github.com/Pokemon-3D-api/assets (Gen 1-5+).

Returns the exact same normalized Z-up (-Y front) mesh dict as analyze_3d_models.parse_dae(),
so Step A, Step A+ Multi-View, Jolteon clay/normal rendering, Sculpt V3, and Cel-Render V4
work identically on .glb and .DAE models.
"""

from __future__ import annotations

import json
import struct
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

POKEMON_3D_API_BASE = (
    "https://raw.githubusercontent.com/Pokemon-3D-api/assets/main/models/opt/regular"
)

# glTF 2.0 is right-handed Y-up (+Z front).
# Our internal space is right-handed Z-up (-Y front) -> RotX(+90°), det = +1.
R_GLTF_TO_ZUP = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def download_pokemon_3d_glb(
    monsno: int, dest_path: Path, force: bool = False, female: bool = False
) -> Path:
    """Download regular/<monsno>[{-F|-M}].glb from Pokemon-3D-api/assets into dest_path."""
    if dest_path.exists() and dest_path.stat().st_size > 128 and not force:
        return dest_path
    candidates = (
        [f"{monsno}-F.glb", f"{monsno}.glb"]
        if female
        else [f"{monsno}.glb", f"{monsno}-M.glb"]
    )
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for fname in candidates:
        url = f"{POKEMON_3D_API_BASE}/{fname}"
        req = urllib.request.Request(url, headers={"User-Agent": "sprite_remaster/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if len(data) < 20 or data[:4] != b"glTF":
                raise ValueError(f"Invalid GLB downloaded from {url} ({len(data)} bytes)")
            dest_path.write_bytes(data)
            return dest_path
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _read_glb_chunks(glb_path: Path) -> tuple[dict[str, Any], bytes]:
    raw = glb_path.read_bytes()
    magic, version, _ = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2:
        raise ValueError(f"Not a glTF 2.0 binary file: {glb_path}")
    off = 12
    gltf_json: dict[str, Any] = {}
    bin_buf = b""
    while off + 8 <= len(raw):
        clen, ctype = struct.unpack("<II", raw[off : off + 8])
        cdata = raw[off + 8 : off + 8 + clen]
        if ctype == 0x4E4F534A:  # JSON
            gltf_json = json.loads(cdata.decode("utf-8"))
        elif ctype == 0x004E4942:  # BIN
            bin_buf = cdata
        off += 8 + clen
    return gltf_json, bin_buf


def _quat_to_mat4(q: list[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    M = np.eye(4, dtype=np.float64)
    M[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    M[0, 1] = 2.0 * (x * y - z * w)
    M[0, 2] = 2.0 * (x * z + y * w)
    M[1, 0] = 2.0 * (x * y + z * w)
    M[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    M[1, 2] = 2.0 * (y * z - x * w)
    M[2, 0] = 2.0 * (x * z - y * w)
    M[2, 1] = 2.0 * (y * z + x * w)
    M[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return M


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        # glTF matrices are stored column-major
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    T = np.eye(4, dtype=np.float64)
    if "translation" in node:
        T[:3, 3] = node["translation"]
    R = _quat_to_mat4(node["rotation"]) if "rotation" in node else np.eye(4, dtype=np.float64)
    S = np.eye(4, dtype=np.float64)
    if "scale" in node:
        S[0, 0], S[1, 1], S[2, 2] = [float(v) for v in node["scale"]]
    return T @ R @ S


def _read_accessor(gltf: dict[str, Any], bin_buf: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_COMP_DTYPE[acc["componentType"]])
    ncomp = _TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    base_off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    item_bytes = dtype.itemsize * ncomp
    if stride and stride != item_bytes:
        out = np.empty((count, ncomp), dtype=dtype)
        for i in range(count):
            s = base_off + i * stride
            out[i] = np.frombuffer(bin_buf, dtype=dtype, count=ncomp, offset=s)
        return out if ncomp > 1 else out.reshape(count)
    arr = np.frombuffer(bin_buf, dtype=dtype, count=count * ncomp, offset=base_off)
    return arr.reshape(count, ncomp) if ncomp > 1 else arr


def _decode_primitive(
    gltf: dict[str, Any], bin_buf: bytes, prim: dict[str, Any], want_skin: bool = False
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray] | tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return (positions[V,3], normals[V,3]|None, faces[T,3]) (+ optional JOINTS_0, WEIGHTS_0)."""
    draco_ext = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
    if draco_ext is not None:
        import DracoPy

        bv = gltf["bufferViews"][draco_ext["bufferView"]]
        off = int(bv.get("byteOffset", 0))
        dm = DracoPy.decode(bin_buf[off : off + int(bv["byteLength"])])
        pts = np.asarray(dm.points, dtype=np.float32).reshape(-1, 3)
        faces = np.asarray(dm.faces, dtype=np.int32).reshape(-1, 3)
        nrm = None
        if dm.normals is not None and len(dm.normals) == len(pts):
            nrm = np.asarray(dm.normals, dtype=np.float32).reshape(-1, 3)
        if not want_skin:
            return pts, nrm, faces
        d_attrs = draco_ext.get("attributes", {})
        joints = weights = None
        if "JOINTS_0" in d_attrs and "WEIGHTS_0" in d_attrs:
            j_info = dm.get_attribute_by_unique_id(d_attrs["JOINTS_0"])
            w_info = dm.get_attribute_by_unique_id(d_attrs["WEIGHTS_0"])
            if j_info is not None and w_info is not None:
                joints = np.asarray(j_info["data"], dtype=np.int32).reshape(-1, 4)
                weights = np.asarray(w_info["data"], dtype=np.float64).reshape(-1, 4)
        return pts, nrm, faces, joints, weights

    attrs = prim.get("attributes", {})
    pts = _read_accessor(gltf, bin_buf, attrs["POSITION"]).astype(np.float32)
    nrm = (
        _read_accessor(gltf, bin_buf, attrs["NORMAL"]).astype(np.float32)
        if "NORMAL" in attrs
        else None
    )
    if "indices" in prim:
        idx = _read_accessor(gltf, bin_buf, prim["indices"]).astype(np.int32)
        faces = idx.reshape(-1, 3)
    else:
        faces = np.arange(len(pts), dtype=np.int32).reshape(-1, 3)
    if not want_skin:
        return pts, nrm, faces
    joints = _read_accessor(gltf, bin_buf, attrs["JOINTS_0"]).astype(np.int32).reshape(-1, 4) if "JOINTS_0" in attrs else None
    weights = _read_accessor(gltf, bin_buf, attrs["WEIGHTS_0"]).astype(np.float64).reshape(-1, 4) if "WEIGHTS_0" in attrs else None
    return pts, nrm, faces, joints, weights


def _compute_smooth_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(pos, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(lens > 1e-8, vn / np.maximum(lens, 1e-8), np.array([0.0, 0.0, 1.0]))
    return vn.astype(np.float32)


def inspect_glb_geometries(glb_path: Path, species: str = "") -> tuple[list[tuple[str, int, bool]], list[str]]:
    """Inspect GLB meshes & skins in the same format as inspect_dae_geometries_and_joints."""
    gltf, bin_buf = _read_glb_chunks(glb_path)
    prop_tokens = ("_lvine", "_rvine", "vine_", "lsword", "rsword", "weapon", "effect", "beam", "prop", "auraskin")
    geos: list[tuple[str, int, bool]] = []
    for mi, m in enumerate(gltf.get("meshes", [])):
        name = m.get("name") or f"mesh_{mi}"
        tris = 0
        for prim in m.get("primitives", []):
            _, _, faces = _decode_primitive(gltf, bin_buf, prim)
            tris += len(faces)
        low = name.lower()
        is_main = bool(species) and low == species.lower()
        is_prop = (not is_main) and any(tok in low for tok in prop_tokens) and "sheathed" not in low
        geos.append((name, tris, is_prop))

    n_skins = len(gltf.get("skins", []))
    n_anims = len(gltf.get("animations", []))
    info_lines = [f"  glTF metadata: skins={n_skins}, animations={n_anims}"]
    return geos, info_lines


def parse_glb(glb_path: Path, include_geos: set[str] | None = None) -> dict[str, Any]:
    """Parse glTF 2.0 .glb (Draco or uncompressed) -> unified Z-up (-Y front) mesh dict."""
    gltf, bin_buf = _read_glb_chunks(glb_path)
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    scene_idx = int(gltf.get("scene", 0))
    roots = scenes[scene_idx].get("nodes", []) if scenes else list(range(len(nodes)))

    # Walk scene graph to collect world transforms for all nodes
    node_world: dict[int, np.ndarray] = {}
    instances: list[tuple[int, np.ndarray]] = []

    def walk(ni: int, parent_M: np.ndarray) -> None:
        node = nodes[ni]
        M = parent_M @ _node_local_matrix(node)
        node_world[ni] = M
        for ch in node.get("children", []):
            walk(int(ch), M)

    for r in roots:
        walk(int(r), np.eye(4, dtype=np.float64))

    # Precompute per-joint rest-pose skin transforms W[joint] @ IBM[joint] per glTF 2.0 spec §3.7.3.1
    skins = gltf.get("skins", [])
    skin_rest_M: list[np.ndarray] = []
    skin_joint_mats: list[np.ndarray] = []
    for sk in skins:
        joints = sk.get("joints", [])
        ibms = (
            _read_accessor(gltf, bin_buf, sk["inverseBindMatrices"]).reshape(-1, 4, 4)
            if "inverseBindMatrices" in sk
            else None
        )
        jmats = np.zeros((max(len(joints), 1), 4, 4), dtype=np.float64)
        jmats[:] = np.eye(4, dtype=np.float64)
        chosen_M = np.eye(4, dtype=np.float64)
        chosen_set = False
        for k, ji in enumerate(joints):
            Wj = node_world.get(int(ji), np.eye(4, dtype=np.float64))
            ibm_k = ibms[k].T.astype(np.float64) if ibms is not None and k < len(ibms) else np.eye(4, dtype=np.float64)
            jmats[k] = Wj @ ibm_k
            if not chosen_set:
                jname = (nodes[ji].get("name") or "").lower()
                if "gltf_created" not in jname and "rootjoint" not in jname:
                    chosen_M = jmats[k]
                    chosen_set = True
        skin_rest_M.append(chosen_M)
        skin_joint_mats.append(jmats)

    instances_with_skin: list[tuple[int, np.ndarray, int | None]] = []
    for ni, node in enumerate(nodes):
        if "mesh" in node:
            sk_idx = int(node["skin"]) if ("skin" in node and int(node["skin"]) < len(skin_rest_M)) else None
            mesh_M = skin_rest_M[sk_idx] if sk_idx is not None else node_world.get(ni, np.eye(4, dtype=np.float64))
            instances_with_skin.append((int(node["mesh"]), mesh_M, sk_idx))

    # Fallback if no scene nodes reference meshes
    if not instances_with_skin:
        for mi in range(len(gltf.get("meshes", []))):
            instances_with_skin.append((mi, np.eye(4, dtype=np.float64), None))

    all_pos: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    tri_pos_idx: list[np.ndarray] = []
    tri_nrm_idx: list[np.ndarray] = []
    tri_uv_idx: list[np.ndarray] = []
    tri_mat_id: list[np.ndarray] = []
    materials_meta: list[dict[str, Any]] = []
    mat_key_to_id: dict[str, int] = {}
    pos_offset = 0
    nrm_offset = 0

    for mi, M_node, sk_idx in instances_with_skin:
        mesh_obj = gltf["meshes"][mi]
        geo_name = mesh_obj.get("name") or f"mesh_{mi}"
        if include_geos is not None and geo_name not in include_geos:
            continue

        M_total = R_GLTF_TO_ZUP @ M_node
        R3 = M_total[:3, :3]
        det = float(np.linalg.det(R3))
        try:
            R3_it = np.linalg.inv(R3).T
        except np.linalg.LinAlgError:
            R3_it = R3

        for pi, prim in enumerate(mesh_obj.get("primitives", [])):
            if sk_idx is not None:
                pts, nrm, faces, vw_j, vw_w = _decode_primitive(gltf, bin_buf, prim, want_skin=True)
            else:
                pts, nrm, faces = _decode_primitive(gltf, bin_buf, prim)
                vw_j = vw_w = None
            if len(pts) == 0 or len(faces) == 0:
                continue

            pts_h = np.concatenate([pts.astype(np.float64), np.ones((len(pts), 1), dtype=np.float64)], axis=1)
            if sk_idx is not None and vw_j is not None and vw_w is not None:
                jmats = skin_joint_mats[sk_idx]
                w_sum = vw_w.sum(axis=1, keepdims=True)
                w_norm = np.where(w_sum > 1e-8, vw_w / np.maximum(w_sum, 1e-8), np.array([1.0, 0.0, 0.0, 0.0]))
                j_clamped = np.clip(vw_j, 0, len(jmats) - 1)
                blended = np.einsum("vk,vkij->vij", w_norm, jmats[j_clamped])
                M_vert = np.einsum("ij,vjk->vik", R_GLTF_TO_ZUP, blended)
                pts_w = np.einsum("vij,vj->vi", M_vert, pts_h)[:, :3].astype(np.float32)
                if float(np.median(np.linalg.det(M_vert[:, :3, :3]))) < 0.0:
                    faces = faces[:, [0, 2, 1]]
                if nrm is not None:
                    B3 = M_vert[:, :3, :3]
                    try:
                        B3_it = np.transpose(np.linalg.inv(B3), (0, 2, 1))
                    except np.linalg.LinAlgError:
                        B3_it = B3
                    nrm_w = np.einsum("vij,vj->vi", B3_it, nrm.astype(np.float64)).astype(np.float32)
                else:
                    nrm_w = _compute_smooth_normals(pts_w, faces)
            else:
                pts_w = (pts_h @ M_total.T)[:, :3].astype(np.float32)
                if det < 0.0:
                    faces = faces[:, [0, 2, 1]]
                if nrm is not None:
                    nrm_w = (nrm.astype(np.float64) @ R3_it.T).astype(np.float32)
                else:
                    nrm_w = _compute_smooth_normals(pts_w, faces)

            mat_idx_gltf = prim.get("material")
            mat_name = (
                gltf["materials"][mat_idx_gltf].get("name", f"mat_{mat_idx_gltf}")
                if mat_idx_gltf is not None and "materials" in gltf
                else f"{geo_name}_p{pi}"
            )
            clean_name = mat_name or geo_name
            if clean_name not in mat_key_to_id:
                mid = len(materials_meta) + 1  # 1-based (0 = background in rasterize_orthographic)
                mat_key_to_id[clean_name] = mid
                role = "eye" if "eye" in clean_name.lower() else "body"
                materials_meta.append(
                    {
                        "id": mid,
                        "name": clean_name,
                        "source_material": mat_name,
                        "source_geometry": geo_name,
                        "role": role,
                        "textures": [],
                    }
                )
            mid = mat_key_to_id[clean_name]

            all_pos.append(pts_w)
            all_nrm.append(nrm_w)
            tri_pos_idx.append(faces + pos_offset)
            tri_nrm_idx.append(faces + nrm_offset)
            tri_uv_idx.append(np.full((len(faces), 3), -1, dtype=np.int32))
            tri_mat_id.append(np.full(len(faces), mid, dtype=np.uint8))
            pos_offset += len(pts_w)
            nrm_offset += len(nrm_w)

    if not all_pos:
        raise ValueError(f"No geometry extracted from {glb_path} (include_geos={include_geos})")

    positions = np.vstack(all_pos).astype(np.float32)
    normals = np.vstack(all_nrm).astype(np.float32)
    tri_pos_arr = np.vstack(tri_pos_idx).astype(np.int32)
    tri_nrm_arr = np.vstack(tri_nrm_idx).astype(np.int32)
    tri_uv_arr = np.vstack(tri_uv_idx).astype(np.int32)
    tri_mat_arr = np.concatenate(tri_mat_id).astype(np.uint8)

    # Normalize scale to ~1.0 m max extent, center XY, ground Z=0
    bmin = positions.min(axis=0)
    bmax = positions.max(axis=0)
    extent = float(np.max(bmax - bmin))
    if extent > 1e-6:
        positions = positions / extent
    bmin = positions.min(axis=0)
    bmax = positions.max(axis=0)
    center_xy = 0.5 * (bmin[:2] + bmax[:2])
    positions[:, 0] -= center_xy[0]
    positions[:, 1] -= center_xy[1]
    positions[:, 2] -= bmin[2]

    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(lens > 1e-8, normals / np.maximum(lens, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    return {
        "positions": positions,
        "normals": normals,
        "uvs": np.zeros((0, 2), dtype=np.float32),
        "tri_pos": tri_pos_arr,
        "tri_nrm": tri_nrm_arr,
        "tri_uv": tri_uv_arr,
        "tri_mat": tri_mat_arr,
        "materials": materials_meta,
    }


def load_glb_rig_data(glb_path: Path, include_geos: set[str] | None = None) -> dict[str, Any]:
    """Extract Z-up skeleton hierarchy and per-part skinning data for auto_pose.FastSkinnedRig."""
    gltf, bin_buf = _read_glb_chunks(glb_path)
    gltf_nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    scene_idx = int(gltf.get("scene", 0))
    roots = scenes[scene_idx].get("nodes", []) if scenes else list(range(len(gltf_nodes)))
    skins = gltf.get("skins", [])
    joint_set: set[int] = set()
    for sk in skins:
        joint_set.update(int(j) for j in sk.get("joints", []))

    # Topological walk baking R_GLTF_TO_ZUP onto root nodes so the entire rig lives in Z-up (-Y front)
    rig_nodes: list[tuple[int, str, str, np.ndarray]] = []
    gltf_to_rig: dict[int, int] = {}
    joint_names_all: list[str] = []
    node_world_zup: dict[int, np.ndarray] = {}

    def walk(ni: int, parent_rig_idx: int, parent_M: np.ndarray) -> None:
        node = gltf_nodes[ni]
        local_M = _node_local_matrix(node)
        if parent_rig_idx < 0:
            local_M = R_GLTF_TO_ZUP @ local_M
        ridx = len(rig_nodes)
        gltf_to_rig[ni] = ridx
        name = node.get("name") or f"node_{ni}"
        rig_nodes.append((parent_rig_idx, name, name, local_M))
        if ni in joint_set and name:
            joint_names_all.append(name)
        wM = parent_M @ local_M
        node_world_zup[ni] = wM
        for ch in node.get("children", []):
            walk(int(ch), ridx, wM)

    for r in roots:
        walk(int(r), -1, np.eye(4, dtype=np.float64))

    parts: list[dict[str, Any]] = []
    has_any_skin = False
    for ni, node in enumerate(gltf_nodes):
        if "mesh" not in node:
            continue
        mi = int(node["mesh"])
        mesh_obj = gltf["meshes"][mi]
        geo_name = mesh_obj.get("name") or f"mesh_{mi}"
        if include_geos is not None and geo_name not in include_geos:
            continue

        skin_idx = node.get("skin")
        sk = skins[int(skin_idx)] if skin_idx is not None and int(skin_idx) < len(skins) else None
        skin_node_indices: list[int] = []
        skin_joint_keys: list[str] = []
        inv_bind_bsm: np.ndarray | None = None
        if sk is not None:
            joints = sk.get("joints", [])
            skin_node_indices = [gltf_to_rig.get(int(j), -1) for j in joints]
            skin_joint_keys = [gltf_nodes[int(j)].get("name") or f"node_{int(j)}" for j in joints]
            if "inverseBindMatrices" in sk:
                ibms = _read_accessor(gltf, bin_buf, sk["inverseBindMatrices"]).reshape(-1, 4, 4)
                inv_bind_bsm = np.transpose(ibms, (0, 2, 1)).astype(np.float64)
            else:
                inv_bind_bsm = np.broadcast_to(np.eye(4, dtype=np.float64), (len(joints), 4, 4)).copy()

        for prim in mesh_obj.get("primitives", []):
            pts, nrm, faces, j_arr, w_arr = _decode_primitive(gltf, bin_buf, prim, want_skin=True)
            if len(pts) == 0 or len(faces) == 0:
                continue
            n_v = len(pts)
            pos_h = np.concatenate([pts.astype(np.float64), np.ones((n_v, 1), dtype=np.float64)], axis=1)
            if sk is not None and j_arr is not None and w_arr is not None and len(j_arr) == n_v:
                j_clipped = np.clip(j_arr, 0, max(len(skin_node_indices) - 1, 0))
                w_sum = w_arr.sum(axis=1, keepdims=True)
                w_norm = np.where(w_sum > 1e-8, w_arr / np.maximum(w_sum, 1e-8), 0.0)
                parts.append(
                    {
                        "has_skin": True,
                        "pos_h": pos_h,
                        "nrm_raw": nrm.astype(np.float64) if nrm is not None else None,
                        "skin_node_indices": skin_node_indices,
                        "skin_joint_keys": skin_joint_keys,
                        "inv_bind_bsm": inv_bind_bsm,
                        "vw_j": j_clipped.astype(np.int32),
                        "vw_w": w_norm.astype(np.float64),
                        "n_verts": n_v,
                    }
                )
                has_any_skin = True
            else:
                parts.append(
                    {
                        "has_skin": False,
                        "pos_h": pos_h,
                        "nrm_raw": nrm.astype(np.float64) if nrm is not None else None,
                        "scene_M": node_world_zup.get(ni, R_GLTF_TO_ZUP),
                        "n_verts": n_v,
                    }
                )

    return {
        "nodes": rig_nodes,
        "joint_names_all": joint_names_all,
        "parts": parts,
        "has_skin": has_any_skin,
    }
