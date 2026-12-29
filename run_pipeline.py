#!/usr/bin/env python3
"""Atomic, portable, config-driven single-species pipeline runner (Step A+ / Step B Hybrid / Step C).

Reads `configs/<species>.json` and executes the complete remaster pipeline ONLY for
the requested species:
  - Stage 1: Exact MCSS extraction & Frame-0 assembly (`static_IoU >= 0.96`)
  - Stage 2: 3D mesh load + Step A bounded camera sweep (+ automatic Step B Hybrid
             6-stage zero-token solver if `pose_mismatch` is detected!)
  - Stage 3: Declarative/custom palette de-shading + Step A+ Multi-View Bank (±12°,
             +0.06 margin) + V3 seamless sculpting + Step C Anti-Infection Confidence Gate
  - Stage 4: Zero-hallucination micro-detail preservation + compact `debug_audit_strip.png`
  - Stage 5: Final 2x4 Creative-Process + Relighting sheets
  - Stage 6: Rebuild `demo/interactive_relight_demo.html` + assert ALL numeric gates & `node --check`

Usage:
  python3 run_pipeline.py --species serperior [--stage all|extract|3d|lighting|render|demo] [--audit-mesh]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
for sub in ("src", "src/extractor", "src/model3d", "src/lighting", "src/render"):
    sys.path.insert(0, str(ROOT / sub))

import analyze_3d_models as m3d
import atlas_cells
import auto_pose as apose
import build_interactive_demo as demo
import cel_render_v4_hybrid as cr4
import deshade_and_normal as dn
import emissive_zones
import extract_bw_sprites as ext
import load_glb
import preserve_micro_details as pmd
import render_3d_shadows_v2 as sh3d
import sculpt_v2
import sculpt_v3
from paths import (
    CONFIGS_DIR,
    OUT_EXTRACTED,
    OUT_HTML,
    OUT_LIGHTING,
    OUT_MODEL3D,
    OUT_RENDER,
    RAW_3DS_DIR,
    resolve_narc,
)


def load_species_config(species: str) -> dict[str, Any]:
    p = CONFIGS_DIR / f"{species}.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing species config: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def run_stage_extract(cfg: dict[str, Any], narc_cli: str | None) -> None:
    species = cfg["species"]
    monsno = int(cfg["monsno"])
    female = bool(cfg.get("female", False))
    narc_files = ext.read_narc(resolve_narc(narc_cli))
    for view in ("front", "back"):
        m = ext.extract_species_view(narc_files, species, monsno, view, OUT_EXTRACTED, female=female)
        v = m["validation"]
        print(f"  [1/extract {species}/{view}] size={m['assembled_size'][0]}x{m['assembled_size'][1]} parts={len(m['parts'])} static_IoU={v['static_iou']:.4f}")


def _load_valid_2d(species: str, view: str) -> np.ndarray:
    coords = np.load(OUT_EXTRACTED / species / f"{view}_atlas_coords.npy")
    return coords[..., 0] >= 0


def _resolve_model_and_geos(cfg: dict[str, Any], allow_download: bool = False) -> tuple[Path, set[str] | None]:
    species = cfg["species"]
    dae_path = RAW_3DS_DIR / cfg["dae_rel"]
    if not dae_path.is_file():
        if dae_path.suffix.lower() != ".glb":
            dae_path = RAW_3DS_DIR / species / f"{int(cfg['monsno'])}.glb"
        if not dae_path.is_file() and allow_download:
            dae_path.parent.mkdir(parents=True, exist_ok=True)
            load_glb.download_pokemon_3d_glb(
                int(cfg["monsno"]), dae_path, female=bool(cfg.get("female", False))
            )
            print(f"  [2/dl      {species}] downloaded {dae_path}")
    inc = set(cfg["include_geos"]) if cfg.get("include_geos") else None
    if dae_path.is_file() and dae_path.suffix.lower() == ".glb" and inc is not None:
        glb_geos, _ = load_glb.inspect_glb_geometries(dae_path, species=species)
        glb_names = {g for g, _, _ in glb_geos}
        if not (inc & glb_names):
            inc = {g for g, _, is_prop in glb_geos if not is_prop} or None
            print(f"  [2/geos    {species}] remapped stale include_geos -> {sorted(inc) if inc else 'ALL'}")
    return dae_path, inc


def run_stage_3d(cfg: dict[str, Any], audit_mesh: bool) -> dict[str, Any]:
    """Stage 2: Load DAE -> Step A bounded sweep -> automatic Step B Hybrid if unposed -> export OBJ & 256x256 refs."""
    species = cfg["species"]
    sp_out = OUT_MODEL3D / species
    sp_out.mkdir(parents=True, exist_ok=True)
    dae_path, inc = _resolve_model_and_geos(cfg, allow_download=True)
    pose_mode = cfg.get("pose_mode", "auto")
    camera_mode = cfg.get("camera_mode", "auto")

    valid_f = _load_valid_2d(species, "front")
    valid_b = _load_valid_2d(species, "back")

    solved_ops: list[dict[str, Any]] = []
    solved_ops_back: list[dict[str, Any]] = []
    mesh_back: dict[str, Any] | None = None
    cam_f = dict(cfg.get("camera_front", {"azimuth_deg": 28.0, "elevation_deg": 12.0}))
    cam_b = dict(cfg.get("camera_back", {"azimuth_deg": -146.0, "elevation_deg": 14.0}))
    step_b_triggered = False
    root_rot_label = "identity"
    root_rot_mat: list[list[float]] | None = None

    if cfg.get("pose_ops"):
        solved_ops = list(cfg["pose_ops"])
        mesh = apose.parse_dae_with_world_ops(dae_path, inc, solved_ops)
    elif cfg.get("pose_euler_deg"):
        pose_deg = {k: tuple(float(x) for x in v) for k, v in cfg["pose_euler_deg"].items()}
        mesh = m3d.parse_dae(dae_path, inc, pose_deg)
    else:
        mesh = m3d.parse_dae(dae_path, inc, None)
        a0 = apose.recover_global_orientation(mesh, valid_f, valid_b)
        if a0["recovered"]:
            mesh = apose.apply_root_rotation(mesh, a0["R_root"])
            root_rot_label = a0["label"]
            root_rot_mat = np.round(a0["R_root"], 6).tolist()
            print(
                f"  [2/step-A0 {species}] auto-oriented ({root_rot_label}) -> "
                f"front IoU={a0['front']['iou']:.3f} back IoU={a0['back']['iou']:.3f}"
            )
        sw_f = a0["front"]
        if pose_mode == "auto_hybrid" or (pose_mode == "auto" and sw_f["pose_mismatch"]):
            step_b_triggered = True
            res_b = apose.solve_hybrid_pose(dae_path, inc, valid_f, valid_b)
            solved_ops = res_b["ops"]
            solved_ops_back = res_b.get("ops_back", [])
            mesh = apose.parse_dae_with_world_ops(dae_path, inc, solved_ops)
            if root_rot_mat is not None:
                mesh = apose.apply_root_rotation(mesh, np.array(root_rot_mat, dtype=np.float64))
            if solved_ops_back:
                mesh_back = apose.parse_dae_with_world_ops(dae_path, inc, solved_ops_back)
                if root_rot_mat is not None:
                    mesh_back = apose.apply_root_rotation(mesh_back, np.array(root_rot_mat, dtype=np.float64))
            cam_f = {"azimuth_deg": res_b["camera_front"]["az"], "elevation_deg": res_b["camera_front"]["el"]}
            cam_b = {"azimuth_deg": res_b["camera_back"]["az"], "elevation_deg": res_b["camera_back"]["el"]}
            b_tag = f" | back_pose={len(solved_ops_back)} ops (IoU={res_b['camera_back']['iou']:.3f})" if solved_ops_back else f" | back IoU={res_b['camera_back']['iou']:.3f}"
            print(
                f"  [2/step-B  {species}] auto-posed ({len(solved_ops)} world ops) -> "
                f"front IoU={res_b['camera_front']['iou']:.3f} Ch={res_b['camera_front']['chamfer']:.2f}px "
                f"cam=({cam_f['azimuth_deg']:+.0f}°,{cam_f['elevation_deg']:+.0f}°){b_tag}"
            )

    if camera_mode == "auto" and not step_b_triggered:
        sw_f = apose.sweep_camera_bounded(mesh["positions"], mesh["tri_pos"], valid_f, "front")
        sw_b = apose.sweep_camera_bounded(mesh["positions"], mesh["tri_pos"], valid_b, "back")
        cam_f = {"azimuth_deg": sw_f["az"], "elevation_deg": sw_f["el"]}
        cam_b = {"azimuth_deg": sw_b["az"], "elevation_deg": sw_b["el"]}
        print(
            f"  [2/step-A  {species}] auto-cam front=({cam_f['azimuth_deg']:+.0f}°,{cam_f['elevation_deg']:+.0f}° IoU={sw_f['iou']:.3f}) "
            f"back=({cam_b['azimuth_deg']:+.0f}°,{cam_b['elevation_deg']:+.0f}° IoU={sw_b['iou']:.3f}) | step_B=SKIPPED"
        )

    obj_path = sp_out / f"{species}_clean.obj"
    m3d.write_obj(mesh, obj_path)
    obj_path_back = sp_out / f"{species}_clean_back.obj" if mesh_back is not None else obj_path
    if mesh_back is not None:
        m3d.write_obj(mesh_back, obj_path_back)

    if audit_mesh:
        m3d.run_hullyeah(obj_path, sp_out / f"{species}_hullyeah_studio.png", sp_out / f"{species}_hullyeah_zebra.png")

    m3d.run_jolteon_render(obj_path, sp_out / f"{species}_jolteon_front.png", cam_f["azimuth_deg"], cam_f["elevation_deg"])
    m3d.run_jolteon_render(obj_path_back, sp_out / f"{species}_jolteon_back.png", cam_b["azimuth_deg"], cam_b["elevation_deg"])

    for view, cam in (("front", cam_f), ("back", cam_b)):
        v_mesh = mesh_back if (view == "back" and mesh_back is not None) else mesh
        nrm, dep, mask, pmat = m3d.rasterize_orthographic(v_mesh, cam["azimuth_deg"], cam["elevation_deg"], size=256)
        np.save(sp_out / f"{view}_ref_normal.npy", nrm.astype(np.float32))
        np.save(sp_out / f"{view}_ref_depth.npy", dep.astype(np.float32))
        np.save(sp_out / f"{view}_ref_mask.npy", mask.astype(bool))
        np.save(sp_out / f"{view}_ref_part_mat.npy", pmat.astype(np.uint8))
        print(f"  [2/3d      {species}/{view}] cam=({cam['azimuth_deg']:+.0f}°,{cam['elevation_deg']:+.0f}°) fg={100.0 * float(mask.mean()):.1f}% tris={len(v_mesh['tri_pos'])}")

    state_3d = {
        "species": species,
        "root_rot_label": root_rot_label,
        "root_rot_mat": root_rot_mat,
        "step_b_triggered": step_b_triggered,
        "solved_ops": solved_ops,
        "solved_ops_back": solved_ops_back,
        "camera_front": cam_f,
        "camera_back": cam_b,
    }
    (sp_out / "pose_camera_state.json").write_text(json.dumps(state_3d, indent=2) + "\n", encoding="utf-8")
    return state_3d


def _build_multiview_bank_3d(
    species: str,
    view: str,
    mesh: dict[str, Any],
    obj_path: Path,
    cam_az: float,
    cam_el: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Step A+ Selective Multi-View Bank (±12°, +0.06 switch margin) per 2D subpart."""
    sp_dir = OUT_MODEL3D / species
    bank_dir = sp_dir / "v2" / "multiview_bank"
    bank_dir.mkdir(parents=True, exist_ok=True)

    ext_dir = OUT_EXTRACTED / species
    l1_dir = OUT_LIGHTING / species
    bw_shadow_path = l1_dir / f"{view}_shadow_map.npy"

    d_front = -12.0 if view == "front" else +12.0
    d_side = +12.0 if view == "front" else -12.0
    cam_specs = [
        ("main", cam_az, cam_el),
        ("front_cousin", cam_az + d_front, min(24.0, cam_el + 3.0)),
        ("side_cousin", cam_az + d_side, cam_el),
    ]

    bundles: dict[str, dict[str, Any]] = {}
    for name, az, el in cam_specs:
        nrm_ref, dep_ref, mask_ref, pmat_ref = m3d.rasterize_orthographic(mesh, az, el, size=256)
        rm_path = bank_dir / f"{view}_{name}_ref_mask.npy"
        np.save(rm_path, mask_ref.astype(bool))
        rigs = []
        for rig in sh3d.LIGHT_RIGS:
            sun_az = sh3d.wrap_deg(az + rig["d_az"])
            sun_el = rig["el"]
            png_p = bank_dir / f"{view}_{name}_{rig['name']}.png"
            sh3d.render_jolteon_shadow(obj_path, png_p, az, el, sun_az, sun_el, rig["power"], rig["angle"])
            _, lum, fg = sh3d.extract_luminance_and_mask(png_p)
            met = sh3d.score_against_bw_shadow(lum, fg, bw_shadow_path)
            rigs.append({"light_name": rig["name"], "sun_az": sun_az, "sun_el": sun_el, "png": str(png_p), "metrics": met})
        best_b2 = max(rigs, key=lambda r: (r["metrics"]["pearson_r"], r["metrics"]["shadow_iou"]))
        _, b_lum, b_fg = sh3d.extract_luminance_and_mask(Path(best_b2["png"]))
        sh3d_m = sh3d.build_aligned_shadow_map(b_lum, b_fg, rm_path, size=256)
        bundles[name] = {
            "nrm_ref": nrm_ref, "dep_ref": dep_ref, "mask_ref": mask_ref, "pmat_ref": pmat_ref,
            "sh3d_matched": sh3d_m, "best_b2": best_b2,
        }

    # Save main matched shadow for compatibility
    np.save(sp_dir / "v2" / f"{view}_3d_shadow_matched.npy", bundles["main"]["sh3d_matched"].astype(np.float32))

    # Align all 3 cameras to 2D and select per V3 subpart with strict +0.06 margin
    atlas_coords = np.load(ext_dir / f"{view}_atlas_coords.npy")
    part_id = np.load(ext_dir / f"{view}_part_id.npy")
    albedo_deshaded = np.array(Image.open(l1_dir / f"{view}_albedo_deshaded.png").convert("RGBA"))
    shadow_map = np.load(bw_shadow_path)
    mat_map_raw = np.load(l1_dir / f"{view}_material_map.npy")
    mat_map, _ = sculpt_v3.unify_same_color_materials(mat_map_raw, albedo_deshaded[..., :3])

    valid = atlas_coords[..., 0] >= 0
    subpart_id, subpart_meta, _ = sculpt_v3.segment_seamless_subparts_v3(part_id, mat_map, albedo_deshaded[..., :3], valid)

    struct_align = (mat_map == dn.MAT_ORGANIC) | (mat_map == dn.MAT_HARD_ARMOR) | (mat_map == dn.MAT_CLAW)
    aligned = {}
    for name, b in bundles.items():
        n3d_a, _, m3d_a, _, iou = dn.align_3d_to_2d(
            b["nrm_ref"], b["dep_ref"], b["mask_ref"], b["pmat_ref"], valid,
            sh3d=b["sh3d_matched"], shadow_2d=shadow_map, struct_mask=struct_align,
        )
        sh3d_a, m3d_sh = sculpt_v2.align_3d_shadow_to_2d(
            b["sh3d_matched"], b["mask_ref"], valid,
            shadow_2d=shadow_map, struct_mask=struct_align,
        )
        aligned[name] = {"n3d": n3d_a, "mask": m3d_a, "sh3d": sh3d_a, "mask_sh": m3d_sh, "iou": iou}

    fused_n3d = aligned["main"]["n3d"].copy()
    fused_mask = aligned["main"]["mask"].copy()
    fused_sh3d = aligned["main"]["sh3d"].copy()
    fused_mask_sh = aligned["main"]["mask_sh"].copy()
    counts = {"main": 0, "front_cousin": 0, "side_cousin": 0}

    for sid in subpart_meta:
        pmask = subpart_id == sid
        area = max(int(pmask.sum()), 1)
        sh_2d = shadow_map[pmask]
        sh_std = float(sh_2d.std())
        scores, covs = {}, {}
        for name in ("main", "front_cousin", "side_cousin"):
            cov = float((pmask & aligned[name]["mask"]).sum()) / area
            covs[name] = cov
            sh3 = aligned[name]["sh3d"][pmask]
            corr = float(np.corrcoef(sh3, sh_2d)[0, 1]) if (sh_std > 1e-4 and float(sh3.std()) > 1e-4 and area >= 8) else 0.0
            if np.isnan(corr):
                corr = 0.0
            scores[name] = 0.65 * cov + 0.35 * max(0.0, corr)

        chosen = "main"
        best_alt = max(("front_cousin", "side_cousin"), key=lambda k: scores[k])
        if (covs["main"] < 0.60 and scores[best_alt] > scores["main"] + 0.04) or (
            scores[best_alt] > scores["main"] + 0.06
        ):
            chosen = best_alt
        counts[chosen] += 1
        if chosen != "main":
            fused_n3d[pmask] = aligned[chosen]["n3d"][pmask]
            fused_mask[pmask] = aligned[chosen]["mask"][pmask]
            fused_sh3d[pmask] = aligned[chosen]["sh3d"][pmask]
            fused_mask_sh[pmask] = aligned[chosen]["mask_sh"][pmask]

    main_b2 = bundles["main"]["best_b2"]
    b2_view_entry = {
        "species": species,
        "view": view,
        "camera": {"az": cam_az, "el": cam_el},
        "best_match": main_b2["light_name"],
        "best_sun_az": main_b2["sun_az"],
        "best_sun_el": main_b2["sun_el"],
    }
    mv_3d = {
        "n3d": fused_n3d,
        "mask_3d": fused_mask,
        "sh3d": fused_sh3d,
        "mask_sh": fused_mask_sh,
        "iou_3d": aligned["main"]["iou"],
        "subpart_counts": counts,
    }
    return mv_3d, b2_view_entry


def run_stage_lighting(cfg: dict[str, Any]) -> None:
    species = cfg["species"]
    sp_3d = OUT_MODEL3D / species
    state_p = sp_3d / "pose_camera_state.json"
    state_3d = json.loads(state_p.read_text()) if state_p.is_file() else {
        "solved_ops": [],
        "camera_front": cfg.get("camera_front", {"azimuth_deg": 28.0, "elevation_deg": 12.0}),
        "camera_back": cfg.get("camera_back", {"azimuth_deg": -146.0, "elevation_deg": 14.0}),
    }

    # Stage 3a: De-shade & initial shadow map
    for view in ("front", "back"):
        r = dn.process_view(species, view, cfg=cfg)
        print(f"  [3a/deshade {species}/{view}] L_orig az={r['deduced_azimuth_deg']:+.1f} el={r['deduced_elevation_deg']:+.1f} R2={r['r2_original_vs_3d']:.3f}")

    # Load posed 3D mesh for Step A+ Multi-View Bank (±12°)
    dae_path, inc = _resolve_model_and_geos(cfg, allow_download=True)
    if state_3d.get("solved_ops"):
        mesh = apose.parse_dae_with_world_ops(dae_path, inc, state_3d["solved_ops"])
    elif cfg.get("pose_euler_deg"):
        mesh = m3d.parse_dae(dae_path, inc, {k: tuple(float(x) for x in v) for k, v in cfg["pose_euler_deg"].items()})
    else:
        mesh = m3d.parse_dae(dae_path, inc, None)
    obj_path = sp_3d / f"{species}_clean.obj"
    mesh_back = apose.parse_dae_with_world_ops(dae_path, inc, state_3d["solved_ops_back"]) if state_3d.get("solved_ops_back") else None
    obj_path_back = sp_3d / f"{species}_clean_back.obj" if mesh_back is not None else obj_path

    cams = {
        "front": (float(state_3d["camera_front"]["azimuth_deg"]), float(state_3d["camera_front"]["elevation_deg"])),
        "back": (float(state_3d["camera_back"]["azimuth_deg"]), float(state_3d["camera_back"]["elevation_deg"])),
    }
    b2_summary: dict[str, Any] = {"species": species, "views": {}}
    mv_by_view: dict[str, dict[str, Any]] = {}
    for view, (c_az, c_el) in cams.items():
        v_mesh = mesh_back if (view == "back" and mesh_back is not None) else mesh
        v_obj = obj_path_back if (view == "back" and mesh_back is not None) else obj_path
        mv_3d, b2_entry = _build_multiview_bank_3d(species, view, v_mesh, v_obj, c_az, c_el)
        b2_summary["views"][view] = b2_entry
        mv_by_view[view] = mv_3d

    b2_json = sp_3d / "v2" / "shadow_match_summary.json"
    b2_json.parent.mkdir(parents=True, exist_ok=True)
    b2_json.write_text(json.dumps(b2_summary, indent=2) + "\n", encoding="utf-8")

    # Stage 3b + Stage 4: V3 seamless sculpting (with Step A+ Multi-View + Step C Confidence Gate) & C4 micro-details
    for view in ("front", "back"):
        rep = sculpt_v3.process_view_v3(species, view, b2_summary, multiview_3d=mv_by_view[view])
        m = rep["metrics"]
        ms = rep["merge_stats"]
        print(
            f"  [3b/sculpt  {species}/{view}] subparts={rep['v3_subpart_count']} "
            f"(merged={ms['merged_joint_pairs']}, splits={ms['seamless_false_splits']}) | "
            f"r={m['v3_pearson_r_raw_vs_L_cal']:.3f}/{m['v3_pearson_r_smooth_vs_L_cal']:.3f} | "
            f"StepC conf={rep['step_c_conf_3d']:.2f} (r_3d={rep['step_c_r_3d_sh']:+.3f}) | "
            f"MV={rep['multiview_subparts']}"
        )
        pmd.process_view(species, view)
        arep = atlas_cells.process_full_atlas(species, view, cfg)
        erep = emissive_zones.process_emissive_zones(species, view, cfg)
        print(
            f"  [4b/atlas  {species}/{view}] cov={arep['coverage_pct']:.1f}% | "
            f"border(F0 A={arep['border_f0_case_a_lit_selout_px']},B={arep['border_f0_case_b_shadow_lifted_px']} "
            f"atlas A={arep['border_atlas_case_a_lit_selout_px']},B={arep['border_atlas_case_b_shadow_lifted_px']}) | "
            f"eyes={arep['ncec_eye_rects']} delta={arep['ncec_eye_delta_px']} prom={arep['ncec_eye_promoted_px']} "
            f"copied={arep['ncec_eye_identical_copied_px']} | cells={arep['ncec_body_cells_processed']} | "
            f"emissive(bright={erep['emissive_bright_px']},soft={erep['emissive_soft_px']},r={erep['bloom_radius']})"
        )

    strip_p = build_debug_audit_strip(species)
    print(f"  [4/audit   {species}] compact strip -> {strip_p}")


def _assemble_f0_vis(ext_dir: Path, v5_dir: Path, view: str) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Assemble F0 Normal V5, AO V5, and Micro-Detail+Emissive overlays from v5_atlas."""
    coords = np.load(ext_dir / f"{view}_atlas_coords.npy")
    valid = coords[..., 0] >= 0
    H, W = valid.shape
    ys, xs = coords[valid, 0], coords[valid, 1]

    nrm_at = np.load(v5_dir / f"{view}_atlas_normal_v5.npy").astype(np.float32)
    ao_at = np.load(v5_dir / f"{view}_atlas_ao_v5.npy").astype(np.float32)
    alb_at = np.array(Image.open(v5_dir / f"{view}_atlas_albedo_v5.png").convert("RGBA"), dtype=np.uint8)
    em_p = v5_dir / f"{view}_atlas_emissive_v5.png"
    em_at = np.array(Image.open(em_p).convert("RGBA"), dtype=np.uint8) if em_p.is_file() else np.zeros_like(alb_at)

    nrm_img = np.zeros((H, W, 4), dtype=np.uint8)
    nrm_img[valid, :3] = np.clip(np.round((nrm_at[ys, xs] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    nrm_img[valid, 3] = 255

    ao_img = np.zeros((H, W, 4), dtype=np.uint8)
    av = np.clip(np.round(ao_at[ys, xs] * 255.0), 0, 255).astype(np.uint8)
    ao_img[valid, 0] = av; ao_img[valid, 1] = av; ao_img[valid, 2] = av; ao_img[valid, 3] = 255

    md_img = np.zeros((H, W, 4), dtype=np.uint8)
    md_img[valid] = alb_at[ys, xs]
    em_f0 = np.zeros((H, W, 4), dtype=np.uint8)
    em_f0[valid] = em_at[ys, xs]
    em_m = em_f0[..., 3] > 0
    if em_m.any():
        md_img[em_m, 0] = np.clip(md_img[em_m, 0].astype(np.int32) * 0.45 + 255 * 0.55, 0, 255).astype(np.uint8)
        md_img[em_m, 1] = np.clip(md_img[em_m, 1].astype(np.int32) * 0.45 + 160 * 0.55, 0, 255).astype(np.uint8)
        md_img[em_m, 2] = np.clip(md_img[em_m, 2].astype(np.int32) * 0.45 + 40 * 0.55, 0, 255).astype(np.uint8)
    return (
        Image.fromarray(nrm_img, "RGBA"),
        Image.fromarray(ao_img, "RGBA"),
        Image.fromarray(md_img, "RGBA"),
    )


def build_debug_audit_strip(species: str) -> Path:
    """Single compact 2x6 image (960x352): Front/Back x (Vanilla, De-Shaded, Shadow, Normal V5, AO V5, Micro-Det+Emissive)."""
    ext_dir = OUT_EXTRACTED / species
    l1_dir = OUT_LIGHTING / species
    v4d_dir = l1_dir / "v4_detail"
    v5_dir = l1_dir / "v5_atlas"
    cw, ch = 160, 176
    canvas = Image.new("RGB", (cw * 6, ch * 2), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    for r, view in enumerate(("front", "back")):
        if (v5_dir / f"{view}_atlas_normal_v5.npy").is_file():
            nrm_im, ao_im, md_im = _assemble_f0_vis(ext_dir, v5_dir, view)
        else:
            nrm_im = Image.open(v4d_dir / f"{view}_normal_v4.png").convert("RGBA")
            ao_im = Image.open(OUT_LIGHTING / species / "v3" / f"{view}_ao_v3.png").convert("RGBA")
            md_im = Image.open(v4d_dir / f"{view}_micro_detail_vis.png").convert("RGBA")
        items = [
            (f"{view} vanilla", Image.open(ext_dir / f"{view}_assembled.png").convert("RGBA")),
            (f"{view} deshaded", Image.open(l1_dir / f"{view}_albedo_deshaded.png").convert("RGBA")),
            (f"{view} shadow", Image.open(l1_dir / f"{view}_shadow_map.png").convert("RGBA")),
            (f"{view} normal V5", nrm_im),
            (f"{view} AO V5", ao_im),
            (f"{view} det+emiss", md_im),
        ]
        for c, (lbl, im) in enumerate(items):
            scale = min((cw - 12) / max(im.width, 1), (ch - 28) / max(im.height, 1))
            s = max(1, int(scale))
            res = im.resize((im.width * s, im.height * s), Image.Resampling.NEAREST)
            ox = c * cw + (cw - res.width) // 2
            oy = r * ch + 20 + (ch - 24 - res.height) // 2
            canvas.paste(res, (ox, oy), res)
            draw.text((c * cw + 8, r * ch + 4), lbl, fill=(210, 220, 235))
    out_p = v4d_dir / "debug_audit_strip.png"
    canvas.save(out_p)
    return out_p


def run_stage_render(cfg: dict[str, Any]) -> None:
    species = cfg["species"]
    cr4.SPECIES_META[species] = {
        "name": cfg.get("display_name", species).upper(),
        "dex": int(cfg["monsno"]),
    }
    sp_out = OUT_RENDER / species / "v4"
    sp_out.mkdir(parents=True, exist_ok=True)
    for view in ("front", "back"):
        ext_dir = OUT_EXTRACTED / species
        v4d = OUT_LIGHTING / species / "v4_detail"
        v5_dir = OUT_LIGHTING / species / "v5_atlas"
        cal_meta = json.loads((OUT_LIGHTING / species / "v3" / f"{view}_calibration_v3.json").read_text())

        em_f0: np.ndarray | None = None
        bloom_radius = 0
        bloom_strength = 0.0
        if (v5_dir / f"{view}_atlas_normal_v5.npy").is_file() and (v5_dir / f"{view}_atlas_albedo_v5.png").is_file():
            coords = np.load(ext_dir / f"{view}_atlas_coords.npy")
            valid = coords[..., 0] >= 0
            H, W = valid.shape
            ys, xs = coords[valid, 0], coords[valid, 1]

            alb_at = np.array(Image.open(v5_dir / f"{view}_atlas_albedo_v5.png").convert("RGBA"), dtype=np.uint8)
            nrm_at = np.load(v5_dir / f"{view}_atlas_normal_v5.npy").astype(np.float32)
            ao_at = np.load(v5_dir / f"{view}_atlas_ao_v5.npy").astype(np.float32)
            mat_at = np.load(v5_dir / f"{view}_atlas_mat_v5.npy").astype(np.uint8)

            albedo_rgba = np.zeros((H, W, 4), dtype=np.uint8)
            albedo_rgba[valid] = alb_at[ys, xs]
            normal = np.zeros((H, W, 3), dtype=np.float32)
            normal[..., 2] = 1.0
            normal[valid] = nrm_at[ys, xs]
            ao = np.ones((H, W), dtype=np.float32)
            ao[valid] = ao_at[ys, xs]
            mat_map = np.zeros((H, W), dtype=np.uint8)
            mat_map[valid] = mat_at[ys, xs]

            em_p = v5_dir / f"{view}_atlas_emissive_v5.png"
            if em_p.is_file():
                em_at = np.array(Image.open(em_p).convert("RGBA"), dtype=np.uint8)
                em_f0 = np.zeros((H, W, 4), dtype=np.uint8)
                em_f0[valid] = em_at[ys, xs]
            er_p = v5_dir / f"{view}_emissive_report.json"
            if er_p.is_file():
                er = json.loads(er_p.read_text(encoding="utf-8"))
                bloom_radius = int(er.get("bloom_radius", 0))
                bloom_strength = float(er.get("bloom_strength", 0.0))
        else:
            albedo_rgba = np.array(Image.open(v4d / f"{view}_albedo_detail_v4.png").convert("RGBA"))
            normal = np.load(v4d / f"{view}_normal_v4.npy")
            ao = np.load(v4d / f"{view}_ao_v4.npy")
            mat_map = np.load(OUT_LIGHTING / species / "v3" / f"{view}_material_map_v3.npy")

        v4_images: dict[str, Image.Image] = {}
        for sc in cr4.get_v4_scenarios(cal_meta["L_cal"]):
            rendered, _ = cr4.cel_shade_sprite_v5(
                albedo_rgba=albedo_rgba,
                normal=normal,
                ao=ao,
                mat_map=mat_map,
                l_cal=sc["l_cal"],
                preset_key=sc["preset_key"],
                l_dyn=sc["l_dyn"],
                w_match=sc["w_match"],
                emissive_rgba=em_f0,
                bloom_radius=bloom_radius,
                bloom_strength=bloom_strength,
            )
            img = Image.fromarray(rendered, mode="RGBA")
            img.save(sp_out / f"{view}_{sc['key']}.png")
            v4_images[sc["key"]] = img

        sheet_p = sp_out / f"{view}_v4_hybrid_sheet.png"
        cr4.make_v4_hybrid_sheet(species, view, cal_meta, v4_images, sheet_p)
        print(f"  [5/render  {species}/{view}] 2x4 sheet -> {sheet_p}")


def run_stage_demo() -> None:
    demo.SPECIES_VIEWS = demo.discover_species_views()
    demo.main()


def verify_gates(species: str, check_html: bool) -> None:
    for view in ("front", "back"):
        m = json.loads((OUT_EXTRACTED / species / f"{view}_manifest.json").read_text())
        cal = json.loads((OUT_LIGHTING / species / "v3" / f"{view}_calibration_v3.json").read_text())
        coords = np.load(OUT_EXTRACTED / species / f"{view}_atlas_coords.npy")
        atlas_idx = np.load(OUT_EXTRACTED / species / f"{view}_atlas_idx.npy")
        valid = coords[..., 0] >= 0
        n4 = np.load(OUT_LIGHTING / species / "v4_detail" / f"{view}_normal_v4.npy")
        ao4 = np.load(OUT_LIGHTING / species / "v4_detail" / f"{view}_ao_v4.npy")
        mat3 = np.load(OUT_LIGHTING / species / "v3" / f"{view}_material_map_v3.npy")
        alb = np.array(Image.open(OUT_LIGHTING / species / f"{view}_albedo_deshaded.png").convert("RGB"))
        atlas_n4 = np.array(Image.open(OUT_LIGHTING / species / "v4_detail" / f"{view}_normal_atlas_v4.png").convert("RGBA"))

        iou = m["validation"]["static_iou"]
        cfg_p = ROOT / "configs" / f"{species}.json"
        min_iou = float(json.loads(cfg_p.read_text(encoding="utf-8")).get("min_static_iou", 0.85)) if cfg_p.is_file() else 0.85
        assert iou >= min_iou, f"{species}/{view}: static_IoU={iou} (< {min_iou})"
        if iou < 0.96:
            print(f"  [WARN {species}/{view}] animated frame-0 static_IoU={iou:.4f} (< 0.96, accepted >= {min_iou:.2f})")
        assert np.allclose(np.linalg.norm(n4[valid], axis=-1), 1.0, atol=1e-4)
        nz_min = float(n4[valid, 2].min())
        assert nz_min >= 0.299, f"{species}/{view}: Nz_min={nz_min}"
        ao_min, ao_max = float(ao4[valid].min()), float(ao4[valid].max())
        assert 0.349 <= ao_min and ao_max <= 1.001
        assert cal["seamless_false_splits"] == 0

        seams = 0
        for dy, dx in ((0, 1), (1, 0)):
            mA, mB = mat3[:-dy or None, :-dx or None], mat3[dy:, dx:]
            cA, cB = alb[:-dy or None, :-dx or None].astype(int), alb[dy:, dx:].astype(int)
            hit = (((mA == 1) & (mB == 2)) | ((mA == 2) & (mB == 1))) & np.all(np.abs(cA - cB) <= 2, axis=-1)
            seams += int(hit.sum())
        assert seams == 0, f"{species}/{view}: same_color_diff_material_seams={seams}"

        opaque_atlas = atlas_idx > 0
        cov = float((np.any(atlas_n4[..., :3] > 0, axis=-1) & opaque_atlas).sum()) / float(opaque_atlas.sum())
        assert cov == 1.0, f"{species}/{view}: atlas_cov={cov}"

        v5_dir = OUT_LIGHTING / species / "v5_atlas"
        arep_p = v5_dir / f"{view}_atlas_report.json"
        erep_p = v5_dir / f"{view}_emissive_report.json"
        arep = json.loads(arep_p.read_text(encoding="utf-8")) if arep_p.is_file() else {}
        erep = json.loads(erep_p.read_text(encoding="utf-8")) if erep_p.is_file() else {}
        ao_f0 = ao4[valid]
        print(
            f"  [GATE PASS {species}/{view}] static={iou:.4f} IoU_3d={cal.get('iou_3d_2d', 0.0):.3f} "
            f"conf={cal.get('step_c_conf_3d', 0.0):.2f} r_raw={cal['metrics']['v3_pearson_r_raw_vs_L_cal']:.3f} | "
            f"AO={float(ao_f0.mean()):.3f}(p10={float(np.percentile(ao_f0, 10)):.3f},std={float(ao_f0.std()):.3f}) | "
            f"border=A{arep.get('border_f0_case_a_lit_selout_px', 0)}/B{arep.get('border_f0_case_b_shadow_lifted_px', 0)} "
            f"em={erep.get('emissive_bright_px', 0)}b/{erep.get('emissive_soft_px', 0)}s "
            f"eye_d={arep.get('max_eye_identical_nrm_diff', 0.0):.1f} splits=0 atlas=100%"
        )

    if check_html and OUT_HTML.is_file():
        html = OUT_HTML.read_text(encoding="utf-8")
        m_js = re.search(r"<script>(.*)</script>", html, re.S)
        assert m_js, "Missing <script> in HTML"
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(m_js.group(1))
            js_path = Path(tf.name)
        try:
            res = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
            assert res.returncode == 0, f"node --check failed: {res.stderr}"
        finally:
            js_path.unlink(missing_ok=True)
        print(f"  [GATE PASS HTML] node --check OK ({OUT_HTML.name})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-species config-driven BW sprite remaster pipeline.")
    ap.add_argument("--species", required=True, help="Species name matching configs/<species>.json")
    ap.add_argument(
        "--stage",
        default="all",
        choices=("all", "extract", "3d", "lighting", "render", "demo"),
        help="Pipeline stage to execute",
    )
    ap.add_argument("--narc", type=str, default=None, help="Optional override path to BW NARC a/0/0/4")
    ap.add_argument("--audit-mesh", action="store_true", help="Also run Hullyeah studio/zebra mesh audit")
    ap.add_argument("--sheets", action="store_true", help="Also export static 2x4 studio sheet PNGs (on-demand; HTML5 simulator can export them directly)")
    ap.add_argument("--with-demo", action="store_true", help="Also rebuild the 41 MB monolithic interactive_relight_demo.html during --stage all")
    args = ap.parse_args()

    species = args.species.lower()
    cfg = load_species_config(species)
    print(f"=== PIPELINE: {species} (#{cfg['monsno']:03d}) [stage={args.stage}] ===")

    if args.stage in ("all", "extract"):
        run_stage_extract(cfg, args.narc)
    if args.stage in ("all", "3d"):
        run_stage_3d(cfg, audit_mesh=args.audit_mesh)
    if args.stage in ("all", "lighting"):
        run_stage_lighting(cfg)
    if args.stage == "render" or (args.stage == "all" and args.sheets):
        run_stage_render(cfg)
    if args.stage == "demo" or (args.stage == "all" and args.with_demo):
        run_stage_demo()
    if args.stage in ("all", "lighting", "render", "demo"):
        verify_gates(species, check_html=(args.stage == "demo" or (args.stage == "all" and args.with_demo)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
