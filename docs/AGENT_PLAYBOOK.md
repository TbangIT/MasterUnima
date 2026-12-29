# Agent Playbook: Reproducible 3D-Guided Normal Mapping, Full-Atlas Animation & Anime Cel-Shading (`MasterUnima`)

This playbook defines the deterministic, zero-Blender architecture of **MasterUnima** (V4 base + V5 full-atlas extensions) for Pokémon Black/White MCSS sprites targeting **eidos**.

An autonomous agent can onboard a new Pokémon end-to-end (including full animations, open/closed eyes, border preservation, emissive zones, and deterministic gates) using **2 atomic CLI commands** and **1 declarative JSON config** — without modifying `src/` Python files.

---

## 1. Prerequisites, Portability & 3D Asset Hygiene
- **Portable Root Resolution (`src/paths.py`)**: All internal paths resolve relative to the repository root. External dependencies resolve via `PATH`, environment variables, or standard defaults:
  - `EIDOS_NARC` → BW NARC `a/0/0/4` (20 files per National Dex `monsno`):
    - **Male / default**: `+0` front static `96×96`, `+2` front `256×128` MCSS atlas, `+4..+8` front `NCER/NANR/NMCR/NMAR/NCEC`, `+9` back static `96×96`, `+11` back `256×128` MCSS atlas, `+13..+17` back `NCER/NANR/NMCR/NMAR/NCEC`.
    - **Female gender variant (`--female` / `"female": true`)**: `+1` front static, `+3` front atlas, `+10` back static, `+12` back atlas (sharing `+4..+8` / `+13..+17` animation banks).
    - **Palettes**: `+18` normal 16-color BGR555 NCLR palette, `+19` shiny (reuses the same normal/AO atlas).
  - `JOLTEON_BIN` → compiled `jolteon` CLI (`~60–450 ms/frame` CPU quasi-orthographic clay renderer).
  - `HULLYEAH_BIN` → optional mesh QC (`--audit-mesh`).
  - Python packages: `numpy`, `scipy`, `Pillow`, `DracoPy`, plus `node` for JS syntax verification.
- **Automatic `.glb` Download (`src/model3d/load_glb.py`)**: fetches `<monsno>.glb` → `<monsno>-M.glb` (or `<monsno>-F.glb` → `<monsno>.glb` when `female=True`) from `Pokemon-3D-api/assets`.
- **3DS Archive Hygiene (`inspect_species.py --zip`)**: extracts only the base-form `.DAE`, discarding shiny PNGs, `.FBX`, `.SMD`, and `Mega*` forms.

---

## 2. Atomic Agent Workflow (Zero Python Edits)

### Step 0 — Inspect & Generate Draft Config (`inspect_species.py`)
```bash
python3 inspect_species.py --species <name> --monsno <dex_id> --init-config
# Female variant:
python3 inspect_species.py --species <name>_f --monsno <dex_id> --female --init-config
# Local 3DS .zip override:
python3 inspect_species.py --species <name> --monsno <dex_id> --zip /path/to/3ds_model.zip --init-config
```
Outputs ~25 lines of diagnostics + 1 `512×256` `out/model3d/<name>/pose_check.png`:
1. Extracts Front/Back Frame-0 MCSS sprites + `NCEC/NANR/NMCR/NMAR` (`<view>_mcss_anim.json`) and reports `static_IoU`.
2. Prints the grouped 16-color NCLR table with HSV ramps (`RAMP#k`) and automated flags:
   - `EYE?` — detected directly from `NCEC` open-vs-closed eye-rect delta.
   - `OUTLINE?` — `bg_touch >= 35%` or `luma < 45`.
   - `CREASE?` — dark interior (`45 <= luma < 75`).
   - `EMISSIVE?` — bright & saturated (`luma >= 155`, `sat >= 0.55`, outside eye/outline).
3. Lists `.GLB`/`.DAE` geometries (`[KEEP]` vs `[EXCLUDE PROP?]`).
4. Runs **Step A Bounded Camera Sweep** + **Step A0 Global 90° Orientation Recovery**.
5. `--init-config` (safe: skips existing files unless `--force`) writes a draft `configs/<name>.json` including optional `emissive_zones`.

### Step 1 — Review & Complete `configs/<name>.json`
```json
{
  "species": "<name>",
  "display_name": "<DisplayName>",
  "monsno": 500,
  "female": false,
  "dae_rel": "<name>/500.glb",
  "include_geos": ["Object_0", "Object_2"],
  "camera_mode": "auto",
  "pose_mode": "auto",
  "camera_front": { "azimuth_deg": 28.0, "elevation_deg": 12.0 },
  "camera_back": { "azimuth_deg": -146.0, "elevation_deg": 14.0 },
  "deshade": {
    "mode": "declarative",
    "entries": {
      "1": { "mat": 6, "shadow": 0.0, "base_rgb": "palette" },
      "9": { "mat": 1, "shadow": -0.52, "base_rgb": "lit:10" },
      "10": { "mat": 1, "shadow": 0.45, "base_rgb": "lit:10" }
    }
  },
  "emissive_zones": [
    {
      "name": "flame_mane_and_beard",
      "mode": "cells",
      "front_cells": [12, 13, 14, 15, 16, 17, 18, 19],
      "back_cells": [10, 11, 13, 14, 15, 16, 17, 18, 19, 20],
      "palette_indices": [5, 6, 8, 9, 12, 15],
      "soft_palette_indices": [4, 7],
      "bloom_radius": 5,
      "bloom_strength": 0.42
    }
  ]
}
```
- **Material IDs (`mat`)**:
  - `1` organic matte (softer grazing rim `0.72×`, crease AO `0.10`).
  - `2` hard matte armor/shell/horn (3D-fused bevel relief, stronger grazing rim `1.12×`, crease AO `0.20`).
  - `3` claws/teeth (`1.12×` grazing rim, crease AO `0.10`).
  - `4` eyes (preserve exact palette RGB, excluded from overhang AO, exact 1:1 `NCEC` blink copy).
  - `5` emissive flame/energy (self-lit, zero normal modification).
  - `6` outline (dark or internal colored lineart, protected by `Case A/B`).
- **Emissive Zone Rules**:
  - Use `mode: "cells"` when non-emissive body parts share the same palette colors as flames/energy (e.g., Emboar).
  - Use `mode: "palette"` when emissive indices are unique (e.g., Golurk runes, Zekrom crest/turbine).

### Step 2 — Run Pipeline & Verify Gates (`run_pipeline.py`)
```bash
python3 run_pipeline.py --species <name>                  # default: fast V5 run + 2x6 audit strip
python3 run_pipeline.py --species <name> --stage lighting # re-run Stage 3..4c only
python3 run_pipeline.py --species <name> --sheets         # also generate 2x4 studio sheets
python3 run_pipeline.py --species <name> --with-demo      # also rebuild 41 MB monolithic HTML
```
Parallel batching: run `--stage extract`, `3d`, `lighting` per species concurrently, then run `--stage demo` once (or `python3 src/render/build_pilot_animated_demo.py`).

### Step 3 — Export `.esr` Binary Packs (`export_eidos_assets.py`)
```bash
python3 export_eidos_assets.py --out ../eidos_data/remaster --verify
```
Automatically prefers `out/lighting/<species>/v5_atlas/` when present, writes `ESR2` packs with optional emissive payloads, and verifies round-trip invariants with `--verify`.

---

## 3. Technical Architecture (V4 Base + V5 Extensions)

### Stage 1 — Exact MCSS & Animation Extraction (`src/extractor/extract_bw_sprites.py`)
- Decodes `NARC/LZ10/LZ11/NCLR/NCGR/NCER/NANR/NMCR/NMAR/NCEC` matching `aletheia/src/game/arm9/mcss.c`.
- Bounds-checked zero-pad in `assemble_frame0` handles oversized OAMs (e.g., `#635 Hydreigon`).
- Saves `<view>_atlas_coords.npy`, `<view>_part_id.npy`, and `<view>_mcss_anim.json`.
- **Gate**: `static_IoU >= 0.85` (`min_static_iou` override; logs `[WARN]` below `0.96`).

![Stage 1 Reference: Exact MCSS Extraction](images/01_stage1_mcss_extraction.png)

### Stage 2 — Zero-Token 3D Orientation & Posing (`auto_pose.py`, `analyze_3d_models.py`, `load_glb.py`)
- Per-vertex LBS rest-pose on Draco `.glb` (`M_j = W_j @ IBM_j`).
- Quasi-orthographic Jolteon camera (`fov=4°` / `--lens 500`).
- **Step A**: bounded sweep (`front az ∈ [+12°, +48°]`, `back az ∈ [-160°, -122°]`, `el ∈ {4°, 12°, 20°}`).
- **Step A0**: 24 orthogonal 90° orientations scored jointly on Front+Back when `POSE_MISMATCH=YES` (requires `+0.10` IoU and `-0.50` loss).
- **Step B Hybrid**: 6-stage progressive LBS solver (`Waist/Spine` with `head_is_upright` guard → `Head` → masked `Crests/Arms` → `Tail base` → `Tail tip` capped `±90°` → final sweep + dedicated Back pass if `back IoU < 0.42`). Skipped in `0 ms` if already posed.

![Stage 2 Step A Reference: pose_check.png](images/02_stage2_pose_check_stepA.png)
![Stage 2 Step B Hybrid Reference: Serperior Auto-Posing](images/03_stage2_stepB_autoposing_serperior.png)

### Stage 3A — Border-Preserving De-Shading & Guarded Core-Mass Alignment (`deshade_and_normal.py`, `sculpt_v2.py`)
- Declarative palette-ramp de-shading (`"lit:<idx>"` for same-surface shadow steps only; `"palette"` for distinct colors and internal contours).
- **V5 Border-Preserving De-Shading (`apply_border_preserving_deshade`)**:
  - **Case A** (lit-side 1px sel-out border): `0.72 * pal_rgb + 0.28 * lit_base_rgb`, protected as `MAT_OUTLINE`, `shadow=-0.35`, with 1-pass curve continuation.
  - **Case B** (shadowed-side 1px colored border, `pal_luma >= 36.0`): `0.55 * pal_rgb + 0.45 * neutral_sibling`.
- **V5 Guarded Core-Mass 3D→2D Alignment (`compute_3d_to_2d_transform`)**:
  - Tests percentile core-mass crops `(5,95)`, `(8,92)`, `(12,88)` (anisotropic + isotropic, aspect ratio in `[0.72, 1.38]`) plus bounded local refinement.
  - **Dual non-regression guard**: overrides baseline ONLY if `IoU >= base_iou + 0.025` AND 3D→2D shadow correlation `cand_r >= base_r - 0.02`.
  - Otherwise returns `is_override=False` and runs the **bit-exact tight-bbox `scipy.ndimage.zoom()` fallback** (`0.0000` drift). Both `align_3d_to_2d` and `align_3d_shadow_to_2d` share the exact same transform.

### Stage 3B — Seamless V3, `HARD_ARMOR` 3D Fusion, Inter-Part/Crease AO & Step C (`sculpt_v3.py`)
- `unify_same_color_materials`: **Gate `same_color_diff_material_seams == 0`**.
- `segment_seamless_subparts_v3` + fixed-point closure: **Gate `seamless_false_splits == 0`**.
- **Step A+ Multi-View Bank (`±12°`, `+0.06` margin)**: per-subpart camera selection (`0.65 * cov + 0.35 * max(0, corr)`).
- **Macro EDT & `inlaid_eye` crater-fill**: uncapped large-volume radii (`rad_macro`, `irad_macro`/`irad_m` up to `28.0 px`, macro 3D weight `0.22`), inlaid eyes (`MAT_EYE & ~bg_near`) filled in `pmask_edt`/`organic_volume`/`armor_volume`, and `smooth_normals_coherence(dot_thresh=0.90)` inside each `(subpart_id, mat_id)`.
- **V5 `HARD_ARMOR` Relief**: bridges 1px internal outlines into `armor_volume`; when `ov_frac >= 0.35`, fuses `0.42 * N_3d + 0.33 * N_armor_vol + 0.25 * N_bevel`.
- **V5 Inter-Part & Internal-Crease Cavity AO**:
  - Strengthened `occ_z` (`0.38*d1 + 0.20*d2 + 0.32*sh1 + 0.22*sh2 + 0.12*sh3 + 0.24*d1_direct`, clip `0.92`, excluding `MAT_EYE`/`MAT_EMISSIVE`).
  - Internal-crease cavity `occ_crease` (strictly excludes 2px outer silhouette): `0.20` on `MAT_HARD_ARMOR`, `0.10` on `MAT_ORGANIC`/`MAT_CLAW`, attenuated `65%` on lit pixels.
  - Fused: `occ_total = clip(0.64*occ_z + 0.42*occ_bw + 0.30*occ_3d + occ_crease, 0, 0.65)`, `AO ∈ [0.35, 1.0]`.
- **Step C Anti-Infection Gate**: `conf_3d = clip(r_3d_sh / 0.20, 0, 1)`.

![Stage 3-4b V5 Anatomy](images/06_stage3_normal_ao_anatomy.png)

### Stage 4, 4b & 4c — Micro-Details, Full-Atlas `NCEC` V5 & Emissive Zones
- **Stage 4 (`preserve_micro_details.py`)**: local relative shadow contrast (`>= 0.30`), deep-tone 1–2px structural lineart (`shadow <= -0.60`, `thin_frac >= 0.85`, 85% pigment), and `eye_rim`.
- **Stage 4b (`atlas_cells.py` → `out/lighting/<species>/v5_atlas/`)**:
  - Seeds F0 V4 pixels 1:1 from `atlas_coords.npy`.
  - **Pass 1 (`mepachi` eyes)**: isolates `eye_delta`, promotes sclera/iris to `MAT_EYE`, copies ALL identical open→closed pixels 1:1 (`max_eye_identical_nrm_diff == 0.0`, `max_eye_identical_ao_diff == 0.0`), preserves dark eyelid strokes.
  - **Pass 2–3 (non-F0 body cells & islands)**: `unify_same_color_materials` across Pass 1–3 (`atlas_seams == 0` over full `256×128` atlas); Pass 2a restricts `src_f0` to structural interior pixels; per-cell `Case A/B` de-shading, internal-outline + `inlaid_eye` bridging, material-distinct dome (`MAT_HARD_ARMOR` `grad=1.65, nz=0.56+0.24*u` vs `MAT_ORGANIC` `grad=1.45, nz=0.64+0.24*u`), `occ_bw` + `occ_crease`, `smooth_normals_coherence(dot_thresh=0.90)`, and Stage 4 micro-details.
  - **Pass 4 (`_apply_multi_mc_contact_ao`)**: assembles every `NMCR` multi-cell group (+ alternate swapping cells) and applies real `z_order` overhang contact AO strictly to non-F0 pixels (excluding seamless same-material / `max|ΔRGB| <= 2` flat-albedo joints from `d1_direct`).
- **Stage 4c (`emissive_zones.py`)**: isolates declarative `bright` (`alpha=255`) and `soft` (`alpha=90`) masks, restores vanilla RGB and `AO=1.0`, and enforces `assert np.array_equal(atlas_nrm, normal_before)`.

![Stage 4-4c 2x6 Debug Audit Strip: Samurott](images/04_stage3_deshade_audit_samurott.png)
![Stage 4-4c 2x6 Debug Audit Strip: Emboar](images/05_stage3_deshade_audit_emboar.png)

### Stage 5 — Unified Hybrid Cel-Shading, Recommended Presets & Simulators (`cel_shader_v5.py`, `cel_render_v4_hybrid.py`, `build_pilot_animated_demo.py`, `build_interactive_demo.py`)
- **Single-source-of-truth shader (`cel_shader_v5.py`)**: strictly per-pixel + 2px `near_sil` (`0/255` Python↔JS parity, `smoothstep(soft=0.022)`, hue-safe shadows `warm_y`, proportional perceptual guardrails `[y_min, y_max]`, outlines `mat=6` untouched).
- **Hybrid Equation**:
  ```text
  s_hybrid = w_match * dot(N, L_cal) + (1 - w_match) * dot(N, L_dyn)
  shade    = s_hybrid * ((1 - ao_w) + ao_w * AO)
  ```
- **Canonical Preset Defaults**:
  - `fixed`: `w_match = 0.35`, `az = 0°`, `el = 55°`, `bright = 1.10`, `aoWeight = 0.56`, `bloom_mult = 0.35`.
  - `day`: **`w_match = 0.25`**, `az = 48°`, `el = 35°`, `bloom_mult = 0.25`.
  - `sunset`: **`w_match = 0.25`**, `az = 50°`, `el = 14°`, `bloom_mult = 0.70` + warm rim (`0.22`).
  - `night`: **`w_match = 0.25`**, `az = -38°`, `el = 44°`, `bloom_mult = 1.00` + cool rim (`0.20`).
  - `matched`: `w_match = 1.00`, `az = 0°`, `el = 30°`, `bloom_mult = 0.25`.
- **Recommended V5 Effects (`pilot_animated.html` & `cel_render_v4_hybrid.py` from `v5_atlas/`)**:
  - **Dir Light Intensity**: **`0.14`** (`mat 2/3`: `1.25 + 0.35*dark_t`, `mat 1`: `0.55`, 2px `nearSil` + grazing ridge).
  - **Bloom Intensity**: **`0.40×`** (protected dual-lobe separable bloom: zero spill/halo on `MAT_OUTLINE (6)` and `MAT_EYE (4)`, `0.65*facing` body spill, `0.35×` screen halo on non-emissive body).
  - **HD quad rotation (`renderHdFrame()`)**: `pilot_animated.html` rasterizes rotated MCSS quads at native HD `zoom×` (`imageSmoothingEnabled = false`), eliminating 1px head flicker (whereas native `1×` DS `256×192` still flickers identically on Vanilla and V5).

![Stage 5 V5 Showcase Gallery (historical Dir Light=0.10 snapshot; current default 0.14)](images/12_gen5_showcase_gallery.png)

### Stage 6 — Mandatory Numeric Gates & Visual Audit
- `static_IoU >= 0.85` (`[WARN]` below `0.96`)
- `‖N‖ == 1.0 ± 1e-4`, `Nz >= 0.30`, `AO ∈ [0.35, 1.0]`
- `seamless_false_splits == 0`, `same_color_diff_material_seams == 0`, `atlas_seams == 0`
- `atlas_coverage == 100.0%`
- `max_eye_identical_nrm_diff == 0.0`, `max_eye_identical_ao_diff == 0.0`
- `emissive_normal_diff == 0.0`
- Python↔JS shader parity `<= 1/255` (measured `0/255` across all 5 presets)
- `node --check` exit code `0` on generated HTML/JS
- Single visual audit: `out/lighting/<species>/v4_detail/debug_audit_strip.png` (2×6).

### Stage 7 — Eidos `.esr` Runtime Packaging (`export_eidos_assets.py`)
- Binary pack `<monsno>[_f]_<front|back>.esr` (`ESR2` 64-byte header `<4sIIHHHHQ3f2fffII`, `flags` bitmask `bit0=is_back | bit1=is_female | bit2=has_emissive`, FNV-1a 64-bit `atlas_alpha_hash`, `L_cal`, `flame_uv`, `bloom_radius`, `bloom_strength`, emissive pixel counts, 4 base RGBA8 payloads, and conditional `atlas_emissive`/`asm_emissive` RGBA8 payloads when `flags & 4`), preferring `v5_atlas/` when present. Use `--verify` for round-trip verification.
- Supported across desktop OpenGL/GLES3, SDL3 GPU (Vulkan/D3D12/Metal), and Android (`$EIDOS_PUBLIC_DIR/remaster`).
