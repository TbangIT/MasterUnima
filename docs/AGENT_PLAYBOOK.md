# Agent Playbook: Reproducible 3D-Guided Normal Mapping & Anime Cel-Shading for Pokémon BW (`eidos`)

This playbook defines the **official, deterministic, zero-Blender production architecture (Step A+ / Step B Hybrid / Step C / Eidos `.esr` Runtime)** of **MasterUnima**, validated across **100% of Unova (Gen 5)**: **156/156 base species** (`#494 Victini` → `#649 Genesect`) + **3/3 female gender variants** (`#521 Unfezant (F)`, `#592 Frillish (F)`, `#593 Jellicent (F)`) = **159 Gen 5 configs** (+ `charizard.json` reference = **160 configs**, **320 `.esr` binary packs**).

Any autonomous agent can onboard a new Pokémon by running **2 atomic CLI commands** and writing **1 declarative JSON config (~30 lines)** — **without reading or editing `src/` Python files**.

---

## 1. Prerequisites, Portability & 3D Asset Hygiene
- **Portable Root Resolution (`src/paths.py`)**: All internal paths resolve relative to `sprite_remaster/`. External dependencies resolve automatically via `PATH`, environment variables, or standard defaults:
  - `EIDOS_NARC` → Pokémon BW NARC `a/0/0/4` (20 files per National Dex `monsno`):
    - **Male / default**: `+0` front static 96×96, `+2` front 256×128 MCSS atlas, `+4..+8` front NCER/NANR/NMCR/NMAR/NCEC, `+9` back static 96×96, `+11` back 256×128 MCSS atlas, `+13..+17` back NCER/NANR/NMCR/NMAR/NCEC.
    - **Female gender variant (`--female` / `"female": true`)**: `+1` front static 96×96, `+3` front 256×128 MCSS atlas, `+10` back static 96×96, `+12` back 256×128 MCSS atlas (sharing `+4..+8` / `+13..+17` animation banks).
    - **Palettes**: `+18` normal 16-color BGR555 NCLR palette, `+19` shiny.
  - `JOLTEON_BIN` → compiled `jolteon` CLI (`~60–450 ms/frame` CPU directional clay shadow renderer).
  - `HULLYEAH_BIN` → compiled `hullyeah` CLI (optional mesh QC via `--audit-mesh`).
  - Python stack: `numpy`, `scipy`, `PIL` (Pillow), `DracoPy`, plus `node` for deterministic JS verification.
- **Automatic `.glb` Download with Gender Fallback (`src/model3d/load_glb.py`)**:
  - `download_pokemon_3d_glb(monsno, dest_path, female=False)` downloads optimized Draco-compressed `.glb` meshes from `Pokemon-3D-api/assets/main/models/opt/regular/`.
  - Automatically resolves gendered filenames: tries `<monsno>.glb` → `<monsno>-M.glb` for default/male, and `<monsno>-F.glb` → `<monsno>.glb` when `female=True`.
- **3DS X/Y Archive Filtering (`inspect_species.py --zip`)**:
  - 3DS Models Resource dumps contain redundant `images_shiny/*.png`, `images/*.png`, `*.FBX`, `*.SMD`, and `Mega*` forms.
  - Our untextured clay pipeline uses **ONLY the base-form Collada `.DAE`** (`inspect_species.py` extracts solely that single file, discarding ~90% of archive bloat). Shiny variants in BW reuse the exact same normal atlas with palette `+19`.

---

## 2. Atomic Agent Workflow (Zero Python Edits)

### Step 0 — Onboard & Inspect (`inspect_species.py`)
```bash
# Default (auto-downloads .glb with -M.glb fallback):
python3 inspect_species.py --species <name> --monsno <dex_id>
# Female gender variant (NARC +1/+3 front, +10/+12 back; auto-downloads <monsno>-F.glb):
python3 inspect_species.py --species <name>_f --monsno <dex_id> --female
# Optional local 3DS .zip (.DAE) override:
python3 inspect_species.py --species <name> --monsno <dex_id> --zip /path/to/3ds_model.zip
```
Produces ~25 lines of compact diagnostics + 1 single `512×256` visual check (`out/model3d/<name>/pose_check.png`):
1. Extracts Front & Back Frame-0 MCSS sprites and reports `static_IoU`.
2. Prints the 16-color NCLR table (`idx`, `RGB`, `front_px`, `back_px`, `bg_touch%`, `OUTLINE?`/`INTERIOR` hint).
3. Lists `.GLB`/`.DAE` `<geometry>` nodes flagging attack/effect props (`LVine`, `RVine`, unsheathed `LSword`/`RSword`, `AuraSkin`).
4. Runs **Step A Bounded Camera Sweep** + **Step A0 Global 90° Orientation Recovery** and reports `POSE_MISMATCH = YES | NO`.

### Step 1 — Create Declarative Config (`configs/<name>.json`)
```json
{
  "species": "<name>",
  "display_name": "<DisplayName>",
  "monsno": 497,
  "female": false,
  "dae_rel": "<relative_path_under_out/model3d/raw_3ds>",
  "img_prefix": "pm0497_00_",
  "include_geos": ["<MainMeshName>"],
  "camera_mode": "auto",
  "pose_mode": "auto",
  "camera_front": { "azimuth_deg": 28.0, "elevation_deg": 12.0 },
  "camera_back": { "azimuth_deg": -146.0, "elevation_deg": 14.0 },
  "deshade": {
    "mode": "declarative",
    "entries": {
      "1": { "mat": 6, "shadow": 0.0, "base_rgb": "palette" },
      "9": { "mat": 1, "shadow": -0.52, "base_rgb": "lit:10" },
      "10": { "mat": 1, "shadow": 0.48, "base_rgb": "lit:10" }
    }
  }
}
```
- **Material IDs (`mat`)**: `1` organic matte, `2` hard matte armor/shell/horn, `3` claws/teeth, `4` eyes (preserve exact palette RGB, `shadow=0.0`), `5` emissive flame/energy, `6` dark/colored pixel-art outline.
- Optional config keys:
  - `"female": true` — selects female gender-variant NARC slots (`+1/+3`, `+10/+12`) and exports `<monsno>_f_<view>.esr`.
  - `"min_static_iou": 0.85` — overrides the animated frame-0 `static_IoU` gate threshold (default `0.85`; values `< 0.96` print a `[WARN]`).
  - `"pose_ops"` — manual World Z-up overrides (`world_rot`, `bend_chain`, `mirror_lr`) if an unusual rig ever needs a manual nudge.

### Step 2 — Execute Single-Species Pipeline & Mandatory Gates (`run_pipeline.py`)
```bash
python3 run_pipeline.py --species <name>          # default: skips static 2x4 sheets (exportable from HTML5)
python3 run_pipeline.py --species <name> --sheets # on-demand: also writes 2x4 studio sheet PNGs to out/render/
```
Runs ONLY `<name>` end-to-end, updates `demo/interactive_relight_demo.html`, and asserts every numeric invariant automatically.
- **Parallel Multi-Species Batching**: When processing multiple Pokémon concurrently, run `--stage extract`, `3d`, `lighting` in parallel per species (each writes exclusively under `out/*/<species>/`), then run `--stage demo` **once** after all species finish so `demo/interactive_relight_demo.html` is never written concurrently.

### Step 3 — Export `.esr` Binary Packs for Eidos (`export_eidos_assets.py`)
```bash
python3 export_eidos_assets.py --out ../eidos_data/remaster
```
Packs all ready configs into `<monsno>[_f]_<front|back>.esr` binary files ready for immediate drop-in loading by `eidos` (desktop & Android).

---

## 3. Technical Architecture (Stages 1–7 & Step A+ / B / C)

### Stage 1 — Exact MCSS Extraction & Frame-0 Assembly (`src/extractor/extract_bw_sprites.py`)
- Decodes NARC + LZ10/LZ11 + NCLR (`+18`) + linear 4bpp `256×128` NCGR (`+2`/`+11` male/default, or `+3`/`+12` when `female=True`) + NCER/NANR/NMCR.
- **Oversized OAM Bounds-Checked Zero-Pad (`assemble_frame0`)**: Some Gen 5 sprites (notably `#635 Hydreigon`) have MCSS OAM tiles whose `(ty + h)` or `(tx + w)` extends past the `256×128` atlas boundary. `assemble_frame0` masks source coordinates with `in_atlas = (ay_grid >= 0) & (ay_grid < atlas_h) & (ax_grid >= 0) & (ax_grid < atlas_w)` and zero-pads out-of-bounds pixels instead of raising `IndexError`.
- Records exact per-pixel back-projection `<view>_atlas_coords.npy` (`int16[H, W, 2]`) and draw order `<view>_part_id.npy`.
- **Gate**: `static_IoU >= 0.85` (configurable via `min_static_iou`; logs `[WARN]` when `0.85 <= static_IoU < 0.96` for animated frame-0 sprites whose idle frame-0 differs slightly from the static 96×96 reference; `1.0000` for non-animated-offset sprites).

![Stage 1 Reference Gate: Exact MCSS Extraction on Samurott #503](images/01_stage1_mcss_extraction.png)
*Stage 1 visual reference (Samurott #503): raw `256×128` NCGR atlas → MCSS draw-order `part_id` layers → exact Frame-0 assembled sprite.*

### Stage 2 — Zero-Token 3D Orientation & Posing (`src/model3d/auto_pose.py`, `analyze_3d_models.py`, `load_glb.py`)

#### Step A & Step A0 — Bounded Zero-Token Camera Sweep + Global 90° Orientation Recovery (`sweep_camera_bounded`, `recover_global_orientation`)
- **True Per-Vertex LBS Rest-Pose for `.glb` (`load_glb.py`)**: Skinned glTF models decode `JOINTS_0`/`WEIGHTS_0` and apply per-vertex Linear Blend Skinning (`W[joint] @ IBM[joint]`) on load so rigs with non-identity node rotations (e.g. Sketchfab/MMD dumps) stand upright immediately instead of tilting from a single joint matrix.
- Vectorized `64×64` orthographic silhouette rasterizer (`~2 ms/view`) evaluating symmetric **Chamfer Distance + IoU + Aspect Similarity**:
  ```text
  loss = chamfer - 5.0 * iou_aspect + 3.5 * |log(aspect_3d / aspect_2d)|
  ```
- **Bounded Gen 5 3/4 Search Ranges** (prevents flat-back or extreme-profile drift on thin silhouettes):
  - `front`: `az ∈ [+12°, +48°]` (step `4°`), `el ∈ {4°, 12°, 20°}`
  - `back`: `az ∈ [-160°, -122°]` (step `4°`), `el ∈ {4°, 12°, 20°}`
- **Step A0 — Global Orientation Recovery (`recover_global_orientation`)**:
  - Triggered **ONLY** when canonical Step A reports `POSE_MISMATCH == True` (`0 ms` overhead on upright models).
  - Evaluates all **24 orthogonal 90°-multiple 3D orientations** jointly on Front + Back silhouettes and accepts a root rotation `R_root` **only** if joint mean IoU improves by `>= +0.10` AND joint loss improves by `>= 0.50` (preventing false flips on already-upright long-tailed models like Liepard). Persists `root_rot_label`/`root_rot_mat` in `pose_camera_state.json`.
- **Strict Unposed Trigger (`POSE_MISMATCH`)**:
  Triggers Step B **if and only if** `|log(aspect_3d / aspect_2d)| > 0.45` OR `fg_cov < 0.08` OR `iou < 0.42` (after Step A0).
  - If `POSE_MISMATCH == False` (e.g., Samurott, Charizard): **Step B is skipped (`0 ms`, `0 tokens`)**.

![Stage 2 Step A Reference Gate: pose_check.png on Samurott #503](images/02_stage2_pose_check_stepA.png)
*Step A visual gate (`pose_check.png` on Samurott #503): `2D Front | 3D Front | 2D Back | 3D Back` confirming clean quasi-orthographic alignment (`POSE_MISMATCH = NO`).*

#### Step B Hybrid — 6-Stage Zero-Token Progressive Kinematic Solver (`solve_hybrid_pose`)
When `POSE_MISMATCH == True` (e.g., T-pose / straight vertical snake like Serperior), runs automatically from `0°` bind pose using pre-parsed `FastSkinnedRig` (`~4 ms/pose`) and World Z-up primitives (`world_rot`, `bend_chain`, `mirror_lr`) with scale-invariant rotation conversion (`inv(R_cur) @ R_w @ R_cur`) and inverse-transpose normals (`inv(R3).T`). **Never stops early** — completes all 6 stages:
1. **Stage 1 — Global Core (`Waist` X-pitch + `Spine1..3` X-bend)**: optimizes global Chamfer+IoU subject to the universal **`head_is_upright` anatomical guard** (`Head.Z > Waist.Z + 5` and normalized head up-axis `> 0.35`, mathematically forbidding upside-down flips).
2. **Stage 2 — Global Head Pitch (`Head` X-pitch)**: auto-compensates residual `-(Waist + Spine)` pitch and sweeps around horizontal/regal elevation.
3. **Stage 3 — Masked Isolated Small Appendages (`Crests` + `Arms` ONLY)**: uses native skin weights (`vw_j`, `vw_w`) to isolate small appendage vertices and minimize outside-silhouette distance (`edt_full[active]`), tucking T-pose arms cleanly behind the back and sweeping head crests backward without being drowned out by the torso.
4. **Stage 4 — Global Tail Base (`Tail1..mid`)**: sweeps horizontal Z-coil and X-pitch under global Chamfer+IoU.
5. **Stage 5 — Global Tail Tip (`Tail_mid..end`, capped `±90°`)**: curls tail tip while capping rotation to `±90°` to prevent mesh twist/normal artifacts.
6. **Stage 6 — Final Bounded Camera Sweep (+ Dedicated Back Step B)**: locks optimal Front and Back `(az, el)` on the posed mesh; if `back IoU < 0.42` (e.g. Serperior whose BW Back sprite has a different tail coil), automatically runs a dedicated Back Step B pass (kept only if `IoU` improves by `> +0.03`) and saves `solved_ops_back` in `out/model3d/<species>/pose_camera_state.json`. Works natively on both `.DAE` and Draco `.glb` rigs.

*(Fallback for unrigged static `.OBJ`/`.STL` without `<skin>` controller: skips Step B and relies on Step C Confidence Gate below so mismatched 3D cannot infect 2D.)*

![Stage 2 Step B Hybrid Reference Gate: Auto-Posing Serperior #497](images/03_stage2_stepB_autoposing_serperior.png)
*Step B Hybrid reference (Serperior #497): 2D target → unposed straight 3D snake → auto-coiled Front pose → dedicated Back coil pass.*

### Stage 3 — De-Shading, Step A+ Multi-View Bank, V3 Sculpting & Step C Gate (`deshade_and_normal.py`, `sculpt_v3.py`, `run_pipeline.py`)
1. **16-Color Palette-Ramp De-Shading (Remove Baked Shadows ONLY — Preserve Palette Richness & Structural Lineart)**:
   - Maps each **true shadow step** of a single surface ramp to its exact **non-shadowed lit NCLR color** (`"base_rgb": "lit:<lit_idx>"` → `<view>_albedo_deshaded.png` — never average/desaturate toward midtones, because the cel-shader uses `albedo` directly as the lit band), plus signed `shadow_map.npy ∈ [-1, +1]` and `material_map.npy`.
   - **Strict Anti-Over-Flattening Rule**: Do **NOT** reduce the distinct color palette or collapse internal colored lineart into a lighter ramp:
     - **Internal colored outlines / contours** (e.g. 1px dark eyelid/eye-frame lines, dark anatomical creases separating zones) MUST be classified as `"mat": 6, "shadow": -0.70, "base_rgb": "palette"`. Merging them into `"lit:<idx>"` erases facial/structural definition in `albedo_deshaded`.
     - **Distinct local colors** (inner-ear tints, spots/markings, eyes, emissives) MUST use `"base_rgb": "palette"` so their original hue is preserved for post-process relighting + Stage 4 micro-detail reconstruction.
2. **CRITICAL RULE #1 — Same-Color Continuous Material Integrity (`unify_same_color_materials`)**: Unifies any `MAT_HARD_ARMOR (2)` component bordering `MAT_ORGANIC (1)` with identical flat RGB (`|ΔRGB| <= 2` on `>= 2` border pixels, no outline). **Gate**: `same_color_diff_material_seams == 0`.
3. **CRITICAL RULE #2 — Seamless MCSS Joint Merging (`segment_seamless_subparts_v3` + Fixed-Point Closure)**: Merges adjacent MCSS `part_id` regions sharing identical `(mat_id, flat_rgb)` across `≥ 3px` non-outline contact borders, preserving strict separation across outlines and `1–2px` accidental gaps. **Gate**: `seamless_false_splits == 0`.
4. **Step A+ — Selective Multi-View Bank (`±12°`, `+0.06` Margin, Quasi-Orthographic `fov=4°`)**:
   - Addresses 2D pixel-art "cheat perspective" (e.g., head/whiskers turned more front-facing than the 3/4 torso) with zero wide-angle lens distortion (`--lens 500` / `camera(fov=4)`).
   - Builds a 3-camera clay bank in Jolteon (`C_main`, `C_front = az ∓ 12°`, `C_side = az ± 12°`).
   - Per merged 2D `subpart_id`, computes `score = 0.65 * cov_3d + 0.35 * max(0, corr(sh3d, shadow_2d))`. Switches a subpart to a cousin camera **only** if it improves score by `> +0.06` (or `> +0.04` when `cov_main < 0.60`), preventing camera splits on coherent tails/bodies.
5. **Per-Subpart Anatomical Normal Sculpting**: Dual-scale smooth interior EDT (`-∇EDT`) for `CURVED_TUBE` and `OVOID_VOLUME` — with **outline-bounded organic-island blending** ($w_{\text{isl}} = \text{clip}((\text{border\_frac} - 0.12)/0.20, 0, 1)$) plus **same-`part_id` 1px decorative outline bridging** so multi-colored skin patterns and internal decorative stripes form one continuous cylinder/cone while real outlines and cross-part overlaps stay strictly separated — convex beveled plates for `MAT_HARD_ARMOR`, folded planes for wings, strongly conditioned on smoothed `shadow_map.npy` toward calibrated `L_cal` (zero cross-part blur).
6. **Step C — Anti-Infection Confidence Gate (`conf_3d`) & Clean Eye/Flame AO**:
   - `MAT_EYE` and `MAT_EMISSIVE` are excluded from overhang occlusion `fg_mask` so eyes and flames never cast dark contact halos onto the face/body.
   - Measures real correlation `r_3d_sh = pearson_r(sh3d_aligned, shadow_map)` on structural foreground pixels.
   - Computes continuous confidence:
     ```text
     conf_3d    = clip(r_3d_sh / 0.20, 0.0, 1.0)
     sh3d_gated = 0.65 * (1.0 - conf_3d) + sh3d_aligned * conf_3d
     ```
   - When 3D aligns well (`r >= 0.20`), real 3D cast shadows contribute 100% to `occ_3d`; when a view diverges (`r <= 0`), `conf_3d == 0.0` automatically zeroes out `occ_3d` so imperfect 3D **can never infect 2D AO or shading**.

![Stage 3 Reference: 8-Panel Normal Map and AO Construction](images/06_stage3_normal_ao_anatomy.png)
*Stage 3/4 construction anatomy (Samurott #503): Vanilla → De-Shaded Albedo → Material IDs → Seamless Sub-Parts → Normal Map V4 → AO → Micro-Detail Albedo → Scattered `256×128` Normal Atlas.*

### Stage 4 — Zero-Hallucination Structural Micro-Detail Preservation (`src/lighting/preserve_micro_details.py`)
- **Step 1 (Local Relative Shadow Contrast)**: restores real 1px structural valley creases (armor grooves, brow ridges, coil folds, ear lines) using local relative shadow contrast (`sh_nbr - sh_px >= 0.30` with `|ΔRGB| <= 12`) and opposing micro-bevel normal tilt, with anti-dither guards (`8-conn >= 2px` on armor/eye-adjacent, `4-conn >= 2px` on organic). Works identically on both 2-tone and 3-tone (midtone `-0.35`) sprites.
- **Step 1b (Deep-Tone 1–2px Structural Lineart)**: preserves genuine 1–2px dark internal lineart (`shadow <= -0.60`, `thin_frac >= 0.85` — e.g. Emboar gold swirls & flame rims, Pignite belt, Samurott back armor grooves) with **85% original pigment preservation** while rejecting broad shadow blobs.
- **Stage 4 `eye_rim`**: preserves crisp 1px eye contours exclusively in Stage 4 (never in Stage 3a, where it would fragment normals).
- Scatters 1:1 back to the `256×128` RGBA8 MCSS atlas (`<view>_normal_atlas_v4.png`, material ID in Alpha: `0` organic/outline, `96` hard armor, `128` claw, `160` eye, `240` emissive) and exports compact 2×4 `debug_audit_strip.png` (`Vanilla | De-Shaded | Shadow | Micro-Detail` for Front & Back).

![Stage 4 Visual Audit Gate: debug_audit_strip.png on Samurott #503](images/04_stage3_deshade_audit_samurott.png)
*Mandatory visual audit gate (`debug_audit_strip.png` on Samurott #503): Front & Back comparison of Vanilla, flat De-Shaded Albedo, signed Shadow Map, and Stage 4 Micro-Detail Albedo.*

### Stage 5 — Final Hybrid Anime Cel-Shading & 2×4 Studio Sheet (`src/render/cel_render_v4_hybrid.py`)
- **Hybrid Equation (1:1 portable to Eidos GLSL / HLSL / MSL shaders)**:
  ```text
  s_hybrid = w_match * dot(N, L_cal) + (1 - w_match) * dot(N, L_dyn)   # default w_match = 0.45
  shade    = s_hybrid * (0.48 + 0.52 * AO)
  L_eff    = normalize(w_match * L_cal + (1 - w_match) * L_dyn)
  t_mid    = 0.02 + 0.76 * L_eff.z
  t_deep   = max(0.06, t_mid - 0.25)
  t_catch  = min(0.93, t_mid + 0.22)   # mat 2/3 chalky-matte crest only
  ```
- **Adaptive Macro-Surface Cleanup (Always-On, Zero UI Toggle)**:
  - **Pass 1 (Orphan De-speckle)**: removes isolated 1px speckles only on macro parts (`part_size >= 16 px`) with `ao >= 0.72` (never touches fine details, small stripes, or crease valleys).
  - **Pass 2 (Boundary Anti-Jag)**: runs 1 pass only on large parts (`part_size >= 48 px`), when `|shade - nearest_threshold| <= 0.06`, `ao >= 0.78`, AND `>= 3/4` same-part neighbors agree.
- **Calibrated Matte Anime Ramps**: Matched `(1.00, 1.00, 0.99)` / shadow `(0.72, 0.70, 0.78)`, Day `(1.00, 0.99, 0.96)` / shadow `(0.72, 0.70, 0.78)`, Sunset `(0.98, 0.82, 0.66)` + 2px rim `0.22`, Night `(0.76, 0.82, 0.94)` + 2px rim `0.20`, Emissive `mat==5` 100% self-lit + warm cel-stepped bounce (`R=34px`).
- **Final 2×4 Studio Sheet (`<view>_v4_hybrid_sheet.png`)**:
  - **Row 1 (Creative Process)**: `1. Vanilla BW Sprite` | `2. 2D Sub-Parts` | `3. Normal Map (Final)` | `4. AO Map (Final)`
  - **Row 2 (Final Relighting)**: `5. Final Matched (L_cal)` | `6. Final Day (w=0.45)` | `7. Final Sunset (w=0.45)` | `8. Final Night (w=0.45)`

![Stage 5 Reference Output: 2×4 Studio Relighting Sheet on Samurott #503 Front](images/07_stage5_studio_sheet_samurott_front.png)
*Stage 5 2×4 studio sheet reference (Samurott #503 Front): creative process maps (top row) and calibrated hybrid cel-relighting presets (bottom row).*

### Stage 6 — 360° Interactive Simulator & Mandatory Verification Gates (`build_interactive_demo.py`, `run_pipeline.py`)
- Auto-discovers all species in `configs/*.json` (sorted by National Dex `monsno`) and rebuilds `demo/interactive_relight_demo.html`:
  - **Grouped Pokémon UI & Stable Automation Hooks** (agents can target these directly without inspecting the HTML):
    - `#speciesSelect` (`<select>`, value = `<species>`, sorted by `#monsno`) + `#prevSpeciesBtn` / `#nextSpeciesBtn`
    - `#viewToggle button[data-view="front"|"back"]` (Front/Back switch within the selected Pokémon)
    - `#exportSheetBtn` (renders & downloads the 2×4 studio sheet PNG client-side in 1 click)
    - `window.SPRITE_APP`: `{ catalog, select(species, view), exportSheetPng(), getState() }`
  - Presets (`#presetBtns`): **Fixed** (`azimuth=0, elevation=55, wMatch=0.35, bright=1.10, aoWeight=0.56`), **Day**, **Sunset**, **Night**, **Matched**.
  - Automatic adaptive macro-surface cleanup (identical to Python Stage 5, no manual toggle).
  - Full 360° orbit with automatic backlight rim when `Lz < 0`; unchecking **Show 3D Light Indicator** (`#gizmoToggle`) locks mouse-drag light orbiting on the canvas.
- **Mandatory Numeric Gates (asserted automatically by `run_pipeline.py`)**:
  - `static_IoU >= 0.85` (configurable via `min_static_iou`; `[WARN]` logged if `< 0.96`; `1.0000` for non-animated-offset sprites)
  - `‖N‖ == 1.0 ± 1e-4`, `Nz >= 0.30`, `AO ∈ [0.35, 1.0]`
  - `seamless_false_splits == 0`, `same_color_diff_material_seams == 0`
  - `100%` opaque texel coverage in `256×128` `<view>_normal_atlas_v4.png`
  - `node --check` exit code `0` on embedded HTML JavaScript
- **Mandatory Visual Audit (1 image by default via `read_file`)**:
  1. `debug_audit_strip.png`: confirm clean flat de-shading (no lost eye/eyelid/lineart definition), accurate shadow map, crisp structural micro-details, zero broad-shadow leakage.
  2. *(On-demand only via `--sheets` or HTML5 `#exportSheetBtn`)*: `front_v4_hybrid_sheet.png` & `back_v4_hybrid_sheet.png` for full 2×4 visual presentation.

### Stage 7 — Eidos Runtime Packaging & Multi-Backend Integration (`export_eidos_assets.py`)
- **Binary `.esr` Pack Format (`ESR1`)**:
  - Filename: `<monsno>_<front|back>.esr` (or `<monsno>_f_<front|back>.esr` when `"female": true`).
  - **52-byte little-endian header** (`<4sIIHHHHQ3f2f`): `magic="ESR1"`, `monsno`, `is_back`, `atlas_w (256)`, `atlas_h (128)`, `asm_w`, `asm_h`, `atlas_alpha_hash` (FNV-1a 64-bit over the `256×128` opaque bitmask for `O(1)` runtime texture matching), `L_cal (x,y,z)`, `flame_uv (u,v)` (`-1,-1` if non-emissive).
  - **4 Raw GPU-Ready RGBA8 Payloads**: `atlas_albedo` (`256×128×4`), `atlas_nrm_ao` (`256×128×4`: `R=Nx, G=Ny, B=AO, A=mat_code`), `asm_albedo` (`asm_w×asm_h×4`), `asm_nrm_ao` (`asm_w×asm_h×4`).
- **Eidos Multi-Backend Runtime Integration**:
  - Supported across both **OpenGL / GLES3** and **SDL3 GPU** (**Vulkan**, **D3D12**, **Metal**) renderers.
  - On **Android**, packs are discovered from `$EIDOS_PUBLIC_DIR/remaster`.
  - **Monochrome Ground-Shadow & Hit-Flash Exclusion**: Battle ground shadows and monochrome damage/status flash passes are automatically excluded from normal-mapped relighting so they preserve crisp native BW visuals.
  - **In-Game Runtime Controls**: `Extras -> Sprite relighting` (enable/disable) and `Sprite lighting` (`Auto` / `Day` / `Sunset` / `Night` override).
