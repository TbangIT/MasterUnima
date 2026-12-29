# Complete Human Manual — 3D-Guided Sprite Remaster Pipeline for Pokémon Black & White (`MasterUnima`)

> **Who this manual is for**  
> This guide complements the AI agent docs ([AGENTS.md](../AGENTS.md) and [AGENT_PLAYBOOK.md](AGENT_PLAYBOOK.md)), written specifically for **human readers** (Italian edition: [HUMAN_MANUAL_IT.md](HUMAN_MANUAL_IT.md)), from zero prior graphics knowledge up to intermediate/advanced mastery.  
> Each section progresses through three levels:
> - **Level 1 — Beginner**: concrete everyday analogies, zero unexplained jargon.
> - **Level 2 — Technical**: process chain, design rationale, and V4 vs V5 differences.
> - **Level 3 — Expert**: actual equations, numeric ranges, and deterministic invariants.

---

## Table of Contents

1. [The Problem: Lighting 2D Pixel Art](#1-the-problem-lighting-2d-pixel-art)
2. [Essential Glossary](#2-essential-glossary)
3. [End-to-End Architecture, V4 vs V5 Comparison & Commands](#3-end-to-end-architecture-v4-vs-v5-comparison--commands)
4. [Stage 1 — 2D Sprite & Animation Extraction (`NARC`, `MCSS`, `NCEC`)](#4-stage-1--2d-sprite--animation-extraction-narc-mcss-ncec)
5. [Stage 2 — Inspection (`--init-config`) & 3D Guide (`Step A`, `A0`, `B Hybrid`)](#5-stage-2--inspection---init-config--3d-guide-step-a-a0-b-hybrid)
6. [Stage 3A — Border-Preserving De-Shading & Guarded 3D→2D Alignment](#6-stage-3a--border-preserving-de-shading--guarded-3d2d-alignment)
7. [Stage 3B — Seamless Merge, `HARD_ARMOR` 3D, `Step A+`, AO & `Step C`](#7-stage-3b--seamless-merge-hard_armor-3d-step-a-ao--step-c)
8. [Stage 4, 4b & 4c — Micro-Details, Full-Atlas Animation (`mepachi` + Multi-MC AO) & Emissive Zones](#8-stage-4-4b--4c--micro-details-full-atlas-animation-mepachi--multi-mc-ao--emissive-zones)
9. [Stage 5 — Hybrid Shading, Recommended Presets, Material Rim & Bloom](#9-stage-5--hybrid-shading-recommended-presets-material-rim--bloom)
10. [Stage 6 — `.esr` Export for `eidos`](#10-stage-6--esr-export-for-eidos)
11. [Resolved Edge Cases & DS `1×` Rotation Behavior](#11-resolved-edge-cases--ds-1-rotation-behavior)
12. [Values, Ranges & Telemetry Guide](#12-values-ranges--telemetry-guide)
13. [Project File Map](#13-project-file-map)

---

## 1. The Problem: Lighting 2D Pixel Art

### Level 1 — Beginner analogy
A *Pokémon Black & White* battle sprite (Nintendo DS, `50×50`–`112×112` pixels) is a flat drawing with shadows painted directly into its palette. Moving a virtual light across it only brightens or darkens the whole sprite uniformly like a cardboard cutout.

To make it respond to light like a volumetric object, we produce **4 pixel-aligned hidden maps**:

| Map | Everyday analogy | Visual appearance |
| :--- | :--- | :--- |
| **Albedo (`De-Shaded`)** | The sprite without painted shadows, showing only flat material color. | Clean flat colors with protected borders and structural lines. |
| **Normal Map** | A tiny "3D compass" per pixel indicating which direction the surface faces. | Blue-violet image (`B > 128` points toward the viewer). |
| **AO (`Ambient Occlusion`)** | How sheltered each pixel is inside creases or underneath overlapping limbs. | Grayscale (white = open, dark gray = crevice). |
| **Emissive Mask** | Which pixels emit their own light (flames, runes, electric energy). | Glowing regions over black. |

A **material map** (`mat 1..6`) distinguishes soft skin, rigid armor, claws, eyes, emissives, and outlines.

### Level 2 — Why hybrid 3D + 2D
- **2D only**: inflates silhouettes like a pillow without knowing overlapping part order.
- **3D only**: can diverge due to T-poses, thin protrusions (crests, curved tails), or 2D pixel-art "cheat perspective".

MasterUnima uses 3D as an anatomical consultant while keeping 2D pixels authoritative via deterministic mathematical guards.

![MasterUnima V5 Showcase Gallery with updated recommended presets](images/12_gen5_showcase_gallery.png)
*Historical V5 gallery across **12 Gen 5 species** (the 8 icons `Victini`, `Zoroark`, `Chandelure`, `Haxorus`, `Hydreigon`, `Volcarona`, `Reshiram`, `Genesect` + 4 pilots `Emboar`, `Liepard`, `Golurk`, `Zekrom`), uniform `86%` fill, solid dark wall + perspective floor, `w_match = 0.25`, `Bloom = 0.40×`, and baseline `Dir Light = 0.10` (pre-unification; the current unified [`cel_shader_v5.py`](../src/render/cel_shader_v5.py) default is **`Dir Light = 0.14`**).*

---

## 2. Essential Glossary

### DS Formats & Animation
- **`NARC`**: Nintendo DS archive; `a/0/0/4` stores battle sprites (20 files per `monsno`: male `+0/+2, +9/+11`; female `+1/+3, +10/+12`; normal palette `+18`, shiny `+19`).
- **`NCLR` / `NCGR`**: `NCLR` is the 16-color palette (`0` = transparent); `NCGR` is the `256×128` indexed pixel grid.
- **`Atlas` vs `Assembled`**: **Atlas** (`256×128`) holds disassembled sprite parts; **Assembled** is the assembled Frame-0 battle sprite.
- **`MCSS`** (*Multi-Cell Sprite System*): BW's 2D skeletal animation system composed of:
  - **`NCEC`**: atlas crop rectangles (body + optional eye rect).
  - **`NANR`**: timeline of cell, offset, rotation, and scale for one limb.
  - **`NMCR`**: multi-cell group ordered front-to-back.
  - **`NMAR`**: animation loop sequencing multiple `NMCR` groups.
- **`mepachi`**: vertically paired atlas eye rectangles (open eye on top, closed eye directly beneath).

### Geometry, Lighting & Metrics
- **`GLB` / `Draco` / `DAE`**: 3D model formats; `.glb` auto-downloads with `-M.glb` / `-F.glb` fallback, `.DAE` (Collada) works for local archives.
- **`LBS` (`Linear Blend Skinning`)**: weighted skeletal deformation (`M_j = W_j · IBM_j`).
- **`Jolteon`**: headless CPU 3D renderer (zero Blender) used in quasi-orthographic mode (`fov=4°` / `--lens 500`).
- **`EDT`**: Euclidean distance to the nearest boundary, used to sculpt convex forms.
- **`IoU` (`Intersection over Union`)**: overlap between two binary masks (`intersection / union ∈ [0, 1]`).
- **`Chamfer Distance` (`Ch`)**: average bidirectional pixel distance between two contours.
- **`Pearson r`**: linear correlation `∈ [-1, +1]` between two signals (e.g., 3D vs 2D shading).
- **`L_orig` / `L_cal`**: estimated original sprite light (`L_orig`) and calibrated reference light (`L_cal`).
- **`w_match`**: balance between `L_cal` and dynamic scene light (`0` = free, `1` = locked to `L_cal`).
- **`Case A / Case B`**: conservative 1px colored border (*sel-out*) protection during de-shading.
- **`Core-Mass Alignment` + `Shadow-Correlation Guard`**: percentile-based 3D→2D alignment gated by `+0.025 IoU` and `Δr_shadow >= -0.02`, with bit-exact `zoom()` fallback.
- **`Internal-Crease Cavity AO`**: subtle occlusion along internal creases, excluding outer silhouette pixels.
- **`Multi-MC Contact AO`**: `z_order` overhang contact AO propagated to non-Frame-0 atlas cells across all `NMCR` groups.
- **`Facing-Weighted Emissive Bounce`**: neighbor emissive spill weighted by `dot(N, dir_to_emissive)`.
- **`Grazing Rim` (`Dir Light`)**: subtle inner 2px border and ridge light differentiated by material (`mat 2/3`: `1.25 + 0.35·dark_t`, `mat 1`: `0.55`), default **`0.14`**.
- **Perceptual Luminance Guardrails (`Paletti Percettivi`)**: proportional darkening floors and brightening ceilings keyed to pixel luminance (`deep_min`, `shad_min`, `l_min`, final `[y_min, y_max]` clamp) to keep dark armor crisp in `Night` without washing out matte black fur in `Day`.
- **Hue-Safe Shadow Tinting**: blends cool shadows toward warm-amber neutral on warm yellows/golds (`warm_y`) so they never shift olive-green under `Sunset`/`Night`.
- **Bilateral Normal Coherence (`smooth_normals_coherence`)**: 1-pass 3×3 edge-preserving smoothing (`dot >= 0.90`) strictly inside each `(subpart_id, mat_id)`.
- **`inlaid_eye` Crater Fill**: fills inlaid eyes inside EDT masks (`pmask_edt`, `organic_volume`, `armor_volume`, and cell domes) so sockets never carve volcanic craters around eyes.
- **HD `zoom×` Quad Rasterization (`renderHdFrame`)**: renders rotated MCSS quads directly at native HD resolution (`W*zoom × H*zoom`, `imageSmoothingEnabled = false`), eliminating disappearing 1px head pixels during rotation.
- **`ESR2`**: upgraded binary pack format for `eidos` (**64-byte** header with `flags` bitmask + optional `atlas_emissive` / `asm_emissive` RGBA8 payloads and `--verify`).

---

## 3. End-to-End Architecture, V4 vs V5 Comparison & Commands

### True process chain

The pipeline separates a **one-time manual onboarding (Step 0)** from the automated chain executed by `run_pipeline.py`:

![MasterUnima V5 End-to-End Pipeline & True Decision Flow](images/00_pipeline_flowchart_en.png)
*Complete diagram synced with `run_pipeline.py`, `auto_pose.py`, and `deshade_and_normal.py`: direct `NARC → Stage 1` and `3D Model → Stage 2` inputs, `YES/NO` decision gates (`POSE_MISMATCH`, shadow-guarded `Core-Mass` / exact `zoom()` fallback, `emissive_zones`), true `Stage 2 → Stage 3A` dependency, and `Stage 4 → 4b → 4c → Gates → 5a/5b/6` outputs.*

### Why multiple 3D steps exist (orthogonal fixes, not patches)

A natural question is whether `Step A0`, `Step B`, `Core-Mass Alignment`, `Step A+`, and `Step C` are band-aids compensating for mediocre earlier steps. **They are not**: each solves an **independent, orthogonal** geometric or artistic mismatch, and each **self-skips cleanly** (`0 ms` or exact `zoom()` fallback) whenever it is not needed:

| Step | Orthogonal mismatch solved | When it runs / skips |
| :--- | :--- | :--- |
| **`Step A0`** | Broken 3D export axes (90°/180° flips) | Runs only if `POSE_MISMATCH = YES`; **skips (`0 ms`)** if already upright |
| **`Step B Hybrid`** | Unposed / T-pose rig vs battle stance | Runs only if still mismatched after `A0`; **skips (`0 ms`)** if already posed |
| **`Step A`** | Optimal global camera angle (`fov=4°`) | Runs when `camera_mode = "auto"` |
| **`Core-Mass Alignment`** | Thin protrusions (crests, long tails) distorting 3D tight bbox | Activates only if `+0.025 IoU` **and** `Δr_shadow >= -0.02`; else **exact `zoom()` fallback** |
| **`Step A+ Multi-View (±12°)`** | 2D pixel-art "cheat perspective" (impossible with one 3D camera) | Per-subpart switch only if gain `> +0.06` (`+0.04` when `cov < 0.60`) |
| **`Step C Confidence Gate`** | Genuine artistic divergence between 3DS model and 2010 DS sprite | Scales `occ_3d` toward neutral (`conf = clip(r_3d_sh / 0.20, 0, 1)`) so 2D AO stays clean |

### What changed from V4 to V5 (replacements & additions)

The stage layout stays consistent with V4; V5 **replaces** specific heuristics and **adds** full-atlas animation and emissive isolation:

| Component | V4 (previous) | V5 (current) | Change type |
| :--- | :--- | :--- | :--- |
| **MCSS extraction** | Frame 0 only (`NCER`) | Frame 0 + full animation banks (`NCEC/NANR/NMCR/NMAR`) | Addition |
| **Onboarding CLI** | Basic palette listing | `--init-config`, HSV ramps, `EYE?` from `NCEC` delta, `EMISSIVE?`/`CREASE?` | Replacement |
| **Border de-shading** | Palette mapping only | Conservative 1px `Case A/B` border preservation | Addition |
| **3D→2D alignment** | Tight bounding box | Percentile core-mass + `Δr_shadow >= -0.02` guard + `zoom()` fallback | Replacement |
| **`HARD_ARMOR` relief** | Primarily 2D bevel | `0.42 3D + 0.33 armor_vol + 0.25 bevel` (`ov_frac >= 0.35`) | Replacement |
| **AO** | `occ_z + occ_bw + occ_3d` (F0 only) | Updated weights + `occ_crease` + Multi-MC contact AO on animated cells | Replacement + addition |
| **`256×128` Atlas** | F0 scatter only (`normal_atlas_v4.png`) | Stage 4b (`v5_atlas/`): `NCEC` cells + 1:1 `mepachi` eye copy | Replacement |
| **Emissives & Bloom** | Uniform bounce on `mat=5` | Stage 4c (`emissive_zones.py`) + dual-lobe normal-facing bounce (`0.40×`) | Replacement + addition |
| **`Day/Sunset/Night` presets** | `w_match = 0.45` | **`w_match = 0.25`** (`fixed = 0.35`, `matched = 1.00`) | Update |
| **Grazing rim (`Dir Light`)** | Not present | 2px material-distinct rim (`mat 2/3`: `1.25 + 0.35·dark_t`, `mat 1`: `0.55`), default **`0.14`** | Addition |
| **Unified V5 Shader** | Separate Python vs JS math | Single source of truth **`src/render/cel_shader_v5.py`** (`0/255` Python↔JS parity, `smoothstep(soft=0.022)`, hue-safe shadows, perceptual guardrails, protected bloom, zero CPU-only neighbor loops) | Replacement |
| **Quad rotation (viewer)** | `1×` sampling (1px flicker) | **`renderHdFrame()`** at native HD `zoom×` resolution (zero dropped 1px pixels) | Replacement |
| **Binary `.esr` export** | `ESR1` (52 B, 4 payloads) | **`ESR2`** (64 B + `flags` + optional emissive RGBA8 payloads + `--verify`) | Update |
| **Audit & legacy cleanup** | 2×4 strip, `cel_render_v2.py` | **2×6** strip, 1-block telemetry, optional `--with-demo`, removed `cel_render_v2.py` | Simplification |

### Core commands

```bash
cd MasterUnima

# 1. Inspect a new species & write draft JSON (won't overwrite unless --force)
python3 inspect_species.py --species <name> --monsno <dex> --init-config

# 2. Run the pipeline (skips static 2x4 sheets & 41 MB monolith HTML by default)
python3 run_pipeline.py --species <name>
# Optional flags: --stage lighting | --sheets | --with-demo

# 3. Rebuild lightweight animated viewer (60 FPS)
python3 src/render/build_pilot_animated_demo.py

# 4. Export .esr (ESR2) packs for eidos and round-trip verify
python3 export_eidos_assets.py --out ../eidos_data/remaster --verify
```

*(External paths resolve via `src/paths.py` using `EIDOS_NARC`, `JOLTEON_BIN`, and `HULLYEAH_BIN`.)*

---

## 4. Stage 1 — 2D Sprite & Animation Extraction (`NARC`, `MCSS`, `NCEC`)

**Code**: [src/extractor/extract_bw_sprites.py](../src/extractor/extract_bw_sprites.py)

1. Reads `a/0/0/4` for the requested `--monsno` (supports `--female` slots `+1/+3`, `+10/+12`).
2. `assemble_frame0` applies `in_atlas` bounds-checking with zero-padding for oversized OAMs (e.g., `#635 Hydreigon`).
3. Outputs `<view>_atlas.png`, `<view>_assembled.png`, `<view>_atlas_coords.npy`, `<view>_part_id.npy`, and **`<view>_mcss_anim.json`** (`NCEC/NANR/NMCR/NMAR` matching `aletheia/src/game/arm9/mcss.c`).
4. Gate: `static_IoU >= 0.85` (`min_static_iou` override; logs `[WARN]` below `0.96`).

![Stage 1: Exact MCSS extraction on Samurott #503](images/01_stage1_mcss_extraction.png)
*Raw `256×128` NCGR atlas → `part_id` layers → exact Frame-0 assembled sprite.*

![Gender variants comparison: Unfezant and Jellicent (M/F)](images/11_gender_variants_comparison.png)
*Historical V5 female variants snapshot (`--female`, NARC slots `+1/+3`, `+10/+12`, `-M.glb` / `-F.glb` models) on `Unfezant #521` and `Jellicent #593`: `w_match = 0.25`, `eye_d = 0.0`, `atlas = 100%`, baseline `Dir Light = 0.10` (current default: **`0.14`**).*

---

## 5. Stage 2 — Inspection (`--init-config`) & 3D Guide (`Step A`, `A0`, `B Hybrid`)

**Code**: [inspect_species.py](../inspect_species.py) *(Step 0)*, [src/model3d/load_glb.py](../src/model3d/load_glb.py), [src/model3d/analyze_3d_models.py](../src/model3d/analyze_3d_models.py), [src/model3d/auto_pose.py](../src/model3d/auto_pose.py) *(Stage 2)*

This section covers two **separate moments** in the workflow:

### Step 0 — One-time onboarding (`inspect_species.py --init-config`)
Run **once per species**, before `run_pipeline.py`, to inspect palette ramps, `NCEC` eye rects, and draft `configs/<species>.json` (never overwritten unless `--force`):
- `EYE?`: palette indices differing between open and closed `NCEC` eye rects.
- `RAMP#k`: HSV grouping (hue `≤ 28°`, sat `≤ 0.35`) with automatic `"lit:<idx>"` mapping.
- `OUTLINE?` (`bg_touch ≥ 35%` or `luma < 45`), `CREASE?` (`45 ≤ luma < 75`), `EMISSIVE?` (`luma ≥ 155` and `sat ≥ 0.55`).

### Stage 2 — Automated 3D guide (`run_stage_3d` inside `run_pipeline.py`)
Uses only the 2D silhouette extracted in **Stage 1** to prepare the 3D reference (completely independent of de-shading):
- **Quasi-orthographic camera (`fov=4°`, `--lens 500`)**: eliminates perspective distortion.
- **`Step A`, `POSE_MISMATCH` & `Step A0`**: bounded sweep (`front az ∈ [+12°, +48°]`, `back az ∈ [-160°, -122°]`, `el ∈ {4°, 12°, 20°}`). **`POSE_MISMATCH = YES`** triggers if and only if **`|log(aspect_3d / aspect_2d)| > 0.45`** OR **`fg_cov < 0.08`** OR **`iou < 0.42`**. Only then does **Step A0** test all 24 orthogonal 90° orientations, accepting a rotation only if `ΔIoU >= +0.10` **and** `Δloss >= 0.50` (`0 ms` overhead on upright models).
- **`Step B Hybrid`**: runs only if `POSE_MISMATCH = YES` remains after `A0` (or when `pose_mode = "auto_hybrid"`). 6-stage progressive LBS solver (`Waist/Spine` with `head_is_upright` guard, `Head`, masked `Crests/Arms`, `Tail base`, `Tail tip` capped `±90°`, final sweep + dedicated Back pass if `back IoU < 0.42`, kept only if `ΔIoU > +0.03`). Skipped in `0 ms` if already posed.

*(Each step addresses an orthogonal mismatch summarized in [Section 3](#why-multiple-3d-steps-exist-orthogonal-fixes-not-patches) and self-skips when unneeded.)*

![Stage 2 Step A: 3D clay alignment on Samurott #503](images/02_stage2_pose_check_stepA.png)
*`pose_check.png` (Step A): `2D Front | 3D Front | 2D Back | 3D Back`.*

![Stage 2 Step B Hybrid: 6-stage auto-posing on Serperior #497](images/03_stage2_stepB_autoposing_serperior.png)
*Step B Hybrid on Serperior (`#497`): straight 3D rig → auto-coiled Front and Back poses.*

---

## 6. Stage 3A — Border-Preserving De-Shading & Guarded 3D→2D Alignment

**Code**: [src/lighting/deshade_and_normal.py](../src/lighting/deshade_and_normal.py), [src/lighting/sculpt_v2.py](../src/lighting/sculpt_v2.py)

### De-shading & material IDs
- Use `"base_rgb": "lit:<idx>"` only for light/shadow steps of the **same** surface ramp.
- Distinct colors, eyes, emissives, and internal colored lineart keep `"base_rgb": "palette"`.
- `mat`: `1` organic, `2` hard armor, `3` claws/teeth, `4` eyes, `5` emissive, `6` outline.

### Border preservation (`apply_border_preserving_deshade`)
- **Case A** (lit-side 1px *sel-out* border): `0.72 × pal_rgb + 0.28 × lit_base_rgb`, protected as `MAT_OUTLINE` (`shadow = -0.35`), 1-pass curve continuation.
- **Case B** (shadowed-side 1px colored border, `luma >= 36.0`): `0.55 × pal_rgb + 0.45 × neutral_sibling`.

### Core-mass 3D→2D alignment & where each guard runs
`compute_3d_to_2d_transform` evaluates the endpoint-aligned tight-bbox baseline and percentile core-mass crops `(5,95)`, `(8,92)`, `(12,88)` (aspect ratio in `[0.72, 1.38]`) plus bounded local refinement.

The guards fire at **two distinct points** because 3D clay shadows (`sh3d`) do not exist yet during Stage 3A:
1. **Inside Stage 3A (`deshade_and_normal.py`)**: consumes Stage 2's `ref_normal.npy` / `ref_mask.npy` and runs `align_3d_to_2d` with the pure silhouette guard **`IoU >= base_iou + 0.025`** solely to estimate `L_orig` and produce `shadow_map.npy`.
2. **At the Stage 3A → Stage 3B bridge (`_build_multiview_bank_3d` in `run_pipeline.py` + `sculpt_v3.py`)**: once Jolteon renders 3D clay shadows `sh3d` against Stage 3A's `shadow_map.npy`, the **full dual guard** applies — `IoU >= base_iou + 0.025` **and** shadow Pearson `r` drop `<= 0.02` (`cand_r >= base_r - 0.02`).

If a candidate fails, it returns `is_override = False` and executes the exact `scipy.ndimage.zoom()` path (`0.0000` drift), protecting thin curved silhouettes such as `liepard_back`.

![Updated 2×6 debug audit strip on Samurott #503](images/04_stage3_deshade_audit_samurott.png)
*New compact 2×6 audit strip (`Vanilla | De-Shaded | Shadow | Normal V5 | AO V5 | Det+Emissive`) on Samurott (`#503`).*

---

## 7. Stage 3B — Seamless Merge, `HARD_ARMOR` 3D, `Step A+`, AO & `Step C`

**Code**: [src/lighting/sculpt_v3.py](../src/lighting/sculpt_v3.py) *(fed by `_build_multiview_bank_3d` in [run_pipeline.py](../run_pipeline.py))*

- **3A → 3B bridge (`_build_multiview_bank_3d`)**: consumes Stage 2's posed 3D mesh and Stage 3A's `shadow_map.npy`, renders Jolteon `sh3d` across 3 cameras (`main`, `±12°`), runs `align_3d_to_2d` / `align_3d_shadow_to_2d` under the **dual guard (`+0.025 IoU` and `Δr_shadow >= -0.02`)** with exact `zoom()` fallback, and finishes with **`Step A+` Multi-View (`±12°`, `+0.06` margin, or `+0.04` when `cov < 0.60`)**: resolves 2D pixel-art "cheat perspective" by choosing per-subpart between the main camera and two cousins (`0.65·cov + 0.35·max(0, corr)`).
- **`unify_same_color_materials`** (`same_color_diff_material_seams == 0`) and **`segment_seamless_subparts_v3`** with fixed-point closure (`seamless_false_splits == 0`) *(used inside the bridge for `Step A+` scoring and inside `sculpt_v3.py`)*.
- **Uncapped large-volume macro EDT**: extended radii (`rad_macro` up to **`28.0` px**, `irad_macro` / `irad_m` up to **`28.0` px**, deeper `OVOID_VOLUME` macro) with macro 3D blend weight raised to **`0.22`** for smooth curvature across wide torsos/limbs.
- **`inlaid_eye` Crater Fill**: inlaid eyes (`MAT_EYE & ~bg_near`) are filled inside `pmask_edt`, `organic_volume`, and `armor_volume` so EDT never carves dark craters around eye sockets (fixing anomalous eye-edge shadows such as Victini).
- **`HARD_ARMOR` 3D fusion**: bridges 1px internal outlines (`armor_volume`, $\vec{N}_{\text{vol}}$); when `ov_frac >= 0.35`, blends:

$$
\vec{N}_{\text{armor}} = \text{normalize}\left(0.42 \vec{N}_{3D} + 0.33 \vec{N}_{\text{vol}} + 0.25 \vec{N}_{\text{bevel}}\right)
$$

- **Bilateral normal coherence (`smooth_normals_coherence`)**: 1-pass 3×3 edge-preserving smoothing (`dot_thresh = 0.90`, ~25.8°) strictly inside each `(subpart_id, mat_id)` to remove stair-stepping without blurring sharp creases.

- **Inter-part & internal-crease cavity AO**:
  - `occ_z` (distinct subpart `z_order` overhang, excluding `MAT_EYE` and `MAT_EMISSIVE`): `0.38·d1 + 0.20·d2 + 0.32·sh1 + 0.22·sh2 + 0.12·sh3 + 0.24·d1_direct` (clipped to `0.92`).
  - `occ_crease` (internal outlines only, excluding outer 2px silhouette): `0.20` on `MAT_HARD_ARMOR`, `0.10` on `MAT_ORGANIC`/`MAT_CLAW`, attenuated `65%` on lit areas.
  - **`Step C`**: `conf_3d = clip(r_3d_sh / 0.20, 0, 1)`, `sh3d_gated = 0.65·(1 - conf_3d) + sh3d·conf_3d`.
  - Fused: `occ_total = clip(0.64·occ_z + 0.42·occ_bw + 0.30·occ_3d + occ_crease, 0, 0.65)`, `AO ∈ [0.35, 1.0]`.

![Updated V5 anatomy on Samurott #503](images/06_stage3_normal_ao_anatomy.png)
*Step-by-step V5 construction on Samurott Front: 1. Vanilla → 2. De-Shaded V5 → 3. Material IDs → 4. Sub-Parts → 5. Normal V5 → 6. AO V5 → 7. Micro-Details → 8. Full V5 Normal Atlas `256×128`.*

---

## 8. Stage 4, 4b & 4c — Micro-Details, Full-Atlas Animation (`mepachi` + Multi-MC AO) & Emissive Zones

Data flows **non-destructively** from Frame 0 to the complete animated atlas:
`Stage 4 (assembled Frame 0 in v4_detail/)` → `Stage 4b (1:1 F0 scatter + non-F0 animated cell completion in v5_atlas/)` → `Stage 4c (emissive mask on v5_atlas/ with normals untouched)`.

### Stage 4 — Frame-0 micro-details (`src/lighting/preserve_micro_details.py`)
Operates strictly on the **assembled Frame-0 sprite** (`v4_detail/`): local relative shadow contrast (`sh_nbr - sh_px >= 0.30`, `|ΔRGB| <= 12`), deep-tone 1–2px structural lineart (`shadow <= -0.60`, `thin_frac >= 0.85`, 85% pigment), and dedicated `eye_rim`.

![Updated 2×6 debug audit strip on Emboar #500](images/05_stage3_deshade_audit_emboar.png)
*2×6 audit strip on Emboar (`#500`): the rightmost column highlights isolated emissive mane/beard pixels without affecting the matching belt swirls.*

### Stage 4b — Full `NCEC` Atlas V5 (`src/lighting/atlas_cells.py`)
Writes `out/lighting/<species>/v5_atlas/`:
1. **1:1 F0 scatter**: copies the already-refined `v4_detail/` Frame-0 pixels directly into the `256×128` atlas without recomputing them.
2. **`unify_same_color_materials` across all passes (Pass 1, 2 & 3)**: eliminates material seams across the entire `256×128` atlas (`atlas_seams = 0`).
3. **Pass 1 (`mepachi` eyes)**: isolates `eye_delta`, promotes sclera/iris to `MAT_EYE`, and copies ALL identical open→closed pixels 1:1 (`max_eye_identical_nrm_diff == 0.0`, `max_eye_identical_ao_diff == 0.0`).
4. **Pass 2–3 (non-F0 body cells & islands)**: in Pass 2a, F0 extrapolation (`src_f0`) uses **only** structural interior pixels (excluding `MAT_OUTLINE`, `MAT_EYE`, `MAT_EMISSIVE`). `_compute_cell_dome_and_ao` bridges both 1px internal outlines and **`inlaid_eye`**, applies material-distinct curvature (`MAT_HARD_ARMOR`: `grad=1.65`, `nz = 0.56 + 0.24·u`; `MAT_ORGANIC`: `grad=1.45`, `nz = 0.64 + 0.24·u`), adds `occ_bw` + `occ_crease`, runs **`smooth_normals_coherence(dot_thresh=0.90)`**, and applies Stage 4 micro-details.
5. **Pass 4 (`_apply_multi_mc_contact_ao`)**: assembles every `NMCR` group (plus swapping alternate cells) and scatters real `z_order` overhang contact AO strictly onto non-F0 pixels (never modifying F0, closed-eye copies, `MAT_EYE`, or `MAT_EMISSIVE`), excluding seamless same-material / near-identical flat-albedo (`max|ΔRGB| <= 2`) joints from `d1_direct`.

### Stage 4c — Emissive Zones (`src/lighting/emissive_zones.py`)
Runs **on top of** `v5_atlas/`, declared via `emissive_zones` in `configs/<species>.json`:
- `mode: "cells"` when non-emissive regions share palette colors with flames/energy (e.g., Emboar).
- `mode: "palette"` when emissive palette indices are unique (e.g., Golurk, Zekrom).
- Supports `palette_indices` (`alpha=255`) and optional `soft_palette_indices` (`alpha=90`).
- Restores vanilla RGB and `AO = 1.0`, enforcing `emissive_normal_diff == 0.0`.

![V5 full-atlas animation comparison: 1:1 mepachi eyes and Multi-MC AO continuity on Liepard #510](images/15_v5_animation_eyes_multimc.png)
*Stage 4b on `Liepard #510 Front` (`Day w_match = 0.25`, uniform `86%` fill, baseline `Dir Light = 0.10` snapshot): 1:1 open→closed **`mepachi`** eye transfer (**`eye_d = 0.0`**) and continuity across `MC 2 (t=41)`, `MC 0 (t=42)`, and `MC 1 (t=162)` via **Multi-MC Contact AO** (`LEGS Nz_p10: 0.879 → 0.867`, `LEGS luma: 108.0 → 108.0`).*

![A/B Emissive Zones and normal-facing Bloom (OFF vs ON 0.40×)](images/13_v5_emissive_bloom_ab.png)
*Stage 4c + bloom on `Night` (`w_match = 0.25`, solid dark stage, baseline `Dir Light = 0.10` snapshot): `Vanilla BW`, `Emissive Mask`, **`V5 Bloom OFF`**, and **`V5 Bloom ON (0.40×)`**. Directional `toward / away` ratios: `Emboar 5.72×` (`mode: "cells"`, `1932b/758s`), `Golurk 5.43×` (`mode: "palette"`, `239b/0s`), `Zekrom 2.53×` (`palette+soft`, `388b/411s`). Normal map untouched (`emissive_normal_diff = 0.0`).*

---

## 9. Stage 5 — Hybrid Shading, Recommended Presets, Material Rim & Bloom

**Code**: [src/render/cel_shader_v5.py](../src/render/cel_shader_v5.py) *(single Python↔JS reference)*, [src/render/cel_render_v4_hybrid.py](../src/render/cel_render_v4_hybrid.py), [src/render/build_pilot_animated_demo.py](../src/render/build_pilot_animated_demo.py), [src/render/build_interactive_demo.py](../src/render/build_interactive_demo.py)

### Hybrid equation, `smoothstep` bands & unified presets (`PRESETS_V5`)
$$s_{\text{hybrid}} = w_{\text{match}} (\vec{N}\cdot\vec{L}_{\text{cal}}) + (1 - w_{\text{match}}) (\vec{N}\cdot\vec{L}_{\text{dyn}}), \qquad \text{shade} = s_{\text{hybrid}} \cdot ((1 - w_{\text{ao}}) + w_{\text{ao}} \cdot \text{AO})$$

With `ez_pos = clamp(e.z, 0.15, 0.98)`: `t_mid = 0.20 + 0.56·ez_pos`, `t_deep = max(0.04, t_mid - 0.26)`, `t_catch = min(0.93, t_mid + 0.20)`, and crisp `smoothstep(soft = 0.022)`. The shader is **strictly per-pixel** (plus the 2px `near_sil` alpha mask), with zero CPU-only neighbor cleanup loops — guaranteeing **`0/255` Python↔JS parity** and direct 1:1 portability to GLSL/HLSL in `eidos`.

| Preset | `Azimuth` / `Elevation` | `w_match` | `bloom_mult` | `light` / `shadow` / `deep` | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Fixed`** | `0°` / `+55°` | `0.35` | `0.35` | `(1.02,1.02,1.00)` / `(0.74,0.72,0.80)` / `(0.56,0.54,0.66)` | Fixed overhead lighting (`bright=1.10`, `aoWeight=0.56`). |
| **`Day`** | `+48°` / `+35°` | **`0.25`** | `0.25` | `(1.00,0.99,0.96)` / `(0.72,0.70,0.78)` / `(0.54,0.52,0.64)` | Responsive clean daylight. |
| **`Sunset`** | `+50°` / `+14°` | **`0.25`** | `0.70` | `(0.98,0.82,0.66)` / `(0.48,0.42,0.64)` / `(0.34,0.29,0.50)` | Cool violet shadows + warm rim (`0.22`). |
| **`Night`** | `-38°` / `+44°` | **`0.25`** | `1.00` | `(0.76,0.82,0.94)` / `(0.40,0.44,0.64)` / `(0.28,0.31,0.48)` | Cool moonlight + blue rim (`0.20`). |
| **`Matched`** | `0°` / `+30°` | `1.00` | `0.25` | `(1.00,1.00,0.99)` / `(0.72,0.70,0.78)` / `(0.54,0.52,0.64)` | Reference locked to calibrated `L_cal`. |

### Perceptual guarantees of the unified shader (`cel_shader_v5.py`)
- **Hue-Safe Shadow Tinting (`warm_y`)**: `warm_y = smoothstep(0.08, 0.35, R-B) · smoothstep(0.28, 0.65, G)` blends cool shadows 60% toward warm-amber neutral so pure yellows/golds (Emboar, Liepard, Samurott, Victini) never turn olive-green under `Sunset`/`Night`.
- **Proportional Perceptual Guardrails (zero gray washout)**:
  - Proportional shadow floors: `deep_min = 0.36 + 0.30·dark_t`, `shad_min = 0.50 + 0.28·dark_t`.
  - Proportional dark-surface lit lift (`l_min = 0.80 + 0.16·dark_t`) and highlight headroom (`1 - 0.06·hi_w`).
  - **Material-strict catchlight**: pronounced gleams target `MAT_HARD_ARMOR` / `MAT_CLAW`, leaving matte black fur (Emboar) rich and deep.
  - **Final hue-preserving luminance clamp**: `[y_min, y_max]` with `y_min = luma·(0.32 + 0.30·dark_t)` and `y_max = min(1.0, luma·(1.36 - 0.18·hi_w) + (0.14 if hard else 0.05))`.
  - **Outlines `mat = 6`**: untouched by guardrails, rim, and bloom.

### Two distinct Stage 5 outputs
- **Stage 5a — Static 2×4 studio sheets (`cel_render_v4_hybrid.py`, `--sheets` / `--stage render`)**: assembles Frame 0 directly from **`v5_atlas/`** (including `emissive_rgba`, `bloom_radius`, `bloom_strength`) and renders through **`cel_shader_v5.py`** under `Matched` (`w_match = 1.00`) and `Day / Sunset / Night` (`w_match = 0.25`) with protected dual-lobe bloom. *(`--with-demo` uses `build_interactive_demo.py` to rebuild the optional 41 MB static monolith.)*
- **Stage 5b — Animated V5 simulator (`build_pilot_animated_demo.py` → `demo/pilot_animated.html` + `demo/pilot_data.js`)**: **auto-discovers** all species with complete `v5_atlas/` folders sorted by `monsno`, mirrors `cel_shader_v5.py` 1:1 (**`0/255` parity**), **rasterizes rotated quads at native HD (`renderHdFrame()`, `W*zoom × H*zoom`, `imageSmoothingEnabled = false`)** eliminating disappearing 1px head pixels, and adds a feathered floor glow under the sprite.

### Recommended defaults in `pilot_animated.html` & `cel_shader_v5.py`
- **`Dir Light Intensity`: `0.14`** *(range `0.00..1.50`)* — 2px inner-border and grazing ridge light differentiated between hard materials (`mat 2/3`: **`1.25 + 0.35·dark_t`**) and organic (`mat 1`: **`0.55`**).
- **`Bloom Intensity`: `0.40×`** *(range `0.00×..2.00×`)* — protected separable dual-lobe bloom: **zero spill** on `MAT_OUTLINE (6)` and `MAT_EYE (4)`, body spill `0.65·facing`, core `0.20`, halo `max_b^0.85 · gain · 0.85`, and `0.35×` screen-halo attenuation over opaque non-emissive body (`0.0` on outline/eyes).

![Updated 2×4 studio sheet: Samurott Front](images/07_stage5_studio_sheet_samurott_front.png)
![Updated 2×4 studio sheet: Samurott Back](images/08_stage5_studio_sheet_samurott_back.png)
![Updated 2×4 studio sheet: Emboar Front](images/09_stage5_studio_sheet_emboar_front.png)
![Updated 2×4 studio sheet: Serperior Front](images/10_stage5_studio_sheet_serperior_front.png)
*2×4 studio sheets: `Samurott Front/Back` and `Emboar Front` are freshly regenerated via the unified **`cel_shader_v5.py`** directly from `v5_atlas/` (`w_match = 0.25`, `Dir Light = 0.14`, perceptual guardrails, hue-safe shadows, protected bloom `0.40×`). `Serperior Front` shows the prior V5 baseline.*

![A/B Material-distinct Dir Light grazing rim (OFF vs ON 0.10)](images/14_v5_dirlight_rim_ab.png)
*Historical A/B snapshot on `Day` (`w_match = 0.25`, `Bloom = 0.00×`, baseline `Dir Light = 0.10` / `1.12×` vs `0.72×`): in the current unified shader the default is **`Dir Light = 0.14`** with multipliers `1.25 + 0.35·dark_t` (`mat 2/3`) and `0.55` (`mat 1`).*

---

## 10. Stage 6 — `.esr` Export for `eidos`

**Code**: [export_eidos_assets.py](../export_eidos_assets.py)

`export_eidos_assets.py` automatically prefers `v5_atlas/` when present and builds `<monsno>[_f]_<front|back>.esr` in the upgraded **`ESR2`** format:
- **64-byte little-endian header (`<4sIIHHHHQ3f2fffII`)**: `magic="ESR2"`, `monsno`, `flags` (`bit 0 = is_back`, `bit 1 = is_female`, `bit 2 = has_emissive`), atlas/assembled dimensions, **FNV-1a 64-bit** `atlas_alpha_hash`, `L_cal`, `flame_uv`, `bloom_radius`, `bloom_strength`, `emissive_bright_px`, `emissive_soft_px`.
- **4 base RGBA8 payloads**: `atlas_albedo`, `atlas_nrm_ao` (`R=Nx, G=Ny, B=AO, A=mat_id_code`), `asm_albedo`, `asm_nrm_ao`.
- **2 conditional emissive RGBA8 payloads** *(only when `flags & 4`)*: `atlas_emissive`, `asm_emissive`.
- **`--verify` flag**: round-trip checks header, exact byte length, FNV-1a hash, normal/AO invariants, and emissive pixel counts (`bright`/`soft`). *(Note: `eidos`'s runtime loader will need updating from `ESR1` to `ESR2` to consume the new emissive payloads.)*

---

## 11. Resolved Edge Cases & DS `1×` Rotation Behavior

| Symptom / Edge case | Root cause | Active solution |
| :--- | :--- | :--- |
| `<polylist>` 0 tris, 90°/180° rotated meshes, `AuraSkin`, oversized OAMs, raw `NCEC` with `16/17` cells | Mixed Collada/GLB exports, large sprites, and `count=0x10/0x11` colliding with LZ10/LZ11 magic bytes (`zoroark`, `haxorus`, `hydreigon`) | Fan triangulation, `M_node @ BSM`, prop filtering, `in_atlas` zero-pad, `count * 48 + 16 == len(raw)` check before `decompress_lz`, Step A0 24 orientations |
| 1px colored borders washed out by de-shading | Uniform flattening on silhouette edges | `apply_border_preserving_deshade` (`Case A/B`) |
| Eye-blink normal/AO seam | Missing open→closed `NCEC` transfer | `atlas_cells.py` copies identical pixels 1:1 (`eye_d = 0.0`) |
| Tall crests / curved tails distorting 3D bbox | Tight-bbox scaling sensitivity | Core-mass percentiles + `Δr_shadow >= -0.02` guard + exact `zoom()` fallback |
| Shadow/normal jump between `MC 2 → MC 0` | Non-F0 cells processed without `z_order` context | F0-calibrated dome + Pass 4 `_apply_multi_mc_contact_ao` |
| **Anomalous eye-edge shadow (e.g., Victini)** | Inlaid eyes (`MAT_EYE`) treated as empty holes by EDT, carving socket craters | **`inlaid_eye` crater-fill** in `sculpt_v3.py` and `_compute_cell_dome_and_ao` (`atlas_cells.py`) |
| **Yellows/golds turning olive-green in `Sunset`/`Night`** | Direct multiply against cool blue/violet shadows | **Hue-safe shadow tinting (`warm_y`)** in `cel_shader_v5.py` (60% warm-amber neutral blend) |
| **Dark armor crushed at Night / black fur washed out in Day (Zekrom / Emboar)** | Flat additive lift or missing luminance-scaled floors | **Proportional perceptual guardrails** (`deep_min`, `shad_min`, `l_min`, `[y_min, y_max]` clamp) + material-strict catchlight |
| **Bloom haze fogging faces, eyebrows, or flame borders** | Unmasked emissive spill / screen halo over dark lines | **Protected bloom**: zero spill/halo on `MAT_OUTLINE (6)` and `MAT_EYE (4)`, `0.65×` body spill, `0.35×` halo on opaque non-emissive body |
| **1px details flickering on rotating heads (e.g. Liepard forehead)** | `GL_NEAREST` sampling at **`1×` DS resolution (`256×192`)** | Identical at `1×` DS in Vanilla and V5 (100% of pixels remain intact in the atlas). In **`pilot_animated.html`** this is now **fixed** via **`renderHdFrame()`** at native HD `zoom×` resolution, matching `eidos` at HD scale. |

---

## 12. Values, Ranges & Telemetry Guide

| Metric | Theoretical range | Healthy range | Better direction | What it measures |
| :--- | :---: | :---: | :---: | :--- |
| **`static_IoU`** | `0.00 – 1.00` | `0.96 – 1.00` (`>= 0.85` min) | **↑ Higher** | Frame-0 MCSS match vs static reference sprite |
| **`IoU_3d`** | `0.00 – 1.00` | `0.50 – 0.80` (curved: `>= 0.30`) | **↑ Higher** | 3D mask vs 2D silhouette overlap |
| **`StepC conf`** | `0.00 – 1.00` | `0.70 – 1.00` | **↑ Higher** | 3D cast-shadow trust weight |
| **`r_3d_sh`** | `-1.00 – +1.00` | `>= +0.20` | **↑ Higher** | 3D shadow vs 2D painted shadow correlation |
| **`r_raw / r_smooth`** | `-1.00 – +1.00` | `0.65 – 0.94` | **↑ Higher** | Sculpted normal fidelity vs `L_cal` |
| **`Nz_min`** | `0.00 – 1.00` | `0.35 – 0.80` (gate `>= 0.30`) | **↔ Balanced** | Steepest normal angle (never `< 0.30`) |
| **`Nz_p10`** | `0.00 – 1.00` | `0.76 – 0.90` | **↔ Balanced** | Slope of the 10% most curved pixels |
| **`AO mean`** | `0.35 – 1.00` | `0.76 – 0.91` | **↔ Balanced** | Overall AO brightness (`>0.93` flat, `<0.70` muddy) |
| **`AO p10`** | `0.35 – 1.00` | `0.50 – 0.75` | **↔ Balanced** | Depth of primary creases |
| **`AO std`** | `0.00 – 0.30` | `0.10 – 0.19` | **↔ Balanced** | Crease-to-open contrast |
| **`border A / B`** | `0 – N px` | Sprite-dependent | **Informational** | Preserved border pixels (`A` lit, `B` shadowed) |
| **`em b / s`** | `0 – N px` | `0` if non-emissive | **Informational** | Bright (`b`) and soft (`s`) emissive atlas pixels |
| **`eye_d`** | `>= 0.0` | **`0.0`** | **↓ Must be `0.0`** | Open-vs-closed normal/AO diff on identical eye pixels |
| **`emissive_nrm_diff`** | `>= 0.0` | **`0.0`** | **↓ Must be `0.0`** | Unintended normal perturbation in emissive pass |
| **`splits / seams`** | `0 – N` | **`0`** | **↓ Must be `0`** | Unwanted MCSS or F0 material seams |
| **`atlas_seams`** | `0 – N` | **`0`** | **↓ Must be `0`** | Material seams checked across the full `256×128` atlas |
| **`Python↔JS parity`** | `0 – 255` | **`0/255`** (`<= 1/255`) | **↓ Must be `0`** | Max per-channel diff between `cel_shader_v5.py` and JS `shadeBuffer` across all 5 presets |
| **`atlas cov`** | `0% – 100%` | **`100.0%`** | **↑ Must be `100%`** | Opaque atlas texels covered with valid normals/AO |
| **`w_match`** (`Day/Sunset/Night`) | `0.00 – 1.00` | **`0.25`** (`0.35` Fixed, `1.00` Matched) | **↔ Balanced** | Balance between `L_cal` and dynamic light |
| **`Dir Light Intensity`** | `0.00 – 1.50` | **`0.14`** | **↔ Balanced** | Subtle inner-border/ridge grazing rim |
| **`Bloom Intensity`** | `0.00× – 2.00×` | **`0.40×`** | **↔ Balanced** | Colored bloom and floor light pool intensity |
| **`toward/away bounce`** | `>= 1.00×` | `>= 2.5×` | **↑ Higher** | Facing vs back-facing emissive spill contrast |

Sample `verify_gates` output:
```text
[GATE PASS zekrom/front] static=1.0000 IoU_3d=0.533 conf=1.00 r_raw=0.724 | AO=0.824(p10=0.604,std=0.154) | border=A63/B0 em=388b/411s eye_d=0.0 splits=0 atlas=100%
```

---

## 13. Project File Map

| File | Role |
| :--- | :--- |
| [AGENTS.md](../AGENTS.md) | Quick-start guide for AI agents |
| [docs/AGENT_PLAYBOOK.md](AGENT_PLAYBOOK.md) | Full technical spec for AI agents |
| [docs/HUMAN_MANUAL.md](HUMAN_MANUAL.md) | **This complete human manual (EN)** |
| [docs/HUMAN_MANUAL_IT.md](HUMAN_MANUAL_IT.md) | Complete human manual (IT) |
| [inspect_species.py](../inspect_species.py) | Species inspector, `.glb` download, `NCEC` `EYE?`, HSV ramps, `EMISSIVE?`, `--init-config` |
| [run_pipeline.py](../run_pipeline.py) | Single-species pipeline, shadow guard, 1-block telemetry & 2×6 strip |
| [export_eidos_assets.py](../export_eidos_assets.py) | `.esr` (**`ESR2`**, 64 B + optional emissive + `--verify`) exporter (prefers `v5_atlas/`) |
| [src/extractor/extract_bw_sprites.py](../src/extractor/extract_bw_sprites.py) | NARC/MCSS decoder + `NCEC/NANR/NMCR/NMAR` extraction |
| [src/model3d/load_glb.py](../src/model3d/load_glb.py) | Draco `.glb` download & glTF 2.0 LBS rest-pose |
| [src/model3d/analyze_3d_models.py](../src/model3d/analyze_3d_models.py) | Quasi-orthographic Jolteon bridge (`fov=4°`) |
| [src/model3d/auto_pose.py](../src/model3d/auto_pose.py) | Step A, Step A0 & 6-stage LBS Step B Hybrid |
| [src/lighting/deshade_and_normal.py](../src/lighting/deshade_and_normal.py) | Declarative de-shading, `Case A/B` & guarded `compute_3d_to_2d_transform` |
| [src/lighting/sculpt_v2.py](../src/lighting/sculpt_v2.py) | Shared helpers & synchronized `align_3d_shadow_to_2d` |
| [src/lighting/sculpt_v3.py](../src/lighting/sculpt_v3.py) | Seamless merge, macro EDT `24–28 px`, `inlaid_eye` fill, `smooth_normals_coherence`, `HARD_ARMOR` 3D, inter-part/cavity AO, Step C |
| [src/lighting/preserve_micro_details.py](../src/lighting/preserve_micro_details.py) | Local contrast, 1–2px lineart & `eye_rim` |
| [src/lighting/atlas_cells.py](../src/lighting/atlas_cells.py) | Stage 4b: V5 atlas, `unify_same_color_materials`, 1:1 `mepachi` eyes, material-distinct dome + `coherence` & seamless Multi-MC AO |
| [src/lighting/emissive_zones.py](../src/lighting/emissive_zones.py) | Stage 4c: declarative `emissive_zones` isolator |
| [src/render/cel_shader_v5.py](../src/render/cel_shader_v5.py) | **Unified V5 cel shader** (`0/255` Python↔JS): perceptual guardrails, hue-safe shadows, `Dir Light=0.14`, protected bloom |
| [src/render/cel_render_v4_hybrid.py](../src/render/cel_render_v4_hybrid.py) | Wrapper over `cel_shader_v5.py` & 2×4 sheets from `v5_atlas/` |
| [src/render/build_pilot_animated_demo.py](../src/render/build_pilot_animated_demo.py) | Animated V5 viewer builder (auto-discovery, `renderHdFrame()` HD `zoom×`, `Dir Light=0.14`, `Bloom=0.40×`, `0/255` parity) |
| [src/render/build_interactive_demo.py](../src/render/build_interactive_demo.py) | Full static viewer builder (`w_match=0.25`) |
