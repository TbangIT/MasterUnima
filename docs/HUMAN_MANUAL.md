# Complete Human Manual — 3D-Guided Sprite Remastering Pipeline for Pokémon Black & White (`MasterUnima` / `eidos`)

> **Who this manual is for**  
> This document accompanies the agent operational guides ([AGENTS.md](../AGENTS.md) and [AGENT_PLAYBOOK.md](AGENT_PLAYBOOK.md)), but is written **entirely for human readers** (Italian edition: [HUMAN_MANUAL_IT.md](HUMAN_MANUAL_IT.md)).  
> It is structured in progressive layers:
> - **Level 1 (Total Beginner)**: core 2D/3D graphics concepts explained with visual analogies, zero prerequisites.
> - **Level 2 (Technical / Developer)**: pipeline architecture, why each stage was designed the way it is, and which alternatives were rejected.
> - **Level 3 (Expert / Math & Graphics)**: exact equations implemented in code, matrices, skinning, optimization, binary formats, and numeric invariants.
>
> **Production Status**: Validated across **100% of Unova (Gen 5)** — **156/156 base species** (`#494 Victini` → `#649 Genesect`) + **3/3 female gender variants** (`#521 Unfezant (F)`, `#592 Frillish (F)`, `#593 Jellicent (F)`) = **159 Gen 5 configs** (+ `charizard.json` reference = **160 configs**, **320 `.esr` binary packs**).

---

## Table of Contents

1. [The Problem: Why Relighting 2D Pixel Art Is Hard](#1-the-problem-why-relighting-2d-pixel-art-is-hard)
2. [Complete Glossary of All Acronyms and Terms](#2-complete-glossary-of-all-acronyms-and-terms)
3. [End-to-End Pipeline Architecture](#3-end-to-end-pipeline-architecture)
4. [Stage 1 — 2D Sprite Extraction from the Game (`NARC` / `MCSS`)](#4-stage-1--2d-sprite-extraction-from-the-game-narc--mcss)
5. [Stage 2 — From 3D Model (`.glb` Draco / `.DAE`) to Quasi-Orthographic Guidance (`Step A`, `Step A0` & `Step B Hybrid`)](#5-stage-2--from-3d-model-glb-draco--dae-to-quasi-orthographic-guidance-step-a-step-a0--step-b-hybrid)
6. [Stage 3A — Declarative De-Shading (`"lit:<idx>"`) and Original Light Estimation](#6-stage-3a--declarative-de-shading-litidx-and-original-light-estimation)
7. [Stage 3B — Seamless Segmentation, `Step A+` Multi-View, Normal Sculpting & `Step C` AO Gate](#7-stage-3b--seamless-segmentation-step-a-multi-view-normal-sculpting--step-c-ao-gate)
8. [Stage 4 — V4 Micro-Detail Preservation (Local Contrast, 1–2px Lineart, `eye_rim`)](#8-stage-4--v4-micro-detail-preservation-local-contrast-12px-lineart-eye_rim)
9. [Stage 5 — V4 Hybrid Cel-Shading (`w_match`), Adaptive Cleanup & HTML5 Simulator](#9-stage-5--v4-hybrid-cel-shading-w_match-adaptive-cleanup--html5-simulator)
10. [Stage 6 — Eidos Runtime Integration (`.esr` Binary Packs, Multi-Backend GPU & In-Game Controls)](#10-stage-6--eidos-runtime-integration-esr-binary-packs-multi-backend-gpu--in-game-controls)
11. [How We Made the System Battle-Tested (Field Bug Chronicle Across All 156 Gen 5 Species)](#11-how-we-made-the-system-battle-tested-field-bug-chronicle-across-all-156-gen-5-species)
12. [Deterministic Gates: Why We Never Trust "By Eye" Alone](#12-deterministic-gates-why-we-never-trust-by-eye-alone)
13. [Project File Map](#13-project-file-map)

---

## 1. The Problem: Why Relighting 2D Pixel Art Is Hard

### Beginner Explanation
A *Pokémon Black & White* (Nintendo DS, 2010) sprite is a flat image made of just a handful of pixels (roughly `50×50` up to `96×96`). Its colors are **fixed and hand-painted**: the pixel artist already baked the bright areas (where light hits) and the dark areas (where shadow falls) into the palette.

In a modern PC/mobile port like **Eidos** (built on the **Aletheia** decompilation), if you want a Pokémon to react to **dynamic scene lighting** — such as warm sunset light from the right or cool moonlight from the left — you cannot simply darken or brighten the whole sprite: it would look like a flat cardboard cutout under a flashlight.

To relight a 2D sprite convincingly as if it had real 3D volume, the graphics engine needs **three hidden data maps**, aligned pixel-for-pixel with the sprite:
1. **Albedo (Flat / De-Shaded Color)**: the sprite *without* the original artist's painted shadows, retaining only the pure material color (skin, fur, armor, leaves, eyes).
2. **Normal Map**: for every single pixel, a tiny "3D arrow" (unit vector $\vec{N} = (N_x, N_y, N_z)$) telling the shader *which way that surface patch faces* (left, right, up, toward the viewer, etc.).
3. **AO Map (`Ambient Occlusion`)**: for every pixel, a scalar between `0` (deep crease/socket where ambient light cannot reach) and `1` (fully exposed surface).

### Why Pure 2D Inflation Fails (and Why Pure 3D Alone Fails Too)
- **Pure 2D ("pillow effect")**: guessing 3D normals from a 2D silhouette alone can only "inflate" the shape like a balloon. It cannot tell that Samurott's head sits *in front* of its neck, or that its shell armor is beveled and hard while its muzzle is rounded.
- **Pure 3D (Nintendo 3DS models)**: 3DS Pokémon models are an incredible source of anatomical knowledge, **BUT**:
  1. they are often exported in **T-pose or neutral rest poses** (e.g., Serperior stands straight like a vertical tube instead of coiling in an "S" like its BW sprite);
  2. 2D sprites use **artistic "cheat perspective"**: the artist turns the head or whiskers slightly more toward the camera for readability, which is physically impossible with a single 3D camera;
  3. pixel art uses stylized proportions and line thicknesses that differ from 3D geometry.

**The core idea of MasterUnima** is to fuse the best of both worlds: **use the 3DS 3D model as an automatically posed anatomical consultant**, correct pose and perspective differences automatically, and **anchor every single normal and shadow to the ground truth of the original 2D pixels** — protected by mathematical safety gates whenever 3D diverges.

![Unova (Gen 5) Showcase Gallery](images/12_gen5_showcase_gallery.png)
*End-to-end result across 8 iconic Unova species (Victini, Zoroark, Chandelure, Haxorus, Hydreigon, Volcarona, Reshiram, Genesect): from flat Vanilla BW pixel art to sculpted Normal Map V4 and dynamic Day, Sunset, and Night relighting.*

---

## 2. Complete Glossary of All Acronyms and Terms

Every acronym used in this project has a concrete engineering purpose:

### Nintendo DS / Eidos Formats
- **`NARC`** (*Nintendo Archive*): uncompressed archive container used in Nintendo DS games. In Pokémon BW, `a/0/0/4` is the NARC storing all animated battle sprites (20 files per National Dex `monsno`).
- **`MCSS`** (*Multi-Cell Sprite System*): the skeletal 2D sprite animation engine of Pokémon Black & White. Unlike earlier games (which stored 2 static frames), BW cuts each Pokémon into **separate limbs/parts** (head, torso, arms, tail, etc.) packed into a single **`256×128` Atlas texture** and reassembled at runtime by a 2D rig. *That is why our pipeline scatters the sculpted Normal/AO/Albedo maps 1:1 back onto the `256×128` Atlas: the game animates every limb normally while lighting rotates with it!*
- **`NCLR`** (*Nintendo Color Resource*): 16-color BGR555 palette file (`index 0` = transparent, `indices 1..15` = visible colors). Slot `+18` is normal, `+19` is shiny (shiny sprites reuse the exact same normal/AO maps!).
- **`NCGR`** (*Nintendo Character Graphic Resource*): 4bpp indexed pixel grid (`0..15` referencing the `NCLR`).
- **`Atlas`**: the `256×128` texture holding all disassembled sprite parts (like plastic model-kit pieces on a sprue).
- **`Assembled`**: the battle sprite reconstructed into its idle Frame-0 pose (Front and Back).
- **`.esr` (`ESR1`)** (*Eidos Sprite Remaster*): compact GPU-ready binary pack produced by `export_eidos_assets.py` containing a 52-byte header (magic `ESR1`, `monsno`, `is_back`, dimensions, 64-bit FNV-1a opaque-alpha hash, `L_cal`, `flame_uv`) and 4 raw RGBA8 textures ready for direct upload to OpenGL/GLES3 or SDL3 GPU.

### 3D Graphics & Rigging
- **`GLB` / `glTF 2.0` + `Draco`**: compact binary 3D format used as the primary automatic source from `Pokemon-3D-api/assets` (Gen 1–5 models downloaded on-demand with automatic `-M.glb` / `-F.glb` gender fallback and decompressed via `DracoPy`).
- **`DAE`** (*Digital Asset Exchange*, **Collada**): legacy XML 3D format supported as a fallback for manual 3DS *Models Resource* dumps.
- **`<triangles>` vs `<polylist>`**: two ways Collada encodes faces. `<triangles>` lists only 3-vertex triangles; `<polylist>` lists general polygons with `<vcount>` (e.g., `3 3 4 ...`), which we fan-triangulate automatically.
- **`LBS`** (*Linear Blend Skinning*): standard skeletal deformation algorithm where each vertex follows a weighted blend of its bound bone transforms. Under glTF 2.0 (§3.7.3.1), rest-pose skinning uses $M_j = W_j \cdot \text{IBM}_j$ (ignoring the mesh node's own transform to prevent double rotations).
- **`BSM`** (*Bind Shape Matrix*): $4\times 4$ matrix inside Collada `<skin>` bringing raw geometry into bind space. Ignoring it flips models like Tepig upside down by 180°.
- **`M_world`**: accumulated $4\times 4$ transform walking Collada's `<visual_scene>` hierarchy (e.g., holding `RotX(+90°)` in Blender exports).
- **`Jolteon` (quasi-orthographic `fov=4°` / `--lens 500`)**: our headless pure-Rust 3D renderer (~1.1 MB, zero Blender!) that renders clay shadows, 3D normals, and depth in milliseconds. Using an extreme telephoto lens (`fov=4°`, `lens=500mm`) eliminates wide-angle perspective distortion (the "bulging snout" effect), matching the quasi-orthographic projection of 2D pixel art.
- **`Hullyeah`**: optional pure-Rust mesh conditioning/audit utility (`--audit-mesh`).

### Geometry, Lighting & Mathematical Metrics
- **`Normal Map` ($\vec{N} = (N_x, N_y, N_z)$)**: field of unit vectors ($\|\vec{N}\| = 1$) in view space: $N_x \in [-1, 1]$ points right/left, $N_y \in [-1, 1]$ up/down, $N_z \in (0, 1]$ toward the viewer. Encoded into RGB via $C = \text{round}(127.5 \cdot (\vec{N} + 1))$. Because $N_z > 0$ everywhere, normal maps look predominantly **lavender-blue** (`B > 128`).
- **`AO`** (*Ambient Occlusion*): scalar $\in [0.35, 1.0]$ measuring how sheltered a pixel is inside a crease or under an overlapping limb.
- **`EDT`** (*Euclidean Distance Transform*): exact pixel distance from each interior pixel to the nearest boundary. Its negative gradient $-\nabla\text{EDT}$ points outward and forms the mathematical foundation for smooth 2D volume sculpting.
- **`IoU`** (*Intersection over Union* / Jaccard index): measures overlap between two silhouettes $A$ and $B$:
  $$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} \in [0, 1]$$
- **`Chamfer Distance` (`Ch`)**: symmetric mean distance between silhouette contours. Unlike IoU (which drops to `0` if a thin tail shifts by 2 pixels), Chamfer Distance provides a smooth gradient telling the solver *how close* it is.
- **`Pearson r`**: linear correlation coefficient $\in [-1, +1]$ between two signals (e.g., 3D clay shadow vs 2D artist shadow).
- **`FNV-1a 64-bit`**: fast, deterministic non-cryptographic hash computed over the `256×128` opaque atlas bitmask so Eidos can match an incoming MCSS texture to its `.esr` pack in $O(1)$ time with zero filename guesswork.
- **`L_orig` and `L_cal`**:
  - `L_orig`: original 2D light direction estimated via least-squares regression.
  - `L_cal`: final calibrated light direction that V3 sculpted normals align to (`Final Matched` renders with `L_cal`).
- **`w_match`**: anchoring weight toward `L_cal` in the hybrid cel-shader (`0.45` in Day/Sunset/Night, `0.35` in Fixed): retains 45% of the original pixel-art readability while letting dynamic scene lighting drive 55%.
- **`Step A` / `Step A0` / `Step A+` / `Step B Hybrid` / `Step C`**: the five zero-token modules governing **bounded camera sweep**, **global 90° orientation recovery**, **selective multi-view for cheat perspective**, **6-stage skeletal posing**, and **anti-infection AO confidence gating**.

---

## 3. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    NARC["NARC a/0/0/4 (BW)\nMale +0/+2,+9/+11 | Female +1/+3,+10/+12"] --> S1["Stage 1: MCSS 2D Extraction\n(bounds-checked OAM + atlas 256x128 + NCLR)"]
    M3D["3D Model (.glb Draco -M/-F auto / .DAE)"] --> S2A["Step A + A0: Bounded Camera Sweep\n& 24-Orientation 90° Recovery (Jolteon fov=4°)"]
    S1 --> S2A
    S2A -->|"POSE_MISMATCH = NO"| S2R["3D Quasi-Ortho Clay Bank\n(C_main, C_front ±12°, C_side ±12°)"]
    S2A -->|"POSE_MISMATCH = YES"| S2B["Step B Hybrid (6-Stage LBS, Front + Back)\nGlobal Core/Head/Tail + Masked Crests/Arms"]
    S2B --> S2R
    S1 --> S3A["Stage 3A: Declarative De-Shading\n('lit:idx' + 'palette' -> Albedo + Shadow + Mat)"]
    S3A --> S3B["Stage 3B: Sculpt V3\nSeamless Merge + Step A+ Multi-View + Step C AO Gate"]
    S2R --> S3B
    S3B --> S4["Stage 4: Micro-Details V4\n(Local Contrast, 1-2px Lineart, eye_rim)"]
    S4 --> S5["Stage 5: Cel-Render V4 Hybrid\n(Matched / Day / Sunset / Night + HTML5 Demo)"]
    S5 --> GATES["Deterministic Gates\n(IoU>=0.85, Nz>=0.30, splits=0, seams=0, atlas=100%, node --check)"]
    GATES --> S6["Stage 6: Eidos .esr Binary Export\n(320 packs -> OpenGL/GLES3 & SDL3 GPU Vulkan/D3D12/Metal)"]
```

### Why "Zero-Token" and "Config-Driven"?
Early prototypes required bespoke Python scripts and manual agent trial-and-error for camera angles and joint rotations. We refactored the entire system into **three atomic CLIs** ([inspect_species.py](../inspect_species.py), [run_pipeline.py](../run_pipeline.py), [export_eidos_assets.py](../export_eidos_assets.py)) driven by a single ~35-line declarative JSON file (`configs/<species>.json`):
- **All heavy geometry and optimization** (camera sweep, 90° recovery, 6-stage LBS posing, multi-view selection, joint merging, AO gating, numeric verification) runs deterministically in **Python/NumPy/Rust at zero token cost**.
- The human or agent only inspects one compact `pose_check.png`, writes the 15-color palette mapping, and audits `debug_audit_strip.png`.

---

## 4. Stage 1 — 2D Sprite Extraction from the Game (`NARC` / `MCSS`)

**Code**: [src/extractor/extract_bw_sprites.py](../src/extractor/extract_bw_sprites.py)

### What It Does
1. Reads NARC `a/0/0/4` for the requested National Dex ID (`--monsno`) and gender flag (`--female` / `"female": true`):
   - **Male / default**: front static `+0`, front atlas `+2`, back static `+9`, back atlas `+11`.
   - **Female gender variant** (`#521 Unfezant (F)`, `#592 Frillish (F)`, `#593 Jellicent (F)`): front static `+1`, front atlas `+3`, back static `+10`, back atlas `+12`.
2. **Oversized OAM Bounds-Checked Zero-Pad (`assemble_frame0`)**: Some large Gen 5 sprites (notably `#635 Hydreigon`) reference MCSS OAM rectangles whose `(ty + h)` or `(tx + w)` extends beyond the `256×128` NCGR atlas bounds. `assemble_frame0` clips source lookups with an `in_atlas` mask and zero-pads out-of-bounds pixels instead of crashing with `IndexError`.
3. Exports:
   - `front_atlas.png` / `back_atlas.png` (`256×128`): disassembled atlas texture.
   - `front_assembled.png` / `back_assembled.png`: Frame-0 battle sprite.
   - `<view>_atlas_coords.npy`: exact `(ay, ax)` atlas origin for every assembled pixel `(y, x)`.
   - `<view>_part_id.npy`: MCSS `z_order` part ID (`0, 1, 2, ...`).
4. **Animated Frame-0 `static_IoU >= 0.85` Gate**: Compares the MCSS Frame-0 assembly against the static `96×96` reference sprite. Because a few animated Gen 5 Pokémon begin Frame-0 mid-motion (slightly offset from the static `96×96` preview), `run_pipeline.py` enforces `static_IoU >= 0.85` (overridable per species via `"min_static_iou"`) and logs a `[WARN]` whenever `0.85 <= static_IoU < 0.96`.

### Why `atlas_coords.npy` Is Essential
At the end of the pipeline, the sculpted Normal, AO, and De-Shaded Albedo maps are scattered 1:1 back into the `256×128` MCSS atlas using `atlas_coords.npy`, guaranteeing **`atlas = 100%` coverage** and seamless compatibility with Eidos's live MCSS animation engine.

![Stage 1: Exact MCSS Extraction on Samurott #503](images/01_stage1_mcss_extraction.png)
*Stage 1 MCSS extraction on Samurott (`#503`): raw `256×128` NCGR atlas pieces (left) → color-coded MCSS `part_id` draw-order layers (center) → exact Frame-0 assembled battle sprite (right).*

![Gender Variants Comparison: Unfezant and Jellicent (M/F)](images/11_gender_variants_comparison.png)
*Gender-variant extraction (`--female` / NARC slots `+1/+3` front, `+10/+12` back) and `-M.glb`/`-F.glb` 3D matching on `#521 Unfezant (M/F)` and `#593 Jellicent (M/F)` across Vanilla, Normal V4, Day, Sunset, and Night.*

---

## 5. Stage 2 — From 3D Model (`.glb` Draco / `.DAE`) to Quasi-Orthographic Guidance (`Step A`, `Step A0` & `Step B Hybrid`)

**Code**: [src/model3d/load_glb.py](../src/model3d/load_glb.py), [src/model3d/analyze_3d_models.py](../src/model3d/analyze_3d_models.py), [src/model3d/auto_pose.py](../src/model3d/auto_pose.py)

### 5.1 Unified `.glb` (Primary, with `-M.glb` / `-F.glb` Auto-Fallback) & `.DAE` (Fallback) Loading
1. **`.glb` Draco Auto-Download (`download_pokemon_3d_glb`)**: Fetches optimized models from `Pokemon-3D-api/assets/main/models/opt/regular/`.
   - **Gender-aware fallback**: tries `<monsno>.glb` → `<monsno>-M.glb` for default/male species, and `<monsno>-F.glb` → `<monsno>.glb` when `--female` / `"female": true` is set.
   - Decodes Draco compression (`DracoPy`, including `JOINTS_0` and `WEIGHTS_0`) and applies true per-vertex **glTF 2.0 §3.7.3.1** rest-pose Linear Blend Skinning:
     $$M_j = W_j \cdot \text{IBM}_j, \qquad \vec{v}_{\text{world}} = \sum_{j} w_{ij}\,(M_j \cdot [\vec{v}_i, 1]^T)_{0:3}$$
   - Exposes the full skeletal rig natively to **Step B Hybrid** via `load_glb_rig_data`.
2. **Universal Collada `.DAE` (`M_world @ BSM` + `<polylist>`)**: Handles both `<triangles>` and `<polylist>` (fan triangulation) and applies:
   $$M_{\text{geo}} = M_{\text{node}} \cdot M_{\text{BSM}}, \qquad \vec{n}_{\text{world}} = \text{normalize}\!\left((M_{\text{geo}, 3\times 3}^{-1})^T \cdot \vec{n}_{\text{raw}}\right)$$
   Attack/effect props absent in idle (`_LVine`, `_RVine`, `LSword`/`RSword`, `AuraSkin`) are excluded via `include_geos`.

### 5.2 Quasi-Orthographic Projection (`fov = 4°` / `--lens 500`)
Standard perspective cameras (`fov ≈ 35°–50°`) distort features close to the lens (e.g., Lillipup's snout balloons relative to its body). All Jolteon renders use a **quasi-orthographic telephoto camera (`fov = 4°`, `--lens 500`)** at scaled distance, eliminating perspective distortion and matching 2D pixel-art proportions 1:1.

### 5.3 `Step A` (Bounded Camera Sweep) & `Step A0` (24-Orientation 90° Recovery)
- **Bounded Gen 5 3/4 Arc**: Front sprites in BW always face 3/4 left (`az ∈ [+12°, +48°]`), back sprites face 3/4 right/away (`az ∈ [-160°, -122°]`), with slight elevation (`el ∈ {+4°, +12°, +20°}`). Bounding the grid prevents flat-back or extreme-profile drift and runs in `~0.5 s`.
- **Scoring Loss**:
  $$\text{loss} = \text{chamfer} - 5.0 \cdot \text{iou}_{\text{aspect}} + 3.5 \cdot \left|\log\!\left(\frac{\text{aspect}_{3D}}{\text{aspect}_{2D}}\right)\right|$$
- **Step A0 (`recover_global_orientation`)**: Triggered **only** when canonical Step A reports `POSE_MISMATCH = YES` (`0 ms` overhead on upright models). Evaluates all **24 orthogonal 90°-multiple 3D rotations** jointly on Front + Back silhouettes and accepts `R_root` only if joint mean IoU improves by `>= +0.10` AND joint loss improves by `>= 0.50` (preventing false flips on already-upright long-tailed models like Liepard).
- **`POSE_MISMATCH` Trigger**: Activates Step B **if and only if** `|log(aspect_3d / aspect_2d)| > 0.45` OR `fg_cov < 0.08` OR `iou < 0.42` (after Step A0). If already posed, **Step B is skipped in `0 ms`**.

![Stage 2 Step A: 3D Clay Alignment on Samurott #503](images/02_stage2_pose_check_stepA.png)
*Step A visual alignment gate (`pose_check.png` on Samurott `#503`): `2D Front | 3D Front | 2D Back | 3D Back`. The quasi-orthographic (`fov=4°`) 3D clay renders lock onto the 2D silhouettes (`POSE_MISMATCH = NO`), skipping Step B in `0 ms`.*

### 5.4 `Step B Hybrid` — 6-Stage Progressive Kinematic Solver (Front + Dedicated Back Pass)
Born from iterative experiments on Serperior (where unconstrained global optimization flipped the head and fully masked per-bone optimization over-twisted the tail past `120°`), **Step B Hybrid** combines **global optimization** for the spine/core with **masked isolation** *only* for small appendages.

Using scale-invariant World Z-up LBS ($R_{\text{cur}}^{-1} R_w R_{\text{cur}}$ so non-unit-scale `.glb` rigs like `2.54×` never explode), it always completes all 6 stages:
1. **Stage 1 — Global Core (`Waist` + `Spine`)**: optimizes torso pitch and S-curve under global `IoU + Chamfer` with the universal **`head_is_upright`** guard.
2. **Stage 2 — Global Head Pitch (`Head`)**: auto-compensates `-(Waist + Spine)` pitch while rejecting upside-down head orientations.
3. **Stage 3 — Masked Isolated Small Appendages (`Crests` + `Arms` ONLY)**: isolates appendage vertices via skin weights and minimizes outside-silhouette distance (`edt_full[active]`), cleanly tucking T-pose arms behind the back.
4. **Stage 4 — Global Tail Base (`Tail1..mid`)**: sweeps horizontal Z-coil and X-pitch.
5. **Stage 5 — Global Tail Tip (`Tail_mid..end`, capped `±90°`)**: curls the tail tip while capping rotation to `±90°` to prevent mesh twist and inverted normals.
6. **Stage 6 — Final Bounded Camera Sweep + Dedicated Back Step B Pass**: re-runs Step A on the posed mesh; if `back IoU < 0.42`, runs a dedicated Back Step B pass (`solved_ops_back` → `<species>_clean_back.obj`, kept only if `IoU` improves by `> +0.03`). Deterministic state is saved to `out/model3d/<species>/pose_camera_state.json`.

![Stage 2 Step B Hybrid: 6-Stage Auto-Posing on Serperior #497](images/03_stage2_stepB_autoposing_serperior.png)
*Step B Hybrid zero-token auto-posing on Serperior (`#497`): 2D target silhouette → unposed straight vertical 3D snake → auto-coiled Front pose → dedicated Back coil pass tailored to BW's back sprite.*

---

## 6. Stage 3A — Declarative De-Shading (`"lit:<idx>"`) and Original Light Estimation

**Code**: [src/lighting/deshade_and_normal.py](../src/lighting/deshade_and_normal.py)

### Why De-Shading Governs Color Fidelity
In a 16-color BW palette, one physical surface (e.g., Emboar's red armor) uses 2–3 palette indices: **Lit**, **Mid/Shadow**, and **Deep Shadow**. The de-shader separates each pixel into three channels:
1. **`albedo_deshaded.png`**: replaces shadow steps of a surface ramp with their pure non-shadowed **Lit** NCLR color.
2. **`shadow_map.npy` $\in [-1, +1]$**: records how lit (`+0.45..+0.50`) or shaded (`-0.35..-0.75`) the pixel originally was.
3. **`material_map.npy`**: assigns one of 6 semantic material classes:
   - `1` = `MAT_ORGANIC` (skin, fur, scales, leaves — 3 cel bands)
   - `2` = `MAT_HARD_ARMOR` (armor, shells — 4 cel bands with catchlight)
   - `3` = `MAT_CLAW` (claws, fangs, horns — 4 cel bands with catchlight)
   - `4` = `MAT_EYE` (eyes — preserved crisp, never blurred)
   - `5` = `MAT_EMISSIVE` (self-lit flames/energy + cel-stepped bounce)
   - `6` = `MAT_OUTLINE` (black or dark colored outlines — preserved intact)

### Critical Field Rules: `"lit:<idx>"` & Anti-Over-Flattening
- **De-Shade $\neq$ Desaturate**: Because the cel-shader computes `c_lit = albedo * l_col` (`l_col ≈ 1.0` in Matched/Day), **albedo IS the Lit band**. Averaging lit and shadow colors drops luminance by 10–22%. Using `"base_rgb": "lit:<lit_idx>"` reads the exact lit RGB straight from the NCLR (`lum_ratio = 1.00`).
- **Never Collapse Distinct Colors or Internal Colored Lineart**:
  - Map `"base_rgb": "lit:<lit_idx>"` **only** for true shadow steps of the *same* surface ramp.
  - Internal colored outlines / eyelid borders / anatomical creases MUST use `"mat": 6, "shadow": -0.70, "base_rgb": "palette"`.
  - Distinct local colors (inner ears, markings, spots, eyes, emissives) MUST use `"base_rgb": "palette"`.

### Original Light Direction Estimation (`L_orig`)
We regress `shadow_map` against structural normals $\vec{N}_{\text{struct}} = \text{normalize}(0.65 \vec{N}_{3D} + 0.35 \vec{N}_{\text{dome}})$ via least squares:
$$\min_{\vec{a}, b} \sum_{p} \left( \vec{N}_{\text{struct}}(p) \cdot \vec{a} + b - s_{2D}(p) \right)^2 \implies \vec{L}_{\text{orig}} = \frac{\vec{a}}{\|\vec{a}\|}$$

![Stage 3A/4 Debug Audit Strip on Samurott #503](images/04_stage3_deshade_audit_samurott.png)
*Stage 3A/4 debug audit strip (`debug_audit_strip.png` on Samurott `#503`, Front & Back): `Vanilla` → flat `De-Shaded` albedo (exact `"lit:<idx>"` NCLR colors) → signed `Shadow` map → `Micro-Details` V4 restoration.*

---

## 7. Stage 3B — Seamless Segmentation, `Step A+` Multi-View, Normal Sculpting & `Step C` AO Gate

**Code**: [src/lighting/sculpt_v3.py](../src/lighting/sculpt_v3.py)

### 7.1 Material Integrity & Seamless MCSS Joint Merging
MCSS splits a continuous body (e.g., neck and head) into separate `part_id`s. Sculpting each `part_id` in isolation would create artificial creases across same-colored skin.
- **Rule #1 (`unify_same_color_materials`)**: Unifies `MAT_HARD_ARMOR (2)` bordering `MAT_ORGANIC (1)` with identical flat RGB (`|ΔRGB| ≤ 2` on `≥ 2 px`, no outline) → **Gate: `same_color_diff_material_seams == 0`**.
- **Rule #2 (`segment_seamless_subparts_v3` + Fixed-Point Closure)**: Merges adjacent `part_id`s sharing `(mat_id, flat_rgb)` across `≥ 3 px` non-outline borders while keeping outlines and `1–2 px` gaps strictly separated. A fixed-point loop (*Step 4b*) closes any new `≥ 3 px` edges created after micro-fragment absorption → **Gate: `seamless_false_splits == 0`**.

### 7.2 `Step A+` — Selective Multi-View Bank (`±12°`, `+0.06` Margin)
To handle 2D "cheat perspective" (e.g., Samurott's whiskers facing more forward than its 3/4 torso), Jolteon renders a 3-camera clay bank (`C_main`, `C_front = az ∓ 12°`, `C_side = az ± 12°`). Per merged 2D `subpart_id` $k$:
$$\text{score}(k, c) = 0.65 \cdot \text{cov}_{3D}(k, c) + 0.35 \cdot \max\!\left(0,\; \text{corr}\!\left(\text{sh}_{3D}(k, c),\; s_{2D}(k)\right)\right)$$
A subpart switches away from `C_main` **only** if a cousin view improves score by `> +0.06` (or `> +0.04` when `cov_main < 0.60`), preventing camera splits on coherent bodies while letting off-perspective features lock onto the best angle.

### 7.3 Anatomical Normal Sculpting & Tubular Continuity
Each subpart combines smooth 2D EDT gradients with 3D guidance:
- **`CURVED_TUBE` (limbs, tails, necks)**:
  $$\vec{N}_{\text{init}} = \text{normalize}\!\left(0.48\,\vec{N}_{\text{EDT,fine}} + 0.34\,\vec{N}_{\text{EDT,macro}} + 0.18\,\vec{N}_{3D}\right)$$
- **`MAT_HARD_ARMOR`**: convex beveled plates; **`WING`**: folded planes; **`OVOID_VOLUME`**: smooth dome.
- **Continuous Multi-Color Volumes**: Both `CURVED_TUBE` and `OVOID_VOLUME` compute $\vec{N}_{\text{EDT,macro}}$ over outline-bounded **`organic_island`** masks plus a **same-`part_id` 1px decorative outline bridge**, so multi-colored stripes form one unified 3D cylinder/cone instead of two squashed tubes.
- Normals are then conditioned on `shadow_map` toward $\vec{L}_{\text{cal}}$ (`corrector_weight = 0.56`) strictly *inside* each subpart (zero cross-part blur), guaranteeing $N_z \ge 0.30$ and $\|\vec{N}\| = 1$.

### 7.4 `Step C` — Anti-Infection Confidence Gate & Clean Eye/Flame AO
To ensure imperfect 3D views can never paint false dark smudges onto 2D sprites, Step C measures $r_{3D,\text{sh}} = \text{corr}(\text{sh}_{3D}, s_{2D})$ and applies continuous gating:
$$\text{conf}_{3D} = \text{clip}\!\left(\frac{r_{3D,\text{sh}}}{0.20},\; 0,\; 1\right), \qquad \text{sh}_{3D,\text{gated}} = 0.65\,(1 - \text{conf}_{3D}) + \text{sh}_{3D} \cdot \text{conf}_{3D}$$
- **Eye & Emissive Protection**: `MAT_EYE (4)` and `MAT_EMISSIVE (5)` are excluded from the overhang caster mask `fg_mask` so upper-layer MCSS eyes or flames never cast dark contact halos onto faces or bodies.
- **Total AO**:
  $$\text{occ}_{\text{total}} = \text{clip}\!\left(0.52\,\text{occ}_z + 0.36\,\text{occ}_{bw} + 0.24\,\text{occ}_{3D},\; 0,\; 0.65\right), \qquad \text{AO} = \text{clip}(1 - \text{occ}_{\text{total}},\; 0.35,\; 1.0)$$

![Step-by-Step Normal Map and AO Anatomy on Samurott #503](images/06_stage3_normal_ao_anatomy.png)
*Deep-dive into Normal Map & AO construction (Samurott `#503`): 1. Vanilla → 2. De-Shaded Albedo → 3. Material IDs (`organic`, `armor`, `claw`, `eye`, `outline`) → 4. Seamless Merged Sub-Parts → 5. Sculpted Normal Map V4 (smooth continuous volumes with zero cross-part blur) → 6. Step C Ambient Occlusion → 7. Micro-Detail Albedo → 8. Scattered `256×128` Normal Atlas ready for Eidos.*

---

## 8. Stage 4 — V4 Micro-Detail Preservation (Local Contrast, 1–2px Lineart, `eye_rim`)

**Code**: [src/lighting/preserve_micro_details.py](../src/lighting/preserve_micro_details.py)

Pixel art relies on 1–2px structural details (ear lines, brow ridges, armor grooves, Emboar's gold swirls) that flat de-shading would erase. Stage 4 restores them with zero hallucination via three mechanisms:
1. **Step 1 — Local Relative Shadow Contrast (`sh_nbr - sh_px >= 0.30`, `|ΔRGB| <= 12`)**: Works identically on 2-tone and 3-tone (midtone `-0.35`) sprites, carving real 1px valley creases into `AO_v4` and opposing micro-bevels into `Normal_v4` with anti-dither guards (`8-conn >= 2px` on armor/eye-adjacent, `4-conn >= 2px` on organic).
2. **Step 1b — Deep-Tone 1–2px Structural Lineart (`shadow <= -0.60`, `thin_frac >= 0.85`)**: Preserves genuine 1–2px dark internal lineart with **85% original pigment preservation** while rejecting broad shadow blobs (`thin_frac < 0.85`).
3. **Stage 4 `eye_rim`**: Keeps crisp 1px eye contours exclusively in Stage 4 (never in Stage 3a, where it would fragment facial normals).

![Stage 4 Micro-Detail & Lineart Preservation on Emboar #500](images/05_stage3_deshade_audit_emboar.png)
*Stage 3/4 debug audit strip on Emboar (`#500`): self-lit emissive fire (`mat=5`) stays vibrant while Step 1b preserves Emboar's 1–2px deep-tone gold swirls and flame rim lineart with 85% original pigment.*

---

## 9. Stage 5 — V4 Hybrid Cel-Shading (`w_match`), Adaptive Cleanup & HTML5 Simulator

**Code**: [src/render/cel_render_v4_hybrid.py](../src/render/cel_render_v4_hybrid.py), [src/render/build_interactive_demo.py](../src/render/build_interactive_demo.py)

### 9.1 Hybrid Lighting & Adaptive Cel Quantization
$$s_{\text{hybrid}} = w_{\text{match}}\,(\vec{N} \cdot \vec{L}_{\text{cal}}) + (1 - w_{\text{match}})\,(\vec{N} \cdot \vec{L}_{\text{dyn}}), \qquad \text{shade} = s_{\text{hybrid}} \cdot (0.48 + 0.52 \cdot \text{AO}_{v4})$$
$$L_{z,\text{eff}} = \text{clip}\!\left(w_{\text{match}} L_{\text{cal},z} + (1 - w_{\text{match}}) L_{\text{dyn},z},\; 0.25,\; 0.98\right), \qquad t_{\text{mid}} = 0.02 + 0.76\,L_{z,\text{eff}}$$
- **Organic (`mat=1`)**: 3 discrete bands (`Deep < t_mid - 0.25`, `Shadow < t_mid`, `Lit >= t_mid`).
- **Armor / Claws (`mat=2, 3`)**: 4 discrete bands (adds chalky-matte `Catchlight >= t_mid + 0.22`).
- **Anime Hue-Shift & `boost_chroma`**: Shadows increase chroma (`1.12×` Shadow, `1.16×` Deep Shadow) and shift cool (`(0.72, 0.70, 0.78)` in Matched/Day) while Lit stays crisp neutral (`(1.00, 1.00, 0.99)` / `(1.00, 0.99, 0.96)`).

### 9.2 Always-On Adaptive Macro-Surface Cleanup
Identical across Python and JavaScript (no manual toggle):
1. **Pass 1 (Orphan De-speckle)**: removes isolated 1px speckles only on macro parts (`part_size >= 16 px`) with `AO >= 0.72`.
2. **Pass 2 (Boundary Anti-Jag)**: aligns a boundary pixel to its 4-neighbor majority (`>= 3/4`) only on large parts (`part_size >= 48 px`), when `|shade - nearest_threshold| <= 0.06` AND `AO >= 0.78`.

### 9.3 2×4 Studio Sheet & Standalone HTML5 360° Simulator
- **2×4 Studio Sheet** (exportable on-demand via `--sheets` or 1-click `#exportSheetBtn` in HTML5):
  - Row 1: `1. Vanilla BW` | `2. 2D Sub-Parts` | `3. Normal Map` | `4. AO Map`
  - Row 2: `5. Final Matched` | `6. Final Day (w=0.45)` | `7. Final Sunset (w=0.45)` | `8. Final Night (w=0.45)`
- **HTML5 Simulator (`demo/interactive_relight_demo.html`)**: Real-time 360° light orbiting with presets (`Fixed`, `Day`, `Sunset`, `Night`, `Matched`), automatic backlight rim when $L_z < 0$, and drag-lock when *"Show 3D Light Indicator"* is unchecked.

![Stage 5 Studio Relighting Sheet: Samurott #503 Front](images/07_stage5_studio_sheet_samurott_front.png)
*2×4 Studio Relighting Sheet — Samurott (`#503` Front): hard shell armor (`mat=2`) receives crisp 4-band catchlights while organic fur/skin (`mat=1`) retains smooth 3-band anime shading across `Matched`, `Day`, `Sunset`, and `Night`.*

![Stage 5 Studio Relighting Sheet: Samurott #503 Back](images/08_stage5_studio_sheet_samurott_back.png)
*2×4 Studio Relighting Sheet — Samurott (`#503` Back): beveled back shell armor, preserved 1–2px armor grooves, and calibrated directional lighting matching the Front view.*

![Stage 5 Studio Relighting Sheet: Emboar #500 Front](images/09_stage5_studio_sheet_emboar_front.png)
*2×4 Studio Relighting Sheet — Emboar (`#500` Front): emissive flame collar (`mat=5`) remains 100% self-lit and casts warm cel-stepped bounce lighting onto nearby armor and skin even in `Night` mode.*

![Stage 5 Studio Relighting Sheet: Serperior #497 Front](images/10_stage5_studio_sheet_serperior_front.png)
*2×4 Studio Relighting Sheet — Serperior (`#497` Front): Step B auto-coiled 3D guidance combined with organic-island normal continuity keeps Serperior's striped torso and coiled tail sculpted as one unbroken tubular volume.*

---

## 10. Stage 6 — Eidos Runtime Integration (`.esr` Binary Packs, Multi-Backend GPU & In-Game Controls)

**Code**: [export_eidos_assets.py](../export_eidos_assets.py)

Once all species pass deterministic verification, `export_eidos_assets.py` compiles every ready Pokémon into GPU-ready **`.esr` (`ESR1`) binary packs** (`320` packs across all `160` configs: `156` Gen 5 base + `3` female variants + `1` Charizard reference):
```bash
python3 export_eidos_assets.py --out ../eidos_data/remaster
```

### 10.1 `.esr` Binary Pack Layout (`<monsno>[_f]_<front|back>.esr`)
- **Female variant naming**: Species with `"female": true` (`unfezant_f`, `frillish_f`, `jellicent_f`) automatically receive the `_f` suffix (`521_f_front.esr`, `592_f_back.esr`, `593_f_front.esr`, etc.).
- **52-byte Little-Endian Header (`<4sIIHHHHQ3f2f`)**:
  - `magic` (`4s`): `b"ESR1"`
  - `monsno` (`uint32`), `is_back` (`uint32`: `0=front`, `1=back`)
  - `atlas_w` (`256`), `atlas_h` (`128`), `asm_w`, `asm_h` (`uint16` × 4)
  - `atlas_alpha_hash` (`uint64`): deterministic **FNV-1a 64-bit** hash over the `256×128` opaque alpha bitmask, enabling $O(1)$ texture-to-pack lookup in Eidos's GPU texture cache.
  - `l_cal` (`3×float32`): calibrated `L_cal` vector.
  - `flame_uv` (`2×float32`): emissive centroid in `[0..1]`, or `(-1, -1)` if non-emissive.
- **4 Raw GPU-Ready RGBA8 Payloads**:
  1. `atlas_albedo` (`256 × 128 × 4`): de-shaded + V4 micro-detail albedo mapped to the MCSS atlas.
  2. `atlas_nrm_ao` (`256 × 128 × 4`): `R=Nx`, `G=Ny`, `B=AO`, `A=mat_code` (`0` organic/outline, `96` armor, `128` claw, `160` eye, `240` emissive).
  3. `asm_albedo` (`asm_w × asm_h × 4`): assembled frame-0 albedo (for static/spots render paths).
  4. `asm_nrm_ao` (`asm_w × asm_h × 4`): assembled frame-0 normal/AO/material map.

### 10.2 Multi-Backend Eidos Runtime & In-Game Controls
- **Cross-Platform GPU Backends**: Eidos executes the exact Stage 5 hybrid cel-shading equations natively on both **OpenGL / GLES3** and **SDL3 GPU** (**Vulkan**, **Direct3D 12**, **Metal**).
- **Android Deployment**: On Android devices, Eidos automatically loads `.esr` packs from `$EIDOS_PUBLIC_DIR/remaster`.
- **Monochrome Ground-Shadow & Hit-Flash Exclusion**: Battle ground shadows and monochrome damage/status flash passes are automatically excluded from normal-mapped relighting so native BW visual feedback remains sharp and artifact-free.
- **In-Game Settings**:
  - **`Extras -> Sprite relighting`**: master toggle (`On` / `Off`) to compare remastered vs vanilla sprites live in battle.
  - **`Sprite lighting`**: `Auto` (follows in-game time of day) or manual override (`Day` / `Sunset` / `Night`).

---

## 11. How We Made the System Battle-Tested (Field Bug Chronicle Across All 156 Gen 5 Species)

A pipeline always looks "perfect" on 2 test Pokémon — true reliability is forged by scaling to all **156 Gen 5 base species + 3 female gender variants (318 Gen 5 views)**. Every real edge case we encountered became a permanent architectural defense:

| # | Field Issue Discovered | Affected Species | Root Cause | Permanent Fix Implemented |
| :-: | :--- | :--- | :--- | :--- |
| **1** | Mesh loaded with `0 tris` | Tepig, Pignite | Collada parser only read `<triangles>`, but Blender/Ohana3DS exports use `<polylist>` + `<vcount>` | Added universal `_extract_primitive_triangles` fan-triangulation in `analyze_3d_models.py` & `inspect_species.py` |
| **2** | `IndexError` crash in Step B | Victini | `solve_hybrid_pose` indexed single-geometry vertices with global multi-geometry indices | Refactored `FastSkinnedRig` & `parse_dae_with_world_ops` in `auto_pose.py` for N multi-skin geometries |
| **3** | `seamless_false_splits=3` + false prop `"Servine"` | Servine | 1) Micro-fragment absorption created new `≥ 3px` seams after merging; 2) `"vine"` filter rejected `"Servine"` | 1) Added *Fixed-Point Merge Closure* (Step 4b) in `sculpt_v3.py`; 2) specific prop tokens (`_lvine`, `_rvine`, `vine_`) + species-name protection |
| **4** | 3D models lying down 90° or flipped 180° | Victini, Emboar, Oshawott, Dewott (90°); Tepig (180°) | `parse_dae` ignored `M_node` (`RotX(+90°)`) and `bind_shape_matrix` (`diag(1,-1,-1,1)`) | Added `_collect_geo_world_transforms` (`M_node @ BSM`) + primary migration to `.glb` Draco (`glTF 2.0 §3.7.3.1` LBS) |
| **5** | Attack aura covering ears | Victini | `pm0494_00_AuraSkin_7_0` not flagged as prop | Added `"auraskin"` to prop tokens in `inspect_species.py` (`front IoU: 0.448 → 0.562`, `back IoU: 0.419 → 0.715`) |
| **6** | Washed-out / desaturated final palette | Emboar, Servine (all declarative configs) | `base_rgb` averaged lit/shadow (`0.84–0.94×`) while cel-shader uses `albedo` as Lit band `1.00×` | Introduced `"base_rgb": "lit:<idx>"` in `deshade_and_normal.py` + calibrated `(1.00, 1.00, 0.99)` ramps |
| **7** | Wide-angle snout distortion | Lillipup (and close front views) | Standard perspective camera in Jolteon inflated features near the lens | Switched to **quasi-orthographic (`fov=4°`, `--lens 500`)** in `analyze_3d_models.py` & `render_3d_shadows_v2.py` |
| **8** | Serperior tail sculpted as "two stacked tubes" + low back IoU | Serperior | 1) 1px internal decorative outline split the tail's organic island; 2) `.glb` lacked native Step B & dedicated back pass | 1) `organic_island` on `CURVED_TUBE`/`OVOID_VOLUME` + 1px same-`part_id` bridge; 2) native `.glb` Step B + **Back Step B pass** (`back IoU → 0.512`) |
| **9** | Lost 1–2px micro-details (swirls, ear lines, armor grooves) | Emboar, Pignite, Samurott, Lillipup | Global `shadow >= 0.0` threshold missed `-0.35` midtones and confused 1–2px lineart with broad shadows | Added local relative contrast (`sh_nbr - sh_px >= 0.30`), Step 1b **Deep-Tone 1–2px Lineart** (85% pigment), and Stage 4-only `eye_rim` |
| **10** | Dark halo around Snivy's front eye | Snivy | `MAT_EYE` sat on a higher MCSS `z_order` and cast `occ_z` onto the eyelid | Excluded `MAT_EYE` and `MAT_EMISSIVE` from `fg_mask` in `compute_seamless_contact_ao_v3` (`sculpt_v3.py`) |
| **11** | Inconsistent *Gentle Cleanup V4* across species | Oshawott back vs Lillipup/Emboar | Manual anti-jag filter treated thin stripes the same as large surfaces | Replaced toggle with always-on **Adaptive Macro-Surface Cleanup** (`>= 16px / ao >= 0.72` & `>= 48px / ±0.06 / ao >= 0.78`) identical in Python & JS |
| **12** | `IndexError` on oversized MCSS OAMs | `#635 Hydreigon` | OAM tile coordinates `(ty+h)` / `(tx+w)` extended past the `256×128` atlas bounds | Added bounds-checked `in_atlas` mask + zero-pad in `assemble_frame0` (`src/extractor/extract_bw_sprites.py`) |
| **13** | Missing gender-variant sprites & 404 `.glb` downloads | `#521 Unfezant (F)`, `#592 Frillish (F)`, `#593 Jellicent (F)` (+ `-M.glb` male-only filenames) | Female variants live in NARC slots `+1/+3` (front) and `+10/+12` (back), and `Pokemon-3D-api` splits gendered models into `<id>-M.glb` / `<id>-F.glb` | Added `--female` / `"female": true` NARC slot support, `_f` `.esr` suffix in `export_eidos_assets.py`, and automatic `-M.glb` / `-F.glb` fallback in `download_pokemon_3d_glb` |
| **14** | False gate failures on mid-motion Frame-0 sprites | Animated Gen 5 sprites | Frame-0 idle pose slightly shifted from the static `96×96` reference (`0.85 <= static_IoU < 0.96`) | Updated `run_pipeline.py` gate to `static_IoU >= 0.85` (with `min_static_iou` override and `[WARN]` logged below `0.96`) |
| **15** | Non-upright `.glb` orientations & Sketchfab/MMD node tilt | Assorted Gen 5 `.glb` models | Non-canonical root axes or single-joint rest-pose approximation | Added true per-vertex glTF LBS (`load_glb.py`) + **Step A0 24-orientation 90° recovery** (`recover_global_orientation`) with strict `+0.10 IoU` & `0.50 loss` acceptance margin |

---

## 12. Deterministic Gates: Why We Never Trust "By Eye" Alone

Every run of `python3 run_pipeline.py --species <name>` **exits with non-zero status** if even one mathematical invariant is violated:

1. **`static_IoU >= 0.85`** (configurable via `min_static_iou`; logs `[WARN]` if `< 0.96`): confirms MCSS Frame-0 matches the game's static sprite.
2. **`Nz >= 0.30` and `‖N‖ == 1.0`** (`atol = 1e-4`): forbids inverted or degenerate normals that cause black/glitch pixels in shaders.
3. **`AO ∈ [0.35, 1.00]`**: forbids out-of-range occlusion or `NaN`s.
4. **`seamless_false_splits == 0`**: zero artificial seams between same-colored MCSS parts.
5. **`same_color_diff_material_seams == 0`**: zero inconsistent organic/armor material borders on identical colors.
6. **`atlas == 100%`**: every opaque pixel in the `256×128` MCSS atlas has a valid normal written for `eidos`.
7. **`node --check` on `interactive_relight_demo.html`**: guarantees 100% syntactically valid embedded JavaScript.

---

## 13. Project File Map

| File | Role |
| :--- | :--- |
| [README.md](../README.md) | Repository overview, coverage summary & quick start |
| [AGENTS.md](../AGENTS.md) | 4-step portable quick-start guide for AI agents |
| [docs/AGENT_PLAYBOOK.md](AGENT_PLAYBOOK.md) | Compact technical specification for AI agents |
| [docs/HUMAN_MANUAL.md](HUMAN_MANUAL.md) | **This complete English human manual** |
| [docs/HUMAN_MANUAL_IT.md](HUMAN_MANUAL_IT.md) | Complete Italian edition (*Manuale Completo per Umani*) |
| [inspect_species.py](../inspect_species.py) | Atomic onboarding CLI (NARC + `--female` + `.glb` auto-download / `.DAE` + Step A/A0 + `pose_check.png`) |
| [run_pipeline.py](../run_pipeline.py) | Atomic end-to-end single-species pipeline + deterministic gate verifier |
| [export_eidos_assets.py](../export_eidos_assets.py) | Packs all ready configs into GPU-ready `.esr` (`ESR1`) binary packs for `eidos` |
| [configs/](../configs/) | Declarative JSON configs (160 files: 156 Gen 5 base + 3 female variants + 1 reference) |
| [src/extractor/extract_bw_sprites.py](../src/extractor/extract_bw_sprites.py) | NARC/LZ10/LZ11/MCSS decoder, gender-variant slots & bounds-checked `assemble_frame0` |
| [src/model3d/load_glb.py](../src/model3d/load_glb.py) | `.glb` Draco auto-download (`-M.glb`/`-F.glb` fallback), glTF 2.0 §3.7.3.1 per-vertex LBS & Step B rig loader |
| [src/model3d/analyze_3d_models.py](../src/model3d/analyze_3d_models.py) | Unified 3D loader (`.glb`/`.DAE`) + quasi-orthographic Jolteon bridge (`fov=4°`) |
| [src/model3d/auto_pose.py](../src/model3d/auto_pose.py) | Step A Bounded Sweep + Step A0 24-Orientation Recovery + Step B Hybrid 6-Stage LBS (Front + Back) |
| [src/lighting/deshade_and_normal.py](../src/lighting/deshade_and_normal.py) | Declarative de-shading (`"lit:<idx>"` / `"palette"`) + `L_orig` estimation |
| [src/lighting/sculpt_v3.py](../src/lighting/sculpt_v3.py) | Seamless Merge (Step 4b) + Step A+ Multi-View + Normal Sculpting (`organic_island` + 1px bridge) + Step C AO Gate |
| [src/lighting/preserve_micro_details.py](../src/lighting/preserve_micro_details.py) | V4 local-contrast creases, 1–2px deep-tone lineart (85% pigment) & Stage 4 `eye_rim` |
| [src/render/cel_render_v4_hybrid.py](../src/render/cel_render_v4_hybrid.py) | V4 Hybrid Cel-Shading renderer + Adaptive Macro-Surface Cleanup + 2×4 studio sheets |
| [src/render/build_interactive_demo.py](../src/render/build_interactive_demo.py) | Standalone 360° HTML5 review simulator generator |
