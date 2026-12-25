# MasterUnima (`sprite_remaster/`) — Portable Zero-Token Agent Toolkit for Pokémon BW (`eidos`)

Self-contained, zero-Blender toolkit for 3D-guided normal mapping, AO, and hybrid anime cel-shading of Pokémon Black/White MCSS sprites.
**Production-validated across 100% of Unova (Gen 5)**: **156/156 base species** (`#494 Victini` → `#649 Genesect`) + **3/3 female gender variants** (`#521 Unfezant (F)`, `#592 Frillish (F)`, `#593 Jellicent (F)`) = **159 Gen 5 configs** (+ `charizard.json` reference = **160 configs**, **320 `.esr` binary packs**).

**Do NOT read or edit internal `src/` Python scripts to add a new Pokémon.** Use the atomic CLI tools and declarative `configs/<species>.json` files below.

---

## Quick Start (4 Steps per New Pokémon — Zero Manual Posing)

### 1. Inspect (1 command, ~25 lines stdout + 1 `pose_check.png`)
```bash
# Auto-downloads optimized .glb from Pokemon-3D-api/assets (Gen 1-5) with automatic -M.glb / -F.glb fallback:
python3 inspect_species.py --species <name> --monsno <dex_id>
# Female gender variant (NARC slots +1/+3 front, +10/+12 back; auto-downloads <monsno>-F.glb):
python3 inspect_species.py --species <name>_f --monsno <dex_id> --female
# Or override with a local 3DS .zip (.DAE):
python3 inspect_species.py --species <name> --monsno <dex_id> --zip /path/to/3ds_model.zip
```
- Extracts ONLY `<name>` from NARC `a/0/0/4` (male/default slots `+0/+2` front, `+9/+11` back; or female slots `+1/+3` front, `+10/+12` back with `--female`). Oversized MCSS OAMs (e.g., `#635 Hydreigon`) are safely bounds-checked and zero-padded in `assemble_frame0`.
- Auto-downloads `models/opt/regular/<monsno>.glb` (with automatic fallback to `<monsno>-M.glb`, or `<monsno>-F.glb` → `<monsno>.glb` when `--female` is set, Draco-decoded via `DracoPy` with true per-vertex LBS rest-pose) or extracts ONLY the base-form `.DAE` from `--zip` (automatically discards `images_shiny/`, `images/`, `.FBX`, `.SMD`, `Mega*`). Use `--source glb|dae|auto` to force a source.
- Runs **Step A Bounded Camera Sweep** (`front: az ∈ [+12°..+48°]`, `back: az ∈ [-160°..-122°]`) plus automatic **Step A0 Global Orientation Recovery** (24 orthogonal 90° orientations scored jointly on Front+Back, triggered ONLY on `POSE_MISMATCH=YES`, `0 ms` on upright models) and reports `POSE_MISMATCH = YES | NO`.
- Prints the 16-color NCLR table (`bg_touch%` + outline hints) and `.GLB`/`.DAE` geometries (`[KEEP]` vs `[EXCLUDE PROP?]`).
- Open `out/model3d/<name>/pose_check.png` (`512×256`: `2D Front | 3D Front | 2D Back | 3D Back`).

### 2. Write `configs/<name>.json` (~30 lines)
Copy `configs/serperior.json` (or `configs/unfezant_f.json` for a female variant) as a template:
- `female`: optional boolean (`true` for female gender variants; extracts NARC slots `+1/+3` front and `+10/+12` back, exports `<monsno>_f_<view>.esr`).
- `min_static_iou`: optional float override for the animated frame-0 `static_IoU` gate (default `0.85`; values `< 0.96` log `[WARN]`).
- `include_geos`: keep main body/idle geometries, exclude attack props (`LVine`, `RVine`, unsheathed `LSword`/`RSword`, `AuraSkin`).
- `camera_mode`: `"auto"` (enables **Step A Bounded Sweep** + **Step A+ Selective Multi-View Bank `±12°`**).
- `pose_mode`: `"auto"` (automatically triggers **Step B Hybrid 6-stage zero-token solver** if `POSE_MISMATCH=YES`, and skips it in `0 ms` if already posed!).
  - Optional fine-tuning override: `"pose_ops"` (list of `world_rot`, `bend_chain`, `mirror_lr` commands in World Z-up space).
- `deshade`: `{"mode": "declarative", "entries": {"<idx>": {"mat": 1|2|3|4|5|6, "shadow": -1..+1, "base_rgb": "lit:<lit_idx>"|"palette"|[r,g,b]}}}`.
  - **CRITICAL — De-Shading Scope (Remove Baked Shadows ONLY — Never Collapse Palette or Lineart)**:
    - Never desaturate/average `base_rgb`: the cel-shader uses `albedo` directly as the lit band (`band 2`).
    - Map `"base_rgb": "lit:<lit_idx>"` **ONLY** for true shadow steps of the *same* surface ramp (e.g., lit fur + shaded fur → both `"lit:<lit_idx>"`).
    - **NEVER merge distinct flat colors or internal colored lineart into a lighter ramp**:
      - Internal colored outlines / structural contours (e.g., dark eyelid/eye-border strokes like Purrloin `idx 11` `[98,57,65]`, dark fur/armor seams) MUST use `"mat": 6, "shadow": -0.70, "base_rgb": "palette"` so they stay crisp and are never washed out into flat bright albedo.
      - Distinct anatomical colors (e.g., inner-ear tint, markings, spots, eyes, emissives) MUST use `"base_rgb": "palette"` (keep their own hue; let dynamic lighting, AO, and Stage 4 micro-details reconstruct shading in post).
    - Always double-check `front deshaded` / `back deshaded` in `debug_audit_strip.png` to confirm zero loss of eye/eyelid/feature definition.
  - Material IDs: `1` organic matte, `2` hard matte armor/shell, `3` claw/tooth, `4` eye, `5` emissive flame/energy, `6` outline.

### 3. Run Pipeline & Verify Gates (1 command — or Parallel Batch)
```bash
# Single species:
python3 run_pipeline.py --species <name>

# Parallel batch (N species concurrently — avoids concurrent writes to interactive_relight_demo.html):
# Run stages extract -> 3d -> lighting per species in parallel (skips static 2x4 sheets by default), then rebuild demo ONCE:
for st in extract 3d lighting; do python3 run_pipeline.py --species <name> --stage $st || exit 1; done
python3 run_pipeline.py --species <last_name> --stage demo

# Optional: also generate static 2x4 studio sheet PNGs on disk (otherwise export on-demand from HTML5):
python3 run_pipeline.py --species <name> --sheets
```
- Runs ONLY `<name>` (never recalculates other Pokémon):
  - **Stage 1 (MCSS Extraction)**: bounds-checked zero-pad in `assemble_frame0` + animated frame-0 `static_IoU >= 0.85` gate (`min_static_iou` override, `[WARN]` below `0.96`).
  - **Step A+** (Quasi-orthographic `fov=4°` / `--lens 500` Bounded Camera Sweep + Selective Multi-View `±12°`, `+0.06` margin).
  - **Step B Hybrid** (works natively on both Draco `.glb` and `.DAE` rigs; auto-triggered only if unposed, with dedicated Back pass if `back IoU < 0.42`).
  - **Step C** (Anti-Infection Confidence Gate `conf_3d = clip(r_3d_sh / 0.20, 0, 1)` + `MAT_EYE`/`MAT_EMISSIVE` excluded from overhang AO).
  - **V3/V4 Continuity & Micro-Details**: outline-bounded `organic_island` blending (`CURVED_TUBE` & `OVOID_VOLUME`) + same-`part_id` 1px decorative line bridge + local relative contrast & deep-tone 1–2px structural lineart preservation (`shadow <= -0.60`, `thin_frac >= 0.85`, 85% pigment) + Stage 4 `eye_rim` protection.
  - **HTML5 Simulator & On-Demand Sheets**: rebuilds `demo/interactive_relight_demo.html` grouped by Pokémon (`#speciesSelect` sorted by National Dex + `#viewToggle` Front/Back + `📸 Export 2×4 Sheet` button `#exportSheetBtn`) and asserts ALL numeric gates + `node --check`. Static `out/render/<name>/v4/*_v4_hybrid_sheet.png` are generated **only on request** (`--sheets` or `--stage render`).
  - **Direct HTML Automation Map** (do NOT waste turns inspecting the HTML DOM):
    - Select Pokémon: `#speciesSelect` (`value="<species>"`) or `window.SPRITE_APP.select("<species>", "front"|"back")`
    - Toggle view: `#viewToggle button[data-view="front"|"back"]`
    - Export 2×4 PNG: `#exportSheetBtn` or `window.SPRITE_APP.exportSheetPng()`
    - Presets/Layers: `#presetBtns button[data-preset="fixed|day|sunset|night|matched"]`, `#layerBtns button[data-layer="cel|normal|ao|subparts|albedo"]`
- Visually inspect **1 compact image** by default (zero extra sheet generation unless requested):
  1. `out/lighting/<name>/v4_detail/debug_audit_strip.png` (compact 2×4: Vanilla, De-Shaded, Shadow, Micro-Details for Front & Back). Only pass `--sheets` and inspect `front/back_v4_hybrid_sheet.png` if specifically requested or debugging a shading issue.

### 4. Export `.esr` Binary Packs for Eidos Runtime
```bash
python3 export_eidos_assets.py --out ../eidos_data/remaster
```
- Exports `<monsno>[_f]_<front|back>.esr` (`ESR1` binary packs, 52-byte header + FNV-1a 64-bit `atlas_alpha_hash` + `L_cal` + `flame_uv` + 4 GPU-ready RGBA8 textures) for all ready configs (320 packs across all 160 configs).
- **Eidos Runtime Support**: Loaded automatically across OpenGL/GLES3 and SDL3 GPU (Vulkan/D3D12/Metal), and on Android via `$EIDOS_PUBLIC_DIR/remaster`. Includes automatic monochrome ground-shadow/hit-flash exclusion and in-game settings under **`Extras -> Sprite relighting`** (on/off) and **`Sprite lighting`** (`Auto` / `Day` / `Sunset` / `Night` override).

---

## Portability & Environment Variables
Move `sprite_remaster/` into any project; all internal paths resolve relative to this directory (`src/paths.py`).
Configure external dependencies via `PATH` or environment variables:
- `EIDOS_NARC` — path to BW NARC `a/0/0/4` (auto-checks `../eidos_data/data/a/0/0/4`, `./data/a/0/0/4`, `~/.local/share/eidos/extract-IRBO/data/a/0/0/4`)
- `JOLTEON_BIN` — path to `jolteon` CLI binary (auto-checks `PATH` and `~/jolteon/target/release/jolteon`)
- `HULLYEAH_BIN` — path to `hullyeah` CLI binary (optional, only used with `--audit-mesh`)

## Directory Map
- `README.md` — project overview & quick start for **MasterUnima**
- `AGENTS.md` — this portable quick-start guide
- `docs/AGENT_PLAYBOOK.md` — full technical specification for AI agents (Step A+, Step B Hybrid, Step C, `.esr` format, equations & gates)
- `docs/HUMAN_MANUAL.md` — complete beginner-to-expert human manual in English (glossary, math, architecture, Eidos runtime & field-tested reliability)
- `docs/HUMAN_MANUAL_IT.md` — complete Italian edition of the human manual (*Manuale Completo per Umani*)
- `configs/<species>.json` — declarative per-Pokémon configs (160 configs: 156 Gen 5 base + 3 female variants + 1 reference)
- `inspect_species.py` — atomic onboarding inspector (`Step A` + `Step A0` + `pose_check.png`, supports `--female`)
- `run_pipeline.py` — atomic single-species pipeline + gate verifier
- `export_eidos_assets.py` — packs generated assets into GPU-ready `.esr` binary packs for `eidos`
- `src/` — reusable core engine (`paths.py`, `extractor/extract_bw_sprites.py`, `model3d/load_glb.py`, `model3d/auto_pose.py`, `lighting/sculpt_v3.py`, `render/...`)
- `demo/interactive_relight_demo.html` — generated standalone 360° real-time HTML5 review simulator (gitignored)
- `out/` — generated per-species intermediate and final assets (gitignored)
