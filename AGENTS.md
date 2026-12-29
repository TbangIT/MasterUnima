# MasterUnima — Portable Zero-Token Agent Toolkit for Pokémon BW (`eidos`)

Self-contained, zero-Blender toolkit for 3D-guided normal mapping, AO, full-atlas MCSS animation support (`NCEC/NANR/NMCR/NMAR`), declarative emissive bloom, and hybrid anime cel-shading of Pokémon Black/White sprites.
**Production baseline**: **156/156 Unova base species** (`#494 Victini` → `#649 Genesect`) + **3/3 female gender variants** (`#521 Unfezant (F)`, `#592 Frillish (F)`, `#593 Jellicent (F)`) = **159 Gen 5 configs** (+ `charizard.json` reference = **160 configs**, **320 `.esr` binary packs**).
**V5 full-atlas pipeline** (border preservation, `NCEC` eye-blink 1:1 transfer, multi-MC contact AO, `emissive_zones`, guarded core-mass alignment, internal-crease AO, material-distinct grazing rim, and oriented emissive bounce) is active in `src/` and validated on pilot + reference species.

**Do NOT read or edit internal `src/` Python scripts to add a new Pokémon.** Use the atomic CLI tools and declarative `configs/<species>.json` files below.

---

## Quick Start (4 Steps per New Pokémon — Zero Manual Posing)

### 1. Inspect & Draft Config (1 command, ~25 lines stdout + 1 `pose_check.png`)
```bash
# Auto-downloads optimized .glb from Pokemon-3D-api/assets (Gen 1-5) with -M.glb / -F.glb fallback:
python3 inspect_species.py --species <name> --monsno <dex_id> --init-config
# Female gender variant (NARC slots +1/+3 front, +10/+12 back; auto-downloads <monsno>-F.glb):
python3 inspect_species.py --species <name>_f --monsno <dex_id> --female --init-config
# Or override with a local 3DS .zip (.DAE):
python3 inspect_species.py --species <name> --monsno <dex_id> --zip /path/to/3ds_model.zip --init-config
```
- Extracts ONLY `<name>` from NARC `a/0/0/4` (male/default slots `+0/+2` front, `+9/+11` back; female slots `+1/+3` front, `+10/+12` back with `--female`) plus full animation banks (`NCEC/NANR/NMCR/NMAR` → `<view>_mcss_anim.json`).
- Runs **Step A Bounded Camera Sweep** + **Step A0 Global 90° Orientation Recovery** (`0 ms` overhead on upright models) and reports `POSE_MISMATCH = YES | NO`.
- Prints the grouped 16-color NCLR table with HSV ramp clustering (`RAMP#k`) and automatic hints (`OUTLINE?`, `CREASE?`, `EYE?` from `NCEC` blink-delta, `EMISSIVE?`), plus `.GLB`/`.DAE` geometries (`[KEEP]` vs `[EXCLUDE PROP?]`).
- With `--init-config` (never overwrites unless `--force`), writes a draft `configs/<name>.json` including optional `emissive_zones`.
- Open `out/model3d/<name>/pose_check.png` (`512×256`: `2D Front | 3D Front | 2D Back | 3D Back`).

### 2. Review & Refine `configs/<name>.json` (~30 lines)
Key fields (copy `configs/serperior.json`, `configs/emboar.json`, or `configs/unfezant_f.json` as reference):
- `female`: optional boolean (`true` for female gender variants; exports `<monsno>_f_<view>.esr`).
- `min_static_iou`: optional float override for the animated frame-0 `static_IoU` gate (default `0.85`; `< 0.96` logs `[WARN]`).
- `include_geos`: keep main body/idle geometries, exclude attack props (`LVine`, `RVine`, unsheathed `LSword`/`RSword`, `AuraSkin`).
- `camera_mode`: `"auto"` (enables **Step A Bounded Sweep** + **Step A+ Selective Multi-View Bank `±12°`**).
- `pose_mode`: `"auto"` (triggers **Step B Hybrid 6-stage zero-token solver** only on `POSE_MISMATCH=YES`; skips in `0 ms` if already posed). Optional override: `"pose_ops"`.
- `deshade`: `{"mode": "declarative", "entries": {"<idx>": {"mat": 1|2|3|4|5|6, "shadow": -1..+1, "base_rgb": "lit:<lit_idx>"|"palette"|[r,g,b]}}}`.
  - **CRITICAL — Preserve Palette & Structural Lineart**:
    - Map `"base_rgb": "lit:<lit_idx>"` **ONLY** for true shadow steps of the *same* surface ramp.
    - Internal colored outlines / eyelid strokes / creases MUST use `"mat": 6, "shadow": -0.70, "base_rgb": "palette"`.
    - Distinct anatomical colors (inner ear, spots, eyes, emissives) MUST use `"base_rgb": "palette"`.
  - Material IDs: `1` organic matte (softer grazing rim `0.72×`), `2` hard matte armor/shell (stronger grazing rim `1.12×` + internal-crease cavity AO), `3` claw/tooth (`1.12×`), `4` eye (excluded from overhang AO, 1:1 `NCEC` blink copy), `5` emissive flame/energy, `6` outline (protected by `Case A/B` border-preserving de-shading).
- `emissive_zones` *(optional)*: declarative light-emitting masks for Stage 4c (zero normal-map perturbation):
  - `mode: "cells"` (restricts emission to specific `NCEC` cells, e.g. flames on Emboar's mane/beard without lighting matching belt hues) or `mode: "palette"` (e.g. Golurk runes, Zekrom crest/turbine).
  - Supports `palette_indices` (`alpha=255`), optional `soft_palette_indices` (`alpha=90`), `bloom_radius`, and `bloom_strength`.

### 3. Run Pipeline & Verify Gates (1 command)
```bash
# Single species (skips static 2x4 sheets & 41 MB monolith HTML by default):
python3 run_pipeline.py --species <name>

# Optional flags:
python3 run_pipeline.py --species <name> --stage lighting   # re-run only lighting/V5 atlas/emissive
python3 run_pipeline.py --species <name> --sheets           # also write 2x4 studio sheet PNGs
python3 run_pipeline.py --species <name> --with-demo        # also rebuild 41 MB interactive_relight_demo.html

# Parallel batch (run extract -> 3d -> lighting concurrently per species, then rebuild demo ONCE):
for st in extract 3d lighting; do python3 run_pipeline.py --species <name> --stage $st || exit 1; done
python3 run_pipeline.py --species <last_name> --stage demo

# Lightweight animated V5 viewer (60 FPS MCSS, no base64 inside HTML):
python3 src/render/build_pilot_animated_demo.py
```
- **Recommended Render / Preview Defaults** (single source of truth in `src/render/cel_shader_v5.py`, `0/255` Python↔JS parity):
  - **Presets**: `fixed` (`w_match = 0.35`, `bloom_mult = 0.35`), `matched` (`w_match = 1.00`, `bloom_mult = 0.25`), **`day` (`0.25`) / `sunset` (`0.70`) / `night` (`1.00`) with `w_match = 0.25`**.
  - **Dir Light Intensity**: **`0.14`** (material-distinct grazing rim: `mat 2/3`: `1.25 + 0.35·dark_t`, `mat 1`: `0.55`).
  - **Bloom Intensity**: **`0.40×`** (protected dual-lobe screen bloom: zero spill/halo on `MAT_OUTLINE (6)` and `MAT_EYE (4)`, `0.65·facing` body spill, `0.35×` screen halo on non-emissive body).
- **1-Block Gate Telemetry**: `verify_gates` prints `static`, `IoU_3d`, `conf`, `r_raw`, `AO(mean/p10/std)`, `border=A/B`, `em=b/s`, `eye_d`, `splits=0`, `atlas=100%` per view.
- **Visual Audit (1 compact image)**: inspect `out/lighting/<name>/v4_detail/debug_audit_strip.png` (`960×352`, 2×6: `Vanilla | De-Shaded | Shadow | Normal V5 | AO V5 | Det+Emissive` for Front & Back).
- **Direct HTML Automation Hooks**:
  - `demo/pilot_animated.html`: `window.PILOT_APP.{select, setAnim, setBlink, setBloom(on, scale), setBg, setDirLight(on, str), setMc, setMode, setLayer, setPreset, getState}`.
  - `demo/interactive_relight_demo.html`: `#speciesSelect`, `#viewToggle`, `#exportSheetBtn`, `window.SPRITE_APP.{catalog, select, exportSheetPng, getState}`.

### 4. Export `.esr` Binary Packs for Eidos Runtime
```bash
python3 export_eidos_assets.py --out ../eidos_data/remaster --verify
```
- Prefers `v5_atlas/` when present and packs `<monsno>[_f]_<front|back>.esr` (`ESR2` 64-byte header + `flags` (`is_back | is_female | has_emissive`) + FNV-1a 64-bit `atlas_alpha_hash` + `L_cal` + `flame_uv` + bloom metadata + 4 base RGBA8 textures + conditional `atlas_emissive`/`asm_emissive` RGBA8 payloads).

---

## Portability & Environment Variables
All internal paths resolve relative to the repository root (`src/paths.py`). Configure external tools via `PATH` or environment variables:
- `EIDOS_NARC` — path to BW NARC `a/0/0/4` (auto-checks `../eidos_data/data/a/0/0/4`, `./data/a/0/0/4`, `~/.local/share/eidos/extract-IRBO/data/a/0/0/4`)
- `JOLTEON_BIN` — path to `jolteon` CLI binary (auto-checks `PATH` and `~/jolteon/target/release/jolteon`)
- `HULLYEAH_BIN` — path to `hullyeah` CLI binary (optional, only with `--audit-mesh`)

## Directory Map
- `AGENTS.md` — this portable quick-start guide
- `docs/AGENT_PLAYBOOK.md` — full technical specification for AI agents (V4→V5 stages, equations & gates)
- `docs/HUMAN_MANUAL.md` / `docs/HUMAN_MANUAL_IT.md` — complete EN & IT human manuals
- `configs/<species>.json` — declarative per-Pokémon configs (`160` files)
- `inspect_species.py` — onboarding inspector (`--init-config`, NCEC eye-delta, HSV ramps, `EMISSIVE?`, Step A/A0)
- `run_pipeline.py` — single-species pipeline + 2×6 strip + 1-block telemetry + deterministic gates
- `export_eidos_assets.py` — packs assets (preferring `v5_atlas/`) into `.esr` (`ESR2`, `--verify`) binary packs
- `src/` — core engine (`paths.py`, `extractor/extract_bw_sprites.py`, `model3d/*`, `lighting/deshade_and_normal.py`, `lighting/sculpt_v3.py`, `lighting/preserve_micro_details.py`, `lighting/atlas_cells.py`, `lighting/emissive_zones.py`, `render/cel_shader_v5.py`, `render/cel_render_v4_hybrid.py`, `render/build_pilot_animated_demo.py`, `render/build_interactive_demo.py`)
- `demo/` — generated HTML5 simulators (gitignored)
- `out/` — generated per-species intermediate and final assets (gitignored)
