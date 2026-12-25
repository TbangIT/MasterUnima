# MasterUnima

**3D-Guided Normal Mapping, Ambient Occlusion, and Hybrid Anime Cel-Shading for Pokémon Black & White (`eidos`)**

MasterUnima is a self-contained, zero-Blender, deterministic sprite remastering toolkit for Pokémon Black/White MCSS battle sprites. It combines automated 3D anatomical guidance (`.glb` Draco / `.DAE` rendered via [Jolteon](https://github.com/TbangIT/MasterUnima)) with strict 2D pixel-art anchoring, exporting GPU-ready `.esr` binary packs for the **Eidos** multi-backend runtime.

---

## Production Coverage

- **156 / 156 Unova (Gen 5) base species** (`#494 Victini` → `#649 Genesect`)
- **3 / 3 female gender variants** (`#521 Unfezant (F)`, `#592 Frillish (F)`, `#593 Jellicent (F)`)
- **160 declarative configs** (`159` Gen 5 + `charizard.json` reference) → **320 `.esr` binary packs** (Front & Back)
- **Full National Dex Roadmap (Gen 1–5)**: Gen 5 is the first completed milestone; the toolkit, auto-downloader (`Pokemon-3D-api/assets`), and pipeline natively support converting **all Pokémon present in Pokémon Black & White (`#001 Bulbasaur` → `#649 Genesect`)**, including gender variants.
- **Zero-Blender, deterministic pipeline** with automated numeric verification gates (`static_IoU`, unit normals, `Nz >= 0.30`, `AO ∈ [0.35, 1.0]`, `seamless_false_splits == 0`, `same_color_diff_material_seams == 0`, `100%` atlas coverage, `node --check`)

---

## Documentation

| Document | Audience | Description |
| :--- | :--- | :--- |
| **[AGENTS.md](AGENTS.md)** | AI Agents / CLI Users | 4-step portable quick-start guide, de-shading rules, HTML automation hooks, environment variables |
| **[docs/AGENT_PLAYBOOK.md](docs/AGENT_PLAYBOOK.md)** | AI Agents / Engineers | Complete technical specification (Step A / A0 / A+, Step B Hybrid, Step C, V4 micro-details, `.esr` binary format, gates) |
| **[docs/HUMAN_MANUAL.md](docs/HUMAN_MANUAL.md)** | Human Readers (English) | Beginner-to-expert manual: glossary, architecture, math, Eidos runtime integration, and field-tested bug chronicle |
| **[docs/HUMAN_MANUAL_IT.md](docs/HUMAN_MANUAL_IT.md)** | Human Readers (Italiano) | *Manuale Completo per Umani*: edizione italiana integrale del manuale tecnico |

---

## Quick Start

### Prerequisites
- Python 3.10+ with `numpy`, `scipy`, `Pillow`, `DracoPy`
- Node.js (`node --check` for HTML5 simulator verification)
- Compiled `jolteon` CLI binary (`JOLTEON_BIN` or on `PATH`)
- Extracted Pokémon Black/White NARC `a/0/0/4` (`EIDOS_NARC` or default lookup paths in `src/paths.py`)

### 1. Inspect a Species
```bash
# Default (auto-downloads optimized .glb with automatic -M.glb fallback):
python3 inspect_species.py --species serperior --monsno 497

# Female gender variant (NARC slots +1/+3 front, +10/+12 back; auto-downloads -F.glb):
python3 inspect_species.py --species unfezant_f --monsno 521 --female
```

### 2. Run the Pipeline
```bash
# Run full pipeline + deterministic verification gates for one species:
python3 run_pipeline.py --species serperior

# Optional: also write static 2x4 studio comparison sheets to out/render/:
python3 run_pipeline.py --species serperior --sheets
```

### 3. Export `.esr` Packs for Eidos
```bash
python3 export_eidos_assets.py --out ../eidos_data/remaster
```

---

## Eidos Runtime Integration

- **Binary Packs (`.esr` / `ESR1`)**: Each `<monsno>[_f]_<front|back>.esr` bundles a 52-byte header (including a 64-bit FNV-1a opaque-alpha hash for `O(1)` runtime lookup, calibrated `L_cal`, and `flame_uv`) plus 4 GPU-ready RGBA8 payloads (atlas albedo, atlas normal/AO/material, assembled frame-0 albedo, assembled frame-0 normal/AO/material).
- **Multi-Backend GPU Support**: Works across **OpenGL / GLES3** and **SDL3 GPU** (**Vulkan**, **D3D12**, **Metal**), and on **Android** via `$EIDOS_PUBLIC_DIR/remaster`.
- **Clean Battle Effects**: Monochrome ground shadows and hit/status flashes are automatically excluded from normal-mapped relighting.
- **In-Game Controls**: Toggle relighting under **`Extras -> Sprite relighting`** and switch time-of-day presets under **`Sprite lighting`** (`Auto` / `Day` / `Sunset` / `Night`).

---

## License

See [LICENSE](LICENSE).
