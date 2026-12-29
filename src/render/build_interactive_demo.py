#!/usr/bin/env python3
"""
Builds a single-file, zero-dependency, 60-FPS interactive HTML5 relighting simulator
for Samurott (#503) and Charizard (#006), front & back, using the exact V3 seamless
normal/AO/subpart maps and V4 hybrid anime cel-shading + gentle pixel-art cleanup.

Output: /home/tbang/poketest/sprite_remaster/demo/interactive_relight_demo.html
"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT_HTML = ROOT / "demo" / "interactive_relight_demo.html"


def discover_species_views() -> list[tuple[str, str, str, str, int]]:
    """Auto-discover all configured species from configs/*.json that have V3/V4 lighting outputs, sorted by National Dex."""
    cfg_dir = ROOT / "configs"
    items: list[tuple[int, str, str]] = []
    if cfg_dir.is_dir():
        for p in sorted(cfg_dir.glob("*.json")):
            c = json.loads(p.read_text(encoding="utf-8"))
            sp = c["species"]
            if (ROOT / "out" / "lighting" / sp / "v3" / "front_calibration_v3.json").is_file():
                items.append((int(c["monsno"]), sp, c.get("display_name", sp.title())))
    items.sort(key=lambda t: (t[0], t[1]))
    views: list[tuple[str, str, str, str, int]] = []
    for dex, sp, dname in items:
        views.append((sp, "front", f"{dname} (#{dex:03d}) — Front", dname, dex))
        views.append((sp, "back", f"{dname} (#{dex:03d}) — Back", dname, dex))
    return views


SPECIES_VIEWS = discover_species_views() or [
    ("charizard", "front", "Charizard (#006) — Front", "Charizard", 6),
    ("charizard", "back", "Charizard (#006) — Back", "Charizard", 6),
    ("serperior", "front", "Serperior (#497) — Front", "Serperior", 497),
    ("serperior", "back", "Serperior (#497) — Back", "Serperior", 497),
    ("samurott", "front", "Samurott (#503) — Front", "Samurott", 503),
    ("samurott", "back", "Samurott (#503) — Back", "Samurott", 503),
]


def _b64_raw(arr: np.ndarray) -> str:
    return base64.b64encode(arr.tobytes()).decode("ascii")


def pack_sprite_data(species: str, view: str, label: str, display_name: str = "", monsno: int = 0) -> dict[str, Any]:
    ext_dir = ROOT / "out" / "extracted" / species
    l1_dir = ROOT / "out" / "lighting" / species
    v3_dir = l1_dir / "v3"
    v4d_dir = l1_dir / "v4_detail"

    vanilla = np.array(Image.open(ext_dir / f"{view}_assembled.png").convert("RGBA"), dtype=np.uint8)
    alb_p = v4d_dir / f"{view}_albedo_detail_v4.png"
    albedo = np.array(Image.open(alb_p if alb_p.exists() else (l1_dir / f"{view}_albedo_deshaded.png")).convert("RGBA"), dtype=np.uint8)
    nrm_p = v4d_dir / f"{view}_normal_v4.npy"
    normal = np.load(nrm_p if nrm_p.exists() else (v3_dir / f"{view}_normal_v3.npy")).astype(np.float32)
    ao_p = v4d_dir / f"{view}_ao_v4.npy"
    ao = np.load(ao_p if ao_p.exists() else (v3_dir / f"{view}_ao_v3.npy")).astype(np.float32)
    mat_v3_path = v3_dir / f"{view}_material_map_v3.npy"
    mat = np.load(mat_v3_path if mat_v3_path.exists() else (l1_dir / f"{view}_material_map.npy")).astype(np.uint8)
    subparts = np.load(v3_dir / f"{view}_subparts_v3.npy").astype(np.int32)
    cal = json.loads((v3_dir / f"{view}_calibration_v3.json").read_text())

    h, w = mat.shape
    # Quantize normal (-1..1 -> 0..255) and ao (0..1 -> 0..255) for compact, exact client decoding
    norm_u8 = np.clip(np.round((normal * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    ao_u8 = np.clip(np.round(ao * 255.0), 0, 255).astype(np.uint8)
    # Remap subparts to compact 0..255 (0 = none/background)
    sp_u8 = np.clip(subparts + 1, 0, 255).astype(np.uint8)

    # Flame centroid (if emissive pixels exist, e.g. Charizard)
    em_ys, em_xs = np.where(mat == 5)
    flame = None
    if len(em_xs) > 0:
        flame = [float(np.mean(em_xs)), float(np.mean(em_ys))]

    # Precompute 2px outer silhouette mask for sunset/night rim light
    opaque = (albedo[:, :, 3] > 0)
    pad = np.pad(opaque, 1, mode="constant", constant_values=False)
    er1 = opaque & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    pad2 = np.pad(er1, 1, mode="constant", constant_values=False)
    er2 = er1 & pad2[:-2, 1:-1] & pad2[2:, 1:-1] & pad2[1:-1, :-2] & pad2[1:-1, 2:]
    near_sil = (opaque & (~er2)).astype(np.uint8)

    # Subpart visualization RGB for inspector mode
    sp_vis = np.array(Image.open(v3_dir / f"{view}_subparts_v3_vis.png").convert("RGBA"), dtype=np.uint8)

    return {
        "key": f"{species}_{view}",
        "species": species,
        "display_name": display_name or species.title(),
        "monsno": int(monsno),
        "view": view,
        "label": label,
        "w": int(w),
        "h": int(h),
        "l_cal": [float(x) for x in cal["L_cal"]],
        "l_cal_az": float(cal.get("L_cal_az_deg", 0.0)),
        "l_cal_el": float(cal.get("L_cal_el_deg", 35.0)),
        "flame": flame,
        "vanilla": _b64_raw(vanilla),
        "albedo": _b64_raw(albedo),
        "normal": _b64_raw(norm_u8),
        "ao": _b64_raw(ao_u8),
        "mat": _b64_raw(mat),
        "subparts": _b64_raw(sp_u8),
        "near_sil": _b64_raw(near_sil),
        "sp_vis": _b64_raw(sp_vis),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Pokemon BW Sprite Remaster — Real-Time Cel-Shading Simulator (V4)</title>
<style>
  :root {
    --bg: #14171f;
    --panel: #1c212c;
    --border: #2c3344;
    --text: #e6ebf5;
    --muted: #8c96ab;
    --accent: #5ea1ff;
    --accent2: #f5a65b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }
  header {
    padding: 14px 20px;
    border-bottom: 1px solid var(--border);
    background: #181c26;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: 0.2px; }
  header .sub { font-size: 12px; color: var(--muted); }
  .badge {
    font-size: 11px;
    padding: 4px 9px;
    border-radius: 999px;
    background: #232a38;
    border: 1px solid var(--border);
    color: #9ec5ff;
  }
  main {
    display: grid;
    grid-template-columns: 1fr 340px;
    gap: 16px;
    padding: 16px 20px;
    flex: 1;
    max-width: 1400px;
    width: 100%;
    margin: 0 auto;
  }
  @media (max-width: 960px) {
    main { grid-template-columns: 1fr; }
  }
  .stage-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .stage-toolbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }
  .pokemon-picker {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
  }
  select.species-select {
    background: #242a38;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    min-width: 190px;
  }
  select.species-select:focus { outline: none; border-color: var(--accent); }
  .btn-group { display: flex; flex-wrap: wrap; gap: 6px; }
  button {
    background: #242a38;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 11px;
    font-size: 12px;
    cursor: pointer;
    transition: 0.12s background, 0.12s border-color;
  }
  button:hover { background: #2d3547; }
  button.active {
    background: #26416b;
    border-color: var(--accent);
    color: #fff;
  }
  .canvas-wrap {
    position: relative;
    background: radial-gradient(circle at 50% 45%, #262c3a 0%, #191d27 75%);
    border: 1px solid var(--border);
    border-radius: 10px;
    flex: 1;
    min-height: 460px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    cursor: grab;
    user-select: none;
    touch-action: none;
  }
  .canvas-wrap:active { cursor: grabbing; }
  .split-container {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 28px;
    flex-wrap: wrap;
  }
  .sprite-box {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
  }
  .sprite-box span {
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.6px;
  }
  canvas.pixel {
    image-rendering: pixelated;
    image-rendering: crisp-edges;
  }
  #lightGizmo {
    position: absolute;
    inset: 0;
    pointer-events: none;
  }
  .hint {
    font-size: 12px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
  .controls {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .section-title {
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 6px;
  }
  .slider-row {
    display: flex;
    flex-direction: column;
    gap: 4px;
    margin-bottom: 8px;
  }
  .slider-head {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
  }
  .slider-head .val { color: #9ec5ff; font-variant-numeric: tabular-nums; }
  input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
  }
  .toggle-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    padding: 4px 0;
  }
  .telemetry {
    background: #141821;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #b7c2d6;
    line-height: 1.5;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>Pokemon BW Sprite Remaster — Real-Time Anime Cel-Shading Simulator (V4)</h1>
    <div class="sub">Drag directly on the canvas to move the 3D light in real time • Seamless V3 Normal Map + Gentle V4 Cleanup</div>
  </div>
  <div class="badge" id="perfBadge">Ready • 0.0 ms/frame</div>
</header>

<main>
  <section class="stage-card">
    <div class="stage-toolbar">
      <div class="pokemon-picker" id="pokemonPicker">
        <button id="prevSpeciesBtn" title="Previous Pokémon">◀</button>
        <select id="speciesSelect" class="species-select" aria-label="Select Pokémon"></select>
        <button id="nextSpeciesBtn" title="Next Pokémon">▶</button>
        <div class="btn-group" id="viewToggle">
          <button data-view="front" class="active">Front</button>
          <button data-view="back">Back</button>
        </div>
      </div>
      <div class="btn-group" id="layerBtns">
        <button data-layer="cel" class="active">Final Cel</button>
        <button data-layer="normal">Normal V3</button>
        <button data-layer="ao">AO V3</button>
        <button data-layer="subparts">Sub-Parts</button>
        <button data-layer="albedo">De-Shaded</button>
        <button id="exportSheetBtn" title="Download 2×4 Studio Sheet PNG for current Pokémon & view">📸 Export 2×4 Sheet</button>
      </div>
    </div>

    <div class="canvas-wrap" id="stageWrap">
      <div class="split-container">
        <div class="sprite-box" id="vanillaBox">
          <span>Original Vanilla BW</span>
          <canvas id="vanillaCanvas" class="pixel"></canvas>
        </div>
        <div class="sprite-box">
          <span id="liveLabel">V4 Real-Time Cel</span>
          <canvas id="liveCanvas" class="pixel"></canvas>
        </div>
      </div>
      <canvas id="lightGizmo"></canvas>
    </div>

    <div class="hint">
      <span>💡 <b>Drag with mouse/touch</b> to orbit the light <b>360°</b> around the Pokémon (front, sides, and backlight)</span>
      <span id="vecReadout">L = (0.00, 0.00, 1.00)</span>
    </div>
  </section>

  <aside class="controls">
    <div>
      <div class="section-title">Time-of-Day Presets (eidos)</div>
      <div class="btn-group" id="presetBtns">
        <button data-preset="fixed">Fixed</button>
        <button data-preset="day" class="active">Day (Soft Sun)</button>
        <button data-preset="sunset">Sunset</button>
        <button data-preset="night">Night (Moon)</button>
        <button data-preset="matched">Matched Only</button>
      </div>
    </div>

    <div>
      <div class="section-title">3D Light Orbit (Full 360° Space)</div>
      <div class="btn-group" style="margin-bottom:8px;">
        <button id="orbitBtn">▶ Auto-Orbit 360°</button>
        <button id="backLightBtn">🌑 Backlight (-150°)</button>
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>Azimuth 360° (Front ↔ Back)</span><span class="val" id="azVal">+48°</span></div>
        <input id="azSlider" type="range" min="-180" max="180" step="1" value="48" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>Elevation (Bottom ↔ Top)</span><span class="val" id="elVal">+35°</span></div>
        <input id="elSlider" type="range" min="-80" max="80" step="1" value="35" />
      </div>
    </div>

    <div>
      <div class="section-title">Hybrid Weights & V4 Shader</div>
      <div class="slider-row">
        <div class="slider-head"><span>Matched Light Weight (w_match)</span><span class="val" id="wMatchVal">0.25</span></div>
        <input id="wMatchSlider" type="range" min="0" max="1" step="0.05" value="0.25" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>Solar Light Intensity</span><span class="val" id="brightVal">1.00×</span></div>
        <input id="brightSlider" type="range" min="0.70" max="1.25" step="0.02" value="1.00" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>AO / Cast Shadow Strength</span><span class="val" id="aoVal">0.52</span></div>
        <input id="aoSlider" type="range" min="0" max="0.85" step="0.02" value="0.52" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>Pixel Zoom (Nearest)</span><span class="val" id="zoomVal">4×</span></div>
        <input id="zoomSlider" type="range" min="2" max="6" step="1" value="4" />
      </div>
    </div>

    <div>
      <div class="section-title">Quality Options</div>
      <label class="toggle-row">
        <span>Show Vanilla BW Side-by-Side</span>
        <input id="compareToggle" type="checkbox" checked />
      </label>
      <label class="toggle-row">
        <span>Show 3D Light Indicator</span>
        <input id="gizmoToggle" type="checkbox" checked />
      </label>
    </div>

    <div class="telemetry" id="telemetryBox"></div>
  </aside>
</main>

<script>
const RAW_DATA = __SPRITE_DATA_JSON__;

function b64ToU8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

const SPRITES = {};
for (const item of RAW_DATA) {
  const nU8 = b64ToU8(item.normal);
  const aoU8 = b64ToU8(item.ao);
  const nPx = item.w * item.h;
  const normal = new Float32Array(nPx * 3);
  for (let i = 0; i < nPx * 3; i++) normal[i] = (nU8[i] / 255.0) * 2.0 - 1.0;
  const ao = new Float32Array(nPx);
  for (let i = 0; i < nPx; i++) ao[i] = aoU8[i] / 255.0;

  SPRITES[item.key] = {
    ...item,
    vanillaU8: b64ToU8(item.vanilla),
    albedoU8: b64ToU8(item.albedo),
    normalU8: nU8,
    aoU8: aoU8,
    spVisU8: b64ToU8(item.sp_vis),
    normal,
    ao,
    mat: b64ToU8(item.mat),
    subparts: b64ToU8(item.subparts),
    nearSil: b64ToU8(item.near_sil),
  };
}

const PRESETS = {
  fixed: {
    name: "Fixed",
    az: 0, el: 55, wMatch: 0.35,
    bright: 1.10, aoWeight: 0.56,
    light: [1.00, 1.00, 0.99],
    shadow: [0.72, 0.70, 0.78],
    deep: [0.54, 0.52, 0.64],
    rim: null, rimStr: 0.0, flameStr: 0.22
  },
  day: {
    name: "Day (Soft Sun)",
    az: 48, el: 35, wMatch: 0.25,
    bright: 1.00, aoWeight: 0.52,
    light: [1.00, 0.99, 0.96],
    shadow: [0.72, 0.70, 0.78],
    deep: [0.54, 0.52, 0.64],
    rim: null, rimStr: 0.0, flameStr: 0.22
  },
  sunset: {
    name: "Sunset",
    az: 50, el: 14, wMatch: 0.25,
    bright: 1.00, aoWeight: 0.52,
    light: [0.98, 0.82, 0.66],
    shadow: [0.48, 0.42, 0.64],
    deep: [0.34, 0.29, 0.50],
    rim: [1.14, 0.74, 0.42], rimStr: 0.22, flameStr: 0.46
  },
  night: {
    name: "Night (Moon)",
    az: -38, el: 44, wMatch: 0.25,
    bright: 1.00, aoWeight: 0.52,
    light: [0.76, 0.82, 0.94],
    shadow: [0.40, 0.44, 0.64],
    deep: [0.28, 0.31, 0.48],
    rim: [0.74, 0.86, 1.05], rimStr: 0.20, flameStr: 0.56
  },
  matched: {
    name: "Matched Only",
    az: 0, el: 30, wMatch: 1.00,
    bright: 1.00, aoWeight: 0.52,
    light: [1.00, 1.00, 0.99],
    shadow: [0.72, 0.70, 0.78],
    deep: [0.54, 0.52, 0.64],
    rim: null, rimStr: 0.0, flameStr: 0.20
  }
};

const state = {
  key: RAW_DATA[0].key,
  preset: "day",
  layer: "cel",
  az: 48,
  el: 35,
  wMatch: 0.25,
  bright: 1.0,
  aoWeight: 0.52,
  zoom: 4,
  cleanup: true,
  compare: true,
  gizmo: true,
};

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
function smoothstep(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

function azElToVec(azDeg, elDeg) {
  const az = (azDeg * Math.PI) / 180;
  const el = (elDeg * Math.PI) / 180;
  const ce = Math.cos(el);
  const lx = Math.sin(az) * ce;
  const ly = Math.sin(el);
  const lz = Math.cos(az) * ce; // Full 360° sphere: +Z front, -Z behind (backlight)
  const inv = 1.0 / (Math.hypot(lx, ly, lz) || 1.0);
  return [lx * inv, ly * inv, lz * inv];
}

function renderSprite(sp) {
  const t0 = performance.now();
  const { w, h, albedoU8, normal, ao, mat, subparts, nearSil, l_cal, flame } = sp;
  const nPx = w * h;
  const out = new Uint8ClampedArray(nPx * 4);

  if (state.layer !== "cel") {
    for (let i = 0; i < nPx; i++) {
      const a = albedoU8[i * 4 + 3];
      if (a === 0) continue;
      if (state.layer === "normal") {
        out[i * 4] = sp.normalU8[i * 3];
        out[i * 4 + 1] = sp.normalU8[i * 3 + 1];
        out[i * 4 + 2] = sp.normalU8[i * 3 + 2];
        out[i * 4 + 3] = 255;
      } else if (state.layer === "ao") {
        const v = sp.aoU8[i];
        out[i * 4] = v; out[i * 4 + 1] = v; out[i * 4 + 2] = v; out[i * 4 + 3] = 255;
      } else if (state.layer === "subparts") {
        out[i * 4] = sp.spVisU8[i * 4];
        out[i * 4 + 1] = sp.spVisU8[i * 4 + 1];
        out[i * 4 + 2] = sp.spVisU8[i * 4 + 2];
        out[i * 4 + 3] = 255;
      } else if (state.layer === "albedo") {
        out[i * 4] = albedoU8[i * 4];
        out[i * 4 + 1] = albedoU8[i * 4 + 1];
        out[i * 4 + 2] = albedoU8[i * 4 + 2];
        out[i * 4 + 3] = 255;
      }
    }
    return { out, ms: performance.now() - t0, lEff: azElToVec(state.az, state.el), cleaned: 0 };
  }

  const p = PRESETS[state.preset];
  const lDyn = azElToVec(state.az, state.el);
  const wm = state.wMatch;
  let ex = wm * l_cal[0] + (1 - wm) * lDyn[0];
  let ey = wm * l_cal[1] + (1 - wm) * lDyn[1];
  let ez = wm * l_cal[2] + (1 - wm) * lDyn[2];
  const eInv = 1.0 / (Math.hypot(ex, ey, ez) || 1.0);
  ex *= eInv; ey *= eInv; ez *= eInv;

  // Anchor thresholds on non-negative Z so backlighting (Lz < 0) naturally plunges front into shadow + rim
  const ezPos = Math.max(0.0, ez);
  const tMidBase = 0.24 + 0.54 * ezPos;
  const tDeepBase = Math.max(0.02, tMidBase - 0.26);
  const tCatchBase = Math.min(0.93, tMidBase + 0.22);
  // Automatic anime backlight rim when light orbits to the sides or behind (lDyn.z < 0.35)
  const backRimAmt = smoothstep(0.35, -0.55, lDyn[2]) * (1.0 - wm * 0.65);

  const shadeArr = new Float32Array(nPx);
  const band = new Int8Array(nPx);
  const distThresh = new Float32Array(nPx);
  band.fill(-1);

  const aoW = state.aoWeight;
  for (let i = 0; i < nPx; i++) {
    const m = mat[i];
    if (m === 0 || albedoU8[i * 4 + 3] === 0) continue;
    const nx = normal[i * 3], ny = normal[i * 3 + 1], nz = normal[i * 3 + 2];
    const sMatch = nx * l_cal[0] + ny * l_cal[1] + nz * l_cal[2];
    const sDyn = nx * lDyn[0] + ny * lDyn[1] + nz * lDyn[2];
    const sHyb = wm * sMatch + (1 - wm) * sDyn;
    const sh = sHyb * ((1.0 - aoW) + aoW * ao[i]);
    shadeArr[i] = sh;

    if (m === 1 || m === 2 || m === 3) {
      const off = m === 2 ? 0.03 : 0.0;
      const td = tDeepBase + off;
      const tm = tMidBase + off;
      const tc = tCatchBase + (m === 2 ? 0.0 : -0.02);
      let b = 0;
      if (sh >= tm) b = 2;
      else if (sh >= td) b = 1;
      if ((m === 2 || m === 3) && sh >= tc) b = 3;
      band[i] = b;
      let dt = Math.min(Math.abs(sh - td), Math.abs(sh - tm));
      if (m === 2 || m === 3) dt = Math.min(dt, Math.abs(sh - tc));
      distThresh[i] = dt;
    }
  }

  // Automatic macro-surface adaptive pixel-art cleanup (protects recessed micro-creases & small details)
  let cleaned = 0;
  const partSizes = new Map();
  for (let i = 0; i < nPx; i++) {
    if (band[i] >= 0) {
      const key = (subparts[i] << 4) | mat[i];
      partSizes.set(key, (partSizes.get(key) || 0) + 1);
    }
  }
  // Pass 1: strict 1px orphan despeckle (subparts >= 16px, protects micro-creases ao < 0.72)
  const b1 = new Int8Array(band);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const bi = band[i];
      if (bi < 0 || ao[i] < 0.72) continue;
      const spId = subparts[i], m = mat[i];
      if ((partSizes.get((spId << 4) | m) || 0) < 16) continue;
      const nIdx = [i - w, i + w, i - 1, i + 1];
      let sameN = 0, diffSameBand = 0;
      const counts = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) {
        const j = nIdx[k];
        if (subparts[j] === spId && mat[j] === m && band[j] >= 0) {
          sameN++;
          if (band[j] === bi) diffSameBand++;
          counts[band[j]]++;
        }
      }
      if (sameN >= 2 && diffSameBand === 0) {
        let bestB = bi, bestC = 0;
        for (let c = 0; c < 4; c++) if (counts[c] > bestC) { bestC = counts[c]; bestB = c; }
        b1[i] = bestB;
        cleaned++;
      }
    }
  }
  // Pass 2: confidence-gated anti-jag (±0.06, macro smooth surfaces >= 48px, ao >= 0.78)
  const b2 = new Int8Array(b1);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const bi = b1[i];
      if (bi < 0 || distThresh[i] > 0.06 || ao[i] < 0.78) continue;
      const spId = subparts[i], m = mat[i];
      if ((partSizes.get((spId << 4) | m) || 0) < 48) continue;
      const nIdx = [i - w, i + w, i - 1, i + 1];
      const counts = [0, 0, 0, 0];
      let total = 0;
      for (let k = 0; k < 4; k++) {
        const j = nIdx[k];
        if (subparts[j] === spId && mat[j] === m && b1[j] >= 0) {
          counts[b1[j]]++;
          total++;
        }
      }
      if (total >= 3) {
        for (let c = 0; c < 4; c++) {
          if (c !== bi && counts[c] >= 3) {
            b2[i] = c;
            cleaned++;
            break;
          }
        }
      }
    }
  }
  band.set(b2);

  const lCol = [p.light[0] * state.bright, p.light[1] * state.bright, p.light[2] * state.bright];
  const sCol = p.shadow;
  const dCol = p.deep;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const a = albedoU8[i * 4 + 3];
      if (a === 0) continue;
      const m = mat[i];
      const ar = albedoU8[i * 4] / 255.0;
      const ag = albedoU8[i * 4 + 1] / 255.0;
      const ab = albedoU8[i * 4 + 2] / 255.0;
      let r = ar, g = ag, b = ab;

      if (m === 6) {
        r = ar * (0.74 + 0.26 * sCol[0]);
        g = ag * (0.74 + 0.26 * sCol[1]);
        b = ab * (0.74 + 0.26 * sCol[2]);
      } else if (m === 5) {
        r = clamp01(ar * 1.05);
        g = clamp01(ag * 1.05);
        b = clamp01(ab * 1.05);
      } else if (m === 4) {
        const ny = normal[i * 3 + 1];
        const lid = 0.91 + 0.09 * smoothstep(-0.25, 0.45, ny);
        r = ar * lid * (0.80 + 0.20 * lCol[0]);
        g = ag * lid * (0.80 + 0.20 * lCol[1]);
        b = ab * lid * (0.80 + 0.20 * lCol[2]);
      } else if (m === 1 || m === 2 || m === 3) {
        const bi = band[i];
        const luma = 0.299 * ar + 0.587 * ag + 0.114 * ab;
        if (bi === 0) {
          const sat = m === 1 ? 1.16 : 1.10;
          const sr = clamp01(luma + (ar - luma) * sat);
          const sg = clamp01(luma + (ag - luma) * sat);
          const sb = clamp01(luma + (ab - luma) * sat);
          r = sr * dCol[0]; g = sg * dCol[1]; b = sb * dCol[2];
        } else if (bi === 1) {
          const sat = m === 1 ? 1.14 : 1.08;
          const sr = clamp01(luma + (ar - luma) * sat);
          const sg = clamp01(luma + (ag - luma) * sat);
          const sb = clamp01(luma + (ab - luma) * sat);
          r = sr * sCol[0]; g = sg * sCol[1]; b = sb * sCol[2];
        } else if (bi === 2) {
          r = ar * lCol[0]; g = ag * lCol[1]; b = ab * lCol[2];
        } else {
          const boost = m === 2 ? 0.07 : 0.07;
          r = ar * lCol[0] + boost * lCol[0];
          g = ag * lCol[1] + boost * lCol[1];
          b = ab * lCol[2] + boost * lCol[2];
        }

        // Sunset / Night + 360° Backlight crisp 2px silhouette rim
        if (nearSil[i]) {
          const nx = normal[i * 3], ny = normal[i * 3 + 1];
          const rimCol = p.rim ? p.rim : [lCol[0] * 1.15, lCol[1] * 1.12, lCol[2] * 1.06];
          const baseRim = p.rim && (nx * ex + ny * ey > 0.14 && shadeArr[i] > 0.20) ? p.rimStr : 0.0;
          // Backlight rim catches silhouette edge facing the light's XY projection (or full halo when directly behind)
          const lxyLen = Math.hypot(lDyn[0], lDyn[1]);
          const facingEdge = lxyLen > 0.12 ? (nx * (lDyn[0] / lxyLen) + ny * (lDyn[1] / lxyLen) > -0.10) : true;
          const dynBackRim = backRimAmt > 0.01 && facingEdge ? backRimAmt * 0.44 : 0.0;
          const totalRim = Math.max(baseRim, dynBackRim);
          if (totalRim > 0.005) {
            r += totalRim * rimCol[0] * (0.38 + 0.62 * ar);
            g += totalRim * rimCol[1] * (0.38 + 0.62 * ag);
            b += totalRim * rimCol[2] * (0.38 + 0.62 * ab);
          }
        }

        // Charizard tail flame warm cel-stepped bounce
        if (flame && p.flameStr > 0) {
          const dx = flame[0] - x, dy = -(flame[1] - y), dz = 10.0;
          const dist = Math.hypot(dx, dy);
          if (dist < 34.0) {
            const att = Math.pow(clamp01(1.0 - dist / 34.0), 1.45);
            const inv = 1.0 / Math.hypot(dx, dy, dz);
            const ndlf = Math.max(0, normal[i * 3] * dx * inv + normal[i * 3 + 1] * dy * inv + normal[i * 3 + 2] * dz * inv);
            const fSig = ndlf * att;
            let fStep = 0;
            if (fSig >= 0.30) fStep = 1.0;
            else if (fSig >= 0.11) fStep = 0.45;
            if (fStep > 0) {
              const k = fStep * p.flameStr;
              r += k * 1.00 * (0.35 + 0.65 * ar);
              g += k * 0.52 * (0.35 + 0.65 * ag);
              b += k * 0.14 * (0.35 + 0.65 * ab);
            }
          }
        }
      }

      out[i * 4] = Math.round(clamp01(r) * 255);
      out[i * 4 + 1] = Math.round(clamp01(g) * 255);
      out[i * 4 + 2] = Math.round(clamp01(b) * 255);
      out[i * 4 + 3] = 255;
    }
  }

  return { out, ms: performance.now() - t0, lEff: [ex, ey, ez], cleaned };
}

const vanillaCanvas = document.getElementById("vanillaCanvas");
const liveCanvas = document.getElementById("liveCanvas");
const gizmoCanvas = document.getElementById("lightGizmo");
const stageWrap = document.getElementById("stageWrap");

function drawGizmo(lDyn) {
  const rect = stageWrap.getBoundingClientRect();
  gizmoCanvas.width = rect.width;
  gizmoCanvas.height = rect.height;
  const ctx = gizmoCanvas.getContext("2d");
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!state.gizmo || state.layer !== "cel") return;

  const cx = rect.width * 0.5;
  const cy = rect.height * 0.5;
  const rad = Math.min(rect.width, rect.height) * 0.40;
  const lx = cx + lDyn[0] * rad;
  const ly = cy - lDyn[1] * rad;
  const isBehind = lDyn[2] < 0;

  // 3D equatorial orbit ring around the Pokémon
  ctx.strokeStyle = "rgba(158, 197, 255, 0.16)";
  ctx.lineWidth = 1.2;
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  ctx.ellipse(cx, cy, rad, rad * 0.28, 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);

  // Subtle ray line
  ctx.strokeStyle = isBehind ? "rgba(160, 190, 255, 0.22)" : "rgba(255, 224, 150, 0.28)";
  ctx.lineWidth = 1.5;
  ctx.setLineDash(isBehind ? [3, 6] : [4, 4]);
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(lx, ly);
  ctx.stroke();
  ctx.setLineDash([]);

  // Light orb (scales slightly with depth Z: larger in front, smaller + dashed behind)
  const orbR = isBehind ? 12 : 18 + lDyn[2] * 4;
  const g = ctx.createRadialGradient(lx, ly, 2, lx, ly, orbR);
  const alpha = isBehind ? 0.55 : 0.95;
  if (state.preset === "night") {
    g.addColorStop(0, `rgba(200, 225, 255, ${alpha})`);
    g.addColorStop(1, "rgba(120, 170, 255, 0)");
  } else if (state.preset === "sunset") {
    g.addColorStop(0, `rgba(255, 190, 110, ${alpha})`);
    g.addColorStop(1, "rgba(255, 130, 60, 0)");
  } else {
    g.addColorStop(0, `rgba(255, 250, 230, ${alpha})`);
    g.addColorStop(1, "rgba(255, 235, 180, 0)");
  }
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(lx, ly, orbR, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = isBehind ? "rgba(180, 210, 255, 0.85)" : "rgba(255,255,255,0.85)";
  ctx.lineWidth = 1.4;
  if (isBehind) ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.arc(lx, ly, isBehind ? 5 : 6.5, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);

  // Depth label next to orb
  ctx.font = "600 10px Inter, system-ui, sans-serif";
  ctx.fillStyle = isBehind ? "#9ec5ff" : "#ffe7a8";
  ctx.fillText(isBehind ? "BACK (Backlight)" : "FRONT", lx + 11, ly + 4);
}

function update() {
  const sp = SPRITES[state.key];
  const { w, h } = sp;

  vanillaCanvas.width = w;
  vanillaCanvas.height = h;
  vanillaCanvas.style.width = `${w * state.zoom}px`;
  vanillaCanvas.style.height = `${h * state.zoom}px`;
  const vCtx = vanillaCanvas.getContext("2d");
  vCtx.putImageData(new ImageData(new Uint8ClampedArray(sp.vanillaU8), w, h), 0, 0);
  document.getElementById("vanillaBox").style.display = state.compare ? "flex" : "none";

  const { out, ms, lEff, cleaned } = renderSprite(sp);
  liveCanvas.width = w;
  liveCanvas.height = h;
  liveCanvas.style.width = `${w * state.zoom}px`;
  liveCanvas.style.height = `${h * state.zoom}px`;
  const lCtx = liveCanvas.getContext("2d");
  lCtx.putImageData(new ImageData(out, w, h), 0, 0);

  const lDyn = azElToVec(state.az, state.el);
  drawGizmo(lDyn);

  document.getElementById("perfBadge").textContent = `Real-Time • ${ms.toFixed(2)} ms/frame`;
  document.getElementById("liveLabel").textContent =
    state.layer === "cel" ? `V4 Live (${PRESETS[state.preset].name})` : `Layer: ${state.layer.toUpperCase()}`;
  document.getElementById("vecReadout").textContent =
    `L_eff = (${lEff[0].toFixed(2)}, ${lEff[1].toFixed(2)}, ${lEff[2].toFixed(2)})`;

  document.getElementById("azVal").textContent = `${state.az >= 0 ? "+" : ""}${state.az}°`;
  document.getElementById("elVal").textContent = `${state.el >= 0 ? "+" : ""}${state.el}°`;
  document.getElementById("wMatchVal").textContent = state.wMatch.toFixed(2);
  document.getElementById("brightVal").textContent = `${state.bright.toFixed(2)}×`;
  document.getElementById("aoVal").textContent = state.aoWeight.toFixed(2);
  document.getElementById("zoomVal").textContent = `${state.zoom}×`;

  document.getElementById("telemetryBox").innerHTML =
    `Sprite: ${sp.label} (${w}×${h}px)<br>` +
    `L_cal : (${sp.l_cal[0].toFixed(2)}, ${sp.l_cal[1].toFixed(2)}, ${sp.l_cal[2].toFixed(2)})<br>` +
    `L_dyn : (${lDyn[0].toFixed(2)}, ${lDyn[1].toFixed(2)}, ${lDyn[2].toFixed(2)})<br>` +
    `L_eff : (${lEff[0].toFixed(2)}, ${lEff[1].toFixed(2)}, ${lEff[2].toFixed(2)})<br>` +
    `Auto-Refine: ${cleaned} px`;
}

// Grouped Pokémon catalog (species -> { species, display_name, monsno, views: { front, back } })
const POKEMON_CATALOG = [];
const POKEMON_BY_SPECIES = {};
for (const item of RAW_DATA) {
  let entry = POKEMON_BY_SPECIES[item.species];
  if (!entry) {
    entry = {
      species: item.species,
      display_name: item.display_name,
      monsno: item.monsno,
      views: {},
    };
    POKEMON_BY_SPECIES[item.species] = entry;
    POKEMON_CATALOG.push(entry);
  }
  entry.views[item.view] = item.key;
}

const speciesSelect = document.getElementById("speciesSelect");
for (const pk of POKEMON_CATALOG) {
  const opt = document.createElement("option");
  opt.value = pk.species;
  opt.textContent = `#${String(pk.monsno).padStart(3, "0")} ${pk.display_name}`;
  speciesSelect.appendChild(opt);
}

function selectPokemon(species, view) {
  const pk = POKEMON_BY_SPECIES[species] || POKEMON_CATALOG[0];
  const v = (view && pk.views[view]) ? view : (pk.views.front ? "front" : "back");
  state.key = pk.views[v];
  speciesSelect.value = pk.species;
  document.querySelectorAll("#viewToggle button").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === v);
    b.disabled = !pk.views[b.dataset.view];
  });
  update();
}

speciesSelect.onchange = () => {
  const curView = SPRITES[state.key].view || "front";
  selectPokemon(speciesSelect.value, curView);
};
document.getElementById("prevSpeciesBtn").onclick = () => {
  const cur = SPRITES[state.key];
  const idx = POKEMON_CATALOG.findIndex((p) => p.species === cur.species);
  const next = POKEMON_CATALOG[(idx - 1 + POKEMON_CATALOG.length) % POKEMON_CATALOG.length];
  selectPokemon(next.species, cur.view);
};
document.getElementById("nextSpeciesBtn").onclick = () => {
  const cur = SPRITES[state.key];
  const idx = POKEMON_CATALOG.findIndex((p) => p.species === cur.species);
  const next = POKEMON_CATALOG[(idx + 1) % POKEMON_CATALOG.length];
  selectPokemon(next.species, cur.view);
};
document.querySelectorAll("#viewToggle button").forEach((b) => {
  b.onclick = () => selectPokemon(SPRITES[state.key].species, b.dataset.view);
});

// Client-side on-demand 2x4 Studio Sheet PNG exporter (4x nearest-neighbor)
function exportStudioSheetPng() {
  const sp = SPRITES[state.key];
  const prevState = {
    layer: state.layer, preset: state.preset, az: state.az, el: state.el,
    wMatch: state.wMatch, bright: state.bright, aoWeight: state.aoWeight,
  };
  const scale = 4;
  const cellW = Math.max(sp.w * scale + 36, 260);
  const cellH = Math.max(sp.h * scale + 46, 260);
  const pad = 16;
  const headerH = 54;
  const W = pad * 5 + cellW * 4;
  const H = headerH + pad * 3 + cellH * 2;

  const sheet = document.createElement("canvas");
  sheet.width = W;
  sheet.height = H;
  const ctx = sheet.getContext("2d");
  ctx.fillStyle = "#14171f";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#e6ebf5";
  ctx.font = "bold 16px system-ui, sans-serif";
  ctx.fillText(`${sp.display_name.toUpperCase()} (#${String(sp.monsno).padStart(3, "0")}) — ${sp.view.toUpperCase()} VIEW | V4 Studio Sheet`, pad, 28);
  ctx.fillStyle = "#8c96ab";
  ctx.font = "12px system-ui, sans-serif";
  ctx.fillText("Row 1: Vanilla BW • 2D Sub-Parts • Normal Map • AO Map   |   Row 2: Matched • Day • Sunset • Night", pad, 46);

  const tiles = [
    { title: "1. Vanilla BW Sprite", mode: "vanilla" },
    { title: "2. 2D Sub-Parts", mode: "layer", layer: "subparts" },
    { title: "3. Normal Map (Final)", mode: "layer", layer: "normal" },
    { title: "4. AO Map (Final)", mode: "layer", layer: "ao" },
    { title: "5. Final Matched", mode: "preset", preset: "matched" },
    { title: "6. Final Day (w=0.45)", mode: "preset", preset: "day" },
    { title: "7. Final Sunset (w=0.45)", mode: "preset", preset: "sunset" },
    { title: "8. Final Night (w=0.45)", mode: "preset", preset: "night" },
  ];

  const tmp = document.createElement("canvas");
  tmp.width = sp.w;
  tmp.height = sp.h;
  const tctx = tmp.getContext("2d");

  tiles.forEach((t, idx) => {
    const col = idx % 4;
    const row = Math.floor(idx / 4);
    const x0 = pad + col * (cellW + pad);
    const y0 = headerH + pad + row * (cellH + pad);
    ctx.fillStyle = "#1c212c";
    ctx.strokeStyle = "#2c3344";
    ctx.lineWidth = 1;
    ctx.fillRect(x0, y0, cellW, cellH);
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, cellW - 1, cellH - 1);
    ctx.fillStyle = "#b7c2d6";
    ctx.font = "600 12px system-ui, sans-serif";
    ctx.fillText(t.title, x0 + 10, y0 + 20);

    let rgba;
    if (t.mode === "vanilla") {
      rgba = new Uint8ClampedArray(sp.vanillaU8);
    } else if (t.mode === "layer") {
      state.layer = t.layer;
      rgba = renderSprite(sp).out;
    } else {
      const p = PRESETS[t.preset];
      state.layer = "cel";
      state.preset = t.preset;
      state.az = p.az; state.el = p.el; state.wMatch = p.wMatch;
      state.bright = p.bright; state.aoWeight = p.aoWeight;
      rgba = renderSprite(sp).out;
    }
    tctx.putImageData(new ImageData(rgba, sp.w, sp.h), 0, 0);
    ctx.imageSmoothingEnabled = false;
    const dw = sp.w * scale;
    const dh = sp.h * scale;
    const dx = x0 + Math.floor((cellW - dw) / 2);
    const dy = y0 + 28 + Math.floor((cellH - 34 - dh) / 2);
    ctx.drawImage(tmp, 0, 0, sp.w, sp.h, dx, dy, dw, dh);
  });

  Object.assign(state, prevState);
  update();

  const a = document.createElement("a");
  a.download = `${sp.species}_${sp.view}_v4_hybrid_sheet.png`;
  a.href = sheet.toDataURL("image/png");
  a.click();
}
document.getElementById("exportSheetBtn").onclick = exportStudioSheetPng;

// Stable automation hook for agents (no DOM guesswork needed)
window.SPRITE_APP = {
  catalog: POKEMON_CATALOG,
  select: selectPokemon,
  exportSheetPng: exportStudioSheetPng,
  getState: () => ({ ...state, species: SPRITES[state.key].species, view: SPRITES[state.key].view }),
};

// Layer buttons
document.querySelectorAll("#layerBtns button[data-layer]").forEach((b) => {
  b.onclick = () => {
    state.layer = b.dataset.layer;
    document.querySelectorAll("#layerBtns button[data-layer]").forEach((el) => el.classList.remove("active"));
    b.classList.add("active");
    update();
  };
});

// Preset buttons
document.querySelectorAll("#presetBtns button").forEach((b) => {
  b.onclick = () => {
    state.preset = b.dataset.preset;
    const p = PRESETS[state.preset];
    state.az = p.az;
    state.el = p.el;
    state.wMatch = p.wMatch;
    if (p.bright !== undefined) state.bright = p.bright;
    if (p.aoWeight !== undefined) state.aoWeight = p.aoWeight;
    document.getElementById("azSlider").value = state.az;
    document.getElementById("elSlider").value = state.el;
    document.getElementById("wMatchSlider").value = state.wMatch;
    document.getElementById("brightSlider").value = state.bright;
    document.getElementById("aoSlider").value = state.aoWeight;
    document.querySelectorAll("#presetBtns button").forEach((el) => el.classList.remove("active"));
    b.classList.add("active");
    update();
  };
});

// Sliders & toggles
const bindRange = (id, key, parseFn) => {
  document.getElementById(id).addEventListener("input", (e) => {
    state[key] = parseFn(e.target.value);
    update();
  });
};
bindRange("azSlider", "az", Number);
bindRange("elSlider", "el", Number);
bindRange("wMatchSlider", "wMatch", parseFloat);
bindRange("brightSlider", "bright", parseFloat);
bindRange("aoSlider", "aoWeight", parseFloat);
bindRange("zoomSlider", "zoom", Number);

document.getElementById("compareToggle").onchange = (e) => { state.compare = e.target.checked; update(); };
document.getElementById("gizmoToggle").onchange = (e) => {
  state.gizmo = e.target.checked;
  if (!state.gizmo) { dragging = false; }
  stageWrap.style.cursor = state.gizmo ? "grab" : "default";
  update();
};

// Direct 360° drag on canvas (horizontal = full -180..+180 orbit, vertical = -80..+80 elevation)
let dragging = false;
let dragStartX = 0, dragStartY = 0, dragStartAz = 0, dragStartEl = 0;
let autoOrbit = false;
let orbitRaf = null;
let lastOrbitTs = 0;

function stopOrbit() {
  autoOrbit = false;
  if (orbitRaf) { cancelAnimationFrame(orbitRaf); orbitRaf = null; }
  const btn = document.getElementById("orbitBtn");
  btn.textContent = "▶ Auto-Orbit 360°";
  btn.classList.remove("active");
}

function orbitStep(ts) {
  if (!autoOrbit) return;
  if (!lastOrbitTs) lastOrbitTs = ts;
  const dt = Math.min(0.1, (ts - lastOrbitTs) / 1000);
  lastOrbitTs = ts;
  let az = state.az + dt * 55; // 55 deg/sec smooth 360° orbit
  if (az > 180) az -= 360;
  state.az = Math.round(az);
  document.getElementById("azSlider").value = state.az;
  update();
  orbitRaf = requestAnimationFrame(orbitStep);
}

document.getElementById("orbitBtn").onclick = () => {
  if (autoOrbit) {
    stopOrbit();
  } else {
    if (state.preset === "matched" && state.wMatch > 0.95) {
      state.wMatch = 0.25;
      document.getElementById("wMatchSlider").value = 0.25;
    }
    autoOrbit = true;
    lastOrbitTs = 0;
    const btn = document.getElementById("orbitBtn");
    btn.textContent = "⏸ Stop Orbit";
    btn.classList.add("active");
    orbitRaf = requestAnimationFrame(orbitStep);
  }
};

document.getElementById("backLightBtn").onclick = () => {
  stopOrbit();
  state.az = -150;
  state.el = 22;
  if (state.wMatch > 0.45) {
    state.wMatch = 0.25;
    document.getElementById("wMatchSlider").value = 0.25;
  }
  document.getElementById("azSlider").value = state.az;
  document.getElementById("elSlider").value = state.el;
  update();
};

stageWrap.addEventListener("pointerdown", (e) => {
  if (!state.gizmo) return;
  stopOrbit();
  dragging = true;
  dragStartX = e.clientX;
  dragStartY = e.clientY;
  dragStartAz = state.az;
  dragStartEl = state.el;
  stageWrap.setPointerCapture(e.pointerId);
});
stageWrap.addEventListener("pointermove", (e) => {
  if (!dragging) return;
  const rect = stageWrap.getBoundingClientRect();
  const dx = (e.clientX - dragStartX) / Math.max(180, rect.width * 0.55);
  const dy = (e.clientY - dragStartY) / Math.max(180, rect.height * 0.55);
  let az = dragStartAz + dx * 180;
  while (az > 180) az -= 360;
  while (az < -180) az += 360;
  state.az = Math.round(az);
  state.el = Math.round(Math.max(-80, Math.min(80, dragStartEl - dy * 80)));
  if (state.preset === "matched" && state.wMatch > 0.95) {
    state.wMatch = 0.35;
    document.getElementById("wMatchSlider").value = 0.35;
  }
  document.getElementById("azSlider").value = state.az;
  document.getElementById("elSlider").value = state.el;
  update();
});
stageWrap.addEventListener("pointerup", () => { dragging = false; });
window.addEventListener("resize", update);

selectPokemon(POKEMON_CATALOG[0].species, "front");
</script>
</body>
</html>
"""


def main() -> None:
    packed = [pack_sprite_data(sp, vw, lbl, dname, dex) for sp, vw, lbl, dname, dex in SPECIES_VIEWS]
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace("__SPRITE_DATA_JSON__", json.dumps(packed, separators=(",", ":")))
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
