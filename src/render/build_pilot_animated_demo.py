#!/usr/bin/env python3
"""
Build the lightweight, strictly indexable 3-Pokémon animated pilot viewer:
  - demo/pilot_animated.html (~18 KB, ZERO base64 inside HTML, section index at top)
  - demo/pilot_data.js       (window.PILOT_DATA for liepard, golurk, emboar front+back)

Works directly from file:// in any modern browser without a local HTTP server.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = ROOT / "demo"
CONFIGS_DIR = ROOT / "configs"
OUT_HTML = DEMO_DIR / "pilot_animated.html"
OUT_DATA_JS = DEMO_DIR / "pilot_data.js"


def discover_v5_species() -> list[tuple[str, str, int]]:
    """Auto-discover all species with complete v5_atlas/ front+back outputs, sorted by monsno."""
    lighting_dir = ROOT / "out" / "lighting"
    found: list[tuple[int, str, str]] = []
    if not lighting_dir.is_dir():
        return []
    for sp_dir in sorted(lighting_dir.iterdir()):
        if not sp_dir.is_dir():
            continue
        v5_dir = sp_dir / "v5_atlas"
        ext_dir = ROOT / "out" / "extracted" / sp_dir.name
        if not (
            (v5_dir / "front_atlas_albedo_v5.png").is_file()
            and (v5_dir / "back_atlas_albedo_v5.png").is_file()
            and (ext_dir / "front_mcss_anim.json").is_file()
            and (ext_dir / "back_mcss_anim.json").is_file()
        ):
            continue
        cfg_p = CONFIGS_DIR / f"{sp_dir.name}.json"
        if cfg_p.is_file():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            monsno = int(cfg.get("monsno", 9999))
            dname = str(cfg.get("display_name", sp_dir.name.title()))
        else:
            monsno = 9999
            dname = sp_dir.name.title()
        found.append((monsno, sp_dir.name, dname))
    found.sort(key=lambda t: (t[0], t[1]))
    return [(sp, dname, monsno) for monsno, sp, dname in found]


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def pack_entry(species: str, display_name: str, monsno: int, view: str) -> dict[str, Any]:
    ext_dir = ROOT / "out" / "extracted" / species
    l1_dir = ROOT / "out" / "lighting" / species
    v3_dir = l1_dir / "v3"
    v5_dir = l1_dir / "v5_atlas"

    vanilla = np.array(Image.open(ext_dir / f"{view}_atlas.png").convert("RGBA"), dtype=np.uint8)
    albedo = np.array(Image.open(v5_dir / f"{view}_atlas_albedo_v5.png").convert("RGBA"), dtype=np.uint8)
    normal = np.load(v5_dir / f"{view}_atlas_normal_v5.npy").astype(np.float32)
    ao = np.load(v5_dir / f"{view}_atlas_ao_v5.npy").astype(np.float32)
    mat = np.load(v5_dir / f"{view}_atlas_mat_v5.npy").astype(np.uint8)
    em_p = v5_dir / f"{view}_atlas_emissive_v5.png"
    emissive = (
        np.array(Image.open(em_p).convert("RGBA"), dtype=np.uint8)
        if em_p.is_file()
        else np.zeros_like(vanilla)
    )
    em_rep_p = v5_dir / f"{view}_emissive_report.json"
    em_report = json.loads(em_rep_p.read_text(encoding="utf-8")) if em_rep_p.is_file() else {
        "emissive_bright_px": 0, "emissive_soft_px": 0, "bloom_radius": 0, "bloom_strength": 0.0, "zones": []
    }
    cal = json.loads((v3_dir / f"{view}_calibration_v3.json").read_text(encoding="utf-8"))
    report = json.loads((v5_dir / f"{view}_atlas_report.json").read_text(encoding="utf-8"))
    mcss_anim = json.loads((ext_dir / f"{view}_mcss_anim.json").read_text(encoding="utf-8"))

    norm_u8 = np.clip(np.round((normal * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    ao_u8 = np.clip(np.round(ao * 255.0), 0, 255).astype(np.uint8)

    # Emissive presence flag
    has_em = bool(em_report.get("emissive_bright_px", 0) > 0 or em_report.get("emissive_soft_px", 0) > 0)

    return {
        "key": f"{species}_{view}",
        "species": species,
        "display_name": display_name,
        "monsno": monsno,
        "view": view,
        "atlas_w": int(vanilla.shape[1]),
        "atlas_h": int(vanilla.shape[0]),
        "l_cal": [round(float(x), 4) for x in cal["L_cal"]],
        "has_emissive": has_em,
        "bloom_radius": int(em_report.get("bloom_radius", 0)),
        "bloom_strength": float(em_report.get("bloom_strength", 0.0)),
        "vanilla": _b64(vanilla),
        "albedo": _b64(albedo),
        "normal": _b64(norm_u8),
        "ao": _b64(ao_u8),
        "mat": _b64(mat),
        "emissive": _b64(emissive),
        "ncec": mcss_anim["ncec"],
        "nanr": mcss_anim["nanr"],
        "nmcr": mcss_anim["nmcr"],
        "nmar": mcss_anim["nmar"],
        "audit": report,
        "emissive_report": em_report,
    }


HTML_SOURCE = r"""<!DOCTYPE html>
<!-- SECTION INDEX (keep stable for fast line-targeted reads):
  [01] STYLES
  [02] DOM_LAYOUT
  [03] PRESETS_AND_STATE
  [04] MCSS_ANIMATION_ENGINE
  [05] CEL_RELIGHT_SHADER
  [06] UI_AND_AUTOMATION_API
-->
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MasterUnima Pilot — Animated MCSS V5 Viewer (Liepard / Golurk / Emboar / Zekrom)</title>
<!-- [01] STYLES -->
<style>
  :root {
    --bg: #12161e; --panel: #1a202c; --border: #2a3345;
    --text: #e6ecf7; --muted: #8b96ad; --accent: #5ea1ff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, system-ui, sans-serif; background: var(--bg); color: var(--text); min-height: 100vh; display: flex; flex-direction: column; }
  header { padding: 12px 18px; border-bottom: 1px solid var(--border); background: #161b25; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  header h1 { margin: 0; font-size: 15px; font-weight: 600; }
  header .sub { font-size: 11px; color: var(--muted); }
  .badge { font-size: 11px; padding: 3px 9px; border-radius: 999px; background: #222b3b; border: 1px solid var(--border); color: #9ec5ff; }
  main { display: grid; grid-template-columns: 1fr 330px; gap: 14px; padding: 14px 18px; flex: 1; max-width: 1440px; width: 100%; margin: 0 auto; }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .stage-card, .controls { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; display: flex; flex-direction: column; gap: 12px; }
  .toolbar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .btn-group { display: flex; flex-wrap: wrap; gap: 5px; }
  button { background: #232b3b; color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 5px 10px; font-size: 12px; cursor: pointer; }
  button:hover { background: #2d374b; }
  button.active { background: #24406b; border-color: var(--accent); color: #fff; }
  .canvas-wrap { position: relative; background: #0c1017; border: 1px solid var(--border); border-radius: 10px; flex: 1; min-height: 440px; display: flex; align-items: center; justify-content: center; overflow: hidden; cursor: grab; user-select: none; touch-action: none; }
  .canvas-wrap:active { cursor: grabbing; }
  #bgCanvas { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 0; }
  .split { position: relative; z-index: 1; display: flex; align-items: center; justify-content: center; gap: 28px; flex-wrap: wrap; }
  .box { display: flex; flex-direction: column; align-items: center; gap: 6px; }
  .box span { font-size: 11px; color: #c5d0e6; text-shadow: 0 1px 4px rgba(0,0,0,0.75); text-transform: uppercase; letter-spacing: 0.6px; }
  .live-stack { position: relative; display: inline-block; line-height: 0; }
  canvas.pixel { image-rendering: pixelated; image-rendering: crisp-edges; }
  canvas.bloom-overlay { position: absolute; inset: 0; pointer-events: none; mix-blend-mode: screen; image-rendering: auto; }
  #lightGizmo { position: absolute; inset: 0; pointer-events: none; z-index: 2; }
  .hint { font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .sec-title { font-size: 10px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 5px; }
  .slider-row { display: flex; flex-direction: column; gap: 3px; margin-bottom: 7px; }
  .slider-head { display: flex; justify-content: space-between; font-size: 11px; }
  .slider-head .val { color: #9ec5ff; font-variant-numeric: tabular-nums; }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .telemetry { background: #121720; border: 1px solid var(--border); border-radius: 8px; padding: 9px; font-family: ui-monospace, Menlo, monospace; font-size: 11px; color: #b7c2d6; line-height: 1.5; }
</style>
</head>
<body>
<!-- [02] DOM_LAYOUT -->
<header>
  <div>
    <h1>MasterUnima — Animated MCSS V5 Viewer</h1>
    <div class="sub">Auto-discovered V5 Species — 3D Battle Backdrops + Luminance-Aware Cel Shader + True-Color Bloom</div>
  </div>
  <div class="badge" id="perfBadge">Ready • 0.0 ms</div>
</header>

<main>
  <section class="stage-card">
    <div class="toolbar">
      <div class="btn-group" id="speciesBtns"></div>
      <div class="btn-group" id="viewBtns">
        <button data-view="front" class="active">Front</button>
        <button data-view="back">Back</button>
      </div>
      <div class="btn-group" id="modeBtns">
        <button data-mode="sprite" class="active">Animated Sprite</button>
        <button data-mode="static">Static Sprite (F0)</button>
      </div>
    </div>

    <div class="toolbar">
      <div class="btn-group" id="layerBtns">
        <button data-layer="cel" class="active">Final Cel</button>
        <button data-layer="normal">Normal V5</button>
        <button data-layer="ao">AO V5</button>
        <button data-layer="mat">Material</button>
        <button data-layer="albedo">De-Shaded</button>
        <button data-layer="emissive">Emissive</button>
      </div>
      <div class="btn-group" id="blinkBtns">
        <button data-blink="auto" class="active">Auto-Blink</button>
        <button data-blink="open">Eye Open</button>
        <button data-blink="closed">Eye Closed</button>
      </div>
      <div class="btn-group">
        <button id="bloomToggleBtn" class="active">✨ Bloom: ON</button>
      </div>
    </div>

    <div class="toolbar">
      <div class="btn-group" id="bgBtns">
        <button data-bg="dark">Dark Studio</button>
        <button data-bg="outdoor_day">Outdoor Day</button>
        <button data-bg="outdoor_night">Outdoor Night</button>
        <button data-bg="indoor" class="active">Indoor Lab</button>
      </div>
    </div>

    <div class="canvas-wrap" id="stageWrap">
      <canvas id="bgCanvas"></canvas>
      <div class="split">
        <div class="box" id="vanillaBox">
          <span>Vanilla BW</span>
          <canvas id="vanillaCanvas" class="pixel"></canvas>
        </div>
        <div class="box">
          <span id="liveLabel">V5 Animated Cel</span>
          <div class="live-stack">
            <canvas id="liveCanvas" class="pixel"></canvas>
            <canvas id="bloomCanvas" class="bloom-overlay"></canvas>
          </div>
        </div>
      </div>
      <canvas id="lightGizmo"></canvas>
    </div>

    <div class="hint">
      <span>Drag on canvas to orbit 3D light 360° • Cell rotations also rotate sampled normals (Nx, Ny)</span>
      <span id="vecReadout">L_eff = (0.00, 0.00, 1.00)</span>
    </div>
  </section>

  <aside class="controls">
    <div>
      <div class="sec-title">MCSS Animation Playback (60 FPS)</div>
      <div class="btn-group" style="margin-bottom:6px;">
        <button id="playBtn" class="active">⏸ Pause</button>
        <button data-speed="0.25">0.25×</button>
        <button data-speed="0.5">0.5×</button>
        <button data-speed="1" class="active">1×</button>
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>Timeline Frame</span><span class="val" id="frameVal">0 / 0</span></div>
        <input id="frameSlider" type="range" min="0" max="500" step="1" value="0" />
      </div>
      <div class="sec-title" style="margin-top:6px;">Multi-Cell Override (NMAR / NMCR)</div>
      <div class="btn-group" id="mcBtns"></div>
    </div>

    <div>
      <div class="sec-title">Time-of-Day Presets</div>
      <div class="btn-group" id="presetBtns">
        <button data-preset="fixed">Fixed</button>
        <button data-preset="day" class="active">Day</button>
        <button data-preset="sunset">Sunset</button>
        <button data-preset="night">Night</button>
        <button data-preset="matched">Matched</button>
      </div>
    </div>

    <div>
      <div class="sec-title">Directional Key-Light (Normal-Map)</div>
      <div class="btn-group" style="margin-bottom:6px;">
        <button id="dirLightBtn" class="active">💡 Dir Light: ON</button>
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>Dir Light Intensity</span><span class="val" id="dirLightVal">0.14</span></div>
        <input id="dirLightSlider" type="range" min="0" max="1.5" step="0.02" value="0.14" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>Bloom Intensity</span><span class="val" id="bloomVal">0.40×</span></div>
        <input id="bloomSlider" type="range" min="0" max="2.0" step="0.05" value="0.40" />
      </div>
    </div>

    <div>
      <div class="sec-title">3D Light Orbit</div>
      <div class="btn-group" style="margin-bottom:6px;">
        <button id="orbitBtn">▶ Auto-Orbit</button>
        <button id="backLightBtn">🌑 Backlight</button>
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>Azimuth</span><span class="val" id="azVal">+48°</span></div>
        <input id="azSlider" type="range" min="-180" max="180" step="1" value="48" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>Elevation</span><span class="val" id="elVal">+35°</span></div>
        <input id="elSlider" type="range" min="-80" max="80" step="1" value="35" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>w_match</span><span class="val" id="wMatchVal">0.25</span></div>
        <input id="wMatchSlider" type="range" min="0" max="1" step="0.05" value="0.25" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>Zoom</span><span class="val" id="zoomVal">4×</span></div>
        <input id="zoomSlider" type="range" min="2" max="7" step="1" value="4" />
      </div>
    </div>

    <div class="telemetry" id="telemetryBox"></div>
  </aside>
</main>

<script src="pilot_data.js"></script>
<script>
// [03] PRESETS_AND_STATE
function b64ToU8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

const MAT_COLORS = [
  [0, 0, 0], [70, 170, 95], [230, 185, 65], [235, 235, 245],
  [70, 185, 245], [255, 85, 30], [35, 30, 45],
];

const ENTRIES = {};
for (const item of window.PILOT_DATA) {
  const nU8 = b64ToU8(item.normal);
  const aoU8 = b64ToU8(item.ao);
  const nPx = item.atlas_w * item.atlas_h;
  const normal = new Float32Array(nPx * 3);
  for (let i = 0; i < nPx * 3; i++) normal[i] = (nU8[i] / 255.0) * 2.0 - 1.0;
  const ao = new Float32Array(nPx);
  for (let i = 0; i < nPx; i++) ao[i] = aoU8[i] / 255.0;
  ENTRIES[item.key] = {
    ...item,
    vanillaU8: b64ToU8(item.vanilla),
    albedoU8: b64ToU8(item.albedo),
    normalU8: nU8, aoU8: aoU8,
    normal, ao,
    mat: b64ToU8(item.mat),
    emissiveU8: b64ToU8(item.emissive),
  };
}

const PRESETS = {
  fixed:   { name: "Fixed",   az: 0,   el: 55, wMatch: 0.35, bright: 1.10, aoWeight: 0.56, bloomMult: 0.35, light: [1.02, 1.02, 1.00], shadow: [0.74, 0.72, 0.80], deep: [0.56, 0.54, 0.66], rim: null, rimStr: 0.0 },
  day:     { name: "Day",     az: 48,  el: 35, wMatch: 0.25, bright: 1.00, aoWeight: 0.52, bloomMult: 0.25, light: [1.00, 0.99, 0.96], shadow: [0.72, 0.70, 0.78], deep: [0.54, 0.52, 0.64], rim: null, rimStr: 0.0 },
  sunset:  { name: "Sunset",  az: 50,  el: 14, wMatch: 0.25, bright: 1.00, aoWeight: 0.52, bloomMult: 0.70, light: [0.98, 0.82, 0.66], shadow: [0.48, 0.42, 0.64], deep: [0.34, 0.29, 0.50], rim: [1.05, 0.72, 0.42], rimStr: 0.22 },
  night:   { name: "Night",   az: -38, el: 44, wMatch: 0.25, bright: 1.00, aoWeight: 0.52, bloomMult: 1.00, light: [0.76, 0.82, 0.94], shadow: [0.40, 0.44, 0.64], deep: [0.28, 0.31, 0.48], rim: [0.78, 0.88, 1.05], rimStr: 0.20 },
  matched: { name: "Matched", az: 0,   el: 30, wMatch: 1.00, bright: 1.00, aoWeight: 0.52, bloomMult: 0.25, light: [1.00, 1.00, 0.99], shadow: [0.72, 0.70, 0.78], deep: [0.54, 0.52, 0.64], rim: null, rimStr: 0.0 },
};

const state = {
  species: ENTRIES["zekrom_front"] ? "zekrom" : window.PILOT_DATA[0].species,
  view: "front", mode: "sprite", layer: "cel",
  preset: "day", blink: "auto", mcOverride: -1,
  bloom: true, bloomScale: 0.40, bg: "indoor",
  dirLight: true, dirLightStr: 0.14,
  playing: true, speed: 1.0, frame: 0.0,
  az: 48, el: 35, wMatch: 0.25, bright: 1.0, aoWeight: 0.52, zoom: 4,
  orbit: false,
};

const currentEntry = () => ENTRIES[`${state.species}_${state.view}`];
const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const smoothstep = (e0, e1, x) => { const t = clamp01((x - e0) / (e1 - e0)); return t * t * (3 - 2 * t); };
function azElToVec(azDeg, elDeg) {
  const az = azDeg * Math.PI / 180, el = elDeg * Math.PI / 180, ce = Math.cos(el);
  const lx = Math.sin(az) * ce, ly = Math.sin(el), lz = Math.cos(az) * ce;
  const inv = 1 / (Math.hypot(lx, ly, lz) || 1);
  return [lx * inv, ly * inv, lz * inv];
}

// [04] MCSS_ANIMATION_ENGINE
function sampleNanr(anm, t) {
  const frames = anm.frames;
  if (!frames || frames.length === 0) return { cell: 0, rot: 0, sx: 1, sy: 1, px: 0, py: 0 };
  const total = anm.total_dur || 1;
  let ft = ((t % total) + total) % total;
  for (const fr of frames) {
    const d = fr.dur || 1;
    if (ft < d) return fr;
    ft -= d;
  }
  return frames[frames.length - 1];
}

function activeMcIndex(entry, t) {
  if (state.mcOverride >= 0 && state.mcOverride < entry.nmcr.length) return state.mcOverride;
  const seq = entry.nmar && entry.nmar[0];
  if (!seq || !seq.frames || !seq.frames.length) return 0;
  const total = seq.total_dur || 1;
  let ft = ((t % total) + total) % total;
  for (const fr of seq.frames) {
    if (ft < (fr.dur || 1)) return Math.min(fr.mc, entry.nmcr.length - 1);
    ft -= (fr.dur || 1);
  }
  return 0;
}

function isBlinking(t) {
  if (state.blink === "open") return false;
  if (state.blink === "closed") return true;
  // Natural DS-like blink: 6 frames closed every ~150 frames (2.5s @ 60fps)
  return (Math.floor(t) % 150) >= 144;
}

function assembleFrame(entry, t, forceMc = null) {
  const W = 128, H = 128, cx = 64, cy = 104;
  const nPx = W * H;
  const van = new Uint8ClampedArray(nPx * 4);
  const alb = new Uint8ClampedArray(nPx * 4);
  const em  = new Uint8ClampedArray(nPx * 4);
  const nrm = new Float32Array(nPx * 3);
  const ao  = new Float32Array(nPx);
  const mat = new Uint8Array(nPx);
  ao.fill(1.0);
  for (let i = 0; i < nPx; i++) nrm[i * 3 + 2] = 1.0;

  const aw = entry.atlas_w, ah = entry.atlas_h;
  const mcIdx = (forceMc !== null) ? Math.min(forceMc, entry.nmcr.length - 1) : activeMcIndex(entry, t);
  const nodes = entry.nmcr[mcIdx] || [];
  const blink = isBlinking(t);

  // NMCR nodes are front-to-back -> draw back-to-front
  for (let ni = nodes.length - 1; ni >= 0; ni--) {
    const nd = nodes[ni];
    const anm = entry.nanr[nd.anm_idx];
    if (!anm) continue;
    const fr = sampleNanr(anm, t);
    const rec = entry.ncec.cells[fr.cell];
    if (!rec) continue;
    const bx = cx + nd.x + fr.px, by = cy + nd.y + fr.py;
    const rot = fr.rot || 0, sx = fr.sx || 1, sy = fr.sy || 1;
    const cr = Math.cos(rot), sr = Math.sin(rot);
    const hasAff = Math.abs(rot) > 1e-5 || Math.abs(sx - 1) > 1e-4 || Math.abs(sy - 1) > 1e-4;

    const quads = [rec.body];
    if (rec.eye && rec.eye.w > 0 && rec.eye.h > 0) {
      quads.push({ ...rec.eye, t: blink ? (rec.eye.t + rec.eye.h) : rec.eye.t });
    }
    for (const q of quads) {
      const { w, h, s: s0, t: t0 } = q;
      if (w <= 0 || h <= 0) continue;
      const ox = q.x, oy = -q.y;
      if (!hasAff) {
        const dx0 = Math.round(bx + ox), dy0 = Math.round(by + oy);
        for (let py = 0; py < h; py++) {
          const ay = t0 + py, dy = dy0 + py;
          if (ay < 0 || ay >= ah || dy < 0 || dy >= H) continue;
          for (let px = 0; px < w; px++) {
            const ax = s0 + px, dx = dx0 + px;
            if (ax < 0 || ax >= aw || dx < 0 || dx >= W) continue;
            const si = ay * aw + ax;
            if (entry.vanillaU8[si * 4 + 3] === 0) continue;
            const di = dy * W + dx;
            van[di*4] = entry.vanillaU8[si*4]; van[di*4+1] = entry.vanillaU8[si*4+1]; van[di*4+2] = entry.vanillaU8[si*4+2]; van[di*4+3] = 255;
            alb[di*4] = entry.albedoU8[si*4];  alb[di*4+1] = entry.albedoU8[si*4+1];  alb[di*4+2] = entry.albedoU8[si*4+2];  alb[di*4+3] = 255;
            em[di*4]  = entry.emissiveU8[si*4]; em[di*4+1] = entry.emissiveU8[si*4+1]; em[di*4+2] = entry.emissiveU8[si*4+2]; em[di*4+3] = entry.emissiveU8[si*4+3];
            nrm[di*3] = entry.normal[si*3];    nrm[di*3+1] = entry.normal[si*3+1];    nrm[di*3+2] = entry.normal[si*3+2];
            ao[di] = entry.ao[si]; mat[di] = entry.mat[si];
          }
        }
      } else {
        const pts = [[ox,oy],[ox+w,oy],[ox,oy+h],[ox+w,oy+h]].map(([u,v]) => [u*sx*cr - v*sy*sr, u*sx*sr + v*sy*cr]);
        const x0 = Math.max(0, Math.floor(bx + Math.min(...pts.map(p => p[0]))) - 1);
        const x1 = Math.min(W, Math.ceil (bx + Math.max(...pts.map(p => p[0]))) + 1);
        const y0 = Math.max(0, Math.floor(by + Math.min(...pts.map(p => p[1]))) - 1);
        const y1 = Math.min(H, Math.ceil (by + Math.max(...pts.map(p => p[1]))) + 1);
        for (let dy = y0; dy < y1; dy++) {
          const ry = dy - by;
          for (let dx = x0; dx < x1; dx++) {
            const rx = dx - bx;
            const ui = Math.floor((rx * cr + ry * sr) / sx - ox + 0.5);
            const vi = Math.floor((-rx * sr + ry * cr) / sy - oy + 0.5);
            if (ui < 0 || ui >= w || vi < 0 || vi >= h) continue;
            const ax = s0 + ui, ay = t0 + vi;
            if (ax < 0 || ax >= aw || ay < 0 || ay >= ah) continue;
            const si = ay * aw + ax;
            if (entry.vanillaU8[si * 4 + 3] === 0) continue;
            const di = dy * W + dx;
            van[di*4] = entry.vanillaU8[si*4]; van[di*4+1] = entry.vanillaU8[si*4+1]; van[di*4+2] = entry.vanillaU8[si*4+2]; van[di*4+3] = 255;
            alb[di*4] = entry.albedoU8[si*4];  alb[di*4+1] = entry.albedoU8[si*4+1];  alb[di*4+2] = entry.albedoU8[si*4+2];  alb[di*4+3] = 255;
            em[di*4]  = entry.emissiveU8[si*4]; em[di*4+1] = entry.emissiveU8[si*4+1]; em[di*4+2] = entry.emissiveU8[si*4+2]; em[di*4+3] = entry.emissiveU8[si*4+3];
            // Rotate normal (Nx, Ny) with cell rotation (screen Y-down -> normal Y-up: invert angle)
            const nx = entry.normal[si*3], ny = entry.normal[si*3+1];
            nrm[di*3]   = nx * cr + ny * sr;
            nrm[di*3+1] = -nx * sr + ny * cr;
            nrm[di*3+2] = entry.normal[si*3+2];
            ao[di] = entry.ao[si]; mat[di] = entry.mat[si];
          }
        }
      }
    }
  }
  return { w: W, h: H, van, alb, em, nrm, ao, mat, mcIdx, blink };
}

// [05] CEL_RELIGHT_SHADER
const _kernelCache = {};
function getGaussKernel(radius, sigmaScale = 0.45) {
  const key = `${radius}_${sigmaScale}`;
  if (_kernelCache[key]) return _kernelCache[key];
  const sigma = Math.max(0.8, radius * sigmaScale);
  const k = new Float32Array(radius * 2 + 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    k[i + radius] = v; sum += v;
  }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  _kernelCache[key] = k;
  return k;
}

function blurSeparable(em, w, h, x0, y0, bw, bh, radius, sigmaScale) {
  const tmpR = new Float32Array(bw * bh), tmpG = new Float32Array(bw * bh), tmpB = new Float32Array(bw * bh);
  const outR = new Float32Array(bw * bh), outG = new Float32Array(bw * bh), outB = new Float32Array(bw * bh);
  const kern = getGaussKernel(radius, sigmaScale);

  for (let ly = 0; ly < bh; ly++) {
    const y = y0 + ly;
    for (let lx = 0; lx < bw; lx++) {
      const x = x0 + lx;
      let sr = 0, sg = 0, sb = 0;
      for (let d = -radius; d <= radius; d++) {
        const sx = x + d;
        if (sx < 0 || sx >= w) continue;
        const si = (y * w + sx) * 4;
        const ea = em[si + 3] / 255.0;
        if (ea === 0) continue;
        const kw = kern[d + radius] * ea;
        sr += (em[si] / 255.0) * kw;
        sg += (em[si + 1] / 255.0) * kw;
        sb += (em[si + 2] / 255.0) * kw;
      }
      const ti = ly * bw + lx;
      tmpR[ti] = sr; tmpG[ti] = sg; tmpB[ti] = sb;
    }
  }
  for (let ly = 0; ly < bh; ly++) {
    for (let lx = 0; lx < bw; lx++) {
      let br = 0, bg = 0, bb = 0;
      for (let d = -radius; d <= radius; d++) {
        const sy = ly + d;
        if (sy < 0 || sy >= bh) continue;
        const kw = kern[d + radius];
        const ti = sy * bw + lx;
        br += tmpR[ti] * kw; bg += tmpG[ti] * kw; bb += tmpB[ti] * kw;
      }
      const ti = ly * bw + lx;
      outR[ti] = br; outG[ti] = bg; outB[ti] = bb;
    }
  }
  return [outR, outG, outB];
}

function applyColoredBloom(out, bloomImg, em, nrm, w, h, radius, strength, todMult, mat = null) {
  const gain = strength * todMult;
  if (radius <= 0 || gain <= 0.005) return null;
  let minX = w, minY = h, maxX = -1, maxY = -1;
  let sumR = 0, sumG = 0, sumB = 0, sumW = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i4 = (y * w + x) * 4;
      const ea = em[i4 + 3];
      if (ea > 0) {
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        const wgt = ea / 255.0;
        sumR += em[i4] * wgt; sumG += em[i4 + 1] * wgt; sumB += em[i4 + 2] * wgt; sumW += wgt;
      }
    }
  }
  if (maxX < 0) return null;
  const rTight = Math.max(2, Math.round(radius * 0.6));
  const rWide = Math.max(8, radius * 2);
  const x0 = Math.max(0, minX - rWide), x1 = Math.min(w - 1, maxX + rWide);
  const y0 = Math.max(0, minY - rWide), y1 = Math.min(h - 1, maxY + rWide);
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1;

  const [tR, tG, tB] = blurSeparable(em, w, h, x0, y0, bw, bh, rTight, 0.55);
  const [wR, wG, wB] = blurSeparable(em, w, h, x0, y0, bw, bh, rWide, 0.45);
  const eField = new Float32Array(bw * bh);
  for (let ti = 0; ti < bw * bh; ti++) {
    eField[ti] = Math.max(0.5 * tR[ti] + 0.5 * wR[ti], 0.5 * tG[ti] + 0.5 * wG[ti], 0.5 * tB[ti] + 0.5 * wB[ti]);
  }

  for (let ly = 0; ly < bh; ly++) {
    const y = y0 + ly;
    for (let lx = 0; lx < bw; lx++) {
      const x = x0 + lx;
      const ti = ly * bw + lx;
      const br = 0.65 * tR[ti] + 0.65 * wR[ti];
      const bg = 0.65 * tG[ti] + 0.65 * wG[ti];
      const bb = 0.65 * tB[ti] + 0.65 * wB[ti];
      const maxB = Math.max(br, bg, bb);
      if (maxB <= 0.002) continue;
      const pxIdx = y * w + x;
      const oi = pxIdx * 4;
      const canSpill = mat ? (mat[pxIdx] !== 6 && mat[pxIdx] !== 4) : true;
      if (out[oi + 3] > 0 && canSpill) {
        let k = gain * 0.20;
        if (em[oi + 3] === 0) {
          const lxM = lx > 0 ? lx - 1 : 0, lxP = lx + 1 < bw ? lx + 1 : bw - 1;
          const lyM = ly > 0 ? ly - 1 : 0, lyP = ly + 1 < bh ? ly + 1 : bh - 1;
          const gx = eField[ly * bw + lxP] - eField[ly * bw + lxM];
          const gy = -(eField[lyP * bw + lx] - eField[lyM * bw + lx]);
          const gLen = Math.hypot(gx, gy);
          let facing = 0.65;
          if (gLen > 1e-4) {
            const dz = gLen * 0.65;
            const inv = 1.0 / Math.hypot(gx, gy, dz);
            const oi3 = pxIdx * 3;
            facing = Math.max(0.25, nrm[oi3] * (gx * inv) + nrm[oi3 + 1] * (gy * inv) + nrm[oi3 + 2] * (dz * inv));
          }
          k = gain * 0.65 * facing;
        }
        out[oi]     = Math.round(clamp01(out[oi] / 255.0 + br * k) * 255);
        out[oi + 1] = Math.round(clamp01(out[oi + 1] / 255.0 + bg * k) * 255);
        out[oi + 2] = Math.round(clamp01(out[oi + 2] / 255.0 + bb * k) * 255);
      }
      if (bloomImg) {
        const a = clamp01(Math.pow(maxB, 0.85) * gain * 0.85);
        if (a > 0.012) {
          const norm = 1.0 / (maxB + 0.06);
          bloomImg[oi]     = Math.round(clamp01(br * norm) * 255);
          bloomImg[oi + 1] = Math.round(clamp01(bg * norm) * 255);
          bloomImg[oi + 2] = Math.round(clamp01(bb * norm) * 255);
          bloomImg[oi + 3] = Math.round(a * 255);
        }
      }
    }
  }
  return sumW > 0 ? [Math.round(sumR / sumW), Math.round(sumG / sumW), Math.round(sumB / sumW)] : null;
}

function shadeBuffer(buf, entry) {
  const _lc0 = entry.l_cal;
  const _lci = 1 / (Math.hypot(_lc0[0], _lc0[1], _lc0[2]) || 1);
  const lCal = [_lc0[0] * _lci, _lc0[1] * _lci, _lc0[2] * _lci];
  const { w, h, alb, em, nrm, ao, mat } = buf;
  const nPx = w * h;
  const out = new Uint8ClampedArray(nPx * 4);
  if (state.layer !== "cel") {
    for (let i = 0; i < nPx; i++) {
      if (alb[i*4+3] === 0) continue;
      if (state.layer === "normal") {
        out[i*4]   = Math.round((nrm[i*3]   * 0.5 + 0.5) * 255);
        out[i*4+1] = Math.round((nrm[i*3+1] * 0.5 + 0.5) * 255);
        out[i*4+2] = Math.round((nrm[i*3+2] * 0.5 + 0.5) * 255);
      } else if (state.layer === "ao") {
        const v = Math.round(ao[i] * 255);
        out[i*4] = v; out[i*4+1] = v; out[i*4+2] = v;
      } else if (state.layer === "mat") {
        const c = MAT_COLORS[mat[i]] || [180, 180, 180];
        out[i*4] = c[0]; out[i*4+1] = c[1]; out[i*4+2] = c[2];
      } else if (state.layer === "emissive") {
        if (em[i*4+3] > 0) {
          const k = em[i*4+3] / 255.0;
          out[i*4]   = Math.round(em[i*4] * (0.45 + 0.55 * k));
          out[i*4+1] = Math.round(em[i*4+1] * (0.45 + 0.55 * k));
          out[i*4+2] = Math.round(em[i*4+2] * (0.45 + 0.55 * k));
        } else {
          out[i*4] = Math.round(alb[i*4] * 0.28);
          out[i*4+1] = Math.round(alb[i*4+1] * 0.28);
          out[i*4+2] = Math.round(alb[i*4+2] * 0.28);
        }
      } else {
        out[i*4] = alb[i*4]; out[i*4+1] = alb[i*4+1]; out[i*4+2] = alb[i*4+2];
      }
      out[i*4+3] = 255;
    }
    return { out, lEff: azElToVec(state.az, state.el) };
  }

  const p = PRESETS[state.preset];
  const lDyn = azElToVec(state.az, state.el);
  const wm = state.wMatch;
  let ex = wm * lCal[0] + (1 - wm) * lDyn[0];
  let ey = wm * lCal[1] + (1 - wm) * lDyn[1];
  let ez = wm * lCal[2] + (1 - wm) * lDyn[2];
  const eInv = 1 / (Math.hypot(ex, ey, ez) || 1);
  ex *= eInv; ey *= eInv; ez *= eInv;
  const ezPos = Math.max(0.15, Math.min(0.98, ez));
  const tMidBase = 0.20 + 0.56 * ezPos;
  const tDeepBase = Math.max(0.04, tMidBase - 0.26);
  const tCatchBase = Math.min(0.93, tMidBase + 0.20);
  const soft = 0.022;
  const backRimAmt = smoothstep(0.35, -0.55, lDyn[2]) * (1 - wm * 0.65);
  const aoW = state.aoWeight;
  const lCol = [p.light[0]*state.bright, p.light[1]*state.bright, p.light[2]*state.bright];
  const lLuma = 0.299*lCol[0] + 0.587*lCol[1] + 0.114*lCol[2];
  const sLuma = Math.max(0.001, 0.299*p.shadow[0] + 0.587*p.shadow[1] + 0.114*p.shadow[2]);
  const dsLuma = Math.max(0.001, 0.299*p.deep[0] + 0.587*p.deep[1] + 0.114*p.deep[2]);

  // Fast 2px distance-to-transparency mask so inner structural pixels right inside the 1px black outline catch rim light
  const nearSil = new Uint8Array(nPx);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (alb[i * 4 + 3] === 0) continue;
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1 ||
          alb[(i - 1) * 4 + 3] === 0 || alb[(i + 1) * 4 + 3] === 0 ||
          alb[(i - w) * 4 + 3] === 0 || alb[(i + w) * 4 + 3] === 0) {
        nearSil[i] = 1;
      } else if (x === 1 || y === 1 || x === w - 2 || y === h - 2 ||
                 alb[(i - 2) * 4 + 3] === 0 || alb[(i + 2) * 4 + 3] === 0 ||
                 alb[(i - 2 * w) * 4 + 3] === 0 || alb[(i + 2 * w) * 4 + 3] === 0 ||
                 alb[(i - w - 1) * 4 + 3] === 0 || alb[(i - w + 1) * 4 + 3] === 0 ||
                 alb[(i + w - 1) * 4 + 3] === 0 || alb[(i + w + 1) * 4 + 3] === 0) {
        nearSil[i] = 2;
      }
    }
  }

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (alb[i*4+3] === 0) continue;
      const m = mat[i];
      const ar = alb[i*4]/255, ag = alb[i*4+1]/255, ab = alb[i*4+2]/255;
      let r = ar, g = ag, b = ab;
      if (m === 6) {
        r = ar * (0.74 + 0.26 * p.shadow[0]);
        g = ag * (0.74 + 0.26 * p.shadow[1]);
        b = ab * (0.74 + 0.26 * p.shadow[2]);
      } else if (m === 5) {
        r = clamp01(ar * 1.05); g = clamp01(ag * 1.05); b = clamp01(ab * 1.05);
      } else if (m === 4) {
        const lid = 0.91 + 0.09 * smoothstep(-0.25, 0.45, nrm[i*3+1]);
        r = ar * lid * (0.80 + 0.20 * lCol[0]);
        g = ag * lid * (0.80 + 0.20 * lCol[1]);
        b = ab * lid * (0.80 + 0.20 * lCol[2]);
      } else {
        const nx = nrm[i*3], ny = nrm[i*3+1], nz = nrm[i*3+2];
        const sHyb = wm * (nx*lCal[0]+ny*lCal[1]+nz*lCal[2]) + (1-wm) * (nx*lDyn[0]+ny*lDyn[1]+nz*lDyn[2]);
        const sh = sHyb * ((1 - aoW) + aoW * ao[i]);
        const luma = 0.299*ar + 0.587*ag + 0.114*ab;
        const darkT = 1.0 - smoothstep(0.06, 0.38, luma);
        const hiW = smoothstep(0.76, 0.96, luma);
        const isHard = (m === 2 || m === 3);
        const off = m === 2 ? 0.025 : (m === 3 ? 0.010 : 0.0);

        const wShad = smoothstep(tDeepBase + off - soft, tDeepBase + off + soft, sh);
        const wLit = smoothstep(tMidBase + off - soft, tMidBase + off + soft, sh);
        const wCatch = smoothstep(tCatchBase - soft, tCatchBase + soft, sh);

        // Hue-safe shadow tinting (zero olive-green golds/yellows under cool shadows)
        const warmY = smoothstep(0.08, 0.35, ar - ab) * smoothstep(0.28, 0.65, ag);
        const wyK = warmY * 0.60;
        const sSafeR = p.shadow[0] + (sLuma * 1.04 - p.shadow[0]) * wyK;
        const sSafeG = p.shadow[1] + (sLuma * 0.96 - p.shadow[1]) * wyK;
        const sSafeB = p.shadow[2] + (sLuma * 0.92 - p.shadow[2]) * wyK;
        const dsSafeR = p.deep[0] + (dsLuma * 1.04 - p.deep[0]) * wyK;
        const dsSafeG = p.deep[1] + (dsLuma * 0.96 - p.deep[1]) * wyK;
        const dsSafeB = p.deep[2] + (dsLuma * 0.92 - p.deep[2]) * wyK;

        // Explicit proportional darkening floor (ZERO flat additive gray washout!)
        const deepMin = 0.36 + 0.30 * darkT;
        const shadMin = 0.50 + 0.28 * darkT;
        const dl = Math.max(0.299*dsSafeR + 0.587*dsSafeG + 0.114*dsSafeB, 1e-4);
        const sl = Math.max(0.299*sSafeR + 0.587*sSafeG + 0.114*sSafeB, 1e-4);
        const dsScale = Math.max(1.0, deepMin / dl);
        const sScale = Math.max(1.0, shadMin / sl);
        const dsEffR = dsSafeR * dsScale, dsEffG = dsSafeG * dsScale, dsEffB = dsSafeB * dsScale;
        const sEffR = sSafeR * sScale, sEffG = sSafeG * sScale, sEffB = sSafeB * sScale;

        const satDeep = m === 1 ? 1.16 : (m === 2 ? 1.10 : 1.00);
        const satShad = m === 1 ? 1.14 : (m === 2 ? 1.08 : 1.00);
        const hiShadScale = 1.0 - 0.06 * hiW;

        const d0 = clamp01(luma + (ar-luma)*satDeep), d1 = clamp01(luma + (ag-luma)*satDeep), d2 = clamp01(luma + (ab-luma)*satDeep);
        const s0 = clamp01(luma + (ar-luma)*satShad), s1 = clamp01(luma + (ag-luma)*satShad), s2 = clamp01(luma + (ab-luma)*satShad);

        const cDeepR = d0 * dsEffR * hiShadScale;
        const cDeepG = d1 * dsEffG * hiShadScale;
        const cDeepB = d2 * dsEffB * hiShadScale;
        const cShadR = s0 * sEffR * hiShadScale;
        const cShadG = s1 * sEffG * hiShadScale;
        const cShadB = s2 * sEffB * hiShadScale;

        // Proportional lit band lifting on dark materials (keeps Night dark armor crisp)
        const lMin = 0.80 + 0.16 * darkT;
        const lDarkBoost = Math.max(1.0, lMin / Math.max(lLuma, 1e-4));
        const lScale = 1.0 + (lDarkBoost - 1.0) * (darkT * (isHard ? 0.85 : 0.45));
        const lLitR = lCol[0] * lScale, lLitG = lCol[1] * lScale, lLitB = lCol[2] * lScale;

        const lNeuR = 0.65 * lCol[0] + 0.35 * lLuma;
        const lNeuG = 0.65 * lCol[1] + 0.35 * lLuma;
        const lNeuB = 0.65 * lCol[2] + 0.35 * lLuma;
        const lEffR = lLitR + (lNeuR - lLitR) * (hiW * 0.35);
        const lEffG = lLitG + (lNeuG - lLitG) * (hiW * 0.35);
        const lEffB = lLitB + (lNeuB - lLitB) * (hiW * 0.35);
        const litHead = 1.0 - 0.06 * hiW;
        const cLitR = ar * lEffR * litHead;
        const cLitG = ag * lEffG * litHead;
        const cLitB = ab * lEffB * litHead;

        // Material-strict catchlight (hard armor/claws gleam; dark matte fur stays rich!)
        const catchAmt = isHard ? (0.075 + 0.055 * darkT + 0.030 * hiW) : (0.035 * hiW);
        const cCatchR = cLitR + catchAmt * lEffR;
        const cCatchG = cLitG + catchAmt * lEffG;
        const cCatchB = cLitB + catchAmt * lEffB;

        r = cDeepR + (cShadR - cDeepR) * wShad;
        g = cDeepG + (cShadG - cDeepG) * wShad;
        b = cDeepB + (cShadB - cDeepB) * wShad;
        r = r + (cLitR - r) * wLit;
        g = g + (cLitG - g) * wLit;
        b = b + (cLitB - b) * wLit;
        r = r + (cCatchR - r) * wCatch;
        g = g + (cCatchG - g) * wCatch;
        b = b + (cCatchB - b) * wCatch;

        // Material-distinct grazing rim (Dir Light)
        if (state.dirLight && state.dirLightStr > 0.001) {
          const matRimMult = isHard ? (1.25 + 0.35 * darkT) : 0.55;
          const lxyLen = Math.hypot(lDyn[0], lDyn[1]);
          const lx2 = lxyLen > 0.08 ? lDyn[0] / lxyLen : lDyn[0];
          const ly2 = lxyLen > 0.08 ? lDyn[1] / lxyLen : lDyn[1];
          const dirXY = Math.max(0.0, nx * lx2 + ny * ly2);
          const silRim = (nearSil[i] > 0 && dirXY > 0.04)
            ? Math.pow(dirXY, 0.95) * (nearSil[i] === 1 ? 1.15 : 0.85)
            : 0.0;
          const graze = smoothstep(0.03, 0.24, 1.0 - Math.max(0.0, nz));
          const ridgeRim = graze * Math.pow(dirXY, isHard ? 1.05 : 1.30) * (isHard ? 1.30 : 1.05);
          const rimRaw = Math.max(silRim, ridgeRim) * smoothstep(0.38, 0.82, ao[i]);
          const rimMask = smoothstep(0.12, 0.50, rimRaw);
          if (rimMask > 0.0) {
            const keyCol = state.bg === "indoor" ? [0.68, 0.98, 1.08]
                         : state.bg === "outdoor_night" ? [0.70, 0.88, 1.15]
                         : lCol;
            const kAmt = rimMask * state.dirLightStr * 0.78 * matRimMult;
            r += keyCol[0] * kAmt * (0.76 + 0.24 * ar);
            g += keyCol[1] * kAmt * (0.76 + 0.24 * ag);
            b += keyCol[2] * kAmt * (0.76 + 0.24 * ab);
          }
        }
        // 2px outer silhouette rim for Sunset/Night/Backlight
        if (nearSil[i] > 0) {
          const rimCol = p.rim || [lCol[0]*1.15, lCol[1]*1.12, lCol[2]*1.06];
          const baseRim = p.rim && (nx*ex + ny*ey > 0.14 && sh > 0.20) ? p.rimStr : 0;
          const dynRim = backRimAmt > 0.01 ? backRimAmt * 0.42 : 0;
          const tr = Math.max(baseRim, dynRim);
          if (tr > 0.0) {
            r += tr * rimCol[0] * (0.38 + 0.62 * ar);
            g += tr * rimCol[1] * (0.38 + 0.62 * ag);
            b += tr * rimCol[2] * (0.38 + 0.62 * ab);
          }
        }
        // Final global hue-preserving luminance guardrail clamp (Paletti)
        const yCur = 0.299*r + 0.587*g + 0.114*b;
        const yMin = luma * (0.32 + 0.30 * darkT);
        const yMax = Math.min(1.0, luma * (1.36 - 0.18 * hiW) + (isHard ? 0.14 : 0.05));
        if (yCur > 1e-4) {
          let sc = 1.0;
          if (yCur < yMin) sc = yMin / yCur;
          else if (yCur > yMax) sc = yMax / yCur;
          r *= sc; g *= sc; b *= sc;
        }
      }
      out[i*4] = Math.round(clamp01(r)*255); out[i*4+1] = Math.round(clamp01(g)*255);
      out[i*4+2] = Math.round(clamp01(b)*255); out[i*4+3] = 255;
    }
  }
  let bloomImg = null, emColor = null;
  if (state.bloom && state.bloomScale > 0.001 && entry.has_emissive && entry.bloom_radius > 0) {
    bloomImg = new Uint8ClampedArray(nPx * 4);
    emColor = applyColoredBloom(out, bloomImg, em, nrm, w, h, entry.bloom_radius, entry.bloom_strength * state.bloomScale, p.bloomMult || 0.50, mat);
  }
  return { out, bloomImg, emColor, lEff: [ex, ey, ez] };
}

// [06] UI_AND_AUTOMATION_API
const vC = document.getElementById("vanillaCanvas"), lC = document.getElementById("liveCanvas");
const bC = document.getElementById("bloomCanvas"), bgC = document.getElementById("bgCanvas");
const gC = document.getElementById("lightGizmo"), stageWrap = document.getElementById("stageWrap");

let _lastBgKey = "";
function drawBackdrop(emColor) {
  const rect = stageWrap.getBoundingClientRect();
  const W = Math.max(1, Math.round(rect.width)), H = Math.max(1, Math.round(rect.height));
  const bgKey = `${W}x${H}_${state.bg}_${state.bloom}_${state.bloomScale.toFixed(2)}_${emColor ? emColor.join(",") : "none"}_${state.zoom}`;
  if (bgKey === _lastBgKey) return;
  _lastBgKey = bgKey;
  bgC.width = W; bgC.height = H;
  const ctx = bgC.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  if (state.bg === "dark") {
    const g = ctx.createRadialGradient(W * 0.5, H * 0.45, 20, W * 0.5, H * 0.45, Math.max(W, H) * 0.65);
    g.addColorStop(0, "#141a26"); g.addColorStop(1, "#0b0f16");
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
    return;
  }
  const hy = Math.round(H * 0.56);
  if (state.bg === "outdoor_day") {
    const sky = ctx.createLinearGradient(0, 0, 0, hy);
    sky.addColorStop(0, "#4f8fe0"); sky.addColorStop(1, "#cfe8ff");
    ctx.fillStyle = sky; ctx.fillRect(0, 0, W, hy);
    ctx.fillStyle = "rgba(255,255,255,0.42)";
    for (let i = 0; i < 6; i++) {
      ctx.beginPath(); ctx.ellipse(W * (0.12 + i * 0.16), hy - 22 - (i % 2) * 14, 72, 16, 0, 0, Math.PI * 2); ctx.fill();
    }
    const fl = ctx.createLinearGradient(0, hy, 0, H);
    fl.addColorStop(0, "#7ab85d"); fl.addColorStop(1, "#447a38");
    ctx.fillStyle = fl; ctx.fillRect(0, hy, W, H - hy);
  } else if (state.bg === "outdoor_night") {
    const sky = ctx.createLinearGradient(0, 0, 0, hy);
    sky.addColorStop(0, "#0b1128"); sky.addColorStop(1, "#1e2f5c");
    ctx.fillStyle = sky; ctx.fillRect(0, 0, W, hy);
    ctx.fillStyle = "rgba(220,235,255,0.75)";
    for (let i = 0; i < 36; i++) {
      const sx = ((i * 197) % W), sy = ((i * 83) % Math.max(20, hy - 12));
      ctx.fillRect(sx, sy, (i % 3 === 0 ? 2 : 1), (i % 3 === 0 ? 2 : 1));
    }
    const fl = ctx.createLinearGradient(0, hy, 0, H);
    fl.addColorStop(0, "#243252"); fl.addColorStop(1, "#121a30");
    ctx.fillStyle = fl; ctx.fillRect(0, hy, W, H - hy);
  } else if (state.bg === "indoor") {
    const wall = ctx.createLinearGradient(0, 0, 0, hy);
    wall.addColorStop(0, "#102330"); wall.addColorStop(1, "#1c3c4c");
    ctx.fillStyle = wall; ctx.fillRect(0, 0, W, hy);
    for (const px of [0.16, 0.34, 0.66, 0.84]) {
      const pg = ctx.createLinearGradient(W * px - 28, 0, W * px + 28, 0);
      pg.addColorStop(0, "rgba(40,220,235,0.0)"); pg.addColorStop(0.5, "rgba(70,245,255,0.28)"); pg.addColorStop(1, "rgba(40,220,235,0.0)");
      ctx.fillStyle = pg; ctx.fillRect(W * px - 28, 0, 56, hy);
    }
    const fl = ctx.createLinearGradient(0, hy, 0, H);
    fl.addColorStop(0, "#2a4150"); fl.addColorStop(1, "#182732");
    ctx.fillStyle = fl; ctx.fillRect(0, hy, W, H - hy);
  }
  ctx.strokeStyle = state.bg === "outdoor_day" ? "rgba(255,255,255,0.12)" : "rgba(130,210,255,0.12)";
  ctx.lineWidth = 1;
  for (let i = -5; i <= 5; i++) {
    ctx.beginPath(); ctx.moveTo(W * 0.5 + i * 32, hy); ctx.lineTo(W * 0.5 + i * 145, H); ctx.stroke();
  }
  for (let r = 1; r <= 4; r++) {
    const gy = hy + (H - hy) * Math.pow(r / 4, 1.55);
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
  }
  const lx = lC.getBoundingClientRect().left - rect.left + lC.width * 0.5;
  const ly = lC.getBoundingClientRect().top - rect.top + (104 / 128) * lC.height;
  const sr = 28 * state.zoom;
  if (Number.isFinite(lx) && Number.isFinite(ly)) {
    const sg = ctx.createRadialGradient(lx, ly, 4, lx, ly, sr);
    sg.addColorStop(0, "rgba(0,0,0,0.48)"); sg.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = sg; ctx.beginPath(); ctx.ellipse(lx, ly, sr * 1.1, sr * 0.30, 0, 0, Math.PI * 2); ctx.fill();
    if (state.bloom && state.bloomScale > 0.001 && emColor) {
      const aFloor = (state.bg === "outdoor_day" ? 0.10 : state.bg === "indoor" ? 0.20 : 0.28) * Math.min(1.5, state.bloomScale);
      const eg = ctx.createRadialGradient(lx, ly, 2, lx, ly, sr * 1.75);
      eg.addColorStop(0.0,  `rgba(${emColor[0]},${emColor[1]},${emColor[2]},${aFloor.toFixed(3)})`);
      eg.addColorStop(0.42, `rgba(${emColor[0]},${emColor[1]},${emColor[2]},${(aFloor * 0.42).toFixed(3)})`);
      eg.addColorStop(0.75, `rgba(${emColor[0]},${emColor[1]},${emColor[2]},${(aFloor * 0.12).toFixed(3)})`);
      eg.addColorStop(1.0,  `rgba(${emColor[0]},${emColor[1]},${emColor[2]},0)`);
      ctx.fillStyle = eg; ctx.beginPath(); ctx.ellipse(lx, ly, sr * 1.75, sr * 0.50, 0, 0, Math.PI * 2); ctx.fill();
    }
  }
}

function drawGizmo(lDyn) {
  const rect = stageWrap.getBoundingClientRect();
  gC.width = rect.width; gC.height = rect.height;
  const ctx = gC.getContext("2d");
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (state.layer !== "cel") return;
  const cx = rect.width*0.5, cy = rect.height*0.5, rad = Math.min(rect.width, rect.height)*0.40;
  const lx = cx + lDyn[0]*rad, ly = cy - lDyn[1]*rad;
  ctx.strokeStyle = lDyn[2] < 0 ? "rgba(160,190,255,0.28)" : "rgba(255,224,150,0.34)";
  ctx.setLineDash([4,4]); ctx.beginPath(); ctx.moveTo(cx,cy); ctx.lineTo(lx,ly); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = lDyn[2] < 0 ? "rgba(160,200,255,0.65)" : "rgba(255,235,180,0.9)";
  ctx.beginPath(); ctx.arc(lx, ly, lDyn[2]<0 ? 5 : 7, 0, Math.PI*2); ctx.fill();
}

function rebuildMcButtons(entry) {
  const wrap = document.getElementById("mcBtns");
  wrap.innerHTML = "";
  const opts = [{ id: -1, label: "NMAR Loop" }];
  for (let i = 0; i < entry.nmcr.length; i++) opts.push({ id: i, label: `MC ${i}` });
  for (const o of opts) {
    const b = document.createElement("button");
    b.textContent = o.label;
    b.classList.toggle("active", state.mcOverride === o.id);
    b.onclick = () => { state.mcOverride = o.id; rebuildMcButtons(entry); renderOnce(); };
    wrap.appendChild(b);
  }
}

const _tmpCellC = document.createElement("canvas");
const _tmpCellCtx = _tmpCellC.getContext("2d");

function renderHdFrame(entry, t, scale, forceMc = null) {
  const W = 128, H = 128, cx = 64, cy = 104;
  const aw = entry.atlas_w, ah = entry.atlas_h;
  const mcIdx = (forceMc !== null) ? Math.min(forceMc, entry.nmcr.length - 1) : activeMcIndex(entry, t);
  const nodes = entry.nmcr[mcIdx] || [];
  const blink = isBlinking(t);

  vC.width = W * scale; vC.height = H * scale;
  vC.style.width = `${W * scale}px`; vC.style.height = `${H * scale}px`;
  lC.width = W * scale; lC.height = H * scale;
  lC.style.width = `${W * scale}px`; lC.style.height = `${H * scale}px`;
  const vCtx = vC.getContext("2d"), lCtx = lC.getContext("2d");
  vCtx.imageSmoothingEnabled = false; lCtx.imageSmoothingEnabled = false;
  vCtx.clearRect(0, 0, W * scale, H * scale);
  lCtx.clearRect(0, 0, W * scale, H * scale);

  const lDyn = azElToVec(state.az, state.el);
  const _lc0 = entry.l_cal;
  const _lci = 1 / (Math.hypot(_lc0[0], _lc0[1], _lc0[2]) || 1);
  const wm = state.wMatch;
  let ex = wm * (_lc0[0] * _lci) + (1 - wm) * lDyn[0];
  let ey = wm * (_lc0[1] * _lci) + (1 - wm) * lDyn[1];
  let ez = wm * (_lc0[2] * _lci) + (1 - wm) * lDyn[2];
  const eInv = 1 / (Math.hypot(ex, ey, ez) || 1);
  const lEff = [ex * eInv, ey * eInv, ez * eInv];

  // Rasterize each rotated/scaled MCSS quad directly at HD `scale x` resolution ->
  // ZERO disappearing 1px head/ear lines at fractional rotation angles (e.g. Liepard)!
  const prevBloom = state.bloom;
  state.bloom = false;
  for (let ni = nodes.length - 1; ni >= 0; ni--) {
    const nd = nodes[ni];
    const anm = entry.nanr[nd.anm_idx];
    if (!anm) continue;
    const fr = sampleNanr(anm, t);
    const rec = entry.ncec.cells[fr.cell];
    if (!rec) continue;
    const bx = cx + nd.x + fr.px, by = cy + nd.y + fr.py;
    const rot = fr.rot || 0, sx = fr.sx || 1, sy = fr.sy || 1;
    const cr = Math.cos(rot), sr = Math.sin(rot);

    const quads = [rec.body];
    if (rec.eye && rec.eye.w > 0 && rec.eye.h > 0) {
      quads.push({ ...rec.eye, t: blink ? (rec.eye.t + rec.eye.h) : rec.eye.t });
    }
    for (const q of quads) {
      const qw = q.w, qh = q.h, s0 = q.s, t0 = q.t;
      if (qw <= 0 || qh <= 0) continue;
      const nPx = qw * qh;
      const van = new Uint8ClampedArray(nPx * 4);
      const alb = new Uint8ClampedArray(nPx * 4);
      const em  = new Uint8ClampedArray(nPx * 4);
      const nrm = new Float32Array(nPx * 3);
      const ao  = new Float32Array(nPx);
      const mat = new Uint8Array(nPx);
      ao.fill(1.0);
      for (let py = 0; py < qh; py++) {
        const ay = t0 + py;
        if (ay < 0 || ay >= ah) continue;
        for (let px = 0; px < qw; px++) {
          const ax = s0 + px;
          if (ax < 0 || ax >= aw) continue;
          const si = ay * aw + ax;
          if (entry.vanillaU8[si * 4 + 3] === 0) continue;
          const di = py * qw + px;
          van[di*4] = entry.vanillaU8[si*4]; van[di*4+1] = entry.vanillaU8[si*4+1]; van[di*4+2] = entry.vanillaU8[si*4+2]; van[di*4+3] = 255;
          alb[di*4] = entry.albedoU8[si*4];  alb[di*4+1] = entry.albedoU8[si*4+1];  alb[di*4+2] = entry.albedoU8[si*4+2];  alb[di*4+3] = 255;
          em[di*4]  = entry.emissiveU8[si*4]; em[di*4+1] = entry.emissiveU8[si*4+1]; em[di*4+2] = entry.emissiveU8[si*4+2]; em[di*4+3] = entry.emissiveU8[si*4+3];
          const nx = entry.normal[si*3], ny = entry.normal[si*3+1];
          nrm[di*3]   = nx * cr + ny * sr;
          nrm[di*3+1] = -nx * sr + ny * cr;
          nrm[di*3+2] = entry.normal[si*3+2];
          ao[di] = entry.ao[si]; mat[di] = entry.mat[si];
        }
      }
      const { out } = shadeBuffer({ w: qw, h: qh, alb, em, nrm, ao, mat }, entry);
      _tmpCellC.width = qw; _tmpCellC.height = qh;
      _tmpCellCtx.putImageData(new ImageData(van, qw, qh), 0, 0);
      vCtx.save();
      vCtx.translate(bx * scale, by * scale);
      vCtx.rotate(rot);
      vCtx.scale(sx * scale, sy * scale);
      vCtx.drawImage(_tmpCellC, q.x, -q.y);
      vCtx.restore();

      _tmpCellCtx.putImageData(new ImageData(out, qw, qh), 0, 0);
      lCtx.save();
      lCtx.translate(bx * scale, by * scale);
      lCtx.rotate(rot);
      lCtx.scale(sx * scale, sy * scale);
      lCtx.drawImage(_tmpCellC, q.x, -q.y);
      lCtx.restore();
    }
  }
  state.bloom = prevBloom;

  let bloomImg = null, emColor = null;
  if (state.bloom && state.bloomScale > 0.001 && entry.has_emissive && entry.bloom_radius > 0 && state.layer === "cel") {
    const buf1x = assembleFrame(entry, t, forceMc);
    const out1x = new Uint8ClampedArray(buf1x.alb);
    bloomImg = new Uint8ClampedArray(buf1x.w * buf1x.h * 4);
    emColor = applyColoredBloom(
      out1x, bloomImg, buf1x.em, buf1x.nrm, buf1x.w, buf1x.h,
      entry.bloom_radius, entry.bloom_strength * state.bloomScale,
      PRESETS[state.preset].bloomMult || 0.50, buf1x.mat
    );
  }
  return { w: W, h: H, mcIdx, blink, bloomImg, emColor, lEff };
}

function renderOnce() {
  const t0 = performance.now();
  const entry = currentEntry();
  const isStatic = state.mode === "static";
  const scale = state.zoom;
  const hd = renderHdFrame(entry, isStatic ? 0 : state.frame, scale, isStatic ? 0 : null);
  const { w, h, mcIdx, blink, bloomImg, emColor, lEff } = hd;

  bC.width = w; bC.height = h; bC.style.width = `${w * scale}px`; bC.style.height = `${h * scale}px`;
  const bCtx = bC.getContext("2d");
  bCtx.clearRect(0, 0, w, h);
  if (bloomImg && state.layer === "cel") {
    bC.style.filter = `blur(${Math.max(4, Math.round(scale * 1.4))}px)`;
    bCtx.putImageData(new ImageData(bloomImg, w, h), 0, 0);
  } else {
    bC.style.filter = "none";
  }
  drawBackdrop(emColor);
  drawGizmo(azElToVec(state.az, state.el));

  const totalDur = (entry.nmar && entry.nmar[0] && entry.nmar[0].total_dur) || 120;
  document.getElementById("frameSlider").max = totalDur - 1;
  document.getElementById("frameSlider").value = isStatic ? 0 : (Math.floor(state.frame) % totalDur);
  document.getElementById("frameVal").textContent = isStatic ? `F0 (Static)` : `${Math.floor(state.frame) % totalDur} / ${totalDur}`;
  document.getElementById("perfBadge").textContent = `${(performance.now()-t0).toFixed(1)} ms • ${isStatic?"STATIC F0":"MC"+mcIdx}${blink?" • BLINK":""}`;
  document.getElementById("liveLabel").textContent = isStatic ? `V5 Static F0 (${state.layer.toUpperCase()})` : `V5 ${PRESETS[state.preset].name} (${state.layer.toUpperCase()})`;
  document.getElementById("vecReadout").textContent = `L_eff = (${lEff[0].toFixed(2)}, ${lEff[1].toFixed(2)}, ${lEff[2].toFixed(2)})`;
  document.getElementById("azVal").textContent = `${state.az>=0?"+":""}${state.az}°`;
  document.getElementById("elVal").textContent = `${state.el>=0?"+":""}${state.el}°`;
  document.getElementById("wMatchVal").textContent = state.wMatch.toFixed(2);
  document.getElementById("zoomVal").textContent = `${state.zoom}×`;

  const au = entry.audit;
  const er = entry.emissive_report || {};
  document.getElementById("telemetryBox").innerHTML =
    `<b>${entry.display_name} (#${entry.monsno}) ${entry.view}</b><br>` +
    `Atlas cov: ${au.coverage_pct}% (${au.opaque_atlas_px} px)<br>` +
    `Border F0: A=${au.border_f0_case_a_lit_selout_px} B=${au.border_f0_case_b_shadow_lifted_px}<br>` +
    `Border Atlas: A=${au.border_atlas_case_a_lit_selout_px} B=${au.border_atlas_case_b_shadow_lifted_px}<br>` +
    `Emissive: ${er.emissive_bright_px||0}b / ${er.emissive_soft_px||0}s (r=${er.bloom_radius||0}, str=${er.bloom_strength||0})<br>` +
    `Eyes NCEC: rects=${au.ncec_eye_rects} delta=${au.ncec_eye_delta_px} prom=${au.ncec_eye_promoted_px}<br>` +
    `Body cells: ${au.ncec_body_cells_processed} | Nz>=${au.nz_min}`;
}

function bindGroup(sel, attr, onPick) {
  document.querySelectorAll(`${sel} button`).forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(`${sel} button`).forEach((el) => el.classList.remove("active"));
      b.classList.add("active");
      onPick(b.getAttribute(attr));
      renderOnce();
    };
  });
}

function buildSpeciesButtons() {
  const wrap = document.getElementById("speciesBtns");
  wrap.innerHTML = "";
  const seen = new Set();
  for (const item of window.PILOT_DATA) {
    if (seen.has(item.species)) continue;
    seen.add(item.species);
    const b = document.createElement("button");
    b.dataset.sp = item.species;
    b.textContent = `#${item.monsno} ${item.display_name}`;
    b.classList.toggle("active", state.species === item.species);
    b.onclick = () => {
      document.querySelectorAll("#speciesBtns button").forEach((el) => el.classList.remove("active"));
      b.classList.add("active");
      state.species = item.species; state.mcOverride = -1; state.frame = 0;
      rebuildMcButtons(currentEntry()); renderOnce();
    };
    wrap.appendChild(b);
  }
}

buildSpeciesButtons();
bindGroup("#viewBtns", "data-view", (v) => { state.view = v; state.mcOverride = -1; state.frame = 0; rebuildMcButtons(currentEntry()); });
bindGroup("#modeBtns", "data-mode", (v) => { state.mode = v; });
bindGroup("#layerBtns", "data-layer", (v) => { state.layer = v; });
bindGroup("#blinkBtns", "data-blink", (v) => { state.blink = v; });
bindGroup("#presetBtns", "data-preset", (v) => {
  state.preset = v; const p = PRESETS[v];
  state.az = p.az; state.el = p.el; state.wMatch = p.wMatch; state.bright = p.bright; state.aoWeight = p.aoWeight;
  document.getElementById("azSlider").value = p.az;
  document.getElementById("elSlider").value = p.el;
  document.getElementById("wMatchSlider").value = p.wMatch;
});
document.querySelectorAll("button[data-speed]").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll("button[data-speed]").forEach((el) => el.classList.remove("active"));
    b.classList.add("active");
    state.speed = parseFloat(b.dataset.speed);
  };
});

document.getElementById("bloomToggleBtn").onclick = () => {
  state.bloom = !state.bloom;
  const b = document.getElementById("bloomToggleBtn");
  b.textContent = state.bloom ? "✨ Bloom: ON" : "✨ Bloom: OFF";
  b.classList.toggle("active", state.bloom);
  _lastBgKey = ""; renderOnce();
};
document.getElementById("bloomSlider").oninput = (e) => {
  state.bloomScale = Number(e.target.value);
  document.getElementById("bloomVal").textContent = `${state.bloomScale.toFixed(2)}×`;
  _lastBgKey = ""; renderOnce();
};
bindGroup("#bgBtns", "data-bg", (v) => { state.bg = v; _lastBgKey = ""; });
document.getElementById("dirLightBtn").onclick = () => {
  state.dirLight = !state.dirLight;
  const b = document.getElementById("dirLightBtn");
  b.textContent = state.dirLight ? "💡 Dir Light: ON" : "💡 Dir Light: OFF";
  b.classList.toggle("active", state.dirLight);
  renderOnce();
};
document.getElementById("dirLightSlider").oninput = (e) => {
  state.dirLightStr = Number(e.target.value);
  document.getElementById("dirLightVal").textContent = state.dirLightStr.toFixed(2);
  renderOnce();
};
document.getElementById("playBtn").onclick = () => {
  state.playing = !state.playing;
  const b = document.getElementById("playBtn");
  b.textContent = state.playing ? "⏸ Pause" : "▶ Play";
  b.classList.toggle("active", state.playing);
};
document.getElementById("orbitBtn").onclick = () => {
  state.orbit = !state.orbit;
  const b = document.getElementById("orbitBtn");
  b.textContent = state.orbit ? "⏸ Stop Orbit" : "▶ Auto-Orbit";
  b.classList.toggle("active", state.orbit);
};
document.getElementById("backLightBtn").onclick = () => {
  state.orbit = false; state.az = -150; state.el = 22; if (state.wMatch > 0.45) state.wMatch = 0.25;
  document.getElementById("azSlider").value = state.az; document.getElementById("elSlider").value = state.el;
  document.getElementById("wMatchSlider").value = state.wMatch; renderOnce();
};
document.getElementById("frameSlider").oninput = (e) => { state.playing = false; document.getElementById("playBtn").textContent = "▶ Play"; document.getElementById("playBtn").classList.remove("active"); state.frame = Number(e.target.value); renderOnce(); };
["az", "el", "wMatch", "zoom"].forEach((k) => {
  document.getElementById(`${k}Slider`).oninput = (e) => { state[k] = Number(e.target.value); renderOnce(); };
});

let drag = null;
stageWrap.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, az: state.az, el: state.el }; stageWrap.setPointerCapture(e.pointerId); });
stageWrap.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const r = stageWrap.getBoundingClientRect();
  let az = drag.az + ((e.clientX - drag.x) / Math.max(180, r.width * 0.55)) * 180;
  while (az > 180) az -= 360; while (az < -180) az += 360;
  state.az = Math.round(az);
  state.el = Math.round(Math.max(-80, Math.min(80, drag.el - ((e.clientY - drag.y) / Math.max(180, r.height * 0.55)) * 80)));
  document.getElementById("azSlider").value = state.az; document.getElementById("elSlider").value = state.el;
  renderOnce();
});
stageWrap.addEventListener("pointerup", () => { drag = null; });

let lastTs = 0;
function tick(ts) {
  if (!lastTs) lastTs = ts;
  const dt = Math.min(0.1, (ts - lastTs) / 1000);
  lastTs = ts;
  let dirty = false;
  if (state.playing && state.mode === "sprite") { state.frame += dt * 60.0 * state.speed; dirty = true; }
  if (state.orbit) {
    let az = state.az + dt * 55; if (az > 180) az -= 360;
    state.az = Math.round(az); document.getElementById("azSlider").value = state.az; dirty = true;
  }
  if (dirty) renderOnce();
  requestAnimationFrame(tick);
}

window.PILOT_APP = {
  select: (sp, view = "front") => {
    state.species = sp; state.view = view; state.mcOverride = -1; state.frame = 0;
    document.querySelectorAll("#speciesBtns button").forEach((el) => el.classList.toggle("active", el.dataset.sp === sp));
    document.querySelectorAll("#viewBtns button").forEach((el) => el.classList.toggle("active", el.dataset.view === view));
    rebuildMcButtons(currentEntry()); renderOnce();
  },
  setAnim: (playing, frame = null) => { state.playing = !!playing; if (frame !== null) state.frame = frame; renderOnce(); },
  setBlink: (mode) => { state.blink = mode; renderOnce(); },
  setBloom: (on, scale = null) => {
    state.bloom = !!on;
    if (scale !== null) {
      state.bloomScale = Number(scale);
      document.getElementById("bloomSlider").value = state.bloomScale;
      document.getElementById("bloomVal").textContent = `${state.bloomScale.toFixed(2)}×`;
    }
    const b = document.getElementById("bloomToggleBtn");
    if (b) { b.textContent = state.bloom ? "✨ Bloom: ON" : "✨ Bloom: OFF"; b.classList.toggle("active", state.bloom); }
    _lastBgKey = ""; renderOnce();
  },
  setBg: (bg) => {
    state.bg = bg; _lastBgKey = "";
    document.querySelectorAll("#bgBtns button").forEach((el) => el.classList.toggle("active", el.dataset.bg === bg));
    renderOnce();
  },
  setDirLight: (on, str = null) => {
    state.dirLight = !!on;
    if (str !== null) { state.dirLightStr = Number(str); document.getElementById("dirLightSlider").value = state.dirLightStr; document.getElementById("dirLightVal").textContent = state.dirLightStr.toFixed(2); }
    const b = document.getElementById("dirLightBtn");
    if (b) { b.textContent = state.dirLight ? "💡 Dir Light: ON" : "💡 Dir Light: OFF"; b.classList.toggle("active", state.dirLight); }
    renderOnce();
  },
  setMc: (mc) => { state.mcOverride = mc; renderOnce(); },
  setMode: (mode) => { state.mode = mode; renderOnce(); },
  setLayer: (layer) => { state.layer = layer; renderOnce(); },
  setPreset: (preset) => { state.preset = preset; const p = PRESETS[preset]; if (p) { state.az = p.az; state.el = p.el; state.wMatch = p.wMatch; state.bright = p.bright; state.aoWeight = p.aoWeight; } renderOnce(); },
  getState: () => ({ ...state }),
};

rebuildMcButtons(currentEntry());
renderOnce();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def main() -> int:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    species_list = discover_v5_species()
    if not species_list:
        raise RuntimeError("No complete v5_atlas species found under out/lighting/")
    data = []
    for sp, dname, monsno in species_list:
        for view in ("front", "back"):
            data.append(pack_entry(sp, dname, monsno, view))
    OUT_DATA_JS.write_text(
        "window.PILOT_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    OUT_HTML.write_text(HTML_SOURCE, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size} bytes)")
    print(f"Wrote {OUT_DATA_JS} ({OUT_DATA_JS.stat().st_size} bytes, {len(species_list)} species / {len(data)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
