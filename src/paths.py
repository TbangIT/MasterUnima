#!/usr/bin/env python3
"""Portable path & binary resolver for the self-contained sprite_remaster toolkit.

All workspace paths resolve relative to this package's root directory so the
entire `sprite_remaster/` folder can be moved into any other project cleanly.
Optional environment overrides:
  - EIDOS_NARC    : path to Pokémon BW NARC `a/0/0/4`
  - JOLTEON_BIN   : path to `jolteon` CLI binary
  - HULLYEAH_BIN  : path to `hullyeah` CLI binary
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"
OUT_DIR = ROOT / "out"
OUT_EXTRACTED = OUT_DIR / "extracted"
OUT_MODEL3D = OUT_DIR / "model3d"
RAW_3DS_DIR = OUT_MODEL3D / "raw_3ds"
OUT_LIGHTING = OUT_DIR / "lighting"
OUT_RENDER = OUT_DIR / "render"
DEMO_DIR = ROOT / "demo"
OUT_HTML = DEMO_DIR / "interactive_relight_demo.html"


def resolve_narc(cli_path: str | None = None) -> Path:
    candidates: list[Path] = []
    if cli_path:
        candidates.append(Path(cli_path))
    if os.environ.get("EIDOS_NARC"):
        candidates.append(Path(os.environ["EIDOS_NARC"]))
    candidates.extend(
        [
            ROOT.parent / "eidos_data" / "data" / "a" / "0" / "0" / "4",
            ROOT / "data" / "a" / "0" / "0" / "4",
            Path.home() / ".local" / "share" / "eidos" / "extract-IRBO" / "data" / "a" / "0" / "0" / "4",
        ]
    )
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Could not locate Pokémon BW NARC a/0/0/4. Set EIDOS_NARC or pass --narc. Checked: "
        + ", ".join(str(c) for c in candidates)
    )


def resolve_bin(name: str, env_var: str, fallback_rel: str) -> Path:
    if os.environ.get(env_var):
        p = Path(os.environ[env_var])
        if p.is_file():
            return p
    found = shutil.which(name)
    if found:
        return Path(found)
    home_cand = Path.home() / fallback_rel
    if home_cand.is_file():
        return home_cand
    raise FileNotFoundError(
        f"Could not find `{name}` binary. Add it to PATH or set {env_var}."
    )


def resolve_jolteon() -> Path:
    return resolve_bin("jolteon", "JOLTEON_BIN", "jolteon/target/release/jolteon")


def resolve_hullyeah() -> Path:
    return resolve_bin("hullyeah", "HULLYEAH_BIN", "hullyeah/target/release/hullyeah")
