#!/usr/bin/env python3
"""Load per-cell tuned CAGrad conflict-aversion parameter c."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.battle_cli import TUNE_SUFFIX

ROOT = Path(__file__).resolve().parent.parent
TUNE = ROOT / "outputs" / "tune_acrp"


def best_cagrad_path(eq_tag: str, seed: int) -> Path:
    return TUNE / f"best_cagrad_{eq_tag}_seed{seed}{TUNE_SUFFIX}.json"


def require_tuned_cagrad_c(eq_tag: str, seed: int) -> float:
    path = best_cagrad_path(eq_tag, seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Run CAGrad tune confirm for {eq_tag} seed {seed} first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    phase = str(data.get("phase", ""))
    if not phase.startswith("confirm_"):
        raise ValueError(f"{path.name} phase '{phase}' is not confirm; re-run CAGrad tune.")
    c = data.get("cagrad_c")
    if c is None and data.get("best"):
        c = data["best"].get("cagrad_c")
    if c is None:
        raise ValueError(f"No cagrad_c in {path.name}")
    print(f"  [tuned CAGrad] {path.name} c={float(c):.3f} (phase={phase})", flush=True)
    return float(c)
