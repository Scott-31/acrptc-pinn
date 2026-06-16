#!/usr/bin/env python3
"""Load tuned ACRP OptimizerConfig for an equation tag."""

from __future__ import annotations

import json
from pathlib import Path

from acrptc.config import OptimizerConfig

from experiments.battle_cli import TUNE_SUFFIX

ROOT = Path(__file__).resolve().parent.parent
TUNE = ROOT / "outputs" / "tune_acrp"

_CANONICAL_KEYS = frozenset(OptimizerConfig().__dict__.keys())
_ACRP_KEYS = frozenset(
    {
        "acrp_enabled",
        "acrp_delta",
        "acrp_beta_max",
        "acrp_ema_decay",
        "acrp_conflict_gate",
        "parallel_rho",
        "perp_rho",
        "eps",
        "pde_norm_sq_floor",
    }
)


def best_tune_path(eq_tag: str, seed: int) -> Path:
    return TUNE / f"best_{eq_tag}_seed{seed}{TUNE_SUFFIX}.json"


def require_tuned_optimizer(eq_tag: str, seed: int) -> OptimizerConfig:
    """Load confirm-phase tuned config; fail if missing or not from confirm."""
    path = best_tune_path(eq_tag, seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing tuned config {path.name}. Run tune confirm for {eq_tag} seed {seed} first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    phase = str(data.get("phase", ""))
    if not phase.startswith("confirm_"):
        raise ValueError(
            f"{path.name} is from phase '{phase}', not confirm. Re-run tune confirm before battle."
        )
    kw = data.get("optimizer_recommended") or data.get("best", {}).get("optimizer")
    if not kw:
        raise ValueError(f"No optimizer in {path.name}")

    opt = OptimizerConfig()
    for k, v in kw.items():
        if k in _ACRP_KEYS and k in _CANONICAL_KEYS:
            setattr(opt, k, v)
    opt.acrp_conflict_gate = True
    print(f"  [tuned] {path.name} (phase={phase})", flush=True)
    return opt


def load_tuned_optimizer(eq_tag: str, seed: int = 42) -> OptimizerConfig | None:
    path = best_tune_path(eq_tag, seed)
    if not path.is_file():
        return None
    try:
        return require_tuned_optimizer(eq_tag, seed)
    except (ValueError, KeyError):
        return None
