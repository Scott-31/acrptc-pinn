"""Single source of truth for paper experiment protocol."""

from __future__ import annotations

from typing import Any, Dict, Set

from experiments.optimal_only_grid import optimal_only_grid

LOSS_PROTOCOL = "pde_bc_only"
PROTOCOL_VERSION = "paper_v1"
SEEDS = (42, 123, 456)
CONFIRM_TOP = 15
from baselines.cagrad import CAGRAD_C

EVAL_METHODS = ("joint", "pcgrad", "cagrad", "acrp")

# CAGrad tune grid (conflict-aversion c); Liu et al. use c in [0.2, 0.5] on MTL benchmarks
CAGRAD_C_GRID = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)
CONFIRM_TOP_CAGRAD = 5
N_ITER_SCREEN = 8000

N_ITER_CONFIRM = {
    "burgers": 20_000,
    "sharp0.88": 20_000,
    "adv_diff_stiff": 31_000,
    "fisher_kpp": 16_000,
}

EQ_DIRS = ("burgers", "burgers_sharp", "adv_diff_stiff", "fisher_kpp")

GRID_ID = "optimal_compact_v1"


def tag_from_kw(kw: Dict[str, Any]) -> str:
    parts = []
    for k, v in kw.items():
        if v is None:
            parts.append(f"{k[:3]}N")
        else:
            parts.append(f"{k[:3]}{v}".replace(".", "p"))
    return "_".join(parts)


def expected_screen_tags() -> Set[str]:
    return {tag_from_kw(kw) for kw in optimal_only_grid()}


def screen_tag_count() -> int:
    return len(optimal_only_grid())
