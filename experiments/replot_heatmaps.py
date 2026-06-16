#!/usr/bin/env python3
"""Regenerate per-seed heatmaps from existing checkpoints (--skip-train)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
SEEDS = [42, 123, 456]

JOBS = [
    ("burgers", [PY, "experiments/burgers_battle.py", "--skip-train"]),
    ("burgers_sharp", [PY, "experiments/burgers_battle.py", "--nu-scale", "0.88", "--skip-train"]),
    ("adv_diff_stiff", [PY, "experiments/adv_diff_battle.py", "--skip-train"]),
    ("fisher_kpp", [PY, "experiments/fisher_battle.py", "--skip-train"]),
]


def main() -> int:
    for label, base in JOBS:
        for seed in SEEDS:
            cmd = base + ["--seed", str(seed)]
            print(f"\n=== {label} seed {seed} ===", flush=True)
            rc = subprocess.call(cmd, cwd=ROOT)
            if rc != 0:
                print(f"WARN failed {label} seed {seed} rc={rc}", flush=True)
    print("\nDone. Figures: outputs/*/figures/fig_xt_seed*_acrp_vs_pcgrad_heatmaps.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
