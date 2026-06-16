#!/usr/bin/env python3
"""Retrain 9 primary cells + export heatmaps/checkpoints for paper figures."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "outputs" / "primary_solution_exports.log"
PY = sys.executable
SEEDS = [42, 123, 456]

JOBS: list[tuple[str, list[str]]] = [
    ("burgers", ["experiments/burgers_battle.py"]),
    ("adv_diff_stiff", ["experiments/adv_diff_battle.py"]),
    ("fisher_kpp", ["experiments/fisher_battle.py"]),
]


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _needs_export(eq: str, seed: int) -> bool:
    png = ROOT / "outputs" / eq / "figures" / f"fig_xt_seed{seed}_acrp_vs_pcgrad_heatmaps.png"
    return not png.is_file()


def main() -> int:
    log("primary solution export: 9 cells x 4 methods (force-retrain)")
    failed = 0
    for label, base in JOBS:
        for seed in SEEDS:
            if not _needs_export(label, seed):
                log(f"SKIP {label} seed {seed} (heatmap exists)")
                continue
            cmd = [PY] + base + ["--seed", str(seed), "--force-retrain"]
            log("RUN " + " ".join(cmd))
            rc = subprocess.call(cmd, cwd=ROOT)
            if rc != 0:
                log(f"FAIL {label} seed {seed} rc={rc}")
                failed += 1
            else:
                log(f"OK {label} seed {seed}")
    fig = [PY, "paper/generate_solution_figures.py"]
    log("RUN " + " ".join(fig))
    subprocess.call(fig, cwd=ROOT)
    agg = [PY, "-m", "experiments.aggregate_optimal_paper"]
    log("RUN " + " ".join(agg))
    subprocess.call(agg, cwd=ROOT)
    build = [PY, "paper/build_manuscript.py"]
    log("RUN " + " ".join(build))
    subprocess.call(build, cwd=ROOT)
    log(f"done failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
