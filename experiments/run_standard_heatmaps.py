#!/usr/bin/env python3
"""Force-retrain all 12 cells and save per-seed standard heatmaps (matches best tune + summary)."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "outputs" / "standard_heatmaps.log"
PY = sys.executable
SEEDS = [42, 123, 456]

JOBS: list[tuple[str, list[str]]] = [
    ("burgers", ["experiments/burgers_battle.py"]),
    ("burgers_sharp", ["experiments/burgers_battle.py", "--nu-scale", "0.88"]),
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


def main() -> int:
    log("standard heatmaps: force-retrain 12 cells")
    failed = 0
    for label, base in JOBS:
        for seed in SEEDS:
            cmd = [PY] + base + ["--seed", str(seed), "--force-retrain"]
            log("RUN " + " ".join(cmd))
            rc = subprocess.call(cmd, cwd=ROOT)
            if rc != 0:
                log(f"FAIL {label} seed {seed} rc={rc}")
                failed += 1
            else:
                log(f"OK {label} seed {seed}")
    agg = [PY, "experiments/aggregate_optimal_paper.py"]
    log("RUN " + " ".join(agg))
    subprocess.call(agg, cwd=ROOT)
    log(f"done failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
