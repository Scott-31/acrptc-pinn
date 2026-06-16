#!/usr/bin/env python3
"""Re-battle LOSE vs PCGrad cells with original tuned hyperparameters (no re-tune)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
LOG = OUT / "rerun_lose_battle.log"
PY = sys.executable

RERUNS = [
    ("burgers", [PY, "experiments/burgers_battle.py", "--seed", "123", "--force-retrain"]),
    ("burgers_sharp", [PY, "experiments/burgers_battle.py", "--seed", "456", "--nu-scale", "0.88", "--force-retrain"]),
    ("adv_diff_stiff", [PY, "experiments/adv_diff_battle.py", "--seed", "456", "--force-retrain"]),
]


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def result(eq_dir: str, seed: int) -> tuple[float, float, bool]:
    sp = OUT / eq_dir / f"summary_seed{seed}.json"
    d = json.loads(sp.read_text(encoding="utf-8"))
    pc = float(d["pcgrad"]["l2_global_t10"])
    ac = float(d["acrp"]["l2_global_t10"])
    return pc, ac, pc > ac


def main() -> int:
    log("rerun start (same tuned ACRP/CAGrad, force-retrain only)")
    for eq_dir, cmd in RERUNS:
        seed = int(cmd[cmd.index("--seed") + 1])
        log(f"=== rerun {eq_dir} seed {seed} ===")
        log("RUN " + " ".join(cmd))
        subprocess.run(cmd, cwd=ROOT, check=True)
        pc, ac, win = result(eq_dir, seed)
        log(f"result pcgrad={pc:.6f} acrp={ac:.6f} WIN={win}")
    subprocess.run([PY, "experiments/aggregate_optimal_paper.py"], cwd=ROOT, check=True)
    wins = sum(
        1
        for sp in OUT.rglob("summary_seed*.json")
        if float(json.loads(sp.read_text(encoding="utf-8"))["pcgrad"]["l2_global_t10"])
        > float(json.loads(sp.read_text(encoding="utf-8"))["acrp"]["l2_global_t10"])
    )
    log(f"done | vs_pcgrad {wins}/12")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
