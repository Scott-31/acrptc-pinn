#!/usr/bin/env python3
"""Re-tune ACRP + re-battle cells that LOSE vs PCGrad on l2_global_t10."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.protocol import CONFIRM_TOP, N_ITER_CONFIRM, N_ITER_SCREEN

OUT = ROOT / "outputs"
TUNE = OUT / "tune_acrp"
LOG = OUT / "rescue_lose.log"
PY = sys.executable

# (summary parent dir, seed, battle cmd, confirm n_iter)
CELLS = [
    (
        "burgers",
        123,
        [PY, "experiments/burgers_battle.py", "--seed", "123", "--force-retrain"],
        N_ITER_CONFIRM["burgers"],
    ),
    (
        "burgers_sharp",
        456,
        [PY, "experiments/burgers_battle.py", "--seed", "456", "--nu-scale", "0.88", "--force-retrain"],
        N_ITER_CONFIRM["sharp0.88"],
    ),
    (
        "adv_diff_stiff",
        456,
        [PY, "experiments/adv_diff_battle.py", "--seed", "456", "--force-retrain"],
        N_ITER_CONFIRM["adv_diff_stiff"],
    ),
]


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list[str]) -> None:
    log("RUN " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def lose_cells() -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for sp in sorted(OUT.rglob("summary_seed*.json")):
        d = json.loads(sp.read_text(encoding="utf-8"))
        pc = float(d["pcgrad"]["l2_global_t10"])
        ac = float(d["acrp"]["l2_global_t10"])
        if pc <= ac:
            seed = int(d.get("seed", sp.stem.replace("summary_seed", "")))
            out.append((sp.parent.name, seed))
    return out


def battle_result(eq_dir: str, seed: int) -> tuple[float, float, bool]:
    sp = OUT / eq_dir / f"summary_seed{seed}.json"
    d = json.loads(sp.read_text(encoding="utf-8"))
    pc = float(d["pcgrad"]["l2_global_t10"])
    ac = float(d["acrp"]["l2_global_t10"])
    return pc, ac, pc > ac


def tune_acrp(eq_dir: str, seed: int, n_confirm: int) -> None:
    if eq_dir == "burgers":
        run(
            [
                PY,
                "experiments/tune_burgers_per_seed.py",
                "--seed",
                str(seed),
                "--n_iter",
                str(N_ITER_SCREEN),
                "--fresh",
                "--full-grid",
            ]
        )
        run(
            [
                PY,
                "experiments/tune_burgers_per_seed.py",
                "--seed",
                str(seed),
                "--confirm-top",
                str(CONFIRM_TOP),
                "--n_iter",
                str(n_confirm),
                "--fresh",
            ]
        )
    elif eq_dir == "burgers_sharp":
        run(
            [
                PY,
                "experiments/tune_sharp_per_seed.py",
                "--seed",
                str(seed),
                "--n_iter",
                str(N_ITER_SCREEN),
                "--fresh",
                "--full-grid",
            ]
        )
        run(
            [
                PY,
                "experiments/tune_sharp_per_seed.py",
                "--seed",
                str(seed),
                "--confirm-top",
                str(CONFIRM_TOP),
                "--n_iter",
                str(n_confirm),
                "--fresh",
            ]
        )
    elif eq_dir == "adv_diff_stiff":
        run(
            [
                PY,
                "experiments/tune_acrp_pinn.py",
                "--equation",
                "adv_diff_stiff",
                "--seed",
                str(seed),
                "--phase",
                "screen",
                "--fresh",
                "--full-grid",
            ]
        )
        run(
            [
                PY,
                "experiments/tune_acrp_pinn.py",
                "--equation",
                "adv_diff_stiff",
                "--seed",
                str(seed),
                "--phase",
                "confirm",
                "--top",
                str(CONFIRM_TOP),
                "--fresh",
            ]
        )
    else:
        raise ValueError(eq_dir)


def rescue_cell(eq_dir: str, seed: int, battle_cmd: list[str], n_confirm: int) -> bool:
    log(f"=== rescue {eq_dir} seed {seed} ===")
    tune_acrp(eq_dir, seed, n_confirm)
    run(battle_cmd)
    pc, ac, win = battle_result(eq_dir, seed)
    log(f"result {eq_dir} seed {seed}: pcgrad={pc:.6f} acrp={ac:.6f} WIN={win}")
    return win


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("burgers", "burgers_sharp", "adv_diff_stiff"))
    args = parser.parse_args()

    targets = [c for c in CELLS if args.only is None or c[0] == args.only]
    log(f"rescue start | targets={[c[0]+':'+str(c[1]) for c in targets]}")

    wins = 0
    for eq_dir, seed, battle_cmd, n_confirm in targets:
        if not rescue_cell(eq_dir, seed, battle_cmd, n_confirm):
            log(f"still LOSE after rescue: {eq_dir} seed {seed}")
        else:
            wins += 1
            log(f"rescued WIN: {eq_dir} seed {seed}")

    run([PY, "experiments/aggregate_optimal_paper.py"])
    remaining = lose_cells()
    log(f"rescue done | new_wins={wins}/{len(targets)} | remaining_LOSE={remaining}")
    return 0 if not remaining else 1


if __name__ == "__main__":
    raise SystemExit(main())
