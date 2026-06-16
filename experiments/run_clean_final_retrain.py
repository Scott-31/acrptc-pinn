#!/usr/bin/env python3
"""
Paper experiment driver — final method only (L_pde + L_bc).

Flow: ACRP tune + CAGrad tune per cell → eval (Joint / PCGrad / tuned CAGrad / tuned ACRP).
See EXPERIMENT.md for full protocol.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.battle_cli import TUNE_SUFFIX, summary_path
from experiments.protocol import (
    CAGRAD_C_GRID,
    CONFIRM_TOP,
    CONFIRM_TOP_CAGRAD,
    EQ_DIRS,
    N_ITER_CONFIRM,
    N_ITER_SCREEN,
    SEEDS,
    expected_screen_tags,
    screen_tag_count,
)
from experiments.tuned_cagrad import best_cagrad_path
from experiments.tuned_config import best_tune_path

OUTPUTS = ROOT / "outputs"
TUNE = OUTPUTS / "tune_acrp"
LOG = OUTPUTS / "clean_final_retrain.log"
STATUS = OUTPUTS / "CLEAN_RETRAIN_STATUS.json"
LOCK = OUTPUTS / "clean_final_retrain.pid"
PY = sys.executable
N_CELLS = len(EQ_DIRS) * len(SEEDS)

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_status(phase: str, detail: str) -> None:
    STATUS.write_text(
        json.dumps(
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "phase": phase,
                "detail": detail,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def prevent_sleep() -> None:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    try:
        import os

        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_lock() -> bool:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    if LOCK.is_file():
        try:
            old = int(LOCK.read_text(encoding="utf-8").strip())
            if _pid_alive(old) and old != __import__("os").getpid():
                log(f"already running pid={old}")
                return False
        except ValueError:
            pass
    LOCK.write_text(str(__import__("os").getpid()), encoding="utf-8")
    return True


def release_lock() -> None:
    import os

    if LOCK.is_file():
        try:
            if int(LOCK.read_text(encoding="utf-8").strip()) == os.getpid():
                LOCK.unlink(missing_ok=True)
        except ValueError:
            LOCK.unlink(missing_ok=True)


def run(cmd: list[str]) -> None:
    log("RUN " + " ".join(cmd))
    env = {**dict(__import__("os").environ), "PYTHONPATH": str(ROOT)}
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def archive_legacy() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    arch = OUTPUTS / f"archive_legacy_{stamp}"
    arch.mkdir(parents=True, exist_ok=True)
    log(f"archive → {arch}")
    if TUNE.is_dir():
        dst = arch / "tune_acrp"
        dst.mkdir(parents=True, exist_ok=True)
        for p in TUNE.iterdir():
            shutil.move(str(p), str(dst / p.name))
    for eq in EQ_DIRS:
        d = OUTPUTS / eq
        if not d.is_dir():
            continue
        dst = arch / eq
        dst.mkdir(parents=True, exist_ok=True)
        for p in d.iterdir():
            if p.suffix in (".json", ".pt") or p.name == "figures":
                shutil.move(str(p), str(dst / p.name))
    for name in ("RESULTS_TABLE_OPTIMAL.md", "OVERNIGHT_OPTIMAL_DONE.json"):
        src = OUTPUTS / name
        if src.is_file():
            shutil.move(str(src), str(arch / name))
    TUNE.mkdir(parents=True, exist_ok=True)
    for eq in EQ_DIRS:
        (OUTPUTS / eq).mkdir(parents=True, exist_ok=True)
        (OUTPUTS / eq / "figures").mkdir(parents=True, exist_ok=True)
    return arch


def tune_done(eq_tag: str, seed: int) -> bool:
    """True only after confirm phase."""
    p = best_tune_path(eq_tag, seed)
    if not p.is_file():
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        phase = str(data.get("phase", ""))
        return phase.startswith("confirm_") and bool(data.get("best"))
    except (json.JSONDecodeError, KeyError):
        return False


def screen_complete(eq_tag: str, seed: int) -> bool:
    path = TUNE / f"screen_{eq_tag}_seed{seed}{TUNE_SUFFIX}.json"
    if not path.is_file():
        return False
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            return False
        done = {r["tag"] for r in rows if r.get("tag")}
        return done >= expected_screen_tags()
    except (json.JSONDecodeError, TypeError, KeyError):
        return False


def preflight(*, confirm_top: int) -> None:
    stale = sum(1 for eq in EQ_DIRS for seed in SEEDS if battle_done(eq, seed))
    log(
        "preflight OK | loss=L_pde+L_bc | protocol=pde_bc_only | "
        f"screen_grid={screen_tag_count()} confirm_top={confirm_top} | "
        f"confirm_iters burgers/sharp={N_ITER_CONFIRM['burgers']} "
        f"adv={N_ITER_CONFIRM['adv_diff_stiff']} fisher={N_ITER_CONFIRM['fisher_kpp']} | "
        f"eval=Joint→PCGrad→CAGrad→ACRP | existing_summaries={stale}/{N_CELLS}"
    )


def cagrad_done(eq_tag: str, seed: int) -> bool:
    p = best_cagrad_path(eq_tag, seed)
    if not p.is_file():
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        phase = str(data.get("phase", ""))
        return phase.startswith("confirm_") and data.get("cagrad_c") is not None
    except (json.JSONDecodeError, KeyError):
        return False


def cagrad_screen_complete(eq_tag: str, seed: int) -> bool:
    path = TUNE / f"screen_cagrad_{eq_tag}_seed{seed}{TUNE_SUFFIX}.json"
    if not path.is_file():
        return False
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            return False
        done = {r["tag"] for r in rows if r.get("tag")}
        expected = {f"c{str(c).replace('.', 'p')}" for c in CAGRAD_C_GRID}
        return done >= expected
    except (json.JSONDecodeError, TypeError, KeyError):
        return False


def battle_done(eq_dir: str, seed: int) -> bool:
    return summary_path(OUTPUTS / eq_dir, seed).is_file()


def _tune_cagrad_cell(
    eq: str,
    seed: int,
    *,
    resume: bool,
    fresh_screen: list[str],
    n_confirm: int,
) -> None:
    if resume and cagrad_done(eq, seed):
        log(f"skip tune CAGrad {eq} seed {seed}")
        return
    log(f"=== tune CAGrad {eq} seed {seed} ===")
    write_status("tune_cagrad", f"{eq} seed {seed}")
    sf = [] if (resume and cagrad_screen_complete(eq, seed)) else fresh_screen
    if not (resume and cagrad_screen_complete(eq, seed)):
        run(
            [
                PY,
                "experiments/tune_cagrad_pinn.py",
                "--equation",
                eq,
                "--seed",
                str(seed),
                "--n_iter",
                str(N_ITER_SCREEN),
                *sf,
            ]
        )
    else:
        log(f"skip CAGrad screen {eq} seed {seed} (complete)")
    run(
        [
            PY,
            "experiments/tune_cagrad_pinn.py",
            "--equation",
            eq,
            "--seed",
            str(seed),
            "--confirm-top",
            str(CONFIRM_TOP_CAGRAD),
            "--n_iter",
            str(n_confirm),
        ]
    )


def tune_all(*, resume: bool, confirm_top: int) -> None:
    fresh_screen = [] if resume else ["--fresh"]
    top = str(confirm_top)

    for seed in SEEDS:
        if resume and tune_done("burgers", seed):
            log(f"skip tune burgers seed {seed}")
            continue
        log(f"=== tune burgers seed {seed} ===")
        write_status("tune", f"burgers seed {seed}")
        if not (resume and screen_complete("burgers", seed)):
            run(
                [
                    PY,
                    "experiments/tune_burgers_per_seed.py",
                    "--seed",
                    str(seed),
                    "--n_iter",
                    str(N_ITER_SCREEN),
                    *fresh_screen,
                ]
            )
        else:
            log(f"skip screen burgers seed {seed} (complete)")
        run(
            [
                PY,
                "experiments/tune_burgers_per_seed.py",
                "--seed",
                str(seed),
                "--confirm-top",
                top,
                "--n_iter",
                str(N_ITER_CONFIRM["burgers"]),
            ]
        )

    for seed in SEEDS:
        eq = "sharp0.88"
        if resume and tune_done(eq, seed):
            log(f"skip tune sharp seed {seed}")
            continue
        log(f"=== tune sharp seed {seed} ===")
        write_status("tune", f"sharp seed {seed}")
        if not (resume and screen_complete(eq, seed)):
            run(
                [
                    PY,
                    "experiments/tune_sharp_per_seed.py",
                    "--seed",
                    str(seed),
                    "--n_iter",
                    str(N_ITER_SCREEN),
                    *fresh_screen,
                ]
            )
        else:
            log(f"skip screen sharp seed {seed} (complete)")
        run(
            [
                PY,
                "experiments/tune_sharp_per_seed.py",
                "--seed",
                str(seed),
                "--confirm-top",
                top,
                "--n_iter",
                str(N_ITER_CONFIRM["sharp0.88"]),
            ]
        )

    for seed in SEEDS:
        if resume and tune_done("adv_diff_stiff", seed):
            log(f"skip tune adv seed {seed}")
            continue
        log(f"=== tune adv_diff seed {seed} ===")
        write_status("tune", f"adv seed {seed}")
        sf = [] if (resume and screen_complete("adv_diff_stiff", seed)) else ["--fresh"]
        if not (resume and screen_complete("adv_diff_stiff", seed)):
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
                    "--top",
                    top,
                    *sf,
                ]
            )
        else:
            log(f"skip screen adv_diff seed {seed} (complete)")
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
                top,
            ]
        )

    for seed in SEEDS:
        if resume and tune_done("fisher_kpp", seed):
            log(f"skip tune fisher seed {seed}")
            continue
        log(f"=== tune fisher seed {seed} ===")
        write_status("tune", f"fisher seed {seed}")
        sf = [] if (resume and screen_complete("fisher_kpp", seed)) else ["--fresh"]
        if not (resume and screen_complete("fisher_kpp", seed)):
            run(
                [
                    PY,
                    "experiments/tune_acrp_pinn.py",
                    "--equation",
                    "fisher_kpp",
                    "--seed",
                    str(seed),
                    "--phase",
                    "screen",
                    "--top",
                    top,
                    *sf,
                ]
            )
        else:
            log(f"skip screen fisher seed {seed} (complete)")
        run(
            [
                PY,
                "experiments/tune_acrp_pinn.py",
                "--equation",
                "fisher_kpp",
                "--seed",
                str(seed),
                "--phase",
                "confirm",
                "--top",
                top,
            ]
        )


def tune_cagrad_all(*, resume: bool, fresh_screen: list[str]) -> None:
    for seed in SEEDS:
        _tune_cagrad_cell("burgers", seed, resume=resume, fresh_screen=fresh_screen, n_confirm=N_ITER_CONFIRM["burgers"])
    for seed in SEEDS:
        _tune_cagrad_cell("sharp0.88", seed, resume=resume, fresh_screen=fresh_screen, n_confirm=N_ITER_CONFIRM["sharp0.88"])
    for seed in SEEDS:
        _tune_cagrad_cell(
            "adv_diff_stiff", seed, resume=resume, fresh_screen=fresh_screen, n_confirm=N_ITER_CONFIRM["adv_diff_stiff"]
        )
    for seed in SEEDS:
        _tune_cagrad_cell("fisher_kpp", seed, resume=resume, fresh_screen=fresh_screen, n_confirm=N_ITER_CONFIRM["fisher_kpp"])


def battle_all(*, resume: bool) -> None:
    f = ["--force-retrain"]
    for seed in SEEDS:
        if resume and battle_done("burgers", seed):
            log(f"skip battle burgers seed {seed}")
        else:
            log(f"=== battle burgers seed {seed} ===")
            write_status("battle", f"burgers seed {seed}")
            run([PY, "experiments/burgers_battle.py", "--seed", str(seed), *f])
        if resume and battle_done("burgers_sharp", seed):
            log(f"skip battle sharp seed {seed}")
        else:
            log(f"=== battle sharp seed {seed} ===")
            run([PY, "experiments/burgers_battle.py", "--seed", str(seed), "--nu-scale", "0.88", *f])
        if resume and battle_done("adv_diff_stiff", seed):
            log(f"skip battle adv seed {seed}")
        else:
            log(f"=== battle adv seed {seed} ===")
            run([PY, "experiments/adv_diff_battle.py", "--seed", str(seed), *f])
        if resume and battle_done("fisher_kpp", seed):
            log(f"skip battle fisher seed {seed}")
        else:
            log(f"=== battle fisher seed {seed} ===")
            run([PY, "experiments/fisher_battle.py", "--seed", str(seed), *f])


def main() -> int:
    parser = argparse.ArgumentParser(description="Paper experiment: PDE+BC only, 12-cell grid")
    parser.add_argument("--skip-archive", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip completed tune/battle cells")
    parser.add_argument("--confirm-top", type=int, default=CONFIRM_TOP)
    parser.add_argument("--only", choices=("tune", "battle", "aggregate"))
    args = parser.parse_args()

    if not acquire_lock():
        return 0
    try:
        return _main(args)
    finally:
        release_lock()


def _main(args: argparse.Namespace) -> int:
    prevent_sleep()
    log(f"paper retrain | resume={args.resume} confirm_top={args.confirm_top}")
    preflight(confirm_top=args.confirm_top)
    write_status("start", "paper retrain")

    if not args.skip_archive and not args.resume:
        archive_legacy()
    else:
        log("skip archive (resume/skip-archive)")

    fresh = [] if args.resume else ["--fresh"]
    if args.only is None or args.only == "tune":
        tune_all(resume=args.resume, confirm_top=args.confirm_top)
        tune_cagrad_all(resume=args.resume, fresh_screen=fresh)
    if args.only is None or args.only == "battle":
        battle_all(resume=args.resume)
    if args.only is None or args.only == "aggregate":
        run([PY, "experiments/aggregate_optimal_paper.py"])

    log("paper retrain done")
    write_status("done", "complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
