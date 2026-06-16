#!/usr/bin/env python3
"""Per-cell CAGrad tune: screen c grid @ 8k → confirm top-N @ full n_iter."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.battle_cli import TUNE_SUFFIX
from experiments.burgers_sharp import set_seed, train_cagrad as burgers_train_cagrad
from experiments.protocol import CAGRAD_C_GRID, CONFIRM_TOP_CAGRAD, N_ITER_CONFIRM, N_ITER_SCREEN
from experiments.tune_select import pick_best_row
from pinn.burgers import BurgersPINN, build_coarse_fd_teacher, evaluate as burgers_eval, nu_phys

OUT = ROOT / "outputs" / "tune_acrp"
LOSS_PROTOCOL = "pde_bc_only"


def _c_tag(c: float) -> str:
    return f"c{str(c).replace('.', 'p')}"


def _screen_path(eq: str, seed: int) -> Path:
    return OUT / f"screen_cagrad_{eq}_seed{seed}{TUNE_SUFFIX}.json"


def _confirm_path(eq: str, seed: int) -> Path:
    return OUT / f"confirm_cagrad_{eq}_seed{seed}{TUNE_SUFFIX}.json"


def _best_path(eq: str, seed: int) -> Path:
    return OUT / f"best_cagrad_{eq}_seed{seed}{TUNE_SUFFIX}.json"


def _burgers_ctx(eq: str, seed: int, n_iter: int):
    nu_scale = 1.0 if eq == "burgers" else 0.88
    nu = nu_phys() * nu_scale
    cfg = __import__("acrptc.config", fromlist=["TrainConfig"]).TrainConfig(seed=seed, n_iter=n_iter)
    x_c, t_c, U = build_coarse_fd_teacher(nu, cfg.nx_coarse, cfg.nt_coarse)
    model = BurgersPINN(cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)

    def train(m, c: float) -> None:
        burgers_train_cagrad(m, cfg, nu, U, x_c, t_c, c=c)

    def ev(m) -> Dict[str, float]:
        return burgers_eval(m, nu, cfg.device)

    return model, train, ev


def _adv_ctx(seed: int, n_iter: int):
    from experiments.adv_diff_battle import train_cagrad as adv_train_cagrad
    from pinn.adv_diff import AdvDiffPINN, AdvDiffTrainConfig, build_coarse_teacher, evaluate

    cfg = AdvDiffTrainConfig(seed=seed, n_iter=n_iter)
    x_c, t_c, U = build_coarse_teacher(cfg.c_adv, cfg.nu_adv, cfg.ic_x0, cfg.ic_sigma, cfg.nx_coarse, cfg.nt_coarse)
    model = AdvDiffPINN(cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)

    def train(m, c: float) -> None:
        adv_train_cagrad(m, cfg, U, x_c, t_c, c=c)

    def ev(m) -> Dict[str, float]:
        return evaluate(m, cfg)

    return model, train, ev


def _fisher_ctx(seed: int, n_iter: int):
    from experiments.fisher_battle import train_cagrad as fisher_train_cagrad
    from pinn.fisher_kpp import FisherPINN, FisherTrainConfig, build_coarse_teacher, evaluate

    cfg = FisherTrainConfig(seed=seed, n_iter=n_iter)
    x_c, t_c, U = build_coarse_teacher(cfg.D_coef, cfg.r_coef, cfg.nx_coarse, cfg.nt_coarse)
    model = FisherPINN(cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)

    def train(m, c: float) -> None:
        fisher_train_cagrad(m, cfg, U, x_c, t_c, c=c)

    def ev(m) -> Dict[str, float]:
        return evaluate(m, cfg)

    return model, train, ev


def _context(eq: str, seed: int, n_iter: int):
    if eq in ("burgers", "sharp0.88"):
        return _burgers_ctx(eq, seed, n_iter)
    if eq == "adv_diff_stiff":
        return _adv_ctx(seed, n_iter)
    if eq == "fisher_kpp":
        return _fisher_ctx(seed, n_iter)
    raise ValueError(eq)


def _run_one(seed: int, eq: str, c: float, n_iter: int) -> Dict[str, Any]:
    model, train_fn, eval_fn = _context(eq, seed, n_iter)
    set_seed(seed)
    train_fn(model, c)
    metrics = eval_fn(model)
    l2 = float(metrics["l2_global_t10"])
    return {
        "tag": _c_tag(c),
        "method": "cagrad",
        "cagrad_c": c,
        "l2_global_t10": l2,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--equation", required=True, choices=["burgers", "sharp0.88", "adv_diff_stiff", "fisher_kpp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_iter", type=int, default=None)
    parser.add_argument("--confirm-top", type=int, default=None)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    eq = args.equation
    n_confirm = N_ITER_CONFIRM.get(eq, N_ITER_CONFIRM["burgers"])
    n_screen = N_ITER_SCREEN
    n_iter = int(args.n_iter) if args.n_iter is not None else (n_confirm if args.confirm_top else n_screen)
    confirm_top = args.confirm_top if args.confirm_top is not None else CONFIRM_TOP_CAGRAD

    OUT.mkdir(parents=True, exist_ok=True)
    screen_path = _screen_path(eq, args.seed)
    out_path = screen_path if args.confirm_top is None else _confirm_path(eq, args.seed)
    best_path = _best_path(eq, args.seed)

    if args.fresh and out_path.is_file():
        bak = out_path.with_suffix(out_path.suffix + ".bak")
        out_path.rename(bak)
        print(f"  --fresh: archived {out_path.name}", flush=True)

    if args.confirm_top is not None:
        if not screen_path.is_file():
            raise FileNotFoundError(f"Need CAGrad screen first: {screen_path}")
        prev = json.loads(screen_path.read_text(encoding="utf-8"))
        top_rows = sorted(prev, key=lambda r: r["l2_global_t10"])[:confirm_top]
        grid = [(r["tag"], {"cagrad_c": r["cagrad_c"]}) for r in top_rows if r.get("tag") is not None]
        print(f"  confirm top {len(grid)} from {screen_path.name}", flush=True)
    else:
        grid = [{"cagrad_c": c} for c in CAGRAD_C_GRID]

    rows: List[Dict[str, Any]] = []
    done: set[str] = set()
    if out_path.is_file():
        rows = json.loads(out_path.read_text(encoding="utf-8"))
        done = {r["tag"] for r in rows if r.get("tag")}

    print(
        f"\n=== CAGrad tune | {eq} seed={args.seed} | n_iter={n_iter} | {len(grid)} c values ===\n",
        flush=True,
    )

    for i, item in enumerate(grid):
        if args.confirm_top is not None:
            tag, kw = item
            c = float(kw["cagrad_c"])
        else:
            c = float(item["cagrad_c"])
            tag = _c_tag(c)
        if tag in done:
            print(f"--- [{i+1}/{len(grid)}] {tag} (skip) ---", flush=True)
            continue
        print(f"\n--- [{i+1}/{len(grid)}] c={c:.3f} ---", flush=True)
        row = _run_one(args.seed, eq, c, n_iter)
        rows.append(row)
        rows.sort(key=lambda r: r["l2_global_t10"])
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"  l2={row['l2_global_t10']:.6f}", flush=True)

    rows.sort(key=lambda r: r["l2_global_t10"])
    best = pick_best_row(rows)
    best_path.write_text(
        json.dumps(
            {
                "equation": eq,
                "seed": args.seed,
                "loss_protocol": LOSS_PROTOCOL,
                "phase": f"confirm_{n_iter}" if args.confirm_top else f"screen_{n_iter}",
                "cagrad_c": best["cagrad_c"],
                "best": best,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n=== CAGrad tune done: best c={best['cagrad_c']:.3f} l2={best['l2_global_t10']:.6f} ===", flush=True)
    print(f"Saved → {out_path}", flush=True)
    print(f"Best → {best_path}", flush=True)


if __name__ == "__main__":
    main()
