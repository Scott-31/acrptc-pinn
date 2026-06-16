#!/usr/bin/env python3
"""Per-seed Burgers ACRP tune (optimal beta* + conflict gate)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from acrptc.config import OptimizerConfig, TrainConfig
from experiments.battle_cli import TUNE_SUFFIX
from experiments.burgers_sharp import set_seed, train_acrptc, train_pcgrad
from experiments.optimal_only_grid import optimal_only_grid, week_push_grid
from experiments.tune_select import pick_best_row, pick_confirm_grid
from pinn.burgers import BurgersPINN, build_coarse_fd_teacher, evaluate, nu_phys

OUT = ROOT / "outputs" / "tune_acrp"
N_ITER = 20000
LOSS_PROTOCOL = "pde_bc_only"


def tag_from_kw(kw: Dict[str, Any]) -> str:
    parts = []
    for k, v in kw.items():
        if v is None:
            parts.append(f"{k[:3]}N")
        else:
            parts.append(f"{k[:3]}{v}".replace(".", "p"))
    return "_".join(parts)


def optimizer_from_kw(kw: Dict[str, Any]) -> OptimizerConfig:
    opt = OptimizerConfig(acrp_conflict_gate=True)
    opt.acrp_delta = float(kw.get("acrp_delta", opt.acrp_delta))
    opt.parallel_rho = kw.get("parallel_rho", opt.parallel_rho)
    opt.perp_rho = kw.get("perp_rho", opt.perp_rho)
    opt.acrp_ema_decay = float(kw.get("acrp_ema_decay", opt.acrp_ema_decay))
    return opt


def pcgrad_bar(seed: int, nu: float, n_iter: int, *, refresh: bool = False) -> float:
    path = OUT / f"pcgrad_bar_burgers_seed{seed}_{LOSS_PROTOCOL}.json"
    if not refresh and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            data.get("n_iter") == n_iter
            and data.get("seed") == seed
            and data.get("loss_protocol") == LOSS_PROTOCOL
        ):
            return float(data["l2_global_t10"])
    cfg = TrainConfig(seed=seed, n_iter=n_iter)
    x_c, t_c, U = build_coarse_fd_teacher(nu, cfg.nx_coarse, cfg.nt_coarse)
    model = BurgersPINN(cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)
    set_seed(seed)
    train_pcgrad(model, cfg, nu, U, x_c, t_c)
    l2 = float(evaluate(model, nu, cfg.device)["l2_global_t10"])
    path.write_text(
        json.dumps(
            {
                "equation": "burgers",
                "seed": seed,
                "n_iter": n_iter,
                "loss_protocol": LOSS_PROTOCOL,
                "l2_global_t10": l2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  PCGrad bar seed={seed} l2={l2:.6f}", flush=True)
    return l2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_iter", type=int, default=N_ITER)
    parser.add_argument("--confirm-top", type=int, default=None, help="confirm top-N from screen @ --n_iter")
    parser.add_argument("--fresh", action="store_true", help="discard cached tune rows and refresh PCGrad bar")
    parser.add_argument("--fast", action="store_true", help="week push: 30-config grid")
    parser.add_argument("--full-grid", action="store_true", help="expanded delta/rho grid (rescue)")
    args = parser.parse_args()
    n_iter = int(args.n_iter)

    OUT.mkdir(parents=True, exist_ok=True)
    eq = "burgers"
    nu = nu_phys()
    screen_path = OUT / f"screen_{eq}_seed{args.seed}{TUNE_SUFFIX}.json"
    out_path = screen_path if args.confirm_top is None else OUT / f"confirm_{eq}_seed{args.seed}{TUNE_SUFFIX}.json"

    if args.fresh and out_path.is_file():
        bak = out_path.with_suffix(out_path.suffix + ".bak")
        out_path.rename(bak)
        print(f"  --fresh: archived {out_path.name}", flush=True)

    if args.confirm_top is not None:
        if not screen_path.is_file():
            raise FileNotFoundError(f"Need screen first: {screen_path}")
        prev = json.loads(screen_path.read_text(encoding="utf-8"))
        grid = pick_confirm_grid(prev, args.confirm_top)
        print(f"  confirm top {len(grid)} from {screen_path.name} (winners first)", flush=True)
    else:
        if args.fast:
            grid = week_push_grid()
        elif args.full_grid:
            grid = optimal_only_grid(compact=False)
        else:
            grid = optimal_only_grid()

    bar = pcgrad_bar(args.seed, nu, n_iter, refresh=args.fresh)
    best_path = OUT / f"best_{eq}_seed{args.seed}{TUNE_SUFFIX}.json"

    rows: List[Dict[str, Any]] = []
    done: set[str] = set()
    if out_path.is_file():
        rows = json.loads(out_path.read_text(encoding="utf-8"))
        done = {r["tag"] for r in rows if r.get("tag")}

    print(
        f"\n=== burgers per-seed tune | seed={args.seed} | n_iter={n_iter} | "
        f"bar={bar:.6f} | {len(grid)} cfgs ===\n",
        flush=True,
    )
    x_c, t_c, U = build_coarse_fd_teacher(nu, TrainConfig().nx_coarse, TrainConfig().nt_coarse)

    for i, item in enumerate(grid):
        if args.confirm_top is not None:
            tag, kw = item
        else:
            kw = item
            tag = tag_from_kw(kw)
        if tag in done:
            print(f"--- [{i+1}/{len(grid)}] {tag} (skip) ---", flush=True)
            continue
        print(f"\n--- [{i+1}/{len(grid)}] {tag} ---", flush=True)
        cfg = TrainConfig(seed=args.seed, n_iter=n_iter)
        cfg.optimizer = optimizer_from_kw(kw)
        model = BurgersPINN(cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)
        set_seed(args.seed)
        train_acrptc(model, cfg, nu, U, x_c, t_c)
        metrics = evaluate(model, nu, cfg.device)
        l2 = metrics["l2_global_t10"]
        row = {
            "tag": tag,
            "method": "acrp",
            "l2_global_t10": l2,
            "beats_pcgrad": l2 < bar,
            "ratio_vs_pcgrad": l2 / bar,
            "metrics": metrics,
            "optimizer": asdict(cfg.optimizer),
        }
        print(f"  l2={l2:.6f} vs bar={bar:.6f} ratio={row['ratio_vs_pcgrad']:.3f}", flush=True)
        rows.append(row)
        rows.sort(key=lambda r: r["l2_global_t10"])
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    rows.sort(key=lambda r: r["l2_global_t10"])
    best = pick_best_row(rows)
    best_path.write_text(
        json.dumps(
            {
                "equation": eq,
                "seed": args.seed,
                "pcgrad_bar": bar,
                "phase": f"confirm_{n_iter}" if args.confirm_top else f"screen_{n_iter}",
                "best": best,
                "optimizer_recommended": best["optimizer"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    n_win = sum(1 for r in rows if r["beats_pcgrad"])
    print(f"\n=== done: {n_win}/{len(rows)} beat PCGrad bar ===", flush=True)
    print(f"Best: {best['tag']}  l2={best['l2_global_t10']:.6f}", flush=True)
    print(f"Saved → {out_path}", flush=True)
    print(f"Best cfg → {best_path}", flush=True)


if __name__ == "__main__":
    main()
