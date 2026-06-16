#!/usr/bin/env python3
"""Burgers: eval Joint / PCGrad / CAGrad / ACRP, plot x-t heatmap."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from acrptc.config import OptimizerConfig, TrainConfig
from experiments.burgers_sharp import set_seed, train_acrptc, train_cagrad, train_joint, train_pcgrad
from experiments.battle_cli import acrp_ckpt_basename, heatmap_path, heatmap_suptitle, summary_path
from experiments.protocol import EVAL_METHODS, PROTOCOL_VERSION
from experiments.tuned_cagrad import require_tuned_cagrad_c
from experiments.tuned_config import require_tuned_optimizer
from pinn.burgers import (
    BurgersPINN,
    build_coarse_fd_teacher,
    evaluate,
    nu_phys,
)
from viz.heatmaps import save_burgers_battle_heatmap

def _out_dirs(nu_scale: float) -> tuple[Path, Path]:
    tag = "burgers" if abs(nu_scale - 1.0) < 1e-6 else "burgers_sharp"
    out = ROOT / "outputs" / tag
    return out, out / "figures"


def load_or_train(
    name: str,
    cfg: TrainConfig,
    nu: float,
    U,
    x_c,
    t_c,
    out_dir: Path,
    *,
    cagrad_c: float | None = None,
    skip_train: bool,
    force_retrain: bool,
) -> BurgersPINN:
    stem = acrp_ckpt_basename(name)
    ckpt = out_dir / f"{stem}_seed{cfg.seed}.pt"
    model = BurgersPINN(cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)
    if ckpt.is_file() and (skip_train or not force_retrain):
        print(f"  load checkpoint {ckpt}", flush=True)
        data = torch.load(ckpt, map_location=cfg.device, weights_only=False)
        model.load_state_dict(data["model"])
        return model

    set_seed(cfg.seed)
    loss_trace = None
    if name == "joint":
        loss_trace = train_joint(model, cfg, nu, U, x_c, t_c)
    elif name == "pcgrad":
        loss_trace = train_pcgrad(model, cfg, nu, U, x_c, t_c)
    elif name == "cagrad":
        loss_trace = train_cagrad(model, cfg, nu, U, x_c, t_c, c=cagrad_c)
    elif name == "acrp":
        loss_trace = train_acrptc(model, cfg, nu, U, x_c, t_c)
    else:
        raise ValueError(name)
    metrics = evaluate(model, nu, cfg.device)
    torch.save(
        {"model": model.state_dict(), "cfg": asdict(cfg), "metrics": metrics, "loss_trace": loss_trace},
        ckpt,
    )
    print(f"  {name} l2_global_t10 = {metrics['l2_global_t10']:.6f}", flush=True)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_iter", type=int, default=20000)
    parser.add_argument("--skip-train", action="store_true", help="use existing checkpoints only")
    parser.add_argument("--force-retrain", action="store_true", help="retrain even if checkpoint exists")
    parser.add_argument("--nu-scale", type=float, default=1.0, help="1.0=main burgers; 0.88=sharp")
    args = parser.parse_args()

    out_dir, fig_dir = _out_dirs(args.nu_scale)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(seed=args.seed, n_iter=args.n_iter)
    eq_tag = "burgers" if abs(args.nu_scale - 1.0) < 1e-6 else f"sharp{args.nu_scale:.2f}"
    nu = nu_phys() * float(args.nu_scale)
    x_c, t_c, U = build_coarse_fd_teacher(nu, cfg.nx_coarse, cfg.nt_coarse)

    metrics: dict[str, dict] = {}
    models: dict[str, BurgersPINN] = {}

    for name in EVAL_METHODS:
        run_cfg = deepcopy(cfg)
        if name == "acrp":
            run_cfg.optimizer = require_tuned_optimizer(eq_tag, args.seed)
            print("  acrp_conflict_gate=on", flush=True)
        else:
            run_cfg.optimizer = OptimizerConfig()
        cagrad_c = require_tuned_cagrad_c(eq_tag, args.seed) if name == "cagrad" else None
        print(f"\n=== {name.upper()} (nu={nu:.6f}, {args.n_iter} steps) ===", flush=True)
        models[name] = load_or_train(
            name,
            run_cfg,
            nu,
            U,
            x_c,
            t_c,
            out_dir,
            cagrad_c=cagrad_c,
            skip_train=args.skip_train,
            force_retrain=args.force_retrain,
        )
        metrics[name] = evaluate(models[name], nu, cfg.device)

    eq = "Burgers" if abs(args.nu_scale - 1.0) < 1e-6 else f"Burgers sharp ν×{args.nu_scale:.2f}"
    hm_path = heatmap_path(fig_dir, args.seed)
    title = heatmap_suptitle(
        eq,
        args.seed,
        metrics["pcgrad"]["l2_global_t10"],
        metrics["acrp"]["l2_global_t10"],
        detail=f"ν={nu:.4e}",
    )
    save_burgers_battle_heatmap(models["pcgrad"], models["acrp"], nu, hm_path, title)

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "nu": nu,
        "nu_scale": args.nu_scale,
        "n_iter": args.n_iter,
        "seed": args.seed,
        "cagrad_c": require_tuned_cagrad_c(eq_tag, args.seed),
        "acrp_conflict_gate": True,
        "joint": metrics["joint"],
        "pcgrad": metrics["pcgrad"],
        "cagrad": metrics["cagrad"],
        "acrp": metrics["acrp"],
        "heatmap": str(hm_path.resolve()),
    }
    sp = summary_path(out_dir, args.seed)
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  summary → {sp.resolve()}", flush=True)

    print("\n--- Results (l2_global_t10) ---")
    for name in EVAL_METHODS:
        print(f"  {name:8s} {metrics[name]['l2_global_t10']:.6f}")
    for base in ("joint", "pcgrad", "cagrad"):
        ratio = metrics[base]["l2_global_t10"] / max(metrics["acrp"]["l2_global_t10"], 1e-12)
        print(f"  ACRP vs {base}: {ratio:.3f}× (>{1.0:.1f} = WIN)")
    print(f"  heatmap → {hm_path.resolve()}")


if __name__ == "__main__":
    main()
