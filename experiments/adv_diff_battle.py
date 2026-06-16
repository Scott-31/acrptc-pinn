#!/usr/bin/env python3
"""Adv-diff stiff: train ACRP vs PCGrad, plot x-t heatmap."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from acrptc.config import OptimizerConfig
from acrptc.optimizer import ACRPTCOptimizer
from baselines.cagrad import CAGRAD_C, cagrad_step
from baselines.joint import joint_step
from baselines.pcgrad import pcgrad_step
from experiments.burgers_sharp import set_seed
from experiments.loss_trace import LossTrace
from experiments.battle_cli import acrp_ckpt_basename, heatmap_path, heatmap_suptitle, summary_path
from experiments.protocol import EVAL_METHODS, PROTOCOL_VERSION
from experiments.tuned_cagrad import require_tuned_cagrad_c
from experiments.tuned_config import require_tuned_optimizer
from pinn.adv_diff import (
    AdvDiffPINN,
    AdvDiffTrainConfig,
    advdiff_pde_residual,
    build_coarse_teacher,
    evaluate,
    sample_collocation,
    total_bc_loss,
)
from viz.heatmaps import save_scalar_battle_heatmap, u_phys_predict_grid

OUT = ROOT / "outputs" / "adv_diff_stiff"
FIG = OUT / "figures"


def _losses(model, cfg: AdvDiffTrainConfig, b):
    x_pde = b.x_pde.clone().requires_grad_(True)
    lpde = advdiff_pde_residual(model, x_pde, b.t_pde, cfg.c_adv, cfg.nu_adv)
    lbc = cfg.lambda_bc * total_bc_loss(model, b.x_ic, b.t_left, b.t_right, cfg.ic_x0, cfg.ic_sigma)
    return lpde, lbc


def train_joint(model, cfg: AdvDiffTrainConfig, U, x_c, t_c):
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    params = list(model.parameters())
    trace = LossTrace(stride=200)
    for it in range(cfg.n_iter):
        b = sample_collocation(cfg)
        lpde, lbc = _losses(model, cfg, b)
        joint_step(opt, params, [lpde, lbc])
        trace.log(it, lpde.item(), lbc.item(), cfg.n_iter)
        if (it + 1) % 4000 == 0:
            print(f"[Joint] {it+1}/{cfg.n_iter}  L_pde={lpde.item():.4e}", flush=True)
    return trace.to_dict()


def train_cagrad(model, cfg: AdvDiffTrainConfig, U, x_c, t_c, *, c: float = CAGRAD_C):
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    params = list(model.parameters())
    trace = LossTrace(stride=200)
    for it in range(cfg.n_iter):
        b = sample_collocation(cfg)
        lpde, lbc = _losses(model, cfg, b)
        cagrad_step(opt, params, [lpde, lbc], c=c)
        trace.log(it, lpde.item(), lbc.item(), cfg.n_iter)
        if (it + 1) % 4000 == 0:
            print(f"[CAGrad] {it+1}/{cfg.n_iter}  L_pde={lpde.item():.4e}", flush=True)
    return trace.to_dict()


def train_acrp(model, cfg: AdvDiffTrainConfig, opt_cfg: OptimizerConfig, U, x_c, t_c):
    opt = ACRPTCOptimizer(model.parameters(), lr=cfg.lr)
    skw = opt_cfg.step_kwargs()
    trace = LossTrace(stride=200)
    for it in range(cfg.n_iter):
        b = sample_collocation(cfg)
        lpde, lbc = _losses(model, cfg, b)
        stats = opt.step(lpde, lbc, **skw)
        trace.log(
            it,
            lpde.item(),
            lbc.item(),
            cfg.n_iter,
            cos_pde_bc=float(stats["cos_pde_bc"]),
            acrp_beta=float(stats["acrp_beta"]),
        )
        if (it + 1) % 4000 == 0:
            print(
                f"[ACRP] {it+1}/{cfg.n_iter}  L_pde={lpde.item():.4e}  "
                f"cos_pb={stats['cos_pde_bc']:.3f}  β={stats['acrp_beta']:.3f}  "
                f"perp={stats['acrp_perp_ratio']:.2f}",
                flush=True,
            )
    return trace.to_dict()


def train_pcgrad(model, cfg: AdvDiffTrainConfig, opt_cfg: OptimizerConfig, U, x_c, t_c):
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    trace = LossTrace(stride=200)
    for it in range(cfg.n_iter):
        b = sample_collocation(cfg)
        lpde, lbc = _losses(model, cfg, b)
        pcgrad_step(opt, list(model.parameters()), [lpde, lbc])
        trace.log(it, lpde.item(), lbc.item(), cfg.n_iter)
        if (it + 1) % 4000 == 0:
            print(f"[PCGrad] {it+1}/{cfg.n_iter}  L_pde={lpde.item():.4e}", flush=True)
    return trace.to_dict()


def load_or_train(
    name: str,
    cfg: AdvDiffTrainConfig,
    opt_cfg: OptimizerConfig,
    U,
    x_c,
    t_c,
    *,
    cagrad_c: float | None = None,
    skip_train: bool,
    force_retrain: bool,
):
    stem = acrp_ckpt_basename(name)
    ckpt = OUT / f"{stem}_seed{cfg.seed}.pt"
    model = AdvDiffPINN(cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)
    if ckpt.is_file() and (skip_train or not force_retrain):
        print(f"  load checkpoint {ckpt}", flush=True)
        data = torch.load(ckpt, map_location=cfg.device, weights_only=False)
        model.load_state_dict(data["model"])
        return model
    set_seed(cfg.seed)
    loss_trace = None
    if name == "joint":
        loss_trace = train_joint(model, cfg, U, x_c, t_c)
    elif name == "pcgrad":
        loss_trace = train_pcgrad(model, cfg, opt_cfg, U, x_c, t_c)
    elif name == "cagrad":
        loss_trace = train_cagrad(model, cfg, U, x_c, t_c, c=cagrad_c)
    elif name == "acrp":
        loss_trace = train_acrp(model, cfg, opt_cfg, U, x_c, t_c)
    else:
        raise ValueError(name)
    metrics = evaluate(model, cfg)
    torch.save(
        {"model": model.state_dict(), "cfg": asdict(cfg), "metrics": metrics, "loss_trace": loss_trace},
        ckpt,
    )
    print(f"  {name} l2_global_t10 = {metrics['l2_global_t10']:.6f}", flush=True)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_iter", type=int, default=31000)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    cfg = AdvDiffTrainConfig(seed=args.seed, n_iter=args.n_iter)
    x_c, t_c, U = build_coarse_teacher(cfg.c_adv, cfg.nu_adv, cfg.ic_x0, cfg.ic_sigma, cfg.nx_coarse, cfg.nt_coarse)

    pe = abs(cfg.c_adv) * 2.0 / (cfg.nu_adv + 1e-18)
    metrics: dict[str, dict] = {}
    models: dict[str, AdvDiffPINN] = {}

    for name in EVAL_METHODS:
        opt_cfg = require_tuned_optimizer("adv_diff_stiff", args.seed) if name == "acrp" else OptimizerConfig()
        cagrad_c = require_tuned_cagrad_c("adv_diff_stiff", args.seed) if name == "cagrad" else None
        if name == "acrp":
            print("  acrp_conflict_gate=on", flush=True)
        print(f"\n=== Adv-diff stiff Pe≈{pe:.1f} | {name.upper()} ({args.n_iter} steps) ===", flush=True)
        models[name] = load_or_train(
            name,
            cfg,
            opt_cfg,
            U,
            x_c,
            t_c,
            cagrad_c=cagrad_c,
            skip_train=args.skip_train,
            force_retrain=args.force_retrain,
        )
        metrics[name] = evaluate(models[name], cfg)

    def fd_at_T(tv: float):
        from pinn.adv_diff import advdiff_fd_dirichlet

        return advdiff_fd_dirichlet(float(tv), 801, cfg.c_adv, cfg.nu_adv, cfg.ic_x0, cfg.ic_sigma)

    hm_path = heatmap_path(FIG, args.seed)
    title = heatmap_suptitle(
        "Adv-diff stiff",
        args.seed,
        metrics["pcgrad"]["l2_global_t10"],
        metrics["acrp"]["l2_global_t10"],
        detail=f"c={cfg.c_adv}, ν={cfg.nu_adv}",
    )
    save_scalar_battle_heatmap(models["pcgrad"], models["acrp"], fd_at_T, u_phys_predict_grid, hm_path, title)

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "equation": "adv_diff_stiff",
        "c_adv": cfg.c_adv,
        "nu_adv": cfg.nu_adv,
        "n_iter": args.n_iter,
        "seed": args.seed,
        "cagrad_c": require_tuned_cagrad_c("adv_diff_stiff", args.seed),
        "acrp_conflict_gate": True,
        "joint": metrics["joint"],
        "pcgrad": metrics["pcgrad"],
        "cagrad": metrics["cagrad"],
        "acrp": metrics["acrp"],
        "heatmap": str(hm_path.resolve()),
    }
    sp = summary_path(OUT, args.seed)
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  summary → {sp.resolve()}", flush=True)

    print("\n--- Results (l2_global_t10) ---")
    for name in EVAL_METHODS:
        print(f"  {name:8s} {metrics[name]['l2_global_t10']:.6f}")
    for base in ("joint", "pcgrad", "cagrad"):
        ratio = metrics[base]["l2_global_t10"] / max(metrics["acrp"]["l2_global_t10"], 1e-12)
        print(f"  ACRP vs {base}: {ratio:.3f}×")
    print(f"  heatmap → {hm_path.resolve()}")


if __name__ == "__main__":
    main()
