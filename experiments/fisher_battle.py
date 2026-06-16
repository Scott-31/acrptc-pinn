#!/usr/bin/env python3
"""Fisher–KPP: train ACRP vs PCGrad, plot x-t heatmap."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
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
from pinn.fisher_kpp import (
    FisherPINN,
    FisherTrainConfig,
    build_coarse_teacher,
    evaluate,
    fisher_pde_residual,
    sample_collocation,
    total_bc_loss,
)
from viz.heatmaps import save_scalar_battle_heatmap, plain_predict_grid

OUT = ROOT / "outputs" / "fisher_kpp"
FIG = OUT / "figures"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_seed_lock(seed: int) -> bool:
    lock = OUT / f".battle_running_seed{seed}.pid"
    if lock.is_file():
        try:
            old = int(lock.read_text(encoding="utf-8").strip())
            if old != os.getpid() and _pid_alive(old):
                print(f"  [lock] seed {seed} battle already running pid={old}, skip", flush=True)
                return False
        except ValueError:
            pass
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return True


def release_seed_lock(seed: int) -> None:
    lock = OUT / f".battle_running_seed{seed}.pid"
    if lock.is_file():
        try:
            if int(lock.read_text(encoding="utf-8").strip()) == os.getpid():
                lock.unlink(missing_ok=True)
        except ValueError:
            lock.unlink(missing_ok=True)


def _losses(model, cfg: FisherTrainConfig, b):
    x_pde = b.x_pde.clone().requires_grad_(True)
    lpde = fisher_pde_residual(model, x_pde, b.t_pde, cfg.D_coef, cfg.r_coef)
    lbc = cfg.lambda_bc * total_bc_loss(model, b.x_ic, b.t_left, b.t_right)
    return lpde, lbc


def train_joint(model, cfg: FisherTrainConfig, U, x_c, t_c):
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


def train_cagrad(model, cfg: FisherTrainConfig, U, x_c, t_c, *, c: float = CAGRAD_C):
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


def train_acrp(model, cfg: FisherTrainConfig, opt_cfg: OptimizerConfig, U, x_c, t_c):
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
                f"cos_pb={stats['cos_pde_bc']:.3f}  β={stats['acrp_beta']:.3f}",
                flush=True,
            )
    return trace.to_dict()


def train_pcgrad(model, cfg: FisherTrainConfig, opt_cfg: OptimizerConfig, U, x_c, t_c):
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
    cfg: FisherTrainConfig,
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
    model = FisherPINN(cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)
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
    parser.add_argument("--n_iter", type=int, default=16000)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if not acquire_seed_lock(args.seed):
        return

    try:
        _run_battle(args)
    finally:
        release_seed_lock(args.seed)


def _run_battle(args: argparse.Namespace) -> None:
    cfg = FisherTrainConfig(seed=args.seed, n_iter=args.n_iter)
    x_c, t_c, U = build_coarse_teacher(cfg.D_coef, cfg.r_coef, cfg.nx_coarse, cfg.nt_coarse)

    metrics: dict[str, dict] = {}
    models: dict[str, FisherPINN] = {}

    for name in EVAL_METHODS:
        opt_cfg = require_tuned_optimizer("fisher_kpp", args.seed) if name == "acrp" else OptimizerConfig()
        cagrad_c = require_tuned_cagrad_c("fisher_kpp", args.seed) if name == "cagrad" else None
        if name == "acrp":
            print("  acrp_conflict_gate=on", flush=True)
        print(f"\n=== Fisher–KPP | {name.upper()} ({args.n_iter} steps) ===", flush=True)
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
        from pinn.fisher_kpp import fisher_fd_dirichlet

        return fisher_fd_dirichlet(float(tv), 801, cfg.D_coef, cfg.r_coef)

    hm_path = heatmap_path(FIG, args.seed)
    title = heatmap_suptitle(
        "Fisher–KPP",
        args.seed,
        metrics["pcgrad"]["l2_global_t10"],
        metrics["acrp"]["l2_global_t10"],
        detail=f"D={cfg.D_coef}, r={cfg.r_coef}",
    )
    save_scalar_battle_heatmap(models["pcgrad"], models["acrp"], fd_at_T, plain_predict_grid, hm_path, title)

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "equation": "fisher_kpp",
        "n_iter": args.n_iter,
        "seed": args.seed,
        "cagrad_c": require_tuned_cagrad_c("fisher_kpp", args.seed),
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
