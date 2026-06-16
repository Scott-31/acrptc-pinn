#!/usr/bin/env python3
"""Shared Burgers training loops (ACRP vs PCGrad) for tune and eval scripts."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from acrptc.config import TrainConfig
from acrptc.optimizer import ACRPTCOptimizer
from baselines.cagrad import cagrad_step
from baselines.joint import joint_step
from baselines.pcgrad import pcgrad_step
from experiments.loss_trace import LossTrace
from experiments.protocol import CAGRAD_C
from pinn.burgers import (
    burgers_pde_residual,
    sample_batch,
    total_bc_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_acrptc(model, cfg: TrainConfig, nu, U, x_c, t_c):
    opt_cfg = cfg.optimizer
    opt = ACRPTCOptimizer(model.parameters(), lr=cfg.lr)
    skw = opt_cfg.step_kwargs()
    trace = LossTrace(stride=200)

    for it in range(cfg.n_iter):
        b = sample_batch(cfg)
        x_pde = b.x_pde.clone().requires_grad_(True)
        lpde = burgers_pde_residual(model, x_pde, b.t_pde, nu)
        lbc = total_bc_loss(model, b.x_ic, b.t_left, b.t_right)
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
                f"cos_pb={stats['cos_pde_bc']:.3f}  "
                f"pde_in={stats['pde_inner_ratio']:.3f}  β={stats['acrp_beta']:.3f}  "
                f"perp={stats['acrp_perp_ratio']:.2f}"
            )
    return trace.to_dict()


def train_joint(model, cfg: TrainConfig, nu, U, x_c, t_c):
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    params = list(model.parameters())
    trace = LossTrace(stride=200)
    for it in range(cfg.n_iter):
        b = sample_batch(cfg)
        x_pde = b.x_pde.clone().requires_grad_(True)
        lpde = burgers_pde_residual(model, x_pde, b.t_pde, nu)
        lbc = total_bc_loss(model, b.x_ic, b.t_left, b.t_right)
        joint_step(opt, params, [lpde, lbc])
        trace.log(it, lpde.item(), lbc.item(), cfg.n_iter)
        if (it + 1) % 4000 == 0:
            print(f"[Joint] {it+1}/{cfg.n_iter}  L_pde={lpde.item():.4e}", flush=True)
    return trace.to_dict()


def train_cagrad(model, cfg: TrainConfig, nu, U, x_c, t_c, *, c: float = CAGRAD_C):
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    params = list(model.parameters())
    trace = LossTrace(stride=200)
    for it in range(cfg.n_iter):
        b = sample_batch(cfg)
        x_pde = b.x_pde.clone().requires_grad_(True)
        lpde = burgers_pde_residual(model, x_pde, b.t_pde, nu)
        lbc = total_bc_loss(model, b.x_ic, b.t_left, b.t_right)
        cagrad_step(opt, params, [lpde, lbc], c=c)
        trace.log(it, lpde.item(), lbc.item(), cfg.n_iter)
        if (it + 1) % 4000 == 0:
            print(f"[CAGrad] {it+1}/{cfg.n_iter}  L_pde={lpde.item():.4e}", flush=True)
    return trace.to_dict()


def train_pcgrad(model, cfg: TrainConfig, nu, U, x_c, t_c):
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    trace = LossTrace(stride=200)

    for it in range(cfg.n_iter):
        b = sample_batch(cfg)
        x_pde = b.x_pde.clone().requires_grad_(True)
        lpde = burgers_pde_residual(model, x_pde, b.t_pde, nu)
        lbc = total_bc_loss(model, b.x_ic, b.t_left, b.t_right)
        pcgrad_step(opt, list(model.parameters()), [lpde, lbc])
        trace.log(it, lpde.item(), lbc.item(), cfg.n_iter)
        if (it + 1) % 4000 == 0:
            print(f"[PCGrad] {it+1}/{cfg.n_iter}  L_pde={lpde.item():.4e}")
    return trace.to_dict()
