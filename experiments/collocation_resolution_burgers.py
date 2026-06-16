#!/usr/bin/env python3
"""Burgers seed 42: error vs PDE collocation count (joint / PCGrad / ACRP)."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from acrptc.config import OptimizerConfig, TrainConfig
from experiments.burgers_sharp import set_seed, train_acrptc, train_joint, train_pcgrad
from experiments.tuned_config import require_tuned_optimizer
from pinn.burgers import BurgersPINN, build_coarse_fd_teacher, evaluate, nu_phys

OUT = ROOT / "outputs" / "collocation_resolution"
N_PDE_LEVELS = (500, 1000, 2000, 4000)
METHODS = ("joint", "pcgrad", "acrp")
SEED = 42
N_ITER = 10_000


def _train_one(method: str, cfg: TrainConfig, nu: float, U, x_c, t_c) -> float:
    set_seed(cfg.seed)
    model = BurgersPINN(cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)
    if method == "joint":
        train_joint(model, cfg, nu, U, x_c, t_c)
    elif method == "pcgrad":
        train_pcgrad(model, cfg, nu, U, x_c, t_c)
    elif method == "acrp":
        train_acrptc(model, cfg, nu, U, x_c, t_c)
    else:
        raise ValueError(method)
    return float(evaluate(model, nu, cfg.device)["l2_global_t10"])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    nu = nu_phys()
    rows: list[dict] = []
    for n_pde in N_PDE_LEVELS:
        n_ic = max(50, n_pde // 10)
        n_bc = max(25, n_pde // 20)
        cfg = TrainConfig(seed=SEED, n_iter=N_ITER, n_pde=n_pde, n_ic=n_ic, n_bc_half=n_bc)
        x_c, t_c, U = build_coarse_fd_teacher(nu, cfg.nx_coarse, cfg.nt_coarse)
        row: dict = {"n_pde": n_pde, "n_ic": n_ic, "methods": {}}
        for method in METHODS:
            run_cfg = deepcopy(cfg)
            if method == "acrp":
                run_cfg.optimizer = require_tuned_optimizer("burgers", SEED)
            else:
                run_cfg.optimizer = OptimizerConfig()
            print(f"n_pde={n_pde} {method} ...", flush=True)
            err = _train_one(method, run_cfg, nu, U, x_c, t_c)
            row["methods"][method] = err
            print(f"  l2_global_t10={err:.6e}", flush=True)
        rows.append(row)
    payload = {
        "equation": "burgers",
        "seed": SEED,
        "n_iter": N_ITER,
        "nu": nu,
        "levels": rows,
    }
    out_json = OUT / "burgers_seed42.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
