#!/usr/bin/env python3
"""Tune ACRP optimal on adv_diff_stiff / fisher_kpp; screen then confirm."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from acrptc.config import OptimizerConfig
from experiments.battle_cli import TUNE_SUFFIX
from experiments.optimal_only_grid import optimal_only_grid
from experiments.protocol import CONFIRM_TOP
from acrptc.config import OptimizerConfig as _OptimizerConfig
from experiments.adv_diff_battle import train_acrp as adv_train_acrp
from experiments.adv_diff_battle import train_pcgrad as adv_train_pcgrad
from experiments.burgers_sharp import set_seed
from experiments.fisher_battle import train_acrp as fisher_train_acrp
from experiments.fisher_battle import train_pcgrad as fisher_train_pcgrad
from pinn.adv_diff import AdvDiffPINN, AdvDiffTrainConfig, build_coarse_teacher as adv_teacher, evaluate as adv_eval
from pinn.fisher_kpp import FisherPINN, FisherTrainConfig, build_coarse_teacher as fisher_teacher, evaluate as fisher_eval

OUT = ROOT / "outputs" / "tune_acrp"

EQUATION_SPECS = {
    "adv_diff_stiff": {
        "train_config": AdvDiffTrainConfig,
        "model_class": AdvDiffPINN,
        "build_teacher": lambda cfg: adv_teacher(cfg.c_adv, cfg.nu_adv, cfg.ic_x0, cfg.ic_sigma, cfg.nx_coarse, cfg.nt_coarse),
        "evaluate": adv_eval,
        "default_opt": _OptimizerConfig,
        "train_acrp": adv_train_acrp,
        "train_pcgrad": adv_train_pcgrad,
        "n_iter_screen": 8000,
        "n_iter_confirm": 31000,
    },
    "fisher_kpp": {
        "train_config": FisherTrainConfig,
        "model_class": FisherPINN,
        "build_teacher": lambda cfg: fisher_teacher(cfg.D_coef, cfg.r_coef, cfg.nx_coarse, cfg.nt_coarse),
        "evaluate": fisher_eval,
        "default_opt": _OptimizerConfig,
        "train_acrp": fisher_train_acrp,
        "train_pcgrad": fisher_train_pcgrad,
        "n_iter_screen": 8000,
        "n_iter_confirm": 16000,
    },
}


def tag_from_kw(kw: Dict[str, Any]) -> str:
    parts = []
    for k, v in kw.items():
        if v is None:
            parts.append(f"{k[:3]}N")
        else:
            parts.append(f"{k[:3]}{v}".replace(".", "p"))
    return "_".join(parts)


LOSS_PROTOCOL = "pde_bc_only"


def pcgrad_bar_path(eq: str, seed: int) -> Path:
    return OUT / f"pcgrad_bar_{eq}_seed{seed}_{LOSS_PROTOCOL}.json"


def load_or_run_pcgrad_bar(
    eq: str,
    seed: int,
    n_iter: int,
    spec: dict,
) -> float:
    path = pcgrad_bar_path(eq, seed)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            data.get("n_iter") == n_iter
            and data.get("seed") == seed
            and data.get("loss_protocol") == LOSS_PROTOCOL
        ):
            return float(data["l2_global_t10"])

    print(f"\n=== PCGrad bar ({eq}, n_iter={n_iter}) ===\n", flush=True)
    cfg = spec["train_config"](seed=seed, n_iter=n_iter)
    x_c, t_c, U = spec["build_teacher"](cfg)
    model = spec["model_class"](cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)
    opt_cfg = spec["default_opt"]()
    set_seed(seed)
    spec["train_pcgrad"](model, cfg, opt_cfg, U, x_c, t_c)
    metrics = spec["evaluate"](model, cfg)
    l2 = float(metrics["l2_global_t10"])
    path.write_text(
        json.dumps(
            {
                "equation": eq,
                "seed": seed,
                "n_iter": n_iter,
                "loss_protocol": LOSS_PROTOCOL,
                "l2_global_t10": l2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  PCGrad bar l2_global_t10 = {l2:.6f}  →  {path}", flush=True)
    return l2


def run_one(
    eq: str,
    spec: dict,
    cfg,
    opt_cfg: OptimizerConfig,
    U,
    x_c,
    t_c,
    tag: str,
    *,
    method: str,
    pcgrad_bar: float,
) -> Dict[str, Any]:
    model = spec["model_class"](cfg.hidden_layers, cfg.hidden_dim).to(cfg.device)
    set_seed(cfg.seed)
    if method == "pcgrad":
        spec["train_pcgrad"](model, cfg, opt_cfg, U, x_c, t_c)
    else:
        spec["train_acrp"](model, cfg, opt_cfg, U, x_c, t_c)
    metrics = spec["evaluate"](model, cfg)
    l2 = metrics["l2_global_t10"]
    row = {
        "tag": tag,
        "method": method,
        "l2_global_t10": l2,
        "beats_pcgrad": l2 < pcgrad_bar,
        "ratio_vs_pcgrad": l2 / pcgrad_bar,
        "metrics": metrics,
        "optimizer": asdict(opt_cfg) if method == "acrp" else asdict(spec["default_opt"]()),
    }
    print(
        f"  [{tag}] l2_global_t10={l2:.6f}  vs PCGrad={pcgrad_bar:.6f}  ratio={row['ratio_vs_pcgrad']:.3f}",
        flush=True,
    )
    return row


def optimizer_from_kw(kw: Dict[str, Any], default: OptimizerConfig) -> OptimizerConfig:
    opt = OptimizerConfig()
    for k, v in default.__dict__.items():
        setattr(opt, k, v)
    opt.acrp_conflict_gate = True
    opt.acrp_delta = float(kw.get("acrp_delta", opt.acrp_delta))
    opt.parallel_rho = kw.get("parallel_rho", opt.parallel_rho)
    opt.perp_rho = kw.get("perp_rho", opt.perp_rho)
    opt.acrp_ema_decay = float(kw.get("acrp_ema_decay", opt.acrp_ema_decay))
    return opt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--equation", choices=sorted(EQUATION_SPECS.keys()), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase", choices=["screen", "confirm"], default="screen")
    parser.add_argument("--n_iter", type=int, default=None)
    parser.add_argument("--top", type=int, default=6)
    parser.add_argument("--full-grid", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Discard cached screen/confirm rows before run")
    parser.add_argument("--fast", action="store_true", help="week push: 30-config grid")
    args = parser.parse_args()

    eq = args.equation
    spec = EQUATION_SPECS[eq]
    OUT.mkdir(parents=True, exist_ok=True)

    n_screen = spec["n_iter_screen"] if args.n_iter is None else args.n_iter
    n_confirm = spec["n_iter_confirm"] if args.n_iter is None else args.n_iter

    if args.phase == "confirm":
        screen_path = OUT / f"screen_{eq}_seed{args.seed}{TUNE_SUFFIX}.json"
        if not screen_path.is_file():
            raise FileNotFoundError(f"Run screen first: {screen_path}")
        from experiments.tune_select import pick_confirm_rows

        rows_in = json.loads(screen_path.read_text(encoding="utf-8"))
        acrp_rows = [r for r in rows_in if r.get("method", "acrp") == "acrp"]
        candidates = pick_confirm_rows(acrp_rows, args.top)
        n_iter = n_confirm
        out_name = f"confirm_{eq}_seed{args.seed}{TUNE_SUFFIX}.json"
        if args.fresh:
            confirm_path = OUT / out_name
            if confirm_path.is_file():
                backup = confirm_path.with_suffix(confirm_path.suffix + ".bak")
                confirm_path.rename(backup)
                print(f"  --fresh: archived {confirm_path.name} → {backup.name}", flush=True)
    else:
        if args.full_grid:
            grid = optimal_only_grid(compact=False)
        else:
            grid = optimal_only_grid(compact=True)
        candidates = [{"optimizer": kw, "tag": tag_from_kw(kw)} for kw in grid]
        n_iter = n_screen
        out_name = f"screen_{eq}_seed{args.seed}{TUNE_SUFFIX}.json"

    pcgrad_bar = load_or_run_pcgrad_bar(eq, args.seed, n_iter, spec)
    default_opt = spec["default_opt"]()

    rows: List[Dict[str, Any]] = []
    print(
        f"\n=== tune {eq} | phase={args.phase} | n_iter={n_iter} | PCGrad bar={pcgrad_bar:.6f} ===\n",
        flush=True,
    )

    cfg_base = spec["train_config"](seed=args.seed, n_iter=n_iter)
    x_c, t_c, U = spec["build_teacher"](cfg_base)

    out_path = OUT / out_name
    done_tags: set[str] = set()
    if args.fresh and out_path.is_file():
        backup = out_path.with_suffix(out_path.suffix + ".bak")
        out_path.rename(backup)
        print(f"  --fresh: archived {out_path.name} → {backup.name}", flush=True)
    if out_path.is_file():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                rows = existing
                done_tags = {r["tag"] for r in rows if r.get("tag")}
                if done_tags:
                    print(f"  resume: {len(done_tags)}/{len(candidates)} already in {out_path.name}", flush=True)
        except (json.JSONDecodeError, KeyError):
            rows = []

    for i, cand in enumerate(candidates):
        kw = cand["optimizer"] if "optimizer" in cand else cand
        tag = cand.get("tag") or tag_from_kw(kw)
        if tag in done_tags:
            print(f"\n--- [{i+1}/{len(candidates)}] {tag} (skip, cached) ---", flush=True)
            continue
        print(f"\n--- [{i+1}/{len(candidates)}] {tag} ---", flush=True)
        cfg = spec["train_config"](seed=args.seed, n_iter=n_iter)
        opt_cfg = optimizer_from_kw(kw, default_opt)
        rows.append(run_one(eq, spec, cfg, opt_cfg, U, x_c, t_c, tag, method="acrp", pcgrad_bar=pcgrad_bar))
        partial = sorted(rows, key=lambda r: r["l2_global_t10"])
        out_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")

    rows.sort(key=lambda r: r["l2_global_t10"])
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    from experiments.tune_select import pick_best_row

    best = pick_best_row(rows)
    best_cfg_path = OUT / f"best_{eq}_seed{args.seed}{TUNE_SUFFIX}.json"
    best_cfg_path.write_text(
        json.dumps(
            {
                "equation": eq,
                "seed": args.seed,
                "pcgrad_bar": pcgrad_bar,
                "phase": f"{args.phase}_{n_iter}",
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
    print(f"Best cfg → {best_cfg_path}", flush=True)


if __name__ == "__main__":
    main()
