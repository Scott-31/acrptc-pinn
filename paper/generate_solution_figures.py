#!/usr/bin/env python3
"""Paper figures: solution fields (x-t heatmaps), t=1 profiles, training loss curves."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.image import imread

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = [
    ("burgers", "Burgers", 42),
    ("burgers", "Burgers", 123),
    ("burgers", "Burgers", 456),
    ("adv_diff_stiff", "Adv.-diff.", 42),
    ("adv_diff_stiff", "Adv.-diff.", 123),
    ("adv_diff_stiff", "Adv.-diff.", 456),
    ("fisher_kpp", "Fisher", 42),
    ("fisher_kpp", "Fisher", 123),
    ("fisher_kpp", "Fisher", 456),
]

SHOWCASE = [
    ("burgers", "Burgers", 42, "win"),
    ("burgers", "Burgers", 123, "lose"),
    ("adv_diff_stiff", "Adv.-diff.", 42, "win"),
    ("fisher_kpp", "Fisher", 42, "win"),
]

METHODS = ("joint", "pcgrad", "cagrad", "acrp")
METHOD_LABELS = ("Joint", "PCGrad", "CAGrad", "ACRP")
COLORS = ("#9aa0a6", "#4285f4", "#f4b400", "#0f9d58")


def _heatmap_png(eq: str, seed: int) -> Path:
    return ROOT / "outputs" / eq / "figures" / f"fig_xt_seed{seed}_acrp_vs_pcgrad_heatmaps.png"


def _ckpt(eq: str, method: str, seed: int) -> Path:
    stem = "acrp" if method == "acrp" else method
    return ROOT / "outputs" / eq / f"{stem}_seed{seed}.pt"


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


def _placeholder_figure(name: str, text: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=12)
    save(fig, name)


def fig_heatmap_showcase() -> None:
    """One figure per showcase cell (from battle PNG)."""
    for eq, short, seed, tag in SHOWCASE:
        png = _heatmap_png(eq, seed)
        name = f"fig_solution_{eq}_seed{seed}"
        if not png.is_file():
            _placeholder_figure(name, f"Pending export: {short} seed {seed}")
            continue
        img = imread(png)
        fig, ax = plt.subplots(figsize=(12, 6.5))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"{short} seed {seed} ({tag}): FD / PCGrad / ACRP and errors", fontsize=11)
        save(fig, f"fig_solution_{eq}_seed{seed}")


def fig_heatmap_grid_primary() -> None:
    """One row per equation (3 seeds), appendix — readable size."""
    groups = [
        ("burgers", "Burgers"),
        ("adv_diff_stiff", "Adv.-diff."),
        ("fisher_kpp", "Fisher"),
    ]
    for eq, short in groups:
        cells = [(e, sh, seed) for e, sh, seed in PRIMARY if e == eq]
        fig, axes = plt.subplots(1, 3, figsize=(20, 6.8))
        for ax, (_, _, seed) in zip(axes, cells):
            png = _heatmap_png(eq, seed)
            if png.is_file():
                ax.imshow(imread(png))
                ax.set_title(f"{short} seed {seed}", fontsize=11)
            else:
                ax.text(0.5, 0.5, "pending export", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"{short} seed {seed}", fontsize=11)
            ax.axis("off")
        fig.suptitle(f"{short}: FD / PCGrad / ACRP and errors (primary seeds)", fontsize=13)
        fig.tight_layout()
        save(fig, f"fig_heatmap_grid_{eq}")


def _load_burgers_profile(seed: int, method: str, t_val: float = 1.0):
    from pinn.burgers import BurgersPINN, burgers_fd_dirichlet, nu_phys, predict_profile

    ckpt = _ckpt("burgers", method, seed)
    data = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = data["cfg"]
    model = BurgersPINN(cfg["hidden_layers"], cfg["hidden_dim"])
    model.load_state_dict(data["model"])
    model.eval()
    nu = nu_phys()
    x, u = predict_profile(model, t_val, 900, "cpu")
    xr, ur = burgers_fd_dirichlet(nu, t_val, nx=801)
    u_ref = np.interp(x, xr, ur)
    return x, u_ref, u


def _load_adv_profile(seed: int, method: str, t_val: float = 1.0):
    from pinn.adv_diff import AdvDiffPINN, AdvDiffTrainConfig, advdiff_fd_dirichlet, predict_profile

    ckpt = _ckpt("adv_diff_stiff", method, seed)
    data = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg_d = data["cfg"]
    cfg = AdvDiffTrainConfig(**{k: v for k, v in cfg_d.items() if k in AdvDiffTrainConfig.__dataclass_fields__})
    model = AdvDiffPINN(cfg.hidden_layers, cfg.hidden_dim)
    model.load_state_dict(data["model"])
    model.eval()
    x, u = predict_profile(model, t_val, 900, "cpu")
    xr, ur = advdiff_fd_dirichlet(t_val, 801, cfg.c_adv, cfg.nu_adv, cfg.ic_x0, cfg.ic_sigma)
    u_ref = np.interp(x, xr, ur)
    return x, u_ref, u


def _load_fisher_profile(seed: int, method: str, t_val: float = 1.0):
    from pinn.fisher_kpp import FisherPINN, FisherTrainConfig, fisher_fd_dirichlet, predict_profile

    ckpt = _ckpt("fisher_kpp", method, seed)
    data = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg_d = data["cfg"]
    cfg = FisherTrainConfig(**{k: v for k, v in cfg_d.items() if k in FisherTrainConfig.__dataclass_fields__})
    model = FisherPINN(cfg.hidden_layers, cfg.hidden_dim)
    model.load_state_dict(data["model"])
    model.eval()
    x, u = predict_profile(model, t_val, 900, "cpu")
    xr, ur = fisher_fd_dirichlet(t_val, 801, cfg.D_coef, cfg.r_coef)
    u_ref = np.interp(x, xr, ur)
    return x, u_ref, u


def fig_t1_profiles() -> None:
    loaders = {
        "burgers": _load_burgers_profile,
        "adv_diff_stiff": _load_adv_profile,
        "fisher_kpp": _load_fisher_profile,
    }
    panels = [
        ("burgers", 42, "Burgers #42 (ACRP win)"),
        ("burgers", 123, "Burgers #123 (ACRP lose)"),
        ("adv_diff_stiff", 42, "Adv.-diff. #42"),
        ("fisher_kpp", 42, "Fisher #42"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=False)
    any_ok = False
    for ax, (eq, seed, title) in zip(axes.ravel(), panels):
        loader = loaders[eq]
        try:
            x, u_ref, _ = loader(seed, "pcgrad")
        except FileNotFoundError:
            ax.text(0.5, 0.5, "checkpoint pending", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue
        ax.plot(x, u_ref, "k-", lw=2.0, label="FD ref.")
        for m, lab, c in zip(METHODS, METHOD_LABELS, COLORS):
            try:
                _, _, u = loader(seed, m)
                ax.plot(x, u, color=c, lw=1.2, label=lab)
            except FileNotFoundError:
                pass
        ax.set_title(title)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$u(x,t{=}1)$")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="best")
        any_ok = True
    if not any_ok:
        plt.close(fig)
        _placeholder_figure("fig_t1_profiles", "Pending checkpoint export")
        return
    fig.suptitle("Spatial profiles at $t=1$ (four methods)", fontsize=12)
    fig.tight_layout()
    save(fig, "fig_t1_profiles")


def fig_loss_curves() -> None:
    """Training loss (L_pde + L_bc) for Burgers seed 42."""
    eq, seed = "burgers", 42
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    any_ok = False
    for m, lab, c in zip(METHODS, METHOD_LABELS, COLORS):
        ckpt = _ckpt(eq, m, seed)
        if not ckpt.is_file():
            continue
        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        tr = data.get("loss_trace")
        if not tr:
            continue
        steps = tr["steps"]
        ltot = tr.get("l_total") or [a + b for a, b in zip(tr["l_pde"], tr["l_bc"])]
        ax.semilogy(steps, ltot, color=c, lw=1.5, label=lab)
        any_ok = True
    if not any_ok:
        plt.close(fig)
        _placeholder_figure("fig_loss_curves", "Pending loss_trace export")
        return
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$L_{\mathrm{pde}}+L_{\mathrm{bc}}$")
    ax.set_title("Burgers seed 42: training loss by method")
    ax.legend()
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    save(fig, "fig_loss_curves")


def main() -> int:
    plt.rcParams.update({"font.size": 10})
    print("Generating solution-field figures...")
    missing = [p for eq, _, s in PRIMARY if not (p := _heatmap_png(eq, s)).is_file()]
    if missing:
        print(f"  Note: {len(missing)}/9 heatmaps missing — run paper/run_primary_solution_exports.py first")
    fig_heatmap_showcase()
    fig_heatmap_grid_primary()
    fig_t1_profiles()
    fig_loss_curves()
    print(f"Done -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
