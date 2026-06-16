"""x-t domain heatmaps: FD reference vs PCGrad vs ACRP."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from pinn.burgers import BurgersPINN, burgers_fd_dirichlet


def scalar_reference_xt_grid(
    fd_at_T: Callable[[float], Tuple[np.ndarray, np.ndarray]],
    nx: int,
    nt: int,
    nx_fd: int,
    nt_fd_solve: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_vals = np.linspace(-1.0, 1.0, nx)
    t_vals = np.linspace(0.0, 1.0, nt)
    nt_sub = max(2, min(int(nt_fd_solve), int(nt)))
    if nt_sub >= nt:
        U = np.zeros((nt, nx), dtype=np.float64)
        for i, tv in enumerate(t_vals):
            xr, ur = fd_at_T(float(tv))
            U[i] = np.interp(x_vals, xr, ur)
    else:
        t_sub = np.linspace(0.0, 1.0, nt_sub)
        U_sub = np.zeros((nt_sub, nx), dtype=np.float64)
        for i, tv in enumerate(t_sub):
            xr, ur = fd_at_T(float(tv))
            U_sub[i] = np.interp(x_vals, xr, ur)
        U = np.zeros((nt, nx), dtype=np.float64)
        for j in range(nx):
            U[:, j] = np.interp(t_vals, t_sub, U_sub[:, j])
    X, Tm = np.meshgrid(x_vals, t_vals)
    return X, Tm, U


def plain_predict_grid(model: nn.Module, X: np.ndarray, Tm: np.ndarray, device: str) -> np.ndarray:
    nt, nx = X.shape
    xs = X.reshape(-1).astype(np.float64)
    ts = Tm.reshape(-1).astype(np.float64)
    xt = torch.tensor(np.stack([xs, ts], axis=1), dtype=torch.float32, device=device)
    with torch.no_grad():
        u = model(xt).cpu().numpy().reshape(nt, nx)
    return u


def u_phys_predict_grid(model: nn.Module, X: np.ndarray, Tm: np.ndarray, device: str) -> np.ndarray:
    nt, nx = X.shape
    xs = X.reshape(-1).astype(np.float64)
    ts = Tm.reshape(-1).astype(np.float64)
    xt = torch.tensor(np.stack([xs, ts], axis=1), dtype=torch.float32, device=device)
    with torch.no_grad():
        x = xt[:, 0:1]
        u = ((1.0 - x**2) * model(xt)).cpu().numpy().reshape(nt, nx)
    return u


def _save_battle_heatmap_figure(
    path: Path,
    suptitle: str,
    U_ref: np.ndarray,
    U_pc: np.ndarray,
    U_ac: np.ndarray,
    *,
    pcgrad_label: str = "PCGrad",
    acrp_label: str = "ACRP",
) -> Path:
    E_pc = np.abs(U_pc - U_ref)
    E_ac = np.abs(U_ac - U_ref)
    diff_abs = E_pc - E_ac
    extent = [-1.0, 1.0, 0.0, 1.0]
    u_lo = float(min(U_ref.min(), U_pc.min(), U_ac.min()))
    u_hi = float(max(U_ref.max(), U_pc.max(), U_ac.max()))
    err_hi = float(max(E_pc.max(), E_ac.max()))
    diff_lim = float(np.nanmax(np.abs(diff_abs))) or 1.0

    with plt.rc_context({"font.size": 10}):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
        panels: list[tuple[str, np.ndarray, str, tuple[float, float]]] = [
            ("FD reference u(x,t)", U_ref, "viridis", (u_lo, u_hi)),
            (f"{pcgrad_label} u(x,t)", U_pc, "viridis", (u_lo, u_hi)),
            (f"{acrp_label} u(x,t)", U_ac, "viridis", (u_lo, u_hi)),
            (f"|{pcgrad_label} - ref|", E_pc, "magma", (0.0, err_hi)),
            (f"|{acrp_label} - ref|", E_ac, "magma", (0.0, err_hi)),
            ("|Err_PCGrad| - |Err_ACRP|", diff_abs, "coolwarm", (-diff_lim, diff_lim)),
        ]
        for ax, (tit, Z, cmap, vlim) in zip(axes.ravel(), panels):
            im = ax.imshow(
                Z,
                origin="lower",
                aspect="auto",
                extent=extent,
                interpolation="nearest",
                cmap=cmap,
                vmin=vlim[0],
                vmax=vlim[1],
            )
            ax.set_xlabel("x")
            ax.set_ylabel("t")
            ax.set_title(tit)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        plt.suptitle(suptitle, fontsize=11)
        plt.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    if path.stat().st_size < 800:
        raise RuntimeError(f"heatmap too small: {path}")
    print(f"  [heatmap] saved → {path.resolve()}", flush=True)
    return path


def save_scalar_battle_heatmap(
    model_pcgrad: nn.Module,
    model_acrp: nn.Module,
    fd_at_T: Callable[[float], Tuple[np.ndarray, np.ndarray]],
    predict_grid: Callable[[nn.Module, np.ndarray, np.ndarray, str], np.ndarray],
    path: Path,
    suptitle: str,
    *,
    pcgrad_label: str = "PCGrad",
    acrp_label: str = "ACRP",
    nx: int = 129,
    nt: int = 101,
    nx_fd: int = 801,
    nt_fd_sub: int = 21,
) -> Path:
    device = str(next(model_pcgrad.parameters()).device)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    print("  [heatmap] FD reference …", flush=True)
    X, Tm, U_ref = scalar_reference_xt_grid(fd_at_T, nx, nt, nx_fd, nt_fd_sub)
    print(f"  [heatmap] {pcgrad_label} predict …", flush=True)
    U_pc = predict_grid(model_pcgrad, X, Tm, device)
    print(f"  [heatmap] {acrp_label} predict …", flush=True)
    U_ac = predict_grid(model_acrp, X, Tm, device)
    return _save_battle_heatmap_figure(
        path,
        suptitle,
        U_ref,
        U_pc,
        U_ac,
        pcgrad_label=pcgrad_label,
        acrp_label=acrp_label,
    )


def predict_burgers_xt_grid(model: BurgersPINN, X: np.ndarray, Tm: np.ndarray, device: str) -> np.ndarray:
    nt, nx = X.shape
    xs = X.reshape(-1).astype(np.float64)
    ts = Tm.reshape(-1).astype(np.float64)
    xt = torch.tensor(np.stack([xs, ts], axis=1), dtype=torch.float32, device=device)
    with torch.no_grad():
        u = model(xt).cpu().numpy().reshape(nt, nx)
    return u


def save_burgers_battle_heatmap(
    model_pcgrad: BurgersPINN,
    model_acrp: BurgersPINN,
    nu: float,
    path: Path,
    suptitle: str,
    *,
    pcgrad_label: str = "PCGrad",
    acrp_label: str = "ACRP",
    nx: int = 129,
    nt: int = 101,
    nx_fd: int = 801,
    nt_fd_sub: int = 21,
) -> Path:
    device = str(next(model_pcgrad.parameters()).device)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def fd_at_T(tv: float) -> Tuple[np.ndarray, np.ndarray]:
        return burgers_fd_dirichlet(nu, float(tv), nx=nx_fd)

    print("  [heatmap] FD reference …", flush=True)
    X, Tm, U_ref = scalar_reference_xt_grid(fd_at_T, nx, nt, nx_fd, nt_fd_sub)
    print("  [heatmap] PCGrad predict …", flush=True)
    U_pc = predict_burgers_xt_grid(model_pcgrad, X, Tm, device)
    print(f"  [heatmap] {acrp_label} predict …", flush=True)
    U_ac = predict_burgers_xt_grid(model_acrp, X, Tm, device)
    return _save_battle_heatmap_figure(
        path,
        suptitle,
        U_ref,
        U_pc,
        U_ac,
        pcgrad_label=pcgrad_label,
        acrp_label=acrp_label,
    )
