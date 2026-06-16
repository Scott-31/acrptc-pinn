"""Fisher–KPP reaction–diffusion PINN."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from pinn.burgers import BurgersPINN

FisherPINN = BurgersPINN


def fisher_pde_residual(model: nn.Module, x: torch.Tensor, t: torch.Tensor, D: float, r: float) -> torch.Tensor:
    if not x.requires_grad:
        x = x.clone().detach().requires_grad_(True)
    xt = torch.cat([x, t], dim=1)
    u = model(xt)
    du = torch.autograd.grad(u.sum(), xt, create_graph=True)[0]
    u_x, u_t = du[:, 0:1], du[:, 1:2]
    u_xx = torch.autograd.grad(u_x.sum(), xt, create_graph=True)[0][:, 0:1]
    f = u_t - D * u_xx - r * u * (1.0 - u)
    return (f**2).mean()


def ic_loss(model: nn.Module, x_ic: torch.Tensor) -> torch.Tensor:
    t0 = torch.zeros_like(x_ic)
    xt = torch.cat([x_ic, t0], dim=1)
    u = model(xt)
    target = 0.5 * (1.0 + torch.cos(math.pi * x_ic))
    return ((u - target) ** 2).mean()


def dirichlet_bc_loss(model: nn.Module, t_left: torch.Tensor, t_right: torch.Tensor) -> torch.Tensor:
    x_left = torch.full_like(t_left, -1.0)
    x_right = torch.full_like(t_right, 1.0)
    u_l = model(torch.cat([x_left, t_left], dim=1))
    u_r = model(torch.cat([x_right, t_right], dim=1))
    return (u_l**2).mean() + (u_r**2).mean()


def total_bc_loss(
    model: nn.Module, x_ic: torch.Tensor, t_left: torch.Tensor, t_right: torch.Tensor
) -> torch.Tensor:
    return ic_loss(model, x_ic) + dirichlet_bc_loss(model, t_left, t_right)


def fisher_fd_dirichlet(T: float, nx: int, D: float, r: float, cfl_safety: float = 0.35) -> Tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]
    u = 0.5 * (1.0 + np.cos(np.pi * x))
    u[0] = 0.0
    u[-1] = 0.0
    if T <= 0.0:
        return x, u.copy()

    def rhs(u_vec: np.ndarray) -> np.ndarray:
        dudt = np.zeros_like(u_vec)
        for i in range(1, nx - 1):
            uxx = (u_vec[i + 1] - 2.0 * u_vec[i] + u_vec[i - 1]) / (dx**2)
            ui = u_vec[i]
            dudt[i] = D * uxx + r * ui * (1.0 - ui)
        return dudt

    um = np.max(np.abs(u[1:-1])) + 1e-8
    dt_diff = cfl_safety * (dx**2) / (2.0 * D + 1e-12)
    dt_reac = cfl_safety / (r * (1.0 + 2.0 * um) + 1e-12)
    dt = min(dt_diff, dt_reac) * 0.9
    n_steps = max(1, int(np.ceil(T / dt)))
    dt = T / n_steps

    def rk4_step(u_vec: np.ndarray, dt_loc: float) -> np.ndarray:
        def clamp_bc(v: np.ndarray) -> np.ndarray:
            w = v.copy()
            w[0] = 0.0
            w[-1] = 0.0
            return w

        u_vec = clamp_bc(u_vec)
        k1 = rhs(u_vec)
        k1[0] = k1[-1] = 0.0
        k2 = rhs(clamp_bc(u_vec + 0.5 * dt_loc * k1))
        k2[0] = k2[-1] = 0.0
        k3 = rhs(clamp_bc(u_vec + 0.5 * dt_loc * k2))
        k3[0] = k3[-1] = 0.0
        k4 = rhs(clamp_bc(u_vec + dt_loc * k3))
        k4[0] = k4[-1] = 0.0
        return clamp_bc(u_vec + (dt_loc / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4))

    u_now = u.copy()
    t = 0.0
    while t + 1e-15 < T:
        u_now = rk4_step(u_now, dt)
        t += dt
    return x, u_now


def build_coarse_teacher(D: float, r: float, nx: int, nt: int):
    x = np.linspace(-1.0, 1.0, nx)
    t_vals = np.linspace(0.0, 1.0, nt)
    U = np.zeros((nt, nx), dtype=np.float64)
    nx_int = max(int(nx), 401)
    x_fine = np.linspace(-1.0, 1.0, nx_int)
    for kt, T in enumerate(t_vals):
        _, u_fine = fisher_fd_dirichlet(float(T), nx_int, D, r)
        U[kt] = np.interp(x, x_fine, u_fine)
    return x, t_vals, U


def highgrad_mask(u_ref: np.ndarray, x: np.ndarray, frac: float = 0.15) -> np.ndarray:
    du = np.abs(np.gradient(u_ref, x))
    return du >= np.quantile(du, 1.0 - frac)


def predict_profile(model: nn.Module, t_val: float, nx: int, device: str) -> Tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, nx)
    xt = torch.tensor(np.stack([x, np.full_like(x, t_val)], axis=1), dtype=torch.float32, device=device)
    with torch.no_grad():
        u = model(xt).cpu().numpy().ravel()
    return x, u


@dataclass
class FisherTrainConfig:
    seed: int = 42
    n_iter: int = 16000
    lr: float = 1e-3
    hidden_layers: int = 4
    hidden_dim: int = 128
    n_pde: int = 2400
    n_ic: int = 352
    n_bc_half: int = 176
    nx_coarse: int = 81
    nt_coarse: int = 21
    device: str = field(default_factory=lambda: "cuda" if __import__("torch").cuda.is_available() else "cpu")
    D_coef: float = 0.05
    r_coef: float = 3.0
    lambda_bc: float = 20.0


@dataclass
class FisherBatch:
    x_pde: torch.Tensor
    t_pde: torch.Tensor
    x_ic: torch.Tensor
    t_left: torch.Tensor
    t_right: torch.Tensor


def sample_collocation(cfg: FisherTrainConfig) -> FisherBatch:
    dev = cfg.device
    x_pde = torch.rand(cfg.n_pde, 1, device=dev) * 2.0 - 1.0
    t_pde = torch.rand(cfg.n_pde, 1, device=dev)
    x_ic = torch.rand(cfg.n_ic, 1, device=dev) * 2.0 - 1.0
    t_left = torch.rand(cfg.n_bc_half, 1, device=dev)
    t_right = torch.rand(cfg.n_bc_half, 1, device=dev)
    return FisherBatch(x_pde, t_pde, x_ic, t_left, t_right)


def evaluate(model: nn.Module, cfg: FisherTrainConfig, nx_eval: int = 800) -> Dict[str, float]:
    nx_fd = max(nx_eval, 801)
    x_ref_05, u_ref_05 = fisher_fd_dirichlet(0.5, nx_fd, cfg.D_coef, cfg.r_coef)
    x_ref_10, u_ref_10 = fisher_fd_dirichlet(1.0, nx_fd, cfg.D_coef, cfg.r_coef)
    _, u_p_05 = predict_profile(model, 0.5, nx_eval, cfg.device)
    _, u_p_10 = predict_profile(model, 1.0, nx_eval, cfg.device)
    x_e = np.linspace(-1.0, 1.0, nx_eval)
    u_r05 = np.interp(x_e, x_ref_05, u_ref_05)
    u_r10 = np.interp(x_e, x_ref_10, u_ref_10)
    mask_05 = highgrad_mask(u_r05, x_e, frac=0.15)
    mask_10 = highgrad_mask(u_r10, x_e, frac=0.15)

    def l2(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def l2m(a, b, m):
        return float(np.sqrt(np.mean(((a - b)[m]) ** 2)))

    return {
        "l2_highgrad_t05": l2m(u_p_05, u_r05, mask_05),
        "l2_global_t05": l2(u_p_05, u_r05),
        "l2_highgrad_t10": l2m(u_p_10, u_r10, mask_10),
        "l2_global_t10": l2(u_p_10, u_r10),
    }
