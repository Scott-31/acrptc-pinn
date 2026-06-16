"""Burgers equation PINN problem definition."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


def nu_phys() -> float:
    return 0.01 / math.pi


class BurgersPINN(nn.Module):
    """Scalar MLP: input (x, t) → u."""

    def __init__(self, hidden_layers: int = 4, hidden_dim: int = 128):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = 2
        for i in range(hidden_layers):
            layers.append(nn.Linear(in_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)


def burgers_pde_residual(model: BurgersPINN, x: torch.Tensor, t: torch.Tensor, nu: float) -> torch.Tensor:
    if not x.requires_grad:
        x = x.clone().detach().requires_grad_(True)
    xt = torch.cat([x, t], dim=1)
    u = model(xt)
    du = torch.autograd.grad(u.sum(), xt, create_graph=True)[0]
    u_x, u_t = du[:, 0:1], du[:, 1:2]
    u_xx = torch.autograd.grad(u_x.sum(), xt, create_graph=True)[0][:, 0:1]
    f = u_t + u * u_x - nu * u_xx
    return (f ** 2).mean()


def ic_loss(model: BurgersPINN, x_ic: torch.Tensor) -> torch.Tensor:
    t0 = torch.zeros_like(x_ic)
    u = model(torch.cat([x_ic, t0], dim=1))
    target = -torch.sin(math.pi * x_ic)
    return ((u - target) ** 2).mean()


def dirichlet_bc_loss(model: BurgersPINN, t_left: torch.Tensor, t_right: torch.Tensor) -> torch.Tensor:
    x_l = torch.full_like(t_left, -1.0)
    x_r = torch.full_like(t_right, 1.0)
    u_l = model(torch.cat([x_l, t_left], dim=1))
    u_r = model(torch.cat([x_r, t_right], dim=1))
    return (u_l ** 2).mean() + (u_r ** 2).mean()


def total_bc_loss(model: BurgersPINN, x_ic: torch.Tensor, t_left: torch.Tensor, t_right: torch.Tensor) -> torch.Tensor:
    return ic_loss(model, x_ic) + dirichlet_bc_loss(model, t_left, t_right)


def burgers_fd_dirichlet(nu: float, T: float, nx: int = 4001, cfl_safety: float = 0.45) -> Tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]
    u = -np.sin(np.pi * x)
    u[0] = u[-1] = 0.0
    if T <= 0.0:
        return x, u.copy()

    def rhs(u_vec: np.ndarray) -> np.ndarray:
        dudt = np.zeros_like(u_vec)
        for i in range(1, nx - 1):
            um, up = u_vec[i - 1], u_vec[i + 1]
            ux = (up - um) / (2.0 * dx)
            uxx = (up - 2.0 * u_vec[i] + um) / (dx ** 2)
            dudt[i] = -u_vec[i] * ux + nu * uxx
        return dudt

    um = np.max(np.abs(u[1:-1])) + 1e-8
    dt = min(cfl_safety * (dx ** 2) / (2.0 * nu), cfl_safety * dx / um) * 0.9
    n_steps = max(1, int(np.ceil(T / dt)))
    dt = T / n_steps

    def rk4(u_vec: np.ndarray, dt_loc: float) -> np.ndarray:
        def bc(v: np.ndarray) -> np.ndarray:
            w = v.copy()
            w[0] = w[-1] = 0.0
            return w

        u_vec = bc(u_vec)
        k1 = rhs(u_vec)
        k1[0] = k1[-1] = 0.0
        k2 = rhs(bc(u_vec + 0.5 * dt_loc * k1))
        k2[0] = k2[-1] = 0.0
        k3 = rhs(bc(u_vec + 0.5 * dt_loc * k2))
        k3[0] = k3[-1] = 0.0
        k4 = rhs(bc(u_vec + dt_loc * k3))
        k4[0] = k4[-1] = 0.0
        return bc(u_vec + (dt_loc / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4))

    t, u_now = 0.0, u.copy()
    while t + 1e-15 < T:
        u_now = rk4(u_now, dt)
        t += dt
    return x, u_now


def build_coarse_fd_teacher(nu: float, nx: int, nt: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, nx)
    t_vals = np.linspace(0.0, 1.0, nt)
    U = np.zeros((nt, nx), dtype=np.float64)
    nx_int = max(int(nx), 401)
    x_fine = np.linspace(-1.0, 1.0, nx_int)
    for kt, T in enumerate(t_vals):
        _, u_fine = burgers_fd_dirichlet(nu, T=float(T), nx=nx_int, cfl_safety=0.35)
        U[kt] = np.interp(x, x_fine, u_fine)
    return x, t_vals, U


@dataclass
class SampleBatch:
    x_pde: torch.Tensor
    t_pde: torch.Tensor
    x_ic: torch.Tensor
    t_left: torch.Tensor
    t_right: torch.Tensor


def sample_batch(cfg) -> SampleBatch:
    dev = cfg.device
    x_pde = torch.rand(cfg.n_pde, 1, device=dev) * 2.0 - 1.0
    t_pde = torch.rand(cfg.n_pde, 1, device=dev)
    x_ic = torch.rand(cfg.n_ic, 1, device=dev) * 2.0 - 1.0
    t_left = torch.rand(cfg.n_bc_half, 1, device=dev)
    t_right = torch.rand(cfg.n_bc_half, 1, device=dev)
    return SampleBatch(x_pde, t_pde, x_ic, t_left, t_right)


def predict_profile(model: BurgersPINN, t_val: float, nx: int, device: str) -> Tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, nx)
    xt = torch.tensor(np.stack([x, np.full_like(x, t_val)], axis=1), dtype=torch.float32, device=device)
    with torch.no_grad():
        u = model(xt).cpu().numpy().ravel()
    return x, u


def shock_mask(u_ref: np.ndarray, x: np.ndarray, frac: float = 0.15) -> np.ndarray:
    du = np.abs(np.gradient(u_ref, x))
    return du >= np.quantile(du, 1.0 - frac)


def evaluate(model: BurgersPINN, nu: float, device: str, nx_eval: int = 900) -> Dict[str, float]:
    x05, u05r = burgers_fd_dirichlet(nu, T=0.5, nx=max(801, nx_eval))
    x10, u10r = burgers_fd_dirichlet(nu, T=1.0, nx=max(801, nx_eval))
    _, u05p = predict_profile(model, 0.5, nx_eval, device)
    _, u10p = predict_profile(model, 1.0, nx_eval, device)
    xe = np.linspace(-1.0, 1.0, nx_eval)
    ur05, ur10 = np.interp(xe, x05, u05r), np.interp(xe, x10, u10r)
    m05, m10 = shock_mask(ur05, xe), shock_mask(ur10, xe)

    def l2(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def l2m(a, b, m):
        return float(np.sqrt(np.mean(((a - b)[m]) ** 2)))

    return {
        "l2_shock_t05": l2m(u05p, ur05, m05),
        "l2_global_t05": l2(u05p, ur05),
        "l2_shock_t10": l2m(u10p, ur10, m10),
        "l2_global_t10": l2(u10p, ur10),
    }
