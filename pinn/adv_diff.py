"""Linear advection–diffusion (stiff, convection-dominated) PINN."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from pinn.burgers import BurgersPINN


def ic_numpy(x: np.ndarray, x0: float, sigma: float) -> np.ndarray:
    bump = np.exp(-((x - x0) ** 2) / (2.0 * sigma**2))
    u0 = (1.0 - x**2) * bump
    u0[0] = 0.0
    u0[-1] = 0.0
    return u0


def advdiff_fd_dirichlet(
    T: float, nx: int, c: float, nu: float, x0: float, sigma: float
) -> Tuple[np.ndarray, np.ndarray]:
    """First-order upwind advection + central diffusion, RK4; Dirichlet 0 at ends."""
    x = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]
    u = ic_numpy(x, x0, sigma).copy()
    if T <= 0.0:
        return x, u

    def rhs(u_vec: np.ndarray) -> np.ndarray:
        dudt = np.zeros_like(u_vec)
        for i in range(1, nx - 1):
            ux_up = c * (u_vec[i] - u_vec[i - 1]) / dx
            uxx = (u_vec[i + 1] - 2.0 * u_vec[i] + u_vec[i - 1]) / (dx**2)
            dudt[i] = -ux_up + nu * uxx
        return dudt

    dt_adv = 0.45 * dx / (abs(c) + 1e-12)
    dt_diff = 0.45 * (dx**2) / (2.0 * nu + 1e-18)
    dt = min(dt_adv, dt_diff) * 0.9
    n_steps = max(1, int(np.ceil(T / dt)))
    dt = T / n_steps

    def rk4_step(u_vec: np.ndarray, dt_loc: float) -> np.ndarray:
        def clamp(v: np.ndarray) -> np.ndarray:
            w = v.copy()
            w[0] = 0.0
            w[-1] = 0.0
            return w

        u_vec = clamp(u_vec)
        k1 = rhs(u_vec)
        k1[0] = k1[-1] = 0.0
        k2 = rhs(clamp(u_vec + 0.5 * dt_loc * k1))
        k2[0] = k2[-1] = 0.0
        k3 = rhs(clamp(u_vec + 0.5 * dt_loc * k2))
        k3[0] = k3[-1] = 0.0
        k4 = rhs(clamp(u_vec + dt_loc * k3))
        k4[0] = k4[-1] = 0.0
        return clamp(u_vec + (dt_loc / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4))

    u_now = u.copy()
    t = 0.0
    while t + 1e-15 < T:
        u_now = rk4_step(u_now, dt)
        t += dt
    return x, u_now


AdvDiffPINN = BurgersPINN


def u_phys(model: nn.Module, xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    return (1.0 - x**2) * model(xt)


def advdiff_pde_residual(
    model: nn.Module, x: torch.Tensor, t: torch.Tensor, c: float, nu: float
) -> torch.Tensor:
    if not x.requires_grad:
        x = x.clone().detach().requires_grad_(True)
    xt = torch.cat([x, t], dim=1)
    u = u_phys(model, xt)
    du = torch.autograd.grad(u.sum(), xt, create_graph=True)[0]
    u_x, u_t = du[:, 0:1], du[:, 1:2]
    u_xx = torch.autograd.grad(u_x.sum(), xt, create_graph=True)[0][:, 0:1]
    f = u_t + c * u_x - nu * u_xx
    return (f**2).mean()


def ic_loss(model: nn.Module, x_ic: torch.Tensor, x0: float, sigma: float) -> torch.Tensor:
    t0 = torch.zeros_like(x_ic)
    xt = torch.cat([x_ic, t0], dim=1)
    u = u_phys(model, xt)
    xc = x_ic.detach().cpu().numpy().ravel()
    tgt_np = ic_numpy(np.clip(xc, -1.0, 1.0), x0, sigma)
    target = torch.tensor(tgt_np, dtype=u.dtype, device=u.device).view_as(u)
    return ((u - target) ** 2).mean()


def dirichlet_bc_loss(model: nn.Module, t_left: torch.Tensor, t_right: torch.Tensor) -> torch.Tensor:
    x_left = torch.full_like(t_left, -1.0)
    x_right = torch.full_like(t_right, 1.0)
    u_l = u_phys(model, torch.cat([x_left, t_left], dim=1))
    u_r = u_phys(model, torch.cat([x_right, t_right], dim=1))
    return 1e-4 * ((u_l**2).mean() + (u_r**2).mean())


def total_bc_loss(
    model: nn.Module,
    x_ic: torch.Tensor,
    t_left: torch.Tensor,
    t_right: torch.Tensor,
    x0: float,
    sigma: float,
) -> torch.Tensor:
    return ic_loss(model, x_ic, x0, sigma) + dirichlet_bc_loss(model, t_left, t_right)


def build_coarse_teacher(c: float, nu: float, x0: float, sigma: float, nx: int, nt: int):
    x = np.linspace(-1.0, 1.0, nx)
    t_vals = np.linspace(0.0, 1.0, nt)
    U = np.zeros((nt, nx), dtype=np.float64)
    nx_int = max(int(nx), 401)
    x_fine = np.linspace(-1.0, 1.0, nx_int)
    for kt, T in enumerate(t_vals):
        _, u_fine = advdiff_fd_dirichlet(float(T), nx_int, c, nu, x0, sigma)
        U[kt] = np.interp(x, x_fine, u_fine)
    return x, t_vals, U


def highgrad_mask(u_ref: np.ndarray, x: np.ndarray, frac: float = 0.15) -> np.ndarray:
    du = np.abs(np.gradient(u_ref, x))
    return du >= np.quantile(du, 1.0 - frac)


def predict_profile(model: nn.Module, t_val: float, nx: int, device: str) -> Tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, nx)
    xt = torch.tensor(np.stack([x, np.full_like(x, t_val)], axis=1), dtype=torch.float32, device=device)
    with torch.no_grad():
        u = u_phys(model, xt).cpu().numpy().ravel()
    return x, u


@dataclass
class AdvDiffTrainConfig:
    seed: int = 42
    n_iter: int = 31000
    lr: float = 8e-4
    hidden_layers: int = 4
    hidden_dim: int = 144
    n_pde: int = 4000
    n_ic: int = 416
    n_bc_half: int = 208
    nx_coarse: int = 96
    nt_coarse: int = 26
    device: str = field(default_factory=lambda: "cuda" if __import__("torch").cuda.is_available() else "cpu")
    c_adv: float = 1.0
    nu_adv: float = 0.022
    ic_x0: float = 0.26
    ic_sigma: float = 0.10
    lambda_bc: float = 8.0


@dataclass
class AdvDiffBatch:
    x_pde: torch.Tensor
    t_pde: torch.Tensor
    x_ic: torch.Tensor
    t_left: torch.Tensor
    t_right: torch.Tensor


def sample_collocation(cfg: AdvDiffTrainConfig) -> AdvDiffBatch:
    dev = cfg.device
    n = cfg.n_pde
    n1 = max(1, int(0.30 * n))
    n2 = max(1, int(0.36 * n))
    n3 = max(1, int(0.20 * n))
    n4 = max(1, n - n1 - n2 - n3)
    x1 = torch.rand(n1, 1, device=dev) * 2.0 - 1.0
    t1 = torch.rand(n1, 1, device=dev)
    x2 = torch.rand(n2, 1, device=dev) * 0.75 + 0.22
    x2 = torch.clamp(x2, -1.0, 1.0)
    t2 = torch.rand(n2, 1, device=dev)
    x3 = torch.rand(n3, 1, device=dev) * 1.0 - 0.55
    t3 = torch.rand(n3, 1, device=dev) * 0.62 + 0.35
    x4 = torch.rand(n4, 1, device=dev) * 0.52 + 0.44
    x4 = torch.clamp(x4, -1.0, 1.0)
    t4 = torch.rand(n4, 1, device=dev) * 0.42 + 0.56
    x_pde = torch.cat([x1, x2, x3, x4], dim=0)
    t_pde = torch.cat([t1, t2, t3, t4], dim=0)
    perm = torch.randperm(x_pde.shape[0], device=dev)
    x_pde = x_pde[perm]
    t_pde = t_pde[perm]

    ni = cfg.n_ic
    ni1 = ni // 2
    ni2 = ni - ni1
    x_ic1 = torch.rand(ni1, 1, device=dev) * 2.0 - 1.0
    x_ic2 = torch.rand(ni2, 1, device=dev) * 1.2 - 0.55
    x_ic2 = torch.clamp(x_ic2, -1.0, 1.0)
    x_ic = torch.cat([x_ic1, x_ic2], dim=0)
    perm_ic = torch.randperm(x_ic.shape[0], device=dev)
    x_ic = x_ic[perm_ic]

    t_left = torch.rand(cfg.n_bc_half, 1, device=dev)
    t_right = torch.rand(cfg.n_bc_half, 1, device=dev)

    return AdvDiffBatch(x_pde, t_pde, x_ic, t_left, t_right)


def evaluate(model: nn.Module, cfg: AdvDiffTrainConfig, nx_eval: int = 800) -> Dict[str, float]:
    nx_fd = max(nx_eval, 801)
    x_ref_05, u_ref_05 = advdiff_fd_dirichlet(0.5, nx_fd, cfg.c_adv, cfg.nu_adv, cfg.ic_x0, cfg.ic_sigma)
    x_ref_10, u_ref_10 = advdiff_fd_dirichlet(1.0, nx_fd, cfg.c_adv, cfg.nu_adv, cfg.ic_x0, cfg.ic_sigma)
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
