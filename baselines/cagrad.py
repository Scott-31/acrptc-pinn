"""CAGrad baseline (Liu et al., NeurIPS 2021) for 2-task PINN losses."""

from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar

from acrptc.grad_ops import flatten_grad, scatter_flat_grad
CAGRAD_C = 0.4


def cagrad_sum_2(
    flat_grads: List[torch.Tensor],
    *,
    c: float = CAGRAD_C,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Two-task CAGrad update direction (official toy.py reduction)."""
    if len(flat_grads) != 2:
        raise ValueError(f"cagrad_sum_2 expects 2 gradients, got {len(flat_grads)}")
    g1, g2 = flat_grads[0], flat_grads[1]
    g0 = (g1 + g2) / 2

    g11 = torch.dot(g1, g1).item()
    g12 = torch.dot(g1, g2).item()
    g22 = torch.dot(g2, g2).item()

    g0_norm = 0.5 * np.sqrt(g11 + g22 + 2.0 * g12 + eps)
    coef = float(c) * g0_norm

    def obj(x: float) -> float:
        gw_sq = x * x * (g11 + g22 - 2.0 * g12) + 2.0 * x * (g12 - g22) + g22
        gw_dot_g0 = 0.5 * x * (g11 + g22 - 2.0 * g12) + (0.5 + x) * (g12 - g22) + g22
        return coef * np.sqrt(max(gw_sq, eps)) + gw_dot_g0

    res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded")
    x = float(res.x)
    gw = x * g1 + (1.0 - x) * g2
    gw_norm = np.sqrt(max(x * x * g11 + (1.0 - x) ** 2 * g22 + 2.0 * x * (1.0 - x) * g12, eps))
    lmbda = coef / (gw_norm + eps)
    g = g0 + lmbda * gw
    return g / (1.0 + float(c))


def cagrad_step(
    optimizer: torch.optim.Optimizer,
    params: List[nn.Parameter],
    losses: List[torch.Tensor],
    *,
    c: float = CAGRAD_C,
) -> None:
    if len(losses) != 2:
        raise ValueError("cagrad_step is implemented for exactly 2 losses (PDE + BC)")
    grads = [
        flatten_grad(loss, params, retain_graph=i < len(losses) - 1)
        for i, loss in enumerate(losses)
    ]
    g_tot = cagrad_sum_2(grads, c=c)
    optimizer.zero_grad(set_to_none=True)
    scatter_flat_grad(g_tot, params)
    optimizer.step()
