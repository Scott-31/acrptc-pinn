"""PCGrad baseline — PINN protocol: exactly two losses (L_pde, L_bc), no reg/guide."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from acrptc.grad_ops import flatten_grad, scatter_flat_grad


def pcgrad_sum(flat_grads: List[torch.Tensor], eps: float = 1e-16) -> torch.Tensor:
    """PCGrad (Yu et al., 2020): sequential conflict projection then sum."""
    m = len(flat_grads)
    if m == 0:
        raise ValueError("pcgrad_sum: empty gradient list")
    pc = [g.clone() for g in flat_grads]
    raw = flat_grads
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            rj = raw[j]
            rr = torch.dot(rj, rj).clamp_min(eps)
            dot = torch.dot(pc[i], rj)
            if dot.item() < 0.0:
                pc[i] = pc[i] - (dot / rr) * rj
    return torch.stack(pc, dim=0).sum(dim=0)


def pcgrad_step(
    optimizer: torch.optim.Optimizer,
    params: List[nn.Parameter],
    losses: List[torch.Tensor],
) -> None:
    """One PCGrad step on PINN losses [L_pde, L_bc] only (no reg/guide terms)."""
    if len(losses) != 2:
        raise ValueError(f"pcgrad_step expects exactly 2 losses (pde, bc), got {len(losses)}")
    grads = []
    for i, loss in enumerate(losses):
        grads.append(flatten_grad(loss, params, retain_graph=i < len(losses) - 1))
    g_tot = pcgrad_sum(grads)
    optimizer.zero_grad(set_to_none=True)
    scatter_flat_grad(g_tot, params)
    optimizer.step()
