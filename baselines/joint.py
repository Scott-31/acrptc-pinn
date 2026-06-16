"""Joint (sum-loss) gradient baseline — default PINN training."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from acrptc.grad_ops import flatten_grad, scatter_flat_grad


def joint_sum(flat_grads: List[torch.Tensor]) -> torch.Tensor:
    """g = sum_i g_i (equivalent to backward on sum of losses)."""
    return torch.stack(flat_grads, dim=0).sum(dim=0)


def joint_step(
    optimizer: torch.optim.Optimizer,
    params: List[nn.Parameter],
    losses: List[torch.Tensor],
) -> None:
    if len(losses) != 2:
        raise ValueError(f"joint_step expects exactly 2 losses (pde, bc), got {len(losses)}")
    grads = [
        flatten_grad(loss, params, retain_graph=i < len(losses) - 1)
        for i, loss in enumerate(losses)
    ]
    g_tot = joint_sum(grads)
    optimizer.zero_grad(set_to_none=True)
    scatter_flat_grad(g_tot, params)
    optimizer.step()
