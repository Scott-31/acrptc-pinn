"""Flat gradient utilities for multi-task PINN optimization."""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


def coalesce_grads(
    params: List[nn.Parameter],
    grads: Tuple[Optional[torch.Tensor], ...],
) -> Tuple[torch.Tensor, ...]:
    out: List[torch.Tensor] = []
    for p, g in zip(params, grads):
        out.append(torch.zeros_like(p) if g is None else g)
    return tuple(out)


def flatten_grad(
    loss: torch.Tensor,
    params: List[nn.Parameter],
    *,
    retain_graph: bool,
) -> torch.Tensor:
    gs = torch.autograd.grad(
        loss,
        params,
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True,
    )
    return torch.cat([g.reshape(-1) for g in coalesce_grads(params, gs)])


def scatter_flat_grad(flat: torch.Tensor, params: List[nn.Parameter]) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        p.grad = flat[offset : offset + n].view_as(p).clone()
        offset += n


def project_orthogonal(v: torch.Tensor, u: torch.Tensor, uu: torch.Tensor, eps: float) -> torch.Tensor:
    """Return v minus its component along u. uu = u·u."""
    if uu.item() < eps:
        return v
    return v - (torch.dot(v, u) / (uu + eps)) * u


def decompose_parallel_perp(
    v: torch.Tensor,
    u: torch.Tensor,
    uu: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose v into (v_parallel, v_perp, dot_uv)."""
    if uu.item() < eps:
        return torch.zeros_like(v), v.clone(), torch.tensor(0.0, device=v.device, dtype=v.dtype)
    dot_uv = torch.dot(u, v)
    inv_uu = 1.0 / (uu + eps)
    v_par = dot_uv * inv_uu * u
    v_perp = v - v_par
    return v_par, v_perp, dot_uv
