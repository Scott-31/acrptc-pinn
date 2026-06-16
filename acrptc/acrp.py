"""ACRP — Asymmetric Constraint Repair (optimal β*, conflict gate)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from acrptc.grad_ops import decompose_parallel_perp


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def acrp_beta_optimal(
    c_par: float,
    jj: float,
    *,
    delta: float,
    beta_max: float = 1.0,
) -> float:
    """
    Minimum beta in [0, beta_max] such that (when added to g_pde later):
        <g_pde + (1-beta)v_par + v_perp, g_pde> >= (1-delta)||g_pde||^2
    """
    if c_par >= -float(delta) * jj:
        return 0.0
    beta = 1.0 - (float(delta) * jj) / c_par
    return _clamp(beta, 0.0, float(beta_max))


def bc_antagonizes_pde(cos_pde_bc: float) -> bool:
    """True when angle between g_pde and g_bc exceeds 90° (⟨g_pde, g_bc⟩ < 0)."""
    return cos_pde_bc < 0.0


@dataclass
class ACRPStats:
    cos_pde_bc: float
    beta: float
    par_norm_ratio: float
    perp_norm_ratio: float
    rho_active: bool
    perp_cap_active: bool
    conflict_gate_active: bool = False


def apply_acrp(
    g_pde: torch.Tensor,
    g_bc: torch.Tensor,
    *,
    eps: float,
    pde_norm_sq_floor: float,
    parallel_rho: Optional[float] = 0.8,
    perp_rho: Optional[float] = None,
    acrp_enabled: bool = True,
    acrp_delta: float = 0.05,
    beta_max: float = 1.0,
    beta_ema: Optional[float] = None,
    ema_decay: float = 0.9,
    conflict_gate: bool = True,
) -> tuple[torch.Tensor, ACRPStats, float]:
    jj = torch.dot(g_pde, g_pde)
    if jj.item() < pde_norm_sq_floor:
        return (
            g_bc.clone(),
            ACRPStats(0.0, 0.0, 0.0, 0.0, False, False, False),
            beta_ema or 0.0,
        )

    jn = torch.linalg.norm(g_pde).clamp_min(eps)
    cn = torch.linalg.norm(g_bc).clamp_min(eps)
    cos_pde_bc = float((torch.dot(g_pde, g_bc) / (jn * cn)).detach().item())

    v_par, v_perp, dot_jc = decompose_parallel_perp(g_bc, g_pde, jj, eps)
    rho_active = False
    perp_cap_active = False

    if dot_jc.item() > 0.0 and parallel_rho is not None and not conflict_gate:
        par_norm = torch.linalg.norm(v_par).clamp_min(eps)
        cap = float(parallel_rho) * jn
        if par_norm.item() > cap:
            v_par = v_par * (cap / par_norm)
            rho_active = True

    c_par = float(torch.dot(v_par, g_pde).detach().item())
    jj_val = float(jj.item())
    antagonistic = bc_antagonizes_pde(cos_pde_bc)
    repair_on = acrp_enabled and ((not conflict_gate) or antagonistic)
    gate_on = repair_on and (antagonistic if conflict_gate else True)
    beta_used = 0.0

    if repair_on:
        beta_t = acrp_beta_optimal(c_par, jj_val, delta=acrp_delta, beta_max=beta_max)
        d = float(ema_decay)
        if beta_ema is None:
            beta_used = beta_t
        else:
            beta_used = d * beta_ema + (1.0 - d) * beta_t
        beta_ema = beta_used
        v_par = (1.0 - float(beta_used)) * v_par
    elif acrp_enabled and beta_ema is not None:
        beta_ema = float(ema_decay) * float(beta_ema)

    if perp_rho is not None:
        pn = torch.linalg.norm(v_perp).clamp_min(eps)
        cap_p = float(perp_rho) * jn
        if pn.item() > cap_p:
            v_perp = v_perp * (cap_p / pn)
            perp_cap_active = True

    g_bc_mod = v_perp + v_par
    stats = ACRPStats(
        cos_pde_bc=cos_pde_bc,
        beta=float(beta_used),
        par_norm_ratio=float(torch.linalg.norm(v_par).detach().item()) / float(jn.item()),
        perp_norm_ratio=float(torch.linalg.norm(v_perp).detach().item()) / float(jn.item()),
        rho_active=rho_active,
        perp_cap_active=perp_cap_active,
        conflict_gate_active=gate_on,
    )
    return g_bc_mod, stats, float(beta_ema if beta_ema is not None else 0.0)
