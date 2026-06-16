"""ACRP optimizer for PINN training (PDE + BC losses only)."""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional

import torch

from acrptc.acrp import apply_acrp
from acrptc.grad_ops import coalesce_grads


class ACRPTCOptimizer:
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        base_optimizer_cls: Callable[..., torch.optim.Optimizer] = torch.optim.Adam,
        eps: float = 1e-16,
        pde_norm_sq_floor: float = 1e-8,
    ):
        self.params: List[torch.nn.Parameter] = list(params)
        self.eps = eps
        self.pde_norm_sq_floor = pde_norm_sq_floor
        self.base_optimizer = base_optimizer_cls(self.params, lr=lr)
        self._acrp_beta_ema: Optional[float] = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    @staticmethod
    def _flatten(grads: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return torch.cat([g.reshape(-1) for g in grads])

    def step(
        self,
        loss_pde: torch.Tensor,
        loss_bc: torch.Tensor,
        *,
        acrp_enabled: bool = True,
        acrp_delta: float = 0.05,
        acrp_beta_max: float = 1.0,
        acrp_ema_decay: float = 0.9,
        conflict_gate: bool = True,
        parallel_rho: Optional[float] = 0.8,
        perp_rho: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        self.zero_grad(set_to_none=True)

        grads_pde = coalesce_grads(
            self.params,
            torch.autograd.grad(loss_pde, self.params, retain_graph=True, allow_unused=True),
        )
        grads_bc = coalesce_grads(
            self.params,
            torch.autograd.grad(loss_bc, self.params, retain_graph=False, allow_unused=True),
        )

        g_pde = self._flatten(grads_pde)
        g_bc = self._flatten(grads_bc)
        jj = torch.dot(g_pde, g_pde)

        g_bc_mod, acrp_stats, self._acrp_beta_ema = apply_acrp(
            g_pde,
            g_bc,
            eps=self.eps,
            pde_norm_sq_floor=self.pde_norm_sq_floor,
            parallel_rho=parallel_rho,
            perp_rho=perp_rho,
            acrp_enabled=acrp_enabled,
            acrp_delta=acrp_delta,
            beta_max=acrp_beta_max,
            beta_ema=self._acrp_beta_ema,
            ema_decay=acrp_ema_decay,
            conflict_gate=conflict_gate,
        )

        g_final = g_pde + g_bc_mod

        jn = torch.linalg.norm(g_pde).clamp_min(self.eps)
        fn = torch.linalg.norm(g_final).clamp_min(self.eps)
        cos_final_pde = (torch.dot(g_final, g_pde) / (fn * jn)).detach()
        pde_inner_ratio = (torch.dot(g_final, g_pde) / (jj + self.eps)).detach()

        offset = 0
        for p in self.params:
            n = p.numel()
            p.grad = g_final[offset : offset + n].view_as(p).clone()
            offset += n

        self.base_optimizer.step()

        dev = g_pde.device
        return {
            "cos_pde_bc": torch.tensor(acrp_stats.cos_pde_bc, device=dev, dtype=torch.float64),
            "acrp_beta": torch.tensor(acrp_stats.beta, device=dev, dtype=torch.float64),
            "acrp_par_ratio": torch.tensor(acrp_stats.par_norm_ratio, device=dev, dtype=torch.float64),
            "acrp_perp_ratio": torch.tensor(acrp_stats.perp_norm_ratio, device=dev, dtype=torch.float64),
            "cos_final_pde": cos_final_pde,
            "pde_inner_ratio": pde_inner_ratio,
        }
