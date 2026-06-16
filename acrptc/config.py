"""Hyperparameters for ACRP optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class OptimizerConfig:
    """ACRP optimal β* + conflict gate. Training loss: L_pde + L_bc only."""

    lr: float = 1e-3
    eps: float = 1e-16
    pde_norm_sq_floor: float = 1e-8

    acrp_enabled: bool = True
    acrp_delta: float = 0.08
    acrp_beta_max: float = 1.0
    acrp_ema_decay: float = 0.9
    acrp_conflict_gate: bool = True
    parallel_rho: Optional[float] = 0.8
    perp_rho: Optional[float] = None

    def step_kwargs(self) -> Dict[str, Any]:
        return {
            "acrp_enabled": self.acrp_enabled,
            "acrp_delta": self.acrp_delta,
            "acrp_beta_max": self.acrp_beta_max,
            "acrp_ema_decay": self.acrp_ema_decay,
            "conflict_gate": self.acrp_conflict_gate,
            "parallel_rho": self.parallel_rho,
            "perp_rho": self.perp_rho,
        }


@dataclass
class TrainConfig:
    seed: int = 42
    n_iter: int = 20000
    lr: float = 1e-3
    hidden_layers: int = 4
    hidden_dim: int = 128
    n_pde: int = 2000
    n_ic: int = 200
    n_bc_half: int = 100
    nx_coarse: int = 81
    nt_coarse: int = 21
    device: str = field(default_factory=lambda: "cuda" if __import__("torch").cuda.is_available() else "cpu")
    nu_train_scale: float = 1.0
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
