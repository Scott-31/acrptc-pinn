"""Hyperparameter grid for ACRP optimal beta* (final method)."""

from __future__ import annotations

from typing import Any, Dict, List


def optimal_only_grid(*, compact: bool = True) -> List[Dict[str, Any]]:
    """δ × parallel_rho × EMA decay."""
    deltas = [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12] if compact else [
        0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15
    ]
    prhos = [0.5, 0.6, 0.7, 0.8, 0.9] if compact else [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    emas = [0.0, 0.9]
    configs: List[Dict[str, Any]] = []
    for delta in deltas:
        for prho in prhos:
            for ema in emas:
                configs.append(
                    {
                        "acrp_delta": delta,
                        "parallel_rho": prho,
                        "perp_rho": None,
                        "acrp_ema_decay": ema,
                    }
                )
    return configs


def week_push_grid() -> List[Dict[str, Any]]:
    """Smaller grid for week deadline (30 configs)."""
    deltas = [0.04, 0.05, 0.06, 0.08, 0.10]
    prhos = [0.6, 0.7, 0.8]
    emas = [0.0, 0.9]
    return [
        {"acrp_delta": d, "parallel_rho": p, "perp_rho": None, "acrp_ema_decay": e}
        for d in deltas
        for p in prhos
        for e in emas
    ]
