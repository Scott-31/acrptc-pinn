"""Tests for ACRP optimal beta*."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from acrptc.acrp import acrp_beta_optimal, apply_acrp


def test_acrp_optimal_beta_conflict():
    beta = acrp_beta_optimal(c_par=-2.0, jj=1.0, delta=0.05)
    assert 0.0 < beta <= 1.0


def test_acrp_optimal_no_perp_boost():
    g_pde = torch.tensor([1.0, 0.0])
    g_bc = torch.tensor([-2.0, 0.5])
    g_mod, stats, _ = apply_acrp(
        g_pde,
        g_bc,
        eps=1e-16,
        pde_norm_sq_floor=1e-8,
        acrp_delta=0.05,
        beta_ema=None,
    )
    assert stats.beta > 0.0
    _, v_perp_raw, _ = __import__("acrptc.grad_ops", fromlist=["decompose_parallel_perp"]).decompose_parallel_perp(
        g_bc, g_pde, torch.dot(g_pde, g_pde), 1e-16
    )
    assert torch.linalg.norm(g_mod).item() <= torch.linalg.norm(v_perp_raw).item() * 1.5


if __name__ == "__main__":
    test_acrp_optimal_beta_conflict()
    test_acrp_optimal_no_perp_boost()
    print("All tests passed.")
