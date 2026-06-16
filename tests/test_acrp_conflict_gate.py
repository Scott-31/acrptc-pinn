"""ACRP conflict gate: repair only when angle(g_pde, g_bc) > 90°."""

from acrptc.acrp import apply_acrp, bc_antagonizes_pde
import torch


def test_antagonistic_by_cos():
    assert bc_antagonizes_pde(-0.1) is True
    assert bc_antagonizes_pde(0.2) is False


def test_gate_skips_beta_when_aligned():
    j = torch.tensor([1.0, 0.0])
    c = torch.tensor([1.0, 0.0])
    _, st, _ = apply_acrp(
        j, c, eps=1e-16, pde_norm_sq_floor=1e-12, acrp_delta=0.05, conflict_gate=True
    )
    assert st.beta == 0.0
    assert st.conflict_gate_active is False


def test_gate_allows_beta_path_when_opposed():
    j = torch.tensor([1.0, 0.0])
    c = torch.tensor([-1.0, 0.0])
    _, st, _ = apply_acrp(
        j, c, eps=1e-16, pde_norm_sq_floor=1e-12, acrp_delta=0.05, conflict_gate=True
    )
    assert st.conflict_gate_active is True
