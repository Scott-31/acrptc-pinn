#!/usr/bin/env python3
"""Ensure all methods use L_pde + L_bc only (no reg/guide third/fourth terms)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Training entry points that must pass exactly [lpde, lbc] (or equivalent 2-term list)
TRAIN_FILES = (
    ROOT / "experiments" / "burgers_sharp.py",
    ROOT / "experiments" / "adv_diff_battle.py",
    ROOT / "experiments" / "fisher_battle.py",
)

FORBIDDEN = (
    "lambda_reg",
    "lambda_guide",
    "guide_loss",
    "l2_weight_reg",
    "projection_reg",
    "n_guide",
)


def test_no_forbidden_symbols_in_repo():
    for path in ROOT.rglob("*.py"):
        if "archive" in path.parts or path.parts[-1].startswith("test_"):
            continue
        text = path.read_text(encoding="utf-8")
        for sym in FORBIDDEN:
            assert sym not in text, f"{sym} found in {path}"


def test_pcgrad_joint_cagrad_two_loss_only():
    from baselines.cagrad import cagrad_step
    from baselines.joint import joint_step
    from baselines.pcgrad import pcgrad_step

    import torch
    import torch.nn as nn

    m = nn.Linear(2, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    params = list(m.parameters())
    x = torch.randn(3, 2, requires_grad=True)
    y = m(x)
    l1 = y.pow(2).mean()
    l2 = (y - 1).pow(2).mean()

    for fn in (joint_step, pcgrad_step, cagrad_step):
        try:
            fn(opt, params, [l1])
            raise AssertionError(f"{fn.__name__} should reject 1 loss")
        except ValueError:
            pass
        x2 = torch.randn(3, 2, requires_grad=True)
        y2 = m(x2)
        fn(opt, params, [y2.pow(2).mean(), (y2 - 1).pow(2).mean()])


def test_train_sources_use_two_term_pcgrad_calls():
    """pcgrad_step / joint_step / cagrad_step must be called with [lpde, lbc] pattern."""
    for path in TRAIN_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(getattr(n.func, "id", None), str)
            and n.func.id in ("pcgrad_step", "joint_step", "cagrad_step")
        ]
        assert calls, f"no gradient-step calls in {path.name}"
        for call in calls:
            assert len(call.args) >= 3, f"{path.name}: expected (opt, params, losses)"
            losses_arg = call.args[2]
            assert isinstance(losses_arg, ast.List), f"{path.name}: losses must be a 2-term list"
            assert len(losses_arg.elts) == 2, f"{path.name}: expected [lpde, lbc], got {len(losses_arg.elts)} terms"


if __name__ == "__main__":
    test_no_forbidden_symbols_in_repo()
    test_pcgrad_joint_cagrad_two_loss_only()
    test_train_sources_use_two_term_pcgrad_calls()
    print("loss protocol OK: all methods PDE + BC only")
