"""Shared helpers for ACRP vs PCGrad eval scripts."""

from __future__ import annotations

from pathlib import Path

TUNE_SUFFIX = ""
ACRP_CKPT_STEM = "acrp"


def summary_path(out_dir: Path, seed: int) -> Path:
    return out_dir / f"summary_seed{seed}{TUNE_SUFFIX}.json"


def tune_stem(eq_tag: str, seed: int, kind: str) -> str:
    """kind: screen | confirm | best"""
    return f"{kind}_{eq_tag}_seed{seed}{TUNE_SUFFIX}.json"


def heatmap_path(fig_dir: Path, seed: int) -> Path:
    return fig_dir / f"fig_xt_seed{seed}_acrp_vs_pcgrad_heatmaps.png"


def acrp_ckpt_basename(name: str) -> str:
    return ACRP_CKPT_STEM if name == "acrp" else name


def heatmap_suptitle(
    equation: str,
    seed: int,
    l2_pc: float,
    l2_ac: float,
    *,
    detail: str = "",
) -> str:
    ratio = l2_pc / l2_ac if l2_ac > 0 else float("inf")
    tag = "WIN" if ratio > 1.0 else "LOSE"
    extra = f" · {detail}" if detail else ""
    return (
        f"{equation} · seed {seed}{extra} | "
        f"L2_global(t=1): PCGrad={l2_pc:.4e}, ACRP={l2_ac:.4e} · {tag} {ratio:.2f}×"
    )
