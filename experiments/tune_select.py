"""Shared tune candidate / best selection for per-seed optimal-only runs."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


def pick_confirm_rows(rows: List[Dict[str, Any]], top: int) -> List[Dict[str, Any]]:
    """Prefer screen winners that beat PCGrad, then fill by lowest L2."""
    winners = sorted([r for r in rows if r.get("beats_pcgrad")], key=lambda r: r["l2_global_t10"])
    rest = sorted([r for r in rows if not r.get("beats_pcgrad")], key=lambda r: r["l2_global_t10"])
    seen: set[str] = set()
    out: List[Dict[str, Any]] = []
    for r in winners + rest:
        tag = r.get("tag")
        if not tag or tag in seen:
            continue
        seen.add(tag)
        out.append(r)
        if len(out) >= top:
            break
    return out


def pick_confirm_grid(rows: List[Dict[str, Any]], top: int) -> List[Tuple[str, Dict[str, Any]]]:
    grid: List[Tuple[str, Dict[str, Any]]] = []
    for r in pick_confirm_rows(rows, top):
        tag = r.get("tag")
        opt = r.get("optimizer")
        if tag and opt:
            grid.append((tag, opt))
    return grid


def pick_best_row(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    winners = [r for r in rows if r.get("beats_pcgrad")]
    if winners:
        return min(winners, key=lambda r: r["l2_global_t10"])
    return min(rows, key=lambda r: r["l2_global_t10"])
