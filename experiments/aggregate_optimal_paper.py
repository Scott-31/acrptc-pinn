#!/usr/bin/env python3
"""Paper table from per-seed eval summaries (Joint / PCGrad / CAGrad / ACRP)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from experiments.battle_cli import summary_path
from experiments.protocol import EVAL_METHODS, PROTOCOL_VERSION, SEEDS

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
GRID = [
    ("burgers", "burgers", "Burgers"),
    ("burgers_sharp", "burgers_sharp", "Burgers sharp ν×0.88"),
    ("adv_diff_stiff", "adv_diff_stiff", "Adv-diff stiff"),
    ("fisher_kpp", "fisher_kpp", "Fisher–KPP"),
]
N_CELLS = len(GRID) * len(SEEDS)
BASELINES = ("joint", "pcgrad", "cagrad")


def load(seed: int, eq_dir: str) -> dict | None:
    p = summary_path(OUTPUTS / eq_dir, seed)
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    for m in EVAL_METHODS:
        if m not in data:
            return None
    return data


def win_ratio(summary: dict, base: str) -> float:
    b = float(summary[base]["l2_global_t10"])
    a = float(summary["acrp"]["l2_global_t10"])
    return b / max(a, 1e-12)


def main() -> None:
    missing: list[str] = []
    for _, eq_dir, label in GRID:
        for seed in SEEDS:
            if load(seed, eq_dir) is None:
                missing.append(f"{label} seed {seed}")

    if missing:
        print(f"ERROR: {len(missing)}/{N_CELLS} cells missing or incomplete summaries:", flush=True)
        for m in missing:
            print(f"  - {m}", flush=True)
        raise SystemExit(1)

    wins = {b: 0 for b in BASELINES}
    pcgrad_target = N_CELLS
    lines = [
        "# ACRP Experiment Results",
        "",
        f"Protocol: `{PROTOCOL_VERSION}` — see [EXPERIMENT.md](../EXPERIMENT.md).",
        "Eval trains **four methods per cell**: Joint, PCGrad, CAGrad (tuned c), ACRP (tuned δ,ρ∥,EMA).",
        "Metric: `l2_global_t10` (lower is better). WIN if baseline/ACRP > 1.",
        "",
        f"**Primary target: vs PCGrad — {wins['pcgrad']}/{pcgrad_target}** (paper headline)",
        "",
        "## 12 cells — ACRP vs each baseline",
        "",
        "| Equation | seed | vs Joint | vs PCGrad | vs CAGrad |",
        "|----------|------|----------|-----------|-----------|",
    ]

    for _, eq_dir, label in GRID:
        for seed in SEEDS:
            s = load(seed, eq_dir)
            assert s is not None
            cells = []
            for base in BASELINES:
                r = win_ratio(s, base)
                ok = r > 1.0
                if ok:
                    wins[base] += 1
                cells.append(f"{'WIN' if ok else 'LOSE'} {r:.2f}×")
            lines.append(f"| {label} | {seed} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines[6] = f"**Primary target: vs PCGrad — {wins['pcgrad']}/{pcgrad_target}** (paper headline)"

    lines.extend(
        [
            "",
            "## Win counts (ACRP better)",
            "",
            f"- **vs PCGrad (primary): {wins['pcgrad']}/{N_CELLS}**",
            f"- vs Joint: **{wins['joint']}/{N_CELLS}**",
            f"- vs CAGrad: **{wins['cagrad']}/{N_CELLS}**",
            "",
            "## Raw L2 table (l2_global_t10)",
            "",
            "| Equation | seed | Joint | PCGrad | CAGrad | ACRP |",
            "|----------|------|-------|--------|--------|------|",
        ]
    )

    for _, eq_dir, label in GRID:
        for seed in SEEDS:
            s = load(seed, eq_dir)
            assert s is not None
            vals = [f"{float(s[m]['l2_global_t10']):.4e}" for m in EVAL_METHODS]
            lines.append(f"| {label} | {seed} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} |")

    lines.append("")
    out = OUTPUTS / "RESULTS_TABLE_OPTIMAL.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tag = "TARGET MET" if wins["pcgrad"] == pcgrad_target else "PCGrad target not met"
    print(
        f"Wrote {out.resolve()} | PRIMARY vs PCGrad {wins['pcgrad']}/{pcgrad_target} ({tag}) | "
        f"joint {wins['joint']} cagrad {wins['cagrad']} / {N_CELLS}",
        flush=True,
    )


if __name__ == "__main__":
    main()
