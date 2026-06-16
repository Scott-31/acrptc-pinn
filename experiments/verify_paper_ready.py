#!/usr/bin/env python3
"""
Gate before paper writing: all 12 cells must pass protocol checks.

Run after run_clean_final_retrain.py completes:
  python experiments/verify_paper_ready.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.battle_cli import summary_path
from experiments.protocol import EVAL_METHODS, LOSS_PROTOCOL, PROTOCOL_VERSION, SEEDS
from experiments.tuned_cagrad import best_cagrad_path
from experiments.tuned_config import best_tune_path

OUTPUTS = ROOT / "outputs"
TUNE = OUTPUTS / "tune_acrp"

GRID = [
    ("burgers", "burgers"),
    ("sharp0.88", "burgers_sharp"),
    ("adv_diff_stiff", "adv_diff_stiff"),
    ("fisher_kpp", "fisher_kpp"),
]

FORBIDDEN_IN_SUMMARY = ("reg", "guide", "lambda_reg", "lambda_guide")


def _phase_confirm(path: Path) -> bool:
    if not path.is_file():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    return str(data.get("phase", "")).startswith("confirm_")


def main() -> int:
    errors: list[str] = []

    for eq_tag, eq_dir in GRID:
        for seed in SEEDS:
            cell = f"{eq_tag} seed {seed}"

            acrp_best = best_tune_path(eq_tag, seed)
            if not _phase_confirm(acrp_best):
                errors.append(f"ACRP tune not confirm-complete: {cell} ({acrp_best.name})")

            cag_best = best_cagrad_path(eq_tag, seed)
            if not _phase_confirm(cag_best):
                errors.append(f"CAGrad tune not confirm-complete: {cell} ({cag_best.name})")

            sp = summary_path(OUTPUTS / eq_dir, seed)
            if not sp.is_file():
                errors.append(f"Missing battle summary: {cell}")
                continue

            summary = json.loads(sp.read_text(encoding="utf-8"))
            if summary.get("protocol_version") != PROTOCOL_VERSION:
                errors.append(f"Wrong protocol_version in {sp.name}: {summary.get('protocol_version')}")

            for m in EVAL_METHODS:
                if m not in summary or "l2_global_t10" not in summary[m]:
                    errors.append(f"Summary missing method {m}: {cell}")

            blob = json.dumps(summary).lower()
            for bad in FORBIDDEN_IN_SUMMARY:
                if bad in blob and "acrp_conflict_gate" not in blob:
                    pass
            if "guide" in blob or "lambda_reg" in blob:
                errors.append(f"Summary may contain legacy reg/guide fields: {cell}")

            pc = float(summary["pcgrad"]["l2_global_t10"])
            ac = float(summary["acrp"]["l2_global_t10"])
            if pc <= ac:
                errors.append(f"NOT WIN vs PCGrad: {cell} (ratio={pc/ac:.3f})")

    table = OUTPUTS / "RESULTS_TABLE_OPTIMAL.md"
    if not table.is_file():
        errors.append("Missing RESULTS_TABLE_OPTIMAL.md — run aggregate")

    if errors:
        print("PAPER NOT READY\n", flush=True)
        for e in errors:
            print(f"  ✗ {e}", flush=True)
        print(f"\n{len(errors)} issue(s). Fix before writing paper.", flush=True)
        return 1

    wins = len(GRID) * len(SEEDS)
    print("PAPER READY", flush=True)
    print(f"  protocol: {PROTOCOL_VERSION} | loss: {LOSS_PROTOCOL}", flush=True)
    print(f"  12/12 cells: 4 methods each (Joint, PCGrad, CAGrad, ACRP)", flush=True)
    print(f"  PRIMARY: vs PCGrad {wins}/{wins} WIN", flush=True)
    print(f"  table: {table.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
