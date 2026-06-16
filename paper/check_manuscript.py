#!/usr/bin/env python3
"""Preflight: figure labels, refs, and common hyphenation in paper sections."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEC = ROOT / "sections"
BUILD = ROOT / "build_manuscript.py"

HYPHEN_PATTERNS = [
    (r"\bfine difference\b", "finite-difference"),
    (r"\badvection diffusion\b", "advection--diffusion"),
    (r"\bmulti task\b", "multi-task"),
    (r"\bwell known\b", "well-known"),
    (r"\bstate of the art\b", "state-of-the-art"),
    (r"\bhigh gradient\b(?!\})", "high-gradient"),
]


def collect_labels() -> dict[str, str]:
    labels: dict[str, str] = {}
    for tex in [BUILD, *SEC.glob("*.tex")]:
        for m in re.finditer(r"\\label\{([^}]+)\}", tex.read_text(encoding="utf-8")):
            labels[m.group(1)] = str(tex.relative_to(ROOT))
    return labels


def collect_refs() -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    for tex in SEC.glob("*.tex"):
        text = tex.read_text(encoding="utf-8")
        for m in re.finditer(r"\\ref\{([^}]+)\}", text):
            refs.append((m.group(1), tex.name))
    return refs


def main() -> int:
    labels = collect_labels()
    missing = sorted({k for k, _ in collect_refs() if k not in labels})
    print(f"Labels: {len(labels)} | Refs checked: {len(collect_refs())}")
    if missing:
        print("MISSING LABELS:")
        for k in missing:
            print(f"  {k}")
    else:
        print("All \\ref targets resolved.")

    texts = [BUILD.read_text(encoding="utf-8"), *(p.read_text(encoding="utf-8") for p in SEC.glob("*.tex"))]
    issues = []
    for text in texts:
        for pat, fix in HYPHEN_PATTERNS:
            if re.search(pat, text, re.I):
                issues.append(f"{pat} -> prefer '{fix}'")
    if issues:
        print("Hyphenation notes:")
        for i in sorted(set(issues)):
            print(f"  {i}")
    else:
        print("No common hyphenation issues found.")

    # Figure number map from last aux if present
    aux = ROOT / "ACRP_PINN_Numerical_Algorithms_v2.aux"
    if aux.is_file():
        figs = re.findall(r"\\newlabel\{fig:([^}]+)\}\{\{(\d+)", aux.read_text(encoding="utf-8"))
        print(f"Figure numbering ({len(figs)} figures):")
        for name, num in sorted(figs, key=lambda x: int(x[1])):
            print(f"  Fig. {num}: fig:{name}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
