#!/usr/bin/env python3
"""Flatten LaTeX + figures into paper/submission_na/ for Numerical Algorithms upload."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEC = ROOT / "sections"
FIG = ROOT / "figures"
OUT = ROOT / "submission_na"
SECTION_ORDER = ["intro", "related", "problem", "method", "setup", "results", "discussion", "appendix"]


def _inline_sections(tex: str) -> str:
    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        path = SEC / f"{name}.tex"
        return path.read_text(encoding="utf-8").strip()

    return re.sub(r"\\input\{sections/([^}]+)\}", repl, tex)


def main() -> int:
    build = ROOT / "build_manuscript.py"
    subprocess.check_call([sys.executable, str(build)], cwd=ROOT)

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()

    main_tex = (ROOT / "main.tex").read_text(encoding="utf-8")
    body_start = main_tex.find("\\begin{document}")
    body_end = main_tex.rfind("\\end{document}")
    if body_start < 0 or body_end < 0:
        raise SystemExit("main.tex missing document environment")

    preamble = main_tex[:body_start].strip()
    body = main_tex[body_start:body_end]
    tail = main_tex[body_end:]

    body = _inline_sections(body)
    body = body.replace("figures/", "")
    flat = preamble + "\n" + body + "\n" + tail

    (OUT / "main.tex").write_text(flat, encoding="utf-8")
    for pdf in FIG.glob("*.pdf"):
        shutil.copy2(pdf, OUT / pdf.name)

    cover = ROOT / "cover_letter_numerical_algorithms.txt"
    if cover.is_file():
        shutil.copy2(cover, OUT / cover.name)

    print(f"Wrote flat submission -> {OUT} ({len(list(FIG.glob('*.pdf')))} figures)")
    print("Upload main.tex, all Fig*.pdf, and cover letter via Editorial Manager.")
    print("Journal: https://www.editorialmanager.com/numa/default.aspx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
