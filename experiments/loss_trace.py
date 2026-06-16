"""Subsampled training loss traces for paper figures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LossTrace:
    stride: int = 200
    steps: list[int] = field(default_factory=list)
    l_pde: list[float] = field(default_factory=list)
    l_bc: list[float] = field(default_factory=list)
    extra: dict[str, list[float]] = field(default_factory=dict)

    def log(self, it: int, lpde: float, lbc: float, n_iter: int, **kw: float) -> None:
        last = it + 1 >= n_iter
        if it % self.stride != 0 and not last:
            return
        self.steps.append(it + 1)
        self.l_pde.append(float(lpde))
        self.l_bc.append(float(lbc))
        for k, v in kw.items():
            self.extra.setdefault(k, []).append(float(v))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stride": self.stride,
            "steps": self.steps,
            "l_pde": self.l_pde,
            "l_bc": self.l_bc,
            "l_total": [a + b for a, b in zip(self.l_pde, self.l_bc)],
        }
        out.update(self.extra)
        return out
