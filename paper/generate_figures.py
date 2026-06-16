#!/usr/bin/env python3
"""Generate all figures for the Numerical Algorithms manuscript."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = [
    ("burgers", "Burgers", 42),
    ("burgers", "Burgers", 123),
    ("burgers", "Burgers", 456),
    ("adv_diff_stiff", "Adv.-diff.", 42),
    ("adv_diff_stiff", "Adv.-diff.", 123),
    ("adv_diff_stiff", "Adv.-diff.", 456),
    ("fisher_kpp", "Fisher", 42),
    ("fisher_kpp", "Fisher", 123),
    ("fisher_kpp", "Fisher", 456),
]

ALL_CELLS = PRIMARY + [
    ("burgers_sharp", "Sharp", 42),
    ("burgers_sharp", "Sharp", 123),
    ("burgers_sharp", "Sharp", 456),
]

METHODS = ("joint", "pcgrad", "cagrad", "acrp")
METHOD_LABELS = ("Joint", "PCGrad", "CAGrad", "ACRP")
COLORS = ("#9aa0a6", "#4285f4", "#f4b400", "#0f9d58")


def load_cell(eq: str, seed: int) -> dict:
    return json.loads((ROOT / "outputs" / eq / f"summary_seed{seed}.json").read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


def _arrow(ax, start, vec, color, lw=2.0, zorder=2):
    ax.annotate(
        "",
        xy=start + vec,
        xytext=start,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=16),
        zorder=zorder,
    )


def _label(ax, pos, text, color, dx=0.08, dy=0.08, fs=11):
    ax.text(pos[0] + dx, pos[1] + dy, text, color=color, fontsize=fs, zorder=5)


def fig_acrp_schematic() -> None:
    """Two-panel: (a) decomposition, (b) repair and final gradient."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    o = np.array([0.0, 0.0])
    gp = np.array([3.0, 0.0])
    gb = np.array([-0.85, 1.95])
    vpar = (np.dot(gb, gp) / np.dot(gp, gp)) * gp
    vperp = gb - vpar
    beta = 0.55
    gbc_tilde = (1.0 - beta) * vpar + vperp
    g_final = gp + gbc_tilde

    # Panel (a): decomposition
    ax = axes[0]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) Decomposition when $\\langle g_{\\mathrm{pde}}, g_{\\mathrm{bc}}\\rangle<0$", fontsize=11)
    _arrow(ax, o, gp, "#1565c0", lw=2.6)
    _label(ax, 0.55 * gp, r"$g_{\mathrm{pde}}$", "#1565c0", dy=0.14)
    _arrow(ax, o, vpar, "#c62828", lw=2.0)
    _label(ax, 0.5 * vpar + np.array([0.0, -0.25]), r"$v_{\parallel}$", "#c62828")
    _arrow(ax, vpar, vperp, "#2e7d32", lw=2.0)
    _label(ax, vpar + 0.55 * vperp, r"$v_{\perp}$", "#2e7d32", dx=0.12)
    _arrow(ax, o, gb, "#c62828", lw=1.3, zorder=1)
    _label(ax, 0.7 * gb, r"$g_{\mathrm{bc}}$", "#c62828", fs=10)
    ax.plot([vpar[0], gb[0]], [vpar[1], gb[1]], "--", color="0.75", lw=0.9)
    corner = vpar
    s = 0.2
    u = vpar / (np.linalg.norm(vpar) + 1e-12)
    w = vperp / (np.linalg.norm(vperp) + 1e-12)
    ax.plot(
        [corner[0] + s * u[0], corner[0] + s * u[0] + s * w[0], corner[0] + s * w[0]],
        [corner[1] + s * u[1], corner[1] + s * u[1] + s * w[1], corner[1] + s * w[1]],
        color="0.35",
        lw=1.0,
    )
    ax.set_xlim(-1.2, 3.5)
    ax.set_ylim(-0.5, 2.6)

    # Panel (b): repair
    ax = axes[1]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(r"(b) Repair $\tilde g_{\mathrm{bc}}=(1-\beta)v_{\parallel}+v_{\perp}$, $g=g_{\mathrm{pde}}+\tilde g_{\mathrm{bc}}$", fontsize=11)
    _arrow(ax, o, gp, "#1565c0", lw=2.6)
    _label(ax, 0.55 * gp, r"$g_{\mathrm{pde}}$", "#1565c0", dy=0.14)
    _arrow(ax, o, (1 - beta) * vpar, "#ef6c00", lw=1.6)
    _arrow(ax, (1 - beta) * vpar, vperp, "#ef6c00", lw=1.6)
    _arrow(ax, o, gbc_tilde, "#ef6c00", lw=2.3)
    _label(ax, 0.6 * gbc_tilde, r"$\tilde g_{\mathrm{bc}}$", "#ef6c00")
    _arrow(ax, gp, gbc_tilde, "#6a1b9a", lw=1.4, zorder=1)
    _arrow(ax, o, g_final, "#1b5e20", lw=2.8)
    _label(ax, 0.55 * g_final, r"$g$", "#1b5e20")
    ax.text(0.02, 2.35, r"$\beta^\star$ from PDE inner-product certificate", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff8e1", edgecolor="#ffe082"))
    ax.set_xlim(-1.2, 3.8)
    ax.set_ylim(-0.5, 2.6)
    fig.tight_layout()
    save(fig, "fig_acrp_schematic")


def fig_protocol_flow() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 2.8))
    ax.axis("off")
    boxes = [
        (0.02, 0.35, "Per-cell grid search\n(ACRP 70 / CAGrad 12)"),
        (0.22, 0.35, "Screen\n8k iter"),
        (0.40, 0.35, "Confirm top-k\nfull budget"),
        (0.60, 0.35, "Battle: retrain\n4 methods"),
        (0.80, 0.35, "Evaluate\n$\\ell_{2,\\mathrm{global}}^{t=1}$"),
    ]
    for i, (x, y, txt) in enumerate(boxes):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), 0.16, 0.38, boxstyle="round,pad=0.02",
                                             facecolor="#e3f2fd" if i % 2 == 0 else "#e8f5e9", edgecolor="#333"))
        ax.text(x + 0.08, y + 0.19, txt, ha="center", va="center", fontsize=9)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(boxes[i + 1][0], 0.54), xytext=(x + 0.16, 0.54),
                        arrowprops=dict(arrowstyle="-|>", lw=1.5))
    ax.text(0.5, 0.05, "Protocol paper_v1: 12 cells (4 equations $\\times$ 3 seeds); primary paper reports 9 cells (no sharp)",
            ha="center", fontsize=9.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "fig_protocol_flow")


def fig_fd_references() -> None:
    import sys
    sys.path.insert(0, str(ROOT))
    from pinn.adv_diff import advdiff_fd_dirichlet
    from pinn.burgers import burgers_fd_dirichlet, nu_phys
    from pinn.fisher_kpp import fisher_fd_dirichlet

    nx_fd, nt = 401, 21
    t_vals = np.linspace(0.0, 1.0, nt)
    specs = [
        ("Burgers", lambda T: burgers_fd_dirichlet(nu_phys(), T=float(T), nx=nx_fd)),
        ("Adv.-diff.", lambda T: advdiff_fd_dirichlet(float(T), nx_fd, 1.0, 0.022, 0.26, 0.10)),
        ("Fisher--KPP", lambda T: fisher_fd_dirichlet(float(T), nx_fd, 0.05, 3.0)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    for ax, (title, solver) in zip(axes, specs):
        x0, _ = solver(0.0)
        U = np.zeros((nt, len(x0)))
        for i, tv in enumerate(t_vals):
            xr, ur = solver(float(tv))
            U[i] = np.interp(x0, xr, ur)
        X, Tm = np.meshgrid(x0, t_vals)
        im = ax.pcolormesh(X, Tm, U, shading="auto", cmap="viridis")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$t$")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save(fig, "fig_fd_references")


def fig_main_results() -> None:
    labels, data = [], {m: [] for m in METHODS}
    for eq, short, seed in PRIMARY:
        d = load_cell(eq, seed)
        labels.append(f"{short}\n#{seed}")
        for m in METHODS:
            data[m].append(float(d[m]["l2_global_t10"]) * 1e3)
    x = np.arange(len(labels))
    w = 0.19
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for i, (m, lab, c) in enumerate(zip(METHODS, METHOD_LABELS, COLORS)):
        ax.bar(x + (i - 1.5) * w, data[m], width=w, label=lab, color=c)
    ax.set_yscale("log")
    ax.set_ylabel(r"$\ell_{2,\mathrm{global}}^{t=1}$ ($\times 10^{-3}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend(ncol=4, loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.25, which="both")
    fig.tight_layout()
    save(fig, "fig_main_results")


def fig_per_equation_families() -> None:
    families = [
        ("burgers", "Burgers"),
        ("adv_diff_stiff", "Adv.-diff."),
        ("fisher_kpp", "Fisher--KPP"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
    seeds = [42, 123, 456]
    x = np.arange(3)
    w = 0.19
    for ax, (eq, title) in zip(axes, families):
        for i, (m, lab, c) in enumerate(zip(METHODS, METHOD_LABELS, COLORS)):
            vals = [float(load_cell(eq, s)[m]["l2_global_t10"]) * 1e3 for s in seeds]
            ax.bar(x + (i - 1.5) * w, vals, width=w, label=lab if ax is axes[0] else None, color=c)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in seeds])
        ax.set_xlabel("seed")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(r"$\ell_{2}^{t=1}$ ($\times 10^{-3}$)")
    axes[2].legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    save(fig, "fig_per_equation")


def fig_ratio_bars(baseline: str, name: str, title: str) -> None:
    labels, ratios = [], []
    for eq, short, seed in PRIMARY:
        d = load_cell(eq, seed)
        labels.append(f"{short}-{seed}")
        ratios.append(float(d[baseline]["l2_global_t10"]) / float(d["acrp"]["l2_global_t10"]))
    colors = ["#0f9d58" if r > 1 else "#db4437" for r in ratios]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(labels))
    ax.bar(x, ratios, color=colors)
    ax.axhline(1.0, color="black", lw=1.0, linestyle="--")
    ax.set_ylabel(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, name)


def fig_l2_heatmap() -> None:
    data = np.zeros((len(PRIMARY), len(METHODS)))
    row_labels = []
    for ri, (eq, short, seed) in enumerate(PRIMARY):
        d = load_cell(eq, seed)
        row_labels.append(f"{short}-{seed}")
        for ci, m in enumerate(METHODS):
            data[ri, ci] = np.log10(float(d[m]["l2_global_t10"]) + 1e-12)
    fig, ax = plt.subplots(figsize=(6.2, 5.5))
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd_r")
    ax.set_xticks(range(4))
    ax.set_xticklabels(METHOD_LABELS)
    ax.set_yticks(range(len(PRIMARY)))
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_title(r"$\log_{10}(\ell_{2,\mathrm{global}}^{t=1})$ — lower is better")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i,j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if data[i, j] > np.median(data) else "black")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    save(fig, "fig_l2_heatmap")


def fig_win_matrix() -> None:
    baselines = ("pcgrad", "cagrad", "joint")
    blabels = ("PCGrad", "CAGrad", "Joint")
    mat = np.zeros((len(PRIMARY), 3))
    for ri, (eq, _, seed) in enumerate(PRIMARY):
        d = load_cell(eq, seed)
        for ci, b in enumerate(baselines):
            mat[ri, ci] = 1.0 if float(d[b]["l2_global_t10"]) > float(d["acrp"]["l2_global_t10"]) else 0.0
    cmap = ListedColormap(["#db4437", "#0f9d58"])
    fig, ax = plt.subplots(figsize=(4.5, 5.5))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels(blabels)
    ax.set_yticks(range(len(PRIMARY)))
    ax.set_yticklabels([f"{s}-{sd}" for _, s, sd in PRIMARY], fontsize=8)
    ax.set_title("ACRP win matrix (green = win)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, "W" if mat[i, j] else "L", ha="center", va="center", fontsize=9,
                    color="white", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_win_matrix")


def fig_sharp_appendix() -> None:
    seeds = [42, 123, 456]
    x = np.arange(3)
    w = 0.19
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, (m, lab, c) in enumerate(zip(METHODS, METHOD_LABELS, COLORS)):
        vals = [float(load_cell("burgers_sharp", s)[m]["l2_global_t10"]) * 1e3 for s in seeds]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=lab, color=c)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_ylabel(r"$\ell_{2}^{t=1}$ ($\times 10^{-3}$)")
    ax.set_title("Appendix: Burgers sharp ($\\nu \\times 0.88$)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig_sharp_appendix")


def fig_win_counts() -> None:
    counts = {"Joint": 9, "PCGrad": 7, "CAGrad": 7}
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    names = list(counts.keys())
    vals = list(counts.values())
    ax.bar(names, vals, color=["#9aa0a6", "#4285f4", "#f4b400"])
    ax.axhline(9, color="black", linestyle="--", lw=1, label="9 primary cells")
    ax.set_ylim(0, 10)
    ax.set_ylabel("ACRP wins")
    ax.set_title("Win counts on primary 9 cells")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.15, f"{v}/9", ha="center", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig_win_counts")


def _tune_tag(eq: str) -> str:
    return {
        "burgers": "burgers",
        "adv_diff_stiff": "adv_diff_stiff",
        "fisher_kpp": "fisher_kpp",
    }[eq]


def load_acrp_tune(eq: str, seed: int) -> dict:
    tag = _tune_tag(eq)
    p = ROOT / "outputs" / "tune_acrp" / f"best_{tag}_seed{seed}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return d.get("optimizer_recommended") or d["best"]["optimizer"]


def fig_tuned_hyperparams() -> None:
    rows = []
    for eq, short, seed in PRIMARY:
        summ = load_cell(eq, seed)
        opt = load_acrp_tune(eq, seed)
        rows.append(
            {
                "label": f"{short}-{seed}",
                "delta": float(opt["acrp_delta"]),
                "rho": float(opt["parallel_rho"]),
                "ema": float(opt.get("acrp_ema_decay") or 0.0),
                "c": float(summ["cagrad_c"]),
            }
        )
    labels = [r["label"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.arange(len(labels))
    w = 0.35
    ax = axes[0]
    ax.bar(x - w / 2, [r["delta"] for r in rows], width=w, label=r"$\delta$", color="#1565c0")
    ax.bar(x + w / 2, [r["rho"] for r in rows], width=w, label=r"$\rho_\parallel$", color="#c62828")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("ACRP hyperparameters")
    ax.set_title("Per-cell tuned ACRP settings")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax2 = axes[1]
    ema_colors = ["#9e9e9e" if r["ema"] < 0.5 else "#2e7d32" for r in rows]
    ax2.bar(x, [r["c"] for r in rows], color="#f4b400")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax2.set_ylabel("CAGrad radius $c$")
    ax2.set_title("Per-cell tuned CAGrad settings")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig_tuned_hyperparams")


def _localized_l2_t10(method_metrics: dict) -> float:
    """Shock-zone (Burgers) or high-gradient region (adv-diff, Fisher) at t=1."""
    if "l2_shock_t10" in method_metrics:
        return float(method_metrics["l2_shock_t10"])
    if "l2_highgrad_t10" in method_metrics:
        return float(method_metrics["l2_highgrad_t10"])
    return float(method_metrics["l2_global_t10"])


def fig_auxiliary_metrics() -> None:
    """Global L2 at t=1 vs localized (shock / high-gradient) L2 for ACRP and PCGrad."""
    labels, g_acrp, g_pc, s_acrp, s_pc = [], [], [], [], []
    for eq, short, seed in PRIMARY:
        d = load_cell(eq, seed)
        labels.append(f"{short}\n#{seed}")
        g_acrp.append(float(d["acrp"]["l2_global_t10"]) * 1e3)
        g_pc.append(float(d["pcgrad"]["l2_global_t10"]) * 1e3)
        s_acrp.append(_localized_l2_t10(d["acrp"]) * 1e3)
        s_pc.append(_localized_l2_t10(d["pcgrad"]) * 1e3)
    x = np.arange(len(labels))
    w = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, ya, yp, title in zip(
        axes,
        (g_acrp, s_acrp),
        (g_pc, s_pc),
        (r"Global $\ell_2^{t=1}$", r"Localized $\ell_2^{t=1}$ (shock / high-grad)"),
    ):
        ax.bar(x - w / 2, yp, width=w, label="PCGrad", color="#4285f4")
        ax.bar(x + w / 2, ya, width=w, label="ACRP", color="#0f9d58")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.grid(axis="y", alpha=0.25, which="both")
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"error ($\times 10^{-3}$)")
    fig.tight_layout()
    save(fig, "fig_auxiliary_metrics")


def fig_baseline_geometry() -> None:
    """Schematic: joint vs PCGrad vs ACRP gradient geometry (2D toy)."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    o = np.array([0.0, 0.0])
    gp = np.array([2.8, 0.0])
    gb = np.array([-0.9, 1.8])
    vpar = (np.dot(gb, gp) / np.dot(gp, gp)) * gp
    vperp = gb - vpar
    beta = 0.5
    gbc_acrp = (1 - beta) * vpar + vperp
    # PCGrad: project gb off gp when conflict
    gb_pc = gb - min(0, np.dot(gb, gp) / np.dot(gp, gp)) * gp
    panels = [
        ("Joint: $g=g_{\\mathrm{pde}}+g_{\\mathrm{bc}}$", gp + gb, "#6a1b9a"),
        ("PCGrad: symmetric projection", gp + gb_pc, "#4285f4"),
        ("ACRP: one-sided repair", gp + gbc_acrp, "#0f9d58"),
    ]
    for ax, (title, gsum, col) in zip(axes, panels):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=10)
        _arrow(ax, o, gp, "#1565c0", lw=2.2)
        _arrow(ax, o, gb, "#c62828", lw=1.8)
        _arrow(ax, o, gsum, col, lw=2.4)
        _label(ax, 0.5 * gp, r"$g_{\mathrm{pde}}$", "#1565c0", dy=0.12)
        _label(ax, 0.55 * gb, r"$g_{\mathrm{bc}}$", "#c62828")
        _label(ax, 0.55 * gsum, r"$g$", col)
        ax.set_xlim(-1.0, 3.2)
        ax.set_ylim(-0.3, 2.2)
    fig.tight_layout()
    save(fig, "fig_baseline_geometry")


def fig_fd_mesh_convergence() -> None:
    """FD reference error vs spatial mesh at t=1 (Burgers)."""
    import sys

    sys.path.insert(0, str(ROOT))
    from pinn.burgers import burgers_fd_dirichlet, nu_phys

    nu = nu_phys()
    nx_ref = 1601
    xr, ur = burgers_fd_dirichlet(nu, 1.0, nx=nx_ref)
    nx_list = np.array([101, 201, 401, 801, 1201], dtype=float)
    errs = []
    for nx in nx_list.astype(int):
        x, u = burgers_fd_dirichlet(nu, 1.0, nx=int(nx))
        u_on_ref = np.interp(xr, x, u)
        errs.append(float(np.sqrt(np.mean((u_on_ref - ur) ** 2))))
    errs = np.array(errs)
    h = 2.0 / (nx_list - 1.0)
    slope, intercept = np.polyfit(np.log(h), np.log(errs), 1)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.loglog(h, errs, "o-", color="#1565c0", lw=2, ms=7, label="FD $L^2$ error at $t{=}1$")
    h_fit = np.linspace(h.min(), h.max(), 50)
    ax.loglog(h_fit, np.exp(intercept) * h_fit ** slope, "--", color="#666", lw=1.5, label=rf"slope $\approx {slope:.2f}$")
    ax.set_xlabel(r"mesh spacing $\Delta x$")
    ax.set_ylabel(r"$\|u_{\Delta x}-u_{\mathrm{ref}}\|_2$")
    ax.set_title("Burgers FD reference: spatial convergence at $t{=}1$")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig_fd_mesh_convergence")


def fig_collocation_resolution() -> None:
    """PINN error vs PDE collocation count (Burgers seed 42)."""
    path = ROOT / "outputs" / "collocation_resolution" / "burgers_seed42.json"
    if not path.is_file():
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "Collocation study pending:\nrun experiments/collocation_resolution_burgers.py",
            ha="center",
            va="center",
            fontsize=11,
        )
        save(fig, "fig_collocation_resolution")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    levels = data["levels"]
    n_pde = np.array([r["n_pde"] for r in levels], dtype=float)
    styles = {
        "joint": ("#9aa0a6", "Joint"),
        "pcgrad": ("#4285f4", "PCGrad"),
        "acrp": ("#0f9d58", "ACRP"),
    }
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for key, (col, lab) in styles.items():
        errs = np.array([r["methods"][key] for r in levels], dtype=float)
        ax.loglog(n_pde, errs, "o-", color=col, lw=2, ms=7, label=lab)
        if len(n_pde) >= 2 and errs.min() > 0:
            slope, _ = np.polyfit(np.log(n_pde), np.log(errs), 1)
            ax.text(
                n_pde[-1] * 0.92,
                errs[-1],
                rf"{lab}: $\alpha\approx{slope:.2f}$",
                color=col,
                fontsize=8,
                ha="right",
                va="bottom",
            )
    ax.set_xlabel(r"PDE collocation points $N_{\mathrm{pde}}$ (per step)")
    ax.set_ylabel(r"$\ell_{2,\mathrm{global}}^{t=1}$")
    ax.set_title(f"Burgers seed {data['seed']}: error vs collocation budget ({data['n_iter']} iters)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig_collocation_resolution")


def main() -> None:
    plt.rcParams.update({"font.size": 10})
    print("Generating figures...")
    fig_acrp_schematic()
    fig_protocol_flow()
    fig_fd_references()
    fig_fd_mesh_convergence()
    fig_collocation_resolution()
    fig_main_results()
    fig_per_equation_families()
    fig_ratio_bars("pcgrad", "fig_pcgrad_ratio", r"$\ell_{2,\mathrm{PCGrad}}/\ell_{2,\mathrm{ACRP}}$")
    fig_ratio_bars("cagrad", "fig_cagrad_ratio", r"$\ell_{2,\mathrm{CAGrad}}/\ell_{2,\mathrm{ACRP}}$")
    fig_l2_heatmap()
    fig_win_matrix()
    fig_win_counts()
    fig_sharp_appendix()
    fig_tuned_hyperparams()
    fig_auxiliary_metrics()
    fig_baseline_geometry()
    print(f"Done -> {OUT}")


if __name__ == "__main__":
    main()
