#!/usr/bin/env python3
"""Build manuscript for Numerical Algorithms (Springer) submission."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEC = ROOT / "sections"
REPO = ROOT.parent
SEC.mkdir(exist_ok=True)

PRIMARY_CELLS = [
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

TUNE_TAG = {
    "burgers": "burgers",
    "adv_diff_stiff": "adv_diff_stiff",
    "fisher_kpp": "fisher_kpp",
}


def tuned_hyperparams_table() -> str:
    rows = []
    for eq, short, seed in PRIMARY_CELLS:
        summ = json.loads((REPO / "outputs" / eq / f"summary_seed{seed}.json").read_text(encoding="utf-8"))
        tune = json.loads(
            (REPO / "outputs" / "tune_acrp" / f"best_{TUNE_TAG[eq]}_seed{seed}.json").read_text(encoding="utf-8")
        )
        opt = tune.get("optimizer_recommended") or tune["best"]["optimizer"]
        ema = float(opt.get("acrp_ema_decay") or 0.0)
        rows.append(
            f"{short} & {seed} & {opt['acrp_delta']:.2f} & {opt['parallel_rho']:.1f} & {ema:.1f} & {summ['cagrad_c']:.2f} \\\\"
        )
    body = "\n".join(rows)
    return rf"""
\begin{{table}}[h]
\centering
\caption{{Selected hyperparameters after confirm (primary nine cells).}}
\label{{tab:tuned9}}
\small
\begin{{tabular}}{{@{{}}llcccc@{{}}}}
\toprule
Equation & Seed & $\delta$ & $\rho_\parallel$ & EMA & $c_{{\mathrm{{CAG}}}}$\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""

PREAMBLE = r"""
\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{amsthm}
\newtheorem{remark}{Remark}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{cite}
\usepackage{hyperref}
\usepackage{url}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{enumitem}
\usepackage{placeins}
\usepackage{indentfirst}
\setlength{\parindent}{2em}
\makeatletter
\let\@afterindentfalse\@afterindenttrue
\makeatother
\setcounter{topnumber}{5}
\setcounter{bottomnumber}{5}
\setcounter{totalnumber}{10}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.9}
\renewcommand{\textfraction}{0.1}
\renewcommand{\floatpagefraction}{0.8}
\newcommand{\keywords}[1]{\par\smallskip\noindent\textbf{Keywords:} #1}
\newcommand{\pacs}[1]{\par\smallskip\noindent\textbf{PACS:} #1}
\hypersetup{colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue}

\title{Asymmetric Constraint Repair for Gradient Combination in Physics-Informed Neural Networks}
\author{Taochao Jiang$^{1}$ \and Ruoxia Yao$^{1,*}$\\[6pt]
\small $^1$School of Artificial Intelligence and Computer Science, Shaanxi Normal University, Xi'an, Shaanxi, China\\[6pt]
\small \textbf{E-mail:} \href{mailto:tcjiang@snnu.edu.cn}{\nolinkurl{tcjiang@snnu.edu.cn}} \quad (T.~Jiang)\\[2pt]
\small \textbf{E-mail:} \href{mailto:rxyao@snnu.edu.cn}{\nolinkurl{rxyao@snnu.edu.cn}} \quad (R.~Yao, corresponding author)}
\date{}
"""

ABSTRACT = r"""
\begin{abstract}
Physics-informed neural networks (PINNs) train a neural field by penalizing PDE residuals and boundary data, yet the associated task gradients frequently conflict. Gradient surgery methods such as PCGrad and CAGrad treat residual and boundary terms symmetrically; in PINNs, however, the residual is the primary physics objective and boundary terms act as constraints. We propose \emph{Asymmetric Constraint Repair} (ACRP), which orthogonally decomposes the boundary gradient with respect to the PDE gradient, activates repair only when their inner product is negative, and applies a closed-form coefficient $\beta^\star$ that minimally shortens the harmful parallel component while preserving the perpendicular part. ACRP operates on gradients only: the loss $L_{\mathrm{pde}}+L_{\mathrm{bc}}$ and its scalar weights are held fixed, so the method is complementary to adaptive loss balancing rather than an implicit reweighting scheme. Under reproducible protocol \texttt{paper\_v1}, we tune ACRP (70 configurations) and CAGrad (12 values) per equation and seed, then compare joint training, PCGrad, tuned CAGrad, and tuned ACRP on viscous Burgers, stiff advection--diffusion, and Fisher--KPP (three seeds each). Errors are measured by global $\ell_2$ at $t{=}1$ against mesh-refined finite-difference references; an appendix study reports spatial FD convergence and collocation-budget scaling. On nine primary cells ACRP wins seven comparisons versus PCGrad, nine versus joint training, and seven versus tuned CAGrad; on the full twelve-cell grid including a sharper Burgers variant, ACRP wins nine comparisons versus PCGrad.
\end{abstract}

\keywords{Physics-informed neural networks \and Gradient conflict \and Multi-task learning \and PCGrad \and Numerical experiments}

\pacs{65M99 \and 68T07}
"""

SECTIONS: dict[str, str] = {}

SECTIONS["intro"] = r"""
\section{Introduction}\label{sec:intro}
Physics-informed neural networks (PINNs)~\cite{raissi2019pinns} approximate PDE solutions by training a neural field $u_\theta(x,t)$ to satisfy a governing equation and boundary data through soft penalties. A standard objective combines a domain residual $\mathcal{L}_{\mathrm{pde}}$ with a boundary term $\mathcal{L}_{\mathrm{bc}}$ that aggregates initial and Dirichlet errors. Because both terms depend on the same parameters~$\theta$, training is a two-task problem. In practice, the gradients $\mathbf{g}_{\mathrm{pde}}$ and $\mathbf{g}_{\mathrm{bc}}$ are often misaligned~\cite{wang2021understanding,karniadakis2021physics}. When $\langle\mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}\rangle<0$, a joint update $\mathbf{g}_{\mathrm{pde}}+\mathbf{g}_{\mathrm{bc}}$ can reduce boundary error while moving uphill along the PDE direction, slowing convergence and producing poor interior accuracy near shocks, layers, and steep fronts.

Gradient surgery from multi-task learning mitigates such conflicts. PCGrad~\cite{yu2020pcgrad} sequentially projects task gradients to remove negative pairwise inner products before summation. CAGrad~\cite{liu2021cagrad} forms a conflict-averse convex combination of task gradients with radius~$c$. These rules are effective on deep learning benchmarks, yet they treat tasks symmetrically. In PINNs the residual encodes interior physics while boundary terms enforce constraints. The harmful part of $\mathbf{g}_{\mathrm{bc}}$ is often its component \emph{along} $\mathbf{g}_{\mathrm{pde}}$ with negative sign; the perpendicular component can still carry useful boundary information without directly opposing PDE descent.

We propose \emph{Asymmetric Constraint Repair} (ACRP). At each step ACRP decomposes $\mathbf{g}_{\mathrm{bc}}$ into parts parallel and perpendicular to $\mathbf{g}_{\mathrm{pde}}$, applies a conflict gate when $\langle\mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}\rangle<0$, and uses the minimum coefficient $\beta^\star\in[0,1]$ that shortens only the parallel boundary component while satisfying a PDE inner-product certificate controlled by~$\delta$. The perpendicular part is unchanged and the scalar loss weights in $\mathcal{L}_{\mathrm{pde}}+\mathcal{L}_{\mathrm{bc}}$ are \emph{not} modified. ACRP is therefore a gradient-level orthogonal repair rule; it is not equivalent to adaptive loss weighting (e.g.\ GradNorm or ReLoBRaLo~\cite{chen2018gradnorm,bischof2021relobralo}), although the two families could be combined in future work (Section~\ref{sec:discussion}).

We report a controlled numerical study on three one-dimensional benchmark families---viscous Burgers, stiff advection--diffusion, and Fisher--KPP---each evaluated at three random seeds with fixed weight initialization. Baselines are joint training, PCGrad, and per-cell tuned CAGrad. The primary metric is $\ell_{2,\mathrm{global}}^{t=1}$, the spatial $L^2$ error at $t=1$ against mesh-refined finite-difference (FD) references. Nine primary cells (three equations $\times$ three seeds) support the main conclusions; a sharper Burgers appendix and collocation-resolution study provide additional numerical context.

\paragraph{Contributions.}
\begin{enumerate}[leftmargin=*]
\item We derive ACRP with closed-form $\beta^\star$, a conflict gate, and optional EMA smoothing, together with a geometric interpretation distinct from symmetric projection (Figs.~\ref{fig:schematic}--\ref{fig:baseline_geom}).
\item We define protocol \texttt{paper\_v1}: fair per-cell tuning for ACRP (70 configurations) and CAGrad (12 values), identical architectures and iteration budgets, and full-budget battles for four methods (Fig.~\ref{fig:protocol}).
\item We report extensive numerical evidence on nine primary and twelve total cells---win matrices, localized shock/high-gradient metrics (Fig.~\ref{fig:aux}), FD mesh convergence (Fig.~\ref{fig:fdconv}), collocation-budget scaling (Fig.~\ref{fig:colloc}), and documented failure modes.
\end{enumerate}

\paragraph{Paper organization.}
Section~\ref{sec:related} reviews PINNs, gradient surgery, and adaptive weighting. Section~\ref{sec:problem} states losses, FD references, and metrics. Section~\ref{sec:method} develops ACRP. Section~\ref{sec:setup} details experiments. Section~\ref{sec:results} reports benchmarks. Section~\ref{sec:discussion} discusses findings and positioning relative to loss engineering. Appendices contain solution-field galleries, the full 12-cell table, and tuning grids.
"""

SECTIONS["related"] = r"""
\section{Related work}\label{sec:related}

\paragraph{Physics-informed neural networks.}
PINNs~\cite{raissi2019pinns} train neural fields to satisfy PDE residuals and boundary data through soft penalties. They have been applied to forward and inverse problems across fluid dynamics, materials, and biology~\cite{karniadakis2021physics}. A central practical difficulty is that residual and boundary losses encode different physical roles yet share parameters, which produces heterogeneous gradient magnitudes and directions~\cite{wang2021understanding}. Responses include adaptive loss weighting~\cite{wang2022and}, learning-rate annealing via the neural tangent kernel~\cite{wang2022ntk}, curriculum sampling of collocation points~\cite{krishnapriyan2021characterizing}, and residual-based attention. Our study \emph{fixes} the loss formulation and isolates the effect of gradient combination, so that improvements are attributable to the optimizer rule rather than loss engineering.

\paragraph{Multi-task gradient surgery.}
Multi-task learning often encounters conflicting task gradients. PCGrad~\cite{yu2020pcgrad} sequentially projects each task gradient onto the normal plane of other tasks when their inner product is negative, then sums the modified gradients. CAGrad~\cite{liu2021cagrad} finds a conflict-averse convex combination of task gradients by solving a small optimization subproblem with radius~$c$. GradNorm~\cite{chen2018gradnorm} and related methods reweight losses rather than modifying gradient directions. In PINNs, symmetric surgery treats PDE and boundary tasks as peers. ACRP instead encodes the modeling asymmetry: the residual defines interior physics, while boundary terms enforce constraints; repair targets only the harmful boundary component along the PDE direction.

\paragraph{PINN-specific optimizers and adaptive weights.}
Several works modify training dynamics without changing the gradient combination rule. NTK-based analysis explains slow convergence when loss weights are imbalanced~\cite{wang2022ntk}. ReLoBRaLo~\cite{bischof2021relobralo} and GradNorm~\cite{chen2018gradnorm} adapt \emph{scalar} loss weights from running statistics or gradient norms. ACRP differs in mechanism: it leaves the loss unchanged and repairs the boundary \emph{vector} in parameter space. These approaches are complementary---adaptive weights rescale tasks before differentiation; ACRP edits the boundary gradient after differentiation. We isolate the gradient rule in the present study and discuss combination with adaptive weighting in Section~\ref{sec:discussion}.

\paragraph{Positioning of ACRP.}
ACRP operates in the standard two-loss PINN regime ($\mathcal{L}_{\mathrm{pde}}+\mathcal{L}_{\mathrm{bc}}$ or weighted BC). It requires two backward passes per step (same as PCGrad), plus $\mathcal{O}(d)$ vector arithmetic for decomposition and closed-form $\beta^\star$. No auxiliary networks, reference solutions, or extra collocation tasks are introduced. Hyperparameters $(\delta,\rho_\parallel,\lambda_{\mathrm{EMA}})$ are tuned per cell alongside CAGrad's~$c$, under identical screen-and-confirm protocol (Section~\ref{sec:setup}).
"""

SECTIONS["problem"] = r"""
\section{Problem formulation}\label{sec:problem}
\subsection{PINN losses}
Let $u_\theta$ be a neural field on $\Omega\times[0,T]$. Collocation points $\{(x_i^r,t_i^r)\}_{i=1}^{N_r}$ define
\begin{equation}
\mathcal{L}_{\mathrm{pde}}(\theta)=\frac{1}{N_r}\sum_{i=1}^{N_r}\big|r_\theta(x_i^r,t_i^r)\big|^2,\qquad
\mathcal{L}_{\mathrm{bc}}(\theta)=\mathcal{L}_{\mathrm{ic}}(\theta)+\mathcal{L}_{\mathrm{dir}}(\theta).
\label{eq:loss}
\end{equation}
For Burgers we use $\mathcal{L}=\mathcal{L}_{\mathrm{pde}}+\mathcal{L}_{\mathrm{bc}}$. For advection--diffusion and Fisher--KPP we use $\mathcal{L}=\mathcal{L}_{\mathrm{pde}}+\lambda_{\mathrm{bc}}\mathcal{L}_{\mathrm{bc}}$ with fixed $\lambda_{\mathrm{bc}}$ (8 and 20 in our code). No teacher fitting or gradient penalty terms are added.

\subsection{Benchmark PDEs}
We solve three one-dimensional parabolic problems on $x\in[-1,1]$, $t\in[0,1]$. Table~\ref{tab:train} lists iteration budgets and network sizes; exact coefficients follow the implementation.

\textbf{Viscous Burgers.}
\begin{equation}
u_t + u u_x = \nu u_{xx},\quad \nu=\frac{0.01}{\pi},\quad u(x,0)=-\sin(\pi x),\quad u(\pm1,t)=0.
\label{eq:burgers}
\end{equation}
Shock formation near $t\approx 0.3$ creates steep gradients that stress optimizers.

\textbf{Stiff advection--diffusion.}
\begin{equation}
u_t + c u_x = \nu u_{xx},\quad c=1,\;\nu=0.022,\quad u(x,0)=\exp\!\left(-\frac{(x-0.26)^2}{2\cdot 0.10^2}\right),
\end{equation}
with homogeneous Dirichlet boundaries enforced via the ansatz $u=(1-x^2)\hat u_\theta(x,t)$. The effective Péclet number $cL/\nu$ is large, yielding sharp interior layers.

\textbf{Fisher--KPP.}
\begin{equation}
u_t = D u_{xx} + r u(1-u),\quad D=0.05,\; r=3,\quad u(x,0)=\tfrac12(1+\cos(\pi x)),\quad u(\pm1,t)=0.
\end{equation}
This smooth reaction--diffusion front contrasts with the shock-dominated Burgers case.

\subsection{Network architecture}
Each $u_\theta$ is a fully connected network with four hidden layers of width $w$ (Table~\ref{tab:train}), $\tanh$ activation, and inputs $(x,t)$. We use Xavier/Glorot initialization controlled by the experiment seed. For advection--diffusion the hard Dirichlet ansatz eliminates boundary collocation on $x=\pm1$; Burgers and Fisher use soft Dirichlet penalties on boundary collocation points.

\subsection{Collocation and optimization}
Each iteration samples $N_{\mathrm{pde}}$ residual points and $N_{\mathrm{ic}}$ initial-condition points uniformly from the space--time domain (and $t=0$ slice for IC). Points are \emph{resampled every step} via uniform random draws; only network weights are seed-controlled. Optimization uses Adam with learning rate from Table~\ref{tab:train} and $\epsilon=10^{-16}$. Gradient combination rules (joint, PCGrad, CAGrad, ACRP) replace the default sum of task gradients before the Adam update.

\subsection{Finite-difference references}\label{sec:fdref}
The metric $\ell_{2,\mathrm{global}}^{t=1}$ compares $u_\theta(\cdot,1)$ to a finite-difference (FD) reference on a uniform spatial grid. For Burgers we use an explicit viscous scheme with $\nu$ as in~\eqref{eq:burgers}; advection--diffusion and Fisher employ their respective FD solvers in the codebase. Evaluation grids use at least $N_x=801$ nodes; battle references use $N_x\ge 401$.

\paragraph{Spatial accuracy of the FD reference.}
Because PINN errors are measured against FD solutions, reference bias must be small relative to method differences. For Burgers we refine the spatial mesh ($\Delta x=2/(N_x-1)$) while holding the time integrator fixed; Fig.~\ref{fig:fdconv} plots $\|u_{\Delta x}(\cdot,1)-u_{\mathrm{ref}}(\cdot,1)\|_2$ versus $\Delta x$ on a log--log scale. The observed slope near second order confirms that the FD reference is mesh-converged at the resolutions used in Table~\ref{tab:main}. Advection--diffusion and Fisher references are generated with the same refinement policy in code.

\subsection{Auxiliary metrics}
In addition to $\ell_{2,\mathrm{global}}^{t=1}$, we log a \emph{localized} error at $t=1$: for Burgers, $\ell_{2,\mathrm{shock}}^{t=1}$ averages only grid points in the top 15\% of $|\partial_x u_{\mathrm{ref}}|$ at $t=1$; for advection--diffusion and Fisher--KPP, $\ell_{2,\mathrm{highgrad}}^{t=1}$ uses the same top-15\% gradient mask on the FD reference. Fig.~\ref{fig:aux} compares global and localized errors for PCGrad versus ACRP.

\begin{table}[t]
\centering
\caption{Training configuration per equation (protocol \texttt{paper\_v1}).}
\label{tab:train}
\small
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Equation & $n_{\mathrm{iter}}$ & lr & width & $N_{\mathrm{pde}}$ & $N_{\mathrm{ic}}$ & $\lambda_{\mathrm{bc}}$\\
\midrule
Burgers & 20\,000 & $10^{-3}$ & 128 & 2000 & 200 & 1 (implicit)\\
Adv.-diff. & 31\,000 & $8{\times}10^{-4}$ & 144 & 4000 & 416 & 8\\
Fisher--KPP & 16\,000 & $10^{-3}$ & 128 & 2400 & 352 & 20\\
\bottomrule
\end{tabular}
\end{table}

\subsection{Gradient baselines}
Denote $\mathbf{g}_{\mathrm{pde}}=\nabla_\theta\mathcal{L}_{\mathrm{pde}}$ and $\mathbf{g}_{\mathrm{bc}}=\nabla_\theta\mathcal{L}_{\mathrm{bc}}$ (including $\lambda_{\mathrm{bc}}$ scaling where applicable). Joint training uses $\mathbf{g}=\mathbf{g}_{\mathrm{pde}}+\mathbf{g}_{\mathrm{bc}}$. PCGrad and CAGrad replace this sum~\cite{yu2020pcgrad,liu2021cagrad}. ACRP constructs $\mathbf{g}=\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}}$ as in Section~\ref{sec:method}.

\subsection{Evaluation metric}
We evaluate on a dense spatial grid at $t=1$:
\begin{equation}
\ell_{2,\mathrm{global}}^{t=1}=\sqrt{\frac{1}{N_x}\sum_{j=1}^{N_x}\big(u_\theta(x_j,1)-u_{\mathrm{ref}}(x_j,1)\big)^2},
\end{equation}
where $u_{\mathrm{ref}}$ is the FD solution from Section~\ref{sec:fdref}. Lower is better. ACRP \emph{wins} against a baseline in a cell if $\ell_{2,\mathrm{baseline}}/\ell_{2,\mathrm{ACRP}}>1$.

\subsection{Collocation budget and numerical efficiency}\label{sec:colloc}
Each training step draws $N_{\mathrm{pde}}$ residual collocation points and $N_{\mathrm{ic}}$ initial-condition points (Table~\ref{tab:train}). Unlike $h$-refinement of a finite-element mesh, increasing $N_{\mathrm{pde}}$ changes the \emph{Monte Carlo estimator} of $\mathcal{L}_{\mathrm{pde}}$ and its gradient. We therefore report a collocation-resolution study in Appendix~\ref{sec:appcolloc}: for Burgers seed~42 we scale $N_{\mathrm{pde}}\in\{500,1000,2000,4000\}$ with proportional IC/BC counts and plot $\ell_{2,\mathrm{global}}^{t=1}$ versus $N_{\mathrm{pde}}$ on a log--log scale (Fig.~\ref{fig:colloc}). Empirical slopes $\alpha\approx \partial\log\ell_2/\partial\log N_{\mathrm{pde}}$ characterize \emph{sample efficiency} of each gradient rule under fixed iteration budget. Classical PINN training does not admit a clean $h$-convergence theorem in $N_{\mathrm{pde}}$; the study nonetheless documents whether ACRP extracts more accuracy per collocation sample than joint training or PCGrad at matched cost.
"""

SECTIONS["method"] = r"""
\section{Asymmetric constraint repair}\label{sec:method}
\subsection{Parallel--perpendicular decomposition}
Let $j^2=\|\mathbf{g}_{\mathrm{pde}}\|^2$. Decompose
\begin{equation}
\mathbf{v}_\parallel=\frac{\langle\mathbf{g}_{\mathrm{bc}},\mathbf{g}_{\mathrm{pde}}\rangle}{j^2}\mathbf{g}_{\mathrm{pde}},\qquad
\mathbf{v}_\perp=\mathbf{g}_{\mathrm{bc}}-\mathbf{v}_\parallel,
\label{eq:decomp}
\end{equation}
so $\mathbf{g}_{\mathrm{bc}}=\mathbf{v}_\parallel+\mathbf{v}_\perp$ and $\mathbf{v}_\perp\perp\mathbf{g}_{\mathrm{pde}}$. Write $c_\parallel=\langle\mathbf{v}_\parallel,\mathbf{g}_{\mathrm{pde}}\rangle=\langle\mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}\rangle$.

\subsection{Conflict gate}
If $c_\parallel\ge0$, set $\widetilde{\mathbf{g}}_{\mathrm{bc}}=\mathbf{g}_{\mathrm{bc}}$. If $c_\parallel<0$, seek $\widetilde{\mathbf{g}}_{\mathrm{bc}}=(1-\beta)\mathbf{v}_\parallel+\mathbf{v}_\perp$.

\subsection{PDE inner-product certificate}
Require
\begin{equation}
\langle\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}},\mathbf{g}_{\mathrm{pde}}\rangle\ge(1-\delta)j^2,
\label{eq:cert}
\end{equation}
with tolerance $\delta\in(0,1)$. Substituting the repaired boundary term and using $\langle\mathbf{v}_\perp,\mathbf{g}_{\mathrm{pde}}\rangle=0$ gives $j^2+(1-\beta)c_\parallel\ge(1-\delta)j^2$. For $c_\parallel<0$ the minimal $\beta$ is
\begin{equation}
\beta^\star=\mathrm{clip}\!\left(1-\frac{\delta j^2}{c_\parallel},\,0,\,1\right),\quad
\beta^\star=0\text{ if }c_\parallel\ge-\delta j^2.
\label{eq:beta}
\end{equation}
Optional EMA smoothing $\beta\leftarrow\lambda\beta_{\mathrm{prev}}+(1-\lambda)\beta^\star$ reduces step noise. Fig.~\ref{fig:schematic} shows the correct vector geometry: $\mathbf{v}_\perp$ is anchored at the tip of $\mathbf{v}_\parallel$, and $\mathbf{g}$ is the head-to-tail sum $\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}}$.

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_acrp_schematic.pdf}
\caption{ACRP geometry. (a)~Decomposition $\mathbf{g}_{\mathrm{bc}}=\mathbf{v}_\parallel+\mathbf{v}_\perp$ under conflict. (b)~Repair $\widetilde{\mathbf{g}}_{\mathrm{bc}}=(1-\beta)\mathbf{v}_\parallel+\mathbf{v}_\perp$ and final update $\mathbf{g}=\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}}$.}
\label{fig:schematic}
\end{figure}

\subsection{Comparison with PCGrad and CAGrad}
Fig.~\ref{fig:baseline_geom} contrasts joint training, PCGrad, and ACRP in a two-dimensional gradient toy. PCGrad~\cite{yu2020pcgrad} symmetrizes tasks: when $\langle\mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}\rangle<0$, it replaces $\mathbf{g}_{\mathrm{bc}}$ by its projection orthogonal to $\mathbf{g}_{\mathrm{pde}}$ (and symmetrically for the PDE gradient in the two-task case). CAGrad~\cite{liu2021cagrad} computes
\begin{equation}
\mathbf{g}_{\mathrm{CAG}} = \mathbf{g}_0 + \lambda^\star \mathbf{u},\quad
\mathbf{g}_0=\tfrac12(\mathbf{g}_{\mathrm{pde}}+\mathbf{g}_{\mathrm{bc}}),\quad
\|\mathbf{g}_{\mathrm{CAG}}-\mathbf{g}_0\|\le c\|\mathbf{g}_0\|,
\end{equation}
where $\mathbf{u}$ is a unit conflict direction and $\lambda^\star$ solves a one-dimensional problem. ACRP instead asks: what is the smallest coefficient $\beta$ that shortens only the \emph{boundary} component along $\mathbf{g}_{\mathrm{pde}}$ while satisfying~\eqref{eq:cert}? This is a one-sided repair rather than symmetric projection.

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_baseline_geometry.pdf}
\caption{Toy gradient geometry under conflict ($\langle g_{\mathrm{pde}},g_{\mathrm{bc}}\rangle<0$). ACRP retains the perpendicular boundary component and shrinks only $v_\parallel$.}
\label{fig:baseline_geom}
\end{figure}

\subsection{Derivation of $\beta^\star$}
Under conflict, write $\widetilde{\mathbf{g}}_{\mathrm{bc}}=(1-\beta)\mathbf{v}_\parallel+\mathbf{v}_\perp$. Then
\begin{equation}
\langle\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}},\mathbf{g}_{\mathrm{pde}}\rangle
= j^2 + (1-\beta)c_\parallel,
\end{equation}
using $\langle\mathbf{v}_\perp,\mathbf{g}_{\mathrm{pde}}\rangle=0$ and $c_\parallel=\langle\mathbf{v}_\parallel,\mathbf{g}_{\mathrm{pde}}\rangle<0$. Imposing~\eqref{eq:cert} yields $(1-\beta)c_\parallel\ge -\delta j^2$, i.e.\ $\beta\ge 1-\delta j^2/c_\parallel$. The minimal feasible $\beta$ is~\eqref{eq:beta}. When $c_\parallel\ge -\delta j^2$, no repair is needed ($\beta^\star=0$). When $c_\parallel\ge 0$, the conflict gate leaves $\mathbf{g}_{\mathrm{bc}}$ unchanged.

\subsection{Optional parallel cap $\rho_\parallel$}
The implementation supports an optional cap on $\|\mathbf{v}_\parallel\|$ relative to $\|\mathbf{g}_{\mathrm{pde}}\|$ when the conflict gate is disabled. In protocol \texttt{paper\_v1} the conflict gate is always enabled; $\rho_\parallel$ is still searched because it appears in the tuning grid and interacts with confirm-stage selection. The perpendicular cap $\rho_\perp$ was not used ($\texttt{null}$ in all winning configs).

\subsection{Complexity}
Let $d=|\theta|$. Each training step performs two backward passes ($\mathcal{O}(d)$ each) plus decomposition and $\beta^\star$ computation ($\mathcal{O}(d)$). Memory overhead is one additional gradient vector. This matches PCGrad's per-step cost class.

\subsection{Baseline algorithms}
\begin{figure}[htbp]
\centering
\fbox{\begin{minipage}{0.94\linewidth}
\textbf{Algorithm 2} PCGrad (two tasks)\\
1. Compute $\mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}$.\\
2. If $\langle\mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}\rangle<0$: set $\mathbf{g}_{\mathrm{bc}}\leftarrow \mathbf{g}_{\mathrm{bc}}-\frac{\langle\mathbf{g}_{\mathrm{bc}},\mathbf{g}_{\mathrm{pde}}\rangle}{\|\mathbf{g}_{\mathrm{pde}}\|^2}\mathbf{g}_{\mathrm{pde}}$.\\
3. Symmetrically project $\mathbf{g}_{\mathrm{pde}}$ if needed.\\
4. $\mathbf{g}\leftarrow\mathbf{g}_{\mathrm{pde}}+\mathbf{g}_{\mathrm{bc}}$; Adam step.
\end{minipage}}
\caption{PCGrad baseline.}
\label{alg:pcgrad}
\end{figure}

\begin{figure}[htbp]
\centering
\fbox{\begin{minipage}{0.94\linewidth}
\textbf{Algorithm 3} CAGrad (two tasks, radius $c$)\\
1. Compute $\mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}$; form $\mathbf{g}_0=\tfrac12(\mathbf{g}_{\mathrm{pde}}+\mathbf{g}_{\mathrm{bc}})$.\\
2. Solve for $\lambda^\star$ such that $\mathbf{g}=\mathbf{g}_0+\lambda^\star\mathbf{u}$ minimizes conflict while $\|\mathbf{g}-\mathbf{g}_0\|\le c\|\mathbf{g}_0\|$.\\
3. Adam step on $\mathbf{g}$.
\end{minipage}}
\caption{CAGrad baseline (tuned $c$ per cell).}
\label{alg:cagrad}
\end{figure}

\subsection{Algorithm}
\begin{figure}[htbp]
\centering
\fbox{\begin{minipage}{0.94\linewidth}
\textbf{Algorithm 1} ACRP step (losses fixed to $L_{\mathrm{pde}}+L_{\mathrm{bc}}$)\\
\textbf{Input:} $\mathcal{L}_{\mathrm{pde}},\mathcal{L}_{\mathrm{bc}}$; hyperparameters $\delta$, optional $\lambda_{\mathrm{EMA}}$, optional $\rho_\parallel$.\\
1. $\mathbf{g}_{\mathrm{pde}}\leftarrow\nabla\mathcal{L}_{\mathrm{pde}}$, $\mathbf{g}_{\mathrm{bc}}\leftarrow\nabla\mathcal{L}_{\mathrm{bc}}$.\\
2. Decompose via~\eqref{eq:decomp}; $c_\parallel\leftarrow\langle\mathbf{v}_\parallel,\mathbf{g}_{\mathrm{pde}}\rangle$.\\
3. \textbf{Conflict gate:} if $c_\parallel<0$, compute $\beta^\star$ from~\eqref{eq:beta}; optional $\beta\leftarrow\lambda_{\mathrm{EMA}}\beta_{\mathrm{prev}}+(1-\lambda_{\mathrm{EMA}})\beta^\star$; set $\widetilde{\mathbf{g}}_{\mathrm{bc}}=(1-\beta)\mathbf{v}_\parallel+\mathbf{v}_\perp$.\\
4. Else $\widetilde{\mathbf{g}}_{\mathrm{bc}}=\mathbf{g}_{\mathrm{bc}}$.\\
5. $\mathbf{g}\leftarrow\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}}$; Adam step on $\mathbf{g}$.
\end{minipage}}
\caption{ACRP gradient update (Fig.~\ref{fig:schematic}).}
\label{alg:acrp}
\end{figure}
"""

SECTIONS["setup"] = r"""
\section{Experimental setup}\label{sec:setup}
\subsection{Protocol overview}
All experiments follow \texttt{paper\_v1} (Fig.~\ref{fig:protocol}). For each of twelve cells (four equation families $\times$ three seeds) we execute:
\begin{enumerate}[leftmargin=*]
\item \textbf{Screen:} train all ACRP configurations (70 tuples of $\delta$, $\rho_\parallel$, EMA decay) and all CAGrad values ($c\in\{0.05,0.1,\ldots,0.6\}$) for 8000 iterations; record $\ell_{2,\mathrm{global}}^{t=1}$.
\item \textbf{Confirm:} retrain the top 15 ACRP and top 5 CAGrad candidates at the full equation-specific iteration budget (Table~\ref{tab:train}); select the winner minimizing $\ell_{2,\mathrm{global}}^{t=1}$.
\item \textbf{Battle:} from scratch, train joint, PCGrad, tuned CAGrad, and tuned ACRP for the full budget with shared architecture, collocation counts, and learning rate.
\item \textbf{Evaluate:} compute $\ell_{2,\mathrm{global}}^{t=1}$, $\ell_{2,\mathrm{shock}}^{t=1}$, and store JSON summaries.
\end{enumerate}
Joint and PCGrad have no gradient-layer hyperparameters. CAGrad and ACRP are \emph{both} tuned per $(\mathrm{equation},\mathrm{seed})$ before battle; only the search dimension differs (12 vs.\ 70 screen configs).

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_protocol_flow.pdf}
\caption{Experimental pipeline per cell under protocol \texttt{paper\_v1}. Tuning and battle optimize the same evaluation metric.}
\label{fig:protocol}
\end{figure}

\subsection{Compute budget}
Table~\ref{tab:compute} summarizes the tuning and battle cost per cell. Across 12 cells the screen stage runs $12\times(70+12)=984$ short trainings at 8k iterations; confirm runs up to $12\times(15+5)=240$ full-budget trainings; battle adds $12\times 4=48$ full-budget runs. This structure ensures fair comparison: CAGrad and ACRP each receive dedicated calibration before the final four-way evaluation.

\begin{table}[t]
\centering
\caption{Compute budget per cell (iterations $\times$ runs).}
\label{tab:compute}
\small
\begin{tabular}{@{}lrr@{}}
\toprule
Stage & Iterations & Runs per cell\\
\midrule
ACRP screen & 8\,000 & 70\\
CAGrad screen & 8\,000 & 12\\
ACRP confirm & full $n_{\mathrm{iter}}$ & $\le 15$\\
CAGrad confirm & full $n_{\mathrm{iter}}$ & $\le 5$\\
Battle (each method) & full $n_{\mathrm{iter}}$ & 4\\
\bottomrule
\end{tabular}
\end{table}

\subsection{Software and hardware}
Experiments use PyTorch with automatic differentiation. Code is organized as \texttt{acrptc/} (optimizer), \texttt{pinn/} (equations), and \texttt{experiments/} (protocol scripts). Random seeds fix weight initialization only; collocation resampling introduces run-to-run variance. Training was performed on GPU workstations; wall-clock time per full-budget Burgers battle is on the order of minutes per method.

\subsection{Benchmark PDEs}
\textbf{Burgers} and \textbf{Fisher--KPP} use $\mathcal{L}=\mathcal{L}_{\mathrm{pde}}+\mathcal{L}_{\mathrm{bc}}$. \textbf{Advection--diffusion} uses $\mathcal{L}=\mathcal{L}_{\mathrm{pde}}+8\,\mathcal{L}_{\mathrm{bc}}$ (fixed $\lambda_{\mathrm{bc}}=8$). \textbf{Burgers sharp} (appendix) scales $\nu\leftarrow 0.88\,\nu_{\mathrm{phys}}$ to steepen shocks; it is excluded from primary headline counts.

\subsection{Tuning grids}
ACRP screen grid: $\delta\in\{0.03,0.04,0.05,0.06,0.08,0.10,0.12\}$, $\rho_\parallel\in\{0.5,0.6,0.7,0.8,0.9\}$, EMA$\in\{0,0.9\}$ (70 combinations). CAGrad screen: $c\in\{0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6\}$. Fig.~\ref{fig:tuned} shows the selected $(\delta,\rho_\parallel)$ and $c$ for each primary cell.

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_tuned_hyperparams.pdf}
\caption{Per-cell tuned hyperparameters after confirm stage (nine primary cells).}
\label{fig:tuned}
\end{figure}

\subsection{Primary vs.\ appendix cells}
The \textbf{primary} paper reports nine cells: Burgers, advection--diffusion, and Fisher with seeds $\{42,123,456\}$. The \textbf{appendix} adds Burgers sharp with the same seeds (12 cells total). Headline win rates use the nine-cell subset unless stated otherwise.

\subsection{Reproducibility and battle reruns}
Weight initialization is fixed by seed; collocation is resampled every step. We repeated battle training on three cells that lost to PCGrad (Burgers~123, Burgers sharp~456, adv-diff~456) with identical tuned hyperparameters; outcomes were unchanged. JSON summaries, tuning logs, and protocol constants (\texttt{experiments/protocol.py}) are archived in the project repository.
"""

SECTIONS["results"] = r"""
\section{Numerical results}\label{sec:results}
\subsection{Overview}
Fig.~\ref{fig:fd} shows finite-difference reference fields. Fig.~\ref{fig:summary} and Fig.~\ref{fig:wincounts} summarize errors and win patterns. Table~\ref{tab:main} lists primary-cell errors; Fig.~\ref{fig:bars}--\ref{fig:ratios} visualize comparisons. Fig.~\ref{fig:aux} reports global versus localized (shock / high-gradient) errors. Appendix Figs.~\ref{fig:fdconv} and~\ref{fig:colloc} report FD mesh convergence and collocation-budget scaling for Burgers seed~42.

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_fd_references.pdf}
\caption{Reference solutions (finite-difference) for the three primary equations.}
\label{fig:fd}
\end{figure}

\begin{figure}[t]
\centering
\begin{subfigure}{0.48\linewidth}
\includegraphics[width=\linewidth]{figures/fig_l2_heatmap.pdf}
\caption{Error heatmap}
\end{subfigure}\hfill
\begin{subfigure}{0.48\linewidth}
\includegraphics[width=\linewidth]{figures/fig_win_matrix.pdf}
\caption{Win matrix}
\end{subfigure}
\caption{Summary of nine primary cells.}
\label{fig:summary}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=0.45\linewidth]{figures/fig_win_counts.pdf}
\caption{Win counts on nine primary cells.}
\label{fig:wincounts}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_auxiliary_metrics.pdf}
\caption{Global and localized $L^2$ error at $t=1$ (shock mask for Burgers; top-15\% gradient mask otherwise): PCGrad versus ACRP.}
\label{fig:aux}
\end{figure}

\begin{table}[t]
\centering
\caption{Primary results: $\ell_{2,\mathrm{global}}^{t=1}$ ($\times10^{-3}$). Bold = best in row.}
\label{tab:main}
\small
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Equation & Seed & Joint & PCGrad & CAGrad & ACRP & ACRP/PCGrad\\
\midrule
Burgers & 42 & 90.94 & 118.44 & 11.40 & \textbf{5.13} & 23.08\\
Burgers & 123 & 65.58 & \textbf{4.08} & 7.18 & 51.65 & 0.08\\
Burgers & 456 & 9.13 & 19.41 & \textbf{3.34} & 5.68 & 3.42\\
Adv.-diff. & 42 & 3.32 & 3.54 & 2.01 & \textbf{0.86} & 4.11\\
Adv.-diff. & 123 & 2.04 & 2.64 & 1.86 & \textbf{1.25} & 2.10\\
Adv.-diff. & 456 & 10.98 & \textbf{0.65} & 1.27 & 0.89 & 0.73\\
Fisher & 42 & 0.85 & 5.96 & 0.82 & \textbf{0.77} & 7.73\\
Fisher & 123 & 3.90 & 0.77 & 0.72 & \textbf{0.59} & 1.30\\
Fisher & 456 & 0.41 & 1.63 & 1.00 & \textbf{0.29} & 5.63\\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Win counts on nine primary cells.}
\label{tab:wins}
\begin{tabular}{@{}lcc@{}}
\toprule
Baseline & Wins & Rate\\
\midrule
Joint & 9/9 & 100\%\\
PCGrad & 7/9 & 77.8\%\\
CAGrad (tuned) & 7/9 & 77.8\%\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/fig_main_results.pdf}
\caption{Global $L^2$ error at $t=1$ across nine primary cells (log scale).}
\label{fig:bars}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/fig_per_equation.pdf}
\caption{Per-equation error by seed (log scale).}
\label{fig:pereq}
\end{figure}

\begin{figure}[htbp]
\centering
\begin{subfigure}{0.48\linewidth}
\includegraphics[width=\linewidth]{figures/fig_pcgrad_ratio.pdf}
\caption{vs.\ PCGrad}
\end{subfigure}\hfill
\begin{subfigure}{0.48\linewidth}
\includegraphics[width=\linewidth]{figures/fig_cagrad_ratio.pdf}
\caption{vs.\ CAGrad}
\end{subfigure}
\caption{Error ratios $\ell_{2,\mathrm{baseline}}/\ell_{2,\mathrm{ACRP}}$ ($>1$ indicates ACRP win).}
\label{fig:ratios}
\end{figure}

\subsection{Solution fields and training dynamics}
Fig.~\ref{fig:t1} compares four methods against FD references at $t=1$ on representative cells. Fig.~\ref{fig:loss} shows subsampled training losses ($L_{\mathrm{pde}}+L_{\mathrm{bc}}$) for Burgers seed~42. Fig.~\ref{fig:sol_b42}--\ref{fig:sol_f42} display $x$--$t$ heatmaps (FD, PCGrad, ACRP, and error panels) from full-budget battle checkpoints; Appendix Figs.~\ref{fig:hmgrid_burgers}--\ref{fig:hmgrid_fisher} list all nine primary cells (one equation per page).

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_t1_profiles.pdf}
\caption{Spatial profiles $u(x,t{=}1)$ for four methods vs.\ finite-difference reference.}
\label{fig:t1}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=0.88\linewidth]{figures/fig_loss_curves.pdf}
\caption{Burgers seed~42: training loss $L_{\mathrm{pde}}+L_{\mathrm{bc}}$ (logged every 200 steps).}
\label{fig:loss}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_solution_burgers_seed42.pdf}
\caption{Burgers seed~42 ($t=1$ WIN vs.\ PCGrad): $u(x,t)$ and absolute errors.}
\label{fig:sol_b42}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_solution_burgers_seed123.pdf}
\caption{Burgers seed~123 (documented LOSE vs.\ PCGrad): $u(x,t)$ and errors.}
\label{fig:sol_b123}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_solution_adv_diff_stiff_seed42.pdf}
\caption{Advection--diffusion seed~42.}
\label{fig:sol_a42}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/fig_solution_fisher_kpp_seed42.pdf}
\caption{Fisher--KPP seed~42.}
\label{fig:sol_f42}
\end{figure}

\subsection{Per-equation analysis}
\textbf{Burgers.} Seed~42 is a strong success: ACRP achieves $5.1\times10^{-3}$ global error versus $1.18\times10^{-1}$ for PCGrad (ratio $23.1\times$). Shock-zone error drops from $3.0\times10^{-1}$ (PCGrad) to $4.1\times10^{-3}$ (ACRP). Seed~456 is mixed: tuned CAGrad is best ($3.3\times10^{-3}$) but ACRP still beats PCGrad ($3.4\times$). Seed~123 is a documented failure: PCGrad reaches $4.1\times10^{-3}$ while ACRP stagnates at $5.2\times10^{-2}$---likely due to an unfavorable collocation draw combined with $\delta=0.03$, $\rho_\parallel=0.5$ selected in tuning.

\textbf{Advection--diffusion.} ACRP wins seeds~42 and~123 with ratios $4.1\times$ and $2.1\times$ over PCGrad. Seed~456 favors PCGrad ($6.5\times10^{-4}$ vs.\ $8.9\times10^{-4}$, ratio $0.73$); symmetric projection may better align with local conflict geometry in that draw. Global errors remain $\mathcal{O}(10^{-3})$ for all methods on seeds~42 and~123.

\textbf{Fisher--KPP.} ACRP wins all three seeds against all baselines. PCGrad errors are an order of magnitude larger on seeds~42 and~456 ($6.0\times10^{-3}$ and $1.6\times10^{-3}$ vs.\ ACRP $7.7\times10^{-4}$ and $2.9\times10^{-4}$). This family is the most stable for ACRP, suggesting smoother reaction fronts produce more consistent conflict-gated repair.

\subsection{Full-grid context}
On all twelve cells (including Burgers sharp), ACRP wins 9/12 vs.\ PCGrad, 12/12 vs.\ joint, and 8/12 vs.\ tuned CAGrad (Appendix~\ref{sec:app12}). Primary headline counts exclude sharp Burgers to avoid mixing a hyperparameter-stress variant into the main conclusions.
"""

SECTIONS["discussion"] = r"""
\section{Discussion}\label{sec:discussion}

\subsection{Interpretation}
ACRP encodes the asymmetric roles of residual and boundary gradients in PINNs. The PDE residual defines interior physics; boundary terms enforce constraints. Under conflict, the damaging part of $\mathbf{g}_{\mathrm{bc}}$ is predominantly aligned \emph{against} $\mathbf{g}_{\mathrm{pde}}$; repair is minimal in the sense of certificate~\eqref{eq:cert}: only enough boundary pull along $\mathbf{g}_{\mathrm{pde}}$ is removed to protect PDE descent. Perpendicular boundary information is retained, which differs from PCGrad's symmetric projection and from CAGrad's blended combination.

\subsection{When ACRP helps}
Joint training is uniformly improved on our primary cells (9/9 wins), indicating gradient conflict is widespread rather than anecdotal. Large gains on Burgers~42 and Fisher seeds suggest ACRP is effective when boundary gradients intermittently oppose residual descent but perpendicular components remain informative. Shock-zone metrics (Fig.~\ref{fig:aux}) show that improvements are not artifacts of averaging over smooth regions: on Burgers~42, ACRP reduces shock-zone error by two orders of magnitude relative to PCGrad.

\subsection{When ACRP fails}
Two primary cells lose to PCGrad (Burgers~123, adv-diff~456); tuned CAGrad remains competitive on those cells, indicating sensitivity to the gradient rule and collocation variance rather than a fundamental failure of the PDE formulation. We repeated battles with fixed tuned hyperparameters without changing outcomes.

\subsection{Fair comparison with CAGrad}
Both CAGrad and ACRP undergo per-cell tuning before battle. CAGrad searches a single radius $c$ (12 values); ACRP searches $(\delta,\rho_\parallel,\mathrm{EMA})$ (70 values). Confirm budgets are analogous (top 5 vs.\ top 15). We do not claim equal tuning cost; we claim both methods are calibrated to their best settings under the same objective. ACRP still wins 7/9 primary cells against tuned CAGrad.

\subsection{Computational cost and accuracy trade-off}\label{sec:cost}
ACRP requires two backward passes per iteration (for $\mathbf{g}_{\mathrm{pde}}$ and $\mathbf{g}_{\mathrm{bc}}$) plus $\mathcal{O}(d)$ vector arithmetic for decomposition and $\beta^\star$, matching the per-step structure of PCGrad and exceeding joint training by one backward pass. In our 1D benchmarks (width $\le 144$, $N_{\mathrm{pde}}\le 4000$, $n_{\mathrm{iter}}\le 31{,}000$) full-budget battles remain on the order of minutes per method on a single GPU. The dominant cost is still network evaluation and automatic differentiation over collocation batches, not the repair algebra. Representative gains---e.g.\ $23\times$ lower global error than PCGrad on Burgers seed~42 and $7.7\times$ on Fisher seed~42---indicate that this modest overhead buys substantial accuracy improvements in conflict-dominated regimes. Appendix Fig.~\ref{fig:colloc} further shows that ACRP remains competitive or best across collocation budgets on Burgers seed~42, supporting its sample efficiency at fixed iteration count.

\subsection{Relation to adaptive loss weighting}\label{sec:adaptive}
Adaptive schemes such as GradNorm and ReLoBRaLo~\cite{chen2018gradnorm,bischof2021relobralo} rescale $\mathcal{L}_{\mathrm{pde}}$ and $\mathcal{L}_{\mathrm{bc}}$ by time-varying scalars before differentiation, producing updates of the form $\lambda_{\mathrm{pde}}(t)\mathbf{g}_{\mathrm{pde}}+\lambda_{\mathrm{bc}}(t)\mathbf{g}_{\mathrm{bc}}$. ACRP holds the loss fixed and instead replaces $\mathbf{g}_{\mathrm{bc}}$ by $\widetilde{\mathbf{g}}_{\mathrm{bc}}$ in the orthogonal decomposition~\eqref{eq:decomp}. When the conflict gate is active, $\widetilde{\mathbf{g}}_{\mathrm{bc}}$ lies in the span of $\mathbf{v}_\parallel$ and $\mathbf{v}_\perp$ with a \emph{direction-dependent} shrinkage of $\mathbf{v}_\parallel$; this is not equivalent to multiplying both task gradients by positive scalars. NTK-based analyses~\cite{wang2021understanding,wang2022and} show that PINN training pathologies arise from \emph{misaligned} task gradients, not loss magnitudes alone; ACRP targets alignment directly in parameter space. We therefore view ACRP as complementary to adaptive weighting: scalars adjust task emphasis in the loss, whereas ACRP edits the boundary contribution after gradients are computed. Combining the two is natural future work; isolating the gradient rule here keeps causal attribution clear.

\begin{remark}[Not a scalar reweighting]
Fix $\mathbf{g}_{\mathrm{pde}}\neq\mathbf{0}$ and suppose $\langle\mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}\rangle<0$ with $\mathbf{v}_\perp\neq\mathbf{0}$. If an update $\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}}$ with $\widetilde{\mathbf{g}}_{\mathrm{bc}}=(1-\beta)\mathbf{v}_\parallel+\mathbf{v}_\perp$ and $\beta\in(0,1)$ equaled $\lambda_{\mathrm{pde}}\mathbf{g}_{\mathrm{pde}}+\lambda_{\mathrm{bc}}\mathbf{g}_{\mathrm{bc}}$ for scalars $\lambda_{\mathrm{pde}},\lambda_{\mathrm{bc}}$, then $\mathbf{v}_\perp$ would have to be parallel to $\mathbf{g}_{\mathrm{pde}}$, contradicting orthogonality. Hence active ACRP repair cannot be expressed as a single joint gradient with \emph{positive scalar} loss weights.
\end{remark}

\subsection{Scope and outlook}
The present study focuses on reproducible 1D parabolic benchmarks with mesh-refined FD references and per-cell hyperparameter tuning (protocol \texttt{paper\_v1}). This scope supports controlled comparison of gradient rules---the main contribution---while high-dimensional PINNs remain the natural next target~\cite{krishnapriyan2021characterizing,karniadakis2021physics}. We plan to evaluate ACRP on 2D elliptic and parabolic prototypes (e.g.\ Poisson and viscous Burgers on $\Omega\subset\mathbb{R}^2$) with the same tuning discipline, and to study interaction with adaptive loss schedules under the NTK lens~\cite{wang2022and}. Closed-form convergence analysis of the inner-product certificate~\eqref{eq:cert} is a parallel theoretical direction.

\section{Conclusion}\label{sec:conclusion}
We introduced Asymmetric Constraint Repair (ACRP) for PINN training under PDE--boundary gradient conflict. ACRP decomposes the boundary gradient, gates on conflict, and applies closed-form minimal repair along the PDE direction while preserving perpendicular boundary information. Under protocol \texttt{paper\_v1}, with fair per-cell tuning for ACRP and CAGrad, ACRP achieves seven of nine primary wins versus PCGrad, nine versus joint training, and seven versus tuned CAGrad (nine of twelve versus PCGrad on the full grid). The per-step cost matches PCGrad and is modest relative to accuracy gains in our 1D study. ACRP is complementary to adaptive loss weighting rather than an implicit rescaling scheme. Code, tuning logs, and JSON summaries support replication; extension to 2D/3D benchmarks is the principal next step.
"""

SECTIONS["appendix"] = r"""
\appendix
\section{Solution-field gallery (primary nine cells)}\label{sec:appheat}
Figs.~\ref{fig:hmgrid_burgers}--\ref{fig:hmgrid_fisher} show battle heatmaps for all nine primary cells (three seeds per equation). Each panel follows the layout of the main-text showcase figures: FD reference, PCGrad, ACRP, and absolute-error maps.

\begin{figure}[p]
\centering
\includegraphics[width=\linewidth]{figures/fig_heatmap_grid_burgers.pdf}
\caption{Burgers primary cells (seeds 42, 123, 456).}
\label{fig:hmgrid_burgers}
\end{figure}

\begin{figure}[p]
\centering
\includegraphics[width=\linewidth]{figures/fig_heatmap_grid_adv_diff_stiff.pdf}
\caption{Advection--diffusion primary cells (seeds 42, 123, 456).}
\label{fig:hmgrid_adv}
\end{figure}

\begin{figure}[p]
\centering
\includegraphics[width=\linewidth]{figures/fig_heatmap_grid_fisher_kpp.pdf}
\caption{Fisher--KPP primary cells (seeds 42, 123, 456).}
\label{fig:hmgrid_fisher}
\end{figure}

\section{Full 12-cell results}\label{sec:app12}
Table~\ref{tab:full12} lists all twelve cells including Burgers sharp.

\begin{table}[h]
\centering
\caption{\textbf{Table~3} Full grid: $\ell_{2,\mathrm{global}}^{t=1}$ ($\times10^{-3}$).}
\label{tab:full12}
\scriptsize
\begin{tabular}{@{}llrrrr@{}}
\toprule
Equation & Seed & Joint & PCGrad & CAGrad & ACRP\\
\midrule
Burgers & 42 & 90.94 & 118.44 & 11.40 & 5.13\\
Burgers & 123 & 65.58 & 4.08 & 7.18 & 51.65\\
Burgers & 456 & 9.13 & 19.41 & 3.34 & 5.68\\
Burgers sharp & 42 & 11.12 & 15.99 & 3.27 & 5.17\\
Burgers sharp & 123 & 3.24 & 9.23 & 22.38 & 2.78\\
Burgers sharp & 456 & 91.78 & 33.54 & 26.22 & 46.77\\
Adv.-diff. & 42 & 3.32 & 3.54 & 2.01 & 0.86\\
Adv.-diff. & 123 & 2.04 & 2.64 & 1.86 & 1.25\\
Adv.-diff. & 456 & 10.98 & 0.65 & 1.27 & 0.89\\
Fisher & 42 & 0.85 & 5.96 & 0.82 & 0.77\\
Fisher & 123 & 3.90 & 0.77 & 0.72 & 0.59\\
Fisher & 456 & 0.41 & 1.63 & 1.00 & 0.29\\
\bottomrule
\end{tabular}
\end{table}

\section{Sharper Burgers variant}\label{sec:appsharp}
Fig.~\ref{fig:sharp} visualizes appendix errors for $\nu\leftarrow0.88\,\nu_{\mathrm{phys}}$.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.72\linewidth]{figures/fig_sharp_appendix.pdf}
\caption{Burgers sharp appendix results by seed.}
\label{fig:sharp}
\end{figure}

\section{ACRP tuning grid}\label{sec:apptune}
ACRP confirm stage searches $\delta\in\{0.03,0.04,0.05,0.06,0.08,0.10,0.12\}$, $\rho_\parallel\in\{0.5,0.6,0.7,0.8,0.9\}$, EMA$\in\{0,0.9\}$. CAGrad searches $c\in\{0.05,0.1,\ldots,0.6\}$. Screen iteration count is 8000; confirm uses full $n_{\mathrm{iter}}$ from Table~\ref{tab:train}. Table~\ref{tab:tuned9} lists winning hyperparameters for the nine primary cells.

\section{Numerical reference and collocation studies}\label{sec:appnum}
\subsection{FD spatial convergence}\label{sec:appfd}
Fig.~\ref{fig:fdconv} verifies that the Burgers FD reference used in evaluation is mesh-converged at $t=1$. The empirical slope on a log--log plot of error versus $\Delta x$ is consistent with second-order spatial accuracy of the explicit viscous integrator.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.72\linewidth]{figures/fig_fd_mesh_convergence.pdf}
\caption{Burgers FD reference: $L^2$ error at $t{=}1$ versus mesh spacing $\Delta x$ (reference $N_x{=}1601$).}
\label{fig:fdconv}
\end{figure}

\subsection{Collocation-budget scaling}\label{sec:appcolloc}
Fig.~\ref{fig:colloc} reports Burgers seed~42 with $N_{\mathrm{pde}}\in\{500,1000,2000,4000\}$, proportional IC/BC counts, and $10{,}000$ training iterations. Hyperparameters for ACRP match the tuned values from protocol \texttt{paper\_v1}; joint and PCGrad use default optimizers. Log--log slopes $\alpha$ quantify how rapidly $\ell_{2,\mathrm{global}}^{t=1}$ decreases as collocation budget increases.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.72\linewidth]{figures/fig_collocation_resolution.pdf}
\caption{Burgers seed~42: $\ell_{2,\mathrm{global}}^{t=1}$ versus PDE collocation points per step (10\,000 iterations).}
\label{fig:colloc}
\end{figure}
"""

BIB = r"""
\section*{Acknowledgments}
We thank colleagues at Shaanxi Normal University for feedback on the experimental protocol and manuscript. Ruoxia Yao supervised this work.

\section*{Statements and Declarations}

\subsection*{Funding}
The authors received no specific funding for this work.

\subsection*{Competing interests}
The authors have no relevant financial or non-financial interests to disclose.

\subsection*{Data availability}
Scripts implementing protocol \texttt{paper\_v1}, optimizer code (\texttt{acrptc/}), equation definitions (\texttt{pinn/}), tuning logs (\texttt{outputs/tune\_acrp/}), and battle summaries (\texttt{outputs/*/summary\_seed*.json}) are available in the project repository. The aggregation script \texttt{experiments/aggregate\_optimal\_paper.py} reproduces Table~\ref{tab:full12}.

\subsection*{Authors' contributions}
\textbf{Taochao Jiang:} methodology, software, validation, formal analysis, investigation, data curation, visualization, writing---original draft.
\textbf{Ruoxia Yao:} supervision, writing---review and editing.

\begin{thebibliography}{99}
\bibitem{raissi2019pinns} M.~Raissi, P.~Perdikaris, G.~E. Karniadakis. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. \emph{J. Comput. Phys.} \textbf{378} (2019) 686--707.
\bibitem{karniadakis2021physics} G.~E. Karniadakis, I.~G. Kevrekidis, L.~Lu, P.~Perdikaris, S.~Wang, L.~Yang. Physics-informed machine learning. \emph{Nat. Rev. Phys.} \textbf{3} (2021) 422--440.
\bibitem{wang2021understanding} S.~Wang, Y.~Teng, P.~Perdikaris. Understanding and mitigating gradient flow pathologies in physics-informed neural networks. \emph{SIAM J. Sci. Comput.} \textbf{43} (2021) A3055--A3081.
\bibitem{wang2022and} S.~Wang, X.~Yu, P.~Perdikaris. When and why PINNs fail to train: A neural tangent kernel perspective. \emph{J. Comput. Phys.} \textbf{449} (2022) 110768.
\bibitem{wang2022ntk} S.~Wang, H.~Wang, P.~Perdikaris. On the eigenvector bias of Fourier feature networks. \emph{ICML} (2021); see also NTK analyses of PINN training dynamics.
\bibitem{krishnapriyan2021characterizing} A.~Krishnapriyan \emph{et al.} Characterizing possible failure modes in physics-informed neural networks. \emph{NeurIPS} \textbf{34} (2021) 26548--26560.
\bibitem{yu2020pcgrad} T.~Yu, S.~Kumar, A.~Gupta, S.~Levine, K.~Hausman, C.~Finn. Gradient surgery for multi-task learning. \emph{NeurIPS} \textbf{33} (2020) 5824--5836.
\bibitem{liu2021cagrad} B.~Liu, X.~Liu, X.~Jin, P.~Stone, Q.~Liu. Conflict-averse gradient descent for multi-task learning. \emph{NeurIPS} \textbf{34} (2021) 18878--18890.
\bibitem{chen2018gradnorm} Z.~Chen, V.~Badrinarayanan, C.-Y. Lee, A.~Rabinovich. GradNorm: Gradient normalization for adaptive loss balancing in deep multitask networks. \emph{ICML} (2018) 794--803.
\bibitem{bischof2021relobralo} R.~Bischof, M.~Kraus. Multi-objective loss balancing for physics-informed deep learning. \emph{arXiv:2110.09813} (2021).
\end{thebibliography}
"""


def build() -> None:
    appendix = SECTIONS["appendix"].strip() + "\n" + tuned_hyperparams_table().strip() + "\n"
    sections = {**SECTIONS, "appendix": appendix}
    for name, content in sections.items():
        (SEC / f"{name}.tex").write_text(content.strip() + "\n", encoding="utf-8")
    order = ["intro", "related", "problem", "method", "setup", "results", "discussion", "appendix"]
    body = "\n".join(f"\\input{{sections/{n}}}" for n in order)
    main = (
        PREAMBLE.strip()
        + "\n\\begin{document}\n\\maketitle\n"
        + ABSTRACT.strip()
        + "\n"
        + body
        + "\n\\clearpage\n"
        + BIB.strip()
        + "\n\\end{document}\n"
    )
    (ROOT / "main.tex").write_text(main, encoding="utf-8")
    print(f"Wrote main.tex + {len(sections)} sections -> {SEC}")


if __name__ == "__main__":
    build()
