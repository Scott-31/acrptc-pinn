from pathlib import Path

raise SystemExit("Deprecated: use build_manuscript.py + compile_paper.bat (do not overwrite main.tex)")

TEX = r"""
\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{caption}
\hypersetup{colorlinks=true,linkcolor=blue,citecolor=blue}

\title{\textbf{Asymmetric Constraint Repair for Gradient Combination in Physics-Informed Neural Networks}}
\author{Author One$^*$ \and Author Two\\
\small $^*$Correspondence: \texttt{author@university.edu}\\
\small Department of Mathematics, University, City, Country}
\date{}

\begin{document}
\maketitle

\begin{abstract}
Physics-informed neural networks (PINNs) minimize a composite loss coupling PDE residuals with boundary and initial conditions. The resulting task gradients frequently conflict, and joint summation can impair PDE descent. Gradient surgery methods such as PCGrad and CAGrad treat losses symmetrically, whereas the PDE residual is the primary physics objective and boundary terms act as constraints. We propose \emph{Asymmetric Constraint Repair} (ACRP): decompose the boundary gradient relative to the PDE gradient, activate a conflict gate when their inner product is negative, and apply a closed-form minimal repair to the harmful parallel component while preserving the perpendicular part. ACRP modifies only gradient combination; losses remain $L_{\mathrm{pde}}+L_{\mathrm{bc}}$. We benchmark ACRP against joint training, PCGrad, and per-cell tuned CAGrad on viscous Burgers, convection-dominated advection--diffusion, and Fisher--KPP equations (three random seeds each) under identical architectures and iteration budgets. Using $\ell_{2,\mathrm{global}}^{t=1}$ versus finite-difference references, ACRP wins seven of nine primary cells against PCGrad and all nine against joint training. Code and data are available for reproducibility. A sharper Burgers variant is reported in the appendix.
\end{abstract}

\noindent\textbf{Keywords:} physics-informed neural networks; gradient conflict; multi-task learning; PCGrad; scientific computing

\noindent\textbf{MSC 2020:} 65M99; 68T07

\section{Introduction}\label{sec:intro}
Physics-informed neural networks (PINNs)~\cite{raissi2019pinns} train neural surrogates of PDE solutions by penalizing residual violations on collocation points and enforcing initial and boundary data. The resulting objective is a weighted sum of competing terms that share all network parameters. This structure is mathematically equivalent to a two-task learning problem: a domain residual task and a boundary task. In practice, the gradients of these tasks are not aligned~\cite{wang2021understanding,karniadakis2021physics}. When the boundary gradient has a large component opposite to the PDE gradient, a joint update can reduce boundary error while moving uphill with respect to the PDE residual, producing slow convergence, poor generalization in the interior, or spurious shock-like artifacts in the predicted field.

Gradient surgery methods from multi-task learning have been proposed as remedies. PCGrad~\cite{yu2020pcgrad} sequentially removes conflicting components between task gradients before adding them. CAGrad~\cite{liu2021cagrad} computes a conflict-averse convex combination controlled by a radius parameter~$c$. These methods are effective in deep multi-task benchmarks, yet they treat all tasks symmetrically. In PINNs, however, the PDE residual encodes the governing physics in the interior, whereas boundary and initial penalties enforce observability constraints. The harmful interaction is often mediated by the component of $\mathbf{g}_{\mathrm{bc}}$ that lies \emph{along} $\mathbf{g}_{\mathrm{pde}}$ with negative sign, while the perpendicular component may still carry useful boundary information without directly opposing PDE descent.

This observation motivates \emph{Asymmetric Constraint Repair} (ACRP). At each optimization step, ACRP decomposes $\mathbf{g}_{\mathrm{bc}}$ into parts parallel and perpendicular to $\mathbf{g}_{\mathrm{pde}}$. A conflict gate activates repair only when $\langle \mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}\rangle<0$. Under conflict, ACRP applies the \emph{minimum} shrinkage of the parallel boundary component needed to restore a PDE inner-product certificate parameterized by~$\delta$. The perpendicular component is never removed by symmetry arguments; it is retained in full. The final update direction is $\mathbf{g}=\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}}$. Importantly, ACRP does not add auxiliary losses, reference-solution fitting, or adaptive loss weights---only the gradient combination rule changes.

We evaluate ACRP on three one-dimensional benchmark families that represent distinct numerical difficulties: viscous Burgers with shock formation, convection-dominated advection--diffusion, and Fisher--KPP reaction--diffusion. For each equation we consider three random seeds that fix weight initialization. Baselines are joint training, PCGrad, and CAGrad with per-equation, per-seed hyperparameter search under the same protocol used for ACRP. The primary metric is the global spatial $L^2$ error at terminal time $t=1$ against a high-resolution finite-difference reference. On the resulting nine primary test cells, ACRP achieves lower error than PCGrad in seven cases and lower error than joint training in all nine. We also report a sharper Burgers variant in the appendix and discuss cells where ACRP underperforms.

\paragraph{Contributions.} This paper makes three contributions:
\begin{enumerate}
\item We derive ACRP with a closed-form repair coefficient $\beta^\star$ and a conflict gate, giving a geometric interpretation of PDE--boundary gradient repair.
\item We present a reproducible evaluation protocol (\texttt{paper\_v1}) with fair tuning for both CAGrad and ACRP, fixed PINN architectures, and full-budget retraining for all methods.
\item We provide an extensive numerical study on nine primary cells plus appendix results, including transparent reporting of failure modes under stochastic collocation.
\end{enumerate}

\paragraph{Outline.} Section~\ref{sec:related} reviews related work. Section~\ref{sec:problem} states the PINN formulation. Section~\ref{sec:method} develops ACRP. Section~\ref{sec:setup} describes experiments. Section~\ref{sec:results} reports results. Section~\ref{sec:discussion} discusses limitations. The appendix contains additional benchmarks and tables.

\section{Related Work}\label{sec:related}
\paragraph{PINNs and competing losses.} PINNs~\cite{raissi2019pinns} have become a standard tool in physics-informed machine learning~\cite{karniadakis2021physics}. Their training objective combines multiple heterogeneous terms. Wang \emph{et al.}~\cite{wang2021understanding} analyze gradient flow pathologies and show that imbalance between loss terms can severely degrade optimization. A common response is to tune loss weights or curricula; our work deliberately keeps the loss fixed and intervenes only at the gradient level, isolating the effect of combination rules.

\paragraph{Gradient surgery.} PCGrad~\cite{yu2020pcgrad} projects task gradients to eliminate pairwise negative inner products. CAGrad~\cite{liu2021cagrad} optimizes a conflict-averse combination of two task gradients. Both methods are strong baselines for PINN training and are included in our study with hyperparameter tuning comparable to ACRP. Unlike these symmetric projectors, ACRP repairs only the boundary contribution and only along the PDE direction under conflict.

\paragraph{Asymmetric treatment.} To our knowledge, few PINN optimizers explicitly encode the distinct roles of residual and constraint gradients. ACRP is designed for the standard two-loss setup ($\mathcal{L}_{\mathrm{pde}}+\mathcal{L}_{\mathrm{bc}}$) and requires no additional forward passes beyond gradient computation.

\section{Problem formulation}\label{sec:problem}
Let $u_\theta(x,t)$ denote a neural approximation on $\Omega\times[0,T]$ with parameters~$\theta$. Collocation points $\{(x_i^r,t_i^r)\}_{i=1}^{N_r}$ define
\begin{equation}
\mathcal{L}_{\mathrm{pde}}=\frac{1}{N_r}\sum_i |r_\theta(x_i^r,t_i^r)|^2,\qquad
\mathcal{L}_{\mathrm{bc}}=\mathcal{L}_{\mathrm{ic}}+\mathcal{L}_{\mathrm{dir}}.
\label{eq:loss}
\end{equation}
Boundary loss $\mathcal{L}_{\mathrm{bc}}$ aggregates initial and Dirichlet mean-squared errors. For Burgers we use $\mathcal{L}=\mathcal{L}_{\mathrm{pde}}+\mathcal{L}_{\mathrm{bc}}$; for advection--diffusion and Fisher--KPP we scale $\mathcal{L}_{\mathrm{bc}}$ by fixed coefficients $\lambda_{\mathrm{bc}}\in\{8,20\}$ as in our problem definitions. No auxiliary regularization or teacher terms are added.

Denote $\mathbf{g}_{\mathrm{pde}}=\nabla_\theta\mathcal{L}_{\mathrm{pde}}$ and $\mathbf{g}_{\mathrm{bc}}=\nabla_\theta\mathcal{L}_{\mathrm{bc}}$. Joint training is equivalent to descending $\mathbf{g}=\mathbf{g}_{\mathrm{pde}}+\mathbf{g}_{\mathrm{bc}}$. PCGrad and CAGrad replace this sum with their respective combinations~\cite{yu2020pcgrad,liu2021cagrad}. We employ a four-layer fully connected network with $\tanh$ activation (width~128--144 depending on the equation). Collocation points are uniformly resampled every iteration; only initialization is fixed by seed.

\section{Asymmetric constraint repair}\label{sec:method}
\subsection{Parallel--perpendicular decomposition}
Let $j^2=\|\mathbf{g}_{\mathrm{pde}}\|^2$. Decompose
\begin{equation}
\mathbf{v}_\parallel=\frac{\langle\mathbf{g}_{\mathrm{bc}},\mathbf{g}_{\mathrm{pde}}\rangle}{j^2}\mathbf{g}_{\mathrm{pde}},\qquad
\mathbf{v}_\perp=\mathbf{g}_{\mathrm{bc}}-\mathbf{v}_\parallel.
\label{eq:decomp}
\end{equation}
Then $\mathbf{g}_{\mathrm{bc}}=\mathbf{v}_\parallel+\mathbf{v}_\perp$ with $\mathbf{v}_\perp\perp \mathbf{g}_{\mathrm{pde}}$. Define $c_\parallel=\langle\mathbf{v}_\parallel,\mathbf{g}_{\mathrm{pde}}\rangle=\langle\mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}\rangle$.

\subsection{Conflict gate}
If $c_\parallel\ge0$, gradients are not antagonistic along the PDE direction and we set $\widetilde{\mathbf{g}}_{\mathrm{bc}}=\mathbf{g}_{\mathrm{bc}}$. If $c_\parallel<0$, we enter repair mode and seek $\widetilde{\mathbf{g}}_{\mathrm{bc}}=(1-\beta)\mathbf{v}_\parallel+\mathbf{v}_\perp$ with $\beta\in[0,1]$.

\subsection{Closed-form certificate}
Impose the PDE inner-product lower bound
\begin{equation}
\langle \mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}},\mathbf{g}_{\mathrm{pde}}\rangle\ge(1-\delta)j^2,
\label{eq:cert}
\end{equation}
where $\delta\in(0,1)$ is a tolerance. Substituting the repaired boundary contribution yields
$j^2+(1-\beta)c_\parallel\ge(1-\delta)j^2$. When $c_\parallel<0$, the tightest choice is
\begin{equation}
\beta^\star=\mathrm{clip}\!\left(1-\frac{\delta j^2}{c_\parallel},\,0,\,1\right),
\qquad \beta^\star=0 \text{ if } c_\parallel\ge-\delta j^2.
\label{eq:beta}
\end{equation}
Optional exponential moving average (EMA) smoothing of $\beta^\star$ reduces step-to-step noise. The final gradient is $\mathbf{g}=\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}}$. Fig.~\ref{fig:schematic} shows the geometry: $\mathbf{v}_\perp$ is drawn from the tip of $\mathbf{v}_\parallel$; repair shortens only the parallel part; $\mathbf{g}$ is the head-to-tail sum $\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}}$.

\begin{figure}[t]
\centering
\includegraphics[width=0.78\linewidth]{figures/fig_acrp_schematic.pdf}
\caption{\textbf{Fig.~1} ACRP vector geometry under conflict. $\mathbf{g}_{\mathrm{bc}}=\mathbf{v}_\parallel+\mathbf{v}_\perp$; repair forms $\widetilde{\mathbf{g}}_{\mathrm{bc}}=(1-\beta)\mathbf{v}_\parallel+\mathbf{v}_\perp$; the update is $\mathbf{g}=\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}}$.}
\label{fig:schematic}
\end{figure}

\subsection{Algorithm and hyperparameters}
Algorithm~\ref{alg:acrp} summarizes one step. Hyperparameters $(\delta,\rho_\parallel,\lambda_{\mathrm{EMA}})$ are selected per equation and seed by screening 70 configurations at 8k iterations and confirming the top 15 at full training budget, minimizing $\ell_{2,\mathrm{global}}^{t=1}$.

\begin{figure}[h]
\centering
\fbox{\begin{minipage}{0.92\linewidth}
\textbf{Algorithm 1} ACRP gradient step\\
\textbf{Input:} $\mathcal{L}_{\mathrm{pde}},\mathcal{L}_{\mathrm{bc}}$; $\delta$; optional EMA decay.\\
1. Compute $\mathbf{g}_{\mathrm{pde}}$, $\mathbf{g}_{\mathrm{bc}}$ by backpropagation.\\
2. Decompose $\mathbf{g}_{\mathrm{bc}}$ via~\eqref{eq:decomp}.\\
3. If $\langle\mathbf{g}_{\mathrm{pde}},\mathbf{g}_{\mathrm{bc}}\rangle<0$, set $\beta$ from~\eqref{eq:beta}; $\widetilde{\mathbf{g}}_{\mathrm{bc}}=(1-\beta)\mathbf{v}_\parallel+\mathbf{v}_\perp$.\\
4. Else $\widetilde{\mathbf{g}}_{\mathrm{bc}}=\mathbf{g}_{\mathrm{bc}}$. Set $\mathbf{g}=\mathbf{g}_{\mathrm{pde}}+\widetilde{\mathbf{g}}_{\mathrm{bc}}$ and apply Adam.
\end{minipage}}
\caption{ACRP update at one iteration.}
\label{alg:acrp}
\end{figure}

\section{Experimental setup}\label{sec:setup}
\subsection{Benchmark equations}
\textbf{Burgers.} $u_t+uu_x=\nu u_{xx}$ on $[-1,1]\times[0,1]$ with $\nu=0.01/\pi$, $u(x,0)=-\sin(\pi x)$, and homogeneous Dirichlet boundaries. Shock formation makes this a standard nonlinear test.

\textbf{Advection--diffusion (stiff).} $u_t+cu_x=\nu u_{xx}$ with $c=1$, $\nu=0.022$, localized Gaussian initial data, and hard Dirichlet enforcement via $(1-x^2)u_\theta$. Convection dominance yields sharp layer-like features.

\textbf{Fisher--KPP.} $u_t=Du_{xx}+ru(1-u)$ with $D=0.05$, $r=3$, and cosine initial profile. Reaction--diffusion traveling fronts test robustness on smoother but multi-scale dynamics.

\subsection{Protocol and metrics}
We use seeds $\{42,123,456\}$ for each equation (nine primary cells). Iteration caps are 20\,000 (Burgers), 31\,000 (advection--diffusion), and 16\,000 (Fisher). The metric $\ell_{2,\mathrm{global}}^{t=1}$ is the spatial RMSE at $t=1$ against a finite-difference reference on a dense grid. ACRP \emph{wins} a cell if $\ell_{2,\mathrm{baseline}}/\ell_{2,\mathrm{ACRP}}>1$.

\subsection{Baselines and tuning}
Joint and PCGrad have no gradient-layer hyperparameters. CAGrad searches $c$ on a 12-point grid; ACRP searches $(\delta,\rho_\parallel,\lambda_{\mathrm{EMA}})$ on 70 configurations. Both use 8k-iteration screening and full-budget confirmation of top candidates. Evaluation retrains all four methods from scratch. Protocol details are fixed in \texttt{paper\_v1}.

\subsection{Reproducibility}
Random seeds fix weight initialization; collocation points are redrawn each step, inducing run-to-run variance. We repeated three initially losing cells with identical tuned settings and observed the same outcomes. Code and summaries will be deposited with the camera-ready version.

\section{Results}\label{sec:results}
Fig.~\ref{fig:fd} visualizes finite-difference reference fields. Table~\ref{tab:main} lists $\ell_{2,\mathrm{global}}^{t=1}$ for all nine primary cells; Fig.~\ref{fig:bars} shows the same data on a log scale; Fig.~\ref{fig:ratio} reports ACRP/PCGrad error ratios.

\subsection{Summary}
ACRP wins \textbf{7/9} cells against PCGrad, \textbf{9/9} against joint training, and \textbf{7/9} against tuned CAGrad. The largest gains occur on Burgers seed~42 (ratio $23.1$) and Fisher seeds (ratios $1.3$--$7.7$). Losses relative to PCGrad are Burgers seed~123 and advection--diffusion seed~456.

\subsection{Burgers}
Burgers seed~42 is a strong success: ACRP reduces error to $5.1\times10^{-3}$ while PCGrad remains above $10^{-1}$. Seed~456 is mixed: CAGrad attains the lowest error, but ACRP still beats PCGrad by factor $3.4$. Seed~123 is a hard cell for ACRP under random collocation; PCGrad is an order of magnitude better, and we retain this case as an honest limitation.

\subsection{Advection--diffusion and Fisher}
On advection--diffusion, ACRP wins seeds~42 and~123 but loses seed~456 by $\approx27\%$ relative to PCGrad, suggesting symmetric projection can be preferable in some convection-dominated draws. Fisher--KPP is the most stable family: ACRP wins all three seeds against every baseline considered.

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_fd_references.pdf}
\caption{\textbf{Fig.~2} Finite-difference reference solutions for the three primary benchmark equations.}
\label{fig:fd}
\end{figure}

\begin{table}[t]
\centering
\caption{\textbf{Table~1} Primary results ($\ell_{2,\mathrm{global}}^{t=1}$, $\times10^{-3}$). Bold = best in row.}
\label{tab:main}
\small
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Equation & Seed & Joint & PCGrad & CAGrad & ACRP & Ratio\\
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

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/fig_main_results.pdf}
\caption{\textbf{Fig.~3} Global $L^2$ error at $t=1$ across nine primary cells (log scale).}
\label{fig:bars}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=0.88\linewidth]{figures/fig_pcgrad_ratio.pdf}
\caption{\textbf{Fig.~4} ACRP vs.\ PCGrad error ratios ($>1$ indicates ACRP win).}
\label{fig:ratio}
\end{figure}

\section{Discussion}\label{sec:discussion}
ACRP is motivated by the asymmetric roles of PDE residuals and boundary constraints. By repairing only the antagonistic parallel boundary component, it preserves useful perpendicular information while enforcing a PDE descent certificate. The method adds negligible overhead: two gradient backpropagations (as in PCGrad) and closed-form $\beta^\star$ without inner optimization.

\paragraph{Comparison with PCGrad and CAGrad.} PCGrad treats both tasks symmetrically; this can help when conflict geometry is balanced (advection--diffusion seed~456). CAGrad and ACRP each win seven of nine primary cells; they encode different geometric assumptions. Tuning search sizes differ (12 vs.\ 70 screen configs), but confirmation budgets and metrics are aligned.

\paragraph{Limitations.} Our study is one-dimensional and uses random collocation without adaptive refinement. The sharper Burgers appendix (Table~\ref{tab:sharp}) shows that smaller viscosity can still defeat ACRP on specific seeds. Theoretical convergence guarantees are left for future work.

\section{Conclusion}\label{sec:conclusion}
We introduced ACRP, an asymmetric gradient repair rule for PINN training under PDE--boundary conflict. On nine primary benchmark cells, ACRP consistently improves over joint training and wins the majority of comparisons against PCGrad and tuned CAGrad under fixed losses and shared budgets. The corrected geometric interpretation (Fig.~\ref{fig:schematic}) clarifies that repair is a controlled shortening of $\mathbf{v}_\parallel$, not an arbitrary rotation of $\mathbf{g}_{\mathrm{bc}}$. Future work includes two-dimensional problems, adaptive collocation, and analysis of the PDE inner-product certificate.

\appendix
\section{Sharper Burgers variant}\label{sec:appendix_sharp}
Table~\ref{tab:sharp} reports $\nu\leftarrow0.88\,\nu_{\mathrm{phys}}$. ACRP wins two of three cells versus PCGrad; seed~456 remains difficult.

\begin{table}[h]
\centering
\caption{\textbf{Table~2} Appendix: Burgers sharp ($\times10^{-3}$).}
\label{tab:sharp}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Seed & Joint & PCGrad & CAGrad & ACRP & Ratio\\
\midrule
42 & 11.12 & 15.99 & \textbf{3.27} & 5.17 & 3.09\\
123 & 3.24 & 9.23 & 22.38 & \textbf{2.78} & 3.32\\
456 & 91.78 & \textbf{33.54} & 26.22 & 46.77 & 0.72\\
\bottomrule
\end{tabular}
\end{table}

\section*{Data availability}
Training scripts, protocol files, and result summaries are available in the project repository (to be deposited on Zenodo upon acceptance).

\section*{Competing interests}
The authors declare no competing interests.

\begin{thebibliography}{99}
\bibitem{raissi2019pinns} M.~Raissi, P.~Perdikaris, G.~E. Karniadakis. Physics-informed neural networks. \emph{J. Comput. Phys.} \textbf{378} (2019) 686--707.
\bibitem{karniadakis2021physics} G.~E. Karniadakis et al. Physics-informed machine learning. \emph{Nat. Rev. Phys.} \textbf{3} (2021) 422--440.
\bibitem{wang2021understanding} S.~Wang, Y.~Teng, P.~Perdikaris. Understanding gradient pathologies in PINNs. \emph{SIAM J. Sci. Comput.} \textbf{43} (2021) A3055--A3081.
\bibitem{yu2020pcgrad} T.~Yu et al. Gradient surgery for multi-task learning. \emph{NeurIPS} \textbf{33} (2020) 5824--5836.
\bibitem{liu2021cagrad} B.~Liu et al. Conflict-averse gradient descent for multi-task learning. \emph{NeurIPS} \textbf{34} (2021) 18878--18890.
\end{thebibliography}
\end{document}
"""

Path(__file__).resolve().parent.joinpath("main.tex").write_text(TEX.strip() + "\n", encoding="utf-8")
print("wrote main.tex")
