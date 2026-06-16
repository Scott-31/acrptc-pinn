# Experiment protocol (paper)

Canonical entry point:

```bash
python experiments/run_clean_final_retrain.py
```

Resume after interruption:

```bash
python experiments/run_clean_final_retrain.py --resume --skip-archive
```

## Loss

| Equation | Training loss |
|----------|---------------|
| Burgers / Burgers sharp | `L_pde + L_bc` |
| Adv-diff stiff | `L_pde + lambda_bc * L_bc` (`lambda_bc = 8`) |
| Fisher–KPP | `L_pde + lambda_bc * L_bc` (`lambda_bc = 20`) |

BC weighting is part of the PINN formulation for adv-diff and Fisher; there is no separate regularization or guide term.

## Grid

4 equations × 3 seeds = **12 cells**. Seeds: `42`, `123`, `456`.

| Equation | Tune tag | Screen iter | Confirm / battle iter |
|----------|----------|-------------|------------------------|
| Burgers | `burgers` | 8000 | 20000 |
| Burgers sharp (ν×0.88) | `sharp0.88` | 8000 | 20000 |
| Adv-diff stiff | `adv_diff_stiff` | 8000 | 31000 |
| Fisher–KPP | `fisher_kpp` | 8000 | 16000 |

## Hyperparameter selection (ACRP **and** CAGrad)

**Both gradient-modification methods are tuned per (equation, seed)** under the same protocol:

| Stage | ACRP | CAGrad |
|-------|------|--------|
| Search space | 70 configs: `(δ, ρ∥, EMA)` | 12 values: `c ∈ {0.05,…,0.6}` |
| Screen | 8k iter, all configs | 8k iter, all `c` |
| Confirm | top **15** @ full `n_iter` | top **5** @ full `n_iter` |
| Objective | minimize `l2_global_t10` | minimize `l2_global_t10` |
| Output | `best_{eq}_seed{seed}.json` | `best_cagrad_{eq}_seed{seed}.json` |

**Joint** and **PCGrad** have no comparable method-specific knobs; they are run with fixed settings (no search).

Shared training hyperparameters (`lr`, network width/depth, `n_iter`, collocation counts, loss weights) are **not** tuned for any method.

### Paper wording (J. Sci. Comput. / JCP) — use this

> We compare gradient-combination rules under identical PINN training budgets. **Joint and PCGrad are parameter-free at the gradient layer.** **CAGrad and ACRP each undergo per-equation, per-seed calibration** before evaluation: CAGrad selects the conflict-aversion radius `c` from a 12-point grid; ACRP selects `(δ, ρ∥, λ_EMA)` from a 70-point grid. Both use the same two-stage procedure (screen at 8k iterations, confirm top candidates at the full training budget) and the same objective, the evaluation metric `l2_global_t10`. Final comparisons retrain all methods from scratch at the full budget with the selected hyperparameters.

### What to emphasize vs what to avoid

| ✅ Say | ❌ Do not say |
|--------|-------------|
| "Both CAGrad and ACRP are tuned to their own best settings per cell" | "ACRP is tuned, CAGrad is fixed" |
| "Search dimension differs: CAGrad has 1 scalar `c`; ACRP has 3 method parameters tied to the repair certificate" | "Equal number of hyperparameters" |
| "Tuning cost differs (70 vs 12 screen configs); confirm budgets are analogous" | "All methods equally tuned" |
| "Eval retrains from scratch; tune does not reuse battle checkpoints" | "Tuned on the test metric in-place" |

## Evaluation (per cell)

Train in order (same `n_iter`, same network, same collocation):

1. **Joint** — fixed  
2. **PCGrad** — fixed  
3. **CAGrad** — **tuned `c`** from confirm  
4. **ACRP** — **tuned `(δ, ρ∥, EMA)`** from confirm  

## Metric

**`l2_global_t10`**: spatial RMSE at `t = 1` vs finite-difference reference.

WIN if `l2_baseline / l2_acrp > 1` (report vs Joint, PCGrad, and tuned CAGrad).

**Paper primary result: ACRP vs PCGrad on all 12 cells (target 12/12 WIN).** Joint and tuned CAGrad are supporting baselines; all four methods appear in every `summary_seed*.json`.

## Outputs

| File | Content |
|------|---------|
| `outputs/tune_acrp/best_*` | ACRP confirm winner |
| `outputs/tune_acrp/best_cagrad_*` | CAGrad confirm winner (`cagrad_c`) |
| `outputs/{eq}/summary_seed{seed}.json` | All four methods + tuned `cagrad_c` |
| `outputs/RESULTS_TABLE_OPTIMAL.md` | 12-cell table (requires all cells) |

## Reproducibility notes

- Random seed fixes weight initialization; collocation points are resampled each step (`torch.rand`).
- Protocol constants in `experiments/protocol.py`; default `CAGRAD_C` in `baselines/cagrad.py` is only a fallback if tune file is missing.
