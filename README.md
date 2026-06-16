# ACRP for PINNs

**ACRP** (Asymmetric Constraint Repair): closed-form optimal β\* on the BC gradient when PDE/BC conflict, with **conflict gate** (repair only when cos(g_pde, g_bc) &lt; 0).

Training compares ACRP against **Joint**, **PCGrad**, and **CAGrad** at the gradient-combination layer. Full protocol: [EXPERIMENT.md](EXPERIMENT.md).

## Reproduce paper results

```bash
python tests/test_geometry.py
python experiments/run_clean_final_retrain.py
```

Resume after interruption:

```bash
python experiments/run_clean_final_retrain.py --resume --skip-archive
```

Outputs: `outputs/{equation}/summary_seed*.json`, table `outputs/RESULTS_TABLE_OPTIMAL.md` (written only when all 12 cells exist).

Before writing the paper:

```bash
python experiments/verify_paper_ready.py
```

Requires 12/12 tune + battle, four methods per cell, and **12/12 WIN vs PCGrad**.

## Layout

| Path | Role |
|------|------|
| `acrptc/acrp.py` | optimal β\*, conflict gate |
| `acrptc/optimizer.py` | ACRP gradient step (PDE + BC only) |
| `experiments/protocol.py` | seeds, iter counts, grid definition |
| `experiments/run_clean_final_retrain.py` | canonical 12-cell driver |
| `experiments/tune_*` | per-equation hyperparameter search |
| `experiments/*_battle.py` | PCGrad then ACRP eval per cell |

## Grid

4 equations × 3 seeds (42, 123, 456): Burgers, Burgers sharp (ν×0.88), adv-diff stiff, Fisher–KPP.

Metric: `l2_global_t10` — spatial RMSE at t=1 vs FD reference. WIN if PCGrad/ACRP &gt; 1.
