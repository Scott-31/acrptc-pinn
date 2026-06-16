# ACRP Experiment Results

Protocol: `paper_v1` — see [EXPERIMENT.md](../EXPERIMENT.md).
Eval trains **four methods per cell**: Joint, PCGrad, CAGrad (tuned c), ACRP (tuned δ,ρ∥,EMA).
Metric: `l2_global_t10` (lower is better). WIN if baseline/ACRP > 1.

**Primary target: vs PCGrad — 9/12** (paper headline)

## 12 cells — ACRP vs each baseline

| Equation | seed | vs Joint | vs PCGrad | vs CAGrad |
|----------|------|----------|-----------|-----------|
| Burgers | 42 | WIN 7.83× | WIN 23.08× | WIN 2.22× |
| Burgers | 123 | WIN 1.27× | LOSE 0.08× | LOSE 0.14× |
| Burgers | 456 | WIN 1.61× | WIN 3.42× | LOSE 0.59× |
| Burgers sharp ν×0.88 | 42 | WIN 2.15× | WIN 3.09× | LOSE 0.63× |
| Burgers sharp ν×0.88 | 123 | WIN 1.16× | WIN 3.32× | WIN 8.05× |
| Burgers sharp ν×0.88 | 456 | WIN 1.96× | LOSE 0.72× | LOSE 0.56× |
| Adv-diff stiff | 42 | WIN 3.85× | WIN 4.11× | WIN 2.33× |
| Adv-diff stiff | 123 | WIN 1.63× | WIN 2.10× | WIN 1.48× |
| Adv-diff stiff | 456 | WIN 12.34× | LOSE 0.73× | WIN 1.42× |
| Fisher–KPP | 42 | WIN 1.10× | WIN 7.73× | WIN 1.06× |
| Fisher–KPP | 123 | WIN 6.61× | WIN 1.30× | WIN 1.22× |
| Fisher–KPP | 456 | WIN 1.42× | WIN 5.63× | WIN 3.48× |

## Win counts (ACRP better)

- **vs PCGrad (primary): 9/12**
- vs Joint: **12/12**
- vs CAGrad: **8/12**

## Raw L2 table (l2_global_t10)

| Equation | seed | Joint | PCGrad | CAGrad | ACRP |
|----------|------|-------|--------|--------|------|
| Burgers | 42 | 4.0166e-02 | 1.1844e-01 | 1.1405e-02 | 5.1327e-03 |
| Burgers | 123 | 6.5579e-02 | 4.0771e-03 | 7.1828e-03 | 5.1648e-02 |
| Burgers | 456 | 9.1290e-03 | 1.9408e-02 | 3.3448e-03 | 5.6813e-03 |
| Burgers sharp ν×0.88 | 42 | 1.1116e-02 | 1.5988e-02 | 3.2744e-03 | 5.1723e-03 |
| Burgers sharp ν×0.88 | 123 | 3.2372e-03 | 9.2276e-03 | 2.2377e-02 | 2.7810e-03 |
| Burgers sharp ν×0.88 | 456 | 9.1779e-02 | 3.3541e-02 | 2.6221e-02 | 4.6773e-02 |
| Adv-diff stiff | 42 | 3.3170e-03 | 3.5356e-03 | 2.0092e-03 | 8.6129e-04 |
| Adv-diff stiff | 123 | 2.0416e-03 | 2.6376e-03 | 1.8591e-03 | 1.2548e-03 |
| Adv-diff stiff | 456 | 1.0980e-02 | 6.5197e-04 | 1.2662e-03 | 8.8958e-04 |
| Fisher–KPP | 42 | 8.4753e-04 | 5.9596e-03 | 8.1780e-04 | 7.7069e-04 |
| Fisher–KPP | 123 | 3.9006e-03 | 7.6509e-04 | 7.2065e-04 | 5.8991e-04 |
| Fisher–KPP | 456 | 4.1046e-04 | 1.6257e-03 | 1.0041e-03 | 2.8861e-04 |

