# Multi-seed results (10 seeds: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]; text backend: transformer)

Mean ± sample std [95% t-interval over seeds]. Thresholds/fusion chosen on validation per seed. Prec@1% = precision at 1% attack prevalence.

| Method | F1 | Recall | FPR | AUC | Prec@1% |
|---|---|---|---|---|---|
| A. Content-only (TF-IDF+LR) | 0.959 ± 0.010 [0.951, 0.966] | 0.943 ± 0.019 [0.930, 0.957] | 0.006 ± 0.002 [0.005, 0.008] | 0.997 ± 0.001 [0.997, 0.998] | 0.618 ± 0.077 [0.563, 0.673] |
| B. Auth-only (crypto Trust) | 0.380 ± 0.026 [0.361, 0.399] | 0.236 ± 0.021 [0.222, 0.251] | 0.002 ± 0.002 [0.000, 0.003] | 0.823 ± 0.007 [0.818, 0.828] | 0.710 ± 0.280 [0.510, 0.910] |
| C. Simple combo max(A, B) | 0.835 ± 0.053 [0.797, 0.873] | 0.725 ± 0.081 [0.667, 0.783] | 0.002 ± 0.002 [0.000, 0.003] | 0.977 ± 0.007 [0.973, 0.982] | 0.848 ± 0.157 [0.735, 0.960] |
| Ablation: behavior-only (no text) | 0.876 ± 0.011 [0.868, 0.884] | 0.813 ± 0.019 [0.799, 0.826] | 0.011 ± 0.002 [0.009, 0.012] | 0.989 ± 0.002 [0.988, 0.991] | 0.437 ± 0.042 [0.408, 0.467] |
| Ablation: risk (behavior+content) | 0.960 ± 0.007 [0.955, 0.965] | 0.950 ± 0.019 [0.937, 0.964] | 0.007 ± 0.003 [0.006, 0.009] | 0.997 ± 0.002 [0.995, 0.998] | 0.574 ± 0.081 [0.515, 0.632] |
| FUSION (selected) | 0.967 ± 0.008 [0.962, 0.973] | 0.962 ± 0.016 [0.950, 0.974] | 0.007 ± 0.002 [0.005, 0.008] | 0.997 ± 0.002 [0.996, 0.998] | 0.601 ± 0.082 [0.542, 0.660] |

## Takeover-only recall (valid signature)

| Method | recall |
|---|---|
| A. Content-only (TF-IDF+LR) | 0.952 ± 0.021 [0.937, 0.967] |
| B. Auth-only (crypto Trust) | 0.000 ± 0.000 [0.000, 0.000] |
| C. Simple combo max(A, B) | 0.464 ± 0.152 [0.355, 0.573] |
| Ablation: behavior-only (no text) | 0.590 ± 0.027 [0.571, 0.610] |
| Ablation: risk (behavior+content) | 0.938 ± 0.020 [0.924, 0.953] |
| FUSION (selected) | 0.899 ± 0.050 [0.864, 0.935] |

## Selected fusion per seed

- seed 1: GB[risk, trust checks]
- seed 2: GB[risk, trust checks]
- seed 3: GB[risk, trust checks]
- seed 4: GB[risk, trust checks]
- seed 5: LR[risk, trust checks]
- seed 6: GB[risk, trust checks]
- seed 7: GB[risk, trust checks]
- seed 8: GB[risk, trust checks]
- seed 9: GB[risk, trust checks]
- seed 10: GB[risk, trust checks]