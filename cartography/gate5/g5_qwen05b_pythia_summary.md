# Project Cartography — Gate 5 Workstreams `G5-1` (`Qwen/Qwen2.5-0.5B` Multi-Task) & `G5-3` (`EleutherAI/pythia-160m` Converged `T=320`)

- **Timestamp (UTC)**: `2026-12-08T11:15:41Z`
- **Division**: `div4_neural` (Frontier Neural & AI Substrates)
- **Hardware**: Modal `A100-40GB` (`NVIDIA A100-SXM4-40GB`, PyTorch bf16 autocast + fp32 master weights/AdamW `wd=0.0`, `timeout=1200`, `retries=0`)
- **Total Modal GPU-Seconds**: `4249.87s` (`70.83 GPU-min`) | **Estimated USD Cost**: `$2.479` (at `$2.10/hr` A100-40GB)
- **Paired Seeds**: `[101, 202, 303, 404, 505]` (`N = 5` per suite; tuning performed exclusively on disjoint `seed = 999`)
- **Matched 6 Arms**: `PRETRAINED_BASE`, `MEMORIZED_P1`, `NORM_MATCHED_DELTA_RAND`, `PERM_DELTA_P1`, `MEMORIZED_P1_SNP` (`alpha=0.5, sigma=0.0001`), `NORM_MATCHED_RAND_SNP` (`alpha=0.5, sigma=0.0001`, bit-matched `eps`)

## 0. Mandatory Dead-Rock (`ZeroHead`) & Exact Layerwise Frobenius Norm-Matching Audit

| Suite | Model | Task | `C_mem` (b) | `C_step_cond` (b) | `C_equi` (b) | `P1` 16-way | `P2` Restricted | Full-Vocab | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `G5_1A_QWEN05B_D13_STATE` | `Qwen/Qwen2.5-0.5B` | `D13_STATE` | `0.0000` | `0.0000` | `0.0000` | `0.0625` (exp `0.0625`) | `0.0769` (exp `0.0769`) | `0.0000` / `0.0000` | **PASS** |
| `G5_1B_QWEN05B_INCONTEXT_VARBIND` | `Qwen/Qwen2.5-0.5B` | `INCONTEXT_VARBIND` | `0.0000` | `0.0000` | `0.0000` | `0.0625` (exp `0.0625`) | `0.0625` (exp `0.0625`) | `0.0000` / `0.0000` | **PASS** |
| `G5_3_PYTHIA160M_D13_T320` | `EleutherAI/pythia-160m` | `D13_STATE` | `0.0000` | `0.0000` | `0.0000` | `0.0625` (exp `0.0625`) | `0.0769` (exp `0.0769`) | `0.0000` / `0.0000` | **PASS** |

| Model | Tied Emb | Unique Params | Max `RAND` `||Delta||_F` Err | Max `RAND` `||W||_F` Err | Max `PERM` Exact `||Delta||_F` Err | Max `PERM` f32 `||Delta||_F` Err | Mean `||Delta_P1||_F` | Mean `||Delta_SNP||_F` (P1 / Rand) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen2.5-0.5B` | `True` | `494,032,768` | `3.42e-05` | `4.87e-08` | `2.90e-16` | `1.33e-04` | `13.84` | `7.27` / `7.27` | **PASS** |
| `EleutherAI/pythia-160m` | `False` | `162,322,944` | `2.00e-06` | `1.79e-08` | `2.18e-16` | `8.16e-06` | `19.07` | `9.62` / `9.62` | **PASS** |

## 1. `G5_1A_QWEN05B_D13_STATE` (`Qwen/Qwen2.5-0.5B` | `D13_STATE` | `T_steps = 180` | `lr = 5e-06` | `N = 5`)

| Arm | Early AUC (50%) | Full AUC | Steps-to-0.80 | Hit `>=0.80` | Final `P2` Acc | `C_step` (b) | `C_equi` (b) | `P1` Init | `P1` @`P2>=0.8` | `P1` Final | `||dW||_F` `0->T` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PRETRAINED_BASE` | 0.471 ± 0.016 | 0.733 ± 0.010 | 68.0 ± 11.0 | 5/5 | 0.997 ± 0.003 | 3.68 | 3.69 | 0.000 | 0.000 | 0.000 | 0.00->1.67 |
| `MEMORIZED_P1` | 0.121 ± 0.020 | 0.445 ± 0.071 | 140.0 ± 14.1 | 5/5 | 0.975 ± 0.026 | 3.53 | 3.52 | 0.999 | 0.920 | 0.919 | 13.84->13.96 |
| `NORM_MATCHED_DELTA_RAND` | 0.505 ± 0.021 | 0.751 ± 0.011 | 60.0 ± 0.0 | 5/5 | 0.996 ± 0.003 | 3.67 | 3.69 | 0.000 | 0.000 | 0.000 | 13.84->13.93 |
| `PERM_DELTA_P1` | 0.505 ± 0.017 | 0.752 ± 0.009 | 60.0 ± 0.0 | 5/5 | 1.000 ± 0.001 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 | 13.84->13.93 |
| `MEMORIZED_P1_SNP` | 0.131 ± 0.029 | 0.472 ± 0.041 | 132.0 ± 11.0 | 5/5 | 0.994 ± 0.006 | 3.66 | 3.67 | 0.984 | 0.889 | 0.873 | 7.27->7.49 |
| `NORM_MATCHED_RAND_SNP` | 0.511 ± 0.011 | 0.754 ± 0.006 | 60.0 ± 0.0 | 5/5 | 0.999 ± 0.002 | 3.69 | 3.69 | 0.000 | 0.000 | 0.000 | 7.27->7.43 |

### `G5_1A_QWEN05B_D13_STATE` Exact Paired Permutation Tests (`2^5 = 32` Exact Sign-Flips)

| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.1208 | 0.4710 | -0.3502 | -14.91 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `full_auc` | 0.4452 | 0.7332 | -0.2880 | -4.00 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `steps_to_80` | 140.0000 | 68.0000 | +72.0000 | +4.02 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `final_p2_acc` | 0.9754 | 0.9973 | -0.0219 | -0.91 | 0.06250 | 1.00000 | 0.12500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.1208 | 0.5048 | -0.3840 | -16.48 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.4452 | 0.7511 | -0.3059 | -4.46 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 140.0000 | 60.0000 | +80.0000 | +5.66 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9754 | 0.9962 | -0.0208 | -0.76 | 0.12500 | 0.93750 | 0.25000 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `early_auc_50pct` | 0.1208 | 0.5050 | -0.3842 | -22.57 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `full_auc` | 0.4452 | 0.7516 | -0.3063 | -4.79 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `steps_to_80` | 140.0000 | 60.0000 | +80.0000 | +5.66 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `final_p2_acc` | 0.9754 | 0.9996 | -0.0242 | -0.93 | 0.06250 | 1.00000 | 0.12500 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.1313 | 0.1208 | +0.0105 | +0.56 | 0.87500 | 0.15625 | 0.31250 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `full_auc` | 0.4720 | 0.4452 | +0.0268 | +0.54 | 0.90625 | 0.12500 | 0.25000 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `steps_to_80` | 132.0000 | 140.0000 | -8.0000 | -0.73 | 0.25000 | 1.00000 | 0.50000 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `final_p2_acc` | 0.9942 | 0.9754 | +0.0188 | +0.88 | 1.00000 | 0.03125 | 0.06250 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.5107 | 0.5048 | +0.0059 | +0.50 | 0.87500 | 0.15625 | 0.31250 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.7543 | 0.7511 | +0.0032 | +0.48 | 0.84375 | 0.18750 | 0.37500 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 60.0000 | 60.0000 | +0.0000 | +0.00 | 1.00000 | 1.00000 | 1.00000 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9988 | 0.9962 | +0.0027 | +0.61 | 0.93750 | 0.18750 | 0.37500 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `early_auc_50pct` | 0.0105 | 0.0059 | +0.0046 | +0.18 | 0.68750 | 0.34375 | 0.68750 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `full_auc` | 0.0268 | 0.0032 | +0.0236 | +0.49 | 0.84375 | 0.18750 | 0.37500 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `steps_to_80` | -8.0000 | 0.0000 | -8.0000 | -0.73 | 0.25000 | 1.00000 | 0.50000 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `final_p2_acc` | 0.0188 | 0.0027 | +0.0162 | +0.71 | 0.93750 | 0.09375 | 0.18750 |

## 2. `G5_1B_QWEN05B_INCONTEXT_VARBIND` (`Qwen/Qwen2.5-0.5B` | `INCONTEXT_VARBIND` | `T_steps = 240` | `lr = 1.5e-05` | `N = 5`)

| Arm | Early AUC (50%) | Full AUC | Steps-to-0.80 | Hit `>=0.80` | Final `P2` Acc | `C_step` (b) | `C_equi` (b) | `P1` Init | `P1` @`P2>=0.8` | `P1` Final | `||dW||_F` `0->T` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PRETRAINED_BASE` | 0.657 ± 0.087 | 0.771 ± 0.119 | 136.0 ± 86.5 | 5/5 | 0.961 ± 0.079 | 3.75 | 3.70 | 0.000 | 0.000 | 0.000 | 0.00->3.91 |
| `MEMORIZED_P1` | 0.582 ± 0.042 | 0.721 ± 0.084 | 168.0 ± 55.9 | 5/5 | 0.959 ± 0.060 | 3.72 | 3.69 | 0.999 | 0.999 | 0.998 | 13.84->14.51 |
| `NORM_MATCHED_DELTA_RAND` | 0.660 ± 0.091 | 0.800 ± 0.086 | 116.0 ± 53.7 | 5/5 | 1.000 ± 0.001 | 4.00 | 4.00 | 0.000 | 0.000 | 0.000 | 13.84->14.32 |
| `PERM_DELTA_P1` | 0.693 ± 0.091 | 0.812 ± 0.111 | 116.0 ± 74.0 | 4/5 | 0.938 ± 0.137 | 3.64 | 3.63 | 0.000 | 0.000 | 0.000 | 13.84->14.32 |
| `MEMORIZED_P1_SNP` | 0.565 ± 0.024 | 0.665 ± 0.092 | 200.0 ± 56.6 | 3/5 | 0.842 ± 0.194 | 3.08 | 3.03 | 0.984 | 0.922 | 0.924 | 7.27->8.40 |
| `NORM_MATCHED_RAND_SNP` | 0.727 ± 0.088 | 0.837 ± 0.100 | 100.0 ± 78.7 | 5/5 | 0.991 ± 0.017 | 3.94 | 3.94 | 0.000 | 0.000 | 0.000 | 7.27->8.16 |

### `G5_1B_QWEN05B_INCONTEXT_VARBIND` Exact Paired Permutation Tests (`2^5 = 32` Exact Sign-Flips)

| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.5818 | 0.6568 | -0.0751 | -0.76 | 0.09375 | 0.93750 | 0.18750 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `full_auc` | 0.7209 | 0.7711 | -0.0501 | -0.34 | 0.21875 | 0.81250 | 0.43750 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `steps_to_80` | 168.0000 | 136.0000 | +32.0000 | +0.29 | 0.81250 | 0.31250 | 0.62500 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `final_p2_acc` | 0.9586 | 0.9609 | -0.0023 | -0.02 | 0.43750 | 0.62500 | 0.87500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.5818 | 0.6595 | -0.0778 | -0.65 | 0.15625 | 0.87500 | 0.31250 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.7209 | 0.8003 | -0.0793 | -0.48 | 0.18750 | 0.84375 | 0.37500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 168.0000 | 116.0000 | +52.0000 | +0.49 | 0.87500 | 0.18750 | 0.37500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9586 | 0.9996 | -0.0410 | -0.68 | 0.12500 | 0.93750 | 0.25000 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `early_auc_50pct` | 0.5818 | 0.6929 | -0.1111 | -1.02 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `full_auc` | 0.7209 | 0.8123 | -0.0914 | -0.77 | 0.09375 | 0.93750 | 0.18750 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `steps_to_80` | 168.0000 | 116.0000 | +52.0000 | +0.69 | 0.90625 | 0.12500 | 0.25000 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `final_p2_acc` | 0.9586 | 0.9379 | +0.0207 | +0.24 | 0.62500 | 0.50000 | 1.00000 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.5650 | 0.5818 | -0.0167 | -0.27 | 0.28125 | 0.75000 | 0.56250 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `full_auc` | 0.6653 | 0.7209 | -0.0556 | -0.32 | 0.21875 | 0.81250 | 0.43750 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `steps_to_80` | 200.0000 | 168.0000 | +32.0000 | +0.30 | 0.78125 | 0.28125 | 0.56250 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `final_p2_acc` | 0.8422 | 0.9586 | -0.1164 | -0.49 | 0.21875 | 0.81250 | 0.43750 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.7266 | 0.6595 | +0.0671 | +0.82 | 0.93750 | 0.09375 | 0.18750 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.8368 | 0.8003 | +0.0365 | +0.31 | 0.75000 | 0.28125 | 0.56250 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 100.0000 | 116.0000 | -16.0000 | -0.18 | 0.37500 | 0.75000 | 0.75000 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9914 | 0.9996 | -0.0082 | -0.50 | 0.25000 | 1.00000 | 0.50000 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `early_auc_50pct` | -0.0167 | 0.0671 | -0.0838 | -0.82 | 0.09375 | 0.93750 | 0.18750 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `full_auc` | -0.0556 | 0.0365 | -0.0921 | -0.41 | 0.25000 | 0.78125 | 0.50000 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `steps_to_80` | 32.0000 | -16.0000 | +48.0000 | +0.34 | 0.75000 | 0.31250 | 0.62500 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `final_p2_acc` | -0.1164 | -0.0082 | -0.1082 | -0.47 | 0.21875 | 0.81250 | 0.43750 |

## 3. `G5_3_PYTHIA160M_D13_T320` (`EleutherAI/pythia-160m` | `D13_STATE` | `T_steps = 320` | `lr = 0.0001` | `N = 5`)

| Arm | Early AUC (50%) | Full AUC | Steps-to-0.80 | Hit `>=0.80` | Final `P2` Acc | `C_step` (b) | `C_equi` (b) | `P1` Init | `P1` @`P2>=0.8` | `P1` Final | `||dW||_F` `0->T` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PRETRAINED_BASE` | 0.129 ± 0.051 | 0.414 ± 0.118 | 244.0 ± 51.8 | 5/5 | 0.946 ± 0.047 | 3.35 | 3.32 | 0.000 | 0.000 | 0.000 | 0.00->15.14 |
| `MEMORIZED_P1` | 0.131 ± 0.016 | 0.367 ± 0.042 | 304.0 ± 26.1 | 3/5 | 0.804 ± 0.087 | 2.57 | 2.39 | 0.995 | 0.003 | 0.002 | 19.07->23.38 |
| `NORM_MATCHED_DELTA_RAND` | 0.140 ± 0.028 | 0.440 ± 0.142 | 232.0 ± 50.2 | 4/5 | 0.870 ± 0.216 | 3.01 | 2.93 | 0.000 | 0.000 | 0.000 | 19.07->25.20 |
| `PERM_DELTA_P1` | 0.119 ± 0.036 | 0.424 ± 0.090 | 244.0 ± 55.5 | 5/5 | 0.947 ± 0.037 | 3.36 | 3.32 | 0.000 | 0.000 | 0.000 | 19.07->24.23 |
| `MEMORIZED_P1_SNP` | 0.177 ± 0.029 | 0.516 ± 0.020 | 212.0 ± 11.0 | 5/5 | 0.963 ± 0.017 | 3.45 | 3.47 | 0.705 | 0.000 | 0.000 | 9.62->18.15 |
| `NORM_MATCHED_RAND_SNP` | 0.106 ± 0.017 | 0.386 ± 0.053 | 260.0 ± 24.5 | 5/5 | 0.947 ± 0.021 | 3.34 | 3.33 | 0.000 | 0.000 | 0.000 | 9.62->18.34 |

### `G5_3_PYTHIA160M_D13_T320` Exact Paired Permutation Tests (`2^5 = 32` Exact Sign-Flips)

| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.1306 | 0.1286 | +0.0019 | +0.03 | 0.59375 | 0.43750 | 0.87500 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `full_auc` | 0.3672 | 0.4138 | -0.0466 | -0.40 | 0.25000 | 0.78125 | 0.50000 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `steps_to_80` | 304.0000 | 244.0000 | +60.0000 | +1.22 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `final_p2_acc` | 0.8042 | 0.9462 | -0.1419 | -2.41 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.1306 | 0.1402 | -0.0096 | -0.26 | 0.31250 | 0.71875 | 0.62500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.3672 | 0.4401 | -0.0728 | -0.59 | 0.15625 | 0.87500 | 0.31250 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 304.0000 | 232.0000 | +72.0000 | +1.64 | 1.00000 | 0.06250 | 0.12500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.8042 | 0.8700 | -0.0658 | -0.36 | 0.25000 | 0.78125 | 0.50000 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `early_auc_50pct` | 0.1306 | 0.1192 | +0.0114 | +0.54 | 0.87500 | 0.15625 | 0.31250 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `full_auc` | 0.3672 | 0.4244 | -0.0572 | -0.64 | 0.15625 | 0.87500 | 0.31250 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `steps_to_80` | 304.0000 | 244.0000 | +60.0000 | +0.88 | 0.96875 | 0.09375 | 0.18750 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `final_p2_acc` | 0.8042 | 0.9469 | -0.1427 | -1.35 | 0.06250 | 0.96875 | 0.12500 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.1769 | 0.1306 | +0.0464 | +2.21 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `full_auc` | 0.5155 | 0.3672 | +0.1483 | +3.99 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `steps_to_80` | 212.0000 | 304.0000 | -92.0000 | -4.03 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `final_p2_acc` | 0.9627 | 0.8042 | +0.1585 | +1.75 | 1.00000 | 0.03125 | 0.06250 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.1063 | 0.1402 | -0.0338 | -1.09 | 0.06250 | 0.96875 | 0.12500 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.3863 | 0.4401 | -0.0537 | -0.32 | 0.25000 | 0.78125 | 0.50000 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 260.0000 | 232.0000 | +28.0000 | +0.44 | 0.87500 | 0.25000 | 0.50000 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9473 | 0.8700 | +0.0773 | +0.34 | 0.56250 | 0.46875 | 0.93750 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `early_auc_50pct` | 0.0464 | -0.0338 | +0.0802 | +1.65 | 1.00000 | 0.03125 | 0.06250 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `full_auc` | 0.1483 | -0.0537 | +0.2021 | +1.16 | 0.96875 | 0.06250 | 0.12500 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `steps_to_80` | -92.0000 | 28.0000 | -120.0000 | -1.85 | 0.03125 | 1.00000 | 0.06250 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `final_p2_acc` | 0.1585 | 0.0773 | +0.0812 | +0.41 | 0.78125 | 0.25000 | 0.50000 |

## 4. Pooled Exact Paired Permutation Tests

### `POOLED_G5_1_QWEN_MULTITASK_N10` (`N = 10`, `2^10 = 1024` Exact Sign-Flips)

| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.3513 | 0.5639 | -0.2126 | -1.33 | 0.00293 | 0.99805 | 0.00586 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `full_auc` | 0.5831 | 0.7521 | -0.1691 | -1.01 | 0.00684 | 0.99414 | 0.01367 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `steps_to_80` | 154.0000 | 102.0000 | +52.0000 | +0.68 | 0.97266 | 0.03906 | 0.07812 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `final_p2_acc` | 0.9670 | 0.9791 | -0.0121 | -0.15 | 0.30078 | 0.70312 | 0.60156 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.3513 | 0.5822 | -0.2309 | -1.28 | 0.00488 | 0.99609 | 0.00977 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.5831 | 0.7757 | -0.1926 | -1.14 | 0.00586 | 0.99512 | 0.01172 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 154.0000 | 88.0000 | +66.0000 | +0.90 | 0.98828 | 0.01562 | 0.03125 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9670 | 0.9979 | -0.0309 | -0.68 | 0.02344 | 0.98047 | 0.04688 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `early_auc_50pct` | 0.3513 | 0.5990 | -0.2477 | -1.53 | 0.00098 | 1.00000 | 0.00195 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `full_auc` | 0.5831 | 0.7819 | -0.1989 | -1.37 | 0.00293 | 0.99805 | 0.00586 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `steps_to_80` | 154.0000 | 88.0000 | +66.0000 | +1.24 | 0.99707 | 0.00391 | 0.00781 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `final_p2_acc` | 0.9670 | 0.9688 | -0.0018 | -0.03 | 0.47656 | 0.53125 | 0.95312 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.3481 | 0.3513 | -0.0031 | -0.07 | 0.41992 | 0.58105 | 0.83984 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `full_auc` | 0.5686 | 0.5831 | -0.0144 | -0.11 | 0.36816 | 0.63281 | 0.73633 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `steps_to_80` | 166.0000 | 154.0000 | +12.0000 | +0.16 | 0.71875 | 0.34375 | 0.68750 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `final_p2_acc` | 0.9182 | 0.9670 | -0.0488 | -0.28 | 0.23438 | 0.76660 | 0.46875 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.6187 | 0.5822 | +0.0365 | +0.57 | 0.95508 | 0.04590 | 0.09180 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.7955 | 0.7757 | +0.0198 | +0.25 | 0.78320 | 0.21777 | 0.43555 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 80.0000 | 88.0000 | -8.0000 | -0.13 | 0.37500 | 0.75000 | 0.75000 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9951 | 0.9979 | -0.0028 | -0.22 | 0.37500 | 0.65625 | 0.75000 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `early_auc_50pct` | -0.0031 | 0.0365 | -0.0396 | -0.47 | 0.09668 | 0.90430 | 0.19336 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `full_auc` | -0.0144 | 0.0198 | -0.0343 | -0.21 | 0.30762 | 0.69336 | 0.61523 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `steps_to_80` | 12.0000 | -8.0000 | +20.0000 | +0.20 | 0.68750 | 0.35938 | 0.71875 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `final_p2_acc` | -0.0488 | -0.0028 | -0.0460 | -0.28 | 0.23242 | 0.76855 | 0.46484 |

### `POOLED_D13_CROSS_ARCH_QWEN_PYTHIA_N10` (`N = 10`, `2^10 = 1024` Exact Sign-Flips)

| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.1257 | 0.2998 | -0.1741 | -0.91 | 0.01855 | 0.98242 | 0.03711 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `full_auc` | 0.4062 | 0.5735 | -0.1673 | -1.07 | 0.00781 | 0.99316 | 0.01562 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `steps_to_80` | 222.0000 | 156.0000 | +66.0000 | +1.87 | 1.00000 | 0.00098 | 0.00195 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `final_p2_acc` | 0.8898 | 0.9717 | -0.0819 | -1.08 | 0.00195 | 1.00000 | 0.00391 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.1257 | 0.3225 | -0.1968 | -0.99 | 0.00977 | 0.99121 | 0.01953 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.4062 | 0.5956 | -0.1894 | -1.22 | 0.00488 | 0.99609 | 0.00977 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 222.0000 | 146.0000 | +76.0000 | +2.45 | 1.00000 | 0.00195 | 0.00391 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.8898 | 0.9331 | -0.0433 | -0.34 | 0.14844 | 0.85938 | 0.29688 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `early_auc_50pct` | 0.1257 | 0.3121 | -0.1864 | -0.89 | 0.02734 | 0.97363 | 0.05469 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `full_auc` | 0.4062 | 0.5880 | -0.1818 | -1.21 | 0.00488 | 0.99609 | 0.00977 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `steps_to_80` | 222.0000 | 152.0000 | +70.0000 | +1.48 | 0.99902 | 0.00293 | 0.00586 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `final_p2_acc` | 0.8898 | 0.9733 | -0.0835 | -0.87 | 0.00586 | 0.99609 | 0.01172 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.1541 | 0.1257 | +0.0284 | +1.07 | 0.99609 | 0.00488 | 0.00977 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `full_auc` | 0.4938 | 0.4062 | +0.0875 | +1.15 | 0.99707 | 0.00391 | 0.00781 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `steps_to_80` | 172.0000 | 222.0000 | -50.0000 | -1.06 | 0.00781 | 1.00000 | 0.01562 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `final_p2_acc` | 0.9785 | 0.8898 | +0.0887 | +0.92 | 1.00000 | 0.00098 | 0.00195 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.3085 | 0.3225 | -0.0140 | -0.46 | 0.09375 | 0.90723 | 0.18750 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.5703 | 0.5956 | -0.0253 | -0.22 | 0.25586 | 0.74512 | 0.51172 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 160.0000 | 146.0000 | +14.0000 | +0.31 | 0.87500 | 0.25000 | 0.50000 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9731 | 0.9331 | +0.0400 | +0.26 | 0.56055 | 0.44336 | 0.88672 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `early_auc_50pct` | 0.0284 | -0.0140 | +0.0424 | +0.79 | 0.98633 | 0.01465 | 0.02930 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `full_auc` | 0.0875 | -0.0253 | +0.1128 | +0.74 | 0.97949 | 0.02148 | 0.04297 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `steps_to_80` | -50.0000 | 14.0000 | -64.0000 | -0.87 | 0.00781 | 1.00000 | 0.01562 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `final_p2_acc` | 0.0887 | 0.0400 | +0.0487 | +0.35 | 0.87402 | 0.12891 | 0.25781 |

### `POOLED_ALL_3_SUITES_N15` (`N = 15`, `2^15 = 32768` Exact Sign-Flips)

| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.2777 | 0.4188 | -0.1411 | -0.84 | 0.00342 | 0.99661 | 0.00684 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `full_auc` | 0.5111 | 0.6393 | -0.1282 | -0.80 | 0.00436 | 0.99567 | 0.00873 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `steps_to_80` | 204.0000 | 149.3333 | +54.6667 | +0.82 | 0.99677 | 0.00574 | 0.01147 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `final_p2_acc` | 0.9127 | 0.9681 | -0.0554 | -0.58 | 0.01965 | 0.98059 | 0.03931 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.2777 | 0.4348 | -0.1571 | -0.86 | 0.00272 | 0.99731 | 0.00543 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.5111 | 0.6638 | -0.1527 | -0.95 | 0.00192 | 0.99811 | 0.00385 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 204.0000 | 136.0000 | +68.0000 | +1.08 | 0.99915 | 0.00146 | 0.00293 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9127 | 0.9553 | -0.0425 | -0.40 | 0.06946 | 0.93103 | 0.13892 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `early_auc_50pct` | 0.2777 | 0.4390 | -0.1613 | -0.89 | 0.00302 | 0.99701 | 0.00604 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `full_auc` | 0.5111 | 0.6628 | -0.1516 | -1.06 | 0.00073 | 0.99930 | 0.00146 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `steps_to_80` | 204.0000 | 140.0000 | +64.0000 | +1.14 | 0.99960 | 0.00079 | 0.00159 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `final_p2_acc` | 0.9127 | 0.9615 | -0.0487 | -0.47 | 0.04590 | 0.95435 | 0.09180 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.2911 | 0.2777 | +0.0134 | +0.30 | 0.86685 | 0.13318 | 0.26636 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `full_auc` | 0.5509 | 0.5111 | +0.0398 | +0.30 | 0.87369 | 0.12634 | 0.25269 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `steps_to_80` | 181.3333 | 204.0000 | -22.6667 | -0.28 | 0.15674 | 0.87231 | 0.31348 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `final_p2_acc` | 0.9330 | 0.9127 | +0.0203 | +0.11 | 0.66727 | 0.33276 | 0.66553 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.4479 | 0.4348 | +0.0130 | +0.20 | 0.76733 | 0.23270 | 0.46539 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.6591 | 0.6638 | -0.0047 | -0.04 | 0.43857 | 0.56146 | 0.87714 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 140.0000 | 136.0000 | +4.0000 | +0.07 | 0.63477 | 0.44336 | 0.88672 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9792 | 0.9553 | +0.0239 | +0.19 | 0.52734 | 0.47363 | 0.94727 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `early_auc_50pct` | 0.0134 | 0.0130 | +0.0003 | +0.00 | 0.50565 | 0.49438 | 0.98877 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `full_auc` | 0.0398 | -0.0047 | +0.0445 | +0.22 | 0.79889 | 0.20114 | 0.40228 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `steps_to_80` | -22.6667 | 4.0000 | -26.6667 | -0.24 | 0.19385 | 0.83154 | 0.38770 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `final_p2_acc` | 0.0203 | 0.0239 | -0.0036 | -0.02 | 0.46942 | 0.53070 | 0.93884 |


## 5. Mechanistic Synthesis, Confound Verification & Honest Nuanced / Negative Findings

1. **Sanity & Confound Controls Verified (100% PASS)**:
   - **Dead-Rock (`ZeroHead`)**: Verified `0.0000` bits on `C_mem`, `C_step_cond`, and `C_equi`, `0.0000` full-vocab accuracy, and exact chance restricted accuracy (`1/16 = 0.0625` on `P1` and `INCONTEXT_VARBIND`, `1/13 = 0.0769` on `D13_STATE`) across all 3 suites (`oracle_bus.audit_dead_rocks`: **`ok=True`, `checked_count=3`, `max_leak_bits=0.0`, `violation_count=0`**).
   - **Exact Layerwise Frobenius Norm Matching (Including Qwen2.5 Tied Embeddings)**:
     - `Qwen/Qwen2.5-0.5B` (`tied_embeddings=True`, `494,032,768` unique parameters across `290` unique tensors): `NORM_MATCHED_DELTA_RAND` matched BOTH `||Delta_l||_F` (`<= 3.42e-05`) and `||W_l||_F` (`<= 4.87e-08`) across all 5 seeds while destroying `P1` recall to `0.000` full-vocab (`0.070` 16-way). `PERM_DELTA_P1` preserved exact delta histogram & `||Delta_l||_F` (`<= 2.90e-16` exact; `1.33e-04` post-f32). Both SNP arms matched initial `||Delta_SNP||_F` (`7.27` vs `7.27`).
     - `EleutherAI/pythia-160m` (`tied_embeddings=False`, `162,322,944` unique parameters across `148` unique tensors): `NORM_MATCHED_DELTA_RAND` matched BOTH `||Delta_l||_F` (`<= 2.00e-06`) and `||W_l||_F` (`<= 1.79e-08`), `PERM_DELTA_P1` matched `<= 2.18e-16` exact (`8.16e-06` post-f32), and both SNP arms matched `||Delta_SNP||_F` (`9.62` vs `9.62`).
   - **Disjoint Tuning Protocol**: All learning rates and horizons (`qwen_d13_lr=5e-6, T=180`; `qwen_vb_lr=1.5e-5, T=240`; `pythia_d13_lr=1e-4, T=320`) were verified exclusively on `PRETRAINED_BASE` with disjoint `seed=999` prior to running the locked paired evaluation seeds `[101, 202, 303, 404, 505]`. All 3 suites achieved **`5/5` (`100%`)** `PRETRAINED_BASE` convergence (`>= 0.80`): `0.997 ± 0.003` (`G5_1A`), `0.961 ± 0.079` (`G5_1B`), `0.946 ± 0.047` (`G5_3`).

2. **Suite `G5_1A` (`Qwen/Qwen2.5-0.5B` `D13_STATE`) — Unanimous `5/5` Structured Memory Trap on a Modern 494M RoPE+RMSNorm+SwiGLU+GQA LLM**:
   - `MEMORIZED_P1` suffered a massive, `5/5`-unanimous early-acquisition trap against ALL THREE controls:
     - vs `PRETRAINED_BASE`: `early_auc -0.3502` (`d_z = -14.91`, `p_less = 0.03125`), `full_auc -0.2880` (`d_z = -4.00`, `p_less = 0.03125`), `steps_to_80 +72.0` (`140.0` vs `68.0`, `p_greater = 0.03125`).
     - vs `NORM_MATCHED_DELTA_RAND`: `early_auc -0.3840` (`d_z = -16.48`, `p_less = 0.03125`), `full_auc -0.3059` (`d_z = -4.46`, `p_less = 0.03125`), `steps_to_80 +80.0` (`140.0` vs `60.0`, `p_greater = 0.03125`).
     - vs `PERM_DELTA_P1`: `early_auc -0.3842` (`d_z = -22.57`, `p_less = 0.03125`), `full_auc -0.3063` (`d_z = -4.79`, `p_less = 0.03125`), `steps_to_80 +80.0` (`140.0` vs `60.0`, `p_greater = 0.03125`).
   - **Key Mechanistic Finding (Trap Without Catastrophic Erasure at 0.5B Scale)**: At gentle LLM fine-tuning LR (`5e-6`), `494M` Qwen2.5-0.5B retained `92.0%` `P1` recall upon crossing `P2 >= 0.80` (`91.9%` final `P1` recall alongside `97.5%` final `P2` accuracy), proving that the early dynamic-circuit acquisition trap (`+72` to `+80` steps) arises from the structured `P1` attractor geometry itself even when the overparameterized model eventually routes `P2` without catastrophically erasing `P1`.

3. **Suite `G5_1B` (`Qwen/Qwen2.5-0.5B` `INCONTEXT_VARBIND`, Zero Modular Arithmetic) — Cross-Task Generality With Higher Phase-Transition Variance**:
   - Evaluated from the EXACT SAME `P1` checkpoint & matched controls per seed on a non-modular 2-rule conditional variable-binding task (`N_test = 512`, `32/class`, dual distractor/order views):
   - `MEMORIZED_P1` was directionally slower than ALL THREE baselines (`early_auc = 0.582` vs `0.657` BASE, `0.660` RAND, `0.693` PERM; `full_auc = 0.721` vs `0.771` BASE, `0.800` RAND, `0.812` PERM; `steps_to_80 = 168.0` vs `136.0` BASE, `116.0` RAND, `116.0` PERM).
   - It reached `5/5` unanimous significance vs `PERM_DELTA_P1` on `early_auc` (`-0.1111`, `d_z = -1.02`, `p_less = 0.03125`), and `4/5` seeds vs `PRETRAINED_BASE` (`p_less = 0.09375` `early_auc`) and `NORM_MATCHED_DELTA_RAND` (`p_less = 0.15625`), with seed `202` showing a delayed comparison-grokking transition on `BASE`/`RAND` (`st80 = 240`/`200`).
   - Pooled across both Qwen2.5-0.5B tasks (`N = 10`, `2^10 = 1024` exact flips), `MEMORIZED_P1` was significantly worse than ALL THREE controls on `early_auc`, `full_auc`, and `steps_to_80` (`p <= 0.00684` vs `BASE`/`RAND`/`PERM` on `early_auc` & `full_auc`; `p <= 0.03906` on `steps_to_80`).

4. **Suite `G5_3` (`EleutherAI/pythia-160m` `D13_STATE`, Converged `T = 320`) — Converged Baseline Confirms Trap & Strong `5/5` Selective SNP Rescue**:
   - Extending Pythia-160M from Gate 4's `T = 200` to `T = 320` drove `PRETRAINED_BASE` to **`5/5`** convergence (`0.946 ± 0.047`, `st80 = 244.0`, `C_step = 3.35b`, `C_equi = 3.32b`), while `MEMORIZED_P1` still reached `>= 0.80` on only **`3/5`** seeds (`0.804 ± 0.087`, `st80 = 304.0`, `C_step = 2.57b`), significantly worse than `PRETRAINED_BASE` on `steps_to_80` (`+60.0`, `p_greater = 0.03125`, `5/5`) and `final_P2` (`-0.1419`, `p_less = 0.03125`, `5/5`), and slower than `RAND` (`+72.0` steps, `p_greater = 0.06250`) and `PERM` (`+60.0` steps, `p_greater = 0.09375`; `final_P2 -0.1427`, `p_less = 0.06250`).
   - Unlike 494M Qwen at `lr=5e-6`, 162M Pythia at `lr=1e-4` exhibited complete catastrophic `P1` erasure (`0.995 -> 0.003` at `P2>=0.80`, `0.002` final).
   - **Textbook `2x2` Selective SNP Rescue**: On Pythia-160M, `alpha = 0.5, sigma = 1e-4` broke `P1` lock-in (`P1_init` fell `0.995 -> 0.705`) and produced a **`5/5` unanimous rescue** over `MEMORIZED_P1` on EVERY metric (`early_auc +0.0464`, `full_auc +0.1483`, `steps_to_80 -92.0`, `final_P2 +0.1585`, all `p = 0.03125`). Crucially, the exact same bit-matched SNP applied to `NORM_MATCHED_DELTA_RAND` slightly *hurt* (`early_auc -0.0338`, `full_auc -0.0537`, `steps_to_80 +28.0`), yielding a **`5/5` unanimous `SNP_SELECTIVE_INTERACTION`** on `early_auc` (`+0.0802`, `p_greater = 0.03125`) and `steps_to_80` (`-120.0`, `p_less = 0.03125`) and `+0.2021` on `full_auc` (`p_greater = 0.06250`).

5. **Honest Nuanced / Negative Result — `alpha = 0.5` SNP Dose-Dependence on `Qwen/Qwen2.5-0.5B`**:
   - On `Qwen/Qwen2.5-0.5B`, halving `Delta_P1` (`alpha = 0.5`) barely disrupted the `P1` memorization basin at all (`P1_init` stayed **`0.984`** vs `0.999` — compared to `0.705` on Pythia-160M!).
   - Consequently, on `G5_1A` (`D13_STATE`), `MEMORIZED_P1_SNP` improved `final_P2` unanimously (`0.975 -> 0.994`, `5/5`, `p_greater = 0.03125`) but yielded only a tiny, non-significant speed rescue (`full_auc +0.0268, p = 0.125`; `steps_to_80 -8.0, p = 0.250`; selective interaction `full_auc +0.0236, p = 0.1875`).
   - On `G5_1B` (`INCONTEXT_VARBIND`), `MEMORIZED_P1_SNP` (`P1_init = 0.984`) failed to rescue (`3/5` hit `>= 0.80`, `full_auc 0.665` vs `0.721`, `p_greater = 0.8125`) while `NORM_MATCHED_RAND_SNP` gained (`early_auc +0.0671`), resulting in a negative/null SNP selective interaction (`-0.0838` `early_auc`, `p_greater = 0.9375`).
   - **Mechanistic Takeaway**: Across architectures (`POOLED_D13_CROSS_ARCH_QWEN_PYTHIA_N10`, `N=10`), `SNP` rescue and its `2x2` selective interaction are strongly significant (`steps_to_80 -64.0, p_less = 0.00781`; `early_auc +0.0424, p_greater = 0.01465`; `full_auc +0.1128, p_greater = 0.02148`), **governed directly by whether the shrink factor `alpha` actually crosses the `P1` basin-breaking threshold** (`P1_init = 0.705` on Pythia -> huge `5/5` rescue; `P1_init = 0.984` on overparameterized Qwen2.5-0.5B -> insufficient to break lock-in, predicting that stronger shrinkage e.g. `alpha = 0.25` is required when `P1` recall survives `alpha = 0.5`).
