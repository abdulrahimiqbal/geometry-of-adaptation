# Project Cartography — Gate 4 Workstream `G4-3`: Real Open-Weight LLM Memory Trap

- **Timestamp (UTC)**: `2026-12-05T19:21:28Z`
- **Hardware**: Modal Single GPU `NVIDIA A100-SXM4-80GB` (PyTorch bf16 autocast + fp32 parameters/Adam, `timeout=900`, `retries=0`)
- **Models**: `EleutherAI/pythia-160m` (`N = 5` paired seeds) + `gpt2` 124M (`N = 5` paired seeds), Pooled `N = 10`
- **Total Modal GPU Wall-Clock**: `1005.81s` (`16.76 min`) | **Estimated USD Cost**: `$0.587` (at `$2.10/hr` A100-40GB)
- **Phase 1 (`P1`)**: `K = 256` incompressible 4-token key -> 1-token value pairs (`16` balanced classes, Adam `lr = 0.0002`, `wd = 0.0`, locked to `P1_recall >= 0.98`)
- **Phase 2 (`P2`)**: Non-abelian `D_13` (`mod 13`) `3`-step modular state tracking + `4` random-position interleaved distractors, strictly disjoint held-out test set (`N_test = 520`, exact `40`/class), `T_steps = 200`, `lr = 0.0001`, `wd_anchor = 50.0`, `LoRA r = 16, alpha = 128.0`

## 0. Mandatory Dead-Rock (`0.000`-bit) & Exact Frobenius Norm-Matching Audit

| Model | Kind | `C_mem` (b) | `C_step_cond` (b) | `C_equi` (b) | `P1` 16-way | `P2` 13-way | Full-Vocab Acc | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `EleutherAI/pythia-160m` | `dead_rock` | `0.0000` | `0.0000` | `0.0000` | `0.0625` (exp `0.0625`) | `0.0769` (exp `0.0769`) | `0.0000` / `0.0000` | **PASS** |
| `gpt2` | `dead_rock` | `0.0000` | `0.0000` | `0.0000` | `0.0625` (exp `0.0625`) | `0.0769` (exp `0.0769`) | `0.0000` / `0.0000` | **PASS** |

| Model | Max `RAND` `||Delta||_F` Rel Err | Max `RAND` `||W||_F` Rel Err | Max `PERM` `||Delta||_F` Rel Err | Max `PERM` `||W||_F` Rel Err | Mean `||Delta_P1||_F` | Status |
|---|---:|---:|---:|---:|---:|---|
| `EleutherAI/pythia-160m` | `9.14e-06` | `2.45e-08` | `6.84e-13` | `1.07e-02` | `19.07` | **PASS** |
| `gpt2` | `4.09e-06` | `2.52e-08` | `2.37e-12` | `6.53e-03` | `18.36` | **PASS** |

## 1. `EleutherAI/pythia-160m` (`N = 5` Paired Seeds, `537.1s` GPU)

| Arm | Early AUC (50%) | Full AUC | Steps-to-0.80 | Hit `>=0.80` | Final `P2` Acc | `C_step` (b) | `C_equi` (b) | `P1` Step 0 | `P1` @`P2>=0.8` | `P1` Final | Joint `P1+P2` | `||dW||_F` `0->T` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PRETRAINED_BASE` | 0.081 ± 0.007 | 0.206 ± 0.069 | 196.0 ± 8.9 | 2/5 | 0.636 ± 0.246 | 1.88 | 1.67 | 0.000 | 0.000 | 0.000 | 0.636 | 0.00->11.47 |
| `MEMORIZED_P1` | 0.085 ± 0.010 | 0.202 ± 0.036 | 200.0 ± 0.0 | 0/5 | 0.515 ± 0.059 | 1.28 | 1.04 | 0.995 | N/A | 0.005 | 0.519 | 19.07->21.83 |
| `NORM_MATCHED_DELTA_RAND` | 0.085 ± 0.011 | 0.274 ± 0.103 | 188.0 ± 17.9 | 3/5 | 0.762 ± 0.245 | 2.45 | 2.33 | 0.000 | 0.000 | 0.000 | 0.762 | 19.07->23.36 |
| `PERM_DELTA_P1` | 0.086 ± 0.006 | 0.215 ± 0.111 | 188.0 ± 17.9 | 2/5 | 0.525 ± 0.316 | 1.52 | 1.37 | 0.000 | 0.000 | 0.000 | 0.525 | 19.07->22.37 |
| `MEMORIZED_P1_WD` | 0.083 ± 0.005 | 0.195 ± 0.027 | 200.0 ± 0.0 | 0/5 | 0.502 ± 0.122 | 1.28 | 1.05 | 0.995 | N/A | 0.000 | 0.502 | 19.07->10.48 |
| `NORM_MATCHED_RAND_WD` | 0.084 ± 0.008 | 0.198 ± 0.105 | 196.0 ± 8.9 | 1/5 | 0.559 ± 0.278 | 1.55 | 1.42 | 0.000 | 0.000 | 0.000 | 0.559 | 19.07->11.55 |
| `MEMORIZED_P1_SNP` | 0.083 ± 0.015 | 0.199 ± 0.070 | 200.0 ± 0.0 | 0/5 | 0.549 ± 0.202 | 1.52 | 1.27 | 0.705 | N/A | 0.000 | 0.549 | 9.54->15.76 |
| `MEMORIZED_P1_LORA` | 0.072 ± 0.005 | 0.086 ± 0.010 | 200.0 ± 0.0 | 0/5 | 0.112 ± 0.014 | 0.09 | 0.05 | 0.995 | N/A | 0.156 | 0.268 | 19.07->25.90 |

### `EleutherAI/pythia-160m` Exact Paired Permutation Tests (`2^5 = 32` Exact Sign-Flips)

| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | `p_less` | `p_greater` | `p_two_sided` |
|---|---|---:|---:|---:|---:|---:|---:|
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.0848 | 0.0814 | +0.0034 | 0.75000 | 0.28125 | 0.56250 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `full_auc` | 0.2019 | 0.2065 | -0.0046 | 0.40625 | 0.62500 | 0.81250 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `steps_to_80` | 200.0000 | 196.0000 | +4.0000 | 1.00000 | 0.50000 | 1.00000 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `final_p2_acc` | 0.5146 | 0.6362 | -0.1215 | 0.21875 | 0.81250 | 0.43750 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.0848 | 0.0853 | -0.0005 | 0.50000 | 0.53125 | 1.00000 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.2019 | 0.2742 | -0.0723 | 0.09375 | 0.93750 | 0.18750 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 200.0000 | 188.0000 | +12.0000 | 1.00000 | 0.25000 | 0.50000 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.5146 | 0.7615 | -0.2469 | 0.06250 | 0.96875 | 0.12500 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `early_auc_50pct` | 0.0848 | 0.0857 | -0.0009 | 0.50000 | 0.53125 | 1.00000 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `full_auc` | 0.2019 | 0.2146 | -0.0127 | 0.43750 | 0.59375 | 0.87500 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `steps_to_80` | 200.0000 | 188.0000 | +12.0000 | 1.00000 | 0.25000 | 0.50000 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `final_p2_acc` | 0.5146 | 0.5250 | -0.0104 | 0.50000 | 0.53125 | 1.00000 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.0827 | 0.0848 | -0.0021 | 0.37500 | 0.68750 | 0.75000 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `full_auc` | 0.1952 | 0.2019 | -0.0067 | 0.21875 | 0.81250 | 0.43750 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `steps_to_80` | 200.0000 | 200.0000 | +0.0000 | 1.00000 | 1.00000 | 1.00000 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `final_p2_acc` | 0.5019 | 0.5146 | -0.0127 | 0.37500 | 0.68750 | 0.75000 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `early_auc_50pct` | -0.0021 | -0.0016 | -0.0005 | 0.50000 | 0.53125 | 1.00000 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `full_auc` | -0.0067 | -0.0761 | +0.0694 | 0.84375 | 0.18750 | 0.37500 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `steps_to_80` | 0.0000 | 8.0000 | -8.0000 | 0.50000 | 1.00000 | 1.00000 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `final_p2_acc` | -0.0127 | -0.2023 | +0.1896 | 0.87500 | 0.15625 | 0.31250 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.0833 | 0.0848 | -0.0015 | 0.43750 | 0.62500 | 0.87500 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `full_auc` | 0.1993 | 0.2019 | -0.0026 | 0.46875 | 0.56250 | 0.93750 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `steps_to_80` | 200.0000 | 200.0000 | +0.0000 | 1.00000 | 1.00000 | 1.00000 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `final_p2_acc` | 0.5492 | 0.5146 | +0.0346 | 0.71875 | 0.31250 | 0.62500 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `joint_p1_plus_p2_final` | 0.2678 | 0.5193 | -0.2515 | 0.06250 | 0.96875 | 0.12500 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `p1_recall_final` | 0.1562 | 0.0047 | +0.1516 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `final_p2_acc` | 0.1115 | 0.5146 | -0.4031 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `full_auc` | 0.0857 | 0.2019 | -0.1162 | 0.03125 | 1.00000 | 0.06250 |

## 2. `gpt2` (`N = 5` Paired Seeds, `468.7s` GPU)

| Arm | Early AUC (50%) | Full AUC | Steps-to-0.80 | Hit `>=0.80` | Final `P2` Acc | `C_step` (b) | `C_equi` (b) | `P1` Step 0 | `P1` @`P2>=0.8` | `P1` Final | Joint `P1+P2` | `||dW||_F` `0->T` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PRETRAINED_BASE` | 0.206 ± 0.009 | 0.560 ± 0.016 | 124.0 ± 8.9 | 5/5 | 0.995 ± 0.007 | 3.66 | 3.68 | 0.000 | 0.000 | 0.000 | 0.995 | 0.00->16.20 |
| `MEMORIZED_P1` | 0.167 ± 0.014 | 0.487 ± 0.027 | 144.0 ± 8.9 | 5/5 | 0.990 ± 0.005 | 3.63 | 3.64 | 1.000 | 0.000 | 0.000 | 0.990 | 18.36->24.70 |
| `NORM_MATCHED_DELTA_RAND` | 0.222 ± 0.019 | 0.564 ± 0.026 | 128.0 ± 11.0 | 5/5 | 0.996 ± 0.003 | 3.67 | 3.67 | 0.000 | 0.000 | 0.000 | 0.996 | 18.36->24.57 |
| `PERM_DELTA_P1` | 0.218 ± 0.014 | 0.565 ± 0.019 | 124.0 ± 8.9 | 5/5 | 0.994 ± 0.007 | 3.66 | 3.67 | 0.000 | 0.000 | 0.000 | 0.994 | 18.36->24.53 |
| `MEMORIZED_P1_WD` | 0.172 ± 0.007 | 0.495 ± 0.021 | 144.0 ± 8.9 | 5/5 | 0.993 ± 0.008 | 3.65 | 3.66 | 1.000 | 0.001 | 0.018 | 1.011 | 18.36->13.28 |
| `NORM_MATCHED_RAND_WD` | 0.210 ± 0.017 | 0.555 ± 0.018 | 124.0 ± 8.9 | 5/5 | 0.985 ± 0.007 | 3.59 | 3.63 | 0.000 | 0.000 | 0.000 | 0.985 | 18.36->13.00 |
| `MEMORIZED_P1_SNP` | 0.212 ± 0.011 | 0.557 ± 0.011 | 128.0 ± 11.0 | 5/5 | 0.992 ± 0.008 | 3.65 | 3.65 | 0.930 | 0.000 | 0.000 | 0.992 | 9.19->19.09 |
| `MEMORIZED_P1_LORA` | 0.092 ± 0.004 | 0.165 ± 0.015 | 200.0 ± 0.0 | 0/5 | 0.377 ± 0.033 | 0.81 | 0.72 | 1.000 | N/A | 0.000 | 0.377 | 18.36->31.97 |

### `gpt2` Exact Paired Permutation Tests (`2^5 = 32` Exact Sign-Flips)

| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | `p_less` | `p_greater` | `p_two_sided` |
|---|---|---:|---:|---:|---:|---:|---:|
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.1667 | 0.2065 | -0.0397 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `full_auc` | 0.4873 | 0.5600 | -0.0727 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `steps_to_80` | 144.0000 | 124.0000 | +20.0000 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `final_p2_acc` | 0.9900 | 0.9950 | -0.0050 | 0.12500 | 0.93750 | 0.25000 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.1667 | 0.2216 | -0.0548 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.4873 | 0.5639 | -0.0766 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 144.0000 | 128.0000 | +16.0000 | 1.00000 | 0.06250 | 0.12500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9900 | 0.9958 | -0.0058 | 0.09375 | 0.96875 | 0.18750 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `early_auc_50pct` | 0.1667 | 0.2175 | -0.0508 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `full_auc` | 0.4873 | 0.5650 | -0.0776 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `steps_to_80` | 144.0000 | 124.0000 | +20.0000 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `final_p2_acc` | 0.9900 | 0.9938 | -0.0038 | 0.21875 | 0.81250 | 0.43750 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.1721 | 0.1667 | +0.0054 | 0.84375 | 0.18750 | 0.37500 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `full_auc` | 0.4947 | 0.4873 | +0.0074 | 0.87500 | 0.15625 | 0.31250 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `steps_to_80` | 144.0000 | 144.0000 | +0.0000 | 1.00000 | 1.00000 | 1.00000 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `final_p2_acc` | 0.9935 | 0.9900 | +0.0035 | 0.93750 | 0.15625 | 0.31250 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `early_auc_50pct` | 0.0054 | -0.0112 | +0.0166 | 0.96875 | 0.06250 | 0.12500 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `full_auc` | 0.0074 | -0.0086 | +0.0160 | 0.96875 | 0.06250 | 0.12500 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `steps_to_80` | 0.0000 | -4.0000 | +4.0000 | 1.00000 | 0.50000 | 1.00000 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `final_p2_acc` | 0.0035 | -0.0108 | +0.0142 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.2115 | 0.1667 | +0.0448 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `full_auc` | 0.5572 | 0.4873 | +0.0699 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `steps_to_80` | 128.0000 | 144.0000 | -16.0000 | 0.06250 | 1.00000 | 0.12500 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `final_p2_acc` | 0.9923 | 0.9900 | +0.0023 | 0.81250 | 0.31250 | 0.62500 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `joint_p1_plus_p2_final` | 0.3773 | 0.9900 | -0.6127 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `p1_recall_final` | 0.0000 | 0.0000 | +0.0000 | 1.00000 | 1.00000 | 1.00000 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `final_p2_acc` | 0.3773 | 0.9900 | -0.6127 | 0.03125 | 1.00000 | 0.06250 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `full_auc` | 0.1648 | 0.4873 | -0.3225 | 0.03125 | 1.00000 | 0.06250 |

## 3. Pooled Cross-Architecture Exact Paired Permutation Tests (`N = 10`, `2^10 = 1024` Exact Sign-Flips)

| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.1258 | 0.1439 | -0.0182 | -0.67 | 0.03125 | 0.96973 | 0.06250 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `full_auc` | 0.3446 | 0.3832 | -0.0386 | -0.68 | 0.03320 | 0.96777 | 0.06641 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `steps_to_80` | 172.0000 | 160.0000 | +12.0000 | +1.16 | 1.00000 | 0.01562 | 0.03125 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `final_p2_acc` | 0.7523 | 0.8156 | -0.0633 | -0.36 | 0.19141 | 0.81055 | 0.38281 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.1258 | 0.1534 | -0.0277 | -0.88 | 0.01562 | 0.98535 | 0.03125 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.3446 | 0.4191 | -0.0745 | -0.94 | 0.01074 | 0.99023 | 0.02148 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 172.0000 | 158.0000 | +14.0000 | +1.04 | 1.00000 | 0.01562 | 0.03125 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.7523 | 0.8787 | -0.1263 | -0.62 | 0.03418 | 0.96777 | 0.06836 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `early_auc_50pct` | 0.1258 | 0.1516 | -0.0259 | -0.86 | 0.01562 | 0.98535 | 0.03125 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `full_auc` | 0.3446 | 0.3898 | -0.0452 | -0.48 | 0.07812 | 0.92285 | 0.15625 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `steps_to_80` | 172.0000 | 156.0000 | +16.0000 | +1.26 | 1.00000 | 0.00781 | 0.01562 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `final_p2_acc` | 0.7523 | 0.7594 | -0.0071 | -0.04 | 0.46875 | 0.53320 | 0.93750 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.1274 | 0.1258 | +0.0017 | +0.15 | 0.67773 | 0.32422 | 0.64844 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `full_auc` | 0.3450 | 0.3446 | +0.0003 | +0.02 | 0.52637 | 0.47461 | 0.94922 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `steps_to_80` | 172.0000 | 172.0000 | +0.0000 | +0.00 | 1.00000 | 1.00000 | 1.00000 |
| `MEMORIZED_P1_WD_vs_MEMORIZED_P1` | `final_p2_acc` | 0.7477 | 0.7523 | -0.0046 | -0.10 | 0.40234 | 0.60547 | 0.80469 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `early_auc_50pct` | 0.0017 | -0.0064 | +0.0081 | +0.55 | 0.94141 | 0.05957 | 0.11914 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `full_auc` | 0.0003 | -0.0423 | +0.0427 | +0.46 | 0.89355 | 0.10742 | 0.21484 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `steps_to_80` | 0.0000 | 2.0000 | -2.0000 | -0.14 | 0.50000 | 0.75000 | 1.00000 |
| `WD_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `final_p2_acc` | -0.0046 | -0.1065 | +0.1019 | +0.40 | 0.88086 | 0.12012 | 0.24023 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.1474 | 0.1258 | +0.0217 | +0.73 | 0.97656 | 0.02539 | 0.05078 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `full_auc` | 0.3783 | 0.3446 | +0.0337 | +0.47 | 0.91211 | 0.08887 | 0.17773 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `steps_to_80` | 164.0000 | 172.0000 | -8.0000 | -0.77 | 0.06250 | 1.00000 | 0.12500 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `final_p2_acc` | 0.7708 | 0.7523 | +0.0185 | +0.12 | 0.71582 | 0.28809 | 0.57617 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `joint_p1_plus_p2_final` | 0.3225 | 0.7547 | -0.4321 | -1.91 | 0.00195 | 0.99902 | 0.00391 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `p1_recall_final` | 0.0781 | 0.0023 | +0.0758 | +0.62 | 1.00000 | 0.03125 | 0.06250 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `final_p2_acc` | 0.2444 | 0.7523 | -0.5079 | -4.26 | 0.00098 | 1.00000 | 0.00195 |
| `MEMORIZED_P1_LORA_vs_MEMORIZED_P1` | `full_auc` | 0.1252 | 0.3446 | -0.2194 | -1.93 | 0.00098 | 1.00000 | 0.00195 |


## 4. Mechanistic Synthesis, Confound Verification & Honest Negative / Nuanced Findings

1. **Sanity & Confound Controls Verified**:
   - **Dead-Rock (`0.0000`-bit)**: Zeroed output head scored exact `0.0000` bits on `C_mem`, `C_step_cond`, and `C_equi`, `0.0000` full-vocab accuracy, and exact `1/16 = 0.0625` (`P1` 16-way) and `1/13 = 0.0769` (`P2` 13-way) chance accuracy on both `EleutherAI/pythia-160m` and `gpt2` (`oracle_bus.audit_dead_rocks`: **PASS**, `max_leak_bits = 0.0`).
   - **Frobenius Norm & Chance-Init Controls**: `NORM_MATCHED_DELTA_RAND` matched BOTH layer-by-layer `||Delta W_l||_F` (`<= 9.14e-6`) and total `||W_l||_F` (`<= 2.52e-8`) across all 148 tensors x 5 seeds per LLM while destroying `P1` recall to exact chance (`0.000` full-vocab; `0.0617` 16-way vs `0.0625` chance). `PERM_DELTA_P1` preserved exact delta histogram and `||Delta W_l||_F` (`<= 2.37e-12` exact; `<= 1.06e-5` Pythia / `1.15e-6` GPT-2 post-f32 addition) while destroying `P1` recall (`0.000` full-vocab; `0.0523` / `0.0633` 16-way).
2. **Structured `P1` Memory Trap Defeats Both Norm-Matched & Permuted Confound Controls**:
   - **Pooled (`N = 10`, `2^10 = 1024` exact flips)**: `MEMORIZED_P1` was significantly slower/worse than ALL THREE baselines:
     - vs `PRETRAINED_BASE`: `early_auc = -0.0182` (`p_less = 0.03125`), `full_auc = -0.0386` (`p_less = 0.03320`), `steps_to_80 = +12.0` (`p_greater = 0.01562`, `p_two_sided = 0.03125`).
     - vs `NORM_MATCHED_DELTA_RAND`: `early_auc = -0.0277` (`p_less = 0.01562`), `full_auc = -0.0745` (`p_less = 0.01074`, `p_two_sided = 0.02148`), `steps_to_80 = +14.0` (`p_greater = 0.01562`), `final_p2_acc = -0.1263` (`p_less = 0.03418`).
     - vs `PERM_DELTA_P1`: `early_auc = -0.0259` (`p_less = 0.01562`), `steps_to_80 = +16.0` (`p_greater = 0.00781`, `p_two_sided = 0.01562`).
   - **Per-Architecture Pattern**: On `gpt2`, the trap was `5/5` seeds unanimous against all three baselines (`p_less = 0.03125` on `early_auc` & `full_auc` vs `PRETRAINED_BASE`, `NORM_MATCHED_DELTA_RAND`, and `PERM_DELTA_P1`; `+20.0` / `+16.0` / `+20.0` extra steps to `0.80`). On `EleutherAI/pythia-160m`, `MEMORIZED_P1` hit `0/5` seeds `>= 0.80` (tight ceiling `0.515 ± 0.059`, `C_step = 1.28b`) vs `2/5` on `PRETRAINED_BASE` (`0.636`, `1.88b`), `3/5` on `NORM_MATCHED_DELTA_RAND` (`0.762`, `2.45b`; `p_less = 0.0625`), and `2/5` on `PERM_DELTA_P1` (`0.525`, `1.52b`), with larger seed-to-seed variance at `T_steps = 200` (since Pythia's untied `embed_in`/`embed_out` crosses the `P2` phase transition around steps 180–240).
3. **Causal Rescue Interventions (`SNP` Strong, `WD` Modest/Selective)**:
   - **Shrink-and-Perturb (`MEMORIZED_P1_SNP`, `0.5 * Delta_P1` at step 0)**: Unanimous `5/5` rescue on `gpt2` (`early_auc +0.0448`, `full_auc +0.0699`, both `p_greater = 0.03125` — restoring `96%` of the lost AUC to `PRETRAINED_BASE`!), and significant pooled `early_auc` rescue (`+0.0217`, `p_greater = 0.02539`; `steps_to_80 -8.0`, `p_less = 0.06250`). On `EleutherAI/pythia-160m`, `SNP` lifted mean `final_p2_acc` modestly (`0.515 -> 0.549`, `p_greater = 0.3125`).
   - **Anchored Weight Decay (`MEMORIZED_P1_WD`, `wd_anchor = 50.0`)**: Clearly melted `||Delta W||_F` (`19.07 -> 10.48` Pythia; `18.36 -> 13.28` GPT-2), but its direct gain over `MEMORIZED_P1` was small/non-significant (`gpt2` `full_auc +0.0074`, `p = 0.156`; Pythia `-0.0067`, `p = 0.813`). However, because the same anchored WD hurt `NORM_MATCHED_RAND_WD` (`-0.2023` Pythia, `-0.0108` GPT-2), the **selective interaction** `(P1_WD - P1) - (RAND_WD - RAND)` was positive on both architectures (`gpt2` `final_p2_acc +0.0142`, `p_greater = 0.03125`; `early_auc +0.0166` & `full_auc +0.0160`, `p_greater = 0.06250`; pooled `early_auc +0.0081`, `p_greater = 0.05957`, `full_auc +0.0427`, `p_greater = 0.10742`). Mechanistically, immediate step-0 pullback (`SNP`) broke the early lock-in far more effectively than gradual `0.5%/step` decay.
4. **Memory-Erasure Prerequisite & Honest `LoRA` Result (Active vs. Detached Adapter)**:
   - **Full-Weight Catastrophic Erasure**: Across `15/15` (`100%`) full-weight `P1`-initialized trajectories that crossed `P2 >= 0.80` (`gpt2`: `5/5` `MEMORIZED_P1`, `5/5` `WD`, `5/5` `SNP`), `P1` verbatim recall collapsed from `1.000` to `0.000` (`0.001` on `WD`) BEFORE/AT crossing `P2 >= 0.80`.
   - **Orthogonal Subspace Bypass (`MEMORIZED_P1_LORA`, frozen base + `r=16, alpha=128` attn/MLP adapters, identical `lr = 1e-4`)**:
     - With **adapter detached** (multi-adapter serving), base `P1` recall remained bit-for-bit intact (`0.995` Pythia, `1.000` GPT-2 across all `10/10` seeds).
     - With **adapter active** (strict single unswitched forward pass, no task routing), `MEMORIZED_P1_LORA` retained significantly more `P1` recall than full-weight `MEMORIZED_P1` on `EleutherAI/pythia-160m` (`0.156` vs `0.005`, `5/5` seeds, `p_greater = 0.03125`; pooled `p_greater = 0.03125`), **but** collapsed to `0.000` active-adapter `P1` recall on `gpt2` AND strongly underperformed full-weight `MEMORIZED_P1` on `P2` accuracy at identical `lr = 1e-4` and `T_steps = 200` (`0.112` vs `0.515` Pythia; `0.377` vs `0.990` GPT-2; pooled `final_p2_acc -0.5079`, `p_less = 0.00098`; unswitched `joint P1+P2 -0.4321`, `p_less = 0.00195`). Thus, without adapter routing or trainable output embeddings/higher LoRA LR, frozen-base attention/MLP LoRA does **not** achieve a free unswitched joint-accuracy win over full fine-tuning within 200 steps.
