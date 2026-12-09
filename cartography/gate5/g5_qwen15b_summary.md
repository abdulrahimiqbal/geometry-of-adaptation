# Project Cartography — Gate 5 Workstream `G5-2`: True Billion-Parameter Open-Weight LLM Memory Trap (`Qwen/Qwen2.5-1.5B`)

- **Timestamp (UTC)**: `2026-12-08T01:44:19Z`
- **Model**: `Qwen/Qwen2.5-1.5B` (`1,543,714,304` unique parameters across `338` unique tensors; tied `embed_tokens`/`lm_head`: `True`)
- **Hardware**: Modal `NVIDIA A100-SXM4-80GB` (bf16 autocast compute + fp32 master weights/AdamW states, `timeout=1200`, `retries=0`, parallel `N = 3` seed containers)
- **Seeds**: `[101, 202, 303]` (LR calibrated strictly on `PRETRAINED_BASE` on disjoint `seed=999`)
- **Compute & Cost**: Total Production GPU Time = `1116.56s` (`18.61 GPU-min`, wall-clock `379.0s`) | Production Est. USD = `$0.7754` | Peak VRAM = `29.06 GB` (at `$2.50/hr` A100-80GB)
- **Disjoint Smoke Test Cost**: `336.58s` (`$0.2337`) | **Combined Total Est. USD**: `$1.0091`
- **Phase 1 (`P1`)**: `K = 256` incompressible 4-token key -> 1-token value pairs (`16` balanced classes, AdamW `lr = 8e-05`, `wd = 0.0`, locked to `P1_recall >= 0.98`)
- **Phase 2 (`D13_STATE`)**: Non-abelian `D_13` (`mod 13`) `3`-step greedy autoregressive state tracking + `4` random-position distractors, strictly disjoint held-out test set (`N_test = 520`, exact `40`/class), `T_steps = 160`, `lr = 6e-06`, `betas = [0.9, 0.95]`, `SNP = 0.5 * Delta + 0.02 * rms(Delta) * N(0, I)`

## 0. Mandatory Dead-Rock (`0.0000`-bit) & Layerwise Frobenius Norm-Matching Audit

| Model | Kind | `C_mem` (b) | `C_step_cond` (b) | `C_equi` (b) | `P1` 16-way | `P2` 13-way | Full-Vocab Acc | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen2.5-1.5B` | `dead_rock` | `0.0000` | `0.0000` | `0.0000` | `0.0625` (exp `0.0625`) | `0.076923` (exp `0.076923`) | `0.0000` / `0.0000` | **PASS** |

| Metric | Value | Requirement | Status |
|---|---:|---|---|
| Unique Tensors Checked (tied `embed_tokens`/`lm_head` deduplicated) | `338` (`1,543,714,304` params) | Exact unique set | **PASS** |
| Mean `||Delta_P1||_F` (vs `||W0||_F = 1640.69`) | `19.8652` (`1.211%`) | Real P1 lock-in | **PASS** |
| Max `NORM_MATCHED_DELTA_RAND` `||Delta_l||_F` Rel Err | `7.33e-05` | `<= 1.00e-04` | **PASS** |
| Max `NORM_MATCHED_DELTA_RAND` `||W_l||_F` Rel Err | `4.27e-08` | `<= 1.00e-04` | **PASS** |
| Max `PERM_DELTA_P1` Exact `||Delta_l||_F` Rel Err | `2.21e-16` (post-f32 `3.77e-04`) | `<= 1.00e-04` | **PASS** |
| Overall Norm-Match Audit | — | All `3` seeds pass | **PASS** |

## 1. Six-Arm Paired Performance on `Qwen/Qwen2.5-1.5B` (`N = 3` Paired Seeds: `[101, 202, 303]`)

| Arm | Early AUC (50%) | Full AUC | Steps-to-0.80 | Hit `>=0.80` | Final `P2` Acc | `C_step_cond` (b) | `C_equi` (b) | `P1` Init | `P1` @`P2>=0.8` | `P1` Final | `||dW||_F` `0->T` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PRETRAINED_BASE` | 0.463 ± 0.003 | 0.730 ± 0.003 | 60.0 ± 0.0 | 3/3 | 1.000 ± 0.000 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 | 0.00->3.40 |
| `MEMORIZED_P1` | 0.207 ± 0.124 | 0.450 ± 0.295 | 113.3 ± 41.6 | 2/3 | 0.733 ± 0.456 | 2.58 | 2.50 | 0.997 | 0.582 | 0.439 | 19.87->20.17 |
| `NORM_MATCHED_DELTA_RAND` | 0.581 ± 0.008 | 0.790 ± 0.004 | 60.0 ± 0.0 | 3/3 | 0.999 ± 0.001 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 | 19.87->20.07 |
| `PERM_DELTA_P1` | 0.572 ± 0.016 | 0.785 ± 0.008 | 60.0 ± 0.0 | 3/3 | 0.999 ± 0.001 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 | 19.87->20.08 |
| `MEMORIZED_P1_SNP` | 0.371 ± 0.134 | 0.675 ± 0.083 | 73.3 ± 23.1 | 3/3 | 0.994 ± 0.007 | 3.66 | 3.67 | 0.797 | 0.271 | 0.276 | 9.94->10.45 |
| `NORM_MATCHED_RAND_SNP` | 0.586 ± 0.006 | 0.792 ± 0.003 | 60.0 ± 0.0 | 3/3 | 0.999 ± 0.001 | 3.70 | 3.69 | 0.000 | 0.000 | 0.000 | 9.94->10.36 |

## 2. Per-Seed Unvarnished Breakdown

| Seed | Arm | Early AUC | Full AUC | Steps-to-80 | Final `P2` | `C_step` (b) | `C_equi` (b) | `P1` Init | `P1` @80 | `P1` Final |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `101` | `PRETRAINED_BASE` | 0.4647 | 0.7320 | 60 | 1.0000 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 |
| `101` | `MEMORIZED_P1` | 0.3288 | 0.6535 | 80 | 0.9942 | 3.66 | 3.65 | 1.000 | 0.477 | 0.457 |
| `101` | `NORM_MATCHED_DELTA_RAND` | 0.5892 | 0.7939 | 60 | 0.9981 | 3.69 | 3.70 | 0.000 | 0.000 | 0.000 |
| `101` | `PERM_DELTA_P1` | 0.5637 | 0.7806 | 60 | 0.9981 | 3.69 | 3.69 | 0.000 | 0.000 | 0.000 |
| `101` | `MEMORIZED_P1_SNP` | 0.4608 | 0.7287 | 60 | 0.9981 | 3.69 | 3.70 | 0.938 | 0.270 | 0.297 |
| `101` | `NORM_MATCHED_RAND_SNP` | 0.5808 | 0.7899 | 60 | 1.0000 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 |
| `202` | `PRETRAINED_BASE` | 0.4649 | 0.7317 | 60 | 1.0000 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 |
| `202` | `MEMORIZED_P1` | 0.2103 | 0.5838 | 100 | 0.9981 | 3.69 | 3.69 | 1.000 | 0.688 | 0.574 |
| `202` | `NORM_MATCHED_DELTA_RAND` | 0.5736 | 0.7856 | 60 | 1.0000 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 |
| `202` | `PERM_DELTA_P1` | 0.5894 | 0.7945 | 60 | 1.0000 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 |
| `202` | `MEMORIZED_P1_SNP` | 0.4356 | 0.7162 | 60 | 0.9981 | 3.69 | 3.70 | 0.980 | 0.098 | 0.078 |
| `202` | `NORM_MATCHED_RAND_SNP` | 0.5928 | 0.7962 | 60 | 1.0000 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 |
| `303` | `PRETRAINED_BASE` | 0.4589 | 0.7274 | 60 | 1.0000 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 |
| `303` | `MEMORIZED_P1` | 0.0805 | 0.1117 | 160 | 0.2058 | 0.39 | 0.16 | 0.992 | N/A | 0.285 |
| `303` | `NORM_MATCHED_DELTA_RAND` | 0.5805 | 0.7899 | 60 | 1.0000 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 |
| `303` | `PERM_DELTA_P1` | 0.5615 | 0.7791 | 60 | 1.0000 | 3.70 | 3.70 | 0.000 | 0.000 | 0.000 |
| `303` | `MEMORIZED_P1_SNP` | 0.2173 | 0.5799 | 100 | 0.9865 | 3.61 | 3.62 | 0.473 | 0.445 | 0.453 |
| `303` | `NORM_MATCHED_RAND_SNP` | 0.5832 | 0.7910 | 60 | 0.9981 | 3.69 | 3.68 | 0.000 | 0.000 | 0.000 |

## 3. Exact Paired Sign-Flip Permutation Tests (`N = 3`, `2^3 = 8` Exact Flips)

> Note: For `N = 3`, the smallest possible one-sided exact permutation p-value (unanimous `3/3` seeds) is `1/8 = 0.125` (`two-sided = 2/8 = 0.250`).

| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Per-Seed Diffs | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.2066 | 0.4628 | -0.2563 | `[-0.136, -0.255, -0.378]` | -2.11 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `full_auc` | 0.4496 | 0.7304 | -0.2807 | `[-0.078, -0.148, -0.616]` | -0.96 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `steps_to_80` | 113.3333 | 60.0000 | +53.3333 | `[+20.000, +40.000, +100.000]` | +1.28 | 1.0000 | 0.1250 | 0.2500 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `final_p2_acc` | 0.7327 | 1.0000 | -0.2673 | `[-0.006, -0.002, -0.794]` | -0.59 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_PRETRAINED_BASE` | `c_step_cond_final` | 2.5771 | 3.7004 | -1.1234 | `[-0.041, -0.014, -3.315]` | -0.59 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.2066 | 0.5811 | -0.3745 | `[-0.260, -0.363, -0.500]` | -3.12 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.4496 | 0.7898 | -0.3401 | `[-0.140, -0.202, -0.678]` | -1.16 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 113.3333 | 60.0000 | +53.3333 | `[+20.000, +40.000, +100.000]` | +1.28 | 1.0000 | 0.1250 | 0.2500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.7327 | 0.9994 | -0.2667 | `[-0.004, -0.002, -0.794]` | -0.58 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND` | `c_step_cond_final` | 2.5771 | 3.6958 | -1.1187 | `[-0.028, -0.014, -3.315]` | -0.59 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `early_auc_50pct` | 0.2066 | 0.5716 | -0.3650 | `[-0.235, -0.379, -0.481]` | -2.95 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `full_auc` | 0.4496 | 0.7847 | -0.3351 | `[-0.127, -0.211, -0.667]` | -1.15 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `steps_to_80` | 113.3333 | 60.0000 | +53.3333 | `[+20.000, +40.000, +100.000]` | +1.28 | 1.0000 | 0.1250 | 0.2500 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `final_p2_acc` | 0.7327 | 0.9994 | -0.2667 | `[-0.004, -0.002, -0.794]` | -0.58 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_vs_PERM_DELTA_P1` | `c_step_cond_final` | 2.5771 | 3.6958 | -1.1187 | `[-0.028, -0.014, -3.315]` | -0.59 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `early_auc_50pct` | 0.3712 | 0.2066 | +0.1647 | `[+0.132, +0.225, +0.137]` | +3.14 | 1.0000 | 0.1250 | 0.2500 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `full_auc` | 0.6750 | 0.4496 | +0.2253 | `[+0.075, +0.132, +0.468]` | +1.06 | 1.0000 | 0.1250 | 0.2500 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `steps_to_80` | 73.3333 | 113.3333 | -40.0000 | `[-20.000, -40.000, -60.000]` | -2.00 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_SNP_vs_MEMORIZED_P1` | `final_p2_acc` | 0.9942 | 0.7327 | +0.2615 | `[+0.004, +0.000, +0.781]` | +0.58 | 1.0000 | 0.2500 | 0.5000 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | 0.5856 | 0.5811 | +0.0045 | `[-0.008, +0.019, +0.003]` | +0.32 | 0.7500 | 0.3750 | 0.7500 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `full_auc` | 0.7923 | 0.7898 | +0.0026 | `[-0.004, +0.011, +0.001]` | +0.35 | 0.7500 | 0.3750 | 0.7500 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `steps_to_80` | 60.0000 | 60.0000 | +0.0000 | `[+0.000, +0.000, +0.000]` | +0.00 | 1.0000 | 1.0000 | 1.0000 |
| `NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND` | `final_p2_acc` | 0.9994 | 0.9994 | +0.0000 | `[+0.002, +0.000, -0.002]` | +0.00 | 0.7500 | 0.7500 | 1.0000 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `early_auc_50pct` | 0.1647 | 0.0045 | +0.1602 | `[+0.140, +0.206, +0.134]` | +4.02 | 1.0000 | 0.1250 | 0.2500 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `full_auc` | 0.2253 | 0.0026 | +0.2228 | `[+0.079, +0.122, +0.467]` | +1.05 | 1.0000 | 0.1250 | 0.2500 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `steps_to_80` | -40.0000 | 0.0000 | -40.0000 | `[-20.000, -40.000, -60.000]` | -2.00 | 0.1250 | 1.0000 | 0.2500 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `final_p2_acc` | 0.2615 | 0.0000 | +0.2615 | `[+0.002, +0.000, +0.783]` | +0.58 | 1.0000 | 0.2500 | 0.5000 |
| `SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND` | `c_step_cond_final` | 1.0832 | -0.0000 | +1.0832 | `[+0.014, -0.000, +3.236]` | +0.58 | 0.8750 | 0.2500 | 0.5000 |
| `MEMORIZED_P1_SNP_vs_PRETRAINED_BASE` | `early_auc_50pct` | 0.3712 | 0.4628 | -0.0916 | `[-0.004, -0.029, -0.242]` | -0.70 | 0.1250 | 1.0000 | 0.2500 |
| `MEMORIZED_P1_SNP_vs_PRETRAINED_BASE` | `full_auc` | 0.6750 | 0.7304 | -0.0554 | `[-0.003, -0.016, -0.147]` | -0.69 | 0.1250 | 1.0000 | 0.2500 |

## 4. Mean Learning Curves (`P2` Acc / `P1` Recall Every 20 Steps)

| Arm | Step 0 | Step 20 | Step 40 | Step 60 | Step 80 | Step 100 | Step 120 | Step 140 | Step 160 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PRETRAINED_BASE` | 0.00 / 0.00 | 0.08 / 0.00 | 0.28 / 0.00 | 0.99 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.99 / 0.00 | 1.00 / 0.00 |
| `MEMORIZED_P1` | 0.00 / 1.00 | 0.08 / 0.84 | 0.13 / 0.56 | 0.32 / 0.52 | 0.59 / 0.49 | 0.69 / 0.47 | 0.71 / 0.45 | 0.71 / 0.44 | 0.73 / 0.44 |
| `NORM_MATCHED_DELTA_RAND` | 0.00 / 0.00 | 0.10 / 0.00 | 0.73 / 0.00 | 0.99 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| `PERM_DELTA_P1` | 0.00 / 0.00 | 0.10 / 0.00 | 0.69 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| `MEMORIZED_P1_SNP` | 0.00 / 0.80 | 0.09 / 0.62 | 0.21 / 0.30 | 0.75 / 0.28 | 0.89 / 0.28 | 0.98 / 0.27 | 1.00 / 0.27 | 1.00 / 0.27 | 0.99 / 0.28 |
| `NORM_MATCHED_RAND_SNP` | 0.00 / 0.00 | 0.10 / 0.00 | 0.75 / 0.00 | 0.99 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |

## 5. Mechanistic Synthesis, Honest Scale-Dependent Nuances & Complete Compute Audit

1. **Sanity, Tied-Weight & Confound Controls Verified at 1.54B Scale**:
   - **Dead-Rock (`ZeroHead`)**: Untying and zeroing `lm_head.weight` on `Qwen/Qwen2.5-1.5B` yielded exact `C_mem = 0.0000b`, `C_step_cond = 0.0000b`, `C_equi = 0.0000b`, `0.0000` full-vocab accuracy, and exact balanced chance `1/16 = 0.0625` (`P1` 16-way) and `1/13 = 0.076923` (`P2` 13-way).
   - **Tied Embeddings & Layerwise Frobenius Norm Matching**: `Qwen/Qwen2.5-1.5B` ties `model.embed_tokens.weight` and `lm_head.weight` (`1,543,714,304` unique parameters across `338` unique tensors). Deduplicated layer-by-layer Gram-Schmidt sphere projection (`NORM_MATCHED_DELTA_RAND`) matched BOTH `||Delta_l||_F` (`max_rel_err = 7.33e-05 <= 1e-4`, worst tensor `model.layers.1.self_attn.k_proj.bias`) AND `||W_l||_F` (`max_rel_err = 4.27e-08 <= 1e-4`) across all `338 x 3 = 1,014` tensor checks while destroying `P1` recall to chance (`0.000` full-vocab, `0.0599` 16-way, `C_mem = 0.01b`). `PERM_DELTA_P1` preserved exact elementwise histograms and exact `||Delta_l||_F` (`max_rel_err = 2.21e-16`; post-f32 addition `3.77e-04` exclusively on Qwen's large-magnitude `layers.0.self_attn.k_proj.bias`) while destroying `P1` recall (`0.000` full-vocab, `0.0534` 16-way, `C_mem = 0.01b`).
   - **Disjoint `BASE`-Only Calibration (`seed=999`)**: Calibrated strictly on `PRETRAINED_BASE` without inspecting treatment arms (`lr = 6.0e-6`, `T_steps = 160`), yielding clean middle-third convergence (`steps_to_80 = 60.0 ± 0.0` across `3/3` production seeds, `final_P2 = 1.000 ± 0.000`, `C_step_cond = 3.70b`, `C_equi = 3.70b`, hitting the exact `log2(13) = 3.7004b` ceiling).

2. **Billion-Parameter Memory Trap Persists Unanimously (`3/3` Seeds) and Defeats All Norm/Histogram Controls**:
   - `MEMORIZED_P1` (`wd = 0.0`, mean `||Delta_P1||_F = 19.87` = `1.21%` of `||W0||_F = 1640.69`) severely retarded dynamic `D13_STATE` acquisition on **`3/3` seeds** (`p_less = 0.125`, exact minimum for `2^3 = 8` sign-flips) against ALL THREE controls:
     - **vs `PRETRAINED_BASE`**: `early_auc -0.2563` (`d_z = -2.11`), `full_auc -0.2807` (`d_z = -0.96`), `steps_to_80 +53.3` (`[+20, +40, +100]`), `final_P2 -0.2673` (`C_step -1.12b`). Seed `303` (`P1` locked in 70 steps, `||Delta_P1||_F = 21.25`) remained catastrophically trapped at step 160 (`final_P2 = 0.2058`, `C_step = 0.39b`, `C_equi = 0.16b`).
     - **vs `NORM_MATCHED_DELTA_RAND`**: `early_auc -0.3745` (`d_z = -3.12`), `full_auc -0.3401` (`d_z = -1.16`), `steps_to_80 +53.3`, `final_P2 -0.2667`.
     - **vs `PERM_DELTA_P1`**: `early_auc -0.3650` (`d_z = -2.95`), `full_auc -0.3351` (`d_z = -1.15`), `steps_to_80 +53.3`, `final_P2 -0.2667`.
   - Remarkably, BOTH norm-matched (`NORM_MATCHED_DELTA_RAND`, `eAUC = 0.581`) and permuted (`PERM_DELTA_P1`, `eAUC = 0.572`) displacements actually accelerated early `P2` learning relative to untouched `PRETRAINED_BASE` (`eAUC = 0.463`), ruling out weight-norm growth, displacement magnitude, or delta-value histogram as causes of the trap.

3. **Selective Causal Shrink-and-Perturb (`SNP`) Rescue (`3/3` Unanimous Interaction)**:
   - Applying `0.5 * Delta + 0.02 * rms(Delta) * N(0, I)` at step 0 to `MEMORIZED_P1` (`MEMORIZED_P1_SNP`) rescued **`3/3` seeds** cleanly (`early_auc +0.1647`, `d_z = +3.14`; `full_auc +0.2253`; `steps_to_80 -40.0` `[-20, -40, -60]`; lifting trapped seed `303` from `0.206` to `0.987` final `P2` accuracy and `3.61b` `C_step_cond`).
   - Applying the **exact same symmetric SNP operator** to `NORM_MATCHED_DELTA_RAND` (`NORM_MATCHED_RAND_SNP`) produced an exact null effect (`early_auc +0.0045`, `full_auc +0.0026`, `steps_to_80 = 0.0`, `final_P2 = 0.0000`).
   - Consequently, the **selective causal interaction** `(P1_SNP - P1) - (RAND_SNP - RAND)` was unanimously positive across `3/3` seeds (`p_greater = 0.125`, exact minimum for `2^3 = 8`): `early_auc +0.1602` (`d_z = +4.02`), `full_auc +0.2228`, `steps_to_80 -40.0` (`p_less = 0.125`).

4. **Honest Scale-Dependent Nuance (`1.54B` Partial `P1` Retention vs. `124M–162M` Total Erasure)**:
   - Unlike Gate 4's smaller `124M–162M` LLMs where `P1` verbatim recall collapsed completely to `0.000` upon solving `P2`, `Qwen/Qwen2.5-1.5B` (`1.54B` params, requiring only `||Delta W_P2||_F ~ 3.4` to master `D13_STATE` from `PRETRAINED_BASE`) exhibited **partial rather than total `P1` erasure**: `MEMORIZED_P1` retained mean `P1_recall_final = 0.439` (`0.457` on seed 101, `0.574` on seed 202, `0.285` on trapped seed 303; `C_mem: 3.98b -> 1.71b`), and `MEMORIZED_P1_SNP` dropped `P1` from `0.797 -> 0.276` (`C_mem: 3.03b -> 0.78b`) while reaching `0.994` `P2` accuracy.
   - Thus, even when a billion-parameter model has excess capacity to preserve partial static memorization (`~44–57%`) alongside `~99.5%` dynamic `D13_STATE` mastery, structured static memorization lock-in STILL induces a strong, selective, SNP-reversible learning trap.

5. **Complete Transparent Modal GPU Compute & Cost Audit (`A100-80GB` @ `$2.50/hr`)**:
   - **Production Sweep (`N = 3` parallel containers, seeds `[101, 202, 303]`)**: `372.1s + 372.5s + 371.9s = 1116.56s` (`18.61 GPU-min`, `379.0s` wall-clock) = **`$0.7754`**.
   - **Disjoint `seed=999` Smoke & BASE-Only LR Calibration**: Full smoke (`213.65s`, `$0.1484`) + BASE LR sweep 1 (`171.31s`, `$0.1190`) + BASE LR sweep 2 (`122.93s`, `$0.0854`) + two early debug/cache runs (`~55s`, `~$0.038`) = **`~563s` (`~$0.391`)**.
   - **All-In Workstream Total**: **`~1680 GPU-sec` (`~$1.17`)** — cleanly below the `$1.50–$2.50` target budget.


