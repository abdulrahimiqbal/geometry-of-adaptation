# Project Cartography — Gate 3 Division IV (Frontier Neural & AI Substrates) Summary

- **Master Seed**: `20261203`
- **Runtime**: `255.42s` on `8` CPUs (Python `3.14.5`, pure stdlib + `info_metrics.py`, real analytical BPTT/backprop + Adam/AdamW)
- **Dead-Rock & Identity Controls**: `4` total controls — **ALL PASSED** (`all_passed = True`)

## 0. Mandatory Dead-Rock (`0.000`-bit) & Positive Control Audit

| Experiment | Control | Kind | `C_mem` (b) | `C_step_cond` (b) | `I(D;Z\|Y)` (b) | `C_equi` (b) | Status |
|---|---|---|---:|---:|---:|---:|---|
| G3_B1 | G3_B1_EXP_N1_dimZ4_DeadRock_W0 | dead_rock | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| G3_B1 | G3_B1_Identity_PassThrough | identity | 3.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| G3_B2 | G3_B2_Mod17_MLP_DeadRock_W0 | dead_rock | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| G3_C | G3_C_Elman_dimZ6_DeadRock_W0 | dead_rock | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |

## 1. `G3_B1` — Neural Control Fine-Tuning Memory Trap (`INIT_P0` vs. `INIT_P1` vs. `INIT_P1_WD`)

| Arm | Init `\|W\|` | Final `\|W\|` | Hit `>=1.5b` | Hit `>=2.0b` | Med/Mean Ep-to-`1.5b` | Ep 40 | Ep 80 | Ep 120 | Final `C_step_cond` | Max Same Sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `INIT_P0` | 0.13 | 2.56 | 15/15 (100.0%) | 15/15 (100.0%) | 30 / 32.0 | 2.523 | 2.955 | 2.945 | 2.987 | 3.000 |
| `INIT_P1` | 5.80 | 5.98 | 12/15 (80.0%) | 9/15 (60.0%) | 160 / 158.0 | 0.498 | 1.048 | 1.271 | 2.014 | 3.000 |
| `INIT_P1_WD` | 5.80 | 2.63 | 15/15 (100.0%) | 14/15 (93.3%) | 110 / 96.0 | 0.456 | 1.492 | 2.267 | 2.860 | 3.000 |

### `G3_B1` Paired Permutation Tests (`10,000` sign-flips, `N = 15`) & Memory-Erasure Prerequisite

- **`INIT_P0` vs `INIT_P1`**: epochs-to-`1.5b` diff = `-126.0` (`p_less = 0.00010`), ep40 diff = `+2.025b` (`p_greater = 0.00010`), ep80 diff = `+1.906b` (`p_greater = 0.00010`), final diff = `+0.973b` (`p_greater = 0.00020`).
- **`INIT_P1_WD` vs `INIT_P1` (Causal Weight-Decay Melt)**: epochs-to-`1.5b` diff = `-62.0` (`p_less = 0.00010`), ep120 diff = `+0.996b` (`p_greater = 0.00010`), final diff = `+0.846b` (`p_greater = 0.00010`), final `||W||` diff = `-3.344` (`p_less = 0.00010`).
- **Memory-Erasure Prerequisite**: `25/27` (`92.6%`) of `INIT_P1` + `INIT_P1_WD` trajectories reaching `C_step_cond >= 1.5b` collapsed `C_mem` by `>= 50%` before/at crossing (mean initial `C_mem = 2.716b` -> at crossing `0.600b`, mean collapse `75.1%`). Global same-schedule `max(C_mem + C_step_cond) = 3.000b <= 3.15b` (`True`).

## 2. `G3_B2` — Real Modular-Addition Grokking (`(a + b) mod 17`, `WD_0` vs. `WD_POS`)

| Arm | Seeds | Grokked `>=0.85` | Strict Order `tr95<pk<te85` | Mean `ep_tr95` | Mean `ep_pk` | Mean `ep_te85` | Norm `min/peak` | Final Test Acc | `Shift Equiv` | `DFT Top1` | `P2 Score` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `WD_0` | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 29.2 | 1191.7 | -1.0 | 1.000 | 0.054 | 0.292 | 0.393 | 0.343 |
| `WD_POS` | 6 | 6/6 (100.0%) | 6/6 (100.0%) | 29.2 | 108.3 | 495.8 | 0.878 | 0.999 | 0.999 | 0.960 | 0.979 |

- **Exact Paired Permutation (`2^6 = 64` exact flips, `WD_POS` vs `WD_0`)**: `final_test_acc` diff = `+0.945` (`p_greater = 0.01562`), `P2_fourier_equivariance_score` diff = `+0.637` (`p_greater = 0.01562`), `norm_contraction_ratio` diff = `-0.122` (`p_less = 0.01562`).
- **Companion `ReLU` Verification (`34 -> 48 ReLU -> 17`, MSE + decoupled AdamW, `N = 3` paired seeds)**: `WD_0` final `test_acc = 0.039` (`P2 = 0.324`) vs `WD_POS (3.5)` final `test_acc = 0.963` (`3/3` grokked `>=0.85`, `shift_equiv = 0.964`, `DFT_top1 = 0.881`, `P2 = 0.923`). (Note: on small `P=17` at `50%` train, `ReLU+CE` sits below `alpha_c(17)`, while `ReLU+MSE+AdamW` groks without early norm overshoot; canonical Gromov `phi(z)=z^2` exhibits the full 3-stage `tr95 < norm_peak < contraction < te85` transition.)

## 3. `G3_C` — Zero-Supervision Conditional Ashby `I(D; Z_j | Y_dist)` Surgical Neuron Ablation (`N = 20`)

- **Intact Joint Performance (`ZERO` supervision on `Z`)**: `20/20` (`100.0%`) passed `C_mem >= 2.0b & C_step_cond >= 2.0b & sum >= 4.5b` (mean `C_mem = 2.936b`, `C_step_cond = 2.970b`, sum = `5.906b`).

| Ablation Condition (2 of 6 `Z` neurons clamped to `z_rest`) | Mean `delta_C_step` (b) | Std | Mean `delta_C_mem` (b) | Std |
|---|---:|---:|---:|---:|
| ABL_TOP2_ASHBY (Top-2 by `s_j`) | +1.681 | 0.492 | +1.005 | 0.547 |
| ABL_BOT2_ASHBY (Bottom-2 by `s_j`) | +0.728 | 0.716 | +0.511 | 0.610 |
| ABL_RAND2_CTRL (Exact mean of all 15 pairs) | +1.362 | 0.141 | +1.005 | 0.292 |
| ABL_TOP2_MEM (Reverse: Top-2 by `m_j`) | +1.800 | 0.398 | +1.036 | 0.454 |

### `G3_C` Paired Permutation Tests (`10,000` sign-flips, `N = 20`) & Double Dissociation

- **`delta_C_step`: `TOP2_ASHBY` vs `BOT2_ASHBY`**: diff = `+0.953b` (`p_greater = 0.00060`, `p_two_sided = 0.00070`).
- **`delta_C_step`: `TOP2_ASHBY` vs `RAND2_CTRL`**: diff = `+0.319b` (`p_greater = 0.00370`, `p_two_sided = 0.00700`).
- **Selectivity (`ABL_TOP2_ASHBY`: `delta_C_step` vs `delta_C_mem`)**: diff = `+0.676b`, aggregate ratio = `1.67x` (median per-net ratio = `1.63x`), `p_greater = 0.00160`.
- **Reverse Ablation (`ABL_TOP2_MEM` vs `BOT2_ASHBY` on `delta_C_mem`)**: diff = `+0.524b` (`p_greater = 0.00050`).
- **120-Neuron Score Correlation (`s_j` vs `m_j`)**: Pearson `r = +0.5010`, Spearman `rho = +0.5500` (mean `s_j = 0.974b`, mean `m_j = 0.501b`).
