# Project Cartography — Gate 4 Workstream `G4-4` Summary (Division IV: Frontier Neural & AI Substrates)

- **Timestamp (UTC)**: `2026-12-05T20:12:49Z`
- **GPU**: `NVIDIA L4` (Modal `L4`, `timeout=900`, `retries=0`)
- **Exact Modal GPU Wall-Clock**: Part A = `760.27s`, Part B = `1247.93s`, Total = `2008.20s` (estimated cost **`$0.4463`** at `$0.80/hr`)

## 0. Mandatory Dead-Rock (`0.000b`) & Positive Identity Controls

| Part | Control | Kind | `C_mem` (b) | `C_step_cond` (b) | `I(D;Z\|Y)` (b) | `C_equi` (b) | Status |
|---|---|---|---:|---:|---:|---:|---|
| `PART_A_TRANSFORMER` | `LOOPED_NARROW_DeadRock_W0` | `dead_rock` | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| `PART_A_TRANSFORMER` | `Transformer_Identity_PassThrough` | `identity` | 3.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| `PART_A_TRANSFORMER` | `LOOPED_WIDE_DeadRock_W0` | `dead_rock` | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| `PART_A_TRANSFORMER` | `UNSHARED_6LAYER_DeadRock_W0` | `dead_rock` | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| `PART_B_2D_NCA` | `NCA_16CH_DeadRock_W0` | `dead_rock` | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| `PART_B_2D_NCA` | `NCA_4CH_NO_HIDDEN_DeadRock_W0` | `dead_rock` | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |

## 1. Part A — Real PyTorch Multi-Head Transformers (`LAW-2` + Eigen Corollary 1.1, `N = 5` Paired Seeds)

- **Global `same_schedule` Simplex Check**: `max(C_mem + C_step_cond) = 3.0000b` <= `3.0824b` -> **`True`**
- **Unique Parameter Ratio (`UNSHARED_6LAYER / LOOPED_WIDE`)**: **`5.86x`**

| Architecture | `d_model` (`d_Z`) | Unique Params | `K_4bit` (b) | `K_LZ` (b) | Dual `C_mem` | Dual `C_step_cond` | Dual Sum | Same Max Sum | Float Whole/Slot Acc | 4-Bit Whole/Slot Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LOOPED_NARROW` | 16 (13) | 2,579 | 10,316 | 11,267.2 | 3.000 | 2.745 | 5.745 ± 0.307 | 3.000 | 0.632 / 0.950 | 0.000 / 0.419 |
| `LOOPED_WIDE` | 96 (93) | 76,899 | 307,596 | 320,086.4 | 3.000 | 2.974 | 5.974 ± 0.038 | 3.000 | 1.000 / 1.000 | 0.999 / 1.000 |
| `UNSHARED_6LAYER` | 96 (93) | 450,819 | 1,803,276 | 1,860,430.4 | 3.000 | 3.000 | 6.000 ± 0.000 | 3.000 | 1.000 / 1.000 | 1.000 / 1.000 |

### 1.1. 4-Bit Quantization + `G = 5` Noisy Copy Generations (`20` Copies/Seed x `N = 5` Seeds)

| `mu` | `LOOPED_NARROW` Whole / Slot | `LOOPED_WIDE` Whole / Slot | `UNSHARED_6LAYER` Whole / Slot | Diff Whole (`LW - UN`, `p_gt` / `p_lt`) | Diff Slot (`LW - UN`, `p_gt` / `p_lt`) |
|---:|---:|---:|---:|---:|---:|
| `0.000` | 0.0000 / 0.4186 | 0.9992 / 0.9999 | 1.0000 / 1.0000 | -0.0008 (intact) | -0.0001 (intact) |
| `0.001` | 0.0000 / 0.2174 | 0.2822 / 0.8500 | 0.7789 / 0.9761 | -0.4967 (`1.0000` / `0.0312`) | -0.1261 (`1.0000` / `0.0312`) |
| `0.002` | 0.0000 / 0.1755 | 0.0489 / 0.6602 | 0.3595 / 0.8990 | -0.3106 (`1.0000` / `0.0312`) | -0.2388 (`1.0000` / `0.0312`) |
| `0.005` | 0.0000 / 0.1312 | 0.0000 / 0.3607 | 0.0191 / 0.6188 | -0.0191 (`1.0000` / `0.0312`) | -0.2581 (`1.0000` / `0.0312`) |
| `0.010` | 0.0000 / 0.1263 | 0.0000 / 0.2092 | 0.0000 / 0.3506 | +0.0000 (`1.0000` / `1.0000`) | -0.1413 (`1.0000` / `0.0312`) |
| `0.020` | 0.0000 / 0.1203 | 0.0000 / 0.1401 | 0.0000 / 0.1557 | +0.0000 (`1.0000` / `1.0000`) | -0.0156 (`0.8750` / `0.1562`) |
| `0.040` | 0.0000 / 0.1278 | 0.0000 / 0.1230 | 0.0000 / 0.1232 | +0.0000 (`1.0000` / `1.0000`) | -0.0002 (`0.5312` / `0.5000`) |

### 1.2. Eigen Corollary 1.1 Paired Summary (`LOOPED_WIDE` vs `UNSHARED_6LAYER`, Exact `2^5 = 32` Flips)

- **Fraction of nonzero `mu` where `LOOPED_WIDE > UNSHARED_6LAYER`**: `whole_seq_acc` = **`0.0%`** (`0/6`), `worst_slot_acc` = **`0.0%`** (`0/6`), `mean_slot_acc` = **`0.0%`** (`0/6`)
- **Mean across nonzero `mu` (`whole_seq_acc`)**: `LW = 0.0552` vs `UN = 0.1929`, diff = `-0.1377` (`p_greater = 1.00000`, `p_less = 0.03125`, `p_two_sided = 0.06250`)
- **Mean across nonzero `mu` (`worst_slot_acc`)**: `LW = 0.3535` vs `UN = 0.4893`, diff = `-0.1359` (`p_greater = 1.00000`, `p_less = 0.03125`, `p_two_sided = 0.06250`)
- **Mean across nonzero `mu` (`mean_slot_acc`)**: `LW = 0.3905` vs `UN = 0.5206`, diff = `-0.1300` (`p_greater = 1.00000`, `p_less = 0.03125`, `p_two_sided = 0.06250`)
- **Critical Error Threshold `mu_c` (50% retention)**: `whole_seq` `LW = 0.00072` vs `UN = 0.00172` (`diff = -0.00100`, `p_gt = 1.00000`, `p_lt = 0.03125`); `mean_slot` `LW = 0.00352` vs `UN = 0.00717` (`diff = -0.00364`, `p_gt = 1.00000`, `p_lt = 0.03125`)
- **Width Contrast (`LOOPED_WIDE` vs `LOOPED_NARROW`, intact)**: `dual_C_sum` diff = `+0.2294b` (`p_gt = 0.21875`), `whole_seq_acc` diff = `+0.3680` (`p_gt = 0.25000`); 4-bit PTQ intact `whole_seq_acc`: `LOOPED_WIDE = 0.9992` vs `LOOPED_NARROW = 0.0000`

> **Empirical Mechanism Note (Part A)**: At `K_4bit = 307,596b` (`LOOPED_WIDE`) vs `1,803,276b` (`UNSHARED_6LAYER`), even `mu = 0.001` over `G = 5` generations (`mu_eff = 0.005`) flips `~1,540` vs `~9,020` bits simultaneously, placing BOTH models deep in the dense Law-of-Large-Numbers matrix-perturbation regime (`mu * K >> 100`) rather than Eigen's sparse single-mutation regime (`mu * K ~ O(1)`). Under dense bit-flip noise, temporal weight-tying (`LOOPED_WIDE`) coherently amplifies the exact same corrupted weight block `6x` along depth (`O(T * dW)`), whereas 6 unshared blocks (`UNSHARED_6LAYER`) experience incoherent independent zero-mean perturbations (`O(sqrt(T) * dW)`), yielding `UNSHARED_6LAYER > LOOPED_WIDE` on `5/5` seeds (`p_less = 0.03125`) across BOTH `whole_seq_acc` and `mean_slot_acc`. Meanwhile, within both architectures, whole-sequence exact viability collapses `4.2x-4.9x` earlier than per-slot accuracy (`mu_c` ratio).

## 2. Part B — Real 2D 16-Channel Mordvintsev Growing NCA (`40 x 40` RGBA, `N = 5` Paired Seeds)

- **Target**: `40x40` RGBA (456 foreground pixels, `28.5%`): Asymmetric multi-color morphogenetic gecko/salamander RGBA emblem (head+eye, dorsal crimson core, emerald body, sapphire shell, 4 amber limbs, violet-magenta curved tail)

| Architecture | Channels (`dim_Z`) | Params | Intact MSE | Intact PSNR (dB) | Intact IoU | 10x10 Hole PSNR (dB) | 10x10 Hole IoU | `I_adj(D; Z \| Y_dist)` (b) | `C_step_cond` (b) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NCA_16CH` | 16 (`12`) | 8,320 | 0.00706 | 21.94 ± 1.96 | 0.8484 | 23.69 ± 1.48 | 0.9220 | **1.882** ± 0.326 | 1.882 |
| `NCA_4CH_NO_HIDDEN` | 4 (`0`) | 2,176 | 0.07848 | 11.11 ± 0.74 | 0.5368 | 9.93 ± 1.54 | 0.4186 | **0.000** ± 0.000 | 0.000 |

### 2.1. Paired Permutation Tests (`NCA_16CH` vs `NCA_4CH_NO_HIDDEN`, Exact `2^5 = 32` Flips)

| Metric | `NCA_16CH` | `NCA_4CH_NO_HIDDEN` | Diff (`16CH - 4CH`) | `p_greater` | `p_less` | `p_two_sided` |
|---|---:|---:|---:|---:|---:|---:|
| `ashby_C_step_cond` | 1.88206 | 0.00000 | +1.88206 | 0.03125 | 1.00000 | 0.06250 |
| `ashby_I_D_Z_given_Ydist` | 1.88206 | 0.00000 | +1.88206 | 0.03125 | 1.00000 | 0.06250 |
| `hole10_patch_mse` | 0.02415 | 0.09961 | -0.07546 | 1.00000 | 0.03125 | 0.06250 |
| `hole10_regen_fg_iou` | 0.92202 | 0.41857 | +0.50345 | 0.03125 | 1.00000 | 0.06250 |
| `hole10_regen_psnr` | 23.68518 | 9.93290 | +13.75228 | 0.03125 | 1.00000 | 0.06250 |
| `intact_fg_iou` | 0.84842 | 0.53683 | +0.31159 | 0.03125 | 1.00000 | 0.06250 |
| `intact_psnr` | 21.94386 | 11.11352 | +10.83034 | 0.03125 | 1.00000 | 0.06250 |
| `sustained_patch_mse` | 0.00037 | 0.00819 | -0.00782 | 1.00000 | 0.03125 | 0.06250 |

- **Strict Zero-Hidden Check**: `NCA_4CH_NO_HIDDEN` (`dim_Z = 0`) has `I_adj(D; Z | Y_dist) == 0.000b` on 5/5 seeds -> **`True`**

## 3. Size-Matched Untrained Random-Weight Null Controls (`N = 3` Seeds/Arch)

| Part | Architecture | Key Null Metrics |
|---|---|---|
| `PART_A` | `LOOPED_NARROW` | `C_mem=0.0485b`, `C_step_cond=0.0023b`, `slot_acc=0.1256`, `whole_seq_acc=0.0000` |
| `PART_A` | `LOOPED_WIDE` | `C_mem=0.1174b`, `C_step_cond=0.0042b`, `slot_acc=0.1342`, `whole_seq_acc=0.0000` |
| `PART_A` | `UNSHARED_6LAYER` | `C_mem=0.4918b`, `C_step_cond=0.0021b`, `slot_acc=0.1225`, `whole_seq_acc=0.0000` |
| `PART_B` | `NCA_16CH` | `intact_PSNR=9.15dB`, `regen_IoU=0.0073`, `C_step_cond=0.3582b`, `I(D;Z\|Y)=1.4134b` |
| `PART_B` | `NCA_4CH_NO_HIDDEN` | `intact_PSNR=9.24dB`, `regen_IoU=0.1462`, `C_step_cond=0.0000b`, `I(D;Z\|Y)=0.0000b` |

