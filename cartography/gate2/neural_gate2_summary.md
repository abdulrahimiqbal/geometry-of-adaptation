# Project Cartography — Gate 2 Division IV (Frontier Neural & AI Substrates) Summary

- **Master Seed**: `20261202`
- **Runtime**: `186.22s` on `8` CPUs (Python `3.14.5`, stdlib + `info_metrics.py`, real analytical BPTT + Adam)
- **Dead-Rock & Identity Controls**: `9` total controls — **ALL PASSED** (`all_passed = True`)

## 0. Mandatory Dead-Rock (0.000-bit) & Identity Pass-Through Audit

| Experiment | Control | Kind | `C_mem` (b) | `C_step_cond` (b) | `I(D;Z\|Y)` (b) | `C_equi` (b) | Status |
|---|---|---|---:|---:|---:|---:|---|
| EXP_N1 | N1_A_dimZ0_DeadRock_W0 | dead_rock | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| EXP_N1 | N1_B_dimZ4_DeadRock_W0 | dead_rock | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| EXP_N1 | N1_Identity_PassThrough | identity | 3.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| EXP_N2 | N2_A_Tiled1ch_DeadRock_W0 | dead_rock | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| EXP_N2 | N2_B_TiledCh2_DeadRock_W0 | dead_rock | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| EXP_N2 | N2_C_Unshared_DeadRock_W0 | dead_rock | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| EXP_N2 | N2_Identity_PassThrough | identity | 3.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| EXP_N3 | N3_4bit_DeadRock_W0 | dead_rock | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| EXP_N3 | N3_4bit_Identity_PassThrough | identity | 3.000 | 0.000 | 0.000 | 0.000 | **PASS** |

## 1. `EXP_N1` — Sharpened `LAW-1` (Shared-Port Capacity Simplex & Dual-Schedule State Tax)

| Architecture | Regime | Max `C_mem+C_step_cond` | Joint Mean Sum | Breach `>3.0824` | Max `C_step_cond` | Max `I(D;Z\|Y)` | Pareto `rho` |
|---|---|---:|---:|---:|---:|---:|---:|
| `N1_A_memoryless_dimZ0` | `same_schedule` | 3.000 | 1.384 | 0/45 (0.0%) | 0.000 | 0.000 | 0.000 |
| `N1_A_memoryless_dimZ0` | `dual_schedule` | 3.000 | 1.021 | 0/45 (0.0%) | 0.000 | 0.000 | 0.000 |
| `N1_B_rnn_hidden_sink_dimZ4` | `same_schedule` | 3.000 | 2.832 | 0/45 (0.0%) | 3.000 | 3.000 | -1.000 |
| `N1_B_rnn_hidden_sink_dimZ4` | `dual_schedule` | 6.000 | 5.455 | 39/45 (86.7%) | 3.000 | 3.000 | -0.056 |

### `EXP_N1` Pareto Sweep (`N1_B_rnn_hidden_sink_dimZ4`)

| `lambda` | Same `C_mem` | Same `C_step_cond` | Same Sum | Dual `C_mem` | Dual `C_step_cond` | Dual `I(D;Z\|Y)` | Dual Sum |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.000 | 3.000 | 3.000 | 2.494 | 3.000 | 3.000 | 5.494 |
| 0.10 | 0.000 | 3.000 | 3.000 | 2.567 | 3.000 | 3.000 | 5.567 |
| 0.25 | 0.000 | 3.000 | 3.000 | 2.758 | 3.000 | 3.000 | 5.758 |
| 0.30 | 0.000 | 3.000 | 3.000 | 2.971 | 3.000 | 3.000 | 5.971 |
| 0.50 | 0.713 | 1.114 | 1.827 | 2.959 | 2.974 | 2.977 | 5.932 |
| 0.70 | 3.000 | 0.000 | 3.000 | 2.864 | 2.961 | 2.961 | 5.825 |
| 0.75 | 3.000 | 0.000 | 3.000 | 2.892 | 2.916 | 2.941 | 5.808 |
| 0.90 | 3.000 | 0.000 | 3.000 | 3.000 | 0.326 | 0.956 | 3.326 |
| 1.00 | 3.000 | 0.000 | 3.000 | 2.400 | 0.000 | 0.634 | 2.400 |

## 2. `EXP_N2` — Sharpened `LAW-2` (Full-Symmetry Tiled NCA vs. Hidden Channels vs. Unshared MLP + Eigen Ceiling)

| Architecture | Params | `K_4bit` (b) | `K_LZ` (b) | Mean `C_mem` | Mean `C_step_cond` | Max Sum | Coex `>=0.5` | Coex `>=1.0` | Eigen `mu_c` (full-ring) | Eigen `mu_c` (mean-win) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `N2_A_tiled_1ch_nca` | 31 | 124 | 217.6 | 2.138 | 0.000 | 2.390 | 0.0% | 0.0% | 0.0067 | 0.0067 |
| `N2_B_tiled_ch1_nca` | 56 | 224 | 347.2 | 2.749 | 1.039 | 4.474 | 100.0% | 60.0% | 0.0064 | 0.0064 |
| `N2_B_tiled_ch2_nca` | 81 | 324 | 448.0 | 2.926 | 2.747 | 5.856 | 100.0% | 100.0% | 0.0016 | 0.0016 |
| `N2_B_tiled_ch4_nca` | 131 | 524 | 609.6 | 3.000 | 2.348 | 5.967 | 100.0% | 100.0% | 0.0017 | 0.0017 |
| `N2_C_unshared_per_site_mlp` | 496 | 1984 | 1366.4 | 2.277 | 0.294 | 2.765 | 20.0% | 0.0% | 0.0027 | 0.0047 |

### `EXP_N2` Eigen 5-Generation Noisy Copy Retention (`full-ring min-window % / mean-window %` across bit-flip rate `mu`)

| Architecture | `K_4bit` | `mu=0.0` | `mu=0.002` | `mu=0.005` | `mu=0.01` | `mu=0.02` | `mu=0.04` | `mu=0.06` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `N2_A_tiled_1ch_nca` | 124b | 100.0%/100.0% (1.78b) | 80.9%/80.9% (1.44b) | 61.5%/61.5% (1.09b) | 28.4%/28.4% (0.49b) | 13.4%/13.4% (0.23b) | 11.2%/11.2% (0.20b) | 8.8%/8.8% (0.16b) |
| `N2_B_tiled_ch1_nca` | 224b | 100.0%/100.0% (1.29b) | 75.1%/75.1% (0.97b) | 60.0%/60.0% (0.67b) | 23.2%/23.2% (0.28b) | 21.3%/21.3% (0.15b) | 19.8%/19.8% (0.07b) | 7.8%/7.8% (0.07b) |
| `N2_B_tiled_ch2_nca` | 324b | 100.0%/100.0% (3.68b) | 37.2%/37.2% (1.35b) | 20.2%/20.2% (0.67b) | 13.5%/13.5% (0.41b) | 6.7%/6.7% (0.20b) | 4.2%/4.2% (0.14b) | 2.9%/2.9% (0.08b) |
| `N2_B_tiled_ch4_nca` | 524b | 100.0%/100.0% (3.06b) | 42.4%/42.4% (1.25b) | 16.0%/16.0% (0.47b) | 4.4%/4.4% (0.13b) | 3.7%/3.7% (0.12b) | 2.2%/2.2% (0.06b) | 2.0%/2.0% (0.05b) |
| `N2_C_unshared_per_site_mlp` | 1984b | 100.0%/100.0% (0.70b) | 56.5%/73.3% (0.37b) | 27.8%/47.6% (0.12b) | 5.1%/31.1% (0.04b) | 7.9%/22.9% (0.07b) | 6.4%/23.0% (0.05b) | 5.8%/20.9% (0.03b) |

## 3. `EXP_N3` — Sharpened `LAW-3` (1-Edit 4-bit Quantized Neural Adjacency & BPTT Stepping-Stone Trajectories)

- **Primary (`V5_Pure_Quantile_60_85`) Base Phase Counts** (`N=256`, `2,048` 1-bit flip edges, `q60=0.300`, `q85=0.387`): `{'P0_TRIVIAL': 111, 'P1_FIXED_MEM': 18, 'P2_PERIODIC': 75, 'P3_COMPLEX': 32, 'P4_CHAOTIC': 20}`
- **Two-Feature Bifurcation Signs**:
  - `P3 <-> P4` active hub: `L[3][4]=+0.950`, `L[4][3]=+1.189` (mean `+1.070`, both positive = `True`)
  - `P1` frozen-active chasm: `L[1][3]=-1.350`, `L[3][1]=-1.972`, `L[1][4]=-0.271`, `L[4][1]=-1.567` (mean `-1.290`, all negative = `True`)

### Cross-Formalism Off-Diagonal Lift Correlation (`V5_Pure_Quantile_60_85` vs Gate 1 ECA / KBN / TM)

| Pair | Off-Diag `r` | Off-Diag `rho` | Perm `p` (5000) | Exact Mantel `p` (120) | Beyond-1D-Walk Partial `r` | Partial Perm `p` |
|---|---:|---:|---:|---:|---:|---:|
| `NEURAL vs ECA` | +0.4154 | +0.3308 | 0.03679 | 0.08333 | +0.1654 | 0.24835 |
| `NEURAL vs KBN` | +0.7917 | +0.7113 | 0.00020 | 0.00833 | +0.7018 | 0.00080 |
| `NEURAL vs TM` | +0.7321 | +0.5850 | 0.00040 | 0.03333 | +0.5870 | 0.00520 |

### `N3_B` BPTT Gradient-Training Trajectories (`N=30`, QAT-STE 4-bit)

- **Convergence**: `15/30` reached `C_step_cond >= 0.5b`, `7/30` reached `>= 1.0b` (max `C_step_cond = 3.000b`, mean converged `1.337b`).
- **Start Phase Distribution (`V5`)**: `{'P0_TRIVIAL': 24, 'P1_FIXED_MEM': 1, 'P2_PERIODIC': 5, 'P3_COMPLEX': 0, 'P4_CHAOTIC': 0}`
- **End Phase Distribution (`V5`)**: `{'P0_TRIVIAL': 9, 'P1_FIXED_MEM': 1, 'P2_PERIODIC': 19, 'P3_COMPLEX': 1, 'P4_CHAOTIC': 0}` (converged only: `{'P0_TRIVIAL': 4, 'P1_FIXED_MEM': 1, 'P2_PERIODIC': 10, 'P3_COMPLEX': 0, 'P4_CHAOTIC': 0}`)
- **Stepping-Stone Audit from Frozen (`P0`/`P1`)**: `25` started frozen -> `25` entered active phases; direct frozen->P3 jumps = `4` (`16.0%`), P2 stepping-stone entry rate = `76.0%`, entered P3/P4 via P2 = `1/7`.
- **Converged 1-Bit-Flip Neighborhood**: mean same-phase fraction = `69.2%`, mean 1-bit neighbor `C_step_cond` = `0.705b`.
