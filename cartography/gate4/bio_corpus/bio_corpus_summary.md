# Project Cartography — Gate 4, Division III (`G4-1`): Real Open-Source Biological Regulatory Networks Summary

- **Data Source**: `sybila/biodivine-boolean-models` (`https://github.com/sybila/biodivine-boolean-models.git`)
- **Exact Git Commit SHA**: `314b2fed94689c38d3aaaf8101ed622b3501c7f7` (commit date `2026-05-29T17:56:14+02:00`)
- **Clean Real Published Models Analyzed**: `90` peer-reviewed `.bnet` networks (`N_tot in [5, 24]`, `N_reg >= 4`, zero unparameterized functions; exact `.bnet` SHA-256 hash recorded for all `90` models)
- **Master Seed**: `20261205` | **Runtime**: `273.52s` on `8` CPUs (Python `3.14.5`, stdlib + `info_metrics.py`)
- **Probe Standard**: Div VI Upgraded Conditional Ashby Sink Gating `C_step_cond = min(C_step_rej, I_adj(D; Z_reg | Y_dist))`, balanced uniform 64-trial backgrounds, port `Y` = top-3 highest-out-degree regulated internal genes (environmental inputs excluded from `Y` & `Z_reg`).

## 0. Mandatory Dead-Rock (`0.000`-bit), Identity & Spoof Audit

- Compiled flat step & exact branch-and-bound verification across 10 real bio models: `max_abs_error = 0.00e+00` (`VERIFIED`).

| Control | Kind | Phase | `C_mem` (b) | `C_step_cond` (b) | `I(D;Z\|Y)` (b) | `C_equi` (b) | Status |
|---|---|---|---:|---:|---:|---:|---|
| `BIO_DeadRock_All0_N8` | `dead_rock` | `P0_TRIVIAL` | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| `BIO_DeadRock_All1_N8` | `dead_rock` | `P0_TRIVIAL` | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| `BIO_DeadRock_All0_With4Inputs_N12` | `dead_rock` | `P0_TRIVIAL` | 0.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| `BIO_Identity_PassThrough_N8` | `positive_control_identity` | `P1_FIXED_MEM` | 3.000 | 0.000 | 0.000 | 0.000 | **PASS** |
| `BIO_Adversarial_Fanout_Spoof_N8` | `adversarial_spoof` | `P1_FIXED_MEM` | 1.000 | 0.000 | 0.000 | 1.000 | **PASS** |

## 1. Test 1 — Real Biological Phase Distribution & `LAW-1` Conditional Ashby Simplex (`m = 3.0b`)

### Phase Distribution: Real Evolved Biology vs. Exact Degree- & Bias-Matched Random Boolean Nulls

| Ensemble | `N` | `P0_TRIVIAL` | `P1_FIXED_MEM` | `P2_PERIODIC` | `P3_COMPLEX` | `P4_CHAOTIC` | `P0+P1+P2` | `P4_CHAOTIC` % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real Bio (Regulated-Core, Fixed Gate 1)** | 90 | 27 (30.0%) | 22 (24.4%) | 38 (42.2%) | 3 (3.3%) | 0 (0.0%) | **96.7%** | **0.0%** |
| Real Bio (`V5_Pure_Quantile_60_85`) | 90 | 27 (30.0%) | 22 (24.4%) | 24 (26.7%) | 10 (11.1%) | 7 (7.8%) | **81.1%** | **7.8%** |
| Real Bio (All-Nodes Self-Loop, Fixed) | 90 | 2 (2.2%) | 45 (50.0%) | 40 (44.4%) | 3 (3.3%) | 0 (0.0%) | **96.7%** | **0.0%** |
| Null A: Degree+Bias Random Wiring (Fixed) | 180 | 21 (11.7%) | 12 (6.7%) | 128 (71.1%) | 16 (8.9%) | 3 (1.7%) | **89.4%** | **1.7%** |
| Null B: Exact-Topo Bias-Matched (Fixed) | 90 | 18 (20.0%) | 6 (6.7%) | 57 (63.3%) | 6 (6.7%) | 3 (3.3%) | **90.0%** | **3.3%** |

- **Living Bio vs. Degree+Bias Matched Random Null (Fixed Gate 1)**: `P0+P1+P2` = `96.7%` vs `89.4%` (Fisher two-sided `p = 0.056786`); `P4_CHAOTIC` = `0.0%` vs `1.7%` (Fisher two-sided `p = 0.553071`); frozen ordered fraction `P0+P1` = **`54.4%`** vs **`18.3%`** (canalizing stabilization!).
- **`LAW-1` Conditional Ashby Simplex (`C_sum = C_mem + C_step_cond <= 3.0824b`)**: `max(C_sum) = 1.1248b`, `max(C_mem) = 1.1248b`, `max(C_step_cond) = 0.6814b`, **Violations `> 3.0824b` = `0 / 90` (`0.0%`)**.

### Top Real Biological Models by `C_step_cond` and `C_mem`

| Rank | Top `C_step_cond` Model | Phase | `C_step_cond` | `C_mem` | Top `C_mem` Model | Phase | `C_mem` | `C_step_cond` |
|---:|---|---|---:|---:|---|---|---:|---:|
| 1 | `ARABIDOPSIS-THALIANA-CELL-CY` | `P3_COMPLEX` | 0.681b | 0.014b | `MYELOID-PROGENITORS` | `P2_PERIODIC` | 1.125b | 0.000b |
| 2 | `MERGE-HEMATOPOIESIS-177-271` | `P2_PERIODIC` | 0.483b | 0.171b | `YEAST-HYPHAL-TRANSITION` | `P2_PERIODIC` | 0.894b | 0.091b |
| 3 | `HEMATOPOIESIS-AGING` | `P2_PERIODIC` | 0.459b | 0.000b | `TUMOUR-CELL-INVASION-AND-MIG` | `P2_PERIODIC` | 0.655b | 0.212b |
| 4 | `FISSION-YEAST-2008` | `P2_PERIODIC` | 0.454b | 0.050b | `LAMBDA-PHAGE-LYSOGENY` | `P3_COMPLEX` | 0.576b | 0.000b |
| 5 | `MULTILEVEL-CELL-CYCLE` | `P2_PERIODIC` | 0.444b | 0.000b | `CHICKEN-SEX-DETERMINATION-RE` | `P2_PERIODIC` | 0.548b | 0.021b |
| 6 | `ASYMMETRIC-CELL-DIVISION-A` | `P2_PERIODIC` | 0.337b | 0.513b | `CORTICAL-AREA-DEVELOPMENT` | `P1_FIXED_MEM` | 0.544b | 0.000b |
| 7 | `MIR-9-NEUROGENESIS` | `P3_COMPLEX` | 0.306b | 0.224b | `ASYMMETRIC-CELL-DIVISION-A` | `P2_PERIODIC` | 0.513b | 0.337b |
| 8 | `CONTROL-OF-PROLIFERATION` | `P2_PERIODIC` | 0.254b | 0.000b | `PAIR-RULE-MODULE` | `P2_PERIODIC` | 0.487b | 0.159b |

## 2. Test 2 — Real Biological 1-Edit Behavioral Adjacency (`LAW-3`)

- **Real Biological 1-Edit Graph (`V5_Pure_Quantile_60_85`, `q60=0.1125`, `q85=0.2250`)**: `90` models × `12` 1-bit truth-table mutations = **`1080` directed 1-edit edges**.
- **Real Bio 2-Feature Bifurcation Signs (`V5`)**: `P3 <-> P4` mean lift = **`+0.1246`** (`L[3][4]=-0.166`, `L[4][3]=+0.415`, both positive = `False`); `P1 <-> {P3, P4}` chasm mean lift = **`-2.0330`** (all negative = `True`); `P1 <-> {P2, P3, P4}` mean lift = **`-2.1580`** (`6/6` negative).
- **Degree+Bias Matched Random Null (`V5`, `2160` edges)**: `P3 <-> P4` mean lift = `-0.7542` (NEGATIVE — fails active hub!); `P1 <-> {P3, P4}` mean = `-2.2407`; `P1 <-> {P2, P3, P4}` mean = `-2.1909`.

### Cross-Formalism Off-Diagonal Lift Correlation (`BIO V5` Primary vs. Gate 1, Gate 2, & Matched Boolean Nulls)

| Comparison Pair | Off-Diag `r` | Off-Diag `rho` | Perm `p` (5k, >) | Exact Mantel `p` (120) | Beyond-1D-Walk Partial `r` | Partial Perm `p` |
|---|---:|---:|---:|---:|---:|---:|
| `BIO_V5_vs_ECA` | +0.2805 | +0.1744 | 0.10438 | 0.17500 | +0.0054 | 0.47990 |
| `BIO_V5_vs_KBN` | +0.6417 | +0.4617 | 0.00120 | 0.00833 | +0.5179 | 0.00680 |
| `BIO_V5_vs_TM` | +0.4782 | +0.2932 | 0.01620 | 0.06667 | +0.2651 | 0.11358 |
| `BIO_V5_vs_NEURAL_V5` | +0.6951 | +0.5774 | 0.00040 | 0.00833 | +0.5899 | 0.00380 |
| `BIO_V5_vs_NEURAL_FIXED` | +0.5865 | +0.5880 | 0.00360 | 0.01667 | +0.4577 | 0.02140 |
| `BIO_V5_vs_NULL_DEG_BIAS_V5` | +0.5264 | +0.3985 | 0.00800 | 0.00833 | +0.3227 | 0.08078 |
| `BIO_V5_vs_NULL_EXACT_TOPO_V5` | +0.4738 | +0.3880 | 0.01860 | 0.04167 | +0.1940 | 0.20856 |

### Degree+Bias Matched Random Boolean Null vs. Gate 1 & Gate 2 (Baseline Control)

| Comparison Pair | Off-Diag `r` | Off-Diag `rho` | Exact Mantel `p` (120) | Beyond-1D-Walk Partial `r` | Partial Perm `p` |
|---|---:|---:|---:|---:|---:|
| `NULL_DEG_BIAS_V5_vs_ECA` | +0.3177 | +0.3835 | 0.15833 | -0.0729 | 0.62028 |
| `NULL_DEG_BIAS_V5_vs_KBN` | +0.4607 | +0.4376 | 0.07500 | +0.1897 | 0.21536 |
| `NULL_DEG_BIAS_V5_vs_TM` | +0.2369 | +0.2797 | 0.19167 | -0.2339 | 0.82503 |
| `NULL_DEG_BIAS_V5_vs_NEURAL_V5` | +0.2833 | +0.2120 | 0.17500 | -0.0814 | 0.63627 |

## 3. Test 3 — Real Biological Local-Latch Memory Trap (`G3-A` on Real Evolved Circuits)

### A. Pure Raw Real Biological Models (0 Edits from Published `.bnet`, `B = 50`, Target `C_step_cond >= 0.75b`)

| Arm | Runs (`Unique`) | Mean Init `C_mem` | Hit Rate (`>=0.75b`) | 95% CI | Mean Steps (Censored) | Mean Final `C_step_cond` |
|---|---:|---:|---:|---|---:|---:|
| `RAW_P0_ALL` | 40 (26) | 0.000b | **4/40 (10.0%)** | [2.5%, 20.0%] | 47.80 | 0.265b |
| `RAW_P0_CYCLIC` | 40 (14) | 0.000b | **12/40 (30.0%)** | [17.5%, 45.0%] | 43.45 | 0.468b |
| `RAW_P1_MEM50` | 40 (4) | 0.698b | **14/40 (35.0%)** | [20.0%, 50.0%] | 44.35 | 0.620b |
| `RAW_P1_LOCAL_LOCKED` | 40 (3) | 0.744b | **15/40 (37.5%)** | [22.5%, 52.5%] | 41.48 | 0.681b |
| `RAW_P1_LOCAL_LOCKED_RESET` | 40 (3) | 0.744b | **13/40 (32.5%)** | [17.5%, 47.5%] | 43.40 | 0.545b |
| `RAW_P0_SAME_WIRING_PAIRED` | 40 (3) | 0.000b | **13/40 (32.5%)** | [17.5%, 47.5%] | 41.80 | 0.658b |
| `RAW_P1_MEM30_BROAD` | 40 (10) | 0.534b | **8/40 (20.0%)** | [7.5%, 32.5%] | 45.35 | 0.534b |

### B. Expanded 1-Edit Real-Bio Neighborhood (Unique Real-Bio-Derived Variants, `B = 50`, Target `>= 0.75b`)

| Arm | Runs (`Unique`) | Mean Init `C_mem` | Hit Rate (`>=0.75b`) | 95% CI | Mean Steps (Censored) | Mean Final `C_step_cond` |
|---|---:|---:|---:|---|---:|---:|
| `NBR_P0_CYCLIC` | 40 (25) | 0.001b | **9/40 (22.5%)** | [10.0%, 35.0%] | 46.10 | 0.482b |
| `NBR_P1_STRICT_FIXED` | 40 (9) | 0.806b | **4/40 (10.0%)** | [2.5%, 20.0%] | 47.25 | 0.378b |
| `NBR_P0_SAME_WIRING_SF` | 40 (9) | 0.000b | **4/40 (10.0%)** | [2.5%, 20.0%] | 47.20 | 0.351b |
| `NBR_P1_LOCAL_LOCKED` | 40 (17) | 0.913b | **9/40 (22.5%)** | [10.0%, 35.0%] | 46.17 | 0.521b |
| `NBR_P1_LOCAL_LOCKED_RESET` | 40 (17) | 0.913b | **12/40 (30.0%)** | [17.5%, 45.0%] | 44.92 | 0.587b |

### Key Test 3 Statistical Comparisons, Local BFS Shortest Distance & Pre-Hit `>= 50%` Memory Erasure (`init_C_mem <= 1.50b`)

| Comparison | Hit Diff (`A - B`) | Fisher `p` (2-sided) | Steps Diff (`A - B`) | Perm `p` (`A < B`) | Final `C_step` Diff |
|---|---:|---:|---:|---:|---:|
| RAW: `P0_ALL` vs `P1_LOCAL_LOCKED` | -27.5 pp | 0.00754 | +6.33 | 0.99640 | -0.416b |
| RAW: `P0_CYCLIC` vs `P1_LOCAL_LOCKED` | -7.5 pp | 0.63675 | +1.98 | 0.76885 | -0.213b |
| RAW: `P0_SAME_WIRING` vs `P1_LOCAL_LOCKED` | -5.0 pp | 0.81495 | +0.33 | 0.53049 | -0.023b |
| RAW: `P1_LOCKED_RESET` vs `P1_LOCAL_LOCKED` | -5.0 pp | 0.81495 | +1.93 | 0.75445 | -0.137b |
| NBR: `P0_CYCLIC` vs `P1_STRICT_FIXED` | +12.5 pp | 0.22468 | -1.15 | 0.31674 | +0.104b |
| NBR: `P0_SAME_WIRING_SF` vs `P1_STRICT_FIXED` | +0.0 pp | 1.00000 | -0.05 | 0.49310 | -0.026b |
| NBR: `P0_CYCLIC` vs `P1_LOCAL_LOCKED` | +0.0 pp | 1.00000 | -0.07 | 0.49890 | -0.039b |
| NBR: `P1_LOCKED_RESET` vs `P1_LOCAL_LOCKED` | +7.5 pp | 0.61199 | -1.25 | 0.29734 | +0.066b |

- **Local 1-Edit BFS Shortest Distance (`target >= 0.75b`, max depth 8)**: RAW `P0_CYCLIC` mean `d = 9.00` vs `P1_LOCAL_LOCKED` mean `d = 8.86` (`diff = -0.14`, MWU `p = 0.15351`); EXPANDED `NBR_P0` mean `d = 8.93` vs `NBR_P1_STRICT_FIXED` mean `d = 8.96` (`diff = +0.04`, MWU `p = 0.97967`).
- **Pre-Hit `>= 50%` Memory Erasure Strictly Within `init_C_mem <= 1.50b`**: RAW `P1_LOCAL_LOCKED`: **`14/15` (`93.3%`)** strictly before hit (`14/15` = `93.3%` at/before hit); EXPANDED `NBR_P1_STRICT_FIXED`: **`3/4` (`75.0%`)** strictly before hit (`3/4` = `75.0%` at/before hit); EXPANDED `NBR_P1_LOCAL_LOCKED`: **`8/8` (`100.0%`)** strictly before hit (`8/8` = `100.0%` at/before hit).
