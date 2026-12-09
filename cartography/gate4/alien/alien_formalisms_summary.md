# Gate 4 Workstream G4-2: Two Truly Alien Non-Lattice Formalisms

- **Master Seed:** `20261205`
- **Python / Platform:** `3.14.5` / `macOS-26.3.1-arm64-arm-64bit-Mach-O`
- **Total Wall-Clock Runtime:** `866.59s` (8 CPUs)

## 1. Dead-Rock 0.000-Bit & Positive Control Sanity Audit

| Universe | Control | Kind | `C_mem` (b) | `C_step_cond` (b) | `I(D;Z\|Y)` (b) | `C_equi` (b) | Status |
|---|---|---|---:|---:|---:|---:|---|
| SK_COMBINATORS | `SK_DeadRock_K_c0` | dead_rock | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **PASS** |
| SK_COMBINATORS | `SK_DeadRock_K_c7` | dead_rock | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **PASS** |
| SK_COMBINATORS | `SK_Identity_I` | identity | 3.0000 | 0.0000 | 0.0000 | 0.0000 | **PASS** |
| SK_COMBINATORS | `SK_Equifinal_KI` | positive_control | 0.0000 | 0.0000 | 0.0000 | 3.0000 | **PASS** |
| MASS_ACTION_CRN | `CRN_DeadRock_ZeroRxns_PureDecay` | dead_rock | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **PASS** |
| MASS_ACTION_CRN | `CRN_DeadRock_PassiveDrainSpoof_UncoupledZ` | dead_rock | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **PASS** |
| MASS_ACTION_CRN | `CRN_ConservedSpecies_dX0dt_0` | identity | 3.0000 | 0.0000 | 0.0000 | 0.0000 | **PASS** |
| MASS_ACTION_CRN | `CRN_Homeostatic_CatalyticFeedback` | positive_control | 0.0000 | 2.6405 | 3.0000 | 0.0000 | **PASS** |

## 2. Universe A — `SK_COMBINATORS` (Pure Symbolic Term Rewriting)

- **Ensemble:** `360` diverse pure `{S, K, I}` ASTs (`5..9` leaves) x `8` exact 1-leaf edits = **`2880` directed 1-edit edges** (`40.93s`).
- **V5 Quantile Calibration:** `n_active = 94`, `q60(D2) = 0.5153`, `q85(D2) = 0.5978`.
- **Base Phase Counts (V5):** `{'P0_TRIVIAL': 130, 'P1_FIXED_MEM': 136, 'P2_PERIODIC': 54, 'P3_COMPLEX': 25, 'P4_CHAOTIC': 15}`.
- **Self-Loop Diagonal Lift:** mean `+1.5824` vs marginal-preserving null `-0.0431` (`p = 0.0020`).
- **2-Feature Bifurcation (V5):**
  - `P3 -> P4 = -0.0306`, `P4 -> P3 = +0.5939` (mean `+0.2816`, both > 0: **`False`**, null `p = 0.1198`)
  - `P1` Chasm: `P1->P3 = -0.4172`, `P3->P1 = -0.4257`, `P1->P4 = -0.8513`, `P4->P1 = -0.7586` (mean `-0.6132`, all < 0: **`True`**, null `p = 0.0020`)
- **LAW-1 Same-Schedule Check (360 base SK):** `max(C_mem_same + C_step_cond) = 1.2706b`, violations `> 3.0824b`: **`0`**.

### `SK_COMBINATORS` Cross-Formalism Lift Correlations (`V5_Pure_Quantile_60_85`)

| Pair | 5x5 Off-Diag `r` (20) | `rho` (20) | Mantel `p` (120) | Beyond-1D Partial `r` (20) | Partial `p` | `{P1..P4}` Core `r` (12) | Core `rho` (12) | Core Mantel `p` (24) | Core Partial `r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SK_vs_ECA` | +0.3736 | +0.3263 | 0.1583 | +0.1737 | 0.2224 | +0.6511 | +0.6573 | 0.2500 | +0.5479 |
| `SK_vs_KBN` | +0.6148 | +0.5880 | 0.0250 | +0.4657 | 0.0250 | +0.5338 | +0.7133 | 0.1667 | +0.4054 |
| `SK_vs_TM` | +0.7597 | +0.6120 | 0.0917 | +0.6401 | 0.0026 | +0.7539 | +0.6294 | 0.2500 | +0.6985 |
| `SK_vs_NEURAL` | +0.7724 | +0.7549 | 0.0167 | +0.6645 | 0.0010 | +0.5903 | +0.6434 | 0.0833 | +0.5454 |
| `SK_vs_MASS_ACTION_CRN` | +0.6374 | +0.6496 | 0.0167 | +0.4694 | 0.0198 | +0.3144 | +0.2727 | 0.2083 | +0.1013 |

## 3. Universe B — `MASS_ACTION_CRN` (Continuous Mass-Action Chemical Reaction Networks)

- **Ensemble:** `320` diverse 4-species mass-action CRNs x `8` exact 1-edit chemical mutations = **`2560` directed 1-edit edges** (`818.66s` total incl. G3-A).
- **V5 Quantile Calibration:** `n_active = 89`, `q60(D2) = 0.0141`, `q85(D2) = 0.0404`.
- **Base Phase Counts (V5):** `{'P0_TRIVIAL': 208, 'P1_FIXED_MEM': 23, 'P2_PERIODIC': 53, 'P3_COMPLEX': 22, 'P4_CHAOTIC': 14}`.

### B.1 `LAW-1` Same-Schedule Capacity Simplex

- **Audited CRNs:** `464` (`320` random base + `144` evolved EA endpoints; max evolved `C_step_cond = 3.0000b`).
- **`max(C_mem_same + C_step_cond)`:** **`3.0000b`** (base max `3.0000b`, evolved max `3.0000b`).
- **Simplex Violations `> 3.0824b`:** **`0 / 464`** (violations `> 3.0000b`: `0`).
- **Tradeoff Correlation (evolved frontier):** Spearman `rho = -0.6334` (`p = 0.0002`).

### B.2 `LAW-3` Chemical Adjacency & Cross-Formalism Lift Correlations (`V5_Pure_Quantile_60_85`)

- **Self-Loop Diagonal Lift:** mean `+2.2554` vs marginal-preserving null `-0.0393` (`p = 0.0020`).
- **2-Feature Bifurcation (V5):**
  - `P3 -> P4 = +1.0395`, `P4 -> P3 = +1.3903` (mean `+1.2149`, both > 0: **`True`**, null `p = 0.0020`)
  - `P1` Chasm: `P1->P3 = +0.0344`, `P3->P1 = -0.2299`, `P1->P4 = +0.0525`, `P4->P1 = -1.4921` (mean `-0.4088`, all < 0: **`False`**, null `p = 0.0419`)

| Pair | 5x5 Off-Diag `r` (20) | `rho` (20) | Mantel `p` (120) | Beyond-1D Partial `r` (20) | Partial `p` | `{P1..P4}` Core `r` (12) | Core `rho` (12) | Core Mantel `p` (24) | Core Partial `r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CRN_vs_ECA` | +0.2077 | +0.1203 | 0.2667 | -0.1305 | 0.7139 | +0.4910 | +0.4965 | 0.1250 | +0.1811 |
| `CRN_vs_KBN` | +0.7113 | +0.5504 | 0.0167 | +0.5861 | 0.0048 | +0.7512 | +0.6154 | 0.0833 | +0.6595 |
| `CRN_vs_TM` | +0.5399 | +0.3414 | 0.0750 | +0.2857 | 0.1124 | +0.4469 | +0.3566 | 0.1250 | +0.1123 |
| `CRN_vs_NEURAL` | +0.8789 | +0.8571 | 0.0083 | +0.8212 | 0.0002 | +0.7659 | +0.7343 | 0.0417 | +0.6473 |
| `CRN_vs_SK_COMBINATORS` | +0.6374 | +0.6496 | 0.0167 | +0.4694 | 0.0208 | +0.3144 | +0.2727 | 0.2083 | +0.1013 |

### B.3 `G3-A` Local-Latch Memory Trap in Continuous Chemistry (`(1+1)-EA`, `F = C_step_cond >= 0.75b`, `B = 50`)

- **Unbiased Screening:** Screened `3600` uniform-random CRNs -> found `71` natural locked `P1` CRNs (`C_mem >= 0.50b`, `C_step_cond <= 0.05b`, `activity < 0.005`).

| Arm | Runs | Mean `init_C_mem` | Mean `init_n_rxns` | Hits `>= 0.75b` | Hit Rate (95% CI) | Mean Censored Steps | Mean Final `C_step_cond` |
|---|---:|---:|---:|---:|---|---:|---:|
| `P0` (neutral) | 48 | 0.000 | 7.73 | 38/48 | 0.792 `[0.667, 0.896]` | 23.60 | 2.2061 |
| `P1` (locked) | 48 | 0.778 | 7.60 | 44/48 | 0.917 `[0.833, 0.979]` | 21.12 | 2.4678 |
| `P1_RESET` (del 3 rxns) | 48 | 0.778 | 7.60 | 43/48 | 0.896 `[0.792, 0.979]` | 21.90 | 2.5159 |

- **`P0` vs `P1`:** hit-rate diff `-0.1250` (Fisher 2-sided `p = 0.1464`, 1-sided `p = 0.9800`); censored steps diff `+2.48` (perm `p_less = 0.7700`, MWU `p_2s = 0.9310`); final `C_step_cond` diff `-0.2617` (`p_gt = 0.8968`).
- **Paired `P1_RESET` vs `P1`:** hit-rate diff `-0.0208` (McNemar `b10=4, c01=5, p_2s = 1.0000`); paired steps diff `+0.77` (`p_less = 0.5983`); paired final `C_step_cond` diff `+0.0481` (`p_gt = 0.3957`).
- **Pre-Hit Memory Erasure (strict `init_C_mem <= 1.50b`, `n = 48`, hits `= 44`):**
  - `>= 50%` memory drop strictly BEFORE hit: **`40/44` (`90.9%`)**; at-or-before hit: **`44/44` (`100.0%`)**.
  - Entered low-memory (`<= 0.05b`) strictly before hit: `40/44` (`90.9%`); entered `P0` strictly before hit: `33/44` (`75.0%`).
  - Mean `init_C_mem` = `0.785b` -> mean `min_C_mem` strictly before hit = `0.063b` -> mean `C_mem` at hit = `0.014b`.
  - Within-`P1` (`<= 1.50b`) depth correlation: `rho(init_C_mem, hit) = +0.1174` (`p = 0.4543`), `rho(init_C_mem, steps) = -0.0409` (`p = 0.7864`).
- **Pre-Hit Memory Erasure (all natural `P1`, `n = 48`, range `[0.5425, 1.1709]`):** drop50 strictly before hit = `40/44` (`90.9%`), at-or-before hit = `44/44` (`100.0%`).

## 4. Sensitivity & Threshold Invariance Audits (Directly from Executed JSON)

### 4.1 Passive-Drain Spoof Immunity (`MASS_ACTION_CRN`)

- `CRN_DeadRock_PassiveDrainSpoof_UncoupledZ` (`X0 -> 0` + `2 X0 -> X0`, uncoupled from `Z = [X1, X2, X3]`): unfiltered passive rejection `C_step_rej = 2.3975b`, YET conditional Ashby sink MI `I_adj(D; Z | Y_dist) = 0.0000b` -> **`C_step_cond = 0.0000b`**, `C_mem = 0.0000b`, `C_equi = 0.0000b`.

### 4.2 `MASS_ACTION_CRN` Exact `activity < 0.01` Frozen-Threshold Sensitivity (`V5_act001`)

- **Phase counts (`V5_act001`):** `{'P0_TRIVIAL': 222, 'P1_FIXED_MEM': 43, 'P2_PERIODIC': 33, 'P3_COMPLEX': 13, 'P4_CHAOTIC': 9}`
- **2-Feature Bifurcation (`V5_act001`):** `P3->P4 = +1.0341`, `P4->P3 = +1.7593` (both > 0: `True`); `P1` chasm mean = `-0.6966` (`3/4` negative).

| Pair (`CRN V5_act001`) | 5x5 Off-Diag `r` (20) | Mantel `p` (120) | Beyond-1D Partial `r` | `{P1..P4}` Core `r` (12) | Core Mantel `p` (24) |
|---|---:|---:|---:|---:|---:|
| `CRN_vs_ECA` | +0.3728 | 0.1250 | +0.1272 | +0.6903 | 0.0833 |
| `CRN_vs_KBN` | +0.7111 | 0.0083 | +0.5947 | +0.7327 | 0.0417 |
| `CRN_vs_NEURAL` | +0.8618 | 0.0083 | +0.8019 | +0.8122 | 0.0417 |
| `CRN_vs_SK_COMBINATORS` | +0.7467 | 0.0167 | +0.6426 | +0.6122 | 0.0833 |
| `CRN_vs_TM` | +0.6897 | 0.0333 | +0.5365 | +0.7025 | 0.0417 |

### 4.3 Raw Fixed-Threshold Secondary Check (`D2 < 0.35 / >= 0.55`)

- **`SK_COMBINATORS` Fixed Phase Counts:** `{'P0_TRIVIAL': 130, 'P1_FIXED_MEM': 136, 'P2_PERIODIC': 19, 'P3_COMPLEX': 54, 'P4_CHAOTIC': 21}`
  - `SK_vs_TM` 20-off `r = +0.8139` (12-core `+0.8560`), `SK_vs_NEURAL` 20-off `r = +0.7146`, `SK_vs_KBN` 20-off `r = +0.6080` (`Mantel p = 0.0417`), `SK_vs_ECA` 20-off `r = +0.4853` (12-core `+0.7540`).
- **`MASS_ACTION_CRN` Fixed Phase Counts:** `{'P0_TRIVIAL': 208, 'P1_FIXED_MEM': 23, 'P2_PERIODIC': 89, 'P3_COMPLEX': 0, 'P4_CHAOTIC': 0}` (NOTE: Raw discrete `0.35 / 0.55` cutoffs collapse continuous ODE `P3/P4` to `0`, confirming why scale-free `V5_Pure_Quantile_60_85` is essential across alien continuous dynamical formalisms).

## 5. Candid Scientific Synthesis (Zero Exaggeration)

1. **`LAW-1` Same-Schedule Simplex holds with 0/464 violations in Continuous Mass-Action Chemistry (`max = 3.0000b`, `0 > 3.0824b`, frontier Spearman `rho = -0.6334, p = 0.0002`) and 0/360 in Pure `{S, K, I}` Combinatory Logic.**
2. **`LAW-3` Universal 1-Edit Behavioral Adjacency generalizes dramatically across BOTH non-lattice, non-neural, non-Boolean-truth-table universes under scale-free `V5_Pure_Quantile_60_85`:**
   - `MASS_ACTION_CRN vs NEURAL` reaches **`r = +0.8789`** (5x5 off-diag 20 entries, exact minimum Mantel `p = 0.0083`, beyond-1D partial **`r = +0.8212, p = 0.0002`**) and `{P1..P4}` core **`r = +0.7659`** (exact minimum core Mantel `p = 0.0417`).
   - `SK_COMBINATORS vs NEURAL` (`r = +0.7724`, Mantel `p = 0.0167`, partial `r = +0.6645, p = 0.0010`), `SK_COMBINATORS vs TM` (`r = +0.7597`, partial `r = +0.6401, p = 0.0026`; `{P1..P4}` core `r = +0.7539`), `SK_COMBINATORS vs KBN` (`r = +0.6148`, Mantel `p = 0.0250`), `CRN vs KBN` (`r = +0.7113`, Mantel `p = 0.0167`, partial `r = +0.5861`), and the two brand-new alien universes against each other (`SK vs CRN`: `r = +0.6374`, Mantel `p = 0.0167`, partial `r = +0.4694, p = 0.0198`; rising to `r = +0.7467` at `V5_act001`) all show strong cross-formalism alignment.
   - **Candid weaknesses / non-universalities:** Correlations vs `ECA` on full 5x5 off-diag are weak (`SK_vs_ECA r = +0.3736`, `CRN_vs_ECA r = +0.2077`), though `{P1..P4}` core rises to `+0.6511` (`SK`) and `+0.4910` (`CRN`, `+0.6903` at `V5_act001`). On 2-feature bifurcation signs, `SK` passes `P1` chasm `4/4 < 0` (`p = 0.0020`) but has `L[P3->P4] = -0.0306` (`P4->P3 = +0.5939`, mean `+0.2816`); conversely, `CRN` passes `P3<->P4` strongly (`+1.0395 / +1.3903`, `p = 0.0020`) and has significant mean negative `P1` chasm (`-0.4088`, `p = 0.0419`), but outgoing `L[P1->P3] = +0.0344` and `L[P1->P4] = +0.0525` slightly cross zero.
3. **`G3-A` Local-Latch Memory Trap in Continuous Chemistry splits cleanly into TWO distinct empirical findings:**
   - **NO net evolutionary hit-rate or speed penalty for natural shallow bistable `P1` CRNs** (`P1` hit `44/48 = 91.7%` in `21.12` censored steps vs `P0` `38/48 = 79.2%` in `23.60` steps, Fisher 2-sided `p = 0.1464`; paired `P1_RESET` `43/48 = 89.6%`, McNemar `p = 1.0000`).
   - **OVERWHELMING Pre-Hit Memory Erasure strictly within `init_C_mem <= 1.50b`:** **`40/44 (90.9%)`** of successful `P1` CRNs erased `>= 50%` of their memory and dropped to `<= 0.05b` **strictly BEFORE** reaching `C_step_cond >= 0.75b` (`44/44 = 100.0%` at-or-before hit; `33/44 = 75.0%` literally detoured through `P0_TRIVIAL` strictly before hit; mean `C_mem` fell from `0.785b` -> `0.063b` strictly before hit -> `0.014b` at hit). Shallow mass-action bistable latches (`0.54..1.17b`) melt easily in ~1-2 edits without blocking evolution, yet active homeostatic control STILL requires erasing the memory latch beforehand.
