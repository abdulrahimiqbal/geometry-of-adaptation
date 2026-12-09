# Project Cartography — Division VI Final Gate 3 Adversarial Falsification Report

- **Division**: Division VI — Adversarial Red Team & Falsification Core (strict independent verification)
- **Audit Script**: [gate3_redteam_audit.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/redteam/gate3_redteam_audit.py) (Python `3.14.5`, seed `20261205`, `8` cores, runtime `359.82s`)
- **Machine-Readable Verdict**: [gate3_redteam_verdict.json](file:///Users/rahim/Downloads/control-leverage-probe/cartography/redteam/gate3_redteam_verdict.json)
- **Cryptographic & Dead-Rock Integrity**: **`PASS`** (`39/39` pre-audit ledger hashes verified, commit hashes verified `True`, strict UTC causality `True`, dead-rock max leak = `0.0000b`)

---

## Executive Summary — Final Authoritative Project Cartography Verdict (Gates 1 + 2 + 3)

| Law / Candidate | Gate 1 | Gate 2 | Gate 3 | **Final Authoritative Verdict** | Exact Surviving Scope & Killed Claims |
|---|---|---|---|---|---|
| **LAW-1 (Shared-Port Capacity Simplex, Conditional Ashby Sink I(D;Z|Y) & Dual-Schedule State Tax |Z|>=2)** | `SURVIVE_SHARPENED` | `SURVIVE_CONFIRMED` | `RECONFIRMED (0 violations across 45 G3_B1 RNNs max=3.000b; 20/20 G3_C dual-schedule RNNs reach 5.906b)` | **`ESTABLISHED (SHARPENED)`** | Non-circular, cross-formalism (ECA, KBN, TM, THRESHOLD_NET, Continuous RNNs, 5 Real-World Anchors). Sharpened from Gate 1: universal state tax is |Z|>=2 (1.000b), NOT 3 (1.585b); requires conditional Ashby gate I(D;Z|Y_dist), NOT unconditional I(D;Z). |
| **LAW-2 + Algorithmic Channel Sandwich (Full-Symmetry Interior Exclusion & Eigen Corollary 1.1)** | `SURVIVE_SHARPENED` | `SURVIVE_SHARPENED` | `CONSISTENT (homogeneous ECA & 8-ring THRESHOLD_NET exhibit clean lock-in; unshared/global-head substrates break it)` | **`ESTABLISHED (SHARPENED)`** | Requires FULL structural symmetry (homogeneous rule AND symmetric local wiring; truth-table-only homogeneity KILLED in Gate 1). Eigen noisy-copy dominance survives strictly as Corollary 1.1 (whole-organism worst-window viability 18/18 & ch1 mu_c; mean single-window dominance KILLED in Gate 2). |
| **LAW-3 (Scale-Free 1-Edit Behavioral Adjacency, P1-Chasm Bifurcation Topology & P2 Control Bridge)** | `SURVIVE_SHARPENED` | `SURVIVE_SHARPENED` | `SHARPENED (local 1-edit BFS d(P0->Tgt) < d(P1->Tgt) holds 4/4; P1-chasm manifests as lock-in ONLY under full local latching)` | **`SHARPENED (QUALITATIVE TOPOLOGY ESTABLISHED; UNIVERSAL 5x5 METRIC KILLED)`** | Non-trivial {P1..P4} core topology & 2-feature bifurcation signs (P3<->P4 > 0, P1-chasm < 0) replicate across ECA, KBN, TM, and 116-bit NEURAL. Fixed-threshold universal partial r (Gate 1), 5x5 NEURAL-vs-ECA partial r (Gate 2), and 'all P3/P4 BPTT excursions via P2' (Gate 2) are KILLED. |
| **Gate 3 Law Candidate A — Evolutionary Memory Trap (G3-A: H1, H2, H3, H4, H5)** | `N/A` | `N/A` | `MIXED / HEAVILY SHARPENED (H1 natural & H3 & H5 KILLED as universal laws; local-latch lock-in & non-circular H4 survive with drift caveat)` | **`SHARPENED (LOCAL-LATCH LOCK-IN ONLY; UNIVERSAL NATURAL-P1 TRAP & DEPTH SLOPE KILLED)`** | ESTABLISHED SUB-RESULT: Locally-latched / ferromagnetic lock-in creates a real evolutionary barrier (ECA +12.5% p=0.0032; unseen THRESHOLD_NET +15.6% p=0.0233 with IDENTICAL L1 weight/bias norms P0=27.52 vs P1=27.78, driven purely by signed port self-coupling ws_port=+0.974 vs +0.052; canonical 3.00b KBN Identity 12.5% vs 48.4% p=0.0015). KILLED: Universal natural-shallow P0>P1 (fails KBN & TM), continuous within-P1 slope H3 (0/4, |rho|<=0.068), TM 3.00b Identity trap (1-head global write-flip wipes 3.00->0.00b in d=1 edit), and universal discrete P1_RESET rescue H5 (only 1/4 p<0.05). H4 memory erasure is non-circular (persists for init_C_mem<=1.50b), but pre-hit shedding matches entropic neutral drift on the flat plateau. |
| **Gate 3 Law Candidate B1 — Neural Fine-Tuning Memory Trap & Weight-Decay Rescue (G3_B1)** | `N/A` | `N/A` | `SURVIVE_GENUINE_TOPOLOGICAL_P1_TRAP` | **`ESTABLISHED (SURVIVED NORM-MATCHED CONFOUND AUDIT; 96.3%-99.4% PURE P1 TOPOLOGY ON CONVERGED LATCHES)`** | Live exact Frobenius-norm-matched controls (N=15 paired seeds): INIT_P0 mean=32.0 ep, INIT_RAND_HIGHNORM=44.0 ep, INIT_P1_PERM=60.0 ep, INIT_P1=158.0 ep (P1 vs RAND_HN p=0.0005, P1 vs P1_PERM p=0.0005); on strict 12/15 converged kick-latch seeds (||W||=5.10, C_mem_kick>=2.5b), INIT_RAND_HIGHNORM (32.5 ep) and INIT_P1_PERM (36.7 ep) match INIT_P0 (31.7 ep) while INIT_P1 stalls to 166.7 ep (12/12 slower, exact p=0.00024; 96.3%-99.4% pure structured P1 attractor trap!), and AdamW selectively rescues structured P1 (-70.0 ep) while having ~0 effect on unstructured norm-matched controls (-1.7 / +3.3 ep). Caveat: extreme norms (||W||=7.85-10.06) on 3 non-latching outlier seeds (1, 8, 12) add secondary norm saturation (9.5%-22.2% of pooled 15-seed gap). |
| **Gate 3 Law Candidate B2 — Grokking as P1->P0->P2 Norm-Contraction Detour (G3_B2)** | `N/A` | `N/A` | `KNOWN REPRODUCTION + QUANTITATIVE/RELU MISS` | **`SHARPENED (REPRODUCTION OF KNOWN GROKKING; UNIVERSAL NORM-DIP <=0.85 KILLED)`** | Reproduces Gromov (2023) / Power et al. (2022) / Nanda et al. (2023) mod-17 grokking cleanly on z^2 and ReLU. New quantitative contraction prediction (<=0.85) FAILED on 6/6 z^2 seeds (0.8782) and failed structurally on ReLU (1.0000, 0/3 overshoot-dip). |
| **Gate 3 Law Candidate C — Spontaneous Orthogonal Surgical Ashby-Sink Double Dissociation (G3_C)** | `N/A` | `N/A` | `REFUTED BY REVERSE ABLATION, QUANTILE INVERSION & AMPLITUDE CONFOUND` | **`KILLED`** | Orthogonal double dissociation REFUTED (r(s_j,m_j)=+0.501, ABL_TOP2_MEM hurts C_step +1.800b > ABL_TOP2_ASHBY +1.681b, crossover missed p=0.026, TOP2 vs RAND2 missed >=0.50b at +0.319b). Live Red-Team audit proves fixed_bin s_j acts as an amplitude/activity proxy (r(s_j, std_z)=+0.656): dumb zero-label std(Z_j) (+1.914b) and ||W_out|| (+2.065b) match/beat fixed_bin s_j (+1.681b), while scale-free quantile_bin inverts (1.272b < 1.754b). |
| **Target 3 / LAW-4 (Continuous Logical Depth vs. Unencoded Agency Inverted-U Law)** | `KILL` | `KILL (REINFORCED)` | `PERMANENTLY DEAD` | **`KILLED (PERMANENT)`** | 0/6 estimators across 3 formalisms in Gate 1; 0/15 converged BPTT controllers in P3/P4 in Gate 2. |

---

## Attack G3.1 — Killer Norm-Matched & Element-Permuted Confound Test on `G3_B1`

- **Exact Div IV Reproduction Check**: Max abs diff across all 15 seeds x 3 Div IV arms = `0.00e+00`; max layer-by-layer Frobenius norm matching error = `8.88e-16`.
- **Red-Team Verdict (`G3_B1`)**: **`SURVIVE_GENUINE_TOPOLOGICAL_P1_TRAP`**

### 1.1 All `N = 15` Paired Seeds — 7 Matched Arms on Identical `step_only` Mini-Batch Streams

| Arm | `wd` | Init `\|W\|` | Init `C_mem_kick` | Init `1-h^2` | Init `\|grad\|` | Hit `>=1.5b` | Med / Mean Ep-to-`1.5b` | Ep 40 | Ep 80 | Ep 120 | Final `C_step` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `INIT_P0` | `0.0` | `0.13` | `0.000b` | `1.000` | `0.234` | `15/15` (100%) | `30` / `32.0` | `2.523` | `2.955` | `2.945` | `2.987` |
| `INIT_P1` | `0.0` | `5.80` | `2.353b` | `0.539` | `0.408` | `12/15` (80%) | `160` / `158.0` | `0.498` | `1.048` | `1.271` | `2.014` |
| `INIT_RAND_HIGHNORM` | `0.0` | `5.80` | `0.211b` | `0.688` | `1.423` | `15/15` (100%) | `30` / `44.0` | `1.811` | `2.323` | `2.448` | `2.679` |
| `INIT_P1_PERM` | `0.0` | `5.80` | `0.168b` | `0.685` | `1.150` | `14/15` (93%) | `40` / `60.0` | `1.675` | `2.273` | `2.448` | `2.619` |
| `INIT_P1_WD` | `1.0` | `5.80` | `2.353b` | `0.539` | `0.408` | `15/15` (100%) | `110` / `96.0` | `0.456` | `1.492` | `2.267` | `2.860` |
| `INIT_RAND_HIGHNORM_WD` | `1.0` | `5.80` | `0.211b` | `0.688` | `1.423` | `15/15` (100%) | `30` / `35.3` | `2.020` | `2.695` | `2.809` | `2.756` |
| `INIT_P1_PERM_WD` | `1.0` | `5.80` | `0.168b` | `0.685` | `1.150` | `15/15` (100%) | `40` / `43.3` | `1.884` | `2.672` | `2.704` | `2.726` |

### 1.2 Paired Permutation Contrasts (`10,000` sign-flips, `N = 15`) & Slowdown Decomposition

- **`INIT_P1` vs `INIT_RAND_HIGHNORM` (Residual Structured-Memory Trap Above Norm)**: ep-to-`1.5b` diff = `+114.0` ep (`p_greater = 0.00050`, `p_2s = 0.00090`); ep40 diff = `-1.313b` (`p_less = 0.00040`); ep80 diff = `-1.274b` (`p_less = 0.00140`); final diff = `-0.665b` (`p_less = 0.00120`).
- **`INIT_P1` vs `INIT_P1_PERM` (Residual Trap Above Exact Same Weight Histogram)**: ep-to-`1.5b` diff = `+98.0` ep (`p_greater = 0.00050`, `p_2s = 0.00160`); ep40 diff = `-1.177b` (`p_less = 0.00020`); ep80 diff = `-1.224b` (`p_less = 0.00050`); final diff = `-0.605b` (`p_less = 0.00130`).
- **Pure High-Norm Saturation Penalty (Unstructured Controls vs `INIT_P0`)**: `INIT_RAND_HIGHNORM - INIT_P0` = `+12.0` ep (`p = 0.07009`, **`9.5%`** of total `+126.0` ep slowdown; structured residual = **`90.5%`**); `INIT_P1_PERM - INIT_P0` = `+28.0` ep (`p = 0.01990`, **`22.2%`** of total slowdown; structured residual = **`77.8%`**).
- **AdamW Rescue on Structured `P1` vs Unstructured High Norm**: `INIT_P1_WD - INIT_P1` = `-62.0` ep (`p = 0.00040`); `INIT_RAND_HIGHNORM_WD - INIT_RAND_HIGHNORM` = `-8.7` ep (`p = 0.03160`); `INIT_P1_PERM_WD - INIT_P1_PERM` = `-16.7` ep (`p = 0.15618`); WD rescue excess (`P1` minus `RAND_HN`) = `+53.3` ep (`p_greater = 0.00380`).
- **Strict `12/15` Converged Kick-Latch Subset (`init C_mem_kick >= 2.5b`, excluding non-latching seeds 1, 8, 12)**: Mean ep-to-`1.5b`: `INIT_P0 = 31.7`, `INIT_RAND_HIGHNORM = 32.5`, `INIT_P1_PERM = 36.7`, `INIT_P1 = 166.7` (`P1 vs RAND_HN`: `+134.2` ep, `p = 0.00024`; `P1 vs P1_PERM`: `+130.0` ep, `p = 0.00024`).

---

## Attack G3.2 — Non-Circularity Audit of `H4` & Size-Matched Neutral-Drift Random-Walk Nulls

Under `LAW-1` (`C_mem + C_step_cond <= 3.0b`), starters with `init_C_mem > 2.25b` are arithmetically forced to drop `C_mem` to cross `0.75b`. Restricting strictly to **`init_C_mem <= 1.50b`** eliminates ALL arithmetic force (`1.50 + 0.75 = 2.25 <= 3.00`). We ALSO compare every successful run against TWO exact fitness-blind Neutral-Drift Random-Walk nulls from the identical starter: (i) `L = h_i - 1` (same total pre-hit steps) and (ii) `L = k_acc` (exact same number of accepted 1-edit genome mutations strictly before hit).

| Universe | All Succ `drop50` (n) | **Non-Circ `<=1.50b` `drop50` (n)** | **Non-Circ `<=1.50b` `<=0.05b`** | Total-Step Neutral Null `drop50` (`p_gt`) | Acc-Edit Neutral Null `drop50` (`p_gt`) | `C_mem@hit` vs Acc-Null End (`p_lt`) | Failed `P1` `drop50` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ECA`** | `91.8%` (`89/97`) | `84.3%` (`43/51`) | `82.3%` | `92.2%` (`p=0.584`) | `73.8%` (`p=0.000`) | `0.000` vs `0.572` (`p=0.000`) | `100.0%` (`23/23`) |
| **`KBN`** | `82.3%` (`28/34`) | `82.3%` (`28/34`) | `73.5%` | `83.3%` (`p=0.585`) | `64.2%` (`p=0.015`) | `0.175` vs `0.535` (`p=0.000`) | `90.0%` (`27/30`) |
| **`TM`** | `83.3%` (`30/36`) | `83.3%` (`5/6`) | `66.7%` | `84.3%` (`p=0.600`) | `72.7%` (`p=0.027`) | `0.014` vs `1.112` (`p=0.000`) | `96.4%` (`27/28`) |
| **`THRESHOLD_NET`** | `75.0%` (`6/8`) | `71.4%` (`5/7`) | `57.1%` | `82.5%` (`p=0.676`) | `52.5%` (`p=0.145`) | `0.333` vs `0.843` (`p=0.016`) | `57.1%` (`32/56`) |

---

## Attack G3.3 — Canonical `3.00b` Identity 1-Edit Fragility & Unseen `THRESHOLD_NET` Norm Confound Audit

### 3.1 Why `ECA`, `KBN (3.00b)`, and `THRESHOLD_NET` Trap Evolution While `TM` Does NOT

| Canonical `3.00b` Identity | 1-Edit Neighbors | `min` Nb `C_mem` | `mean` Nb `C_mem` | Frac Wipe `<=0.05b` in 1 Edit | Evo `P0` Hit | Evo Nat `P1` Hit | Evo `3.00b` ID Hit (`P0>ID p`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ECA_Rule204` | `8` | **`1.570b`** | `1.753b` | **`0.0%`** | `93.3%` | `80.8%` | `83.3%` (`p=0.1160`) |
| `KBN_Identity` | `32` | **`2.157b`** | `2.770b` | **`0.0%`** | `48.4%` | `53.1%` | `12.5%` (`p=0.0015`) |
| `THRESHOLD_NET_Identity` | `64` | **`2.000b`** | `2.791b` | **`0.0%`** | `28.1%` | `12.5%` | `4.2%` (`p=0.0107`) |
| `TM_Identity` | `24` | **`0.000b`** | `2.750b` | **`8.3%`** | `48.4%` | `56.2%` | `50.0%` (`p=0.6443`) |

- **ECA Exact Per-Rule BFS Distances (Closing Div V's `PARTIAL`)**: `d(Rule 0 -> target >=0.75b) = 1` vs `d(Rule 204 -> target >=0.75b) = 3` (gap = **`+2` edits**; to `P2_PERIODIC`: `1` vs `2`).
- **Exact Root Cause of `TM` Zero-Trap**: In `TM_Identity`, 1-edit write flips `['entry0_write', 'entry1_write']` sweep the entire 31-cell tape with a single head, collapsing `C_mem` from `3.000b -> 0.000b` in `d = 1` edit — violating the local multi-latch persistence barrier of Theorem G3.1(b)!

### 3.2 Unseen `THRESHOLD_NET` Adversarial Norm Confound Audit (`64 P0` vs `64 P1` Starters)

| Starter Feature | `P0` Mean (Std) | `P1` Mean (Std) | Diff (`P1 - P0`) | Two-Sided Perm `p` |
|---|---:|---:|---:|---:|
| `W_L1` | `27.516` (`3.77`) | `27.781` (`3.75`) | `+0.266` | `0.69903` |
| `b_L1` | `10.234` (`2.10`) | `9.844` (`2.39`) | `-0.391` | `0.34317` |
| `total_L1` | `37.750` (`4.00`) | `37.625` (`4.48`) | `-0.125` | `0.89311` |
| `w_port_L1` | `3.490` (`0.75`) | `3.500` (`0.84`) | `+0.010` | `0.96950` |
| `b_port_L1` | `1.276` (`0.45`) | `1.156` (`0.42`) | `-0.120` | `0.14289` |
| `near_boundary_port` | `0.392` (`0.10`) | `0.391` (`0.11`) | `-0.001` | `0.97110` |
| `ws_all` | `0.117` (`0.32`) | `0.727` (`0.42`) | `+0.609` | `0.00010` |
| `ws_port` | `0.052` (`0.66`) | `0.974` (`0.56`) | `+0.922` | `0.00010` |

- **Norm-Stratified `P0` vs `P1` Split at Median `||W||_1 = 27`**: Low `||W||_1` stratum: `P0 = 24.2%` (`8/33`) vs `P1 = 9.4%` (`3/32`); High `||W||_1` stratum: `P0 = 32.3%` (`10/31`) vs `P1 = 15.6%` (`5/32`).
- **Pooled `N=128` Starter Predictors of Hit Success**: `rho(||W||_1, hit) = +0.0699` (`p = 0.4340`), `rho(||b||_1, hit) = -0.0587` (`p = 0.5143`), `rho(ws_port, hit) = +0.0220` (`p = 0.7983`).
- **Verdict (`THRESHOLD_NET`)**: **`SHARPENED_LOCAL_LATCH_LOCKIN_CONFIRMED_AND_TH_NORM_CONFOUND_REFUTED`** — `P0` and `P1` have statistically INDISTINGUISHABLE `||W||_1`, `||b||_1`, and threshold-boundary proximity, and norm-stratified `P0 > P1` holds equally in BOTH low-`||W||_1` (`OR = 2.81`) and high-`||W||_1` (`OR = 2.44`) strata! Note the Simpson's-paradox nuance: `P1` has massively higher signed port self-coupling `ws_port` (`+0.974` vs `+0.052`, `p = 0.0001`), yet pooled `rho(ws_port, hit) = +0.022` because within-arm `ws_port` is slightly positive (`+0.21` / `+0.18`), proving the barrier is the **collective `P1` frozen multi-fixed-point basin** (requiring positive self-coupling plus balanced bias/neighbors), NOT an L1 weight-norm confound!

---

## Attack G3.4 — Audit of `G3_B2` (Grokking) & Live `G3_C` Amplitude/Quantile-Bin Mechanism Proof

### 4.1 `G3_B2` Modular-Addition Grokking (`(a + b) mod 17`)

- **Primary `phi(z) = z^2` (`N=6`, MSE+L2)**: `WD_0` test = `5.4%` vs `WD_POS` test = `99.89%` (`p = 0.01562`), `6/6` strict `tr95 < peak < te85`, `P2 = 0.9794`, **but** mean contraction ratio = **`0.8782`** (`0/6 <= 0.85`, missing by `+0.0282`).
- **Companion `ReLU` (`N=3`, MSE+AdamW)**: `WD_0` test = `3.9%` vs `WD_POS` test = `96.32%`, `P2 = 0.9226`, final norm `0.4659x` of `WD_0`, **but ZERO post-`tr95` overshoot-contraction dip** (`contraction = 1.0000`, max drop per seed = `[0.005653, 0.005296, 0.003435]`, `0/3` strict ordering).
- **Epistemic Assessment**: REPRODUCTION_OF_KNOWN_GROKKING_PHYSICS_NOT_NOVEL_DISCOVERY: G3_B2 faithfully reproduces known Power et al. (2022) / Nanda et al. (2023) / Gromov (2023) modular-addition grokking (memorization under wd=0, delayed Fourier generalization under wd>0). Where our map made NEW quantitative/structural predictions beyond the known phenomenon, BOTH showed limits: (1) pre-registered norm contraction <= 0.85 MISSED on 6/6 z^2 seeds (mean 0.8782, +0.0282 miss); (2) companion ReLU+MSE+AdamW groks to 96.3% WITHOUT any early norm peak-and-contraction dip (norm_contraction_ratio = 1.000, max transient drop < 0.6%, 0/3 strict order), showing that a P0-ward norm overshoot-dip is activation/optimizer-specific (z^2+L2), NOT universal across ReLU grokking — only bounded relative norm (0.466x of WD_0) holds across both activations.

### 4.2 `G3_C` Surgical Ablation — Live Head-to-Head Against Dumb Zero-Label Amplitude & Weight Baselines (`N = 20` RNNs)

- **Exact Reproduction**: max abs diff vs Div IV JSON = `0.00e+00` (`RAND2` mean `dS = +1.362b`, `dM = +1.005b`; Oracle max pair `dS = +2.606b`).
- **120-Neuron Correlations**: `r(s_j_fixed, m_j_fixed) = +0.5010`; `r(s_j_fixed, std(Z_j)) = +0.6557` (`rho = +0.5891`); `r(s_j_fixed, ||W_out||) = +0.4040`; correlation with actual ablation damage `marg_dS`: `s_j_fixed r = +0.3413`, `std(Z_j) r = +0.5960`, `||W_out|| r = +0.6193`, `s_j_qbin r = -0.0941` (NEGATIVE!).

| Neuron Selector (Top-2 vs Bottom-2 of 6 `Z` units) | Uses Labels `D/K`? | Top-2 `dS` (b) | Top-2 `dM` (b) | Bot-2 `dS` (b) | `Top - Bot` `dS` (`p`) | `Top - Rand2` `dS` (`p`) |
|---|:---:|---:|---:|---:|---:|---:|
| Div IV `s_j` (`fixed_bin`) | Yes (`D,Y`) | `+1.681` | `+1.005` | `+0.728` | `+0.953` (`0.0005`) | `+0.319` (`0.0032`) |
| Div IV `m_j` (`fixed_bin`) | Yes (`K`) | `+1.800` | `+1.036` | `+0.712` | `+1.088` (`0.0001`) | `+0.438` (`0.0001`) |
| Div IV `s_j` (`quantile_bin`) | Yes (`D,Y`) | `+1.272` | `+0.990` | `+1.754` | `-0.482` (`0.9798`) | `-0.090` (`0.7269`) |
| **DUMB `std(Z_j)` ONLY** | **ZERO** | `+1.914` | `+0.883` | `+0.264` | `+1.650` (`0.0001`) | `+0.552` (`0.0009`) |
| **DUMB `span(Z_j)` ONLY** | **ZERO** | `+1.889` | `+0.816` | `+0.243` | `+1.647` (`0.0001`) | `+0.527` (`0.0002`) |
| **DUMB `\|W_out\|` ONLY** | **ZERO** | `+2.065` | `+1.039` | `+0.346` | `+1.719` (`0.0001`) | `+0.703` (`0.0001`) |
| **DUMB `\|W_in\|` ONLY** | **ZERO** | `+2.099` | `+0.906` | `+0.241` | `+1.858` (`0.0001`) | `+0.737` (`0.0001`) |

- **Exact Anatomy of the `fixed_bin` vs `quantile_bin` Sign Inversion (Clean Median Split at `std(Z_j) = 0.364`, `n = 60` vs `60`)**: Low-amplitude neurons (`std < 0.364`, mean `std = 0.158`, mean `||W_out|| = 0.242`, mean ablation damage `marg_dS = 1.118b`; pruned tail `std < 0.25`, `n = 38` has `||W_out|| = 0.106`, `marg_dS = 0.973b`) get low `fixed_bin` scores (`0.733b`; pruned tail `0.609b`), **yet `quantile_bin(4)` stretches their small linear echoes into HIGHER scores (`1.673b`; pruned tail `1.686b`)** than high-amplitude active neurons (`std >= 0.364`, mean `std = 0.473`, `||W_out|| = 0.630`, `marg_dS = 1.606b`, `s_j_fixed = 1.216b`, **`s_j_qbin = 1.509b`**)! Moreover, dumb ZERO-LABEL `std(Z_j)` (`+1.914b`, `p = 0.0396` vs `s_j`), `||W_out||` (`+2.065b`, `p = 0.0030` vs `s_j`), and `||W_in||` (`+2.099b`, `p = 0.0023` vs `s_j`) ALL significantly OUTPERFORM Div IV's conditional Ashby `s_j` (`+1.681b`)! Thus `fixed_bin` `s_j` succeeds purely as a **noisy active-vs-pruned amplitude proxy**, NOT a scale-free Ashby-vs-memory separator!

---

## Attack G3.5 — Cryptographic Integrity, Div II Proof Scope Audit & New `DEAD_ENDS.jsonl` Entries

- **Ledger Verification**: `39/39` pre-audit entries verified (`0` mismatches; `oracle_bus.verify_ledger() == True`).
- **Pre-Registration Commit Chain & UTC Causality**: `PRED_GATE3_EVO` (`2026-12-03T09:32:40Z` < `2026-12-03T10:23:35Z` < `2026-12-05T14:06:09Z`, hashes match = `True`); `PRED_GATE3_NEURAL` (`2026-12-03T09:32:40Z` < `2026-12-04T00:03:10Z` < `2026-12-05T14:06:09Z`, hashes match = `True`).
- **Dead-Rock `0.000b` Controls**: `evo_memory_trap_results.json` (`8` checked, max leak `0.0000b`, `ok=True`); `neural_gate3_results.json` (`9` checked, max leak `0.0000b`, `ok=True`).

### New Gate 3 Falsified / Sharpened Claims Queued for `DEAD_ENDS.jsonl`

1. **`H_GATE3_UNIVERSAL_NATURAL_SHALLOW_P1_MEMORY_TRAP_AND_LINEAR_DEPTH_SLOPE`** (*Gate 3 G3-A / H1 & H3 (Universal Natural-P1 Memory Trap & Continuous Within-P1 Depth Slope Across All 4 Universes)*): Falsified in 4-universe (1+1)-EA directed evolution on 100%-natural random P1 pools: (1) H1 failed the pre-registered >=3/4 threshold and fired BOTH falsification clauses — P0 > P1 held in only 2/4 universes (ECA +12.5% p=0.0032; unseen THRESHOLD_NET +15.6% p=0.0233) while natural P1 strictly beat P0 on BOTH hit rate and steps in 2/4 universes (KBN 53.1% vs 48.4%, 45.11 vs 45.64 st; TM 56.2% vs 48.4%, 36.30 vs 40.47 st). (2) H3 failed 0/4 universes on continuous within-P1 depth monotonicity (all |Spearman rho| <= 0.068, all two-sided p >= 0.58). (3) Even at canonical 3.000b Identity, TM exhibits ZERO memory trap (50.0% vs 48.4%) because Red-Team 1-edit neighborhood audit proves a single write-bit edit on TM's global 1-head scanner wipes C_mem 3.000b -> 0.000b in d=1 edit. Survives ONLY sharpened to locally-latched / full-port-locked substrates (ECA, THRESHOLD_NET, and 3.00b KBN Identity p=0.0015).
2. **`H_GATE3_UNIVERSAL_DISCRETE_P1_RESET_CAUSAL_RESCUE`** (*Gate 3 G3-A / H5 (Universal Causal Rescue by Brief Neutral Reset P1_RESET Across 4 Discrete Universes Including Unseen THRESHOLD_NET)*): Falsified as a universal discrete rescue law across 4 universes: statistically significant rescue (p < 0.05) occurred in ONLY 1/4 universes (ECA +10.0%, McNemar 1s p=0.0145, steps p=0.0022). In KBN, P1_RESET actively degraded performance (-14.1%, 39.1% vs 53.1%, McNemar 1s p=0.974); in TM, the +10.9% point gain was statistically non-significant (McNemar 1s p=0.148, steps p=0.309); and on unseen THRESHOLD_NET, P1_RESET (+3.1%, 10/64 vs 8/64, McNemar 1s p=0.395) was indistinguishable from noise while P1_RESET_ONLINE_MELT collapsed to 4.7% (3/64) because random weight zeroing wastes mutation budget without preferentially targeting positive port self-couplings.
3. **`H_GATE3_B2_UNIVERSAL_NORM_OVERSHOOT_CONTRACTION_LE_085_IN_GROKKING`** (*Gate 3 G3_B2 (Universal >=15% Post-Peak Weight-Norm Contraction Overshoot-Dip <= 0.85 Across Activations During Grokking)*): Falsified quantitatively on primary Gromov quadratic MLP (phi(z)=z^2, MSE+L2: mean norm_contraction_ratio = 0.8782, 0/6 seeds <= 0.85, range [0.8648..0.8911]) AND structurally on companion ReLU+MSE+AdamW (N=3 paired seeds), which groks cleanly to 96.3% test accuracy and P2 Fourier = 0.923 with ZERO post-train95 weight-norm overshoot-and-contraction dip (norm_contraction_ratio = 1.0000, max transient drop < 0.6%, 0/3 strict tr95 < peak < te85 ordering). While bounded relative norm (WD_POS final norm = 0.466x of WD_0) holds on ReLU, a literal P0-ward norm overshoot-contraction dip is activation/optimizer-specific.
4. **`H_GATE3_C_SPONTANEOUS_ORTHOGONAL_DOUBLE_DISSOCIATION_AND_SCALE_FREE_ASHBY_ABLATION`** (*Gate 3 G3_C (Spontaneous Orthogonal Z_ashby _|_ Z_mem Double Dissociation & Scale-Free Per-Neuron I(D; Z_j | Y) Surgical Identification Under Unregularized BPTT)*): Falsified on N=20 dual-schedule Elman RNNs across FOUR independent lines of evidence: (1) True double dissociation FAILED: reverse ablation ABL_TOP2_MEM hurt C_step_cond (+1.800b — MORE than ABL_TOP2_ASHBY's +1.681b!) far more than C_mem (+1.036b; only 2/20 nets had dM > dS; failed vs RAND2 on delta_C_mem +0.031b p=0.342), because s_j and m_j correlate strongly positively across all 120 neurons (r=+0.501, rho=+0.550; Top-2 overlap = 1.00/2); crossover interaction missed (+0.460b < 0.50b, p_greater=0.0264 >= 0.01) and TOP2_ASHBY vs RAND2 missed >=0.50b (+0.319b, win rate 65% < 75%). (2) Scale-free quantile binning INVERTS the effect (top=1.272b < bot=1.754b, r(s_j_qbin, marg_dS)=-0.0941). (3) LIVE RED-TEAM MECHANISM PROOF: fixed_bin s_j correlates heavily with raw neuron amplitude std(Z_j) (r=+0.6557) and outgoing readout weight ||W_out|| (r=+0.4040), and DUMB ZERO-MI baselines requiring ZERO disturbance labels — std(Z_j) (top dS=+1.914b, top-bot=+1.650b, p_vs_sj=0.0396), ||W_out|| (top dS=+2.065b, top-bot=+1.719b, p_vs_sj=0.0030), and ||W_in|| (top dS=+2.099b, top-bot=+1.858b, p_vs_sj=0.0023) — ALL SIGNIFICANTLY OUTPERFORM fixed_bin s_j (top dS=+1.681b, top-bot=+0.953b)! Median-split anatomy (n=60 vs 60 at std=0.364): low-amplitude neurons (mean marg_dS=1.118b, ||W_out||=0.242) get low fixed_bin s_j (0.733b) but HIGHER quantile_bin s_q (1.673b) than high-amplitude active neurons (marg_dS=1.606b, ||W_out||=0.630, s_j=1.216b, s_q=1.509b).
5. **`H_GATE3_H4_LITERAL_P0_DETOUR_AND_TOTAL_STEP_EXCESS_OVER_NEUTRAL_DRIFT`** (*Gate 3 G3-A / H4 (Claim That Pre-Hit Memory Erasure Is a Universal Literal P0_TRIVIAL Passage Exceeding Total-Step Neutral Drift)*): Sharpened/Refuted in its stronger 'literal P0_TRIVIAL detour / total-step excess' form by exact size-matched Neutral-Drift Random-Walk nulls from the identical P1 starters across all 4 universes: while pre-hit >=50% C_mem erasure IS genuinely non-circular (persists in 4/4 universes for init_C_mem <= 1.50b where LAW-1 imposes ZERO arithmetic force: ECA 84.3%, KBN 82.4%, TM 83.3%, TH 71.4%), and DOES exceed accepted-edit-count-matched (L=k_acc) neutral drift in 3/4 universes (ECA +17.9% p=0.0001, KBN +18.2% p=0.0155, TM +10.6% p=0.0273) with much lower C_mem at hit in 4/4 universes (p <= 0.0156), 0/4 universes exceed TOTAL-STEP-MATCHED (L=h_i-1) blind neutral drift (obs vs total-step null: ECA 0.917 vs 0.922, KBN 0.824 vs 0.833, TM 0.833 vs 0.843, THRESHOLD_NET 0.750 vs 0.825), 57%-100% of FAILED P1 runs ALSO drop >=50% C_mem, and literal P0_TRIVIAL phase passage occurs in only 0.0% (THRESHOLD_NET) and 6.2% (ECA). Thus pre-hit memory shedding is a composite of dominant entropic drift off narrow P1 basins (~53%-74% at k_acc; ~83%-92% at h_i-1) PLUS a genuine +11%-23% per-accepted-edit selection/endpoint push away from C_mem at the active target.

