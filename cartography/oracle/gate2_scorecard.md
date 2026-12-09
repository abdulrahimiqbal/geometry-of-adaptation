# Project Cartography — Division V Blind Oracle Gate 2 Official Scorecard

- **Scored UTC**: `2026-12-03T06:16:16Z`
- **Scoring Script**: [score_gate2.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/score_gate2.py)
- **Machine-Readable Scorecard**: [gate2_scorecard.json](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/gate2_scorecard.json)
- **Evaluation Ledger**: [evaluations.jsonl](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/evaluations.jsonl)
- **Epistemic Policy**: Every pre-registered quantitative interval, threshold, ordering, and falsification criterion is scored strictly as committed in `preregistrations.jsonl` BEFORE results existed. Zero goalpost movement; every miss and protocol/scale caveat is flagged explicitly.

## 0. Cryptographic Accountability, Blinding Hygiene & Dead-Rock 0.00-Bit Audit

| Audit Check | Status | Exact Evidence |
|---|:---:|---|
| SHA-256 Commit (`PRED_GATE2_NEURAL`) | **PASS** | `6ea8e38452710896...` (committed `2026-12-02T10:04:10Z`; `preregistrations.jsonl` == on-disk JSON == recomputed) |
| SHA-256 Commit (`PRED_GATE2_ANCHORS`) | **PASS** | `ec99b09ec17d0605...` (committed `2026-12-02T10:04:10Z`; `preregistrations.jsonl` == on-disk JSON == recomputed) |
| Temporal Causality | **PASS** | Pre-reg `2026-12-02T10:04:10Z` strictly precedes Anchor results (`2026-12-02T11:50:34Z`) and Neural results (`2026-12-02T12:07:23Z`) |
| Recall-Firewall (`PRED_GATE2_ANCHORS`) | **PASS** | `0 / 51` word-boundary banned-token leaks (`recall_flag = False`) |
| Dead-Rock Audit (`anchor_bench_results.json`) | **PASS** | `ok = True`, `checked = 5`, `max_leak_bits = 0.0` |
| Dead-Rock Audit (`neural_gate2_results.json`) | **PASS** | `ok = True`, `checked = 18` (6 unique controls), `max_leak_bits = 0.0` |

## 1. Executive Summary Tally

| Track | Total Checks | PASS | PARTIAL | FAIL | Strict Pass Rate | Pass+Partial Rate | Commit Verified |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `PRED_GATE2_NEURAL` (Div II vs Div IV) | 52 | **42** | 4 | 6 | 80.8% | 88.5% | **TRUE** |
| `PRED_GATE2_ANCHORS` (Div II Blind vs Div III) | 47 | **42** | 2 | 3 | 89.4% | 93.6% | **TRUE** |
| **COMBINED GATE 2 TOTAL** | **99** | **84** | **6** | **9** | **84.9%** | **90.9%** | **TRUE** |

### Breakdown by Experiment / Unblinded Anchor System

| Track | Group | Total | PASS | PARTIAL | FAIL |
|---|---|---:|---:|---:|---:|
| `PRED_GATE2_NEURAL` | MANDATORY_CONTROLS | 2 | 2 | 0 | 0 |
| `PRED_GATE2_NEURAL` | EXP_N1 | 15 | 15 | 0 | 0 |
| `PRED_GATE2_NEURAL` | EXP_N2 | 19 | 10 | 3 | 6 |
| `PRED_GATE2_NEURAL` | EXP_N3 | 16 | 15 | 1 | 0 |
| `PRED_GATE2_ANCHORS` | MANDATORY_CONTROLS | 1 | 1 | 0 | 0 |
| `PRED_GATE2_ANCHORS` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | 10 | 9 | 0 | 1 |
| `PRED_GATE2_ANCHORS` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | 10 | 8 | 1 | 1 |
| `PRED_GATE2_ANCHORS` | SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration) | 8 | 7 | 0 | 1 |
| `PRED_GATE2_ANCHORS` | SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback) | 9 | 9 | 0 | 0 |
| `PRED_GATE2_ANCHORS` | SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions) | 9 | 8 | 1 | 0 |

## 2. Gate 2 Unblinding Key Reveal (`gate2_blind_keymap.json`)

Zero-fixed-point derangement verified (`permutation_is_derangement = True`):

| Blind ID | Unblinded Anchor | Real-World Empirical System | Conditions |
|---|---|---|---|
| `SYS_01` | `ANCHOR_3` | Synthetic Genetic Toggle Switch vs. Repressilator (E. coli) | `COND_01, COND_02, COND_03` |
| `SYS_02` | `ANCHOR_5` | Growing Neural Cellular Automata & Recursive LLM Model Collapse | `COND_04, COND_05` |
| `SYS_03` | `ANCHOR_1` | Planarian Bioelectric Gap-Junction Regeneration (Dugesia japonica) | `COND_06, COND_07` |
| `SYS_04` | `ANCHOR_2` | E. coli Chemotaxis Integral Feedback & Fold-Change Detection | `COND_08, COND_09` |
| `SYS_05` | `ANCHOR_4` | Cyclically Sheared Non-Brownian Particle Suspensions (Inert Soft Matter) | `COND_10, COND_11` |

## 3. Complete Register of Every Miss (`FAIL`) and Caveat (`PARTIAL`)

Total non-PASS items: **15** (`9` `FAIL`, `6` `PARTIAL`). Zero misses suppressed.

### `[FAIL]` `N2_B_C_sum_max_bound_same_schedule` (`PRED_GATE2_NEURAL` / EXP_N2)
- **Pre-registered criterion**: N2_B pre-registered same-schedule ceiling: max(C_mem + C_step_cond) <= 3.082408
- **Predicted**: `{"C_sum_max_bound_same_schedule": 3.082408}`
- **Observed**: `{"ch1_float_max_C_sum": 4.4744, "ch2_float_max_C_sum": 5.8559, "ch4_float_max_C_sum": 5.9672}`
- **Root-cause diagnosis**: PROTOCOL MISMATCH (NOT a LAW-1 same-schedule violation): Div II pre-registered EXP_N2 assuming same-schedule evaluation (<= 3.0824b), whereas Div IV implemented dual-schedule perturbation inside _n2_eval_ring (d_kick 1-shot at t=1 vs d_step 3-shot at t=1,3,5 over T=6), enabling orthogonal hidden channels in N2_B to reach 4.47–5.97 bits. Marked strict FAIL against the pre-registered numerical bound.

### `[FAIL]` `N2_B_ch_ge_2_mean_min_interval` (`PRED_GATE2_NEURAL` / EXP_N2)
- **Pre-registered criterion**: N2_B (C_hidden >= 2): mean min(C_step_cond, C_mem) in [0.55, 1.50]
- **Predicted**: `{"mean_min_interval": [0.55, 1.5]}`
- **Observed**: `{"ch2_mean_min": 2.7184, "ch4_mean_min": 2.3484}`
- **Root-cause diagnosis**: Exceeded upper bound 1.50 bits (ch2=2.7184, ch4=2.3484) due to dual-schedule evaluation in _n2_eval_ring.

### `[FAIL]` `N2_B_ch_4_mean_min_interval` (`PRED_GATE2_NEURAL` / EXP_N2)
- **Pre-registered criterion**: N2_B (C_hidden = 4): mean min(C_step_cond, C_mem) in [0.80, 1.50]
- **Predicted**: `{"mean_min_interval": [0.8, 1.5]}`
- **Observed**: `{"ch4_mean_min": 2.3484}`
- **Root-cause diagnosis**: Exceeded upper bound 1.50 bits (observed 2.3484) due to dual-schedule evaluation in _n2_eval_ring.

### `[FAIL]` `N2_C_coex_ge05_min` (`PRED_GATE2_NEURAL` / EXP_N2)
- **Pre-registered criterion**: N2_C unshared MLP: interior_coexistence_ge05_frac >= 0.60
- **Predicted**: `{"interior_coexistence_ge05_frac_min": 0.6}`
- **Observed**: `{"observed_ge05_frac": 0.2, "seeds_passing": "1/5"}`
- **Root-cause diagnosis**: GENUINE PREDICTIVE MISS: Without local hidden channels (dim_Z=0), BPTT on 496 unshared parameters only achieved >=0.5b coexistence on 1/5 seeds (20% vs >=60% predicted).

### `[FAIL]` `N2_C_coex_ge10_min` (`PRED_GATE2_NEURAL` / EXP_N2)
- **Pre-registered criterion**: N2_C unshared MLP: interior_coexistence_ge10_frac >= 0.20
- **Predicted**: `{"interior_coexistence_ge10_frac_min": 0.2}`
- **Observed**: `{"observed_ge10_frac": 0.0, "seeds_passing": "0/5"}`
- **Root-cause diagnosis**: GENUINE PREDICTIVE MISS: 0/5 seeds reached >=1.0b coexistence (max min_coex across seeds = 0.6436b).

### `[FAIL]` `N2_C_mean_min_interval` (`PRED_GATE2_NEURAL` / EXP_N2)
- **Pre-registered criterion**: N2_C unshared MLP: mean min(C_step_cond, C_mem) in [0.60, 1.50]
- **Predicted**: `{"mean_min_interval": [0.6, 1.5]}`
- **Observed**: `{"float_max_min_coex": 0.6436, "float_mean_min_coex": 0.2944}`
- **Root-cause diagnosis**: GENUINE PREDICTIVE MISS: Observed mean min_coex = 0.2944b (below 0.60b lower bound). Spatial heterogeneity without orthogonal hidden channels proved much harder for BPTT than Div II estimated.

### `[PARTIAL]` `N2_partB_mu_c_ordering` (`PRED_GATE2_NEURAL` / EXP_N2)
- **Pre-registered criterion**: Eigen critical noise threshold: mu_c(N2_B_tiled_multich_nca) > mu_c(N2_C_unshared_per_site_mlp)
- **Predicted**: `"mu_c(N2_B_tiled_multich_nca) > mu_c(N2_C_unshared_per_site_mlp)"`
- **Observed**: `{"N2_B_variants_beating_N2_C_full_ring": "1/3", "N2_B_variants_beating_N2_C_intact_all_ring": "1/3", "N2_B_variants_beating_N2_C_mean_window": "1/3", "full_ring_50pct": {"N2_B_ch1": 0.00636, "N2_B_ch2": 0.00159, "N2_B_ch4": 0.00174, "N2_C": 0.00268}, "intact_all_ring": {"N2_B_ch1": 0.00367, "N2_B_ch2": 0.00154, "N2_B_ch4": 0.00154, "N2_C": 0.00167}, "mean_window_50pct": {"N2_B_ch1": 0.00636, "N2_B_ch2": 0.00159, "N2_B_ch4": 0.00174, "N2_C": 0.00472}}`
- **Root-cause diagnosis**: PARTIAL: Only N2_B_ch1 (0.00636) exceeds N2_C (0.00268 full-ring / 0.00472 mean-window) across all 3 mu_c definitions; N2_B_ch2 (0.00159) and N2_B_ch4 (0.00174) have LOWER fractional 50%-retention mu_c than N2_C because their delicate multi-channel active feedback loops lose >50% of their higher mu=0 dual-schedule baseline faster per bit flip.

### `[PARTIAL]` `N2_partB_retained_bits_mu_gt_0` (`PRED_GATE2_NEURAL` / EXP_N2)
- **Pre-registered criterion**: Eigen survival ordering (mu > 0): retained_bits(N2_B) > retained_bits(N2_C)
- **Predicted**: `"retained_bits(N2_B_tiled_multich_nca) > retained_bits(N2_C_unshared_per_site_mlp)"`
- **Observed**: `{"full_ring_min_win_sum_wins": "18/18", "mean_window_C_sum_wins": "2/18", "per_mu_bits": {"mu=0.002": {"N2_B_ch1_full_ring": 0.9746, "N2_B_ch1_mean_win": 0.9746, "N2_B_ch2_full_ring": 1.3479, "N2_B_ch2_mean_win": 1.3479, "N2_B_ch4_full_ring": 1.25, "N2_B_ch4_mean_win": 1.25, "N2_C_full_ring": 0.3683, "N2_C_mean_win": 1.2392}, "mu=0.005": {"N2_B_ch1_full_ring": 0.6734, "N2_B_ch1_mean_win": 0.6734, "N2_B_ch2_full_ring": 0.6705, "N2_B_ch2_mean_win": 0.6705, "N2_B_ch4_full_ring": 0.4653, "N2_B_ch4_mean_win": 0.4653, "N2_C_full_ring": 0.1197, "N2_C_mean_win": 0.7873}, "mu=0.01": {"N2_B_ch1_full_ring": 0.2837, "N2_B_ch1_mean_win": 0.2837, "N2_B_ch2_full_ring": 0.4053, "N2_B_ch2_mean_win": 0.4053, "N2_B_ch4_full_ring": 0.1272, "N2_B_ch4_mean_win": 0.1272, "N2_C_full_ring": 0.0428, "N2_C_mean_win": 0.5048}, "mu=0.02": {"N2_B_ch1_full_ring": 0.1494, "N2_B_ch1_mean_win": 0.1494, "N2_B_ch2_full_ring": 0.2, "N2_B_ch2_mean_win": 0.2, "N2_B_ch4_full_ring": 0.1192, "N2_B_ch4_mean_win": 0.1192, "N2_C_full_ring": 0.0659, "N2_C_mean_win": 0.3859}, "mu=0.04": {"N2_B_ch1_full_ring": 0.0749, "N2_B_ch1_mean_win": 0.0749, "N2_B_ch2_full_ring": 0.137, "N2_B_ch2_mean_win": 0.137, "N2_B_ch4_full_ring": 0.0622, "N2_B_ch4_mean_win": 0.0622, "N2_C_full_ring": 0.0482, "N2_C_mean_win": 0.3668}, "mu=0.06": {"N2_B_ch1_full_ring": 0.0719, "N2_B_ch1_mean_win": 0.0719, "N2_B_ch2_full_ring": 0.0849, "N2_B_ch2_mean_win": 0.0849, "N2_B_ch4_full_ring": 0.0536, "N2_B_ch4_mean_win": 0.0536, "N2_C_full_ring": 0.0291, "N2_C_mean_win": 0.3203}}}`
- **Root-cause diagnosis**: PARTIAL / METRIC-DEPENDENT: On full-ring organismal viability (mean_min_win_sum, requiring all 4 disjoint windows to survive), N2_B strictly beats N2_C in 18/18 comparisons across mu in [0.002..0.06]. However, on average single-window retained bits (mean_C_sum), N2_C beats ALL THREE N2_B variants for mu >= 0.005 (only 2/18 N2_B wins, both at mu=0.002), because unshared spatial weights localize bit-flip damage to 1 window while shared-weight mutations corrupt all 4 windows.

### `[PARTIAL]` `N2_falsif_3_eigen_noisy_copy_ceiling` (`PRED_GATE2_NEURAL` / EXP_N2)
- **Pre-registered criterion**: Eigen Noisy-Copy Ceiling FALSIFIED if high-K unshared MLP (N2_C) maintains equal or higher retained functional bits than low-K weight-shared multi-channel NCA (N2_B) across intermediate-to-high copy noise rates mu.
- **Predicted**: `"NOT_FALSIFIED (N2_B retained bits > N2_C across intermediate-to-high mu)"`
- **Observed**: `{"full_ring_min_win_sum_N2B_beats_N2C": "18/18", "mean_window_C_sum_N2B_beats_N2C": "2/18", "mu_c_full_ring_N2B_beats_N2C": "1/3"}`
- **Root-cause diagnosis**: METRIC-DEPENDENT: NOT falsified under full-ring min-window viability (18/18 N2_B > N2_C across mu=0.002..0.06), but TRIGGERED under mean-window retained bits (N2_C > all N2_B for mu >= 0.005) and under 50%-retention mu_c for C_hidden in {2,4}.

### `[PARTIAL]` `N3B_dominant_converged_phases` (`PRED_GATE2_NEURAL` / EXP_N3)
- **Pre-registered criterion**: BPTT N3_B dominant converged active-control phases: ['P2_PERIODIC', 'P1_FIXED_MEM']
- **Predicted**: `["P2_PERIODIC", "P1_FIXED_MEM"]`
- **Observed**: `{"P0_frac": 0.2667, "P1_frac": 0.0667, "P2_frac": 0.6667, "ranked_converged_end_phases": [["P2_PERIODIC", 10], ["P0_TRIVIAL", 4], ["P1_FIXED_MEM", 1], ["P3_COMPLEX", 0], ["P4_CHAOTIC", 0]], "top2_observed": ["P2_PERIODIC", "P0_TRIVIAL"]}`
- **Root-cause diagnosis**: PARTIAL: P2_PERIODIC is overwhelmingly #1 (10/15 = 66.7%) and {P2, P1} account for 73.3% (11/15) with 0% P3/P4, but P0_TRIVIAL (4/15 = 26.7%) ranks #2 ahead of P1_FIXED_MEM (1/15 = 6.7%).

### `[FAIL]` `SYS01_regime_VariantB_m3_C_mem` (`PRED_GATE2_ANCHORS` / SYS_01 -> ANCHOR_3 (Toggle vs Repressilator))
- **Pre-registered criterion**: Variant_B (Repressilator) m=3 interval: C_mem in [0.0, 1.0]
- **Predicted**: `{"C_mem_bits": [0.0, 1.0]}`
- **Observed**: `{"observed_C_mem_m3": 1.128966}`
- **Root-cause diagnosis**: GENUINE INTERVAL MISS: Observed m=3 Repressilator C_mem = 1.1290 bits, exceeding upper bound 1.0000 by +0.1290 bits due to limit-cycle phase memory on fine 8-bin readout.

### `[FAIL]` `SYS02_regime_PartA_baseline_C_mem` (`PRED_GATE2_ANCHORS` / SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse))
- **Pre-registered criterion**: Part_A baseline (dim_Z>0) interval: C_mem in [0.5, 1.5]
- **Predicted**: `{"C_mem_bits": [0.5, 1.5]}`
- **Observed**: `{"observed_baseline_C_equi": 1.0, "observed_baseline_C_mem": 0.0}`
- **Root-cause diagnosis**: GENUINE INTERVAL MISS: Div III's fixed-morphology NCA acts as a pure homeostatic attractor on visible port Y (C_mem=0.000b, C_step_cond=2.000b, C_equi=1.000b), erasing visible transient kicks K back to target morphology rather than retaining visible C_mem in [0.5, 1.5].

### `[PARTIAL]` `SYS02_phase_classification` (`PRED_GATE2_ANCHORS` / SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse))
- **Pre-registered criterion**: Phase tags for Part A (baseline P1, ablation P0, transient P2) and Part B (P0 unanchored, P1 anchored)
- **Predicted**: `{"Part_A_ablation_dimZ_eq_0": "P0_TRIVIAL", "Part_A_baseline_dimZ_gt_0": "P1_FIXED_MEM", "Part_A_transient_repair_response": "P2_PERIODIC", "Part_B_Protocol_0_unanchored": "P0_TRIVIAL", "Part_B_Protocol_1_anchored": "P1_FIXED_MEM"}`
- **Observed**: `{"explicit_P0_P4_tags_emitted_by_div3": false, "functional_correspondence": {"Part_A_ablation_hole_fidelity": 0.4643, "Part_A_baseline_hole_fidelity": 0.9107, "Part_A_transient_P2_tested": false, "Part_B_P0_gen9_ppl": 53.241, "Part_B_P1_gen9_ppl": 38.843}}`
- **Root-cause diagnosis**: Div III did not run the Gate 1 P0..P4 categorical classifier on ANCHOR_5 and did not measure Part_A transient repair periodicity (P2_PERIODIC); steady-state functional behavior qualitatively aligns.

### `[FAIL]` `SYS03_COND06_C_mem_m1_interval` (`PRED_GATE2_ANCHORS` / SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration))
- **Pre-registered criterion**: COND_06: Persistent recut stochastic memory interval C_mem in [0.25, 1.00] bits
- **Predicted**: `{"predicted_C_mem_m1_interval": [0.25, 1.0]}`
- **Observed**: `{"cryptic_1H_recut_MI_bits": 0.102914, "test_c_baseline_w0_polarity_C_mem_bits": 1.0}`
- **Root-cause diagnosis**: GENUINE INTERVAL MISS ON COND_06 RECUT MI: Observed cryptic-1H differential recut memory MI = 0.1029 bits (above the 0.05b falsification floor, but below the predicted [0.25, 1.00] interval by -0.1471b due to ~20–24% stochastic 2H penetrance). Note that full axial polarity latching at w_clamp=0 in test_c is 1.0000b (inside [0.25, 1.0]).

### `[PARTIAL]` `SYS05_regime_overdrive_bit_intervals` (`PRED_GATE2_ANCHORS` / SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions))
- **Pre-registered criterion**: Secondary m=3 intervals: single-amp C_step_cond in [0.0, 0.6] & post-overdrive C_mem(A2) in [1.0, 2.5]
- **Predicted**: `{"after_A2_C_mem_new_A2_m3": [1.0, 2.5], "single_amp_C_step_cond_m3": [0.0, 0.6]}`
- **Observed**: `{"m_bits_evaluated": 2.0, "overdrive_C_step_cond_bits": 0.793181, "overdrive_C_step_rej_bits": 1.934913, "steady_state_A2_probe_jump": 0.3016}`
- **Root-cause diagnosis**: PARTIAL / SCALE MISMATCH: Div III evaluated test_a at m=2.0 bits (not m=3.0) and measured overdrive C_step_cond = 0.7932b (above 0.60b single-amp upper bound, though under active overdrive D with C_step_rej = 1.9349b) without separately reporting post-overdrive C_mem(A2) in bits (A2 memory confirmed qualitatively via probe jump +0.3016).

## 4. Full Itemized Scorecard — `PRED_GATE2_NEURAL` (Div II vs Div IV)

| Check ID | Group | Status | Criterion | Key Observed Value(s) | Notes |
|---|---|:---:|---|---|---|
| `N0_dead_rock_zero_bit` | MANDATORY_CONTROLS | **PASS** | All neural dead-rock controls obey C_mem, C_step_cond, C_equi <= 1e-9 | `{"audit_ok": true, "checked_count": 18, "max_c_equi": 0.0, "max_c_mem": 0.0, "max_c_step": 0.0, "max_leak_bits": 0.0}` | 6 unique dead-rock controls (18 nested records audited); exact 0.000 bits across all metrics. |
| `N0_identity_passthrough` | MANDATORY_CONTROLS | **PASS** | All 3 identity pass-through controls obey C_mem = 3.000 +/- 1e-6 and C_step_cond = 0.000 | `[{"C_equi": 0.0, "C_mem": 3.0, "C_step_cond": 0.0, "label": "N1_Identity_PassThrough"}, {"C_equi": 0.0, "C_mem": 3.0,...` | — |
| `N1_same_dimZ0_mem_only` | EXP_N1 | **PASS** | same_schedule N1_A (dim_Z=0) mem_only: C_mem in [2.0,3.0], C_step_cond<=0.05, I(D;Z/Y)=0, C_sum<=3.0 | `{"max_C_step_cond": 0.0, "max_C_sum": 3.0, "max_I_D_Z_given_Ydist": 0.0, "mean_C_mem": 3.0, "n": 5, "n_simplex_violat...` | — |
| `N1_same_dimZ0_step_only` | EXP_N1 | **PASS** | same_schedule N1_A (dim_Z=0) step_only: C_mem in [0,0.25], C_step_cond<=0.05 (passive clamping gated out) | `{"max_C_step_cond": 0.0, "max_C_sum": 0.0, "max_I_D_Z_given_Ydist": 0.0, "mean_C_mem": 0.0, "mean_C_step_rej_raw": 3....` | Raw C_step_rej=3.000b was pure passive clamping and strictly zeroed by conditional Ashby gate I(D;Z/Y)=0.000b. |
| `N1_same_dimZ0_joint_pareto` | EXP_N1 | **PASS** | same_schedule N1_A (dim_Z=0) joint Pareto: all lambdas C_step_cond<=0.05, C_sum<=3.0 | `{"max_C_step_cond": 0.0, "max_C_sum": 3.0, "n": 35, "n_simplex_violated": 0}` | — |
| `N1_same_dimZ4_mem_only` | EXP_N1 | **PASS** | same_schedule N1_B (dim_Z=4) mem_only intervals: C_mem [2,3], C_step_cond [0,0.5], C_sum [2,3.0824] | `{"mean_C_mem": 3.0, "mean_C_step_cond": 0.0, "mean_C_sum": 3.0, "n": 5}` | — |
| `N1_same_dimZ4_step_only` | EXP_N1 | **PASS** | same_schedule N1_B (dim_Z=4) step_only intervals & active Ashby sink advantage over dim_Z=0 | `{"beats_dimZ0_C_step_cond": true, "mean_C_mem": 0.0, "mean_C_step_cond": 3.0, "mean_C_step_rej": 3.0, "mean_C_sum": 3...` | — |
| `N1_same_dimZ4_joint_simplex_ceiling` | EXP_N1 | **PASS** | same_schedule N1_B joint Pareto: max C_sum <= 3.082408 and mean margin >= -0.082408 | `{"joint_max_C_sum": 3.0, "mean_simplex_margin_joint": 0.167595, "min_simplex_margin_joint": 0.0, "n_joint": 35}` | — |
| `N1_same_dimZ4_pareto_rho` | EXP_N1 | **PASS** | same_schedule N1_B Pareto Spearman rho(C_mem, C_step_cond) <= -0.3 | `{"pearson_r": -0.9665, "spearman_rho": -0.9998}` | — |
| `N1_same_universal_simplex_ceiling` | EXP_N1 | **PASS** | Universal same_schedule simplex ceiling across ALL 90 runs (dim_Z=0 & dim_Z=4): max C_sum <= 3.082408 (hard <= 3.15) | `{"global_max_C_sum": 3.0, "n_exceed_3_000": 0, "n_exceed_3_0824": 0, "n_exceed_3_15": 0, "total_same_schedule_runs": 90}` | Exact global maximum across all 90 same-schedule runs = 3.0000 bits (0/90 breaches). |
| `N1_dual_dimZ0_no_breach` | EXP_N1 | **PASS** | dual_schedule N1_A (dim_Z=0): C_step_cond<=0.05, max C_sum<=3.0, cannot breach 3-bit simplex | `{"max_C_step_cond": 0.0, "max_C_sum": 3.0, "max_I_D_Z_given_Ydist": 0.0, "n_breach_3_0824": 0, "n_runs": 45}` | — |
| `N1_dual_dimZ4_breach_and_interval` | EXP_N1 | **PASS** | dual_schedule N1_B (dim_Z=4): breaches 3.0824b with max C_sum in [3.5, 6.0] | `{"breach_3_0824_frac": 0.8667, "joint_breach_3_0824_frac": 0.9714, "joint_max_C_sum": 6.0, "joint_mean_C_sum": 5.4551...` | — |
| `N1_dual_dimZ4_simultaneous_joint` | EXP_N1 | **PASS** | dual_schedule N1_B joint Pareto achieves simultaneous C_mem>=1.5, C_step_cond>=1.5, I(D;Z/Y)>=1.5 | `{"lambda_0_50_mean_C_mem": 2.9586, "lambda_0_50_mean_C_step_cond": 2.9737, "lambda_0_50_mean_I_D_Z_given_Ydist": 2.97...` | — |
| `N1_dual_minus_same_gap` | EXP_N1 | **PASS** | N1_B strict gap: max_C_sum(dual_schedule) - max_C_sum(same_schedule) >= 0.4 bits | `{"dual_max_C_sum": 6.0, "gap_bits": 3.0, "same_max_C_sum": 3.0}` | — |
| `N1_falsif_1_same_schedule_simplex` | EXP_N1 | **PASS** | LAW-1 FALSIFIED if ANY same_schedule trained model (dim_Z=0 or dim_Z=4) on balanced backgrounds achieves C_mem + C_step_cond > 3.15 bits (exceeding exact 3.0824b surrogate bound + 0.07b finite-sample margin). | `{"global_max_same_schedule_C_sum": 3.0}` | — |
| `N1_falsif_2_ashby_sink_variety` | EXP_N1 | **PASS** | Ashby Sink Variety FALSIFIED if dim_Z=0 achieves C_step_cond > 0.05 bits under conditional gating I(D; Z / Y_dist). | `{"dimZ0_global_max_C_step_cond": 0.0}` | — |
| `N1_falsif_3_dual_schedule_state_tax` | EXP_N1 | **PASS** | Dual-Schedule State Tax FALSIFIED if dim_Z=0 breaches 3.0824 bits under dual_schedule OR if dim_Z=4 fails to exceed 3.0824 bits (max C_mem + C_step_cond <= 3.0824) across all joint_multitask_pareto lambdas and seeds under dual_schedule. | `{"dimZ0_dual_max_C_sum": 3.0, "dimZ4_dual_joint_max_C_sum": 6.0}` | — |
| `N2_A_bit_tax_and_C_sum` | EXP_N2 | **PASS** | N2_A strict tiled 1ch NCA: delta_K_chan=0, delta_K_hetero=0, max C_sum <= 3.082408 | `{"delta_K_chan_bits": 0, "delta_K_hetero_bits": 0, "float_max_C_sum": 2.3899}` | — |
| `N2_A_interior_exclusion` | EXP_N2 | **PASS** | N2_A full-symmetry exclusion: ge05<=0.25, ge10<=0.05, mean min(C_step_cond, C_mem) in [0, 0.45] | `{"float_mean_C_mem": 2.1377, "float_mean_C_step_cond": 0.0, "float_mean_min_coex": 0.0, "interior_coexistence_ge05_fr...` | Exact 0.000 bits conditional step rejection and 0% coexistence across all 5 seeds. |
| `N2_B_bit_tax_and_gain_over_N2A` | EXP_N2 | **PASS** | N2_B multi-channel NCA: delta_K_chan>0, delta_K_hetero=0, all C_hidden beat N2_A on mean min_coex | `{"N2_A_mean_min": 0.0, "ch1": {"delta_K_chan": 100, "mean_min": 1.039}, "ch2": {"delta_K_chan": 200, "mean_min": 2.71...` | All C_hidden strictly beat N2_A (0.000); ordering among N2_B is ch2 (2.718) > ch4 (2.348) > ch1 (1.039) > N2_A (0.000). |
| `N2_B_coex_ge05_at_ch_ge_2` | EXP_N2 | **PASS** | N2_B (C_hidden >= 2): interior_coexistence_ge05_frac >= 0.60 | `{"ch2_ge05_frac": 1.0, "ch4_ge05_frac": 1.0}` | — |
| `N2_B_coex_ge10_at_ch_4` | EXP_N2 | **PASS** | N2_B (C_hidden = 4): interior_coexistence_ge10_frac >= 0.40 | `{"ch1_ge10_frac": 0.6, "ch2_ge10_frac": 1.0, "ch4_ge10_frac": 1.0}` | — |
| `N2_B_C_sum_max_bound_same_schedule` | EXP_N2 | **FAIL** | N2_B pre-registered same-schedule ceiling: max(C_mem + C_step_cond) <= 3.082408 | `{"ch1_float_max_C_sum": 4.4744, "ch2_float_max_C_sum": 5.8559, "ch4_float_max_C_sum": 5.9672}` | PROTOCOL MISMATCH (NOT a LAW-1 same-schedule violation): Div II pre-registered EXP_N2 assuming same-schedule evaluation (<= 3.0824b), whereas Div IV implemented dual-schedule perturbation inside _n2_eval_ring (d_kick 1-shot at t=1 vs d_step 3-shot at t=1,3,5 over T=6), enabling orthogonal hidden channels in N2_B to reach 4.47–5.97 bits. Marked strict FAIL against the pre-registered numerical bound. |
| `N2_B_ch_ge_2_mean_min_interval` | EXP_N2 | **FAIL** | N2_B (C_hidden >= 2): mean min(C_step_cond, C_mem) in [0.55, 1.50] | `{"ch2_mean_min": 2.7184, "ch4_mean_min": 2.3484}` | Exceeded upper bound 1.50 bits (ch2=2.7184, ch4=2.3484) due to dual-schedule evaluation in _n2_eval_ring. |
| `N2_B_ch_4_mean_min_interval` | EXP_N2 | **FAIL** | N2_B (C_hidden = 4): mean min(C_step_cond, C_mem) in [0.80, 1.50] | `{"ch4_mean_min": 2.3484}` | Exceeded upper bound 1.50 bits (observed 2.3484) due to dual-schedule evaluation in _n2_eval_ring. |
| `N2_C_bit_tax_and_C_sum` | EXP_N2 | **PASS** | N2_C unshared MLP: delta_K_chan=0, delta_K_hetero>0, max C_sum <= 3.082408 | `{"delta_K_chan_bits": 0, "delta_K_hetero_bits": 1860, "float_max_C_sum": 2.7655}` | — |
| `N2_C_coex_ge05_min` | EXP_N2 | **FAIL** | N2_C unshared MLP: interior_coexistence_ge05_frac >= 0.60 | `{"observed_ge05_frac": 0.2, "seeds_passing": "1/5"}` | GENUINE PREDICTIVE MISS: Without local hidden channels (dim_Z=0), BPTT on 496 unshared parameters only achieved >=0.5b coexistence on 1/5 seeds (20% vs >=60% predicted). |
| `N2_C_coex_ge10_min` | EXP_N2 | **FAIL** | N2_C unshared MLP: interior_coexistence_ge10_frac >= 0.20 | `{"observed_ge10_frac": 0.0, "seeds_passing": "0/5"}` | GENUINE PREDICTIVE MISS: 0/5 seeds reached >=1.0b coexistence (max min_coex across seeds = 0.6436b). |
| `N2_C_mean_min_interval` | EXP_N2 | **FAIL** | N2_C unshared MLP: mean min(C_step_cond, C_mem) in [0.60, 1.50] | `{"float_max_min_coex": 0.6436, "float_mean_min_coex": 0.2944}` | GENUINE PREDICTIVE MISS: Observed mean min_coex = 0.2944b (below 0.60b lower bound). Spatial heterogeneity without orthogonal hidden channels proved much harder for BPTT than Div II estimated. |
| `N2_interior_ordering_at_mu0` | EXP_N2 | **PASS** | mean_min(N2_B_C4) > mean_min(N2_A) AND mean_min(N2_C) > mean_min(N2_A) | `{"N2_A": 0.0, "N2_B_C4": 2.3484, "N2_C": 0.2944}` | — |
| `N2_partB_complexity_ordering_and_ratio` | EXP_N2 | **PASS** | K_eff(N2_A) < K_eff(N2_B) << K_eff(N2_C) and params(N2_C)/params(N2_A) >= 8.0 | `{"k_4bit_bits": {"N2_A": 124, "N2_B_ch1": 224, "N2_B_ch2": 324, "N2_B_ch4": 524, "N2_C": 1984}, "k_eff_lz_bits": {"N2...` | — |
| `N2_partB_mu_c_ordering` | EXP_N2 | **PARTIAL** | Eigen critical noise threshold: mu_c(N2_B_tiled_multich_nca) > mu_c(N2_C_unshared_per_site_mlp) | `{"N2_B_variants_beating_N2_C_full_ring": "1/3", "N2_B_variants_beating_N2_C_intact_all_ring": "1/3", "N2_B_variants_b...` | PARTIAL: Only N2_B_ch1 (0.00636) exceeds N2_C (0.00268 full-ring / 0.00472 mean-window) across all 3 mu_c definitions; N2_B_ch2 (0.00159) and N2_B_ch4 (0.00174) have LOWER fractional 50%-retention mu_c than N2_C because their delicate multi-channel active feedback loops lose >50% of their higher mu=0 dual-schedule baseline faster per bit flip. |
| `N2_partB_retained_bits_mu_gt_0` | EXP_N2 | **PARTIAL** | Eigen survival ordering (mu > 0): retained_bits(N2_B) > retained_bits(N2_C) | `{"full_ring_min_win_sum_wins": "18/18", "mean_window_C_sum_wins": "2/18", "per_mu_bits": {"mu=0.002": {"N2_B_ch1_full...` | PARTIAL / METRIC-DEPENDENT: On full-ring organismal viability (mean_min_win_sum, requiring all 4 disjoint windows to survive), N2_B strictly beats N2_C in 18/18 comparisons across mu in [0.002..0.06]. However, on average single-window retained bits (mean_C_sum), N2_C beats ALL THREE N2_B variants for mu >= 0.005 (only 2/18 N2_B wins, both at mu=0.002), because unshared spatial weights localize bit-flip damage to 1 window while shared-weight mutations corrupt all 4 windows. |
| `N2_falsif_1_law2_full_symmetry` | EXP_N2 | **PASS** | Sharpened LAW-2 FALSIFIED if strict 1-channel tiled NCA (N2_A) matches or exceeds N2_B(C_hidden=4) in interior coexistence (mean min(C_step_cond, C_mem) of N2_A >= 0.85 * N2_B_C4) OR achieves interior_coexistence_ge10_frac > 0.20 on balanced backgrounds under conditional Ashby gating. | `{"0.85_x_N2_B_C4": 1.9961, "N2_A_ge10_frac": 0.0, "N2_A_mean_min": 0.0}` | — |
| `N2_falsif_2_channel_tax_unlock` | EXP_N2 | **PASS** | Channel-Tax Unlock FALSIFIED if N2_B(C_hidden=4) fails to achieve interior_coexistence_ge05_frac >= 0.40 or fails to exceed N2_A on mean min(C_step_cond, C_mem). | `{"N2_A_mean_min": 0.0, "N2_B_C4_ge05_frac": 1.0, "N2_B_C4_mean_min": 2.3484}` | Not falsified (100% ge05 coexistence; noting dual-schedule protocol in _n2_eval_ring). |
| `N2_falsif_3_eigen_noisy_copy_ceiling` | EXP_N2 | **PARTIAL** | Eigen Noisy-Copy Ceiling FALSIFIED if high-K unshared MLP (N2_C) maintains equal or higher retained functional bits than low-K weight-shared multi-channel NCA (N2_B) across intermediate-to-high copy noise rates mu. | `{"full_ring_min_win_sum_N2B_beats_N2C": "18/18", "mean_window_C_sum_N2B_beats_N2C": "2/18", "mu_c_full_ring_N2B_beats...` | METRIC-DEPENDENT: NOT falsified under full-ring min-window viability (18/18 N2_B > N2_C across mu=0.002..0.06), but TRIGGERED under mean-window retained bits (N2_C > all N2_B for mu >= 0.005) and under 50%-retention mu_c for C_hidden in {2,4}. |
| `N3A_diag_self_loop_continuity` | EXP_N3 | **PASS** | Primary V5 diagonal lifts: mean > 0 and >= 4/5 positive | `{"diag_lifts": [1.063235, 3.14391, 1.211165, 1.895194, 2.473055], "mean_diag_lift": 1.957312, "n_positive_out_of_5": 5}` | — |
| `N3A_bifurcation_P3_P4_hub` | EXP_N3 | **PASS** | Primary V5 active hub: L(P3->P4)>0, L(P4->P3)>0, mean >= 0.30 | `{"L_P3_to_P4": 0.9502, "L_P4_to_P3": 1.1894, "mean_L_P3P4": 1.0698}` | — |
| `N3A_bifurcation_P1_chasm` | EXP_N3 | **PASS** | Primary V5 P1-chasm: mean L(P1<->{P2,P3,P4}) <= -0.25 and >= 5/6 negative edges | `{"edges_P1_to_from_P2P3P4": {"L_P1_to_P2": -1.6853, "L_P1_to_P3": -1.35, "L_P1_to_P4": -0.271, "L_P2_to_P1": -0.8684,...` | — |
| `N3A_xform_r_vs_ECA` | EXP_N3 | **PASS** | Primary V5 off-diag 20-entry lift r(NEURAL, ECA) >= 0.35 and in [0.4, 0.85] | `{"exact_mantel_p": 0.083333, "p_perm_greater": 0.036793, "p_perm_twosided": 0.072186, "pearson_r": 0.4154, "spearman_...` | — |
| `N3A_xform_r_vs_KBN` | EXP_N3 | **PASS** | Primary V5 off-diag 20-entry lift r(NEURAL, KBN) >= 0.35 and in [0.4, 0.85] | `{"exact_mantel_p": 0.008333, "p_perm_greater": 0.0002, "p_perm_twosided": 0.0002, "pearson_r": 0.7917, "spearman_rho"...` | — |
| `N3A_xform_r_vs_TM` | EXP_N3 | **PASS** | Primary V5 off-diag 20-entry lift r(NEURAL, TM) >= 0.35 and in [0.4, 0.85] | `{"exact_mantel_p": 0.033333, "p_perm_greater": 0.0004, "p_perm_twosided": 0.0004, "pearson_r": 0.7321, "spearman_rho"...` | — |
| `N3A_xform_significance_counts` | EXP_N3 | **PASS** | Primary V5 significance: >= 3/3 p_perm < 0.05 AND >= 2/3 exact Mantel p <= 0.05 | `{"by_pair": {"ECA": {"p_mantel": 0.083333, "p_perm_greater": 0.036793, "p_perm_twosided": 0.072186}, "KBN": {"p_mante...` | Directional one-sided p_perm < 0.05 holds for 3/3 (ECA=0.0368, KBN=0.0002, TM=0.0004); two-sided ECA is 0.0722. Exact Mantel <= 0.05 holds for 2/3 (KBN=0.0083, TM=0.0333, ECA=0.0833). |
| `N3A_beyond_1d_walk_partial_residual` | EXP_N3 | **PASS** | Primary V5 beyond-1D-walk partial r > 0 vs all 3 core universes, mean >= 0.25, >= 2/3 p_perm < 0.05 | `{"mean_partial_r_v5": 0.4847, "p_perm_lt_005_count": "2/3", "p_perm_partial_by_pair": {"ECA": 0.24835, "KBN": 0.0008,...` | Secondary fixed_threshold diagnostic matches note: raw r>0 (3/3), P3<->P4 positive, P1-chasm mean -1.2381, mean partial r=0.4107 < V5 0.4847. |
| `N3B_chaotic_P4_at_convergence` | EXP_N3 | **PASS** | BPTT N3_B: chaotic P4_CHAOTIC fraction at convergence <= 0.25 | `{"all_30_end_P4_frac": 0.0, "converged_P4_frac": 0.0, "converged_end_phase_counts_v5": {"P0_TRIVIAL": 4, "P1_FIXED_ME...` | — |
| `N3B_dominant_converged_phases` | EXP_N3 | **PARTIAL** | BPTT N3_B dominant converged active-control phases: ['P2_PERIODIC', 'P1_FIXED_MEM'] | `{"P0_frac": 0.2667, "P1_frac": 0.0667, "P2_frac": 0.6667, "ranked_converged_end_phases": [["P2_PERIODIC", 10], ["P0_T...` | PARTIAL: P2_PERIODIC is overwhelmingly #1 (10/15 = 66.7%) and {P2, P1} account for 73.3% (11/15) with 0% P3/P4, but P0_TRIVIAL (4/15 = 26.7%) ranks #2 ahead of P1_FIXED_MEM (1/15 = 6.7%). |
| `N3B_direct_P0P1_to_P3_jump_rate` | EXP_N3 | **PASS** | BPTT N3_B direct P0/P1 -> P3 jump rate <= 0.35 | `{"counts": {"n_direct_to_P3": 4, "n_direct_to_P3_or_P4": 6, "n_frozen_reached_active": 25}, "direct_P0P1_to_P3_or_P4_...` | — |
| `N3B_stepping_stone_via_P2` | EXP_N3 | **PASS** | BPTT N3_B cross-chasm via P2 >= 0.60 and exceeds direct P0/P1 -> P3/P4 | `{"P2_stepping_stone_rate_into_active": 0.76, "checkpoint_edges_frozen_to_P2": 54, "checkpoint_edges_frozen_to_P3P4": ...` | Passes strongly on frozen->active cross-chasm entries (19/25 = 76.0% via P2 vs 6/25 = 24.0% direct to P3/P4; 54 vs 6 checkpoint edges = 90.0% via P2; 100% of converged trajectories stayed in P0/P1/P2). Explicit caveat: among the 7 unconverged random-init trajectories that transiently touched P3/P4, 6/7 jumped directly P0->P3/P4 and only 1/7 entered P3/P4 via P2. |
| `N3_falsif_1_xform_alignment` | EXP_N3 | **PASS** | LAW-3 Cross-Formalism Alignment FALSIFIED if under scale_free_quantile calibration, mean off-diagonal 20-entry lift correlation with Gate 1 (ECA, KBN, TM) is < 0.35 OR fewer than 2/3 pairs achieve p_perm < 0.05. | `{"mean_off_diag_r": 0.6464, "p_perm_lt_005_count": "3/3"}` | — |
| `N3_falsif_2_bifurcation_geometry` | EXP_N3 | **PASS** | LAW-3 Bifurcation Geometry FALSIFIED if under scale_free_quantile calibration, L(P3->P4) <= 0 OR L(P4->P3) <= 0 OR mean P1-chasm lift >= 0. | `{"L_P3_to_P4": 0.9502, "L_P4_to_P3": 1.1894, "mean_P1_chasm_6edges": -1.2856}` | — |
| `N3_falsif_3_non1d_residual` | EXP_N3 | **PASS** | LAW-3 Non-1D Residual FALSIFIED if under scale_free_quantile calibration, partial r beyond best-fit 1D Gaussian walk is <= 0 against more than 1/3 Gate 1 core universes. | `{"partial_r_by_pair": {"ECA": 0.1654, "KBN": 0.7018, "TM": 0.587}, "partial_r_nonpositive_count": "0/3"}` | — |
| `N3_falsif_4_bptt_stepping_stone` | EXP_N3 | **PASS** | BPTT Stepping-Stone Hypothesis FALSIFIED if cross-chasm BPTT trajectories jump directly P0/P1 -> P3/P4 more frequently than traversing P2_PERIODIC. | `{"P2_stepping_stone_rate": 0.76, "direct_P0P1_to_P3_or_P4_rate": 0.24}` | Not falsified on cross-chasm active entries (76% > 24%) and transitions (54 > 6); subset caveat noted above. |

## 5. Full Itemized Scorecard — `PRED_GATE2_ANCHORS` (Div II Blind vs Div III)

| Check ID | Group | Status | Criterion | Key Observed Value(s) | Notes |
|---|---|:---:|---|---|---|
| `A0_dead_rock_all_5_anchors` | MANDATORY_CONTROLS | **PASS** | All 5 anchor mechanistic-twin dead-rock controls obey C_mem, C_step_cond, C_equi <= 1e-9 | `{"checked_count": 5, "max_c_equi": 0.0, "max_c_mem": 0.0, "max_c_step": 0.0, "max_leak_bits": 0.0, "ok": true}` | — |
| `SYS01_COND01_phases` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | **PASS** | COND_01: Variant_A (N=2 Toggle)=P1_FIXED_MEM, Variant_B (N=3 Repressilator)=P2_PERIODIC | `{"Variant_A_Toggle": {"activity": 0.0, "d2_derrida": 0.0, "d4_lz_ratio": 0.0247, "h_ic": 0.3266, "phase": "P1_FIXED_M...` | — |
| `SYS01_COND02_simplex` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | **PASS** | COND_02: Same-schedule simplex obeyed on m=1 (<=1.05) and m=3 (<=3.15) for both variants | `{"Repressilator_m1_sum": 0.300296, "Repressilator_m3_sum": 1.520782, "Toggle_m1_sum": 1.0, "Toggle_m3_sum": 1.0}` | — |
| `SYS01_COND02_m1_ordering_and_bounds` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | **PASS** | COND_02: m=1 Toggle C_mem >= 0.70, Repressilator C_mem <= 0.40, Toggle > Repressilator | `{"Repressilator_m1_C_mem": 0.0, "Toggle_m1_C_mem": 1.0, "note_m3_fine": {"Repressilator_m3_C_mem": 1.128966, "Toggle_...` | Binary m=1 ordering holds cleanly (1.000 > 0.000). Note: on fine m=3 phase-sensitive readout, Repressilator (1.1290b) slightly exceeds Toggle (1.0000b). |
| `SYS01_regime_VariantA_m1` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | **PASS** | Variant_A (Toggle) m=1 intervals: C_mem in [0.8, 1.0], C_step_cond in [0.0, 0.2] | `{"c_mem": 1.0, "c_step_cond": 0.0, "c_step_rej": 0.0, "i_d_z_given_y": 0.581179, "obeys_law1": true, "simplex_sum": 1.0}` | — |
| `SYS01_regime_VariantA_m3` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | **PASS** | Variant_A (Toggle) m=3 intervals: C_mem in [0.8, 1.2], C_step_cond in [0.0, 0.5] | `{"c_mem": 1.0, "c_step_cond": 0.0, "c_step_rej": 0.0, "i_d_z_given_y": 1.0, "obeys_law1": true, "simplex_sum": 1.0}` | — |
| `SYS01_regime_VariantB_m1` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | **PASS** | Variant_B (Repressilator) m=1 intervals: C_mem in [0.0, 0.35], C_step_cond in [0.0, 0.65] | `{"c_mem": 0.0, "c_step_cond": 0.300296, "c_step_rej": 0.300296, "i_d_z_given_y": 0.605518, "obeys_law1": true, "simpl...` | — |
| `SYS01_regime_VariantB_m3_C_mem` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | **FAIL** | Variant_B (Repressilator) m=3 interval: C_mem in [0.0, 1.0] | `{"observed_C_mem_m3": 1.128966}` | GENUINE INTERVAL MISS: Observed m=3 Repressilator C_mem = 1.1290 bits, exceeding upper bound 1.0000 by +0.1290 bits due to limit-cycle phase memory on fine 8-bin readout. |
| `SYS01_regime_VariantB_m3_C_step_cond` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | **PASS** | Variant_B (Repressilator) m=3 interval: C_step_cond in [0.1, 1.5] | `{"observed_C_step_cond_m3": 0.391817}` | — |
| `SYS01_hidden_sink_Z_required` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | **PASS** | Orthogonal ring nodes Z required (I(D;Z/Y) > 0 vs zero-promoter dead-rock = 0) | `{"Repressilator_m1_I_D_Z_given_Y": 0.605518, "Repressilator_m3_I_D_Z_given_Y": 1.119292, "Toggle_m1_I_D_Z_given_Y": 0...` | — |
| `SYS01_COND03_1edit_cliff_and_bell` | SYS_01 -> ANCHOR_3 (Toggle vs Repressilator) | **PASS** | COND_03: Local parameter edits preserve phase; parity flip jumps P1<->P2 chasm; zero Bell violation | `{"Repressilator_local_preserved": "30/30 (0 crossings)", "Toggle_local_preserved": "20/20 (0 crossings)", "bell_test_...` | — |
| `SYS02_COND04_simplex` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | **PASS** | COND_04: Part A visible port Y obeys same-schedule simplex | `{"ablation_sum_m2": 1.0, "baseline_sum_m2": 2.0, "obeys_law1_m2": true}` | Div III evaluated Part A visible port on m=2.0 bits (blind packet stated m=3.0); both baseline (2.000<=2.0) and ablation (1.000<=2.0) strictly obey LAW-1. |
| `SYS02_COND04_ablation_recovery_cliff` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | **PASS** | COND_04: dim_Z>0 beats dim_Z=0 on hole recovery (ratio<0.85) & C_step_cond (>=1.0 vs <=0.4) | `{"ablation_C_step_cond": 0.0, "ablation_hole_fidelity": 0.4643, "ablation_over_baseline_ratio": 0.5098, "baseline_C_s...` | — |
| `SYS02_COND04_hidden_sink_Z_and_law2` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | **PASS** | COND_04: Orthogonal hidden channels Z required (I(D;Z/Y)>=0.5 baseline vs 0 ablation; 0/64 1ch 2D interior) | `{"ablation_I_D_Z_given_Y": 0.0, "baseline_I_D_Z_given_Y": 2.0, "law2_1ch_2d_interior_ge05": "0/64", "law2_1ch_2d_max_...` | — |
| `SYS02_regime_PartA_baseline_C_mem` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | **FAIL** | Part_A baseline (dim_Z>0) interval: C_mem in [0.5, 1.5] | `{"observed_baseline_C_equi": 1.0, "observed_baseline_C_mem": 0.0}` | GENUINE INTERVAL MISS: Div III's fixed-morphology NCA acts as a pure homeostatic attractor on visible port Y (C_mem=0.000b, C_step_cond=2.000b, C_equi=1.000b), erasing visible transient kicks K back to target morphology rather than retaining visible C_mem in [0.5, 1.5]. |
| `SYS02_regime_PartA_baseline_C_step_cond` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | **PASS** | Part_A baseline (dim_Z>0) interval: C_step_cond in [1.0, 2.5] | `{"observed_baseline_C_step_cond": 2.0}` | — |
| `SYS02_regime_PartA_ablation_intervals` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | **PASS** | Part_A ablation (dim_Z=0): C_mem in [0.0, 1.5], C_step_cond in [0.0, 0.4], I(D;Z/Y)=0.0 | `{"c_mem": 1.0, "c_step_cond": 0.0, "c_step_rej": 0.0, "i_d_z_given_y": 0.0, "obeys_law1_m2": true, "simplex_sum": 1.0}` | — |
| `SYS02_phase_classification` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | **PARTIAL** | Phase tags for Part A (baseline P1, ablation P0, transient P2) and Part B (P0 unanchored, P1 anchored) | `{"explicit_P0_P4_tags_emitted_by_div3": false, "functional_correspondence": {"Part_A_ablation_hole_fidelity": 0.4643,...` | Div III did not run the Gate 1 P0..P4 categorical classifier on ANCHOR_5 and did not measure Part_A transient repair periodicity (P2_PERIODIC); steady-state functional behavior qualitatively aligns. |
| `SYS02_COND05_Protocol0_monotonic_collapse` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | **PASS** | COND_05: Protocol_0 (0% external anchor) exhibits strictly monotonic increasing distributional divergence | `{"eigen_exponential_R2": 0.8492, "published_gen0_to_gen9_ppl": [34.0, 53.0], "strictly_increasing_all_steps_G0_to_G9"...` | — |
| `SYS02_COND05_Protocol1_attenuated_and_ordering` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | **PASS** | COND_05: Protocol_1 (10% real anchor) strongly attenuates drift and P0 > P1 for all t >= 1 | `{"P0_gt_P1_all_generations_1_to_9": true, "published_gen9_10pct_ppl": 37.0, "twin_gen9_10pct_kl_bits": 0.19211, "twin...` | — |
| `SYS02_COND05_ratio_and_bell` | SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse) | **PASS** | COND_05: Final divergence ratio P0/P1 >= 1.25 and zero Bell violation | `{"bell_test_violation": false, "published_PPL_ratio": 1.4324, "twin_KL_ratio": 3.3673, "twin_PPL_ratio": 1.3707}` | — |
| `SYS03_COND06_dimZ0_zero_retention` | SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration) | **PASS** | COND_06: Memoryless dim_Z=0 cannot retain altered macro-outcomes across baseline resets (MI=0) | `{"dim_Z_eq_0_cryptic_1H_recut1_2H_pct": 0.47, "dim_Z_eq_0_cryptic_recut_memory_MI_bits": 0.0}` | — |
| `SYS03_COND06_hidden_field_Z_persistence` | SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration) | **PASS** | COND_06: Continuous 2D hidden field Z retains persistent stochastic recut memory (MI >= 0.05b falsification floor) | `{"published_empirical": "Both 2H worms and morphologically normal cryptic 1H worms retain persistent altered regenera...` | — |
| `SYS03_COND06_C_mem_m1_interval` | SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration) | **FAIL** | COND_06: Persistent recut stochastic memory interval C_mem in [0.25, 1.00] bits | `{"cryptic_1H_recut_MI_bits": 0.102914, "test_c_baseline_w0_polarity_C_mem_bits": 1.0}` | GENUINE INTERVAL MISS ON COND_06 RECUT MI: Observed cryptic-1H differential recut memory MI = 0.1029 bits (above the 0.05b falsification floor, but below the predicted [0.25, 1.00] interval by -0.1471b due to ~20–24% stochastic 2H penetrance). Note that full axial polarity latching at w_clamp=0 in test_c is 1.0000b (inside [0.25, 1.0]). |
| `SYS03_COND06_simplex_m1` | SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration) | **PASS** | COND_06: m=1 binary macro readout obeys C_mem + C_step_cond <= 1.0 (falsification > 1.05) | `{"all_points_obey_simplex": true, "max_c_mem_plus_c_step_cond": 1.0, "n_clamp_points": 5}` | — |
| `SYS03_COND07_percolation_cliff_direction` | SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration) | **PASS** | COND_07: Decreasing active coupling causes sharp nonlinear drop in global coordination across 2D percolation window | `{"i_digital_at_p_0_20": 0.0, "i_digital_at_p_0_50": 0.015, "i_digital_at_p_0_60": 0.3681, "i_digital_at_p_0_65": 0.79...` | — |
| `SYS03_COND07_critical_coupling_band` | SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration) | **PASS** | COND_07: 2D critical active coupling fraction p_c in [0.40, 0.65] | `{"fc_uncoupling_theory": 0.4073, "pc_active_coupling_theory_1_minus_fc": 0.5927, "pc_empirical_50pct_crossing": 0.6153}` | Sign convention verified: Div III sweeps uncoupling fraction f (f_c=0.4073), so active coupling fraction p_c = 1 - f_c = 0.5927, squarely inside [0.40, 0.65]. |
| `SYS03_COND07_phases` | SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration) | **PASS** | COND_07: Above p_c (f<f_c) = P1_FIXED_MEM; below p_c (f>f_c) = P0_TRIVIAL | `{"phase_above_fc_low_coupling": "P0_TRIVIAL", "phase_below_fc_high_coupling": "P1_FIXED_MEM"}` | — |
| `SYS03_COND07_bell_test` | SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration) | **PASS** | COND_07: Zero empirical Bell-test violation | `{"bell_test_violation": false, "explanation": "Durant et al. (2017) and Oviedo et al. (2010) strictly obey LAW-1 and ...` | — |
| `SYS04_COND08_simplex_m3` | SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback) | **PASS** | COND_08: Intact controller obeys m=3.0 simplex (C_mem + C_step_cond <= 3.0, falsif > 3.15) | `{"wt_tiny_leak_sum": 2.975958, "wt_zero_leak_sum": 3.0}` | — |
| `SYS04_COND08_intact_C_mem` | SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback) | **PASS** | COND_08: Intact zero-leak controller C_mem in [0.0, 0.25] | `{"wt_tiny_leak_C_mem": 0.0, "wt_zero_leak_C_mem": 0.0}` | — |
| `SYS04_COND08_intact_C_step_cond` | SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback) | **PASS** | COND_08: Intact zero-leak controller C_step_cond & C_step_rej in [2.5, 3.0] | `{"wt_tiny_leak": {"C_step_cond": 2.975958, "C_step_rej": 2.975958}, "wt_zero_leak": {"C_step_cond": 3.0, "C_step_rej"...` | — |
| `SYS04_COND08_ashby_sink_Z` | SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback) | **PASS** | COND_08: Conditional Ashby sink I(D;Z/Y_dist) in [2.5, 3.0] (>= 2.0b, full 3.0b sink variety) | `{"wt_tiny_leak_I_D_Z_given_Y": 3.0, "wt_zero_leak_I_D_Z_given_Y": 3.0}` | — |
| `SYS04_COND08_phase_autonomous_Y` | SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback) | **PASS** | COND_08: Intact autonomous fixed-drive output Y phase = P0_TRIVIAL (unique fixed point) | `{"C_mem": 0.0, "explicit_phase_tag_emitted_by_div3": false, "inferred_phase": "P0_TRIVIAL", "steady_state_activity_un...` | Div III did not emit an explicit string phase tag for ANCHOR_2, but exact unique fixed point a*=0.3333 with C_mem=0.000 mathematically places fixed-drive autonomous Y in P0_TRIVIAL. |
| `SYS04_COND09_feedback_cut_1edit_cliff` | SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback) | **PASS** | COND_09: 1-edit feedback cut collapses C_step_cond to <=0.25 ([0, 0.15]) with sharp cliff | `{"cliff_drop_bits": 3.0, "delta_CheB_CheR_C_step_cond": 0.0, "delta_CheB_CheR_precision": 0.0, "leaky_proportional_C_...` | — |
| `SYS04_COND09_kZ_2decade_precision_invariant` | SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback) | **PASS** | COND_09: 2-decade k_Z (CheR) sweep maintains invariant precision with min C_step_cond >= 2.4 | `{"published_wt_precision": "0.98 +/- 0.05", "twin_min_C_step_cond": 2.6294, "twin_precision_range_01x_to_10x": [0.992...` | — |
| `SYS04_COND09_kZ_monotonic_relaxation_time` | SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback) | **PASS** | COND_09: Decreasing k_Z strictly monotonically increases kinetic relaxation time | `{"published_low_vs_high_CheR_min": [23.0, 1.0], "ratio_2decade_01x_to_10x": 87.84, "strictly_monotonic": true, "twin_...` | — |
| `SYS04_COND09_bell_test` | SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback) | **PASS** | COND_09: Zero empirical Bell-test violation | `{"bell_test_violation": false}` | — |
| `SYS05_COND10_simplex` | SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions) | **PASS** | COND_10: Inert soft-matter readout Y obeys LAW-1 same-schedule simplex | `{"m_bits_evaluated": 2.0, "obeys_law1_m2": true, "overdrive_C_mem_after_D": 0.0, "overdrive_C_step_cond": 0.793181, "...` | Div III evaluated test_a on m=2.0 bits (blind packet stated m=3.0); sum = 0.7932 <= 2.000 strictly obeys LAW-1. |
| `SYS05_COND10_larger_A2_erases_A1` | SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions) | **PASS** | COND_10: Sustained larger A2 > A1 erases prior smaller A1 (retained C_mem(A1) <= 0.25) | `{"noiseless_steady_A1_jump": 0.0, "overdrive_C_mem_after_D_bits": 0.0}` | — |
| `SYS05_COND10_phases` | SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions) | **PASS** | COND_10: Subcritical absorbing steady state = P1_FIXED_MEM; supercritical diffusive = P4_CHAOTIC | `{"subcritical_phase": "P1_FIXED_MEM", "subcritical_steady_f_act": [0.0, 0.0, 0.0, 0.0, 0.0], "supercritical_phase": "...` | — |
| `SYS05_COND10_hidden_sink_Z_required` | SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions) | **PASS** | COND_10: High-dimensional microscopic spatial gap configuration Z carries conditional Ashby sink I(D;Z/Y) > 0 | `{"N_disks": 80, "overdrive_I_D_Z_given_Y_bits": 0.793181, "zero_genes_zero_learning": true}` | — |
| `SYS05_regime_single_amp_C_mem` | SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions) | **PASS** | Single-amplitude retention interval: C_mem in [1.0, 2.5] | `{"transient_memory_protocol_c_mem_bits_m2": 1.542782}` | — |
| `SYS05_regime_overdrive_bit_intervals` | SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions) | **PARTIAL** | Secondary m=3 intervals: single-amp C_step_cond in [0.0, 0.6] & post-overdrive C_mem(A2) in [1.0, 2.5] | `{"m_bits_evaluated": 2.0, "overdrive_C_step_cond_bits": 0.793181, "overdrive_C_step_rej_bits": 1.934913, "steady_stat...` | PARTIAL / SCALE MISMATCH: Div III evaluated test_a at m=2.0 bits (not m=3.0) and measured overdrive C_step_cond = 0.7932b (above 0.60b single-amp upper bound, though under active overdrive D with C_step_rej = 1.9349b) without separately reporting post-overdrive C_mem(A2) in bits (A2 memory confirmed qualitatively via probe jump +0.3016). |
| `SYS05_COND11_noiseless_transient_vs_steady` | SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions) | **PASS** | COND_11: Noiseless alternating amplitudes show transient dual memory, but A1 is erased in steady state | `{"steady_130pairs": {"A1_jump": 0.0, "A2_jump": 0.3016, "f_at_A1_and_A2": [0.0, 0.0]}, "transient_6pairs": {"A1_jump"...` | — |
| `SYS05_COND11_controlled_vs_high_noise` | SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions) | **PASS** | COND_11: Controlled small noise preserves steady-state dual memory; excessive noise destroys all memory | `{"large_noise_130pairs": {"f_at_0.2": 0.525, "f_at_A1_0.7": 0.6266, "f_at_A2_1.6": 0.7953, "large_noise_erases_all_me...` | Controlled small noise restores steady-state A1 kink (+0.1031 vs 0.0000 noiseless) alongside A2 (+0.2187). Large noise destroys absorbing threshold completely (baseline f_act=0.525 at gamma=0.2; note monotone shear slope leaves raw f(1.3)-f(0.7)=+0.1296 despite diffusive chaos). |
| `SYS05_COND11_bell_test` | SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions) | **PASS** | COND_11: Zero empirical Bell-test violation | `{"bell_test_violation": false}` | — |

## 6. Scientific Synthesis & Gate 2 Epistemic Verdict

1. **Sharpened `LAW-1` (Shared-Port Capacity Simplex & Dual-Schedule State Tax) — CLEAN SWEEP PASS (`15/15 PASS`)**:
   - `EXP_N1`: `15/15 PASS` (`0/90` same-schedule runs exceed `3.000b`; `dim_Z=0` gives exact `0.000b` `C_step_cond` under conditional Ashby gating across all 90 runs; `dim_Z=4` Spearman Pareto `rho = -0.9998`; under dual-schedule `dim_Z=4` breaches to `6.000b` in `39/45` runs while `dim_Z=0` stays trapped `<= 3.000b`).
   - Real-data anchors: `5/5` substrates obey `LAW-1` simplex with `0/5` Bell-test violations.
2. **Sharpened `LAW-2` (Full-Symmetry Exclusion) & Eigen Noisy-Copy Ceiling — MIXED / NUANCED (`10/19 PASS`, `3 PARTIAL`, `6 FAIL`)**:
   - **Confirmed**: Full-symmetry strict 1-channel tiled NCA (`N2_A`) is completely excluded from the interior (`0/5` coexistence, `C_step_cond = 0.000b`), and `0/64` 1-channel 2D NCA rules in `ANCHOR_5` reach interior (`max min = 0.2954b`). Orthogonal hidden channels (`N2_B`, `ANCHOR_5` multi-channel NCA) unlock 100% interior coexistence and `91.1%` vs `46.4%` hole regeneration.
   - **Protocol Mismatch (`3 FAIL` on `N2_B` numerical ceilings)**: Div II pre-registered same-schedule bounds (`C_sum <= 3.0824b`, `mean_min <= 1.50b`) for `EXP_N2`, while Div IV evaluated `_n2_eval_ring` under a dual-schedule protocol (`d_kick` 1-shot vs `d_step` 3-shot), allowing `N2_B` to reach `4.47–5.97b` (`mean_min = 2.35–2.72b`).
   - **Genuine Predictive Miss (`3 FAIL` on `N2_C`)**: Unshared per-site MLP without hidden channels (`N2_C`, 496 params) achieved only `20%` `>=0.5b` coexistence (`0%` `>=1.0b`, `mean_min = 0.2944b`), far below Div II's predicted `[0.60, 1.50]` / `>=60%` / `>=20%`. Breaking spatial translation symmetry alone is much weaker for BPTT than adding local orthogonal hidden channels.
   - **Metric-Dependent Eigen Ceiling (`3 PARTIAL`)**: Under full-ring organismal viability (`min_win_sum`), `N2_B` beats `N2_C` in `18/18` noisy-copy comparisons (`mu = 0.002..0.06`), and `N2_B_ch1` beats `N2_C` on every `mu_c` metric (`0.00636` vs `0.00268/0.00472`). However, under average single-window retained bits (`mean_C_sum`), `N2_C` beats ALL `N2_B` variants for `mu >= 0.005`, and `N2_B_ch2/ch4` have lower 50%-retention `mu_c` (`0.00159/0.00174`) than `N2_C` (`0.00268/0.00472`) due to global fragility of shared active-control weights.
3. **Sharpened `LAW-3` (Scale-Free 1-Edit Behavioral Adjacency & Bifurcation Geometry) — STRONG PASS (`15/16 PASS`, `1 PARTIAL`, `0 FAIL`)**:
   - `EXP_N3`: `N3_A` hits EVERY cross-formalism correlation (`r = +0.4154` ECA, `+0.7917` KBN, `+0.7321` TM; `3/3` one-sided `p_perm < 0.05`, `2/3` exact Mantel `<= 0.05`), beyond-1D-walk partial residual (`mean +0.4847`, `2/3 p < 0.05`), `P3<->P4` hub (`+0.9502, +1.1894`), and `P1`-chasm (`6/6` negative, mean `-1.2856`). `N3_B` BPTT trajectories cross from frozen to active via `P2` in `76.0%` (`19/25`) vs `24.0%` direct to `P3/P4` (`0%` chaotic `P4` at convergence), with one `PARTIAL` (`P0_TRIVIAL` was #2 converged phase at `26.7%` ahead of `P1_FIXED_MEM` `6.7%`).
   - Real-data anchors: `ANCHOR_2` 1-edit cliff (`-3.000b`), `ANCHOR_3` `100%` local preservation (`50/50`) vs parity-flip `P1<->P2` jump, and `ANCHOR_4` `P1_FIXED_MEM -> P4_CHAOTIC` transition all passed cleanly.
4. **Blind Real-Data Anchor Calibration (`42/47 PASS`, `2 PARTIAL`, `3 FAIL`)**:
   - All 5 systems' qualitative physics, phase structures, simplex bounds, percolation/Eigen directions, and `0/5` Bell-test verdicts were predicted blind with zero leakage (`SYS_04 -> ANCHOR_2` scored `9/9 PASS`).
   - The 3 exact numerical interval misses (`SYS_01/ANCHOR_3` Repressilator `m=3` `C_mem = 1.129b > 1.0b`; `SYS_02/ANCHOR_5` NCA baseline `C_mem = 0.0b < 0.5b`; `SYS_03/ANCHOR_1` cryptic-1H recut MI `0.1029b < 0.25b`) are honest, informative quantitative calibration misses recorded verbatim.
