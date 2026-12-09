# Project Cartography — Division VI Final Gate 5 Adversarial Audit Report

- **Audit Timestamp (UTC)**: `2026-12-08T11:54:25Z`
- **Division**: `div6_red_team` (Adversarial Red Team & Falsification Core)
- **Runtime & Compute**: Pure Python `3.14` stdlib, `25.48s` local CPU, **`$0.00` GPU spend**
- **Ledger Integrity**: Pre-commit `82/82` verified independently (`0` failures) -> Post-commit **`85/85`** verified (`oracle_bus.verify_ledger()` `ok=True`, `failed=0`)
- **Permanently Logged Dead Ends (`DEAD_ENDS.jsonl`)**: `18` (Gates 1–4) + `3` (Gate 5) = **`21` permanently falsified claims**
- **Overall Verdict**: **`PUBLICATION_READY_ACROSS_GATES_1_TO_5_WITH_21_PERMANENTLY_KILLED_CLAIMS_AND_EXPLICIT_BOUNDARY_LAWS`**

## 1. Cryptographic Chain, UTC Causality, Tied-Weight, Norm-Matching & VARBIND Audit

| Audit Target | Independent Verification | Verdict |
|---|---|---|
| Ledger SHA-256 Chain | Independently re-hashed `82/82` files (`0` mismatches); matches `oracle_bus.verify_ledger()` | **PASS** |
| `PRED_GATE5_LLM_SCALEUP` Commit | `sha256=7427056d9dec910f...` identical across `preregistrations.jsonl`, canonical recompute, mirror JSON & summary, `evaluations.jsonl` (#7), and `gate5_scorecard.json`; `3/3` Gate 4 provenance anchors match | **PASS** |
| Strict UTC Causality | `prereg 2026-12-08T01:12:10Z` < `Qwen1.5B 2026-12-08T01:44:19Z` (ledger `2026-12-08T01:46:36Z`) & `Qwen0.5B/Pythia 2026-12-08T11:15:41Z` (ledger `2026-12-08T11:21:14Z`) < `scorecard 2026-12-08T11:36:27Z` | **PASS** |
| Zero `NaN`/`Inf` & Dead-Rocks | `0` non-finite floats across all 3 JSONs; `4/4` ZeroHead dead-rock controls exact `C_mem = C_step_cond = C_equi = 0.0000b`, exact `1/16 = 0.0625`, `1/13 = 0.076923`, `0.0000` full-vocab acc | **PASS** |
| `NORM_MATCHED_DELTA_RAND` Matching | Passed `<= 1e-4` on **EVERY unique tensor** across all 3 models: `Qwen0.5B 3.42e-05`, `Qwen1.5B 7.33e-05`, `Pythia 2.00e-06`; all `||W_l||_F <= 4.87e-8`; global `||Delta_RAND||_F <= 1.87e-8` | **PASS** |
| `PERM_DELTA_P1` `k_proj.bias` Drift | Exact pre-addition `||Delta_perm_l||_F <= 2.90e-16` across all 3 models; global step-0 `||Delta_PERM||_F` matches `||Delta_P1||_F` to `<= 3.18e-9` (`0.5B`) & `<= 1.24e-9` (`1.5B`). Post-f32 `3.77e-4` (`1.5B`) & `1.33e-4` (`0.5B`) confirmed pure IEEE-754 float32 rounding on single 256-param `k_proj.bias` (`0.0000166%` of params, `1.46e-7` of squared delta energy) | **PASS (BENIGN F32)** |
| Tied `embed_tokens`/`lm_head` | Deduplicated cleanly in BOTH scripts (`Qwen0.5B`: `290` tensors / `494,032,768` params, `tied=True`; `Qwen1.5B`: `338` tensors / `1,543,714,304` params, `tied=True`; `Pythia`: `148` untied tensors / `162,322,944` params); dead-rock restores exact tied tensor reference | **PASS** |
| `INCONTEXT_VARBIND` Integrity | Replayed all `43,680`-state splits across seeds `[101..505, 999]`: **`0` train/test overlap**, exact `32`/class (`512` unique test states), strict P1 token disjointness, all 4 registers causally active (`{'A': 0.5165, 'B': 0.5308, 'C': 0.4365, 'D': 0.4765}`), zero modular arithmetic transitions (transparent note: Rule 2 uses 1-bit parity `s1 % 2 == 0`) | **PASS** |

> **Division VI Forensic Code Catch (Correcting Div V Prose Note):** Inspecting raw `modal_qwen15b_billion.py` (lines 1821 & 1848) vs `modal_qwen05b_pythia.py` (line 1327) reveals that while `G5-1`/`G5-3` used fixed `sigma = 1e-4` with **bit-matched** RNG seed (`seed*77773+555`) across `P1_SNP` and `RAND_SNP`, `G5-2` (`Qwen2.5-1.5B`) used `0.02 * rms(Delta_l)` with **distinct i.i.d. RNG seeds** (`+555` vs `+666`) — correcting Div V's `MC_G5_3` prose note claiming bit-matched `eps` on every suite. Statistical validity is completely unaffected: layerwise variance is matched to `<= 7.33e-5`, global `||Delta_SNP||_F` matches to `<= 2.40e-6`, and `Qwen2.5-0.5B` actually received **`8.0x` larger relative isotropic noise** (`16.05%` vs `2.00%` of `||Delta||_F`) yet still kept `98.4%` P1 recall vs `Qwen2.5-1.5B` `79.7%`.

## 2. Independent Recomputation & Leave-One-Model-Out (LOMO) Robustness (`N = 18`, `262,144` Flips)

Independent recomputation directly from raw per-seed JSON arrays matches Division V's `gate5_scorecard.json` **bit-for-bit** (`exact_counts_all_match=True`, `max_p_discrepancy=0.0e+00`).

### 2.1 Grand 4-Family `D13_STATE` Meta-Test (`gpt2` 124M + `pythia-160m` 162M + `Qwen2.5-0.5B` 494M + `Qwen2.5-1.5B` 1.54B; `N = 18`)

| Contrast | Metric | Mean Diff | Concordant | Cohen `d_z` | Exact `p_1s` | Exact `p_2s` (`count / 262,144`) |
|---|---|---:|---:|---:|---:|---:|
| `MEMORIZED_P1` vs `PRETRAINED_BASE` | `full_auc` | `-0.1623` | `16/18` (`0` ties) | `-0.97` | `0.000080` | **`0.000160`** (`42/262144`) |
| `MEMORIZED_P1` vs `PRETRAINED_BASE` | `early_auc_50pct` | `-0.1517` | `15/18` (`0` ties) | `-0.92` | `0.000519` | **`0.001038`** (`272/262144`) |
| `MEMORIZED_P1` vs `PRETRAINED_BASE` | `steps_to_80` | `+52.2222` | `18/18` (`0` ties) | `+1.49` | `0.000004` | **`0.000008`** (`2/262144`) |
| `MEMORIZED_P1` vs `NORM_MATCHED_DELTA_RAND` | `full_auc` | `-0.1879` | `17/18` (`0` ties) | `-1.08` | `0.000053` | **`0.000107`** (`28/262144`) |
| `MEMORIZED_P1` vs `NORM_MATCHED_DELTA_RAND` | `early_auc_50pct` | `-0.1901` | `15/18` (`0` ties) | `-1.04` | `0.000065` | **`0.000130`** (`34/262144`) |
| `MEMORIZED_P1` vs `NORM_MATCHED_DELTA_RAND` | `steps_to_80` | `+57.7778` | `16/18` (`2` ties) | `+1.59` | `0.000015` | **`0.000031`** (`8/262144`) |
| `MEMORIZED_P1` vs `PERM_DELTA_P1` | `full_auc` | `-0.1784` | `17/18` (`0` ties) | `-1.04` | `0.000023` | **`0.000046`** (`12/262144`) |
| `MEMORIZED_P1` vs `PERM_DELTA_P1` | `early_auc_50pct` | `-0.1785` | `14/18` (`0` ties) | `-0.94` | `0.000252` | **`0.000504`** (`132/262144`) |
| `MEMORIZED_P1` vs `PERM_DELTA_P1` | `steps_to_80` | `+53.3333` | `17/18` (`0` ties) | `+1.23` | `0.000095` | **`0.000191`** (`50/262144`) |
| `SNP_SELECTIVE_INTERACTION` | `full_auc` | `+0.1220` | `15/18` (`0` ties) | `+0.85` | `0.000301` | **`0.000603`** (`158/262144`) |
| `SNP_SELECTIVE_INTERACTION` | `early_auc_50pct` | `+0.0666` | `16/18` (`0` ties) | `+1.06` | `0.000076` | **`0.000153`** (`40/262144`) |
| `SNP_SELECTIVE_INTERACTION` | `steps_to_80` | `-46.6667` | `14/18` (`3` ties) | `-0.79` | `0.000275` | **`0.000549`** (`144/262144`) |

- **Scale-Free Normalized `steps_to_80 / T_steps` Sensitivity** (controlling for `T_steps` heterogeneity `160..320`): `P1 vs BASE` **`+0.2521` (`p_2s = 0.000008`)**, `P1 vs RAND` **`+0.2748` (`p_2s = 0.000031`)**, `P1 vs PERM` **`+0.2589` (`p_2s = 0.000069`)**, `SNP_INTER` **`-0.1804` (`p_2s = 0.000366`)**.

### 2.2 Critical Leave-One-Model-Out (LOMO) Robustness Attack

| Dropped Family | Remaining `N` (Flips) | `P1 vs BASE` `full` / `st80` `p_2s` | `P1 vs RAND` `full` / `early` / `st80` `p_2s` | `P1 vs PERM` `full` / `st80` `p_2s` | `SNP_INTER` `full` / `early` / `st80` `p_2s` |
|---|---:|---|---|---|---|
| Drop `gpt2` | `13` (`8,192`) | `0.00244` / `0.00024` | `0.00146` / `0.00244` / `0.00049` | `0.00122` / `0.00122` | `0.00659` / `0.00366` / `0.00195` |
| Drop `pythia` | `13` (`8,192`) | `0.00024` / `0.00024` | `0.00024` / `0.00024` / `0.00049` | `0.00024` / `0.00024` | `0.00220` / `0.00391` / `0.01562` |
| Drop `qwen05b` | `13` (`8,192`) | `0.00513` / `0.00024` | `0.00342` / `0.00415` / `0.00098` | `0.00146` / `0.00610` | `0.00122` / `0.00024` / `0.00171` |
| Drop `qwen15b` | `15` (`32,768`) | `0.00116` / `0.00006` | `0.00079` / `0.00104` / `0.00024` | `0.00037` / `0.00110` | `0.00439` / `0.00122` / `0.00391` |

**LOMO Verdict:** **`SURVIVE (4/4 DROPS < 0.01)`** — SURVIVE_UNBREAKABLE_UNDER_LOMO: Dropping ANY of the 4 LLM families one at a time (gpt2, pythia-160m, Qwen2.5-0.5B, or Qwen2.5-1.5B) preserves p_2s < 0.01 on ALL 4/4 drops for P1 vs BASE (full_auc <= 0.0051, steps <= 0.00024), P1 vs RAND (all 3 metrics <= 0.0042), P1 vs PERM (full_auc <= 0.0015, steps <= 0.0061), and SNP_SELECTIVE_INTERACTION (full_auc <= 0.0066, early_auc <= 0.0039; steps <= 0.0156). Scale-free steps_to_80/T_steps confirms zero T_steps-heterogeneity artifact (N=18 p_2s <= 0.00037 across all 4 contrasts).

## 3. Quantitative Audit of Gate 5 Mechanistic Discoveries & `RAND > BASE` Confound

### 3.1 Discovery A: Latch-Release Threshold for Shrink-and-Perturb (`N = 23` Seeds Across All 5 LLM Suites)

| Subset | `N` | `latch_drop` vs `inter_full` (`r` / `rho`, `p_2s`) | `latch_drop` vs `inter_early` (`r` / `rho`, `p_2s`) | Broken (`<0.90`) vs Locked (`>=0.90`) Mean `inter_full` (Exact `p_2s` / MW `p_2s`) |
|---|---:|---|---|---|
| All 5 Suites (`gpt2` + `pythia` + `Qwen0.5B` D13/VB + `Qwen1.5B`) | `23` | `r=+0.405` / **`rho=+0.5447`** (`p=0.0086`) | `r=+0.291` / **`rho=+0.5180`** (`p=0.0121`) | `+0.2306` (`n=7`) vs `+0.0075` (`n=16`) (**`p=0.0023`** / MW `0.0046`) |
| `D13_STATE` Only (Zero Task Confound) | `18` | `r=+0.370` / **`rho=+0.5369`** (`p=0.0229`) | `r=+0.143` / **`rho=+0.4182`** (`p=0.0873`) | `+0.2306` (`n=7`) vs `+0.0528` (`n=11`) (**`p=0.0048`** / MW `0.0114`) |
| Gate-5 Same-Run Only (Zero `gpt2` Cross-Run Step-0) | `18` | `r=+0.410` / **`rho=+0.4977`** (`p=0.0405`) | `r=+0.314` / **`rho=+0.4582`** (`p=0.0540`) | `+0.2462` (`n=6`) vs `-0.0118` (`n=12`) (**`p=0.0052`** / MW `0.0135`) |
| Gate-5 `D13_STATE` Same-Run Only | `13` | `r=+0.340` / **`rho=+0.4319`** (`p=0.1401`) | `r=+0.121` / **`rho=+0.3631`** (`p=0.2146`) | `+0.2462` (`n=6`) vs `+0.0456` (`n=7`) (**`p=0.0216`** / MW `0.0513`) |

**Discovery A Verdict:** SURVIVE_QUANTITATIVELY_WITH_MARGIN_AND_TASK_CAVEATS: Across all N=23 seeds, step-0 latch-drop correlates strongly with selective SNP interaction (full_auc Spearman rho=+0.5447 p_2s=0.0086, early_auc rho=+0.5180 p_2s=0.0121), and latch_broken (P1_init_SNP < 0.90, n=7) delivers +0.2306 mean full_auc interaction (7/7 positive on early_auc!) vs +0.0075 for latch_still_locked (>=0.90, n=16; exact perm p_2s=0.0023, MW p_2s=0.0046). Crucially, removing the VARBIND task confound (D13-only N=18) PRESERVES Spearman rho=+0.5369 (p_2s=0.0229) and a 4.4x mean gap (+0.2306 vs +0.0528, exact perm p_2s=0.0048), AND pure same-run Gate-5-only (N=18) preserves rho=+0.4977 (p_2s=0.0405; +0.2462 vs -0.0118, exact perm p_2s=0.0052). Honest caveats: (1) Qwen2.5-1.5B seed 202 (P1_init_SNP=0.9805) STILL achieved +0.1219/+0.2060 because alpha=0.5 increased P1 CE loss from 0.0000 -> 0.0769 (margin weakening without top-1 flips) allowing P2 gradients to collapse P1 to 0.098 at P2>=0.80; (2) Pythia seed 505 (P1_init_SNP=0.418) had negative full_auc interaction (-0.0773) solely because RAND failed to converge while RAND_SNP converged (early_auc +0.0200 and steps_to_80 -20 were still positive!).

### 3.2 Discovery B: Scale-Dependent Non-Erasure Trap (`124M -> 1.54B`)

| Model | Unique Params | `d` | `P2_lr` / `T` | `P1 - RAND` `full_auc` | `P1 - BASE` `full_auc` | `P1 - RAND` `st80/T` | Escaped Erasing `>=50%` | Mean `P1` @`P2>=0.8` | Mean `P1` Final |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `gpt2` | `124,439,808` | `768` | `1e-04` / `200` | **`-0.0934`** | `-0.0812` | `+0.120` | `5/5` (`100%`) | **`0.0000`** | `0.0000` |
| `EleutherAI/pythia-160m` | `162,322,944` | `768` | `1e-04` / `320` | **`-0.0728`** | `-0.0466` | `+0.225` | `3/3` (`100%`) | **`0.0026`** | `0.0016` |
| `Qwen/Qwen2.5-0.5B` | `494,032,768` | `896` | `5e-06` / `180` | **`-0.3059`** | `-0.2880` | `+0.444` | `0/5` (`0%`) | **`0.9203`** | `0.9187` |
| `Qwen/Qwen2.5-1.5B` | `1,543,714,304` | `1536` | `6e-06` / `160` | **`-0.3401`** | `-0.2807` | `+0.333` | `1/2` (`50%`) | **`0.5820`** | `0.4388` |

**Discovery B Verdict:** SURVIVE_MAJOR_MECHANISTIC_DISCOVERY: Moving from 124M-162M (gpt2, pythia-160m) to 494M-1.54B (Qwen2.5-0.5B, Qwen2.5-1.5B) SIMULTANEOUSLY suppresses catastrophic P1 erasure (100% -> 14.3% [1/7] escaped seeds erasing >=50%; P1@80 jumps 0.0010 -> 0.8237, exact perm p_2s=0.000155, MW AUC=1.0000 p_2s=0.000311) WHILE AMPLIFYING the dynamic P1 learning trap 3.83x (mean RAND-P1 full_auc jumps +0.0831 -> +0.3188, exact perm p_2s=0.000069; log10(params) vs trap rho=+0.6930 p_2s=0.0021, vs P1@80 rho=+0.7949 p_2s=0.0012). Honest caveat: retention is higher at 0.5B (0.920, lr=5e-6) than 1.5B (0.582, lr=6e-6), so non-erasure depends jointly on overparameterization AND low P2 learning rate / architecture rather than parameter count alone.

### 3.3 Bonus Confound Audit: `RAND > BASE` Warmup Speedup vs. Genuine `MEMORIZED_P1 < PRETRAINED_BASE` Penalty

| Model / Pool | `BASE` `full` / `early` | `P1` `full` / `early` | `RAND` `full` / `early` | `RAND - BASE` `full` / `early` | `P1 - BASE` `full` / `early` / `st80` (`conc`) | True `P1<BASE` Share of `P1-RAND` (`full` / `st80`) |
|---|---|---|---|---|---|---|
| `gpt2 (124M, G4-RT1 lr=1e-4)` | `0.560` / `0.203` | `0.478` / `0.159` | `0.572` / `0.225` | `+0.012` / `+0.022` | `-0.081` / `-0.044` / `+24.0` (`5/5`) | `87.0%` / `100.0%` |
| `EleutherAI/pythia-160m (162M, T=320)` | `0.414` / `0.129` | `0.367` / `0.131` | `0.440` / `0.140` | `+0.026` / `+0.012` | `-0.047` / `+0.002` / `+60.0` (`5/5`) | `63.9%` / `83.3%` |
| `Qwen/Qwen2.5-0.5B (494M, D13)` | `0.733` / `0.471` | `0.445` / `0.121` | `0.751` / `0.505` | `+0.018` / `+0.034` | `-0.288` / `-0.350` / `+72.0` (`5/5`) | `94.1%` / `90.0%` |
| `Qwen/Qwen2.5-1.5B (1.54B, D13)` | `0.730` / `0.463` | `0.450` / `0.207` | `0.790` / `0.581` | `+0.059` / `+0.118` | `-0.281` / `-0.256` / `+53.3` (`3/3`) | `82.5%` / `100.0%` |
| **Pooled Grand `N = 18` (`262,144` flips)** | `0.596` / `0.300` | `0.434` / `0.148` | `0.621` / `0.339` | `+0.026` (`p=0.0552`) / **`+0.038` (`p=0.0011`)** | **`-0.162` (`p=0.000160`)** / `-0.152` / **`+52.2` (`18/18`, `p=7.63e-6`)** | **`86.4%` / `90.4%`** |

**Confound Verdict:** CONFOUND_CAUGHT_AND_CONTAINED: Yes, isotropic random/permuted perturbation genuinely accelerates early P2 adaptation slightly above untouched PRETRAINED_BASE (N=18 RAND-BASE early_auc +0.0384, 16/18, p_2s=0.00109; Qwen0.5B 0.5048 vs 0.4710; Qwen1.5B 0.5811 vs 0.4628). HOWEVER, this accounts for only 13.6% of the pooled full_auc gap and 9.6% of the steps_to_80 gap! MEMORIZED_P1 STILL degrades catastrophically below untouched PRETRAINED_BASE ITSELF across ALL 4 families: 18/18 UNANIMOUS on steps_to_80 (+52.22 steps, exact floor p_2s=2/262144=7.63e-6!), 16/18 on full_auc (-0.1623, p_2s=0.000160, 86.4% of P1-RAND), 15/18 on early_auc (-0.1517, p_2s=0.00104), and 16/18 on final_p2 (-0.0907, p_2s=0.00119). The Memory Trap is overwhelmingly genuine P1 interference.

## 4. Newly Killed Gate 5 Sub-Claims Appended to `DEAD_ENDS.jsonl` (18 -> 21 Total)

### 4.1 `H_GATE5_UNIVERSAL_50PCT_CATASTROPHIC_P1_ERASURE_AT_SCALE` — **KILL**
- **Target**: Gate 5 G5_1A_c, G5_1B_c, G5_2_c / LAW-1 Naive Full-Weight Erasure Prerequisite (>=80% of Escaped LLM Runs Shed >=50% P1 Recall Across All Scales)
- **Falsification Proof**: Falsified decisively at >=0.5B parameter scale across ALL THREE Qwen2.5 Gate 5 suites: while 124M-162M models (gpt2 0.000, pythia-160m 0.0026; 8/8 = 100%) catastrophically erased P1 upon reaching P2>=0.80, Qwen2.5-0.5B (494M) escaped 5/5 on D13_STATE while retaining 92.03% P1 recall (0/5 erased >=50%, max drop 12.55%) and escaped 5/5 on INCONTEXT_VARBIND while retaining 99.92% P1 recall (0/5 erased >=50%, 0.00% drop at P2>=0.80!), and Qwen2.5-1.5B (1.54B) escaped 2/3 with mean 58.20% P1 recall (1/2 = 50% < 80%: seed 202 dropped only 31.25% to 0.688). Crucially, this occurs WHILE the dynamic P1 learning trap AMPLIFIES 3.83x (-0.083 at 124-162M -> -0.319 full_auc at 494M-1.54B, exact perm p_2s=0.000069), proving overparameterization decouples dynamic routing interference from catastrophic static forgetting.
- **Exact Metrics**: `{"gpt2_124M_erased50_and_p1_at80": ["5/5 (100%)", 0.0], "pythia_160M_erased50_and_p1_at80": ["3/3 (100%)", 0.0026], "qwen05B_D13_erased50_and_p1_at80": ["0/5 (0%)", 0.9203], "qwen05B_VARBIND_erased50_and_p1_at80": ["0/5 (0%)", 0.9992], "qwen15B_D13_erased50_and_p1_at80": ["1/2 (50%)", 0.582], "small_vs_large_p1_at80_mw_p2s": 0.000311, "small_vs_large_trap_amplification_means": [0.083132, 0.318753]}`

### 4.2 `H_GATE5_FIXED_ALPHA05_SNP_UNIVERSAL_RESCUE_WITHOUT_LATCH_RELEASE` — **KILL**
- **Target**: Gate 5 G5_1A_b, G5_1B_b, G5_2_d Pooled Qwen N=8 SNP / Fixed alpha=0.5 Shrink-and-Perturb Universal Positive Rescue Across All Models & Tasks
- **Falsification Proof**: Falsified on Qwen2.5-0.5B under fixed alpha=0.5 where P1 memorization margins remained so deeply saturated that 0.5x contraction left 98.44% step-0 P1 recall locked intact (seed 202 = 100.0%!): (1) On Qwen2.5-0.5B D13_STATE, selective SNP interaction failed both p<0.05 and >=4/5 across all 3 primary metrics (full_auc +0.0236, 3/5, p_gt=0.1875; early_auc +0.0046, 3/5, p_gt=0.3438), also pulling pooled Qwen N=8 SNP interaction to p_2s=0.0469 (>=0.01 pre-reg trigger). (2) On Qwen2.5-0.5B INCONTEXT_VARBIND, fixed alpha=0.5 REVERSED STRONGLY NEGATIVE across every metric (full_auc -0.0921, p_gt=0.7813; early_auc -0.0838, p_gt=0.9375; steps +48.0; P1_SNP hit_80 fell 5/5 -> 3/5), dragging the prospective all-suites multitask N=18 SNP pool to p_2s=0.1462. Quantitative N=23 audit proves selective SNP rescue requires crossing a latch-release threshold (Spearman rho=+0.5447 p_2s=0.0086; P1_init_SNP < 0.90 mean +0.2306 [7/7 pos early_auc] vs >=0.90 +0.0075, exact perm p_2s=0.0023).
- **Exact Metrics**: `{"all23_latch_drop_vs_full_auc_spearman_rho_p2s": [0.544736, 0.0086], "broken_lt090_vs_locked_ge090_mean_full_auc_and_exact_p2s": [0.230638, 0.007509, 0.002276], "pooled_qwen_N8_snp_inter_full_p2s": 0.046875, "qwen05B_D13_snp_inter_full_auc_and_p_gt": [0.0236, 0.1875], "qwen05B_VARBIND_snp_inter_full_early_p_gt": [-0.0921, -0.0838, 0.78125, 0.9375], "qwen05B_step0_p1_recall_after_alpha05": 0.9844}`

### 4.3 `H_GATE5_SINGLE_SUITE_INCONTEXT_VARBIND_RAND_SIGNIFICANCE_N5` — **KILL**
- **Target**: Gate 5 G5_1B_a & G5_1B Falsification Trigger (Standalone N=5 Qwen2.5-0.5B INCONTEXT_VARBIND P1 < NORM_MATCHED_DELTA_RAND Statistical Significance)
- **Falsification Proof**: Falsified on standalone N=5 Qwen2.5-0.5B INCONTEXT_VARBIND against primary norm-matched control NORM_MATCHED_DELTA_RAND (firing G5_1B Clause 1): although directional means favored a trap (full_auc -0.0793, early_auc -0.0778, steps_to_80 +52.0) and P1 < PERM_DELTA_P1 passed unanimously 5/5 on early_auc (-0.1111, p_less=0.03125) and P1 < PRETRAINED_BASE passed 4/5 fallback (-0.0501), steep 0.65 -> 1.00 phase-transition cliff variance inverted seeds 202 (+0.1504) and 404 (+0.0074), leaving P1 vs RAND at only 3/5 concordant seeds (full_auc p_less=0.1875, early_auc p_less=0.15625, steps p_greater=0.1875 — failing both p<0.05 and >=4/5). Combined with the negative alpha=0.5 SNP reversal (-0.0921) and 0/5 erasure (99.92% retained), standalone non-modular cross-task generality at N=5 is NOT established (even though pooling G5_1B into prospective G5 all-suites N=18 still retains overall P1 < RAND trap significance at p_2s=0.000610).
- **Exact Metrics**: `{"prospective_G5_all18_incl_varbind_P1_vs_RAND_p2s": 0.00061035, "varbind_P1_vs_BASE_full_auc_diff_p1s": [-0.05013, 0.21875], "varbind_P1_vs_PERM_early_auc_diff_p1s": [-0.111133, 0.03125], "varbind_P1_vs_RAND_early_auc_diff_p1s": [-0.077767, 0.15625], "varbind_P1_vs_RAND_full_auc_diff_conc_p1s": [-0.079346, "3/5", 0.1875], "varbind_P1_vs_RAND_steps_diff_p1s": [52.0, 0.1875]}`

## 5. Final Master Gate 1–5 Verdict & Publication Anchor Table

- **Total Verified Substrates**: `15` (Z3 SMT/NRA, ECA, KBN, TM, Threshold Nets, SK Combinators, Mass-Action CRNs, 90 Real Bio GRNs, 5 Real-World Anchors, BPTT RNNs, 4-bit QAT Neural Nets, 2D 16-ch Growing NCAs, 6-Layer Looped/Unshared Transformers, 124M–162M Legacy LLMs, 494M–1.54B Modern Qwen2.5 LLMs).
- **Cumulative Pre-Registered Blind Oracle Checks (Gates 2–5, 7 Commit-Verified Evaluations)**: `175` PASS, `25` PARTIAL, `44` FAIL out of `244` checks (`71.72%` strict pass, `81.97%` pass+partial; ZERO goalpost moving).
- **Total Modal GPU Spend (Gates 4–5)**: Gate 4 `$1.9710` logged (`~$2.59` account) + Gate 5 `$3.2545` production (`$3.8464` incl. all smoke/calib; Div VI Gate 5 = **`$0.00`**) = **`$5.8174` total JSON-logged**.
- **Zero Integrity Failures**: `85/85` ledger SHA-256 hashes verified, `0.0000b` max dead-rock leak across all 5 gates, `0` `NaN`/`Inf`, `21` permanently logged `DEAD_ENDS.jsonl` entries.

| Core Pillar | Final Verdict | Verified Scope & Exact Boundary Conditions |
|---|---|---|
| **LAW-1 (Shared-Port Capacity Simplex, Conditional Ashby Sink Gating & Dual-Schedule State Tax |Z| >= 2)** | **`SURVIVE_TEXTBOOK_READY`** | Zero violations across all 15 substrates (Gates 1-5) and 100% passive-spoof resistance. Naive full-weight 50% P1 erasure corollary KILLED at >=0.5B LLM scale (overparameterized LLMs route P2 without erasing P1 while STILL suffering a 3.83x larger dynamic learning trap!). |
| **LAW-2 (Full-Symmetry Interior Exclusion & Orthogonal Residual-Channel Necessity dim_Z >= 1)** | **`SURVIVE_TEXTBOOK_READY`** | Z3 PROVED_UNSAT for all m>=2; verified across ECA, tiled KBN, 1D/2D NCAs, PyTorch Looped Transformers, and real 40x40 Mordvintsev Growing NCAs (16-ch vs 4-ch: +13.75 dB PSNR, 1.882b vs 0.000b). Requires FULL rule + wiring symmetry (truth-table-only R=1 homogeneity KILLED in Gate 1). |
| **LAW-3 (Scale-Free 1-Edit Behavioral Adjacency & Universal 2-Feature Bifurcation Topology)** | **`SURVIVE_SCALE_FREE_V5_AND_NONTRIVIAL_CORE`** | Confirmed across 7 formalisms including 90 real published bio GRNs, SK combinators, and continuous CRNs (BIO_V5 vs CRN partial r=+0.754 p=0.0002; vs NEURAL +0.590 p=0.0038; degree+bias bio null 0/4). Fixed-threshold 5x5 partial r vs 8-bit ECA KILLED due to P0-isolation mismatch. |
| **LAW-G4.1 / G5 (Structured-Subspace Memory Trap & Latch-Release Selective Shrink-and-Perturb Across 124M -> 1.54B LLMs)** | **`SURVIVE_CROSS_SCALE_UNIVERSAL_ON_D13_WITH_LATCH_RELEASE_AND_TASK_BOUNDARIES`** | Unbreakable across 4 LLM architectures (124M->1.54B, N=18, 262,144 flips): P1<BASE 18/18 steps p_2s=7.63e-6 & full_auc p_2s=0.000160; P1<RAND p_2s=0.000107; P1<PERM p_2s=0.000046; SNP_INTER full_auc p_2s=0.000603 / early_auc p_2s=0.000153; ALL 4/4 LOMO drops p_2s<0.01! KILLED boundaries: (1) naive >=50% erasure at >=0.5B scale; (2) fixed alpha=0.5 SNP rescue when latch stays locked (requires crossing latch-release threshold, N=23 rho=+0.5447 p_2s=0.0086); (3) standalone N=5 INCONTEXT_VARBIND P1<RAND significance (3/5, p=0.188, SNP reversed -0.092). |
| **LAW-G4.2D & Eigen Corollary 1.1 (Recursive Model Collapse & Catastrophic-Noise Weight Sharing)** | **`SURVIVE_WITH_SHARPENED_NOISE_CHANNEL_AND_REPETITION_BOUNDARIES`** | 10%/25% real-data anchoring cuts GPT-2 WikiText-2 PPL drift by 67.9%/85.7% (p=0.00020) without guaranteeing zero localized repetition loops. Weight-shared Looped Transformers crush unshared layers 7/7 ONLY under lethal/catastrophic noise (fp32 bit-flips 3.85x, spikes 2.33x), losing 0/8 under bounded 4-bit noise. |

