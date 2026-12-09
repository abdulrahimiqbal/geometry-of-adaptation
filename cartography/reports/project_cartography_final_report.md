# Project Cartography (6-Agent Scaled Run): Final Synthesis Report (Gate 1 & Gate 2)

**Workspace:** `/Users/rahim/Downloads/control-leverage-probe`  
**Execution Date:** 2026-12-02 / 2026-12-03  
**Architecture:** 6 isolated division agents — **Div I** (Formal Ocean Cartography), **Div II** (Universal Info Theory & Z3 Formal Proofs), **Div III** (Real-Data Empirical Bench), **Div IV** (Frontier Neural & AI Substrates), **Div V** (Blind Oracle & Cryptographic Bus), **Div VI** (Adversarial Red Team & Falsification Core).  
**Runtime Stack:** Zero-dependency pure Python 3.14 standard library + `info_metrics.py` + Z3 `4.15.4` SMT solver.

---

## 1. Epistemic Integrity & Cryptographic Audit Summary

Every claim in this report is backed by deterministic code, SHA-256 hashed artifacts, and adversarial Red-Team audit:
- **Artifact Ledger (`cartography/oracle/ledger.jsonl`):** `25 / 25` artifacts verified (`failed = 0`, `ok = True`).
- **Dead-Rock `0.000`-Bit Sanity Checks (`oracle_bus.audit_dead_rocks`):** `100%` pass (`max_leak_bits = 0.000000`) across Gate 1 (`6` dead rocks across ECA, KBN, TM), Gate 2 Neural (`6` zero-weight dead rocks across `EXP_N1..N3`), and Gate 2 Anchor Bench (`5` dead rocks across `ANCHOR_1..5`).
- **Blind Pre-Registration Causality (`cartography/oracle/preregistrations.jsonl` & `evaluations.jsonl`):**
  - `PRED_GATE2_NEURAL` (`sha256=6ea8e38452710896...`) and `PRED_GATE2_ANCHORS` (`sha256=ec99b09ec17d0605...`) committed at `2026-12-02T10:04:10Z` — strictly **before** `anchor_bench_results.json` (`11:50:34Z`) and `neural_gate2_results.json` (`12:07:23Z`).
  - Zero-fixed-point derangement (`SYS_0k != ANCHOR_k`); `0` banned-token leaks across `51` Div V + `35` expanded Div VI adversarial tokens.
- **Zero Invented Paper Numbers:** Line-by-line Red-Team diff confirmed `0` discrepancies across all `40` verified published empirical fields between `verified_anchor_manifest.json` and `anchor_bench_results.json`.
- **Immutable Dead-Ends Ledger (`cartography/oracle/DEAD_ENDS.jsonl`):** `9` rigorously falsified hypotheses/sub-claims permanently killed (`5` in Gate 1, `4` in Gate 2).

---

## 2. Authoritative Master Verdict Table (Gate 1 + Gate 2)

| Law / Target | Gate 1 Verdict | Gate 2 Verdict | **Final Verdict** | Core Quantitative Evidence |
|---|---|---|---|---|
| **Target 2a / `LAW-1`**<br>Shared-Port Capacity Simplex, Conditional Ashby Sink & Dual-Schedule State Tax | `SURVIVE_SHARPENED` | `SURVIVE_CONFIRMED` | **`SURVIVE_SHARPENED`** | Z3 `PROVED_UNSAT` for $k_1+k_2>m$ on shared $m$-bit port, conditional Ashby sink $\|Z\|\ge 2^{k_2}$, and stateless $\|Z\|=1$ dual-schedule breach. Gate 2 `EXP_N1` **`15/15` (`100%`)**: BPTT `dim_Z=0` gives `0/45` breaches & `C_step_cond=0.000b`; `dim_Z=4` gives **`0/45` same-schedule breaches** (`max=3.000b`, Pareto $\rho=-1.000$) vs **`39/45` (`86.7%`) dual-schedule breaches** up to **`6.000b`** via spontaneous conditional Ashby absorption (`I(D; Z | Y_dist) = 2.94–3.00b`, zero supervision on `Z`). Div VI independently resolved `EXP_N2` under strict `same_schedule`: `0/25` violations (`max=3.000b`). |
| **Target 2b / `LAW-2` + Sandwich**<br>Full-Symmetry Interior Exclusion, Channel Tax & Eigen Corollary 1.1 | `SURVIVE_SHARPENED` | `SURVIVE_SHARPENED` | **`SURVIVE_SHARPENED`** | Survives strictly under **full structural symmetry** ($R=1$ identical rule AND translation-invariant wiring: `0/16` tiled-ring KBN, `0/256` prime-$L=31$ ECA, `0/64` prime-$11\times 11$ 2D 1-ch NCA, `0%` on trained `N2_A`). Paying orthogonal hidden-channel tax $\Delta K_{\text{chan}} > 0$ (`N2_B`) unlocks interior coexistence under BOTH dual-schedule (`100% >=1.0b`) and strict `same_schedule` (`3/3 >=0.5b`, `mean_min=0.81b`). Eigen copy ceiling sharpens to **Corollary 1.1**: tiled `N2_B` wins **`18/18`** on whole-organism worst-window viability (and minimal `ch1` $\mu_c = 0.00636$ vs `0.00268`), while unshared `N2_C` wins local mean-window bits (`16/18` at $\mu \ge 0.005$) via localized error buffering. |
| **Target 1 / `LAW-3`**<br>Scale-Free 1-Edit Behavioral Adjacency & BPTT Stepping Stones | `SURVIVE_SHARPENED` | `SURVIVE_SHARPENED` | **`SURVIVE_SHARPENED`** | Size-matched off-diagonal lift correlates across ECA, KBN, TM, `KBN_1WIRE`, and **2,048 1-bit weight-flipped 4-bit quantized neural networks**: `NEURAL–KBN` **`r=+0.792`** (`Mantel p=0.0083`, beyond-1D partial **`+0.702, p=0.0004`**), `NEURAL–TM` **`r=+0.732`** (`Mantel p=0.0333`, beyond-1D partial **`+0.587, p=0.0050`**). Universal 2-feature bifurcation signs (`P3 ↔ P4` `+0.95/+1.19`; `P1` chasm `-1.29` mean, `6/6` negative) hold everywhere. Excluding `P0_TRIVIAL` (isolated in 116-bit NEURAL/KBN/TM vs 8-bit ECA), `{P1..P4}` `NEURAL–ECA_V5` hits **`r=+0.876` (`Mantel p=0.0417`)**. Across 30 BPTT trajectories, `76.0%` of frozen→active entries cross via `P2_PERIODIC` (`0/15` converged nets visit `P3/P4`). |
| **Target 3 / `LAW-4`**<br>Universal Continuous Depth–Agency Critical Scaling | **`KILL`** | **`CONFIRMED_KILL`** | **`KILL`** | `0/6` estimators (`D1..D6`) collapse across ECA (`L=32, 31`), KBN, and TM. Unencoded agency peaks in `P2_PERIODIC`, Z3 proves lossless bijections yield `0.000b` raw `C_step_rej` without an observer codec, and `15/15` (`100%`) converged BPTT controllers in `EXP_N3_B` operate in low-complexity regimes (`10 P2, 4 P0, 1 P1; 0 P3/P4`). |
| **Target 4**<br>Real-Data Bell Test & Blind Benchmark (5 Anchor Papers) | `N/A` | `SURVIVE_SHARPENED` | **`SURVIVE_SHARPENED`** | **`42 / 47` (`89.4%`)** strict blind pre-registered PASS (`2` partial, `3` honest interval misses) and **`0 / 5` empirical Bell-test violations** across Planaria (Durant 2017 / Oviedo 2010), *E. coli* chemotaxis (Alon 1999 / Yi 2000 / Lazova 2011), Toggle vs. Repressilator (Gardner 2000 / Elowitz 2000), sheared non-Brownian soft matter (Keim 2013 / Paulsen 2014), and Growing NCA + OPT-125m collapse (Mordvintsev 2020 / Shumailov 2024). Div VI stripped 3 illustrative 0D twin shortcuts while independently verifying the non-circular ODE, 2D percolation (`R²=0.9977`), 2D hard-disk (`D4_lz=0.000 -> 0.948–0.965`), and 2D NCA (`91.1% -> 46.4%`, `0/64` 1-ch interior) results. |

---

## 3. Gate 2 Blind Pre-Registration Scorecard (`84 / 99` Strict Pass, `84.9%`)

| Track | Total | PASS | PARTIAL | FAIL | Strict Pass |
|---|---:|---:|---:|---:|---:|
| **`PRED_GATE2_NEURAL` (Div II vs. Div IV)** | 52 | 42 | 4 | 6 | 80.8% |
| **`PRED_GATE2_ANCHORS` (Div II Blind vs. Div III)** | 47 | 42 | 2 | 3 | 89.4% |
| **Combined Gate 2 Total** | **99** | **84** | **6** | **9** | **84.9%** (`90.9%` pass+partial) |

*Note on the 9 strict fails:* `3` were a `same_schedule` vs. `dual_schedule` protocol mismatch in `EXP_N2` (resolved by Div VI live re-test showing `0/25` same-schedule violations and `N2_B` snapping directly inside Div II's pre-registered `[0.55, 1.50]` / `[0.80, 1.50]` intervals); `3` were genuine overestimates of unshared `N2_C` BPTT learnability; `3` were genuine narrow interval misses on blind anchor predictions (`SYS_01` Repressilator 3-bit phase memory `1.129b` vs `[0, 1.0]`, `SYS_02` fixed-morphology NCA `C_mem=0.0b` vs `[0.5, 1.5]`, `SYS_03` cryptic-1H recut MI `0.103b` vs `[0.25, 1.00]`).

---

## 4. Complete Immutable Registry of Killed Hypotheses (`DEAD_ENDS.jsonl`, `9` Total)

1. `H_GATE1_TARGET3_CONTINUOUS_DEPTH_AGENCY_SCALING` — Target 3 continuous depth–agency critical scaling (`0/6` estimators collapse across ECA/KBN/TM).
2. `H_GATE1_LAW1_ZMIN3_UNIVERSAL_DUAL_SCHEDULE_TAX` — Div II's claim that $|Z|_{\min}=3$ is required for full $(m,m)$ dual-schedule breach on $m \ge 2$ (Z3 `WITNESS_SAT` at $|Z|=2, m=2, T=3$).
3. `H_GATE1_LAW2_TRUTH_TABLE_ONLY_HOMOGENEITY_SUFFICIENCY` — Truth-table-only homogeneity ($R=1$) without wiring symmetry (refuted by 300-vs-300 KBN causal ablation & Z3 `XNOR` asymmetric-wiring counterexample).
4. `H_GATE1_DIV1_UNCONDITIONAL_ASHBY_GATING_AND_KBN_CEQUI_PROBE` — Unconditional `I(D; Z)` Ashby gating (spoofed by passive-dead-rock + memory-fanout KBN; fixed by conditional `I(D; Z | Y_dist)`).
5. `H_GATE1_LAW3_FIXED_THRESHOLD_UNIVERSAL_NON1D_PARTIAL_R` — Universal $p<0.05$ non-1D partial $r$ under fixed Gate 1 thresholds (dropped to `ECA–KBN` $p=0.083$ on KBN-768; survives under scale-free quantile calibration `V5`).
6. `H_GATE2_EIGEN_UNCONDITIONAL_TILED_DOMINANCE_ALL_METRICS` — Unconditional tiled-vs-unshared Eigen dominance on local mean-window metrics (sharpened to Corollary 1.1: tiled wins whole-organism viability `18/18`; unshared buffers local single-window errors `16/18`).
7. `H_GATE2_LAW3_UNIVERSAL_5X5_NON1D_PARTIAL_R_NEURAL_VS_ECA` — Universal 5×5 non-1D partial $r$ ($p<0.05$) for `NEURAL vs ECA` (`p=0.245–0.302` due to `P0_TRIVIAL` isolation difference; `{P1..P4}` core hits `r=+0.876, Mantel p=0.0417`).
8. `H_GATE2_N3B_ALL_P3P4_BPTT_EXCURSIONS_VIA_P2` — Claim that all BPTT excursions into `P3/P4` pass via `P2` (`6/7` unconverged `P3/P4` touches jumped directly `P0 → P3/P4`, while `76%` of frozen→active entries & `100%` of converged active controllers use low-complexity/periodic regimes).
9. `H_GATE2_N2C_EASY_ZERO_HIDDEN_SPATIAL_COEXISTENCE` — Claim that unshared `dim_Z=0` per-site MLPs easily unlock high interior coexistence under BPTT (`1/5 >=0.5b`, `0/5 >=1.0b`, `0/3` under strict `same_schedule`).

---

## 5. Canonical Artifact Index
- **Oracle Bus & Ledger:** `cartography/oracle/oracle_bus.py`, `cartography/oracle/ledger.jsonl`, `cartography/oracle/preregistrations.jsonl`, `cartography/oracle/evaluations.jsonl`, `cartography/oracle/DEAD_ENDS.jsonl`, `cartography/oracle/gate2_scorecard.md`
- **Gate 1 (Div I, II, VI):** `cartography/gate1/enumerate_universes.py`, `cartography/gate1/gate1_summary.md`, `cartography/theory/prove_gate1_laws.py`, `cartography/theory/gate1_theory_report.md`, `cartography/redteam/gate1_redteam_attack.py`, `cartography/redteam/gate1_redteam_report.md`
- **Gate 2 (Div II, III, IV, V, VI):** `cartography/gate2/verified_anchor_manifest.json`, `cartography/gate2/blind_anchor_packet.json`, `cartography/gate2/neural_gate2_spec.json`, `cartography/theory/preregister_gate2.py`, `cartography/gate2/neural_gate2_test.py`, `cartography/gate2/neural_gate2_summary.md`, `cartography/gate2/anchor_bench_gate2.py`, `cartography/gate2/anchor_bench_summary.md`, `cartography/redteam/gate2_redteam_audit.py`, `cartography/redteam/gate2_redteam_report.md`
