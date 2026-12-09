# Project Cartography (Gates 1–3): Final Established-Law Certificate & Falsification Ledger

**Workspace:** `/Users/rahim/Downloads/control-leverage-probe`  
**Cryptographic Audit Status:** `42 / 42` ledger artifacts SHA-256 verified (`ok=True`, `failed=0`), `4 / 4` pre-registrations commit-verified (`PRED_GATE2_NEURAL`, `PRED_GATE2_ANCHORS`, `PRED_GATE3_EVO`, `PRED_GATE3_NEURAL`) with strict UTC causality, `0.000` bits max dead-rock leak across all Gate 1–3 controls, `0` invented anchor-paper numbers, and **`14` killed hypotheses immutably logged in `DEAD_ENDS.jsonl`**.

---

## 1. What Law Is Genuinely Established (Non-Circular, Red-Team Survived)

After three gates of exhaustive formal enumeration, Z3 machine-checked proofs, blind cryptographic pre-registration, BPTT/Adam neural experiments, 5 verified real-data anchors, and three ruthless Div VI Red-Team falsification campaigns, **one sharp, non-circular, cross-substrate dynamical law stands firmly established**, bounded by **explicit, experimentally verified escape conditions**:

### **The Local-Latch Memory Trap & Orthogonal-Channel Law**

1. **Topological `P1` Memory Trap (`Theorem G3.1` + `G3_B1` + `G3-A`):**
   Whenever static memory (`C_mem`) is stored across **distributed, locally latched fixed points** (where no single local edit wipes all latches simultaneously: `min 1-edit C_mem > 0`), escaping static memory (`P1`) into active disturbance-rejecting control (`P2`) incurs a **genuine topological persistence barrier** that is **NOT** a weight-norm or saturation artifact:
   - **Real BPTT Neural Fine-Tuning (`G3_B1`, `N = 15` paired seeds + Div VI exact norm-matched & element-permuted controls):**
     - On all 15 paired seeds (`||W|| = 5.80` matched to `8.88e-16`), `INIT_P1` takes `158.0` mean epochs (`160` med) vs. `INIT_P0` `32.0` (`30` med), norm-matched random `INIT_RAND_HIGHNORM` `44.0` (`30` med, `+114.0` ep, $p = 0.0005$), and exact element-shuffled `INIT_P1_PERM` `60.0` (`40` med, `+98.0` ep, $p = 0.0005$).
     - On the strict `12/15` converged kick-latch seeds (`init C_mem >= 2.5b`, `||W|| = 5.10`), **`INIT_P0 = 31.7` ep**, **`INIT_RAND_HIGHNORM = 32.5` ep (`+0.6%`)**, **`INIT_P1_PERM = 36.7` ep (`+3.7%`)**, and **`INIT_P1 = 166.7` ep (`12/12` seeds slower than BOTH controls, exact $p = 0.00024$)** — proving **`96.3%–99.4%` of the 5.3× slowdown is pure structured `P1` attractor topology**.
     - **Selective Causal Weight-Decay Melt (`AdamW`):** Pulling weights back toward `P0` rescues `INIT_P1` by **`-70.0` epochs** (`166.7 → 96.7`, `15/15` hit vs. `12/15`, $p = 0.0004$), while giving **zero rescue** on exact norm-matched unstructured controls (`RAND_HN`: `-1.7` ep; `P1_PERM`: `+3.3` ep; all-15 interaction excess `+53.3` ep, $p = 0.0038$).
   - **Discrete 1-Edit Evolution (`G3-A`, prime-$L=31$ `ECA`, unseen `THRESHOLD_NET`, fully latched `KBN`):**
     - **Prime-$L=31$ `ECA`:** `P0` beats `P1` (`93.3%` vs. `80.8%`, Fisher 1s $p = 0.0032$; `8.01` vs. `12.77` steps, $p = 0.0001$; exact BFS `Rule 0 = 1` vs. `Rule 204 = 3` edits, zero-FP barrier `1` vs. `4` Z3-proved), and Forget-First `P1_RESET` significantly rescues `P1` (`80.8% → 90.8%`, McNemar $p = 0.0145$).
     - **Brand-New Unseen 4th Universe `THRESHOLD_NET` (8-node signed Ising):** `P0` beats `P1` out-of-the-box (`28.1%` vs. `12.5%`, Fisher 1s $p = 0.0233$; steps $p = 0.0097$; `3.00b` Identity collapses to `4.2%`, $p = 0.0107$) with **ZERO L1-norm confound** (`||W||_1`: `27.52` vs. `27.78`, $p = 0.699$; threshold proximity `0.392` vs. `0.391`, $p = 0.971$; identical norm-stratified odds ratios `2.81` and `2.44`).
     - **Fully Latched `KBN` (`3.00b` Identity):** Collapses nearly `4×` (`48.4% → 12.5%`, $p = 0.0015$).
   - **Non-Circular Memory Collapse Before/At Active Control (`H4`, sharpened):** Restricted strictly to `init_C_mem <= 1.50b` (where `LAW-1` imposes zero arithmetic constraint against keeping `100%` of `C_mem` at `C_step_cond = 0.75b`), `71.4%–84.3%` across `4/4` universes still shed $\ge 50\%$ `C_mem` before hit, exceeding accepted-edit-matched neutral drift (`k_acc`) in `3/4` (`p <= 0.027`) and endpoint `C_mem` collapse in `4/4` (`p <= 0.031`) — while honestly acknowledging that total-step plateau neutral drift accounts for the majority of pre-hit decay (`0/4` beat total-step `h_i - 1` neutral drift).

2. **Exact Verified Escape Conditions (Boundary Predictions That Distinguish Law From Tautology):**
   - **Global-Head Bypass (`TM`):** A single global tape head breaks `3.000b` Identity in `1` edit (`min 1-edit C_mem = 0.000b`) $\implies$ **zero trap** (`50.0%` vs. `48.4%`), matching Theorem G3.1b's local-latch prerequisite.
   - **Unlocked-Sibling Bypass (`shallow KBN`):** Heterogeneous networks with free sibling port bits bypass shallow 1-bit `P1` (`53.1%` vs. `48.4%`); the trap activates upon full-port lock-in (`12.5%`).
   - **Shared-Port Conservation & Full-Symmetry Orthogonal Channel Escape (`LAW-1` & `LAW-2` + Eigen Corollary 1.1):**
     - Same-schedule shared $m$-bit ports strictly obey $C_{\text{mem}}(Y) + C_{\text{step}}^{\text{cond}}(Y) \le m$ (`0` violations across all discrete universes, `180+45` BPTT RNNs, `25` strict `same_schedule` NCAs, and `5` real-data anchors), gated by conditional Ashby sink $I(D; Z \mid Y_{\text{dist}})$ (`|Z| >= 2^{k_2}`).
     - Under **full structural symmetry** (weight-shared tiled cells + symmetric local wiring), interior coexistence is forbidden (`0%` in `N2_A`, `0/256` prime-$L=31$ ECA, `0/16` tiled KBN, `0/64` 1-ch 2D NCA). Paying a compact **orthogonal hidden-channel tax** (`dim_Z >= 1`, `N2_B`) unlocks `100%` coexistence (`3/3 >= 0.5b` strict `same_schedule`, `100% >= 1.0b` dual-schedule), spontaneously enables dual-schedule `6.000b` temporal discrimination (`EXP_N1`, `15/15 PASS`, `|Z| >= 2` state tax), and beats unshared per-site weights `18/18` on whole-organism worst-window Eigen noisy-copy survival (while unshared weights win `16/18` on localized mean-window buffering — Corollary 1.1).

3. **Sharpened Substrate-Independent `{P1..P4}` Adjacency (`LAW-3`):**
   - Scale-free `V5` 1-edit behavioral adjacency aligns across `KBN`, `TM`, and 4-bit quantized neural nets (`NEURAL–KBN r = +0.792`, partial `+0.702 p = 0.0004`, Mantel `p = 0.0083`; `NEURAL–TM r = +0.732`, partial `+0.587 p = 0.0050`, Mantel `p = 0.0333`; `{P1..P4}` `NEURAL–ECA_V5 r = +0.876`, Mantel `p = 0.0417`), preserving universal `P3 ↔ P4` enrichment and `P1`-chasm isolation across all formalisms.

---

## 2. Complete Falsification Ledger (`14` Permanently Killed Claims in `DEAD_ENDS.jsonl`)

### Gate 1 Kills (`5`)
1. `H_GATE1_TARGET3_CONTINUOUS_DEPTH_AGENCY_SCALING` — Edge-of-chaos continuous depth–agency critical scaling (`0/6` estimators collapse; `100%` of converged BPTT controllers sit in low-complexity `P2/P0/P1`).
2. `H_GATE1_LAW1_ZMIN3_UNIVERSAL_DUAL_SCHEDULE_TAX` — Universal $|Z|_{\min} = 3$ dual-schedule full-breach claim (Z3 `WITNESS_SAT` at $|Z|=2, m=2, T=3$).
3. `H_GATE1_LAW2_TRUTH_TABLE_ONLY_HOMOGENEITY_SUFFICIENCY` — Truth-table-only homogeneity ($R=1$) without wiring symmetry (refuted by 300-vs-300 KBN ablation & Z3 `XNOR` witness).
4. `H_GATE1_DIV1_UNCONDITIONAL_ASHBY_GATING_AND_KBN_CEQUI_PROBE` — Unconditional `I(D; Z)` Ashby gating (spoofed by passive-dead-rock + memory-fanout; replaced by conditional `I(D; Z | Y_dist)`).
5. `H_GATE1_LAW3_FIXED_THRESHOLD_UNIVERSAL_NON1D_PARTIAL_R` — Fixed-threshold universal $p < 0.05$ beyond-1D partial $r$ (`ECA–KBN` $p = 0.083$ on KBN-768).

### Gate 2 Kills (`4`)
6. `H_GATE2_EIGEN_UNCONDITIONAL_TILED_DOMINANCE_ALL_METRICS` — Unconditional tiled-vs-unshared Eigen dominance across local mean-window metrics (sharpened to Corollary 1.1).
7. `H_GATE2_LAW3_UNIVERSAL_5X5_NON1D_PARTIAL_R_NEURAL_VS_ECA` — Full 5×5 `NEURAL–ECA` beyond-1D partial $r$ ($p = 0.245–0.302$; traced to `P0` bit-width isolation).
8. `H_GATE2_N3B_ALL_P3P4_BPTT_EXCURSIONS_VIA_P2` — Claim that all BPTT `P3/P4` excursions pass via `P2` (`6/7` unconverged touches jumped `P0 → P3/P4`).
9. `H_GATE2_N2C_EASY_ZERO_HIDDEN_SPATIAL_COEXISTENCE` — Easy BPTT coexistence in unshared `dim_Z = 0` per-site MLPs (`0% >= 1.0b`, `0/3` strict `same_schedule`).

### Gate 3 Kills (`5`)
10. `H_GATE3_UNIVERSAL_NATURAL_SHALLOW_P1_MEMORY_TRAP_AND_LINEAR_DEPTH_SLOPE` — Shallow natural `P0 > P1` (`2/4`, failed KBN/TM), linear within-`P1` depth slope (`0/4`), and `TM` `3.00b` Identity trap.
11. `H_GATE3_UNIVERSAL_DISCRETE_P1_RESET_CAUSAL_RESCUE` — Universal discrete `P1_RESET` rescue (only `1/4` [ECA] significant at $p < 0.05$; hurts KBN `-14.1%`).
12. `H_GATE3_B2_UNIVERSAL_NORM_OVERSHOOT_CONTRACTION_LE_085_IN_GROKKING` — Universal `<= 0.85` norm overshoot-contraction dip in grokking (`z^2` hit `0.878`; `ReLU+MSE` grokked `96.3%` with `0/3` early norm dip).
13. `H_GATE3_C_SPONTANEOUS_ORTHOGONAL_DOUBLE_DISSOCIATION_AND_SCALE_FREE_ASHBY_ABLATION` — Spontaneous orthogonal neuron-bank double dissociation & per-neuron `I(D; Z_j | Y_dist)` surgical detector (**devastating kill:** `ABL_TOP2_MEM` hurt `C_step` more than `ABL_TOP2_ASHBY`, `quantile_bin` inverted, and dumb zero-label `std(Z_j)`, `||W_out||`, and `||W_in||` ALL beat `fixed_bin` `s_j` at $p \le 0.04$).
14. `H_GATE3_H4_LITERAL_P0_DETOUR_AND_TOTAL_STEP_EXCESS_OVER_NEUTRAL_DRIFT` — Literal `P0_TRIVIAL` detour & total-step `h_i - 1` neutral-drift excess (`0/4` beat total-step drift; sharpened to `k_acc` & endpoint memory-expulsion force).

---

## 3. Gate 3 Master Artifact Index
- **Z3 Formal Proofs & Pre-Registration (Div II):** `cartography/gate3/prove_gate3_memory_trap.py`, `cartography/gate3/gate3_theory_report.md`, `cartography/gate3/preregister_gate3.py`
- **4-Universe Evolution (Div I):** `cartography/gate3/evo_memory_trap_test.py`, `cartography/gate3/evo_memory_trap_summary.md`
- **Neural Fine-Tuning, Grokking & Ablation (Div IV):** `cartography/gate3/neural_gate3_test.py`, `cartography/gate3/neural_gate3_summary.md`
- **Blind Oracle Scoring (Div V):** `cartography/oracle/score_gate3.py`, `cartography/oracle/gate3_scorecard.md`, `cartography/oracle/ledger.jsonl`, `cartography/oracle/DEAD_ENDS.jsonl`
- **Red-Team Confound & Mechanism Audit (Div VI):** `cartography/redteam/gate3_redteam_audit.py`, `cartography/redteam/gate3_redteam_report.md`
