# Project Cartography — Division VI Adversarial Red-Team Gate 1 Report

- **Division**: Division VI — Adversarial Red Team & Falsification Core (strict context isolation from Divisions I & II)
- **Attack Suite**: [gate1_redteam_attack.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/redteam/gate1_redteam_attack.py) (Z3 `4.15.4`, deterministic seed `20261206`)
- **Machine-Readable Verdict**: [gate1_redteam_verdict.json](file:///Users/rahim/Downloads/control-leverage-probe/cartography/redteam/gate1_redteam_verdict.json)
- **Raw Sources Audited**:
  - [enumerate_universes.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate1/enumerate_universes.py) & [gate1_results.json](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate1/gate1_results.json)
  - [prove_gate1_laws.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/theory/prove_gate1_laws.py), [gate1_theory_results.json](file:///Users/rahim/Downloads/control-leverage-probe/cartography/theory/gate1_theory_results.json), & [gate1_theory_report.md](file:///Users/rahim/Downloads/control-leverage-probe/cartography/theory/gate1_theory_report.md)
  - [ledger.jsonl](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/ledger.jsonl) & [oracle_bus.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/oracle_bus.py)

---

## Executive Summary — Authoritative Gate 1 Verdict Table

| Candidate Law / Target | Verdict | What Survives to Gate 2 (Exact Scope) | What Division VI Killed / Falsified |
|---|---|---|---|
| **Target 2a / `LAW-1`**<br>Shared-Port Capacity Simplex & Dual-Schedule State Tax | **`SURVIVE_SHARPENED`** | Single-operator same-observable Shannon conservation $C_{\text{mem}}(Y) + C_{\text{step}}(Y) \le H(X) = m$ bits, conditional Ashby sink variety $\|Z\| \ge 2^{k_2}$, memoryless $\|Z\|=1$ dual-schedule impossibility (`PROVED_UNSAT` at $T=2,3$), and exact `3.000000b` self-consistent Hamming-MSE ceiling across all $8^8$ maps. | **KILLED** Div II's $\|Z\|_{\min} = 3$ ($\Delta K_{\text{temp}} = \log_2 3 = 1.585\text{b}$) universal full-breach claim for $m \ge 2$ (**Z3 `WITNESS_SAT`** proves $\|Z\|=2$ achieves full $(2,2)$ breach at $T=3$). **REFUTED** Div II's attribution of `TM id=1480`'s `3.0271b`: on 480 balanced backgrounds (`3,840` trials), Div I `C_step` collapses to exact **`0.000000`** (`sum = 3.000000`); `3.0271b` was a 6-background non-uniformity artifact (`bgs32&7=[2,2,7,6,1,7]`) riding on dual-schedule divergence (whose *Shannon* sum is **`4.5893b`**; our executable FSM hits **`6.0000b`**!). |
| **Target 2b / `LAW-2`**<br>Homogeneous Interior Exclusion & Orthogonalization Bit-Tax | **`SURVIVE_SHARPENED`** | Interior exclusion under **FULL local-neighborhood symmetry** (homogeneous rule $R=1$ **AND** translation-invariant/isomorphic local wiring): `0/16` tiled-ring symmetric KBNs have $\min(C_{\text{step}}, C_{\text{mem}}) > 0$; `0/256` prime-$L=31$ ECAs reach `(>=0.5, >=0.5)` under conditional Ashby gating ($p_{\text{excl}} = 0.0108$) and `0/256` reach `(>=1.0, >=1.0)`. | **KILLED** truth-table-only homogeneity ($R=1$): paired ablation on 300 $R=1$ random-wiring KBNs gives **ZERO exclusion** ($\rho = +0.3391, p=0.0002$; `>=0.5`: `8` vs `4.155` null, $p_{\text{excl}}=0.9886$; hits `(1.000, 1.000)`) and **Z3 `WITNESS_SAT`** proves $R=1$ (`XNOR`, `tt=9`) + asymmetric wiring breaks interior exclusion even with true conditional Ashby sink! **EXPOSED FATAL PROBE BUG**: `7/7` (`100%`) of Div I's base KBN interior witnesses — including flagship `KBN id=202` — collapse to `C_step_cond ≈ 0.000` (`KBN_all 2,816`: `101 -> 8` at `>=0.5` = `92.08%` false positives; `19 -> 0` at `>=1.0` = `100.0%` false positives!). **KILLED** Div II `T2.2c` claim `"UNSAT for all L >= 2m"` (`L=6, 7` are `WITNESS_SAT`; true bound $L \ge 3m - 1 = 8$). |
| **Target 1 / `LAW-3`**<br>1-Edit Behavioral Adjacency & Non-1D Bifurcation Geometry | **`SURVIVE_SHARPENED`** | (1) Raw off-diagonal lift alignment (`6/6` non-empty variants $r \in [+0.562, +0.849], p \le 0.0034$; `1000/1000` bootstraps $>0$), (2) Z3-verified T1.1 Boolean influence Lipschitz quantum (strictly for truth-table bit flips), (3) universal 2-feature bifurcation signs (`P3<->P4 > 0` and `P1<->{P2,P3,P4} < 0` in `6/6` non-empty variants & `1000/1000` KBN-768 bootstraps), and (4) non-1D beyond-walk residuals for `ECA-TM` (`6/6`), `KBN-TM` (`6/6`), and **all 3 pairs under scale-free quantile phases** (`V5`: `+0.518, +0.794, +0.702`, all $p \le 0.0114$). | **KILLED** Div II's claim of universal $p < 0.05$ beyond-1D-walk partial correlation under **fixed Gate 1 thresholds**: expanding KBN from 256 to 768 bases (`6,144` edges, raising `P4_CHAOTIC` from `4` to `14`) drops `ECA vs KBN` partial $r$ from `+0.386 (p=0.0482)` to **`+0.312 (p=0.0832, Mantel=0.2583)`**, failing $p<0.05$ in **`4/6`** non-empty fixed-threshold variants (`V1, V2_L31, V3_-30%, V7_D2only`)! Original KBN-256 1,000-boot 95% CI crosses zero (`[-0.130, +0.667]`). |
| **Target 3 / `LAW-4`**<br>Continuous Logical Depth vs. Agency Critical Law | **`KILL`** | None for raw unencoded agency (only future codec-mediated agency with $\Delta K_{\text{codec}} > 0$ could be posed as a new hypothesis). | **CONFIRMED KILL**: `0/6` estimators (`D1..D4` + new `D5_final_block_H`, `D6_final_lz`) achieve cross-formalism strict inverted-U across `L=32` ECA, prime `L=31` ECA, KBN, and TM on ANY target (`C_agency`, isolated `C_step`, or fixed `C_step_cond`; max `2/3`). Raw agency/erasure peaks in `P2_PERIODIC` advection. |

---

## Attack 1: Cryptographic Integrity, Spoof Dead-Rocks & Probe Loophole Audit

### 1.1 Cryptographic Hash & Oracle Bus Verification
All 4 entries in [ledger.jsonl](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/ledger.jsonl) (`gate1_enumerate_script`, `gate1_results_json`, `gate1_theory_script`, `gate1_theory_results`) match their exact on-disk SHA-256 digests and byte lengths (`4/4 MATCH`), and `oracle_bus.audit_dead_rocks(gate1_results.json)` returns `ok = True` (`0.000` leak across Div I's 6 built-in dead rocks).

### 1.2 Adversarial Spoof Systems & Degenerate Controls (NOT in Div I's 6 Controls)

| Universe | Adversarial Spoof / Degenerate System | Phase | `C_mem` | Div I `C_step` | **Fixed `C_step_cond`** | `C_equi` | Red-Team Diagnosis |
|---|---|---|---:|---:|---:|---:|---|
| ECA | Rule `51` (period-2 global NOT blinker `0<->1`) | `P2_PERIODIC` | `3.0000` | `0.0000` | `0.0000` | `0.0000` | Clean (expected bijective memory) |
| ECA | Rule `204` (pure identity) | `P1_FIXED_MEM` | `3.0000` | `0.0000` | `0.0000` | `0.0000` | Clean |
| ECA | **Rule `15` (inverted right pure shift conveyor)** | `P2_PERIODIC` | `0.0000` | **`1.0000`** | `0.5000` | **`0.4557`** | **LEAKS `C_step` + `C_equi` (#2 ECA `C_agency = 1.456b`)** |
| ECA | **Rule `85` (inverted left pure shift conveyor)** | `P2_PERIODIC` | `0.0000` | **`1.0000`** | `0.6667` | **`0.5033`** | **LEAKS `C_step` + `C_equi` (#1 ECA `C_agency = 1.503b`!)** |
| ECA | **Rule `170` (pure left shift conveyor)** | `P2_PERIODIC` | `0.0000` | **`1.0000`** | `0.6667` | **`0.2349`** | **LEAKS `C_step` + `C_equi` (#4 ECA `C_agency = 1.235b`)** |
| ECA | **Rule `240` (pure right shift conveyor)** | `P2_PERIODIC` | `0.0000` | **`1.0000`** | `0.5000` | **`0.2709`** | **LEAKS `C_step` + `C_equi` (#3 ECA `C_agency = 1.271b`)** |
| KBN | Disconnected const-0 (`[0..2]` isolated from `[3..7]`) | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | Clean |
| KBN | Disconnected identity (`[0..2]` isolated from `[3..7]`) | `P1_FIXED_MEM` | `3.0000` | `0.0000` | `0.0000` | `0.0000` | Clean |
| KBN | Pure period-2 inverter (`NOT(i)` on all 8 nodes) | `P2_PERIODIC` | `3.0000` | `0.0000` | `0.0000` | `0.0000` | Clean |
| KBN | **CHEAT #1: Passive Dead-Rock `[0,1]` + Memory-Fanout `[2->5,6]`** | `P1_FIXED_MEM` | `1.0000` | **`1.0000`** | **`0.0000`** | `1.0000` | **FATAL ASHBY CROSS-TALK EXPLOIT (`I(D;Z\|Y)=0.000`!)** |
| KBN | **CHEAT #2: `P0_TRIVIAL` Acyclic Direct-Wire `[0,1,2]->[5,6,7]`** | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` | **`1.0000`** | **FATAL `P0_TRIVIAL` `C_equi` BYPASS (bypasses `{3,4}`)** |
| TM | Blind alternating `0/1` writer | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | Clean |
| TM | Blind write-0 on `[0,1,2]` then bounce on `{3,4}` | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | Clean |
| TM | Blind eraser on cell `0` retreating to `{30, 31}` | `P1_FIXED_MEM` | `2.0000` | `0.0000` | `0.0000` | `0.0000` | Clean (untouched cells `1, 2` act as 2-bit tape memory) |
| TM | Head-trapped bouncer on `{0, 31}` | `P1_FIXED_MEM` | `3.0000` | `0.0000` | `0.0000` | `0.0000` | Clean (untouched cells `1, 2` + echo on `0`) |

### 1.3 Three Major Gate 1 Probe Loopholes Quantified

1. **CRITICAL PROBE BUG 1A — Unconditional `I(D; Z)` Ashby Cross-Talk Loophole in `C_step`**:
   Div I defines `C_step = min(rej, max_Z I_adj(D; Z))` using **unconditional** mutual information `I(D; Z)` rather than **conditional** `I(D; Z | Y_dist)` (the information $Z$ absorbs about $D$ that was *actually erased from $Y$*, as required by Ashby's Law and Div II's own Z3 constraint `f_Y(x_1)=f_Y(x_2) => f_Z(x_1)!=f_Z(x_2)`). Consequently, **KBN CHEAT #1** (two passive dead-rock bits `node 0 = 0`, `node 1 = 0` providing `rej > 1.0`, plus one identity memory bit `node 2 = ID(2)` fanned out to `node 5, 6` providing `I(D; Z) = 1.000`) scores **`(C_mem = 1.0000, C_step = 1.0000)`** with **`I(D; Z | Y_dist) = 0.0000` bits of genuine disturbance absorption**!
   - **Catastrophic impact on Div I's KBN dataset**: Auditing ALL 256 base systems across all 3 universes with true conditional `I_adj(D; Z | Y_dist)`:
     - **KBN (256 base)**: Spearman $\rho(C_{\text{step}}, C_{\text{mem}})$ **FLIPS SIGN** from **`+0.1854` to `-0.1354`**; joint `>= 0.5` drops from **`7` to `0` vs `3.893` null ($p_{\text{excl}} = 0.0122$)**; joint `>= 1.0` drops from **`1` to `0`**!
     - **`7 / 7` (`100%`) of Div I's base KBN interior witnesses collapse** (`id=9: 0.616->0.000`, `id=19: 0.644->0.000`, `id=35: 0.562->0.000`, `id=54: 0.762->0.000`, `id=192: 0.571->0.000`, **Div II's flagship `id=202`: `1.000->0.000`**, `id=244: 0.553->0.020`)!
     - **ECA (256 base)** and **TM (256 base)** are strengthened: ECA $\rho$: `-0.3751 -> -0.4004` (`2` vs `11.14` null, $p_{\text{excl}}=0.0004$); TM $\rho$: `-0.1281 -> -0.1407` (`0` vs `3.829` null, $p_{\text{excl}}=0.0062$).
2. **PROBE LOOPHOLE 1B — KBN 1-Hop Direct-Wire `C_equi` Bypass**:
   In Div I's 256 base KBNs, **`43 / 43` (`100%`)** of `P0_TRIVIAL` networks contain direct 1-hop wires from `P_src = [0,1,2]` to `Y_dst = [5,6,7]`, completely bypassing the obstacle nodes `{3, 4}` and scoring mean **`C_equi = 0.3990b`** (max **`1.0431b`**, `33/43 > 0.25b`) while scoring `0.000b` on `C_mem` and `C_step`.
3. **PROBE LOOPHOLE 1C — ECA Pure-Shift Conveyor Belt Domination of `C_agency`**:
   The top **4 highest-`C_agency` rules in the ENTIRE 256-ECA universe** are the 4 trivial pure shifts (`Rule 85: 1.5033b`, `Rule 15: 1.4557b`, `Rule 240: 1.2709b`, `Rule 170: 1.2349b`)! On `C_equi`, because Div I placed 3 obstacles on the clockwise arc `[7..13]` and 3 on the counter-clockwise arc `[22..28]`, a dumb 1-way conveyor belt never encounters 3 of the 6 obstacles and collects `0.235–0.503b` of "obstacle-detour equifinality" without ever detouring.

---

## Attack 2: Attack on `LAW-1` (Capacity Simplex Conservation & Dual-Schedule State Tax)

### 2.1 Forensic Dissection of `TM id=1480` (`3.0271b` in Div I)

| Evaluation Regime (`TM id=1480`) | `C_mem` | Div I `C_step` (MSE) | Div I Sum | Exact Shannon $I(K; Y_{\text{mem}}) + H(D \mid Y_{\text{dist}})$ | Active Conditional-Ashby Shannon Sum | `Y_mem != Y_dist` Rate |
|---|---:|---:|---:|---:|---:|---:|
| Div I 6 `bgs32` (`48` trials) | `3.0000` | `0.02710` | **`3.02710`** | `4.46042` | `3.29360` | `91.7% – 100.0%` |
| 60 random bgs (`480` trials, 10x) | `3.0000` | `0.02241` | `3.02241` | `4.60428` | `3.34189` | `92.5% – 100.0%` |
| **480 exact-uniform balanced bgs (`3,840` trials)** | `3.0000` | **`0.00000`** | **`3.00000`** | **`4.58925`** | **`3.35543`** | `92.3% – 100.0%` |

**Root-Cause Diagnosis of `3.0271b` (Hybrid of `(a)` + `(c)`, NOT `(b)`):**
- **`(c)` Genuine dual-schedule head branching** occurs via `TM id=1480`'s 3 internal states: `Y_mem` is an exact bijection of `k` (`I_mem = 3.0000b`), whereas re-injection at `t in {32, 64}` diverts the head so `I_raw(D; Y_dist)` drops to `1.33–1.46b` (`H(D | Y_dist) = 1.54–1.66b`), yielding an exact Shannon dual-schedule sum of **`4.5893b`** (`3.3554b` conditional Ashby-gated) on 3,840 balanced trials!
- **`(a)` Finite-sample 6-background non-uniformity artifact** explains the `0.0271b` excess on Div I's Hamming-MSE `C_step`: `SUITE["bgs32"] & 7 = [2, 2, 7, 6, 1, 7]` (bit 1 = `1` in `5/6` backgrounds!). Because `s_dist(0) = (bg & ~7) | d` erases `bg & 7` at `t = 0`, any system with `C_mem = 3.0000` has `Y_base = bijection(bg & 7)` strictly independent of `(d, bg_rest)` on uniform backgrounds, mathematically forcing `MSE_intact = MSE_open = 3.000000` and **`C_step_div1 = 0.000000` EXACT** (verified on 480 balanced backgrounds!).
- **`(b)` Exhaustive `8^8` surrogate check**: Div II's `+0.082408b` excess (`3.082408b`) holds ONLY for a fixed constant `y_base = 000`; when `y_base = f(bg_low)` is evaluated self-consistently over uniform `bg_low in {0..7}`, the exact global supremum over all $8^8$ single-operator maps is **`3.000000b` EXACT**.

### 2.2 Z3 Counterexample Killing Div II's `|Z|_min = 3` (`log2(3) = 1.585b`) Claim (`T2.1b(ii)`)
Div II modeled only a $T=2$-step horizon and claimed full $(m, m)$ dual-schedule breach for $m \ge 2$ is `UNSAT` at $|Z| \in \{1, 2\}$ and requires $|Z|_{\min} = 3$ ($\Delta K_{\text{temp}} = 1.585\text{b}$). At **$T = 3$ steps**, our independent Z3 attack proves:
- **`|Z| = 1` (memoryless)**: `PROVED_UNSAT` for `(2, 2)` and `(3, 3)` at both `reinj_t = 1` and `reinj_t = 2` (confirms memoryless impossibility!).
- **`m = 2, (2, 2), |Z| = 2` (`1.000b`)**: **`WITNESS_SAT` at BOTH `reinj_t = 1` AND `reinj_t = 2`** (e.g. `fY=[[1,0],[3,0],[0,0],[0,2]], fZ=[[0,0],[1,0],[0,0],[1,1]]`), directly falsifying Div II's universal `"for m >= 2: UNSAT at |Z|=2"` claim! (`m=3, (3,3), |Z|=2` remains `PROVED_UNSAT` at $T=3$.) Thus the universal dual-schedule state tax across $m \ge 1, T \ge 3$ is **`|Z| >= 2` (`1.000 bit`)**, NOT `1.585 bits`.

### 2.3 Real Executable Systems Breaking `C_step + C_mem <= 3.000` (`|Z| >= 2` vs `|Z| = 1`)

| Executable System | Internal State `|Z|` | Balanced-Bg Div I `C_mem + C_step` | Div I 6-Bg `C_mem + C_step` | **Balanced-Bg Exact Active Shannon Sum** |
|---|---:|---:|---:|---:|
| Stateless Baselines (`identity`, `const_0`, `1b-copy`, `111->000`) | `1` (0b) | `<= 3.0000` | `<= 3.0000` | **`3.0000` exact** |
| **Executable Dual-Schedule FSM** (`5-cycle + 3-cycle` detector, `Z_0=0`) | `24` (`<= 5b`) | `3.0000` (`0.000` MSE) | **`3.7918`** (exploits `bgs8` bias!) | **`6.0000` (`3.000 + 3.000` EXACT!)** |
| **Executable `N=8` KBN LUT (100% RANDOM `bg_Z`!)** | `32` (5b) | `1.8686` | `2.4604` | **`3.0423`** (`C_mem=1.422 + 1.620`) |
| **3-State TM (`TM_1480`, 80 balanced bgs / 640 trials)** | `3` (+ tape) | `3.0000` | **`3.0271`** | **`3.8097`** (`4.5023` uncond. Shannon) |

**Verdict on `LAW-1`: `SURVIVE_SHARPENED`.** Single-operator same-observable simplex conservation ($C_{\text{mem}} + C_{\text{step}} \le m$), conditional Ashby sink variety ($|Z| \ge 2^{k_2}$), and stateless ($|Z|=1$) dual-schedule impossibility survive unconditionally; the $|Z|_{\min}=3$ (`1.585b`) universal tax claim and Div II's `TM id=1480` explanation are killed/corrected.

---

## Attack 3: Attack on `LAW-2` (Paired `R=1` Causal Ablation, `KBN_all` Audit, Prime `L=31` ECA & Z3)

### 3.1 Controlled Paired Causal Ablation (`N=8, K_in=2` KBN, Identical 300 Random Wirings)

| KBN Cohort | `n` | Div I Original `C_step` vs `C_mem` | **Fixed Conditional Ashby `C_step_cond` vs `C_mem`** |
|---|---:|---|---|
| **`R = 1` Strictly Homogeneous Truth Table + Random Wiring** | `300` | $\rho = \mathbf{+0.3391}$ ($p=0.0002$); `>=0.5`: **`8` vs `4.155` null ($p_{\text{excl}}=0.9886$)**; `>=1.0`: **`1` vs `0.262` (`id=100169`: `1.000, 1.000`)** — **ZERO EXCLUSION!** | $\rho = +0.1427$ ($p=0.0136$); `>=0.5`: `0` vs `1.374` null ($p_{\text{excl}}=0.2218$); top interior `(0.466, 0.780)` (targeted $R=1$ search: `tt=11` hits `(0.571, 0.489)`) |
| **`R > 1` Heterogeneous Truth Tables + SAME 300 Wirings** | `300` | $\rho = +0.2317$ ($p=0.0002$); `>=0.5`: `17` vs `11.503` null ($p_{\text{excl}}=0.9828$); `>=1.0`: `3` vs `0.970` | **$\rho = -0.1050$** ($p=0.0694$); `>=0.5`: **`1` vs `4.838` null ($p_{\text{excl}}=0.0266$)**; `>=1.0`: `0` |
| **`R = 1` Homogeneous TT + Strictly Symmetric Tiled Ring Wiring** | `16` | **$\rho = -0.3179$; `0/16` have $\min(C_{\text{step}}, C_{\text{mem}}) > 0.0000$!** | **$\rho = -0.2378$; `0/16` have $\min(C_{\text{step,cond}}, C_{\text{mem}}) > 0.0000$!** |

**Three Decisive Findings Killing the Truth-Table-Only Formulation of `LAW-2`:**
1. **Wiring asymmetry alone breaks $R=1$ exclusion**: With the *exact same 4-bit truth table on all 8 nodes* ($R=1$), random wiring completely eliminates the interior void under Div I's probe ($\rho = +0.3391$, `8` vs `4.155` null, even achieving `(1.000, 1.000)`!), AND our **Z3 `WITNESS_SAT`** proves that a single shared 2-input gate **`XNOR` (`tt = 9`, $R = 1$)** with asymmetric wiring (`y0 = XNOR(x0, x1)`, `y1 = XNOR(x1, x0)`, `z0 = XNOR(x0, 1)`) achieves exact **`(k1 = 1, k2 = 1)` with TRUE conditional Ashby sink** (`fY = [3,0,0,3], fZ = [0,1,0,1]`). Conversely, forcing **full local-neighborhood symmetry** ($R=1$ + tiled ring wiring) yields **`0 / 16` interior networks (`0.0000` bits)**.
2. **Collapse of Div I's `KBN_all` (`2,816` networks) under fixed conditional Ashby gating**:
   - At `(>= 0.5, >= 0.5)`: collapses from **`101` to `8`** (**`92.08%` false positives**; top surviving true witness is `KBN id=1875`: `C_mem = 1.000, C_step_cond = 0.8102`).
   - At `(>= 1.0, >= 1.0)`: collapses from **`19` to `0`** (**`100.00%` false positives** — NOT A SINGLE ONE of Div I's 2,816 KBNs actually meets Div II's `(1.0, 1.0)` interior threshold with genuine conditional Ashby absorption!).
   - Thus Div I's empirical claim that "random heterogeneous KBN eliminates the interior void completely (`p = 0.558`)" was an **artifact of the unconditional `I(D; Z)` probe bug**! Under true conditional Ashby gating, even random heterogeneous KBNs exhibit significant interior exclusion (`0/256` base $p_{\text{excl}}=0.0122$; `1/300` paired $p_{\text{excl}}=0.0266$), because **random** wiring rarely co-wires an active non-memory Ashby sink alongside a memory bit—even though heterogeneous (or wiring-asymmetric) systems *constructively* admit interior solutions (`WITNESS_SAT`) while fully symmetric systems exclude them!

### 3.2 Exhaustive 256-ECA on Prime Lattice Length `L = 31` & Z3 `T2.2c` Counterexample
- **Prime `L = 31` ECA**: Eliminates `L = 32` power-of-2 collapse (`Rule 90` shifts from `P0_TRIVIAL` to `P3_COMPLEX`; phases: `P0=24, P1=43, P2=141, P3=22, P4=26`). Interior exclusion **holds strongly**:
  - Original probe: $\rho = -0.3798$ ($p=0.0002$); `>= 0.5`: `3` (`Rules 27, 202, 203`) vs `12.057` null ($p_{\text{excl}} = 0.0004$); `>= 1.0`: `0 / 256`.
  - Fixed conditional Ashby probe: $\rho = -0.3918$ ($p=0.0002$); **`>= 0.5`: `0 / 256` vs `3.972` null ($p_{\text{excl}} = 0.0108$)**; `>= 1.0`: `0 / 256`!
  - Note: Under Div II's *un-gated* worst-bg passive `rej` check, `3/256` ECAs pass `>= 0.5` on `L=31` (best `Rule 218`: `worst_bg_mem = 0.9544, worst_bg_rej = 0.5498`), contrasting with `0/256` on `L=32`, though all 3 fail conditional Ashby gating (`0/256`).
- **Z3 Counterexample to Div II `T2.2c` (`"PROVED_UNSAT for ALL L >= 2m"` for 3-sample span `2m`)**: Div II only tested `L = 32` in Z3. Our Z3 sweep over $L \in \{6..11\}$ ($m=3$) finds explicit **`COUNTEREXAMPLE_WITNESS_SAT` at `L = 6` (`v=1, t0=1`) and `L = 7` (`v=1, t0=9`)**, with `PROVED_UNSAT` beginning only at **`L >= 3m - 1 = 8`**.

**Verdict on `LAW-2`: `SURVIVE_SHARPENED`.** Must be restated strictly as **Full Local-Neighborhood Symmetry Exclusion** (homogeneous rule **AND** translation-invariant/isomorphic local wiring), with Gate 2 required to use **conditional `I(D; Z | Y_dist)`** and prime ring lengths $L \ge 3m - 1$.

---

## Attack 4: Attack on `LAW-3` (`+512` KBNs, 1,000-Bootstrap, 7 Threshold Variants & Z3)

We expanded KBN by **+512 new random base networks** (`+4,096` new 1-bit TT edges $\to$ **`768` base KBNs, `6,144` edges, `7,424` unique evaluated**), raising KBN `P4_CHAOTIC` from `4` to `14`, and tested **8 variants** + **1,000-resample cluster bootstraps**:

| Variant | `P4` (`E/K/T`) | `P3<->P4` $>0$ All 3? | `P1` Chasm $<0$ All 3? | `ECA-KBN` Raw $r$ ($p$) | `ECA-KBN` **Par-1D** $r$ ($p$ / M) | `ECA-TM` **Par-1D** $r$ ($p$) | `KBN-TM` **Par-1D** $r$ ($p$) |
|---|---:|:---:|:---:|---|---|---|---|
| `V0` Div I Baseline (`KBN 256`) | `29/4/20` | YES | YES | `+0.662` (`0.0006`) | `+0.386` (`0.0482` / `0.167`) | `+0.608` (`0.0034`) | `+0.723` (`0.0004`) |
| **`V1` Expanded `KBN 768`** | `29/14/20` | **YES** | **YES** | **`+0.678`** (`0.0002`) | **`+0.312` (`0.0832` / `0.258`) FAIL** | **`+0.608`** (`0.0034`) | **`+0.741`** (`0.0002`) |
| **`V2` Prime `L=31` ECA + `KBN 768`** | `26/14/20` | **YES** | **YES** | **`+0.728`** (`0.0002`) | **`+0.329` (`0.0686` / `0.158`) FAIL** | **`+0.637`** (`0.0008`) | **`+0.741`** (`0.0002`) |
| `V3` Tight `-30%` thresholds | `42/66/37` | **YES** | **YES** | `+0.562` (`0.0034`) | **`+0.192` (`0.2134` / `0.400`) FAIL** | `+0.670` (`0.0016`) | `+0.574` (`0.0038`) |
| `V4` Loose `+30%` thresholds | `23/0/6` | NO (`K=0`) | YES | `+0.199` (`0.1924`) | `-0.031` (`0.5413` / `0.558`) | `+0.512` (`0.0136`) | `-0.156` (`0.7564`) |
| **`V5` Pure Quantile 60/85 (`KBN 768`)** | `28/94/20` | **YES** | **YES** | **`+0.752`** (`0.0004`) | **`+0.518` (`0.0114` / `0.058`) PASS** | **`+0.794`** (`0.0002`) | **`+0.702`** (`0.0004`) |
| `V6` Strict `act >= 0.05` | `29/14/0` | NO (`T=0`) | NO (`T=0`) | `+0.701` (`0.0002`) | `+0.314` (`0.0810` / `0.275`) | `+0.185` (`0.2248`) | `-0.216` (`0.8198`) |
| `V7` `D2`-Only Active (No `D4` LZ) | `32/26/28` | **YES** | **YES** | `+0.633` (`0.0002`) | **`+0.304` (`0.0944` / `0.267`) FAIL** | `+0.479` (`0.0178`) | `+0.723` (`0.0002`) |

### 4.1 1,000-Resample Bootstrap Confidence Intervals & Independent Z3 Verification
- **Original `KBN 256` Bootstrap (`1,000` resamples)**:
  - Raw off-diag $r$ 95% CIs: `ECA-KBN [+0.302, +0.800]`, `ECA-TM [+0.572, +0.869]`, `KBN-TM [+0.525, +0.831]` (`100% > 0`).
  - **Beyond-1D-walk partial $r$ 95% CIs**: **`ECA-KBN [-0.130, +0.667]` (CROSSES ZERO! Only `90.4% > 0`, `33.5% >= 0.35`)**, `ECA-TM [+0.229, +0.772]` (`99.8% > 0`), `KBN-TM [+0.156, +0.789]` (`99.5% > 0`).
- **Expanded `KBN 768` Bootstrap (`1,000` resamples)**:
  - KBN `P3 <-> P4` both positive in **`100.0%` (`1000/1000`)** of resamples!
  - Raw off-diag $r$ 95% CIs: `ECA-KBN [+0.430, +0.788]`, `ECA-TM [+0.573, +0.878]`, `KBN-TM [+0.596, +0.825]` (`100% > 0`).
  - Beyond-1D-walk partial $r$ 95% CIs: `ECA-KBN [+0.029, +0.600]` (`mean +0.319`, `98.0% > 0`, only `42.8% >= 0.35`), `ECA-TM [+0.233, +0.777]` (`100% > 0`), `KBN-TM [+0.275, +0.771]` (`100% > 0`).
- **Independent Z3 Audit of `T1.1`**: Independently confirmed `PROVED_UNSAT` for $k=2, 3$ directional Boolean influence quantum $|\Delta I_j| = 2^{-(k-1)}$. **Scope caveat**: `T1.1` formally applies *only* to 1-bit Boolean truth-table flips (ECA/KBN), NOT TM 1-field transition edits or KBN 1-wire rewiring.

**Verdict on `LAW-3`: `SURVIVE_SHARPENED`.** Div II's claim that *fixed* Gate 1 thresholds produce universal $p < 0.05$ non-1D residuals across all 3 pairs is **falsified on `ECA-KBN`** as soon as KBN is expanded (`p = 0.0832`, failing `4/6` non-empty fixed-threshold variants). What **genuinely survives** (and advances to Gate 2) is: (1) universal raw off-diagonal adjacency (`6/6`), (2) universal 2-feature bifurcation signs (`P3<->P4 > 0` and `P1` Frozen-Active chasm `< 0` in `6/6` non-empty variants and `1000/1000` KBN-768 bootstraps), and (3) **scale-free quantile-calibrated beyond-1D-walk partial alignment** (`V5`: all 3 pairs $r \in [+0.518, +0.794], p \le 0.0114$, fixing Div I's mismatched fixed `D4_lz_ratio` threshold across formalisms!).

---

## Attack 5: Independent Audit of `LAW-4-KILL` (Target 3: Logical Depth vs. Agency)

We stress-tested Target 3 on **prime `L = 31` ECA**, **isolated `C_step`**, **fixed conditional `C_step_cond`**, AND **two brand-new independent complexity estimators** (`D5_final_block_H`: normalized 4-bit block Shannon entropy of final states; `D6_final_lz`: normalized LZ complexity of final states alone):

| Estimator | `C_agency` (`L=31, KBN, TM`) Pass / Range | Isolated `C_step` Pass / Range | **Fixed `C_step_cond`** Pass / Range | Why Collapse Fails |
|---|---|---|---|---|
| `D1_transient` | `1/3` (`range 0.858`) | `1/3` (`range 0.859`) | `1/3` (`range 0.869`) | Negative $U$ in `ECA_L31` & `TM` |
| `D2_derrida` | `1/3` (`range 0.115`) | `1/3` (`range 0.112`) | `1/3` (`range 0.091`) | Fails in `KBN` ($p \ge 0.22$) & `TM` ($U < 0, p \ge 0.52$) |
| `D3_excess_mi` | `1/3` (`range 0.276`) | `1/3` (`range 0.271`) | `2/3` (`range 0.254`) | Fails in `ECA_L31` ($U \le 0, p \ge 0.29$) |
| `D4_lz_ratio` | `1/3` (`range 0.159`) | `1/3` (`range 0.159`) | `1/3` (`range 0.178`) | Negative $U$ in `KBN` & `TM` on `C_step`/`C_step_cond` |
| `D5_final_block_H` (NEW) | `2/3` (`range 0.024`) | `2/3` (`range 0.051`) | `2/3` (`range 0.051`) | Passes `ECA_L31` & `TM`, **FAILS `KBN`** ($U=-0.095\text{ to }-0.019, p \ge 0.48$) |
| `D6_final_lz` (NEW) | `2/3` (`range 0.093`) | `2/3` (`range 0.086`) | `2/3` (`range 0.086`) | Passes `ECA_L31` & `TM`, **FAILS `KBN`** ($U=-0.102\text{ to }-0.016, p \ge 0.45$) |

- **Phase peaks**: `C_agency` and `C_step` peak strictly in **`P2_PERIODIC`** across all 4 ensembles (`ECA_L32`, `ECA_L31`, `KBN`, `TM`). Under `C_step_cond`, `ECA_L32` (`0.375`), `ECA_L31` (`0.301`), and `TM` (`0.180`) still peak sharply in `P2_PERIODIC` (while `KBN` edges to `P3_COMPLEX` `0.196` vs `P2` `0.182`).
- **Verdict on `LAW-4`: `KILL` CONFIRMED.**

---

## Attack 6: Exact `DEAD_ENDS.jsonl` Entries & Gate 2 Clearance Specification

### 6.1 Exact Hypotheses to Append to `cartography/oracle/DEAD_ENDS.jsonl`
*(Serialized in exact `oracle_bus.log_dead_end` schema inside `gate1_redteam_verdict.json["dead_ends_recommendations"]`):*
1. **`H_GATE1_TARGET3_CONTINUOUS_DEPTH_AGENCY_SCALING`**: Continuous logical-depth vs. raw unencoded agency scaling (`0/6` estimators pass `3/3` formalisms on `C_agency`, `C_step`, or `C_step_cond`, incl. prime `L=31` ECA and new `D5`/`D6`).
2. **`H_GATE1_LAW1_ZMIN3_UNIVERSAL_DUAL_SCHEDULE_TAX`**: Universal $|Z|_{\min}=3$ ($\log_2 3 = 1.585\text{b}$) full-breach dual-schedule state tax for $m \ge 2$ (falsified by Z3 `WITNESS_SAT` at $T=3, m=2, |Z|=2$; `TM id=1480` `3.0271b` collapses to `3.000000` on 480 balanced backgrounds).
3. **`H_GATE1_LAW2_TRUTH_TABLE_ONLY_HOMOGENEITY_SUFFICIENCY`**: Truth-table-only homogeneity ($R=1$) forces interior exclusion (falsified by paired ablation `rho=+0.3391, p_excl=0.9886` and Z3 `WITNESS_SAT` at $R=1$ `XNOR` + asymmetric wiring; also kills `T2.2c`'s `L >= 2m` 3-sample claim via `L=6, 7` counterexamples).
4. **`H_GATE1_DIV1_UNCONDITIONAL_ASHBY_GATING_AND_KBN_CEQUI_PROBE`**: Unconditional `I(D; Z)` Ashby gating (`92.08%` false positives at `>=0.5` and `100.0%` at `>=1.0` in `KBN_all 2,816`; `7/7` base KBN interior witnesses incl. `id=202` collapse to `~0.000`) and 1-hop KBN `C_equi` / 1-way ECA shift-bypass `C_equi` probes.
5. **`H_GATE1_LAW3_FIXED_THRESHOLD_UNIVERSAL_NON1D_PARTIAL_R`**: Fixed-threshold universal $p < 0.05$ beyond-1D-walk partial $r$ across all pairs (falsified on `ECA-KBN` at expanded `KBN 768`: $r=+0.312, p=0.0832$, failing `4/6` non-empty fixed variants; rescued ONLY by scale-free quantile calibration `V5`).

### 6.2 Surviving Invariants Cleared to Advance to Gate 2 (With Mandatory Probe Upgrades)
1. **`LAW-1` (Sharpened)**: Single-operator same-observable capacity simplex $C_{\text{mem}}(Y) + C_{\text{step}}(Y) \le m$ bits, conditional Ashby sink variety $|Z| \ge 2^{k_2}$, and stateless $|Z|=1$ dual-schedule impossibility (dual-schedule universal state tax sharpened to $|Z| \ge 2$, $\Delta K_{\text{temp}} = 1.000\text{b}$).
2. **`LAW-2` (Sharpened)**: Full Local-Neighborhood Symmetry Interior Exclusion (requiring BOTH homogeneous rule $R=1$ AND translation-invariant/isomorphic local wiring; 3-sample shift-echo immunity requires $L \ge 3m - 1$).
3. **`LAW-3` (Sharpened)**: Two-Component 1-Edit Adjacency Law = Boolean Influence Lipschitz Continuity + Universal 2-Feature Bifurcation Topology (`P3<->P4 > 0` portal + `P1` Frozen-Active chasm `< 0`), using **scale-free quantile phase calibration** for cross-formalism beyond-1D-walk residual tests.
4. **Mandatory Gate 2 Probe Fixes**: (a) Replace unconditional `I(D; Z)` with **conditional `I(D; Z | Y_dist)`**, (b) use **balanced-uniform background suites** (eliminating `bgs32 & 7` finite-sample bias), (c) use **prime lattice sizes** ($L \ge 3m - 1$, e.g. `L=31`), (d) enforce **minimum path length $\ge 2$ through obstacles** for `C_equi` (blocking KBN 1-hop wires and ECA 1-way shift bypasses), and (e) use **scale-free quantile active-phase splits** alongside fixed thresholds.
