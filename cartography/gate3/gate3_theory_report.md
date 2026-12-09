# Project Cartography — Division II Gate 3 Formal Theory & Z3 Proof Report

- **Verification Engine**: [prove_gate3_memory_trap.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate3/prove_gate3_memory_trap.py) (Z3 `4.15.4`, Python `3.14.5`, exit code `0`, total runtime `2.70s`)
- **Machine-Readable Artifact**: [gate3_theory_results.json](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate3/gate3_theory_results.json)
- **Pre-Registration Commit Script**: [preregister_gate3.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate3/preregister_gate3.py) (`PRED_GATE3_EVO` & `PRED_GATE3_NEURAL`)
- **Epistemic Hygiene Rule**: Every claim below is explicitly partitioned into **(A) Mathematically Universal Theorem** (`PROVED_UNSAT` / `WITNESS_SAT` in Z3 or exact rational/exhaustive proof), **(B) Non-Circular Falsifiable Empirical Prediction** (prospective Gate 3 acid test), or **(C) Representation-Specific Scaling Exponent**. Zero prose-only theorems.

---

## Executive Summary of Gate 3 Z3 Proof Ledger

| ID | Formal Theorem | Epistemic Class | Z3 / Exact Status | Core Quantitative Bound |
|---|---|---|---|---|
| **G3.1(a)** | `P0 -> P2` Exact $O(1)$ Escape Across 4 Rule Families | **(A) Universal Theorem** | **`PROVED_UNSAT`** ($d=0$) / **`WITNESS_SAT`** ($d=1$) | Exact $d_H^{\min} = 1$ (local arity $r\!\in\!\{1,2,3\}$, $k$-bit LUT, $k$-cell bank, threshold unit $w:0\!\to\!-1$); zero global fixed points on all self-coupled rings |
| **G3.1(b)-B1** | `P1(k)` Lookup-Table Fixed-Point Persistence Barrier | **(A) Universal Theorem** | **`PROVED_UNSAT`** ($d\!<\!2^k$) / **`WITNESS_SAT`** ($d\!=\!2^k$) | Exact $d_{\text{entry}}^{\min} = d_{\text{bit}}^{\min} = M = 2^k$ ($k\!\in\!\{1,2,3\}$); partial erasure $d_{\text{entry}}^{\min}(M_0 \!\to\! \le r) = M_0 - r$ |
| **G3.1(b)-B2** | 1D ECA `Rule 204` (`P1`) vs `Rule 0` (`P0`) Barrier | **(A) Universal Theorem** | **`PROVED_UNSAT`** / **`WITNESS_SAT`** | Uniform ($L\!=\!1$): $d_H^{\min}\!=\!2$ (`Rule 77`) vs `1`; **Prime $L\!=\!31$ (`A^31`) & ALL $L\!\ge\!1$ (de Bruijn DAG):** $d_H^{\min}\!=\!4$ (`Rule 105`/`65`) vs `1` (**$4\times$ barrier**; all 8 1-bit neighbors of `Rule 204` retain `3.01M–160.0M` fixed points on $L\!=\!31$!) |
| **G3.1(b)-B3** | Factorized $k$-Latch Memory Bank Barrier ($k\!\in\!\{1..5\}$) | **(A) Universal Theorem** | **`PROVED_UNSAT`** / **`WITNESS_SAT`** | Break all $k$ latches: $d_H^{\min}\!=\!k$; all $k \to \text{NOT}$: $d_H^{\min}\!=\!2k$ (`P1`) vs $k$ (`P0`); global FP=0: $d_H^{\min}\!=\!2$ (`P1`) vs `1` (`P0`) |
| **G3.1(b)-B4** | Discrete Signed Threshold / Ising Barrier (`THRESHOLD_NET`) | **(A) Universal Theorem** | **`PROVED_UNSAT`** / **`WITNESS_SAT`** | Single positive latch $+W \to$ oscillator: $d_{L1}^{\min}\!=\!W\!+\!1$ vs `1` (`P0`); bank $[1,2,3]$: $d_{L1}^{\min}\!=\!9$ vs `3` (`P0`) |
| **G3.1(c)** | `P1 -> P0` Collapse Asymmetry, Mandatory Detour & Causal Reset | **(A) Universal Theorem + Exact $\mathbb{Q}$ Markov** | **`PROVED_UNSAT`** + Exact Linear Solver | 1-edit $|\Delta\text{FP}|\le 1$ $\implies$ `0%` direct `P1->P2` (`1/M` from `P0`) & **100% mandatory `FP=1` (`P0`) crossing**; $Q_2$ `ID`/`NOT` antipodal (`100%` 1-bit $\to$ `P0`); threshold `+W -> -1` must cross `w=0`; `LAW-1` forces $C_{\text{mem}}\le m-q$; `P1_RESET` beats all `P1` ($m_0\!\ge\!2$) |
| **G3.2(a,b)** | Orthogonal Ashby Subspace Surgical Double Dissociation | **(A) Universal Theorem** | **`PROVED_UNSAT`** / **`WITNESS_SAT`** | Under $Z = Z_{\text{ashby}} \oplus Z_{\text{mem}}$ ($\dim Z = 2m$): label-free $I(D; Z_j \mid Y_{\text{dist}})$ scores `1.0b` vs `0.0b`; ablating $Z_{\text{ashby}}$ drops $C_{\text{step}}^{\text{cond}}: m\!\to\!0$ while keeping $C_{\text{mem}}=m$ (violation `PROVED_UNSAT`) |
| **G3.2(c,d)** | Dense Entanglement / Superposition Non-Circularity Proof | **(A) Countermodel Theorem** | **`WITNESS_SAT`** + **`PROVED_UNSAT`** | Both shared-coordinate time-multiplexing & Z3-synthesized $6\times 6$ $\mathbb{F}_2$ superposition achieve intact `(3b, 3b)` yet **`0.000b` rank spread & `0.000b` double-dissociation selectivity** (`15/15` 2-neuron ablations drop BOTH `>=1.0b`, mean `1.733b` each) $\implies$ **BPTT surgical separability is genuinely non-circular!** |

---

## 1. Theorem G3.1 — The `P1` Memory-Trap Edit-Distance Scaling Law

Naive dynamical intuition suggests that a static memory-bearing system (`P1_FIXED_MEM`, storing $k$ bits via $M = 2^k$ attracting fixed points) is structurally "closer" to active dynamic control (`P2`, high $C_{\text{step}}^{\text{cond}}$) than a dead, memoryless constant rule (`P0_TRIVIAL`, $C_{\text{mem}} = 0$, 1 fixed point). Theorem G3.1 proves the exact opposite across four canonical discrete rule families.

### 1.1 Part (a) — `P0 -> P2` Is $O(1)$ (`exact d = 1`)

Starting from `P0_TRIVIAL` (all-0 constant map, unique fixed point `0...0`), Z3 (`prove_g3_1a_p0_to_p2_o1_escape`, `0.11s`) proves **`PROVED_UNSAT` at $d=0$** and **`WITNESS_SAT` at exact $d=1$** across all four rule families:

1. **Local Boolean Truth Tables of Arity $r \in \{1, 2, 3\}$ (with self-coordinate input):** Flipping the single entry $0^r \to 1$ (`Rule 1` in ECA, `NOR` for $r=2$, `NOT` for $r=1$) immediately destroys the `0...0` fixed point, creates the active period-2 oscillation `0 <-> 1`, and leaves **ZERO global fixed points** on any self-coupled spatial graph (verified in Z3 for every ring $L \in \{1..6\}$, and proved universally for all $N \ge 1$ because any node in state `1` has neighborhood $\neq 0^r \implies f_1 = 0 \neq 1$, while all-`0` maps to all-`1`).
2. **General $k$-Bit Lookup Tables $F: \{0,1\}^k \to \{0,1\}^k$ ($k \in \{1, 2, 3\}$, $M = 2^k$):** Flipping a single bit of a single entry ($F(0): 0 \to 1$) produces exact `d_entry = d_bit = 1`, zero fixed points ($\forall x, F(x) \neq x$), and global period-2 cycle `0 <-> 1`.
3. **Factorized $k$-Cell Boolean Banks ($k \in \{1..5\}$):** Flipping 1 bit in 1 cell (`(0,0) -> (1,0)` = `NOT`) eliminates all global fixed points in exact `d_H = 1`, independent of $k$.
4. **Discrete Signed Integer Threshold Unit (`THRESHOLD_NET`):** Under $s(t+1) = +1$ if $w\cdot s(t) + b > 0$ else $-1$, starting at `P0` origin $(w=0, b=0)$ (constant $-1$), a single 1-unit weight edit $w: 0 \to -1$ (`d_L1 = 1`) yields exact active period-2 oscillation $-1 \leftrightarrow +1$.

### 1.2 Part (b) — The `P1(k)` Fixed-Point Persistence Barrier

Starting from `P1_FIXED_MEM` storing $k$ bits of static memory ($M = 2^k$ static fixed points), Z3 (`prove_g3_1b_p1_persistence_barrier`, `1.86s`) proves exact tight lower bounds (`PROVED_UNSAT` for $d < d_{\min}$, `WITNESS_SAT` at $d = d_{\min}$):

#### B1. General Independent $k$-Bit Lookup Table ($M = 2^k$ States)
- **Full Fixed-Point Destruction ($\text{FP}(F') = 0$):** Exact **$d_{\text{entry}}^{\min} = d_{\text{bit}}^{\min} = M = 2^k$** (`2, 4, 8` edits for $k = 1, 2, 3$; `PROVED_UNSAT` for all $d < 2^k$, `WITNESS_SAT` at $d = 2^k$).
- **Partial Erasure Monotonicity ($M_0 \to \le r$ fixed points, $k=3$):** Exact **$d_{\text{entry}}^{\min} = M_0 - r = 2^{C_{\text{mem}}} - r$** verified in Z3 (`PROVED_UNSAT` at $M_0 - r - 1$, `WITNESS_SAT` at $M_0 - r$) across $(M_0, r) \in \{(8,0),(8,1),(8,2),(8,4),(6,0),(4,0),(4,1),(2,0)\}$. Deeper static memory ($C_{\text{mem}}$) strictly raises the edit barrier.

#### B2. 1D Radius-1 ECA Identity `Rule 204` (`P1`) vs `Rule 0` (`P0`)
Encoding the 4-vertex fixed-point de Bruijn automaton $G_{\text{fp}}(f)$ on $\{00, 01, 10, 11\}$ (edge $(a,b)\!\to\!(b,c)$ present iff $f(a,b,c) = b$) directly inside Z3—both via topological rank acyclicity (all $L \ge 1$ simultaneously) and via symbolic $4\times 4$ Boolean matrix power $A(f)^{31}$ (Div I's exact prime ring length $L = 31$)—proves:

| ECA Fixed-Point Elimination Goal | From `Rule 0` (`P0`) | From `Rule 204` (`P1`) | Barrier Ratio | Z3 Witness (`P0` / `P1`) |
|---|---:|---:|---:|---|
| Zero uniform fixed points (`L=1`: kill `0^L, 1^L`) | **`1`** (`UNSAT` at 0) | **`2`** (`UNSAT` at 0..1) | **$2.0\times$** | `Rule 1` / `Rule 77` |
| Zero global fixed points on prime `L=5` | **`1`** (`UNSAT` at 0) | **`3`** (`UNSAT` at 0..2) | **$3.0\times$** | `Rule 1` / `Rule 109` |
| **Zero global fixed points on prime `L=31` (`Tr(A^31)=0`)** | **`1`** (`UNSAT` at 0) | **`4`** (`UNSAT` at 0..3) | **$4.0\times$** | `Rule 1` / `Rule 105` |
| **Zero global fixed points across ALL $L \ge 1$ (DAG)** | **`1`** (`UNSAT` at 0) | **`4`** (`UNSAT` at 0..3) | **$4.0\times$** | `Rule 1` / `Rule 65` |

- **Combinatorial Mechanism (Exact Partition of $B_2$):** `Rule 204` activates all 8 edges of the full de Bruijn graph $B_2$, which partitions into **4 edge-disjoint directed cycles**: $C_1 = (000)$, $C_2 = (111)$, $C_3 = (010, 101)$, and $C_4 = (001, 011, 110, 100)$. Destroying all fixed points requires a Feedback Arc Set hitting all 4 disjoint cycles ($d_H \ge 4$, half the entire 8-bit ECA genome!). Because the Frobenius numbers of $\{2,3\}$ ($=1$) and $\{3,4\}$ ($=5$) are strictly below $L = 31$, every 3-edge deletion from $B_2$ still admits closed walks of length 31.
- **Exact Prime-$L=31$ Surviving Memory Under Any 1-Bit Edit:** Computing exact $\text{Tr}(A^{31})$ over $\mathbb{Z}$ proves that **ALL 8 one-bit neighbors of `Rule 204`** retain between **`3,010,350` (`21.52 bits`)** and **`160,004,703` (`27.25 bits`)** static fixed points on $L = 31$ (`Rules 140, 196, 206, 220` = `3,010,350`; `Rules 200, 236` = `37,295,141`; `Rules 76, 205` = `160,004,703`). By contrast, flipping bit 0 of `Rule 0` (`Rule 1`) immediately drops fixed points to exact **`0` (`0.00 bits`)**.

#### B3. General Factorized Memory Bank of $k$ Independent 1-Bit Latches ($k \in \{1..5\}$)
To preempt Red-Team conflation between breaking *one* latch vs breaking *all $k$* latches, Z3 proves all three sharp bounds for every $k \in \{1, 2, 3, 4, 5\}$:
- **Erasing all $k$ static-memory latches ($C_{\text{mem}}: k \to 0$):** exact **$d_H^{\min} = k$** (`PROVED_UNSAT` for $d_H < k$, `WITNESS_SAT` at $d_H = k$).
- **Converting all $k$ cells to active `NOT` oscillators (`P2` on all $k$ bits):** exact **$d_H^{\min} = 2k$** from `P1` (`ID^k`) vs **$d_H^{\min} = k$** from `P0` (`CONST_0^k`) — an exact **$2\times$ barrier at every $k$**.
- **Eliminating global fixed points (just 1 active `NOT` cell):** still exact **$d_H^{\min} = 2$** from `P1` vs **$d_H^{\min} = 1$** from `P0`.

#### B4. Discrete Signed Integer Threshold / Ising Networks (`THRESHOLD_NET` — Unseen 4th Universe)
- Reversing a single positive ferromagnetic self-latch ($w = +W, b = 0$, $W \in \{1, 2, 3, 4\}$) into an active negative-feedback oscillator requires exact **$d_{L1}^{\min} = W + 1$** 1-unit weight edits (`PROVED_UNSAT` for $d_{L1} \le W$, `WITNESS_SAT` at $d_{L1} = W + 1$) vs exact **$d_{L1}^{\min} = 1$** from `P0` ($w = 0, b = 0$).
- Converting a 3-latch bank with self-weights $[1, 2, 3]$ to active oscillators requires exact **$d_{L1}^{\min} = (2 + 3 + 4) = 9$** edits vs **$3$** from `P0` (`PROVED_UNSAT` at $8$ / $2$, `WITNESS_SAT` at $9$ / $3$).

### 1.3 Part (c) — The `P1 -> P0` Collapse Asymmetry, Mandatory Detour & Causal Rescue

Z3 and exact rational Markov analysis (`prove_g3_1c_p1_to_p0_collapse_asymmetry`, `0.18s`) prove five converging mechanisms that trap `P1` search and force escape through `P0` / memory erasure:

1. **1-Edit Fixed-Point Lipschitz Law & Mandatory `P0`-Boundary Detour (Lookup Tables):** Z3 proves **`PROVED_UNSAT`** for $|\text{FP}(F') - \text{FP}(F)| \ge 2$ under any 1-entry edit ($k \in \{1, 2, 3\}$). Consequently:
   - From ANY `P1` map ($\text{FP} \ge 2$), the direct 1-edit probability to `P2` ($\text{FP} = 0$) is exact **`0.0%`** (vs **`1/M`** from `P0` $\text{FP} = 1$).
   - Z3 proves **`PROVED_UNSAT`** that ANY 1-entry trajectory from $\text{FP} \ge 2$ to $\text{FP} = 0$ avoids visiting $\text{FP} = 1$ (**100% mandatory `P0`-boundary crossing!**).
2. **Exact Rational Markov First-Hitting Times & Causal Reset Rescue:** Solving the exact linear system over $\mathbb{Q}$ for random 1-entry edits on $M$-state tables yields strictly monotone hitting times $\mathbb{E}[T_{\text{hit}}(1)] < \mathbb{E}[T_{\text{hit}}(2)] < \dots < \mathbb{E}[T_{\text{hit}}(M)]$:

   | States $M$ ($k$ bits) | $\mathbb{E}[T_{\text{hit}}]$ from `P0` ($m\!=\!1$) | $\mathbb{E}[T_{\text{hit}}]$ from `P1` ($m\!=\!M$) | `P1 / P0` Slowdown | $\mathbb{E}[T_{\text{hit}}]$ after `P1_RESET` ($\mathbb{E}[\text{FP}]=1$) |
   |---:|---:|---:|---:|---:|
   | $M = 2$ ($1\text{b}$) | `3.000` | `4.000` | `1.333x` | **`2.500`** |
   | $M = 4$ ($2\text{b}$) | `6.481` | `11.407` | `1.760x` | **`5.157`** |
   | $M = 8$ ($3\text{b}$) | `13.372` | `29.462` | `2.203x` | **`10.437`** |
   | $M = 16$ ($4\text{b}$) | `27.126` | `71.695` | `2.643x` | **`20.984`** |

   Because a uniformly randomized table has exact $\mathbb{E}[\text{FP}] = 1$, neutral melt (`P1_RESET`) collapses static memory to the `P0`/`P2` frontier and strictly beats every `P1` state ($m_0 \ge 2$).
3. **$Q_2$ Antipodal `P1 -> P0 -> P2` Mandatory Detour (1-Bit Latches):** In the 2-bit cell cube $Q_2$, `ID (0,1)` (`P1`) and `NOT (1,0)` (`P2`) are antipodes separated by `CONST_0 (0,0)` and `CONST_1 (1,1)` (`P0`). Z3 proves **`PROVED_UNSAT`** for any 1-bit trajectory from `ID` to `NOT` avoiding `P0`: `100%` of 1-bit edits from `P1` collapse a latch to `P0` (`0%` direct `NOT`), whereas `50%` of 1-bit edits from `P0` immediately create `NOT`.
4. **Discrete Intermediate-Value `P0`-Crossing Theorem (`THRESHOLD_NET`):** Z3 proves **`PROVED_UNSAT`** ($W \in \{1, 2, 3, 4\}$) that any 1-unit integer weight path from ferromagnetic latch $w = +W$ to oscillator $w \le -1$ avoids $w = 0$ (`P0` zero-weight origin). This provides the discrete exact analogue of **weight-decay pullback toward `P0`** in neural fine-tuning (`G3-B1`) and grokking (`G3-B2`)!
5. **`LAW-1` Shared-Port Simplex Mandatory Memory-Erasure Corollary:** On a same-schedule $m$-bit shared port ($m \in \{1, 2, 3\}$), Z3 proves **`PROVED_UNSAT`** for simultaneously achieving $C_{\text{step}}^{\text{cond}} \ge q$ and retaining $C_{\text{mem}} > m - q$ ($1 \le q \le m$). Thus acquiring $q$ bits of active control from a full-memory `P1` state ($C_{\text{mem}} = m$) **mathematically requires erasing at least $q$ bits of $C_{\text{mem}}$**!

### 1.4 Epistemic Separation: Universal Law vs. Representation-Specific Exponents
- **(A) Universal across all discrete rule spaces:** `d_min(P0 -> P2) < d_min(P1 -> P2)`, strict monotonicity in static memory depth, and mandatory `P0`/memory-erasure passage along shortest or local-edit escape paths.
- **(C) Representation-specific scaling exponents:** The exact functional exponent depends on factorization — $O(2^k)$ in unfactored lookup tables, $O(k)$ in factorized $k$-latch banks, $O(W \cdot k)$ in integer threshold/weight-norm spaces, and constant $2\times\text{–}4\times$ in fixed-arity homogeneous CA (`Rule 204` vs `Rule 0`).
- **(B) Non-circular empirical test (Gate 3):** Real `(1+1)-EA` selection and continuous BPTT/Adam gradients could in principle exploit auxiliary heterogeneous coordinates or smooth continuous detours around local barriers; whether `P0 > P1`, memory-depth monotonicity, `P0` detour, and `P1_RESET` / `wd > 0` rescue hold across ECA, KBN, TM, unseen `THRESHOLD_NET`, neural fine-tuning, and modular-addition grokking is therefore a genuinely falsifiable acid test.

---

## 2. Theorem G3.2 — Conditional Ashby Sink Surgical Separability & Non-Circularity

Consider a dual-schedule dynamical system achieving full breach $C_{\text{mem}}(Y) = m$ and $C_{\text{step}}^{\text{cond}}(Y) = m$ (total $2m > m$) on an $m$-bit shared port $Y$ via a $d$-dimensional hidden state $Z = (Z_1, \dots, Z_d)$.

Z3 and exact information-theoretic analysis (`prove_g3_2_conditional_ashby_surgical_separability`, `0.54s`) prove BOTH halves of the surgical separability dichotomy:

### 2.1 Parts (a) & (b) — Orthogonal Decomposition $Z = Z_{\text{ashby}} \oplus Z_{\text{mem}}$ Implies Exact Double Dissociation
For every $m \in \{1, 2, 3\}$ (`dim_Z = 2m`, matching Div IV's `dim_Z = 6` at $m = 3$):
1. **Requisite Subspace Width:** Injecting $m$ bits of disturbance into $Z_{\text{ashby}}$ (and $m$ bits of memory into $Z_{\text{mem}}$) is **`PROVED_UNSAT`** for width $< m$ and **`WITNESS_SAT`** at exact width $m$ ($\dim Z = 2m$).
2. **Label-Free Ranking Identifiability:** Evaluating the zero-supervision per-neuron conditional Ashby score $s_j = I(D; Z_j^{\text{step}} \mid Y_{\text{dist}})$ on the Z3 orthogonal witness assigns exact **`1.000 bit`** to every $j \in Z_{\text{ashby}}$ and exact **`0.000 bits`** to every $j \in Z_{\text{mem}}$, uniquely recovering $Z_{\text{ashby}}$ without any hidden-state supervision.
3. **Exact Double Dissociation (`PROVED_UNSAT` for any violation):** Z3 proves that under orthogonal subspace decomposition, NO valid solution can violate double dissociation:
   - Zero-ablating $Z_{\text{ashby}}$ drops $C_{\text{step}}^{\text{cond}}: m \to 0$ ($\Delta = m$) while preserving exact $C_{\text{mem}} = m$ ($\Delta = 0$).
   - Zero-ablating $Z_{\text{mem}}$ drops $C_{\text{mem}}: m \to 0$ ($\Delta = m$) while preserving exact $C_{\text{step}}^{\text{cond}} = m$ ($\Delta = 0$).

### 2.2 Part (c) — Dense Entanglement Countermodels Prove Genuine Non-Circularity
Does `LAW-1` ($C_{\text{mem}} + C_{\text{step}}^{\text{cond}} = 2m > m$) **force** an unregularized BPTT network to learn an axis-aligned orthogonal decomposition? **NO.** Z3 constructs TWO explicit non-separable countermodels achieving identical intact `(C_mem = m, C_step_cond = m)`:

1. **Countermodel I (Shared-Coordinate Time-Multiplexing, $m \in \{1, 2, 3\}$):** The exact same $m$ active neurons encode $D$ during the step schedule and $K$ during the memory schedule. Z3 proves **`PROVED_UNSAT`** that ablating ANY non-empty subset $S$ of $r$ active neurons produces non-zero selectivity: exact $\Delta C_{\text{step}}^{\text{cond}}(S) = \Delta C_{\text{mem}}(S) = r$ bits (selectivity $= \mathbf{0.000\text{ bits}}$).
2. **Countermodel II (Dense Invertible $\mathbb{F}_2$ Linear Superposition $M \in \text{GL}_{2m}(\mathbb{F}_2)$ for $m \in \{2, 3\}$, $\dim Z \in \{4, 6\}$):** Z3 synthesizes (`WITNESS_SAT`) explicit block-symmetric invertible matrices $M, M^{-1}$ over $\mathbb{F}_2$ where every neuron mixes both subspaces. At Div IV's exact dimensions ($m = 3, \dim Z = 6$):
   - Intact performance is exact `(C_mem = 3.000b, C_step_cond = 3.000b)`,
   - Label-free per-neuron scores $I(D; Z_j \mid Y_{\text{dist}})$ are **`1.000 bit` for ALL 6 neurons** (`rank spread = 0.000 bits`),
   - Across **all `15 / 15` (`100%`)** 2-neuron frozen-readout zero-ablations, **BOTH** $C_{\text{step}}^{\text{cond}}$ and $C_{\text{mem}}$ recall fidelity drop by $\ge 1.0\text{ bit}$ (`mean = 1.733b` vs `1.733b`, exact **`0.000b` selectivity**; permutation-invariant MI also drops symmetrically `0.667b` vs `0.667b`, exact `0.000b` selectivity).

### 2.3 Part (d) — Continuous Mixing-Angle Bridge & Exact Shannon Chain Rule
For a rotated subspace $Z = R(\theta)(Z_A, Z_M)^T \in \mathbb{R}^6$ ($m=3$, exact 1.0b/dim intact SNR $= 3$), Top-3 zero-ablation smoothly bridges orthogonal double dissociation ($\theta = 0^\circ$: $\Delta C_{\text{step}} = 3.000\text{b}, \Delta C_{\text{mem}} = 0.000\text{b}$, ratio $\infty$) through partial alignment ($\theta = 30^\circ$: `1.789b` vs `0.449b`, diff `+1.340b`, ratio `3.98x`; $\theta = 35^\circ$: `1.514b` vs `0.613b`, diff `+0.901b`, ratio `2.47x`) to dense superposition ($\theta = 45^\circ$: `1.017b` vs `1.017b`, diff `0.000b`, ratio `1.00x`). The exact Shannon chain rule $\Delta I_{\text{ashby}}(S) = I(D; Z_S \mid Z_{\bar{S}}, Y_{\text{dist}})$ verifies to precision $< 10^{-12}$.

**Epistemic Verdict:** Because `LAW-1` guarantees only *aggregate* sink variety $I(D; Z \mid Y_{\text{dist}}) \ge C_{\text{step}}^{\text{cond}}$ while dense superposed solutions (Countermodels I & II) are exact Z3 `WITNESS_SAT` optima with `0.000b` selectivity, **Div IV's Test G3-C** (zero-supervision `I(D; Z_j | Y_dist)` Top-2 ablation testing spontaneous neuron-level double dissociation in BPTT RNNs) is a **100% non-circular empirical test**.
