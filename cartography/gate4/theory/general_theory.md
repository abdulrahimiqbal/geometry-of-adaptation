# Project Cartography — Division II Gate 4 (Pillar 0): General Analytical Theory & Formal Proofs

- **Verification Engine**: [verify_general_theorems.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate4/theory/verify_general_theorems.py) (Python `3.14.5`, Z3 `4.15.4`, exit code `0`, runtime `13.16s`)
- **Machine-Readable Proof Ledger**: [gate4_theory_results.json](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate4/theory/gate4_theory_results.json) (`all_assertions_passed: true`)
- **Cryptographic Pre-Registration**: [preregister_gate4.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate4/theory/preregister_gate4.py) (`PRED_GATE4_BIO_ALIEN` & `PRED_GATE4_LLM_GPU`)
- **Epistemic Discipline**: Every statement below is partitioned into **(A) Mathematically Universal Theorem** (arbitrary-$N, k, r, L, d$ analytical proof + Z3 machine check), **(B) Falsifiable Empirical Prediction** (prospective Gate 4 test), or **(C) Representation-/Architecture-Specific Constant or Escape Boundary**. Zero prose-only theorems.

---

## Executive Proof Summary

| Theorem | Formal Statement (Arbitrary Parameters) | Epistemic Class | Z3 / Symbolic Verification Status | Core Closed-Form Bound |
|---|---|---|---|---|
| **G4.1(A)** | Distributed Local-Latch Persistence Lower Bound & `P0` Contrast | **(A) Universal Theorem** | **`PROVED_UNSAT`** / **`WITNESS_SAT`** (`36/36` $(m_{\text{latch}}, c_{\text{port}})$ pairs; FOL all-$N,r$ `P0`; `6/6` de Bruijn $B_{q,2r}$) | $d_{\text{edit}}(f_{P1}, \mathcal{F}_{\text{zero-FP}}) \ge \lceil m_{\text{latch}} / c_{\text{port}} \rceil$ vs. $d_{\text{edit}}(f_{P0}, \mathcal{F}_{\text{zero-FP}}) = 1$; $q$-ary radius-$r$ CA exact $Z_q(2r+1) \ge q^{2r+1}/(2r+1)$ |
| **G4.1(B)** | Global-Controller / Master-Regulator Bypass Theorem | **(A) Universal Boundary Theorem** | **`PROVED_UNSAT`** / **`WITNESS_SAT`** (`8/8` $c_{\text{port}} = m_{\text{latch}}$; GRN $m\!\in\!\{2..8\}$; TM $N\!\in\!\{2..6\}$) | $c_{\text{port}} = m_{\text{latch}} \implies \lceil m_{\text{latch}}/c_{\text{port}} \rceil = 1 = O(1)$ (exact collapse of trap in TM single-head & GRN master-repressor) |
| **G4.1(C)** | Continuous Gradient-Flow Escape-Action Barrier, Selective WD/S&P Rescue & LoRA Bypass | **(A) Universal Analytical Theorem** | **`PROVED_UNSAT`** (`4/4` Z3 `NRA` proofs; exact quadrature err $< 3\times 10^{-10}$; `48/48` interactions $> 0$; `3/3` LoRA Z3) | $T_{\text{sat}}(\gamma_0) = \frac{1}{16}e^{2\gamma_0} + \frac{3}{8}\gamma_0 + O(1)$ vs. $O(1)$ norm-matched `rand`; $\Delta_{\text{WD}}(m_{P1}) - \Delta_{\text{WD}}(m_{\text{rand}}) = \int_{m_{\text{rand}}}^{m_{P1}} \frac{\lambda m\,dm}{g(m)(g(m)+\lambda m)} > 0$; `LoRA` orthogonal bypass $\Delta L_{P1} = 0$ |
| **G4.2(A,B)** | Orthogonal Residual-Channel Necessity & $L$-Independent Description Length | **(A) Universal Theorem** | **`PROVED_UNSAT`** / **`WITNESS_SAT`** ($m\!\in\!\{2..6\}$ symmetry; $m\!\in\!\{1..4\}$ dual-schedule $2m$ & `QF_LRA` sink bound) | $d_Z = 0 \implies$ interior exclusion; $d_Z \ge 1$ unlocks Pareto interior & up to $2m$-bit dual-schedule capacity with $K_{\text{tiled}}(L) = K_{\text{layer}}(d_Z) + O(\log L)$ vs. $K_{\text{unshared}} = L K_{\text{layer}}$ |
| **G4.2(C)** | Corollary 1.1 Whole-System vs. Local-Mean Trade-off & Recursive Anchoring Bound | **(A) Universal Theorem** | **`PROVED_UNSAT`** (Z3 `NRA` universal exponent & power proofs $L\!\in\!\{3..16\}$; `G=2..10` anchoring) | Whenever $\alpha_u K_{\text{layer}} < \alpha_t K_{\text{tiled}} < L\alpha_u K_{\text{layer}}$, **simultaneously** $P_{\text{whole}}^{\text{tiled}} > P_{\text{whole}}^{\text{unshared}}$ AND $E_{\text{local}}^{\text{unshared}} > E_{\text{local}}^{\text{tiled}}$; recursive anchor $\Delta_G(\rho) = \frac{\mu_{\text{eff}}}{\rho}(1-(1-\rho)^G) < G\mu_{\text{eff}}$ (`18.10%` at $G=5, \rho=0.10$) |

---

## 1. Theorem G4.1 — General Local-Latch Persistence Lower Bound, Global-Controller Bypass, & Continuous Gradient-Flow Escape Barrier

### 1.1 Formal Setting (Arbitrary Finite Rule Spaces)

Let $\Sigma$ be any finite state alphabet ($|\Sigma| = q \ge 2$), $N \ge 1$ any system size, and $\mathcal{F} \subseteq \{f : \Sigma^N \to \Sigma^N\}$ any dynamical rule space equipped with an undirected (or directed) 1-edit mutation graph $G_{\text{mut}} = (\mathcal{F}, E_1)$. Let $\text{FP}(f) = \{x \in \Sigma^N : f(x) = x\}$ denote the fixed-point set of $f$, and let $\mathcal{F}_{\text{zero-FP}} = \{f \in \mathcal{F} : \text{FP}(f) = \emptyset\}$. For any $f \in \mathcal{F}$ and target subset $\mathcal{T} \subseteq \mathcal{F}$, let $d_{\text{edit}}(f, \mathcal{T})$ denote the shortest path length in $G_{\text{mut}}$ from $f$ to $\mathcal{T}$.

---

### 1.2 Part A — Distributed Local-Latch Persistence Lower Bound (Arbitrary $N, k, m_{\text{latch}}, c_{\text{port}}$)

**Definition (Fixed-Point Witness Family & Locality Bound $c_{\text{port}}$).**
Suppose a static-memory `P1` rule $f_{P1} \in \mathcal{F}$ stores $k$ bits of static memory sustained by a family of $m_{\text{latch}} \ge 1$ disjoint fixed-point retention invariants $I_1, \dots, I_{m_{\text{latch}}} : \mathcal{F} \to \{0, 1\}$ such that:
1. *(Initial full retention)* $I_j(f_{P1}) = 1$ for every $j \in \{1, \dots, m_{\text{latch}}\}$.
2. *(Target elimination)* Every $f' \in \mathcal{T}$ satisfies $I_j(f') = 0$ for all $j \in \{1, \dots, m_{\text{latch}}\}$ — which holds automatically for $\mathcal{T} = \mathcal{F}_{\text{zero-FP}}$ whenever each $I_j(f) = 1$ certifies the existence of a distinct fixed-point witness or fixed-point cycle $W_j \subseteq \text{FP}(f)$ (so $I_j(f) = 1 \implies \text{FP}(f) \neq \emptyset$), and holds for full-port static-memory erasure $\mathcal{T} = \mathcal{F}_{\text{zero-latch}}$ (and full-port active oscillation $\mathcal{F}_{\text{all-port-zero-FP}}$) in factorized $m_{\text{latch}}$-latch networks where $I_j(f) = \mathbf{1}[|\text{FP}(f_j)| \ge 2]$.
3. *(Edit locality bound $c_{\text{port}}$)* For every single-edit transition $(f, f') \in E_1$, at most $c_{\text{port}}$ retention invariants change state ($1 \le c_{\text{port}} \le m_{\text{latch}}$):
   $$\bigl|\{j \in [m_{\text{latch}}] : I_j(f') \neq I_j(f)\}\bigr| \;\le\; c_{\text{port}}.$$

**Theorem G4.1(A).**
1. *(General Persistence Lower Bound)* For ANY $N \ge 1$, ANY $m_{\text{latch}} \ge 1$, and ANY $1 \le c_{\text{port}} < m_{\text{latch}}$:
   $$d_{\text{edit}}(f_{P1},\; \mathcal{T}) \;\ge\; \left\lceil \frac{m_{\text{latch}}}{c_{\text{port}}} \right\rceil.$$
   More generally, reducing the count of retained latches $\Phi(f) := \sum_{j=1}^{m_{\text{latch}}} I_j(f)$ from $m_{\text{latch}}$ to at most $r \in \{0, \dots, m_{\text{latch}} - 1\}$ requires:
   $$d_{\text{edit}}\bigl(f_{P1},\; \{f : \Phi(f) \le r\}\bigr) \;\ge\; \left\lceil \frac{m_{\text{latch}} - r}{c_{\text{port}}} \right\rceil.$$
2. *(Exact `P0` Constant-Rule Contrast for Arbitrary $N, q, r$)* Let $f_{P0} \in \mathcal{F}$ be the uniform constant rule $f_{P0}(x) \equiv 0^N$ ($m_{\text{latch}} = 0$, unique fixed point $0^N$) on ANY self-coupled graph $G = (V, E)$ ($|V| = N \ge 1$, every node $i \in V$ lies in its own neighborhood $\mathcal{N}(i)$) with ANY local arity $r \ge 1$ and ANY alphabet size $q \ge 2$. Under the single non-degenerate local negation edit $f'(u) = 1$ if $u = 0^r$ else $0$:
   $$d_{\text{edit}}(f_{P0},\; \mathcal{F}_{\text{zero-FP}}) \;=\; 1 \qquad \forall N \ge 1,\; \forall q \ge 2,\; \forall r \ge 1.$$
3. *(Exact Arbitrary-$(q, r)$ Cellular Automata Specialization — Necklace De Bruijn Barrier)* For ANY $q$-ary 1D cellular automaton of radius $r \ge 0$ (window width $w = 2r + 1$, truth-table size $q^{2r+1}$, single-entry edits $c_{\text{port}} = 1$), the identity rule $f_{\text{id}}(x_{-r}, \dots, x_0, \dots, x_r) = x_0$ satisfies:
   $$d_H\bigl(f_{\text{id}}^{(q,r)},\; \mathcal{F}_{\text{zero-FP}}(\text{all } L \ge 1)\bigr) \;=\; Z_q(2r+1) \;:=\; \frac{1}{2r+1}\sum_{d \mid (2r+1)} \varphi(d)\, q^{(2r+1)/d} \;\ge\; \frac{q^{2r+1}}{2r+1},$$
   an exponential $\Omega(q^{2r+1}/(2r+1))$ barrier versus $d_H = 1$ from $f_{P0}$.

**Analytical Proof.**
1. *Telescoping Potential Bound:* Let $f_0 = f_{P1}, f_1, \dots, f_d = f'$ be any path of length $d$ in $G_{\text{mut}}$ with $\Phi(f_d) \le r$. By the edit locality bound, at every step $t \in \{0, \dots, d-1\}$:
   $$\Phi(f_t) - \Phi(f_{t+1}) \;=\; \sum_{j=1}^{m_{\text{latch}}} \bigl(I_j(f_t) - I_j(f_{t+1})\bigr) \;\le\; \bigl|\{j : I_j(f_t) \neq I_j(f_{t+1})\}\bigr| \;\le\; c_{\text{port}}.$$
   Summing telescopically from $t = 0$ to $d - 1$:
   $$m_{\text{latch}} - r \;\le\; \Phi(f_0) - \Phi(f_d) \;=\; \sum_{t=0}^{d-1} \bigl(\Phi(f_t) - \Phi(f_{t+1})\bigr) \;\le\; d \cdot c_{\text{port}}.$$
   Since $d \in \mathbb{Z}_{\ge 0}$, $d \ge \lceil (m_{\text{latch}} - r) / c_{\text{port}} \rceil$. Setting $r = 0$ yields $d_{\text{edit}}(f_{P1}, \mathcal{T}) \ge \lceil m_{\text{latch}} / c_{\text{port}} \rceil$. *(Remark on Cartesian-product nuance: In a factorized network $F = (f_1, \dots, f_{m_{\text{latch}}})$, turning a single component $f_1$ into a fixed-point-free oscillator eliminates global product fixed points $\prod_j |\text{FP}(f_j)| = 0$ in $d = 2$ from `P1` vs. $d = 1$ from `P0`; however, eliminating ALL $m_{\text{latch}}$ local static latches [$C_{\text{mem}} \to 0$] or driving all $m_{\text{latch}}$ port bits to active oscillation strictly obeys the full $\lceil m_{\text{latch}} / c_{\text{port}} \rceil$ / $\lceil 2 m_{\text{latch}} / c_{\text{port}} \rceil$ bound.)*
2. *Universal Arbitrary-$N, q, r$ `P0` Escape:* Consider $f'(u) = 1$ if $u = 0^r$ else $0$ ($d_{\text{edit}}(f_{P0}, f') = 1$). Suppose for contradiction there exists $x \in \Sigma^N$ with $F'(x) = x$. Since $\text{Im}(f') = \{0, 1\}$, every coordinate satisfies $x_i \in \{0, 1\}$. If some coordinate satisfies $x_i = 1$, then because $i \in \mathcal{N}(i)$ (self-coupling), the neighborhood vector $x_{\mathcal{N}(i)}$ contains $1 \neq 0$, hence $x_{\mathcal{N}(i)} \neq 0^r$, so $F'_i(x) = 0 \neq 1 = x_i$, contradiction. Thus $x_i = 0$ for all $i \in V$, i.e., $x = 0^N$. But then for any node $i_0 \in V$ ($N \ge 1$), $x_{\mathcal{N}(i_0)} = 0^r$, so $F'_{i_0}(0^N) = 1 \neq 0 = x_{i_0}$, contradiction. Hence $\text{FP}(F') = \emptyset$. Since $\text{FP}(f_{P0}) = \{0^N\} \neq \emptyset$, exact $d_{\text{edit}}(f_{P0}, \mathcal{F}_{\text{zero-FP}}) = 1$.
3. *Arbitrary-$(q, r)$ De Bruijn Necklace Partition:* The periodic fixed points of any $q$-ary radius-$r$ CA $f$ are precisely the directed closed walks in its fixed-point de Bruijn subgraph $G_{\text{fp}}(f) \subseteq B_{q, 2r}$, where edge $u = (u_0, \dots, u_{2r}) \in \Sigma^{2r+1}$ (connecting $(u_0, \dots, u_{2r-1}) \to (u_1, \dots, u_{2r})$) is present iff $f(u) = u_r$. For $f_{\text{id}}$, ALL $q^{2r+1}$ edges are present ($G_{\text{fp}}(f_{\text{id}}) = B_{q, 2r}$). The cyclic left-shift $\sigma(u_0, \dots, u_{2r}) = (u_1, \dots, u_{2r}, u_0)$ is a bijection on $\Sigma^{2r+1}$ whose orbits are the $Z_q(2r+1)$ $q$-ary necklaces of length $w = 2r+1$. For every $u$, edge $u$'s target vertex $(u_1, \dots, u_{2r})$ equals edge $\sigma(u)$'s source vertex; hence each necklace orbit is a directed cycle in $B_{q, 2r}$ corresponding to a valid periodic fixed point of period dividing $2r+1$. Because orbits of a bijection partition $\Sigma^{2r+1}$, $B_{q, 2r}$ decomposes into $m_{\text{latch}} = Z_q(2r+1)$ **pairwise edge-disjoint directed cycles**. Each 1-entry edit ($c_{\text{port}} = 1$) deletes at most 1 edge, breaking at most 1 cycle; hence by Part 1, $d_H \ge Z_q(2r+1)$. Tightness ($d_H = Z_q(2r+1)$ for all-$L$ DAG acyclicity) follows from Mykkeltveit's theorem (1972) on the line-graph isomorphism $\text{FVS}(B_{q, 2r+1}) = \text{FAS}(B_{q, 2r}) = Z_q(2r+1)$. $\blacksquare$

**Machine-Checked Z3 Verification (`verify_general_theorems.py`, `6.20s`):**
- **Universal Hitting-Set Grid:** All `36/36` pairs $(m_{\text{latch}}, c_{\text{port}})$ with $1 \le c_{\text{port}} \le m_{\text{latch}} \le 8$ verified in `QF_LIA` (`PROVED_UNSAT` at $\lceil m_{\text{latch}}/c_{\text{port}}\rceil - 1$, `WITNESS_SAT` at $\lceil m_{\text{latch}}/c_{\text{port}}\rceil$), plus `6/6` partial-erasure triples.
- **Arbitrary-$N, r$ `P0` Proof:** Quantified Z3 First-Order Logic proves axiom consistency (`WITNESS_SAT`) and universal fixed-point impossibility across ALL $N \ge 1$ and ALL self-coupled graphs (`PROVED_UNSAT`), corroborated by concrete ring checks across $r \in \{1..4\}, N \in \{1..6\}$.
- **De Bruijn Necklace Scaling (`6/6` exact matches in Z3):**

| Alphabet $q$ | Radius $r$ | Window $w = 2r+1$ | Table Size $q^w$ | Exact $Z_q(w)$ | Lower Bound $q^w/w$ | Z3 at $Z-1$ | Z3 DAG at $Z$ | Barrier vs. `P0` |
|---:|---:|---:|---:|---:|---:|---|---|---:|
| 2 | 0 | 1 | 2 | **2** | 2.00 | `PROVED_UNSAT` | `WITNESS_SAT` | `2×` |
| 2 | 1 | 3 | 8 | **4** | 2.67 | `PROVED_UNSAT` | `WITNESS_SAT` | `4×` |
| 2 | 2 | 5 | 32 | **8** | 6.40 | `PROVED_UNSAT` | `WITNESS_SAT` | `8×` |
| 2 | 3 | 7 | 128 | **20** | 18.29 | `PROVED_UNSAT` | `WITNESS_SAT` | `20×` |
| 3 | 0 | 1 | 3 | **3** | 3.00 | `PROVED_UNSAT` | `WITNESS_SAT` | `3×` |
| 3 | 1 | 3 | 27 | **11** | 9.00 | `PROVED_UNSAT` | `WITNESS_SAT` | `11×` |

---

### 1.3 Part B — Global-Controller Bypass Theorem

**Theorem G4.1(B).**
If the mutation graph $G_{\text{mut}}$ admits a **global-broadcast / master-regulator edit** $e_{\text{global}}$ with $c_{\text{port}} = m_{\text{latch}}$ (a single editable parameter whose modification alters the fixed-point retention of all $m_{\text{latch}}$ latch components simultaneously), then the lower bound of Part A collapses identically to:
$$\left\lceil \frac{m_{\text{latch}}}{c_{\text{port}}} \right\rceil \;=\; \left\lceil \frac{m_{\text{latch}}}{m_{\text{latch}}} \right\rceil \;=\; 1 \;=\; O(1),$$
and this collapse is **tightly achieved at exact $d_{\text{edit}} = 1$** across canonical global-controller substrates:
1. **Turing-Machine Single-Head Global Sweep ($N$-cell circular tape, $2^N$ fixed points, $C_{\text{mem}} = N$ bits):** Flipping a single write entry $\delta_{\text{write}}(q_0, 0) : 0 \mapsto 1$ (with right sweep) collapses ALL $2^N$ static tape configurations onto the unique constant tape $1^N$ ($C_{\text{mem}}: N \to 0$ in exact $d = 1$); flipping $\delta_{\text{write}}(q_0, s) : s \mapsto \neg s$ yields $\text{FP} = \emptyset$ in exact $d = 1$. *(Analytically explains Gate 3 Red Team's finding that `TM_Identity` at $3.000\text{b}$ has `min 1-edit C_mem = 0.000b` and exhibits ZERO memory trap.)*
2. **Master Transcriptional Repressor / Broadcast GRN ($m_{\text{latch}}$ port genes):** Under local-only independent gene regulation ($c_{\text{port}} = 1$), erasing all $m_{\text{latch}}$ latches requires exact $d_{\text{edit}} = m_{\text{latch}}$. Adding a single master transcriptional regulator $R$ gating all port genes ($x_j(t+1) = R_{\text{out}} \land x_j(t)$ or $R_{\text{out}} \oplus x_j(t)$) sets $c_{\text{port}} = m_{\text{latch}}$ and collapses all $2^{m_{\text{latch}}}$ fixed points to unique $0^{m_{\text{latch}}}$ (or $\emptyset$) in exact $d_{\text{edit}} = 1$.

**Machine-Checked Z3 Verification:** Verified `8/8` abstract $c_{\text{port}} = m_{\text{latch}}$ collapses (`d = 1`), `4/4` GRN scales ($m_{\text{latch}} \in \{2, 4, 6, 8\}$: local-only `PROVED_UNSAT` at $m_{\text{latch}} - 1$ vs. master-repressor/XOR `PROVED_UNSAT` for surviving memory/FPs at $d = 1$), and `5/5` circular-tape TM scales ($N \in \{2..6\}$, $2^N \in \{4..64\}$ fixed points collapsed in $d = 1$).

---

### 1.4 Part C — Continuous Gradient-Flow Basin-Curvature / Escape-Action Barrier, Selective Weight-Decay Rescue, & LoRA Orthogonal Bypass

Consider a smooth recurrent, residual, or Transformer neural network $F_W$ ($W \in \mathbb{R}^{d \times d}$ or layered parameters) trained into a structured `P1` multi-attractor / high-margin memorization basin $W_{P1} = W_0 + \Delta W_{P1}$ with $\|\Delta W_{P1}\|_F = R > 0$ aligned coherently along a low-rank ($r \ll d$) memorization subspace $U = \text{span}(u_1, \dots, u_r)$ (eigenvalue/margin $\gamma_0 = R/\sqrt{r}$), contrasted with an **exact layer-wise Frobenius-norm-matched isotropic random perturbation** $W_{\text{rand}} = W_0 + \Delta W_{\text{rand}}$ ($\|\Delta W_{\text{rand}}\|_F = R$ exact) and an exact element-permuted control $W_{\text{perm}}$.

**Theorem G4.1(C).**
1. *(Coherent Subspace Alignment vs. $O(1/\sqrt{d})$ / $O(1/d)$ Isotropic Dispersion)*
   - For any rank-$r$ coherent `P1` perturbation ($\Delta W_{P1} = \frac{R}{\sqrt{r}} \sum_{i=1}^r u_i u_i^T$) versus any exact Frobenius-norm-matched isotropic random perturbation ($\mathbb{E}[\Delta W_{\text{rand}}] = 0$, $\|\Delta W_{\text{rand}}\|_F = R$):
     - Coherent projection onto each port axis is $\gamma_{P1} = R/\sqrt{r}$, whereas isotropic RMS projection is $\gamma_{\text{rand}} = R/d$ per matrix mode (or $R/\sqrt{d}$ per $d$-vector row), giving strict dimension scaling $\gamma_{P1} / \gamma_{\text{rand}} = \Theta(d / \sqrt{r}) \gg 1$ (Z3 `NRA`: `PROVED_UNSAT` for $R^2/r \le R^2/d$ whenever $d > r \ge 1$).
     - Against an antagonistic dynamic target $W_{P2}^* = -\gamma_* \sum_{i=1}^r u_i u_i^T$, structured `P1` incurs a strictly positive coherent squared-distance excess over isotropic norm-matched weights:
       $$\|W_{P1} - W_{P2}^*\|_F^2 - \mathbb{E}\bigl[\|W_{\text{rand}} - W_{P2}^*\|_F^2\bigr] \;=\; +2 R \gamma_* \sqrt{r} \;>\; 0.$$
2. *(Exact Continuous Gradient-Flow Escape-Time & Action Barriers)*
   Along any 1D port/logit mode under gradient flow $\dot{m} = -g(m) - \lambda m$ with strictly positive restoring task gradient $g(m) > 0$ ($m > 0$) and initial antagonistic margin $m(0) = m_0 > 0$:
   - **Exact Escape-Time Identity:** $T_\lambda(m_0 \to 0) = \int_0^{m_0} \frac{dm}{g(m) + \lambda m}$, strictly increasing in $m_0$.
   - **Exact Saturated Recurrent/Gate Barrier ($L(w) = \frac{1}{2}(\tanh w + 1)^2$, $g_{\text{sat}}(w) = (\tanh w + 1)\text{sech}^2 w$):** Integrating $\frac{\cosh^3 w}{e^w} = \frac{1}{8}(e^{2w} + 3 + 3e^{-2w} + e^{-4w})$ yields the exact closed-form exponential barrier:
     $$T_{\text{sat}}(\gamma_0 \to 0;\, \lambda=0) \;=\; \frac{e^{2\gamma_0}}{16} + \frac{3}{8}\gamma_0 + \frac{5}{32} - \frac{3}{16}e^{-2\gamma_0} - \frac{1}{32}e^{-4\gamma_0} \;=\; \Theta\!\left(e^{2\gamma_0}\right),$$
     whereas norm-matched isotropic weights start at $m_{\text{rand}} = \gamma_0/\sqrt{d} \ll 1$ with $T_{\text{sat}}(m_{\text{rand}}) = O(\gamma_0 / \sqrt{d})$.
   - **Exact Cross-Entropy Logit-Margin Barrier ($L_{\text{CE}}(m) = \log(1 + e^m)$, $g_{\text{CE}}(m) = \sigma(m)$):** Integrating $(1 + e^{-m})\,dm$ gives:
     $$T_{\text{CE}}(\gamma_0 \to -\gamma_*;\, \lambda=0) \;=\; (\gamma_0 + \gamma_*) + \bigl(e^{\gamma_*} - e^{-\gamma_0}\bigr),$$
     yielding strictly positive escape excess $\Delta T_{\text{CE}} = \gamma_0(1 - d^{-1/2}) + (e^{-\gamma_0/\sqrt{d}} - e^{-\gamma_0}) > 0$ for all $\gamma_0 > 0, d \ge 2$.
   - **General Multi-Dimensional Gradient-Flow Action Bound:** By Cauchy–Schwarz along any smooth trajectory $\dot{W} = -\nabla L_{P2}(W)$ from $W_{\text{init}}$ to $W(T) \in \mathcal{B}_{P2}$, $T \ge \|W(T) - W_{\text{init}}\|_F^2 / \bigl(L_{P2}(W_{\text{init}}) - L_{P2}(W(T))\bigr)$ (and $T \ge \|W(T) - W_{\text{init}}\|_F / G_{\max}$ for $G_{\max}$-Lipschitz loss).
3. *(Universal Selective Rescue Interaction Theorem — Weight Decay `AdamW` & Shrink-and-Perturb)*
   Turning on isotropic weight decay $\lambda > 0$ shrinks the locked `P1` margin exponentially ($\gamma(t) \le \gamma_0 e^{-\lambda t}$; discrete $(1-\eta\lambda)^t \gamma_0$), collapsing the exponential saturated barrier $\Theta(e^{2\gamma_0})$ to logarithmic $O(\lambda^{-1}\ln \gamma_0)$. Moreover, for **ANY** strictly positive task gradient $g(m) > 0$, the exact rescue benefit $\Delta_{\text{WD}}(m_0; \lambda) := T_0(m_0) - T_\lambda(m_0)$ obeys:
   $$\text{Interaction Excess} \;=\; \Delta_{\text{WD}}(m_{P1}; \lambda) - \Delta_{\text{WD}}(m_{\text{rand}}; \lambda) \;=\; \int_{m_{\text{rand}}}^{m_{P1}} \frac{\lambda m}{g(m)\bigl(g(m) + \lambda m\bigr)}\,dm \;>\; 0 \qquad \forall\, m_{P1} > m_{\text{rand}} \ge 0,\; \lambda > 0!$$
   Likewise, Shrink-and-Perturb ($W \leftarrow \alpha W + \sigma\xi$, $\alpha \in (0, 1)$) produces immediate escape reduction $\int_{\alpha m_0}^{m_0} \frac{dm}{g(m)}$, which is strictly greater on structured `P1` ($m_{P1}$) than on isotropic norm-matched `W_rand` ($m_{\text{rand}}$).
4. *(Orthogonal Low-Rank Bypass Theorem — `LoRA`: $W_{\text{eff}} = W_{P1} + BA$)*
   Suppose `P1` facts live on input/context subspace $S_{P1} = \text{span}(X_{P1})$ and dynamic `P2` task inputs live on an orthogonal complement subspace $S_{P2} \perp S_{P1}$ with $\dim(S_{P1}) + \dim(S_{P2}) \le d_{\text{in}}$. Freezing $W_{P1}$ and optimizing rank-$r_{P2}$ adapter $BA$ with $\text{row}(A) \subseteq S_{P1}^\perp$ yields **simultaneous exact `P1` preservation and exact `P2` escape**:
   $$(W_{P1} + BA) X_{P1} = W_{P1} X_{P1} \;(\Delta L_{P1} = 0), \qquad (W_{P1} + BA) X_{P2} = Y_{P2}.$$
   Conversely, when `P1` and `P2` collide on the **identical** input support ($S_{P1} = S_{P2}$, conflicting targets — the exact `LAW-1` same-schedule shared-port limit), simultaneous preservation and override is **mathematically impossible (`PROVED_UNSAT`)**.

**Machine-Checked Z3 & Numerical Verification (`verify_general_theorems.py`, `5.48s`):**
- `4/4` universal Z3 `NRA` proofs (`PROVED_UNSAT`): projection separation, antagonistic distance cross-term, selective WD integrand positivity $\frac{1}{g} - \frac{1}{g+\lambda m} > 0$, and discrete margin-shrinkage excess.
- Closed-form $T_{\text{sat}}$ and $T_{\text{CE}}$ match 4,000-panel Simpson quadrature to max error `2.99e-10` and `8.70e-14`.
- `48/48` $(\gamma_0, d, \lambda)$ grid points show strictly positive selective rescue interactions for BOTH WD and S&P; at $\gamma_0 = 4.0, d = 768, \lambda = 0.1$: `sat_T0_P1 = 187.97` vs. `sat_T0_rand = 0.136` (`1,384×`), WD reduces `P1` to `8.98` (interaction excess **`+178.99`**), S&P excess **`+183.58`**, CE interaction excess **`+0.7965`**.
- Exact Frobenius-norm-matched matrix sweep (`max_err = 8.88e-16`, $d \in \{16..128\}$): ratio `P1 / rand` scales linearly from `14.72×` ($d=16$) to `108.63×` ($d=128$).
- `3/3` LoRA Z3 proofs ($(d_{\text{in}}, r_{P1}, r_{P2}) \in \{(4,2,2), (6,3,3), (8,4,4)\}$): orthogonal subspaces `WITNESS_SAT`, shared conflicting subspace `PROVED_UNSAT`.

---

## 2. Theorem G4.2 — General Orthogonal Residual-Channel Necessity & Corollary 1.1 Whole-System vs. Local-Mean Trade-off

### 2.1 Formal Setting (Arbitrary $L$-Unit Weight-Shared Architectures)

Consider any $L$-unit architecture ($L \ge 2$: looped Transformer of $L$ recurrent depth steps or $L$ shared token positions, 2D Neural Cellular Automaton on $L$ cells, or tiled ring of size $L$) with visible observable width $m \ge 1$ bits per port and orthogonal hidden/residual channel width $d_Z \ge 0$ bits per unit. Compare:
- **Weight-Shared / Looped / Tiled ($d_Z \ge 0$):** All $L$ units share ONE layer/kernel parameter vector of bit-length $K_{\text{layer}}(d_Z)$, plus $O(\log L)$ bits encoding depth/size $L$.
- **Unshared / Heterogeneous ($L$ independent layers/sites):** Each unit $\ell \in \{1, \dots, L\}$ holds an independent parameter vector of bit-length $K_{\text{layer}}(0)$.

### 2.2 Theorem G4.2 (Parts A, B, C & Recursive-Collapse Corollary)

**Theorem G4.2.**
1. *(Part A — Strict Symmetry Interior Exclusion at $d_Z = 0$)*
   For ANY $m \ge 2$ and ANY $L \ge 1$, a fully symmetric deterministic weight-shared architecture with zero hidden/residual width ($d_Z = 0$) maps every visible coordinate via the identical local 1-bit operator $(c_1, c_2) \in \{(0,0), (1,0), (0,1)\}$, restricting total capacity strictly to corners $(C_{\text{mem}}, C_{\text{step}}^{\text{cond}}) \in \{(0,0), (m,0), (0,m)\}$: **interior coexistence $(C_{\text{mem}} \ge 1 \land C_{\text{step}}^{\text{cond}} \ge 1)$ is impossible**. Likewise, on dual schedules with $d_Z = 0$ (memoryless static map $Y' = f(Y)$), **any breach $C_{\text{mem}} + C_{\text{step}}^{\text{cond}} > m$ is impossible** because $I(X; f(X)) + H(X \mid f(X)) = H(X) = m$.
2. *(Part B — Orthogonal Residual-Channel Unlocking at $d_Z \ge 1$ & $L$-Independent Description Length)*
   Paying orthogonal hidden/residual width $d_Z \ge 1$ while preserving **100% weight sharing** across all $L$ units unlocks:
   - *(Same schedule)* ALL $m - 1$ interior Pareto points $(k_1, m - k_1)$ ($1 \le k_1 \le m - 1$) at $d_Z = 1$ (while keeping $C_{\text{mem}} + C_{\text{step}}^{\text{cond}} \le m$ invariant), and
   - *(Dual schedule)* Full coexistence up to $(C_{\text{mem}}, C_{\text{step}}^{\text{cond}}) = (m, m)$ (total **$2m$ bits**) once $d_Z$ supplies schedule discrimination ($|Z| \ge 2$) and conditional Ashby sink variety ($|Z_{\text{ashby}}| \ge 2^{k_2}$, $I(D; Z \mid Y_{\text{dist}}) \ge k_2$),
   while keeping total description length **independent of linear scaling in $L$**:
   $$K_{\text{tiled}}(L) \;=\; K_{\text{layer}}(d_Z) + \lceil \log_2(L + 1) \rceil + O(1) \;=\; K_{\text{layer}}(d_Z) + O(\log L), \qquad K_{\text{unshared}}(L) \;=\; L \cdot K_{\text{layer}}(0).$$
3. *(Part C — Exact Corollary 1.1 Split Under I.I.D. Bit-Flip / Quantization Copy Noise $\mu$ Across $G$ Generations)*
   Suppose each stored parameter bit independently suffers copy/quantization error probability $\mu \in (0, 1/2)$ per generation across $G \ge 1$ generations (per-bit survival $q = (1 - \mu)^G \approx e^{-G\mu}$ under irreversible error, or $q_{\text{BSC}} = \frac{1 + (1-2\mu)^G}{2}$ under symmetric BSC), with effective critical bit-sensitivity fractions $\alpha_{\text{tiled}}, \alpha_{\text{unshared}} \in (0, 1]$. Define $B_T := \alpha_{\text{tiled}} K_{\text{tiled}}(L)$ and $B_U := \alpha_{\text{unshared}} K_{\text{layer}}(0)$.
   - **Whole-System / Worst-Window Viability ($P_{\text{whole}}$, requiring ALL $L$ units intact):**
     $$P_{\text{whole}}^{\text{tiled}} \;=\; q^{B_T} \;\approx\; \exp\bigl(-\alpha_{\text{tiled}} G \mu K_{\text{tiled}}\bigr), \qquad P_{\text{whole}}^{\text{unshared}} \;=\; q^{L B_U} \;\approx\; \exp\bigl(-\alpha_{\text{unshared}} G \mu L K_{\text{layer}}\bigr).$$
     Hence weight-sharing **strictly wins whole-system viability** for every $\mu > 0, G \ge 1$ whenever:
     $$L \;>\; L^* \;:=\; \frac{\alpha_{\text{tiled}} K_{\text{tiled}}}{\alpha_{\text{unshared}} K_{\text{layer}}} \qquad \Bigl(=\; \frac{\alpha_{\text{tiled}}}{\alpha_{\text{unshared}}} \text{ when } K_{\text{tiled}} = K_{\text{layer}}\Bigr),$$
     raising the Eigen error threshold by a factor $\mu_c^{\text{tiled}} / \mu_c^{\text{unshared}} = \Theta(L)$.
   - **Mean Per-Unit / Localized Survival ($E_{\text{local}} = \frac{1}{L}\sum_{\ell=1}^L \mathbf{1}[\text{unit }\ell\text{ intact}]$):**
     Because shared-weight corruption is **100% pleiotropic** (blast radius $= L/L = 1$) while unshared corruption is **spatially localized** (blast radius $= 1/L$):
     $$E_{\text{local}}^{\text{tiled}} \;=\; q^{B_T}, \qquad E_{\text{local}}^{\text{unshared}} \;=\; \frac{1}{L}\sum_{\ell=1}^L q^{B_U} \;=\; q^{B_U},$$
     with unit-survival variance $\text{Var}_{\text{unshared}} = \frac{1}{L} q^{B_U}(1 - q^{B_U}) = O(1/L)$ vs. all-or-nothing $\text{Var}_{\text{tiled}} = q^{B_T}(1 - q^{B_T})$.
   - **Simultaneous Corollary 1.1 Dichotomy:** Whenever $B_U < B_T < L \cdot B_U$ (the exact regime of a wider-residual looped Transformer or multi-channel NCA with $L > L^*$), for **EVERY** $\mu \in (0, 1/2)$ and **EVERY** $G \ge 1$:
     $$P_{\text{whole}}^{\text{tiled}} \;>\; P_{\text{whole}}^{\text{unshared}} \qquad \textbf{AND SIMULTANEOUSLY} \qquad E_{\text{local}}^{\text{unshared}} \;>\; E_{\text{local}}^{\text{tiled}}!$$
     Moreover, the localized advantage ratio $E_{\text{local}}^{\text{unshared}} / E_{\text{local}}^{\text{tiled}} = q^{-(B_T - B_U)} \approx \exp\bigl(+G\mu(B_T - B_U)\bigr)$ grows exponentially at high noise $\mu$.
4. *(Part D — Recursive Model-Collapse Anchoring Bound for `G4_5`)*
   Under iterative synthetic resampling across generations $G = 0, 1, 2, \dots$ with real-data anchor mixture fraction $\rho \in [0, 1)$ and per-generation synthetic drift $\mu_{\text{eff}} > 0$, excess log-perplexity $\Delta_G = \ln(\text{PPL}_G / \text{PPL}_0)$ satisfies $\Delta_{G+1} = (1 - \rho)\Delta_G + \mu_{\text{eff}}$ ($\Delta_0 = 0$), with exact closed-form solution:
   $$\Delta_G(0) = \mu_{\text{eff}} G \;\implies\; F(G) := \frac{\text{PPL}_0}{\text{PPL}_G} = \exp(-\mu_{\text{eff}} G), \qquad \Delta_G(\rho) = \frac{\mu_{\text{eff}}}{\rho}\bigl(1 - (1 - \rho)^G\bigr) < \min\!\left(\mu_{\text{eff}} G,\; \frac{\mu_{\text{eff}}}{\rho}\right) \;\;\forall G \ge 2.$$
   At $\rho = 0.10, G = 5$, $\Delta_5(0.10)/\Delta_5(0) = \frac{40951}{50000} = 0.81902$ (**exact `18.10%` reduction** in log-PPL drift, and $\ge 18.1\%$ reduction in linear PPL drift by convexity of $e^x - 1$).

**Analytical Proof of Theorem G4.2.**
- *Part A:* Under strict coordinate symmetry with $d_Z = 0$, every visible coordinate $i \in \{1..m\}$ executes the same 1-bit deterministic map $f$, whose $(c_1, c_2) \in \{(0,0), (1,0), (0,1)\}$ satisfies $c_1 c_2 = 0$; summing over $m$ coordinates yields $C_{\text{mem}} C_{\text{step}}^{\text{cond}} = m^2 c_1 c_2 = 0$, forbidding the interior. On dual schedules without hidden state ($|Z|=1$), injectivity ($C_{\text{mem}} = m$) contradicts any multi-input fiber collapse ($C_{\text{step}}^{\text{cond}} > 0$) by pigeonhole.
- *Part B:* Introducing a 1-bit hidden mode $z_i \in \{0,1\}$ with identical shared rule $f_{\text{shared}}(x, z) = (f_{\text{mem}}(x)\text{ if }z=0\text{ else }f_{\text{homeo}}(x))$ assigns $k_1$ sites $z_i=0$ and $m-k_1$ sites $z_i=1$, achieving $(k_1, m-k_1)$ with $100\%$ parameter sharing. Dual-schedule $(m, m)$ uses 1 schedule bit + an $m$-bit orthogonal Ashby sink storing $D$ during step perturbations, yielding $I(D; Z \mid Y_{\text{dist}}) = m$; any sink with $< 2^m$ states cannot injectively absorb $2^m$ disturbances (even via a stochastic doubly-sub-stochastic channel, proved in `QF_LRA`).
- *Part C:* Since $0 < q < 1$, the map $B \mapsto q^B$ is strictly decreasing. Thus $B_U < B_T < L B_U \iff q^{B_U} > q^{B_T} > q^{L B_U}$, directly yielding both simultaneous inequalities $P_{\text{whole}}^{\text{tiled}} = q^{B_T} > q^{L B_U} = P_{\text{whole}}^{\text{unshared}}$ and $E_{\text{local}}^{\text{unshared}} = q^{B_U} > q^{B_T} = E_{\text{local}}^{\text{tiled}}$.
- *Part D:* By induction, $\Delta_G(\rho) = \mu_{\text{eff}} \sum_{t=0}^{G-1} (1-\rho)^t = \frac{\mu_{\text{eff}}}{\rho}(1-(1-\rho)^G)$. Since $0 < 1 - \rho < 1$, each term $(1-\rho)^t < 1$ for $t \ge 1$, so for all $G \ge 2$, $\Delta_G(\rho) < G\mu_{\text{eff}} = \Delta_G(0)$, while $1 - (1-\rho)^G < 1 \implies \Delta_G(\rho) < \mu_{\text{eff}}/\rho$. $\blacksquare$

**Machine-Checked Z3 Verification (`verify_general_theorems.py`, `1.38s`):**
- `5/5` observable widths ($m \in \{2..6\}$): $d_Z = 0$ interior `PROVED_UNSAT`; $d_Z = 1$ unlocks all $m - 1$ Pareto points (`WITNESS_SAT`) with simplex breach `PROVED_UNSAT`.
- `4/4` dual-schedule widths ($m \in \{1..4\}$): $d_Z = 0$ breach `PROVED_UNSAT`; $d_Z \ge m$ achieves full $2m$-bit capacity (`WITNESS_SAT`); sink cardinality $2^m - 1$ `PROVED_UNSAT` (even over fractional channels in `QF_LRA`).
- Universal Z3 `NRA` proof of the Corollary 1.1 simultaneous split (`PROVED_UNSAT`), plus polynomial power proofs for ALL $q \in (0, 1)$ across $L \in \{3, 4, 8, 12, 16\}$ and full irreversible + BSC numerical sweeps (`L=4..32`, `mu=0.001..0.02`, `100%` simultaneous split verified).
- `6/6` generation horizons ($G \in \{2, 3, 4, 5, 6, 10\}$) verified in Z3 `NRA` for recursive collapse anchoring (`PROVED_UNSAT`), with exact rational check `40951/50000` (`18.098%`) at $G = 5, \rho = 0.10$.

---

## 3. Strict Epistemic Partition (What Is Proved vs. What Gate 4 Tests Empirically)

| Epistemic Category | Claims | Verification Standard |
|---|---|---|
| **(A) Mathematically Universal Theorems** | Theorems **G4.1(A, B, C)** & **G4.2(A, B, C, D)** — hitting-set lower bound $\lceil m_{\text{latch}}/c_{\text{port}} \rceil$, arbitrary-$N$ `P0` $d=1$, de Bruijn $Z_q(2r+1)$, global-controller collapse, exact gradient-flow escape integrals & positive selective WD/S&P interaction, orthogonal LoRA zero-forgetting, $d_Z=0$ symmetry exclusion, Corollary 1.1 simultaneous split, and geometric recursive-collapse anchoring. | Exact arbitrary-parameter analytical proof + Z3 `4.15.4` `PROVED_UNSAT` / `WITNESS_SAT`. |
| **(B) Falsifiable Cross-Formalism Empirical Hypotheses (Gate 4)** | Whether **real published biological networks** (`biodivine-boolean-models`), **alien non-lattice substrates** (`SK_COMBINATORS`, `MASS_ACTION_CRN`), **open-weight 124M–160M LLMs** (`pythia-160m`, `gpt2`), **4-bit quantized Looped vs. Unshared PyTorch Transformers**, **16-ch 2D Growing NCAs**, and **WikiText-2 recursive `gpt2` loops** actually occupy the local-latch / antagonistic-subspace / pleiotropic regimes where Theorems G4.1–G4.2 activate (rather than triggering global-controller bypasses, continuous detours, or non-exponential collapse). | Cryptographically pre-registered BEFORE any Gate 4 experiment runs (`PRED_GATE4_BIO_ALIEN` & `PRED_GATE4_LLM_GPU`) with explicit falsification triggers. |
| **(C) Representation-/Architecture-Specific Constants** | Exact scaling exponent of discrete memory barrier ($2^k$ LUT vs. $k$ factorized latch vs. $Z_q(2r+1)$ CA vs. $O(1)$ global-head TM); exact numerical crossover $L^* = \frac{\alpha_t K_{\text{tiled}}}{\alpha_u K_{\text{layer}}}$; activation-specific norm-overshoot dip behavior (killed as universal in Gate 3); and per-neuron axis-alignment under unregularized BPTT (killed in Gate 3). | Explicitly bounded; never over-claimed as universal laws. |
