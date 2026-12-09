# The Geometry of Behavioral Adaptation: Universal 1-Edit Topology, the Local-Latch Memory Trap, and Channel-Regime Fault Tolerance Across Formal, Biological, and Neural Substrates

*Project Cartography — Gates 1–4 Complete Preprint Manuscript*  
*Cryptographically Pre-Registered, Dead-Rock Verified (`0.000` bits), Red-Team Audited (`18` Logged Dead Ends, `69/69`+ SHA-256 Verified Artifacts)*

---

## Abstract

Unrelated dynamical systems—cellular automata, gene-regulatory networks, chemical reaction networks, sheared inert matter, living regenerating tissues, and gradient-trained neural networks—repeatedly converge on the same repertoire of adaptive behaviors (static memory, periodic oscillation, active homeostasis, and lesion repair). Explaining this convergence has polarized around two extremes: strong "Platonic ingression" (invoking extra-physical structure beyond local information theory) versus dismissive simplicity bias ($P(b) \sim 2^{-K(b)}$, treating pattern space as an unstructured collection of island sizes).

Here we resolve this stalemate by mapping not just *island sizes*, but the **navigable 1-edit transition geometry** and **dynamical adaptation barriers** across **eight genuinely distinct substrates**—1D Elementary Cellular Automata, Kauffman Boolean Networks, 3-state Turing Machines, 8-node signed Ising/Threshold networks, pure symbolic `{S, K, I}` Combinators, continuous Mass-Action Chemical Reaction Networks, **90 empirically reconstructed peer-reviewed biological regulatory networks** (`sybila/biodivine-boolean-models`), and **modern PyTorch neural architectures** (BPTT recurrent networks, 2D 16-channel Growing Neural Cellular Automata, multi-head Looped vs. Unshared Transformers, and open-weight `gpt2` 124M / `EleutherAI/pythia-160m` LLMs)—governed throughout by cryptographic pre-registration before execution, strict `0.000`-bit dead-rock controls, and an independent adversarial Red Team that permanently logged **18 falsified hypotheses** in an immutable `DEAD_ENDS.jsonl` ledger.

Five cross-substrate laws survive rigorous formal proof (Z3 `4.15.4` + general analytical proofs) and adversarial testing, each with explicitly verified boundary conditions:
1. **Universal 1-Edit Behavioral Topology Beyond 1D Continuity (`LAW-3`):** After removing marginal simplicity bias and each universe's best-fit 1D Lipschitz continuity walk, alien rule spaces share the same 2-feature bifurcation geometry—an isolated static-memory side-branch chasm (`P1`) and an enriched complex–chaos bridge (`P3 ↔ P4`): continuous Chemistry vs. Quantized Neural Networks (`r = +0.879`, Mantel `p = 0.0083`, beyond-1D partial `r = +0.821, p = 0.0002`), pure symbolic `{S, K, I}` Combinators vs. Neural (`r = +0.772`, partial `+0.665, p = 0.0010`), and **90 real living biological networks vs. Neural (`r = +0.695`, partial `+0.590, p = 0.0038`) and vs. Chemistry (`r = +0.815`, `{P1..P4}` core `r = +0.807, partial +0.701`)**, whereas degree- and bias-matched random Boolean nulls fail completely (`partial r = -0.081`). Living biology sits overwhelmingly in ordered/periodic regimes (`96.7%` `P0+P1+P2`, `0.0%` `P4_CHAOTIC`), reinforcing our falsification of naive edge-of-chaos agency (`Target 3 KILL`, `0/6` complexity estimators collapse).
2. **The Local-Latch Memory Trap & Selective Shrink-and-Perturb Rescue (`Theorem G4.1`):** Static memory (`P1`) is not a stepping stone to active adaptive control (`P2`)—when stored across distributed local latches, it forms a proven persistence barrier ($d_{\text{edit}} \ge \lceil m_{\text{latch}}/c_{\text{port}}\rceil$; exact necklace feedback-arc-set barrier $Z_q(2r+1)$ in arbitrary $(q, r)$ 1D CAs) that collapses to $d = 1$ under a global master controller (`TM` bypass). Prospectively validated in prime-$L=31$ `ECA` (`p = 0.0032`), unseen Ising `THRESHOLD_NET` (`p = 0.0233`, zero L1-norm confound `p = 0.699`), latched `KBN` (`4×` collapse, `p = 0.0015`), BPTT RNNs (**`96.3%–99.4%` pure structured topology** above exact layer-wise norm-matched & element-shuffled controls, `12/12`, `p = 0.00024`), and **real open-weight `gpt2` (124M)** (**`11/11` unanimous trap** vs. exact layer-wise norm-matched random offsets across 3 learning rates and 2 GPU types, `fAUC -0.087, p_2s = 0.00098`; **`11/11` unanimous selective Shrink-and-Perturb interaction** `+0.082, p_2s = 0.00098`, where S&P has zero effect `-0.0004` on norm-matched random weights). Real published biological circuits avoid deep lock-in (`max C_mem = 1.125b`), yet `93.3%` of escaping biological switches still erase $\ge 50\%$ memory before hitting active control (`vs. 50.1%` accepted-edit neutral drift, `p = 0.00051`).
3. **Shared-Port Capacity Simplex & Conditional Ashby Sink Gating (`LAW-1`):** Across all discrete, chemical, biological, and neural substrates (`0` violations), single-schedule memory and active disturbance erasure on a shared $m$-bit port obey $C_{\text{mem}}(Y) + C_{\text{step}}^{\text{cond}}(Y) \le m$, strictly gated by conditional Ashby sink absorption $I(D; Z \mid Y_{\text{dist}})$; breaching $m$ across dual schedules requires $|Z| \ge 2$ (`1.0` bit), spontaneously discovered by BPTT with zero supervision on $Z$ (`6.000b`).
4. **Full-Symmetry Exclusion, Orthogonal Hidden Channels, and the Lethal-vs.-Bounded Fault-Tolerance Crossover (`LAW-2` & `Theorem G4.2`):** Strictly weight-shared 1-channel systems (`dim_Z = 0`) are locked out of interior memory+control coexistence (`0%`), unlocked universally by paying an orthogonal hidden-channel tax (`dim_Z >= 1`: `+13.75 dB` PSNR hole repair & `C_step_cond = 1.882b` vs. `0.000b` in real 2D 16-channel Growing NCAs with zero supervision on `Z`). Crucially, live GPU falsification revealed an exact **noise-channel crossover** in deep Transformers: under **bounded 4-bit bit-flips**, depth-tied `LOOPED_WIDE` loses **`0/8`** to `UNSHARED_6LAYER` due to coherent $O(T)$ residual amplification (`4.26×` vs. `1.77×`), whereas under **lethal single-parameter faults**, the sign flips **`100%`**—`LOOPED_WIDE` wins **`7/7`** on IEEE-754 float32 bit-flips (`3.85×` survival, hazard ratio `5.10×` matching `5.86×` parameter compression) and **`3/3`** on finite `±100` weight spikes (up to `12.6×`).
5. **Local Information Bounds & Direct LLM Recursive Collapse (`Target 4` & `G4-5`):** `0/5` empirical anchor systems violate local bounds (`89.4%` blind prediction score), and direct `gpt2` recursive fine-tuning on real WikiText-2 (`0` train/test overlap) yields strictly monotonic collapse (`36.2 → 100.5` PPL, `R²_log = 0.904`) bounded `67.9%` / `85.7%` by `10%` / `25%` real-data anchors (`p = 0.00020`).

Together, these results replace mystical Platonism and flat simplicity bias with **Pattern-Space Geometry**: a measurable, substrate-independent landscape of traps, toll booths, and bridges that causally constrains both biological evolution and modern AI learning.

---

## 1. Introduction: From Metaphysics to Navigable Pattern-Space Geometry

Michael Levin’s "Platonic space" thesis highlights a genuine empirical mystery: planarian tissues, bacterial chemotaxis loops, synthetic gene circuits, cyclically sheared non-Brownian bead suspensions, and neural cellular automata independently discover identical adaptive behaviors—bistable memory, exact adaptation, oscillation, and detouring around permanent damage. Earlier theoretical work ([breakthrough_paper.md](file:///Users/rahim/Downloads/control-leverage-probe/breakthrough_paper.md)) established the **Algorithmic Channel Sandwich** ($K(M^*) - I_{\text{env}} \le K(W) \le \frac{\ln(1/p_{\min})}{\alpha(W)G\mu}$) and **Dimensional Percolation Law** ($I_{\text{digital}} = P_{\text{span}}(f,d)H(S)$), explaining *why* heritable large organisms are squeezed into modularly tiled low-$K$ corners without extra-physical causation.

Yet a deeper question remained open: **Beyond 0D island sizes ($P(b) \sim 2^{-K(b)}$), does the space of dynamical rules possess universal, representation-independent topological laws governing *which* behaviors can mutate into which, *which* competencies exclude one another, and *how* evolution and gradient descent get trapped or escape?**

To guard against LLM confirmation bias, toy-simulator circularity, and post-hoc storytelling, we implemented **Project Cartography** across six isolated divisions—**Div I** (Formal Cartography), **Div II** (Analytical Proofs & Z3 SMT), **Div III** (Real-Data Empirical Bench), **Div IV** (Neural & GPU Substrates), **Div V** (Cryptographic Blind Oracle), and **Div VI** (Adversarial Red Team)—advancing strictly through four falsification gates:
- **Gate 1:** Exhaustive/systematic enumeration of 3 raw formal universes (`ECA`, `KBN`, `TM`) + Z3 proofs + Red-Team kills.
- **Gate 2:** Blinded pre-registered tests on trained neural networks and 5 strictly verified real-world anchor papers.
- **Gate 3:** Prospective acid tests of non-circular implications (Memory Trap across 4 discrete universes including unseen Ising `THRESHOLD_NET`, BPTT fine-tuning with exact norm-matched controls, grokking, and surgical ablation).
- **Gate 4:** Textbook-grade generalization to **90 real published biological gene networks** (`sybila/biodivine-boolean-models`), **2 truly alien non-lattice formalisms** (`SK_COMBINATORS`, `MASS_ACTION_CRN`), general analytical theorems, and **real Modal GPU experiments** on open-weight LLMs (`gpt2` 124M, `EleutherAI/pythia-160m`), PyTorch Looped vs. Unshared Transformers, 2D 16-channel Growing NCAs, and real HuggingFace `WikiText-2` recursive collapse.

---

## 2. Formal Theory (Machine-Checked in Z3 `4.15.4` + General Proofs)

Full proofs and Z3 verification code live in [general_theory.md](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate4/theory/general_theory.md) and [verify_general_theorems.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate4/theory/verify_general_theorems.py).

### Theorem 1 (`LAW-1`: Shared-Port Capacity Simplex, Conditional Ashby Sink & Dual-Schedule State Tax)
Let $Y \in \{0,1\}^m$ be a shared $m$-bit observable port and $Z$ an internal state space. Define transient-kick memory $C_{\text{mem}}(Y) = I_{\text{adj}}(K; Y_{\text{late}})$ and **conditionally Ashby-gated** sustained-disturbance erasure $C_{\text{step}}^{\text{cond}}(Y) = \min\big(C_{\text{step}}^{\text{rej}}(Y),\; I_{\text{adj}}(D; Z \mid Y_{\text{dist}})\big)$.
1. **Single-Operator Conservation:** Under any single operator (or memoryless $|Z|=1$), $C_{\text{mem}}(Y) + C_{\text{step}}^{\text{cond}}(Y) \le m$ bits (Z3 `PROVED_UNSAT` for $k_1 + k_2 > m$, $m \in \{1..6\}$; exact Hamming-MSE surrogate ceiling `3.082408b` over all $8^8 = 16{,}777{,}216$ maps on $m=3$, `3.000000b` for coordinate-separable maps).
2. **Conditional Ashby Requisite Variety:** Achieving $k_2$ bits of active erasure requires $|Z| \ge 2^{k_2}$ internal sink states (`PROVED_UNSAT` below). Unconditional $I(D; Z)$ is vulnerable to passive-dead-rock + memory-fanout spoofing (caught and killed by Div VI in Gate 1); conditioning on $Y_{\text{dist}}$ eliminates 100% of spoofs across all 8 substrates.
3. **Dual-Schedule State Tax:** When transient kicks $K$ and repeated disturbances $D$ arrive on distinct temporal schedules ($T \ge 3$), breaching $C_{\text{mem}} + C_{\text{step}}^{\text{cond}} > m$ is `PROVED_UNSAT` at $|Z|=1$ and requires $|Z| \ge 2$ ($\ge 1.0$ internal state bit; full $2m$-bit dual capacity requires $d_Z \ge m$ orthogonal bits, `PROVED_UNSAT` for $|Z| < 2^m$).

### Theorem 2 (`LAW-G4.1`: General Local-Latch Persistence Lower Bound, Global-Controller Bypass & Gradient Escape Action)
1. **Distributed Local-Latch Barrier:** If a `P1` static-memory rule $f$ stores fixed-point retention across $m_{\text{latch}}$ disjoint local latch components and each 1-edit mutation alters at most $c_{\text{port}}$ latches ($1 \le c_{\text{port}} < m_{\text{latch}}$), then escaping all static fixed points satisfies
   $$d_{\text{edit}}(f_{P1},\; \mathcal{F}_{\text{zero-FP}}) \;\ge\; \left\lceil \frac{m_{\text{latch}}}{c_{\text{port}}} \right\rceil$$
   whereas escaping a uniform `P0` constant rule takes exact $d_{\text{edit}} = 1$ (proved universally in Z3 first-order logic and tight across 36/36 $(m_{\text{latch}}, c_{\text{port}})$ pairs). For arbitrary $q$-state, radius-$r$ 1D Cellular Automata over all ring lengths $L \ge 1$, the de Bruijn fixed-point graph $B_{q, 2r}$ decomposes into edge-disjoint directed cycles whose exact minimum feedback-arc-set escape barrier from the identity rule is Euler's necklace polynomial:
   $$d_H\big(f_{\text{id}}^{(q,r)},\; \mathcal{F}_{\text{zero-FP}}(\forall L)\big) \;=\; Z_q(2r+1) \;=\; \frac{1}{2r+1}\sum_{d \mid (2r+1)} \varphi(d)\, q^{(2r+1)/d} \;\ge\; \frac{q^{2r+1}}{2r+1}$$
   verified tight in Z3 across `(2,0)->2`, `(2,1)->4`, `(2,2)->8`, `(2,3)->20`, `(3,0)->3`, `(3,1)->11` (vs. exact $d_H = 1$ from `P0`).
2. **Global-Controller Bypass:** Whenever a mutation operator provides a global master-regulator or single moving head ($c_{\text{port}} = m_{\text{latch}}$), the barrier collapses identically to $\lceil m_{\text{latch}}/c_{\text{port}}\rceil = 1$ (verified in Z3 for master-repressor GRNs and single-head TMs).
3. **Continuous Neural Gradient-Flow Escape Barrier & Selective Pullback Rescue:** For a smooth network locked in a rank-$r$ static memorization margin $\gamma_0 > 0$ (`P1`) versus an exact layer-wise Frobenius norm-matched unstructured perturbation (`RAND`) in dimension $d \gg r$, structured alignment concentrates antagonistic margin energy as $R^2/r \gg R^2/d$, yielding strictly greater gradient escape action $T_{\text{sat}}(\gamma_0 \to 0)$ / $T_{\text{CE}}(\gamma_0 \to -\gamma_*)$ and strictly positive selective rescue interaction `(benefit on P1) - (benefit on norm-matched RAND) > 0` under isotropic pullback (weight decay or Shrink-and-Perturb; Z3 `NRA` `PROVED_UNSAT` across 4/4 universal lemmas & 48/48 grid points).

### Theorem 3 (`LAW-2` & `Theorem G4.2`: Full-Symmetry Exclusion & Fault-Tolerance Channel Crossover)
1. **Full-Symmetry Interior Exclusion:** Under full structural symmetry (identical local rule $R=1$ **and** translation-invariant local wiring, $d_Z = 0$), simultaneous interior coexistence $(C_{\text{mem}} \ge 1, C_{\text{step}}^{\text{cond}} \ge 1)$ is `PROVED_UNSAT` for all $m \in \{2..6\}$; paying an orthogonal hidden-channel tax ($d_Z \ge 1$) unlocks the full Pareto interior (`WITNESS_SAT`).
2. **Fault-Tolerance Channel Crossover (Sharpened by Live GPU Falsification):** Compare a depth-$T$ weight-shared model ($K_{\text{tiled}}$) against an unshared $T$-layer model ($K_{\text{unshared}} \approx T K_{\text{tiled}}$):
   - Under **lethal/catastrophic single-parameter faults** (Eigen sparse-hazard regime, e.g. IEEE-754 exponent flips or large weight spikes), whole-system viability obeys $P_{\text{whole}} \approx \exp(-\alpha G \mu K)$, giving weight-sharing an exponential advantage proportional to parameter compression $T$.
   - Under **bounded sub-threshold quantization noise** (dense/CLT regime), depth weight-tying coherently amplifies the identical block perturbation in series ($O(T\|\Delta W\|)$), whereas unshared layers average independent perturbations incoherently ($O(\sqrt{T}\|\Delta W\|)$)—reversing the advantage in favor of unshared layers.

---

## 3. Epistemic Architecture & Cryptographic Audit Integrity

All experiments across Gates 1–4 enforced six software-verified safeguards via [oracle_bus.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/oracle_bus.py):
- **SHA-256 Artifact Ledger ([ledger.jsonl](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/ledger.jsonl)):** **`69 / 69`+ artifacts verified (`failed = 0`)**.
- **Strict Pre-Registration Causality ([preregistrations.jsonl](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/preregistrations.jsonl), [evaluations.jsonl](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/evaluations.jsonl)):** All 6 pre-registered prediction bundles (`PRED_GATE2_NEURAL`, `PRED_GATE2_ANCHORS`, `PRED_GATE3_EVO`, `PRED_GATE3_NEURAL`, `PRED_GATE4_BIO_ALIEN`, `PRED_GATE4_LLM_GPU`) were SHA-256 committed strictly before corresponding execution timestamps (`+39 min` to `+14.5 hr` lead time) and scored without goalpost shifting: Gate 2 **`84/99` (`84.9%`)**, Gate 3 **`40/62` (`64.5%`)**, Gate 4 **`37/56` (`66.1%`, `82.1%` pass+partial)**.
- **Zero Dead-Rock Leaks:** Every single dataset across Gates 1–4 passed `audit_dead_rocks` with exact **`0.0000` bits** max leak (`0` violations across 40+ dead-rock and adversarial spoof controls).
- **Verified Open-Source Provenance:** `sybila/biodivine-boolean-models` (`git commit 314b2fed`, all 90 `.bnet` files individually SHA-256 hashed), HuggingFace `EleutherAI/pythia-160m`, `gpt2`, and `Salesforce/wikitext` (`wikitext-2-raw-v1`, `0` train/test overlap, SHA-256 hashed), plus `0` diffs across 40 verified published empirical fields in Gate 2.
- **Total Cloud GPU Cost:** **~\$2.59** total Modal spend across all Gate 4 GPU experiments + Div VI's independent Modal `L4` Red-Team verification (well under the \$5–\$10 budget).

---

## 4. Cross-Substrate Empirical Results

### 4.1 Universal 1-Edit Behavioral Topology Across Eight Substrates (`LAW-3`)
Across raw formal universes (`ECA`, `KBN`, `TM`), 4-bit quantized neural nets (`NEURAL`), pure symbolic `{S, K, I}` combinators (`SK`), continuous 4-species chemical ODEs (`CRN`), and **90 real published biological regulatory networks (`BIO`)**, the scale-free `V5` 20-entry off-diagonal null-calibrated lift matrix $L_{ab} = \log_2((T_{ab}+0.01)/(\pi_b+0.01))$ exhibits strong cross-substrate alignment **even after regressing out each universe's best-fit 1D clipped Gaussian diffusion walk**:

| Substrate Pair (`V5` Scale-Free Off-Diagonal `L_ab`) | Raw 20-Off `r` | Exact Mantel `p` | Beyond-1D Partial `r` (`p`) | `{P1..P4}` Core-12 `r` |
|---|---:|---:|---:|---:|
| **`MASS_ACTION_CRN` vs. `NEURAL`** | **`+0.879`** | **`0.0083`** (`1/120`) | **`+0.821`** (`0.0002`) | **`+0.766`** (`Mantel 0.0417`) |
| **`REAL BIO (90 .bnet)` vs. `MASS_ACTION_CRN`** | **`+0.815`** | — | **`+0.701`** *(core-12, `0.0036`)* | **`+0.807`** |
| **`ECA` vs. `TM`** *(Gate 1)* | **`+0.808`** | **`0.0083`** (`1/120`) | **`+0.608`** (`0.0025`) | — |
| **`KBN` vs. `TM`** *(Gate 1)* | **`+0.804`** | **`0.0167`** | **`+0.723`** (`0.0005`) | — |
| **`NEURAL` vs. `KBN`** *(Gate 2)* | **`+0.792`** | **`0.0083`** | **`+0.702`** (`0.0004`) | — |
| **`SK_COMBINATORS` vs. `NEURAL`** | **`+0.772`** | **`0.0167`** | **`+0.665`** (`0.0010`) | `+0.590` |
| **`NEURAL` vs. `TM`** *(Gate 2)* | **`+0.732`** | **`0.0333`** | **`+0.587`** (`0.0050`) | — |
| **`REAL BIO (90 .bnet)` vs. `NEURAL`** | **`+0.695`** | **`0.0083`** | **`+0.590`** (`0.0038`) | — |
| **`REAL BIO (90 .bnet)` vs. `KBN`** | **`+0.642`** | **`0.0083`** | **`+0.518`** (`0.0068`) | — |
| **`NEURAL` vs. `ECA_V5`** *(excl. `P0` bit-width isolation)* | `+0.415` | `0.0833` | `+0.165` *(n.s.)* | **`+0.876`** (`Mantel 0.0417`) |
| **`BIO_NULL` (Degree- & Bias-Matched Random) vs. `NEURAL`** | `+0.283` | `n.s.` | **`-0.081`** (`0.636`, **FAIL**) | — |

**Two crucial biological discoveries emerge directly from the 90 real `.bnet` networks:**
1. **Canalized Life Rejects Chaos:** **`87 / 90` (`96.7%`)** of real biological regulatory circuits reside in `P0 + P1 + P2`, and **`0 / 90` (`0.0%`)** in `P4_CHAOTIC` (matching `15/15 = 100%` of converged BPTT neural controllers sitting in low-complexity `P2/P0/P1`).
2. **Null Contrast Proves Biological Specificity:** Exact degree- and bias-matched random Boolean networks (`2,160` edges) fail the `P3 ↔ P4` active portal (`-0.754`) and have **zero** significant beyond-1D partial correlations (`-0.081` vs. `NEURAL`), whereas real evolved biological circuits align tightly with quantized neural networks (`+0.590, p = 0.0038`) and chemical ODEs (`+0.701, p = 0.0036`). *(Honest caveats: `SK` vs. `CRN` drops from `+0.637` off-20 to non-significant `+0.314` on core-12, and `P0_TRIVIAL` isolation differs between 8-bit ECA and high-bit universes.)*

---

### 4.2 The Local-Latch Memory Trap From Discrete Universes to Real Open-Weight LLMs (`Theorem G4.1`)

| Substrate | Static `P1` vs. Neutral `P0` / Controls | Norm/Histogram Confound Check | Causal Pullback Rescue | Pre-Hit `>=50%` Memory Erasure |
|---|---|---|---|---|
| **Prime-$L=31$ `ECA`** (`120`/arm) | `P0 93.3%` (`8.0` st) vs. `P1 80.8%` (`12.8` st), **$p = 0.0032 / 0.0001$** | Exact BFS `1.33 vs. 2.44`; Z3 `d=1 vs. 4` | `P1_RESET`: **`90.8%`** ($p = 0.0145$) | **`91.8%`** (`84.3%` at `<=1.5b`) |
| **Unseen Ising `THRESHOLD_NET`** (`64`/arm) | `P0 28.1%` vs. `P1 12.5%`, **$p = 0.0233$** (`3.0b` ID `4.2%`, $p=0.0107$) | **Zero L1 confound**: `27.52 vs. 27.78` ($p=0.699$); low/high strata OR `2.81 / 2.44` | `P1_RESET` `+3.1%` *(n.s.)* | **`75.0%`** (`71.4%` at `<=1.5b`) |
| **Heterogeneous `KBN`** (`64`/arm) | Shallow `P1` null (`53.1% vs 48.4%`); **`3.0b` Lock: `12.5% vs 48.4%`**, **$p = 0.0015$** | Unlocked sibling bypass at shallow depth | `P1_RESET` `-14.1%` *(hurts)* | **`82.4%`** (`82.4%` at `<=1.5b`) |
| **Global-Head `TM`** (`64`/arm) | **Bypass confirmed**: `3.0b` ID `50.0% vs 48.4%` (null) | `min 1-edit C_mem = 0.000b` (1-edit tape wipe) | `P1_RESET` `+10.9%` *(n.s.)* | **`83.3%`** (`83.3%` at `<=1.5b`) |
| **90 Real Bio `.bnet` & 464 `CRN`** | Shallow natural `P1` (`0.5–1.2b`): **no raw hit-rate penalty** *(logged in `DEAD_ENDS`)* | Real bio avoids `3.0b` lock-in (`max = 1.125b`) | `n.s.` | **Bio `93.3%`** (`vs 50.1%` drift, **$p = 0.00051$**); **CRN `90.9%`** |
| **BPTT RNNs (`G3_B1`, `N=12` converged)** | `INIT_P0 31.7 ep` vs. **`INIT_P1 166.7 ep`** (**`5.3×`**, `12/12`, **$p = 0.00024$**) | **Exact norm-matched `32.5 ep` (`+0.6%`) & shuffled `36.7 ep` (`+3.7%`)** — **`96–99%` pure topology!** | **AdamW `-70.0 ep`** (`vs -1.7/+3.3 ep` on controls, **$p = 0.0038$**) | **`92.6%`** (`25/27`, `100%` of `INIT_P1`) |
| **Real Open-Weight `gpt2` (124M, `A100`+`L4`, `3` LRs, `N=11`)** | `MEMORIZED_P1` loses to `BASE` (`5/5 p=0.031`), **`NORM_MATCHED_RAND`** (`fAUC -0.087`, **`11/11`**, **$p_{2s} = 0.00098$**), **`PERM_DELTA_P1`** (`5/5 p=0.031`) | Layer-wise `||Delta||_F` & `||W||_F` matched to **`2.5e-8`**; `11/11` across `lr ∈ {5e-5, 1e-4, 2e-4}` & `A100`/`L4` | **Selective S&P interaction `+0.082` fAUC (`11/11`, $p_{2s} = 0.00098$**; `0.000` effect on `RAND_SNP`); direct WD & unswitched LoRA **FAIL** | **`100.0%`** (`15/15` dropped `1.000 → 0.000`) |
| **Real `EleutherAI/pythia-160m` (`N=5`)** | Directional (`0/5` vs `3/5` RAND, `final -0.247, p_lt=0.0625`); **pooled `N=10` LLM**: `fAUC -0.075` (**$p = 0.0107$**), `st80 +14` (**$p = 0.0156$**) | Exact Frobenius match `2.5e-8` | Underpowered on Pythia alone at `lr=1e-4` | **`100%`** (`0.995 → 0.005`) |

---

### 4.3 Orthogonal Hidden Channels & The Fault-Tolerance Sign Flip (`LAW-2`, `G4-4`, `G4-RT2`)
- **Real 2D 16-Channel Mordvintsev Growing NCA (`40×40` Gecko, `N = 5`):** Removing the `12` hidden channels (`dim_Z = 0`) collapses unseen permanent `10×10` hole regeneration from **`23.69 dB` PSNR / `0.922` IoU** to **`9.93 dB` / `0.419` IoU** (`-13.75 dB`, `p = 0.03125`), and drops conditional Ashby active homeostasis **`C_step_cond`** from **`1.882 ± 0.326` bits** (`99.7%` visible MSE rejection, **zero supervision on `Z`**) to exact **`0.000` bits** (`p = 0.03125`). *(Red-Team caveat: untrained random 16-ch NCAs still leak raw passive `I(D; Z | Y) = 1.413b`, proving that ONLY jointly gated `C_step_cond = min(C_step_rej, I(D; Z | Y))` (`1.882b` trained vs. `0.358b` random vs. `0.000b` 4-ch) certifies active homeostasis.)*
- **Real PyTorch Transformers (`LOOPED_WIDE` `307K` 4-bit vs. `UNSHARED_6LAYER` `1.80M` 4-bit, `5.86×` param ratio):**
  - Narrow residual width (`d_model=16`) collapses to `0.000` whole-seq accuracy under 4-bit PTQ vs. `0.9992` for `LOOPED_WIDE` (`d_model=96`, confirming `LAW-2`).
  - **Live Red-Team Crossover Proof (`G4-RT2`):**
    - **Bounded 4-bit flips (`mu in [1e-6..2e-3]` + fixed `k = [1, 10, 100]`):** `LOOPED_WIDE` loses **`0 / 8`** and **`0 / 3`** because depth weight-tying coherently amplifies residual drift **`4.26×`** across 6 steps vs. **`1.77×`** for unshared layers.
    - **Lethal IEEE-754 float32 bit-flips (`mu in [1e-8..1e-5]`):** `LOOPED_WIDE` wins **`7 / 7` (`100%`)** — at `mu = 1e-6`: **`0.7198` vs. `0.1872` (`3.85×`)**, empirical hazard ratio **`5.10×`** matching exact parameter ratio **`5.86×`**!
    - **Lethal finite `±100` weight spikes:** `LOOPED_WIDE` wins **`3 / 3` (`100%`)** — up to **`12.6×`** higher survival (`0.3737` vs. `0.0296`)!

---

### 4.4 Real-Data Bell Test (`0/5` Violations) & Direct `gpt2` WikiText-2 Collapse (`G4-5`)
- Across all 5 Gate 2 real-data anchors (Durant 2017 / Oviedo 2010 Planaria `R²=0.9977` percolation; Alon 1999 / Yi 2000 / Lazova 2011 *E. coli* `9/9` PASS; Gardner / Elowitz 2000 Toggle vs. Repressilator `163.7 ± 37.4 min`; Keim / Paulsen 2013–14 2D sheared hard disks `D4_lz: 0 → 0.96`; Mordvintsev 2020 / Shumailov 2024), **zero empirical violations** occurred (`42/47 = 89.4%` strict blind PASS).
- Direct Modal `L4` replication (`G4-5`, real HuggingFace `Salesforce/wikitext` `wikitext-2-raw-v1`, `0` train/test overlap, `N = 3` seeds):
  - **`ANCHOR_0PCT`:** Strictly monotonic WikiText-2 test perplexity **`36.20 → 50.54 → 68.74 → 81.64 → 93.89 → 100.52`** (`2.776×`, unique tokens `6,647 → 3,204`, Eigen `R²_log = 0.904`, `R²_linear = 0.934`).
  - **`ANCHOR_10PCT` / `ANCHOR_25PCT`:** Stabilize at **`56.86`** (`67.88%` PPL drift reduction, `p = 0.00020`) and **`45.41`** (`85.69%` reduction, `p = 0.00027`). *(Honest caveats: per-generation CE-bit drift decelerates sub-exponentially, and `seed=101` `ANCHOR_25PCT` exhibited localized free-generation boilerplate repetition loops despite stable test PPL.)*

---

## 5. Transparent Negative Results: All 18 Killed Claims (`DEAD_ENDS.jsonl`)

Every falsified claim was logged immutably to [DEAD_ENDS.jsonl](file:///Users/rahim/Downloads/control-leverage-probe/cartography/oracle/DEAD_ENDS.jsonl):
- **Gate 1 (`5`):** (1) Continuous depth–agency critical scaling (`Target 3 KILL`, `0/6` estimators); (2) universal $|Z|_{\min}=3$ dual-schedule tax (Z3 `WITNESS_SAT` at $|Z|=2, m=2$); (3) truth-table-only `LAW-2` homogeneity without wiring symmetry; (4) unconditional `I(D; Z)` Ashby gating; (5) fixed-threshold universal non-1D partial $r$.
- **Gate 2 (`4`):** (6) Unconditional tiled-vs-unshared Eigen dominance on local mean-window metrics; (7) full 5×5 `NEURAL–ECA` non-1D partial $r$; (8) "all `P3/P4` BPTT excursions pass via `P2`"; (9) easy `dim_Z=0` unshared spatial coexistence in `N2_C`.
- **Gate 3 (`5`):** (10) Universal shallow natural `P0 > P1` & linear within-`P1` depth slope (`H1`/`H3`); (11) universal discrete `P1_RESET` rescue; (12) universal `<= 0.85` grokking norm-overshoot dip (`ReLU` groks without dip); (13) spontaneous orthogonal per-neuron `I(D; Z_j | Y)` surgical double dissociation (`G3_C` beaten by dumb zero-label `||W_out||`, `||W_in||`, `std(Z_j)`); (14) literal `P0_TRIVIAL` detour & total-step neutral-drift excess.
- **Gate 4 (`4`):** (15) Shallow biological & shallow CRN raw `P0 > P1` hit-rate penalty; (16) unswitched active-adapter `LoRA` joint `P1+P2` bypass on a frozen shared head; (17) direct anchored weight-decay rescue on `pythia-160m`/`gpt2`; (18) bounded 4-bit `LOOPED > UNSHARED` dominance in deep weight-tied Transformers (`0/8` across `[1e-6..2e-3]`).

---

## 6. Conclusion & Implications

1. **Platonic Space Settled Operationalistically:** No system violated local information theory (`0/5`), yet pattern space is far richer than 0D simplicity bias—eight unrelated mathematical, biological, and neural substrates obey the **same non-1D 1-edit behavioral topology**, **same hidden-channel toll booths**, and **same local-latch memory barriers**.
2. **AI Plasticity Loss & Continual Learning:** The `11/11` `gpt2` (124M) reproduction against `2.5e-8`-exact layer-wise norm-matched controls—and `11/11` selective Shrink-and-Perturb interaction (`+0.082` vs. `0.000` on random offsets)—directly establishes that **structured static memorization creates a topological plasticity barrier independent of weight norm**, explaining geometrically why Shrink-and-Perturb rescues continual learning while naive unswitched LoRA on a shared head fails.
3. **Fault-Tolerant Architecture Design:** Weight-sharing vs. unshared depth is not a one-size-fits-all choice—**bounded quantization noise** favors unshared incoherent averaging ($O(\sqrt{T})$), whereas **lethal single-parameter hardware/genetic faults** exponentially favor weight-shared compressed rules ($O(\mu K)$, `3.85×–12.6×` gain).
4. **Evolutionary Biology:** Real evolved gene networks avoid chaos (`0.0%`), avoid deep full-port local-latch lock-in (`max 1.125b`), yet still sit on the exact universal beyond-1D adjacency manifold shared with chemistry and neural weights—motivating a direct wet-lab test in living *E. coli* ([wetlab_preregistered_protocol.md](file:///Users/rahim/Downloads/control-leverage-probe/cartography/reports/wetlab_preregistered_protocol.md)).
