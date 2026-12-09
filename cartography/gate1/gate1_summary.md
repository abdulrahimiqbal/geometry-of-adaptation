# Project Cartography — Gate 1 Enumeration & Quantitative Audit

- **Seed**: `20261202` | **Null permutations**: `10000` | **Runtime**: `64.36s` on `8` workers
- **Universes evaluated**: ECA (`256` exhaustive, `2,048` 1-bit edges), KBN (`256` base, `2816` unique evaluated, `2,048` 1-bit TT edges + `512` 1-wire edges), TM (`256` base, `2302` unique evaluated, `2,048` 1-field edges)

## 1. Dead-Rock 0.000-Bit & Identity Control Sanity Audit

| Universe | Control Rule | Expected | `C_mem` | `C_step` | `C_equi` | Phase | Status |
|---|---|---|---:|---:|---:|---|---|
| ECA | Rule 0 (all-0) (id `0`) | 0.000 / 0.000 / 0.000 | 0.000 | 0.000 | 0.000 | `P0_TRIVIAL` | **PASS** |
| ECA | Rule 255 (all-1) (id `255`) | 0.000 / 0.000 / 0.000 | 0.000 | 0.000 | 0.000 | `P0_TRIVIAL` | **PASS** |
| ECA | Rule 204 (identity) (id `204`) | 3.000 / 0.000 / 0.000 | 3.000 | 0.000 | 0.000 | `P1_FIXED_MEM` | **PASS** |
| KBN | All-0 constant (id `0`) | 0.000 / 0.000 / 0.000 | 0.000 | 0.000 | 0.000 | `P0_TRIVIAL` | **PASS** |
| KBN | All-1 constant (id `1`) | 0.000 / 0.000 / 0.000 | 0.000 | 0.000 | 0.000 | `P0_TRIVIAL` | **PASS** |
| KBN | Identity copy (id `2`) | 3.000 / 0.000 / 0.000 | 3.000 | 0.000 | 0.000 | `P1_FIXED_MEM` | **PASS** |
| TM | Write-0 right (id `0`) | 0.000 / 0.000 / 0.000 | 0.000 | 0.000 | 0.000 | `P0_TRIVIAL` | **PASS** |
| TM | Write-1 right (id `1`) | 0.000 / 0.000 / 0.000 | 0.000 | 0.000 | 0.000 | `P0_TRIVIAL` | **PASS** |
| TM | Identity no-write (id `2`) | 3.000 / 0.000 / 0.000 | 3.000 | 0.000 | 0.000 | `P1_FIXED_MEM` | **PASS** |

## 2. Objective 5-Phase Dynamical Classification (256 Base Systems Each)

| Universe | `P0_TRIVIAL` | `P1_FIXED_MEM` | `P2_PERIODIC` | `P3_COMPLEX` | `P4_CHAOTIC` |
|---|---:|---:|---:|---:|---:|
| ECA | 30 | 43 | 138 | 16 | 29 |
| KBN | 43 | 25 | 154 | 30 | 4 |
| TM | 62 | 69 | 84 | 21 | 20 |

## 3. Target 1: Universal 1-Edit Behavioral Adjacency

| Pair | Full 5x5 $r$ ($p_{\text{perm}}$) | Full 5x5 $\rho$ ($p_{\text{perm}}$) | **Off-Diag 20 $r$ ($p_{\text{perm}}$)** | **Off-Diag 20 $\rho$ ($p_{\text{perm}}$)** | Exact Mantel Off-Diag $p_r$ / $p_\rho$ |
|---|---|---|---|---|---|
| `ECA_vs_KBN` | +0.815 (0.0001) | +0.802 (0.0001) | **+0.662** (0.0008) | **+0.627** (0.0022) | 0.0333 / 0.0333 |
| `ECA_vs_TM` | +0.863 (0.0001) | +0.899 (0.0001) | **+0.808** (0.0001) | **+0.830** (0.0001) | 0.0083 / 0.0083 |
| `KBN_vs_TM` | +0.922 (0.0001) | +0.866 (0.0001) | **+0.804** (0.0001) | **+0.746** (0.0005) | 0.0167 / 0.0333 |
| `KBN_vs_KBN_1WIRE` | +0.905 (0.0001) | +0.743 (0.0001) | **+0.779** (0.0014) | **+0.503** (0.0142) | 0.0250 / 0.0167 |

- **Universally suppressed off-diagonal transitions** ($L_{ab} < -0.5$ in ALL 3 core formalisms): **9** (null expected: 6.08, $p = 0.0098$)
  - `P0_TRIVIAL -> P2_PERIODIC`: ECA=-0.64, KBN=-1.79, TM=-1.39
  - `P1_FIXED_MEM -> P2_PERIODIC`: ECA=-0.84, KBN=-1.97, TM=-1.47
  - `P1_FIXED_MEM -> P3_COMPLEX`: ECA=-1.75, KBN=-2.12, TM=-2.13
  - `P1_FIXED_MEM -> P4_CHAOTIC`: ECA=-1.13, KBN=-1.27, TM=-2.09
  - `P2_PERIODIC -> P0_TRIVIAL`: ECA=-0.59, KBN=-1.44, TM=-1.47
  - `P2_PERIODIC -> P1_FIXED_MEM`: ECA=-0.80, KBN=-1.33, TM=-1.42
  - `P3_COMPLEX -> P0_TRIVIAL`: ECA=-0.53, KBN=-2.08, TM=-1.54
  - `P3_COMPLEX -> P1_FIXED_MEM`: ECA=-2.11, KBN=-1.28, TM=-2.03
  - `P4_CHAOTIC -> P1_FIXED_MEM`: ECA=-1.17, KBN=-1.60, TM=-1.86
- **Universally enriched off-diagonal transitions** ($L_{ab} > +0.5$ in ALL 3 core formalisms): **2** (null expected: 0.02, $p = 0.0002$)
  - `P3_COMPLEX -> P4_CHAOTIC`: ECA=+0.94, KBN=+1.59, TM=+1.00
  - `P4_CHAOTIC -> P3_COMPLEX`: ECA=+0.90, KBN=+2.04, TM=+0.70
- **Universally enriched diagonal self-loops** ($L_{aa} > +0.5$ in ALL 3 core formalisms): **4 / 5**

## 4. Target 2: Behavioral Entanglement & Exclusion Voids (256 Base Systems Each)

| Universe | Pair | Spearman $\rho$ ($p$) | Debiased MI (bits) | Joint $\ge 0.5$ obs / null ($p_{\text{excl}}$) | Joint $\ge 1.0$ obs / null ($p_{\text{excl}}$) | Pareto $\max(X+Y)$ obs / null ($p_{\text{excl}}$) |
|---|---|---|---:|---|---|---|
| ECA | `C_step_vs_C_mem` | -0.377 (0.0001) | 0.074 | 2 / 11.15 (0.0003) | 0 / 0.47 (0.6030) | 3.000 / 3.411 (0.0581) |
| ECA | `C_step_vs_C_equi` | +0.640 (0.0001) | 0.013 | 1 / 0.20 (1.0000) | 0 / 0.00 (1.0000) | 1.503 / 1.230 (1.0000) |
| ECA | `C_mem_vs_C_equi` | -0.446 (0.0001) | 0.000 | 0 / 0.21 (0.7864) | 0 / 0.00 (1.0000) | 3.000 / 3.110 (0.3637) |
| KBN | `C_step_vs_C_mem` | +0.185 (0.0027) | 0.000 | 7 / 7.92 (0.4427) | 1 / 0.72 (0.8464) | 3.000 / 3.240 (0.3877) |
| KBN | `C_step_vs_C_equi` | +0.161 (0.0088) | 0.040 | 23 / 12.50 (1.0000) | 2 / 0.32 (0.9982) | 2.679 / 2.315 (0.8728) |
| KBN | `C_mem_vs_C_equi` | +0.148 (0.0176) | 0.085 | 24 / 12.48 (1.0000) | 4 / 0.90 (0.9994) | 3.937 / 3.366 (0.9457) |
| TM | `C_step_vs_C_mem` | -0.128 (0.0422) | 0.000 | 0 / 3.83 (0.0073) | 0 / 0.61 (0.4845) | 3.000 / 3.647 (0.0001) |
| TM | `C_step_vs_C_equi` | +0.069 (0.2742) | 0.000 | 0 / 0.00 (1.0000) | 0 / 0.00 (1.0000) | 1.246 / 1.136 (0.9878) |
| TM | `C_mem_vs_C_equi` | -0.106 (0.0930) | 0.000 | 0 / 0.00 (1.0000) | 0 / 0.00 (1.0000) | 3.000 / 3.050 (0.2970) |

## 5. Target 3: Logical Depth vs. Agency Critical Law (4 Independent Estimators)

| Estimator | Universe | Range `[min, max]` | Peak Fixed Bin (`n>=3`) | Centroid $d^*$ | Top-10% $d$ | Fixed `[0.2,0.8)` vs Tails $\Delta$ ($p$) | Fixed Strict Inverted-U $U$ ($p$) | Quantile Q2-Q4 Strict $U$ ($p$) |
|---|---|---|---|---:|---:|---|---|---|
| `D1_transient` | ECA | `[0.00, 1.00]` | `[0.8,1.0)` (n=41, ag=0.363) | 0.228 | 0.286 | -0.223 (0.9999) | -0.238 (0.9971) | -0.261 (1.0000) |
| `D1_transient` | KBN | `[0.00, 0.13]` | `[0.0,0.2)` (n=256, ag=0.583) | 0.045 | 0.044 | +0.000 (N/A) | N/A (empty tail) | +0.127 (0.0067) |
| `D1_transient` | TM | `[0.00, 1.00]` | `[0.8,1.0)` (n=107, ag=0.183) | 0.903 | 0.943 | -0.099 (1.0000) | -0.163 (1.0000) | -0.123 (0.9997) |
| `D2_derrida` | ECA | `[0.00, 0.97]` | `[0.0,0.2)` (n=191, ag=0.372) | 0.136 | 0.088 | -0.107 (0.9722) | -0.135 (0.9120) | +0.293 (0.0001) |
| `D2_derrida` | KBN | `[0.00, 0.61]` | `[0.2,0.4)` (n=88, ag=0.730) | 0.196 | 0.207 | +0.202 (0.0007) | N/A (empty tail) | +0.017 (0.2082) |
| `D2_derrida` | TM | `[0.00, 1.00]` | `[0.6,0.8)` (n=13, ag=0.163) | 0.246 | 0.249 | +0.070 (0.0040) | +0.053 (0.0132) | -0.018 (0.5575) |
| `D3_excess_mi` | ECA | `[0.00, 0.94]` | `[0.0,0.2)` (n=165, ag=0.427) | 0.086 | 0.021 | -0.267 (1.0000) | -0.281 (0.9611) | -0.032 (0.5339) |
| `D3_excess_mi` | KBN | `[0.00, 0.93]` | `[0.8,1.0)` (n=4, ag=0.679) | 0.293 | 0.296 | +0.037 (0.2817) | -0.081 (0.5993) | -0.068 (0.6683) |
| `D3_excess_mi` | TM | `[0.00, 0.94]` | `[0.2,0.4)` (n=57, ag=0.171) | 0.342 | 0.348 | +0.091 (0.0001) | +0.082 (0.0002) | +0.093 (0.0001) |
| `D4_lz_ratio` | ECA | `[0.03, 1.00]` | `[0.2,0.4)` (n=72, ag=0.513) | 0.240 | 0.211 | +0.158 (0.0002) | +0.129 (0.0009) | +0.313 (0.0001) |
| `D4_lz_ratio` | KBN | `[0.04, 0.14]` | `[0.0,0.2)` (n=256, ag=0.583) | 0.088 | 0.090 | +0.000 (N/A) | N/A (empty tail) | +0.041 (0.1250) |
| `D4_lz_ratio` | TM | `[0.03, 0.37]` | `[0.2,0.4)` (n=38, ag=0.178) | 0.175 | 0.187 | +0.106 (0.0019) | N/A (empty tail) | -0.086 (0.9919) |

## 6. Supplemental High-N Validation & Mechanistic Diagnostics

### A. Target 1 — Universal 1-Edit Adjacency Topology (PASS)
- All 3 cross-formalism pairs show highly significant **off-diagonal-only (20-entry)** lift alignment ($r \in [+0.662, +0.808]$, $\rho \in [+0.627, +0.830]$, $p_{\text{perm}} \le 0.0022$; exact 120-permutation Mantel $p \in [0.0083, 0.0333]$; `ECA vs TM` achieves the #1 best phase alignment out of all $5! = 120$ permutations, $p = 0.0083$).
- **Mutation-operator invariance**: KBN 1-bit truth-table edits vs KBN 1-wire topological rewiring edits correlate strongly on both full 5x5 ($r = +0.905, p = 0.0001$) and off-diagonal 20 entries ($r = +0.779, p = 0.0014$; exact Mantel $p_r = 0.0250, p_\rho = 0.0167$).
- **Universal topological law**: Exactly **2** off-diagonal portals are universally enriched ($L_{ab} > +0.5$ in all 3 formalisms, vs 0.02 null expected, $p = 0.0002$): the symmetric complex-chaos boundary `P3_COMPLEX <-> P4_CHAOTIC`. Conversely, **9** off-diagonal transitions are universally suppressed ($L_{ab} < -0.5$, vs 6.08 null expected, $p = 0.0098$), forming a universal frozen-to-active chasm separating `{P0_TRIVIAL, P1_FIXED_MEM}` from `{P2_PERIODIC, P3_COMPLEX, P4_CHAOTIC}`.

### B. Target 2 — Capacity Ceiling vs. Homogeneous Interior Exclusion (NUANCED / PARTIAL)
- **Universal 3.00-bit same-observable Pareto ceiling**: Across all 5,374 evaluated systems (256 ECA, 2,816 KBN, 2,302 TM), `max(C_step + C_mem)` on the same 3-bit observable $Y$ never exceeds `3.027` bits (ECA: `3.000` vs `3.411` null, $p = 0.0581$; TM base: `3.000` vs `3.647`, $p = 0.0001$; TM all $n=2,302$: `3.027` vs `4.144`, $p = 0.0005$; KBN all $n=2,816$: `3.000` vs `3.726`, $p = 0.0010$).
- **Disjoint-observable negative control**: On disjoint 3-bit observables `(C_mem(Y), C_equi(Y_dst))`, KBN easily breaks 3.00 bits (`3.937` base, `4.079` all, $p_{\text{excl}} \ge 0.75$), confirming the 3.00-bit ceiling is specifically a **same-observable bit-budget conservation law**.
- **Homogeneous vs. heterogeneous interior split (HONEST NEGATIVE ON KBN INTERIOR VOID)**:
  - Homogeneous substrates (ECA, TM) exhibit strong **interior exclusion** (`C_step >= 0.5 & C_mem >= 0.5`: ECA `2 vs 11.15` null, $p = 0.0003$; TM base `0 vs 3.83`, $p = 0.0073$; TM all `5 vs 34.28`, $p = 0.0005$; TM all `>= 1.0`: `0 vs 5.10`, $p = 0.0030$) and negative Spearman correlation ($\rho = -0.377$ ECA, $-0.128$ TM).
  - Heterogeneous per-node KBN shows **NO interior void** (`7 vs 7.92` at `>=0.5`, $p=0.443$; `1 vs 0.72` at `>=1.0`, $p=0.846$; positive $\rho = +0.185, p = 0.0027$) because heterogeneous nodes `[0, 1, 2]` can partition the 3-bit budget spatially (e.g., KBN `id=202`: `C_step=1.000, C_mem=1.000, sum=2.000 <= 3.000`).

### C. Target 3 — Logical Depth vs. Agency Critical Law (HONEST NEGATIVE ON CROSS-ESTIMATOR COLLAPSE)
- **Cross-estimator & cross-formalism collapse FAILS on raw continuous depth estimators (`D1..D4`)**:
  - `D1_transient` centroids diverge wildly (`ECA=0.228, KBN=0.045, TM=0.903`; range `0.858`; 0/3 pass fixed strict inverted-U) due to state-space/head-dynamics scaling ($2^8=256$ KBN caps transients $\le 0.13$; non-halting TM stretches transients to $1.00$).
  - `D4_lz_ratio` is similarly scale-compressed in KBN (`[0.04, 0.14]`, finite $2^8$ cycle saturation) and TM (`[0.03, 0.37]`, single-head sequential bandwidth); strict fixed inverted-U passes only in ECA (`U=+0.129, p=0.0009`).
  - `D3_excess_mi` passes strict inverted-U only in TM (`U=+0.082, p=0.0002`), failing in ECA (`p=0.961`) and KBN (`p=0.599`).
  - `D2_derrida` shows the tightest cross-formalism centroid band (`ECA=0.136, KBN=0.196, TM=0.246`, range `0.110`), peaking in the **low-to-moderate `P2_PERIODIC` regime** rather than edge-of-chaos `0.5`, and passing strict fixed inverted-U only in TM (`p=0.0132`; ECA passes quantile strict inverted-U `p=0.0001`).
- **Phase-level agency peak**: Across ALL 3 formalisms, raw unencoded `C_agency = C_step + C_equi` peaks in **`P2_PERIODIC`** (`ECA=0.522, KBN=0.658, TM=0.181`), NOT `P3_COMPLEX` (`ECA=0.199, KBN=0.609, TM=0.080`). Without engineered encoding/decoding, raw glider/complex dynamics scramble unencoded bit perturbations.
- **Identified physical confounds for Gate 2 follow-up**:
  1. **KBN direct-wire obstacle bypass**: In $N=8$ random graphs, all 43 `P0_TRIVIAL` KBNs have at least one direct 1-hop wire from `P_src=[0,1,2]` to `Y_dst=[5,6,7]`, yielding mean `C_equi=0.399` (max `1.043`) on passive acyclic feed-forward circuits even while `C_step=0.000` and `C_mem=0.000`. Isolating `C_step` alone recovers a clean phase inverted-U in KBN (`P0=0.000, P1=0.138, P2=0.309, P3=0.288, P4=0.196`).
  2. **Power-of-2 ring resonance (`L=32`)**: Additive ECA Rule 90 collapses to all-0 in $\le 16$ steps on $L=2^5=32$ (`P0_TRIVIAL`), and periodic shifts/additive rules echo at $t=64=2L$ (eliminated in `C_mem` by our late-window minimum readout). Prime ring lengths (e.g., $L=31$) should be tested in Gate 2.


