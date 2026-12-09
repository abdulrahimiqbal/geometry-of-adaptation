# Project Cartography — Division III Gate 2 Real-Data Empirical Bench Report

- **Script**: [anchor_bench_gate2.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate2/anchor_bench_gate2.py)
- **Machine-Readable Results**: [anchor_bench_results.json](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate2/anchor_bench_results.json)
- **Verified Empirical Manifest**: [verified_anchor_manifest.json](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate2/verified_anchor_manifest.json)
- **Runtime**: `32.58s` | **Python**: `3.14.5` | **Master Seed**: `20261202` | **NaNs**: `0`
- **Epistemic Hygiene**: Strictly blinded (`0` reads of predictions/keymap/blind packet). Every published empirical number below is verbatim from `verified_anchor_manifest.json` and strictly separated from calibrated mechanistic twin outputs.

---

## 0. Mandatory Dead-Rock 0.000-Bit Control Audit (`5 / 5 PASS`)

All 5 anchor mechanistic twins reuse `info_metrics.py` and Div VI's upgraded conditional Ashby gating `C_step_cond = min(C_step_rej, I_adj(D; Z | Y_dist))` with balanced uniform backgrounds:

| Anchor | Dead-Rock Control Mechanism | `C_mem` | `I_adj(D; Z \| Y)` | **`C_step_cond`** | `C_equi` | Status |
|---|---|---:|---:|---:|---:|:---:|
| `ANCHOR_1` | Uncoupled zero-conductance frozen 12x12 tissue (Z=0, Y=0 constant) | `0.000` | `0.000` | **`0.000`** | `0.000` | **PASS** |
| `ANCHOR_2` | Frozen kinase/methylation circuit (da/dt=0, dm/dt=0, constant output) | `0.000` | `0.000` | **`0.000`** | `0.000` | **PASS** |
| `ANCHOR_3` | Zero-promoter knocked-out gene circuit (alpha=0, constant p=0) | `0.000` | `0.000` | **`0.000`** | `0.000` | **PASS** |
| `ANCHOR_4` | Frozen rigid non-reorganizing 80-disk lattice (eps=0, zero collision kicks) | `0.000` | `0.000` | **`0.000`** | `0.000` | **PASS** |
| `ANCHOR_5` | Part A zero-weight frozen 11x11 NCA lattice (Y=0, Z=0) + Part B constant uninformative model | `0.000` | `0.000` | **`0.000`** | `0.000` | **PASS** |

---

## 1. `ANCHOR_1` — Planarian Bioelectric Gap-Junction Regeneration
- **Citations**: Durant et al. (2017), *Biophysical Journal* 112(10):2231–2243; Oviedo et al. (2010), *Developmental Biology* 339(1):188–199.
- **Verified Published Empirical Data (`verified_anchor_manifest.json` verbatim)**:
  - `127.0 uM` 1-octanol for `72.0 h` $\to$ **`25.0%` 2H**, **`72.0%` cryptic 1H**, **`3.0%` other anomalies**.
  - Plain-water recut persistence: Both 2H worms and morphologically normal cryptic 1H worms retain persistent altered regenerative propensity across subsequent plain-water amputations without genetic mutation (cryptic 1H continues stochastically yielding 2H; 2H yields 2H).
- **Calibrated Mechanistic Twin Outputs (`12x12` 2D radius-1 bioelectric lattice, `N=300` worms/arm)**:
  - **(a) Transient Octanol & Recut Persistence (`LAW-1` State Tax)**: Modeled 72h octanol outcomes = **`26.67%` 2H / `70.67%` cryptic 1H / `2.67%` other**. Under plain-water trunk recutting (zero drug):
    - With hidden bioelectric memory (`dim_Z > 0`): WT-1H recut yields `0.0%` 2H, cryptic-1H persistently yields `19.34%` 2H (Recut 1) and `23.58%` 2H (Recut 2), and 2H yields `57.5%` 2H $\implies$ differential recut MI **`I_adj(Treat; Y_recut | Y_pre=1H) = 0.1029 bits`**.
    - Memoryless control (`dim_Z = 0`): cryptic-1H recut collapses to `0.47%` 2H, differential recut MI = **`0.0000 bits` EXACT** (verifying `LAW-1` dual-schedule hidden-state tax!).
  - **(b) 2D Gap-Junction Percolation Law (Theorem 2, $f_c = 0.4073$)**: Active excitable digital relay hugs $P_{\text{span}}(f, 2\text{D}) H(S)$ across $f \in [0.0, 0.8]$ with **`R^2 = 0.9977`**, **`MAE = 0.0125` bits**, undergoing a sharp phase transition **`P1_FIXED_MEM -> P0_TRIVIAL`** across $f_c \approx 0.4073$, while passive leaky diffusion collapses well before $f_c$. Permanent `4x4` hole `C_equi = 1.0000` bits.
  - **(c) `LAW-1` 1-Bit Macro Polarity Simplex (`m = 1.0` bit)**: Across all bioelectric clamp weights $w \in [0, 1]$, `max(C_mem + C_step_cond) = 1.0000 <= 1.000` bits (`w=0`: `C_mem=1.000, C_step_cond=0.000`; `w=1`: `C_mem=0.000, C_step_cond=1.000`).
  - **(d) Bell Test Check**: **`NO_VIOLATION`** — bioelectric memory resides locally in spatially extended membrane-voltage field `Z`, and gap-junction blockade obeys local 2D percolation.

## 2. `ANCHOR_2` — *E. coli* Chemotaxis Integral Homeostasis & FCD
- **Citations**: Alon et al. (1999), *Nature* 397:168–171; Yi et al. (2000), *PNAS* 97:4649–4653; Lazova et al. (2011), *PNAS* 108:13870–13875.
- **Verified Published Empirical Data (`verified_anchor_manifest.json` verbatim)**:
  - WT adaptation precision **`0.98 ± 0.05`** to `1.0 mM` L-aspartate.
  - CheR expression varied `0.4x–6.0x` (`100x` plasmid induction range): adaptation time drops from **`23.0 ± 2.0 min` to `~1.0 min`** (`>20x`), steady-state tumbling varies **`~3.0x`**, while precision stays invariant (`~1.0`).
  - MeAsp FCD tested `[0.005, 10.3] mM`: no-FCD `< 0.018 mM`; **`FCD_1 = [0.018, 0.23] mM`**; **`FCD_2 = [0.82, 10.3] mM`**.
- **Calibrated Mechanistic Twin Outputs (Exact Barkai–Leibler / Yi–Doyle Integral ODE + Two-Band MWC)**:
  - **(a) `LAW-1` 3-Bit Activity Simplex (`m = 3.0` bits)**: Intact zero-leak WT sits cleanly at the pure active-homeostasis corner: **`C_step_cond = 3.0000b`** (`C_step_rej = 3.0000b`, **`I_adj(D; Z | Y_dist) = 3.0000b`**), **`C_mem = 0.0000b`**, `sum = 3.0000 <= 3.000b` (physiological tiny-leak: `P = 0.9738`, `C_step_cond = 2.9760b`, `C_mem = 0.0000b`).
  - **(b) 1-Edit Structural Knockout (`ΔCheB`/`ΔCheR`)**: Severing the zero-leak integrator triggers a sharp cliff collapse: **`C_step_cond: 3.0000b -> 0.0000b`** (`Δ = -3.0000b`), `I_adj(D; Z | Y_dist): 3.0000b -> 0.0000b`, adaptation precision **`P: 1.0000 -> 0.0000`** (leaky proportional edit drops `P` to `0.0012`, `C_step_cond = 0.0718b`).
  - **(c) CheR Sweep (`[0.4x, 6.0x]` & `[0.1x, 10.0x]`)**: Precision remains strictly invariant across all 2 decades (`P in [0.9927, 0.9999]`, `min C_step_cond = 2.6294b`), while steady-state activity varies **`4.5x`** across `[0.4x, 6.0x]` and relaxation time scales inversely $\tau \propto 1/k_{\text{CheR}}$ (**`13.18x`** across `[0.4x, 6.0x]`, **`87.84x`** across 2 decades).
  - **(d) Lazova 2011 MeAsp FCD Regimes**: `2x` fold-change peak CV collapses tightly in **`FCD_1` (`CV = 0.0447`, RMSE `0.0038`)** and **`FCD_2` (`CV = 0.0383`, RMSE `0.0035`)** vs sharp breakdown below `0.018 mM` (**`CV = 0.3572`**).

## 3. `ANCHOR_3` — Synthetic Genetic Toggle Switch vs. Repressilator
- **Citations**: Gardner et al. (2000), *Nature* 403:339–342; Elowitz & Leibler (2000), *Nature* 403:335–338.
- **Verified Published Empirical Data (`verified_anchor_manifest.json` verbatim)**:
  - Toggle switch (`pTAK117`/`pIKE`, 2-repressor even ring): bistable memory, robust hysteresis, quasi-discontinuous bifurcation (`2.0 mM` IPTG induction).
  - Repressilator (`LacI-TetR-cI`, 3-repressor odd ring): sustained periodic single-cell oscillations of period **`160.0 ± 40.0 min`** in **`>= 40.0%`** of cells.
- **Calibrated Mechanistic Twin Outputs (Unified 2-Stage mRNA+Protein Hill-Repression Rings, $n=3.0$)**:
  - **Empirical Calibration**: `N=2` Toggle displays robust bistable hysteresis (0 mM gap = `35.074`, fully switched by `2.0 mM` IPTG = `True`); stochastic `N=3` Repressilator oscillates in **`100.0%`** of cells with period **`163.67 ± 37.44 min`**.
  - **(a) Dynamical Phase Classification**: `N=2` Toggle = **`P1_FIXED_MEM`** (`activity=0.0, H_ic=0.3266`); `N=3` Repressilator = **`P2_PERIODIC`** (`activity=2.5725, D2=0.0094, D4=0.0401`).
  - **(b) `LAW-1` Simplex on Node-0 Expression `Y`**:
    - `N=2` Toggle: 1-bit `C_mem = 1.0000b`, `C_step_cond = 0.0000b` (`sum = 1.0000 <= 1.0b`); 3-bit `C_mem = 1.0000b`, `C_step_cond = 0.0000b` (`sum = 1.0000 <= 3.0b`).
    - `N=3` Repressilator: 1-bit `C_mem = 0.0000b`, `C_step_cond = 0.3003b` (`sum = 0.3003 <= 1.0b`); 3-bit `C_mem = 1.1290b`, `C_step_cond = 0.3918b` (`sum = 1.5208 <= 3.0b`).
  - **(c) `LAW-3` (`P1 <-> P2` Frozen-Active Chasm)**: Local 1-edit parameter perturbations (`±20%` on $\alpha, \delta_m, \delta_p, K, n$) preserve phase in **`100.0%`** (`20/20`) of Toggle edits and **`100.0%`** (`30/30`) of Repressilator edits with **`0`** `P1 <-> P2` crossings! Conversely, a global parity flip (`N=2 <-> N=3`, OR flipping 1 repression edge to activation on `N=3` $\to$ `P1_FIXED_MEM`) immediately jumps the `P1 <-> P2` chasm.

## 4. `ANCHOR_4` — Cyclically Sheared Non-Brownian Suspensions (Inert Soft Matter)
- **Citations**: Keim, Paulsen & Nagel (2013), *Physical Review E* 88(3):032306; Paulsen, Keim & Nagel (2014), *Physical Review Letters* 113(6):068301.
- **Verified Published Empirical Data (`verified_anchor_manifest.json` verbatim)**:
  - Particle volume fraction $\phi \in [0.35, 0.40]$: self-organizes under cyclic shear into reversible steady states storing strain-amplitude memories; a larger sustained strain overwrites/erases smaller memories in the noiseless limit; alternating strains create transient multiple memories; controlled noise restores indefinite multi-memory coexistence.
- **Calibrated Mechanistic Twin Outputs (Exact 2D Colliding-Disk Random-Organization Physics, `N=80, phi=0.38`, Zero Genes/Zero Learning)**:
  - **(a) `LAW-1` Cross-Substrate Isomorphism (`m = 2.0` bits)**: Transient amplitude encoding stores **`C_mem = 1.5428b`** on macro readout `Y`. Applying sustained larger overdrive `D >= gamma_probe` drives `Y_dist` to reversible zero (`mean f_act = 0.0289`), erasing smaller transient memory `K` (`C_mem_after_D = 0.0000b`) while storing overdrive `D` inside microscopic inter-particle shear-clearance gaps `Z` (**`I_adj(D; Z | Y_dist) = 0.7932b`**, **`C_step_cond = 0.7932b`**, `sum = 0.7932 <= 2.000b`).
  - **(b) Absorbing-to-Chaotic Phase Transition**: Sub-critical strains $\gamma \le 2.0$ self-organize to exact `0.000` active fraction (**`P1_FIXED_MEM`**); super-critical strains $\gamma \ge 2.5$ stay permanently diffusive (**`P4_CHAOTIC`**, `f_act = 0.6372` at $\gamma=3.5$).
  - **(c) Alternating Amplitudes `(A1=0.7, A2=1.6)`**:
    - Noiseless early transient (`6` pairs): both memory jumps visible (`A1 jump = +0.163`, `A2 jump = +0.173`).
    - Noiseless steady state (`130` pairs): smaller memory `A1` completely erased (`f(0.7)=0.000, f(1.1)=0.000`), leaving ONLY `A2` (`A2 jump = +0.302`).
    - Small controlled noise (`130` pairs): restores indefinite dual-memory coexistence (`f(0.7)=0.075 -> f(1.3)=0.178`, `A1 jump = +0.103`, `A2 jump = +0.219`).
    - Large noise (`130` pairs): erases ALL memories (`f(0.7)=0.627`, flat active chaos).

## 5. `ANCHOR_5` — Growing NCA & Recursive LLM Model Collapse
- **Citations**: Mordvintsev et al. (2020), *Distill* 5(2):e23; Shumailov et al. (2024), *Nature* 631:755–759.
- **Verified Published Empirical Data (`verified_anchor_manifest.json` verbatim)**:
  - **Part A (Mordvintsev 2020)**: 2D weight-shared local NCA, `16` channels/cell, `~8,000` shared local parameters, `3x3` Sobel + identity filters, regenerating large permanent holes.
  - **Part B (Shumailov 2024)**: `OPT-125m` fine-tuned on `WikiText-2`: **Gen 0 baseline perplexity = `34.0`**, **Gen 9 (`0%` real anchor / 100% synthetic) ≈ `53.0`** (`1.559x`), **Gen 9 (`10%` real anchor) ≈ `37.0`** (`1.088x`; Gen-9 `0% vs 10%` ratio = `1.432x`).
- **Calibrated Mechanistic Twin Outputs**:
  - **Part A — 2D Prime `11x11` Weight-Shared NCA (`LAW-2` & `LAW-1`)**:
    - Multi-channel (`dim_Z > 0`, orthogonal hidden channels): permanent `3x3` hole regeneration fidelity = **`91.1%`** (`C_equi = 1.0000b`), active homeostatic visible-channel stabilization **`C_step_cond = 2.0000b`** (`I_adj(D; Z | Y_dist) = 2.0000b`, `C_mem = 0.0000b`, `sum = 2.0000 <= 2.000b`, `obeys_law1_m2 = True`).
    - Single-channel ablation (`dim_Z = 0`, full symmetry): permanent `3x3` hole fidelity drops to **`46.4%`**, **`I_adj(D; Z | Y_dist) = 0.0000b -> C_step_cond = 0.0000b`**.
    - `LAW-2` 2D ensemble (`64` strictly weight-shared 1-channel rules on prime `11x11` lattice): **`0 / 64`** reach interior `(C_mem >= 0.5, C_step_cond >= 0.5)` (`max min = 0.2954b`), confirming Sharpened `LAW-2` full local-symmetry exclusion!
  - **Part B — Recursive Multinomial / Tail-Sharpening Resampling Twin (`G = 0..9`, explicitly modeled trajectory)**:
    - Anchor match: Gen 0 = **`34.00`** (published `34.0`), Gen 9 `0%` = **`53.24`** (published `~53.0`), Gen 9 `10%` = **`38.84`** (published `~37.0`; modeled `0% vs 10%` ratio = `1.3707x` vs published `1.4324x`).
    - **Theorem 1 Eigen Copy-Fidelity / Sandwich Check**: Unanchored `0%` copy fidelity $F(G) = \text{PPL}_0 / \text{PPL}_G = \exp(-D_{\text{KL}})$ decays monotonically along the exact Eigen exponential $\exp(-\mu_{\text{eff}} G)$ with **`mu_eff = 0.03828/gen`**, **`R^2 = 0.8492`** (`KL_9 = 0.6469 bits`), whereas `10%` real-data anchoring injects fresh $I_{\text{env}} > 0$ per generation, bounding divergence at **`KL_9 = 0.1921 bits`** (`29.7%` of unanchored drift).

---

## 6. Cross-Anchor Synthesis & Real-Data Bell Test Verdict

| Anchor | Real-World Substrate | `LAW-1` Simplex & State Tax | `LAW-2` Full-Symmetry Exclusion | `LAW-3` Bifurcation / Cliff | Sandwich / Percolation | Bell-Test Violation? |
|---|---|:---:|:---:|:---:|:---:|:---:|
| `ANCHOR_1` | Planarian Bioelectric Tissue | **PASS** (`sum<=1.0b`, `dim_Z=0 -> 0.000b`) | — | — | **PASS** (`2D R^2=0.9977`) | **NO** |
| `ANCHOR_2` | *E. coli* Chemotaxis ODE | **PASS** (`C_step_cond=3.00b, C_mem=0.00b`) | — | **PASS** (`1-edit cliff -3.00b`) | — | **NO** |
| `ANCHOR_3` | Toggle vs. Repressilator | **PASS** (`1b & 3b simplex`) | — | **PASS** (`0 local P1<->P2, parity jumps`) | — | **NO** |
| `ANCHOR_4` | Sheared Hard-Disk Suspension | **PASS** (`inert soft matter m=2b`) | — | **PASS** (`P1_FIXED_MEM -> P4_CHAOTIC`) | — | **NO** |
| `ANCHOR_5` | Growing NCA & Recursive LLM | **PASS** (`dim_Z>0 vs 0`) | **PASS** (`0/64 1-ch interior`) | — | **PASS** (`Eigen R^2=0.8492`) | **NO** |

**Real-Data Bell Test Verdict (`0 / 5` Violations)**: Across biology (planaria, bacterial chemotaxis, synthetic genetic circuits), inert soft-matter physics (cyclically sheared non-Brownian suspensions), and deep learning (Growing NCA, recursive LLM training), **ZERO verified empirical observations violate Sharpened `LAW-1`, `LAW-2`, `LAW-3`, or the Algorithmic Channel Sandwich / Percolation Law.** Every apparent 'free lunch' (cryptic planarian recut memory, robust bacterial adaptation, soft-matter multi-memory plasticity, weight-shared NCA regeneration) is quantitatively accounted for by local internal state sinks `Z`, orthogonal hidden channels, or continuous environmental information injection $I_{\text{env}} > 0$.
