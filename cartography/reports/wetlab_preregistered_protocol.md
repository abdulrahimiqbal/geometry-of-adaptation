# Pre-Registered Turnkey Wet-Lab Protocol: Testing the Local-Latch Memory Trap vs. Global Master-Regulator Bypass in Living *Escherichia coli*

**Linked Theoretical Basis:** `Theorem G4.1` (Local-Latch Persistence Lower Bound $d_{\text{edit}} \ge \lceil m_{\text{latch}}/c_{\text{port}}\rceil$ vs. Global Master-Regulator Bypass $d_{\text{edit}} = 1$) from Project Cartography ([manuscript_geometry_of_adaptation.md](file:///Users/rahim/Downloads/control-leverage-probe/cartography/reports/manuscript_geometry_of_adaptation.md)).  
**Status:** Ready for external synthetic-biology lab / bio-foundry pre-registration & execution.

---

## 1. Core Falsifiable Experimental Question

Does **distributed multi-locus static memory (`P1`)** genuinely slow down the laboratory directed evolution of an active dynamic circuit (`P2`: sustained oscillation or step-rejecting homeostasis) in living *Escherichia coli* compared to:
1. A **neutral, unlatched starter circuit (`P0`)**, and
2. A **global master-regulator memory circuit (`TM`-analog)** storing the exact same number of static memory bits via a single shared master repressor where one mutation resets all downstream ports simultaneously?

And does a **transient chemical "melt-to-`P0`" pulse** (analogous to Shrink-and-Perturb / `P1_RESET`) selectively accelerate evolution out of the distributed local-latch strain?

---

## 2. Four Engineered *E. coli* Starter Strains (Matched Plasmid Copy Number & Metabolic Burden)

All four circuits are constructed on identical low-copy pSC101/p15A backbones in *E. coli* MG1655 $\Delta lacI \Delta araC$ carrying an identical 3-reporter observable port `Y = (GFP, mCherry, BFP)` (`m = 3` binary expression bits):

| Strain | Theoretical Class | Genetic Architecture | Initial Behavior | Predicted Local-Edit Barrier |
|---|---|---|---|---|
| **Strain A (`P0_NEUTRAL`)** | `P0_TRIVIAL` | Weak constitutive/repressed basal expression of `(GFP, mCherry, BFP)` + uncoupled inducible repressor cassettes (matched DNA length & protein load via catalytically dead/non-binding dLacI/dTetR mutants) | Low uniform fluorescence (`0, 0, 0`), zero hysteresis (`C_mem = 0.0b`) | $d_{\min} = O(1)$ |
| **Strain B (`P1_LOCAL_LATCH`)** | Distributed `P1` Lock-In ($m_{\text{latch}} = 3, c_{\text{port}} = 1$) | **Three orthogonal Gardner-style mutually repressive positive-feedback toggle switches** (`LacI ⊣⊢ TetR` driving `GFP`; `cI ⊣⊢ PhlF` driving `mCherry`; `Srpr ⊣⊢ BetI` driving `BFP`), pre-set into latched ON/OFF states with verified hysteresis across 20 generations without inducer | `3.0` bits stable heritable static memory (`C_mem ≈ 3.0b`), no single-locus point mutation wipes all 3 latches | $d_{\min} \ge 3$ local edits (**TRAPPED**) |
| **Strain C (`TM_MASTER_BYPASS`)** | Global-Controller Bypass ($m_{\text{latch}} = 3, c_{\text{port}} = 3$) | Single bistable master toggle (`LacI ⊣⊢ TetR`) co-regulating **all three** observable promoters `(GFP, mCherry, BFP)` via a shared operator + 2 downstream non-autoregulatory amplifier relays (matched total coding length & fluorescence output to Strain B) | Equivalent locked macro-output hysteresis (`C_mem >= 1.0b` coupled across all 3 ports), **single mutation in master repressor resets all 3 ports simultaneously** | $d_{\min} = 1$ (**BYPASSES TRAP**) |
| **Strain B+ (`P1_LOCAL_LATCH_MELT`)** | Causal Pullback Intervention (`SNP` / `P1_RESET` analog) | Exact same **Strain B** plasmid & initial latched state, exposed to a **transient 6-hour chemical melt pulse** (`2 mM IPTG + 100 ng/mL aTc + thermal/small-molecule latch release` washed out at transfer 1) pulling all 3 latches transiently toward neutral `P0` before/during mutagenesis | Same initial DNA as Strain B; transiently collapsed phenotypic hysteresis at evolutionary onset | **SELECTIVE RESCUE** over Strain B |

---

## 3. Directed Evolution & Selection Protocol (`24` Independent Replicate Lineages per Arm)

1. **Mutagenesis (Local 1-Edit Regime):** Mild error-prone PCR / OrthoRep / MP6 mutagenesis plasmid calibrated to `~1–2` point mutations per circuit per evolutionary cycle (strictly matched mutation rate across all 4 strains, verified by deep amplicon sequencing at Cycle 0 and Cycle 5).
2. **Active Dynamic Selection Target (`P2` — Two Parallel Tracks):**
   - **Track 1 (Dynamic Switching / Oscillatory `P2` via Alternating FACS Sorting):** Sort top `5%` of cells showing **high-amplitude state reversal** across alternating 4-hour environmental windows (HIGH window $\to$ LOW window $\to$ HIGH window on `Y` without external inducer pulsing, selecting for autonomous Elowitz-style limit-cycle dynamics or fast relaxation responsiveness!).
   - **Track 2 (Active Disturbance Rejection `C_step` via Step-Adaptation FACS):** Expose populations to a sustained chemical/transcriptional perturbation `D` (varying sub-saturating inducer or metabolic load) while sorting for cells maintaining **narrow homeostatic `GFP` band** around baseline AND non-zero internal sensor response (eliminating dead-rock GFP knockouts via a secondary reporter viability/activity gate!).
3. **Blind Scoring & Sampling:** Perform `15` serial sort-grow cycles (`~150` generations) across **`N = 24` biological replicate populations per arm** (`96` populations total), measuring single-cell flow cytometry (`10,000` cells/replicate) every cycle and sequencing evolved plasmids at crossing and endpoint.

---

## 4. Pre-Registered Quantitative Predictions & Strict Kill Triggers

1. **Primary Endpoint — Local-Latch Trap (`Strain A [P0]` vs. `Strain B [P1_LOCAL_LATCH]`):**
   - **Prediction:** `Strain A (P0)` reaches target `P2` dynamic fitness in significantly **fewer cycles** (median cycles-to-threshold lower by $\ge 25\%$) and/or higher cycle-15 hit rate (`Mann-Whitney / log-rank p < 0.01`, two-sided) than `Strain B (P1_LOCAL_LATCH)`.
   - **Kill Trigger:** If `Strain B` evolves `P2` as fast as or faster than `Strain A` ($p \ge 0.05$ or reversed sign), the distributed biological Local-Latch Memory Trap is **FALSIFIED**.
2. **Mechanistic Specificity Endpoint — Global-Controller Bypass (`Strain C [TM_MASTER_BYPASS]` vs. `Strain B`):**
   - **Prediction:** `Strain C` escapes significantly faster than `Strain B` ($p < 0.01$) despite matched initial fluorescence burden, via single-locus mutations concentrated in the master `LacI/TetR` repressor (amplicon sequencing confirms `>= 60%` of early mutations hit the master hub).
   - **Kill Trigger:** If `Strain C` is equally trapped as `Strain B`, the local-vs.-global locality mechanism (`Theorem G4.1B`) is **FALSIFIED**.
3. **Causal Rescue Endpoint (`Strain B+ [MELT]` vs. `Strain B`):**
   - **Prediction:** Transient chemical latch-melting (`Strain B+`) significantly increases adaptation speed / hit rate over unmelted `Strain B` ($p < 0.05$), and exerts **no significant speed boost** on an identically pulsed `Strain A (P0+)` control (positive selective interaction!).
4. **Trajectory Detour Endpoint (Non-Circular Memory Erasure):**
   - **Prediction:** Across all `Strain B` lineages that successfully evolve `P2`, **`>= 75%` lose $\ge 50\%$ of initial bistable hysteresis (`C_mem`) *strictly prior* to reaching the `P2` dynamic fitness threshold** (quantified by parallel hysteresis assays on frozen cycle glycerol stocks!).

---

## 5. Power Analysis & Controls
- At `N = 24` replicate populations per arm, a 25–35 percentage-point hit-rate separation (matching Gate 3/4 discrete & neural effect sizes) achieves `> 85%` statistical power at $\alpha = 0.01$ (two-sided Fisher/log-rank).
- **Mandatory Negative Controls:** (i) Unmutagenized `Strain A/B/C` controls (`0%` spontaneous conversion check), (ii) Dead-rock promoterless reporter strain (`0.000` bits cytometry baseline), and (iii) matched `Strain A + Melt Pulse` control to rule out direct chemical toxicity/growth-rate confounds from IPTG/aTc.
