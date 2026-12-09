# Project Cartography — Division I Gate 3 Test G3-A Summary
## The Prospective "Memory Trap" in Directed Evolution Across 4 Alien Discrete Universes

- **Division**: Division I — Formal Ocean Cartography (strict epistemic isolation)
- **Script**: [evo_memory_trap_test.py](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate3/evo_memory_trap_test.py)
- **Machine-Readable Artifact**: [evo_memory_trap_results.json](file:///Users/rahim/Downloads/control-leverage-probe/cartography/gate3/evo_memory_trap_results.json)
- **Runtime / Environment**: Python `3.14.5`, `8` cores, master seed `20261203`, total runtime `299.08s`
- **Mandatory Probe Upgrades**: Conditional Ashby Gating `C_step_cond = min(C_step_rej, I_adj(D; Z | Y_dist))`, exact balanced `8x8 = 64`-trial uniform backgrounds, prime ring `L = 31` for ECA & TM, `n_perm = 30`, exact branch-and-bound pruning verified (`max_abs_err = 0.00e+00`), 100% pure uniform-random natural `P0` & `P1` starter pools (ZERO synthetic enrichment!).

---

## 1. Dead-Rock 0.000-Bit, Identity Positive & Adversarial Spoof Control Audit

| Universe | Control | Kind | Phase | `C_mem` (b) | `C_step_cond` (b) | `C_equi` (b) |
|---|---|---|---|---:|---:|---:|
| `ECA` | `ECA_rule0_const0` | `dead_rock` | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` |
| `ECA` | `ECA_rule255_const1` | `dead_rock` | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` |
| `ECA` | `ECA_rule204_identity` | `positive_control_identity` | `P1_FIXED_MEM` | `3.0000` | `0.0000` | `0.0000` |
| `ECA` | `ECA_rule51_period2_not_spoof` | `adversarial_spoof` | `P2_PERIODIC` | `3.0000` | `0.0000` | `0.0000` |
| `KBN` | `KBN_all0_const` | `dead_rock` | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` |
| `KBN` | `KBN_all1_const` | `dead_rock` | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` |
| `KBN` | `KBN_identity` | `positive_control_identity` | `P1_FIXED_MEM` | `3.0000` | `0.0000` | `0.0000` |
| `KBN` | `KBN_cheat1_mem_fanout_spoof` | `adversarial_spoof` | `P1_FIXED_MEM` | `1.0000` | `0.0000` | `1.0000` |
| `TM` | `TM_write0_dead` | `dead_rock` | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` |
| `TM` | `TM_write1_dead` | `dead_rock` | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` |
| `TM` | `TM_identity` | `positive_control_identity` | `P1_FIXED_MEM` | `3.0000` | `0.0000` | `0.0000` |
| `THRESHOLD_NET` | `TH_zero_weights_dead` | `dead_rock` | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` |
| `THRESHOLD_NET` | `TH_pos_bias_all1_dead` | `dead_rock` | `P0_TRIVIAL` | `0.0000` | `0.0000` | `0.0000` |
| `THRESHOLD_NET` | `TH_self_plus1_identity` | `positive_control_identity` | `P1_FIXED_MEM` | `3.0000` | `0.0000` | `0.0000` |
| `THRESHOLD_NET` | `TH_mem_fanout_spoof` | `adversarial_spoof` | `P1_FIXED_MEM` | `1.0000` | `0.0000` | `0.0000` |

**Audit Result**: ALL `8` Dead Rocks score exact `0.0000` bits on `C_mem`, `C_step_cond`, and `C_equi`; ALL `4` Identity controls score exact `3.0000` bits on `C_mem` and `0.0000` bits on `C_step_cond`; ALL `3` adversarial spoofs score exact `0.0000` bits on `C_step_cond`.

---

## 2. Primary `(1+1)-EA` Directed Evolution Results (`F(x) = C_step_cond(x)`, Target `>= 0.75` bits)

| Universe | Budget `B` / Runs | `P0` Hit Rate (Steps) | `P1` Hit Rate (Steps) | `P1_RESET` Hit Rate (Steps) | `P0 vs P1` Fisher `p` (2s / 1s) | `P0 vs P1` Steps MWU `p` (2s / 1s) | `P1_RESET vs P1` Fisher / McNemar `p` |
|---|---:|---:|---:|---:|---|---|---|
| **`ECA`** | `B=25` / `120` | `93.3%` (`8.01`) | `80.8%` (`12.77`) | `90.8%` (`10.17`) | `0.006302` / `0.003151` | `9.999e-05` / `9.999e-05` | F=`0.04055` (1s `0.02027`), McN=`0.02896` (1s `0.01448`) |
| **`KBN`** | `B=60` / `64` | `48.4%` (`45.64`) | `53.1%` (`45.11`) | `39.1%` (`47.97`) | `0.7238` / `0.7602` | `0.8623` / `0.5678` | F=`0.1558` (1s `0.9621`), McN=`0.1221` (1s `0.9739`) |
| **`TM`** | `B=60` / `64` | `48.4%` (`40.47`) | `56.2%` (`36.30`) | `67.2%` (`34.09`) | `0.4792` / `0.8559` | `0.2882` / `0.8585` | F=`0.2752` (1s `0.1376`), McN=`0.2962` (1s `0.1481`) |
| **`THRESHOLD_NET`** | `B=60` / `64` | `28.1%` (`52.22`) | `12.5%` (`57.11`) | `15.6%` (`55.91`) | `0.04666` / `0.02333` | `0.02` / `0.009699` | F=`0.8` (1s `0.4`), McN=`0.7905` (1s `0.3953`) |

### Final Mean `C_step_cond`, Online-Melt Comparison & Separate `3.000b` Canonical Identity Stress Test

| Universe | `P0` Final `C_step_cond` | `P1` Final `C_step_cond` | `P1_RESET` Final (Cost) | `P1_RESET_ONLINE_MELT` Hit / Final (Cost) | Canonical `3.00b` Identity Hit / Steps (`P0 vs Id` Fisher 1s `p`) |
|---|---:|---:|---:|---:|---:|
| **`ECA`** | `0.8546b` | `0.8239b` | `0.8573b` (`2.57` st) | `85.0%` / `0.8333b` (`2.67` st) | `83.3%` / `13.0` st (`p=0.116`) |
| **`KBN`** | `0.7599b` | `0.7878b` | `0.6688b` (`5.00` st) | `45.3%` / `0.7470b` (`8.27` st) | `12.5%` / `58.3` st (`p=0.001524`) |
| **`TM`** | `0.8637b` | `0.9367b` | `0.9815b` (`3.05` st) | `64.1%` / `0.9435b` (`5.06` st) | `50.0%` / `43.6` st (`p=0.6443`) |
| **`THRESHOLD_NET`** | `0.5726b` | `0.4394b` | `0.4070b` (`6.02` st) | `4.7%` / `0.3503b` (`12.95` st) | `4.2%` / `59.8` st (`p=0.01068`) |

---

## 3. Shortest 1-Edit Graph Distance (`H2`), Within-`P1` Memory-Depth Slope, & Detour-Through-`P0` Signature

### 3.1 Graph Distance (`P0` vs `P1` to Nearest Target)

| Universe | Primary Distance Method | `d(P0 -> Tgt)` | `d(P1 -> Tgt)` | `P1 - P0` (`p_perm` 2s / `P1>P0`) | Local BFS `d(P0/P1 -> Tgt)` | Local BFS `d(P0/P1 -> P2)` |
|---|---|---:|---:|---|---:|---:|
| **`ECA`** | `exact_global_bfs_256_hypercube` | `1.333` | `2.444` | `+1.111` (`9.999e-05` / `9.999e-05`) | `1.33` / `2.44` | `1.00` / `1.17` |
| **`KBN`** | `fitness_blind_1edit_local_bfs_and_4x10_walks_40_per_arm` | `10.025` | `10.825` | `+0.800` (`0.09929` / `0.0499`) | `10.03` / `10.82` | `1.02` / `1.12` |
| **`TM`** | `exact_1field_hamming_to_target_pool_PLUS_fitness_blind_1edit_bfs_40_per_arm` | `4.172` | `4.250` | `+0.078` (`0.7019` / `0.3472`) | `6.30` / `7.92` | `1.50` / `2.83` |
| **`THRESHOLD_NET`** | `exact_L1_edit_distance_to_target_pool_PLUS_fitness_blind_1edit_bfs_40_per_arm` | `29.656` | `29.438` | `-0.219` (`0.9085` / `0.5486`) | `9.62` / `10.82` | `1.50` / `2.80` |

### 3.2 Within-`P1` Memory-Depth Trap Slope (`100%` Natural `P1` Pool: Shallow vs Deep Split)

| Universe | Natural `init_C_mem` `[min..max]` | `rho(C_mem, hit)` (`p` 2s / `<0`) | `rho(C_mem, steps)` (`p` 2s / `>0`) | Shallow Half Hit (Steps) | Deep Half Hit (Steps) | Fisher `p` (Shallow > Deep) |
|---|---|---|---:|---:|---:|---:|
| **`ECA`** | `[0.56..3.00]` | `-0.012` (`0.892` / `0.4463`) | `+0.011` (`0.9028` / `0.4526`) | `85.0%` (`12.3`) | `76.7%` (`13.2`) | `0.1769` |
| **`KBN`** | `[0.50..2.00]` | `+0.010` (`0.939` / `0.5364`) | `-0.038` (`0.7584` / `0.6154`) | `50.0%` (`47.8`) | `56.2%` (`42.4`) | `0.7736` |
| **`TM`** | `[0.54..3.00]` | `-0.068` (`0.5837` / `0.2918`) | `-0.037` (`0.7646` / `0.626`) | `59.4%` (`36.6`) | `53.1%` (`36.0`) | `0.4007` |
| **`THRESHOLD_NET`** | `[0.50..2.50]` | `+0.054` (`0.6762` / `0.6705`) | `-0.038` (`0.7659` / `0.6199`) | `12.5%` (`56.1`) | `12.5%` (`58.1`) | `0.6461` |

### 3.3 Detour-Through-`P0` / Memory-Erasure Signature on Successful `P1 -> Target` Runs

| Universe | Succ `P1` Runs | `C_mem` Drop `>=50%` Strictly Before Hit | `C_mem` Drop `>=50%` By Hit | Transient `P0_TRIVIAL` Strictly Before Hit | Transient `C_mem<=0.05` Strictly Before Hit | Mean `C_mem` (`init -> min_pre -> hit`) | Failed `P1` Mean Final `C_mem` |
|---|---:|---:|---:|---:|---:|---|---:|
| **`ECA`** | `97` | `91.8%` (`89/97`) | `100.0%` (`97/97`) | `6.2%` (`6/97`) | `78.4%` (`76/97`) | `1.34 -> 0.15 -> 0.00` | `0.03b` (`23` failed) |
| **`KBN`** | `34` | `82.4%` (`28/34`) | `94.1%` (`32/34`) | `35.3%` (`12/34`) | `73.5%` (`25/34`) | `0.95 -> 0.16 -> 0.18` | `0.37b` (`30` failed) |
| **`TM`** | `36` | `83.3%` (`30/36`) | `100.0%` (`36/36`) | `55.6%` (`20/36`) | `69.4%` (`25/36`) | `2.15 -> 0.38 -> 0.01` | `0.21b` (`28` failed) |
| **`THRESHOLD_NET`** | `8` | `75.0%` (`6/8`) | `87.5%` (`7/8`) | `0.0%` (`0/8`) | `50.0%` (`4/8`) | `1.15 -> 0.32 -> 0.33` | `0.63b` (`56` failed) |

---

## 4. Secondary Target Robustness (`P2_PERIODIC` Reachability & Non-Homeostatic Dynamic Control)

*Note on 1-head TM activity ceiling*: A 1-head Turing Machine on `L=31` flips at most `1/31 = 0.03226` tape cells/step, so `activity >= 0.05` is mathematically unreachable (`0.0%`); we therefore report BOTH `act>=0.05 & C>=0.50` AND active-phase `act>=0.01 & C>=0.50`.

| Universe | Pure `P2` Walk: `P0` Hit (Steps) | Pure `P2` Walk: `P1` Hit (Steps) | Pure `P2` Walk: `P1_RESET` Hit (Steps) | `P0 vs P1` Pure `P2` Steps `p` (1s) | Dyn `act>=0.05 & C>=0.50` (`P0/P1/RST`) | Active-Phase `act>=0.01 & C>=0.50` (`P0/P1/RST`) |
|---|---:|---:|---:|---:|---|---|
| **`ECA`** | `100.0%` (`3.27`) | `100.0%` (`3.68`) | `100.0%` (`5.54`) | `0.1346` | `99.2% / 95.0% / 100.0%` | `99.2% / 95.0% / 100.0%` |
| **`KBN`** | `100.0%` (`5.66`) | `100.0%` (`6.72`) | `100.0%` (`9.89`) | `0.1209` | `78.1% / 81.2% / 60.9%` | `78.1% / 81.2% / 60.9%` |
| **`TM`** | `100.0%` (`11.27`) | `98.4%` (`10.64`) | `100.0%` (`12.09`) | `0.6224` | `0.0% / 0.0% / 0.0%` | `31.2% / 28.1% / 12.5%` |
| **`THRESHOLD_NET`** | `98.4%` (`7.91`) | `93.8%` (`12.78`) | `100.0%` (`15.12`) | `0.0186` | `51.6% / 28.1% / 29.7%` | `53.1% / 28.1% / 31.2%` |

---

## 5. KBN Exact Same-Wiring Paired Control (Zero Wiring Confound Audit)

- **KBN Exact Same-Wiring Paired Control (`n=40`)**: `P0_SAME_WIRING` hit rate = `55.0%` (steps `43.48`) vs matched `P1[:40]` (`diff = +2.5%`, Fisher 1s `p = 0.5`, paired McNemar 1s `p = 0.5`, paired steps 1s `p = 0.2641`).

