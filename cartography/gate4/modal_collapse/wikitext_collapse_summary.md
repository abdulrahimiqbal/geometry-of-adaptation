# Gate 4 Workstream G4-5: Direct Open-Weight `gpt2` (124M) Recursive Model Collapse on Real HuggingFace `WikiText-2` (`G = 0..5`)

- **Timestamp (UTC):** `2026-12-05T19:47:03Z`
- **Division:** `div4_neural`
- **Model:** `gpt2` (`124,439,808` parameters, fresh pretrained weights restored each generation — exact Shumailov 2024 protocol)
- **Dataset:** `Salesforce/wikitext` / `wikitext-2-raw-v1` (real HuggingFace open-source corpus)
- **Hardware & Cost:** Modal `NVIDIA L4` (`timeout=900s, retries=0`), total billed GPU time `1139.46s` (`18.99 GPU-min`, parallel wall-clock `441.05s`), full-sweep estimated cost **`$0.2532`** at `$0.80/hr` (combined with prior smoke run: `1404.27s` = **`$0.3121`**)
- **Seeds:** `[101, 202, 303]` (`N = 3` independent seeds)
- **Protocol:** `N_seq = 512` blocks (`seq_len = 128`, `65,536` train tokens), disjoint `N_test = 256` blocks (`32,768` test tokens), `epochs = 3`, `lr = 5e-05`, `batch_size = 16`, `prompt_len = 16`, sampling=`nucleus` (`T=0.85, top_p=0.92, num_beams=5`).

## 1. Real Dataset Provenance (SHA-256)

- **Train split (`512` × `128` = `65,536` tokens):**
  - Selected blocks SHA-256: `92a71fce89e390fbc0251687f97ad2063f902242eed6186fc59bf1b25e1523df`
  - Full tokenized split (`2,391,884` tokens) SHA-256: `272594a5875c9e2e248d671bdaeb4701c242eb514eb0b27d73a7349ad0f13c41`
- **Test split (`256` × `128` = `32,768` tokens, strictly disjoint, overlap=`0`):**
  - Selected blocks SHA-256: `0381805b842d93d0258a75bb6feb1089f423d601a35cc14be762f2812259f88d`
  - Full tokenized split (`283,287` tokens) SHA-256: `c6d7081b9fb304af660d3044ffa7aa9165f8ffe3cf175d1e0776f16b08b5b325`
- **Real WikiText-2 Train Continuation Reference:** `unique_tokens = 11049`, `H_unigram = 10.3520` bits, `H_tail(>top100) = 7.2945` bits, `tail_mass(>top1000) = 0.3265`, `distinct_4 = 0.9621`.

## 2. Mandatory Sanity & Null Controls

| Control | Test PPL | Test CE (bits/tok) | `C_step` | `C_step_cond` | `C_mem` | `C_equi` | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **Dead-Rock (`gpt2` Zero-Head)** | `50257.00` (exp `50257.0`) | `15.617037` (exp `15.617037`) | `0.000000` | `0.000000` | `0.000000` | `0.000000` | **PASS=True** |
| **Random-Weight Null (`gpt2` 124M untrained)** | `59690.36` | `15.8652` | `0.0250` | `0.0187` | `0.0000` | `0.0008` | Null baseline |
| **Pretrained Untouched `gpt2` (`G = -1`)** | `58.466` | `5.8695` | `0.9077` | `0.9782` | `0.0140` | `0.8673` | Base reference |

## 3. Recursive Model Collapse Trajectories (`G = 0..5`, Mean ± Std across N = 3 Seeds)

### Arm `ANCHOR_0PCT`

| Gen | Test PPL (mean ± std) | Test CE (bits/tok) | `delta_bits` | Copy Fidelity `F(G)` | Unique Tokens | Shannon `H` (bits) | Tail `H(>top100)` (bits) | Tail Mass `(>top1000)` | Distinct-4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G=0` | `36.204 ± 0.109` | `5.1781 ± 0.0044` | `+0.0000 ± 0.0000` | `1.0000 ± 0.0000` | `6646.7 ± 119.4` | `9.2820 ± 0.1102` | `5.9723 ± 0.1101` | `0.2655 ± 0.0077` | `0.8672 ± 0.0150` |
| `G=1` | `50.540 ± 0.568` | `5.6593 ± 0.0162` | `+0.4812 ± 0.0129` | `0.7164 ± 0.0064` | `5230.0 ± 135.5` | `8.8797 ± 0.1502` | `5.5492 ± 0.1444` | `0.2546 ± 0.0098` | `0.7506 ± 0.0271` |
| `G=2` | `68.735 ± 1.544` | `6.1027 ± 0.0324` | `+0.9247 ± 0.0289` | `0.5269 ± 0.0105` | `4448.3 ± 215.1` | `8.6017 ± 0.1258` | `5.2622 ± 0.1257` | `0.2506 ± 0.0100` | `0.6323 ± 0.0387` |
| `G=3` | `81.636 ± 1.921` | `6.3509 ± 0.0338` | `+1.1728 ± 0.0310` | `0.4436 ± 0.0095` | `4007.0 ± 279.4` | `8.5049 ± 0.0844` | `5.2131 ± 0.0802` | `0.2573 ± 0.0126` | `0.5476 ± 0.0256` |
| `G=4` | `93.891 ± 3.382` | `6.5523 ± 0.0523` | `+1.3742 ± 0.0481` | `0.3859 ± 0.0129` | `3590.7 ± 308.4` | `8.4620 ± 0.0693` | `5.2190 ± 0.1103` | `0.2685 ± 0.0138` | `0.4832 ± 0.0364` |
| `G=5` | `100.519 ± 2.056` | `6.6511 ± 0.0297` | `+1.4730 ± 0.0254` | `0.3603 ± 0.0064` | `3204.3 ± 389.4` | `8.2646 ± 0.2764` | `5.0739 ± 0.2374` | `0.2699 ± 0.0196` | `0.4176 ± 0.0593` |

- **Direct Eigen Copy-Fidelity Fit** `F(G) = PPL(0)/PPL(G) = exp(-mu_eff * G)` (OLS through origin on `ln F(G)`):
  - From 3-seed mean PPL: `mu_eff = 0.23587` nats/gen (`0.34029` bits/gen), `R^2_log = 0.90399`, `R^2_linear = 0.93355`, `RMSE_log = 0.11141`
  - Per-seed mean ± std: `mu_eff = 0.23581 ± 0.00541`, `R^2_log = 0.90351 ± 0.00966`

### Arm `ANCHOR_10PCT`

| Gen | Test PPL (mean ± std) | Test CE (bits/tok) | `delta_bits` | Copy Fidelity `F(G)` | Unique Tokens | Shannon `H` (bits) | Tail `H(>top100)` (bits) | Tail Mass `(>top1000)` | Distinct-4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G=0` | `36.204 ± 0.109` | `5.1781 ± 0.0044` | `+0.0000 ± 0.0000` | `1.0000 ± 0.0000` | `6646.7 ± 119.4` | `9.2820 ± 0.1102` | `5.9723 ± 0.1101` | `0.2655 ± 0.0077` | `0.8672 ± 0.0150` |
| `G=1` | `46.469 ± 0.227` | `5.5382 ± 0.0070` | `+0.3601 ± 0.0071` | `0.7791 ± 0.0038` | `5298.3 ± 233.8` | `8.7930 ± 0.1946` | `5.4531 ± 0.1984` | `0.2520 ± 0.0132` | `0.7420 ± 0.0342` |
| `G=2` | `53.574 ± 0.852` | `5.7433 ± 0.0228` | `+0.5653 ± 0.0212` | `0.6759 ± 0.0099` | `4491.0 ± 479.6` | `8.3379 ± 0.5043` | `5.0533 ± 0.4781` | `0.2410 ± 0.0310` | `0.6035 ± 0.0887` |
| `G=3` | `55.652 ± 1.124` | `5.7982 ± 0.0293` | `+0.6201 ± 0.0250` | `0.6507 ± 0.0113` | `4030.7 ± 258.1` | `8.3209 ± 0.3359` | `5.0662 ± 0.3196` | `0.2486 ± 0.0209` | `0.5233 ± 0.0643` |
| `G=4` | `56.038 ± 2.835` | `5.8071 ± 0.0720` | `+0.6290 ± 0.0695` | `0.6471 ± 0.0307` | `3699.0 ± 125.2` | `8.3031 ± 0.3122` | `5.0985 ± 0.3380` | `0.2561 ± 0.0279` | `0.4573 ± 0.0428` |
| `G=5` | `56.864 ± 0.668` | `5.8294 ± 0.0169` | `+0.6513 ± 0.0140` | `0.6367 ± 0.0062` | `3385.0 ± 166.3` | `8.1781 ± 0.4548` | `5.0061 ± 0.4407` | `0.2560 ± 0.0326` | `0.3998 ± 0.0491` |

- **Direct Eigen Copy-Fidelity Fit** `F(G) = PPL(0)/PPL(G) = exp(-mu_eff * G)` (OLS through origin on `ln F(G)`):
  - From 3-seed mean PPL: `mu_eff = 0.11506` nats/gen (`0.16599` bits/gen), `R^2_log = 0.56641`, `R^2_linear = 0.64406`, `RMSE_log = 0.10593`
  - Per-seed mean ± std: `mu_eff = 0.11498 ± 0.00381`, `R^2_log = 0.55880 ± 0.05445`

### Arm `ANCHOR_25PCT`

| Gen | Test PPL (mean ± std) | Test CE (bits/tok) | `delta_bits` | Copy Fidelity `F(G)` | Unique Tokens | Shannon `H` (bits) | Tail `H(>top100)` (bits) | Tail Mass `(>top1000)` | Distinct-4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G=0` | `36.204 ± 0.109` | `5.1781 ± 0.0044` | `+0.0000 ± 0.0000` | `1.0000 ± 0.0000` | `6646.7 ± 119.4` | `9.2820 ± 0.1102` | `5.9723 ± 0.1101` | `0.2655 ± 0.0077` | `0.8672 ± 0.0150` |
| `G=1` | `42.606 ± 0.209` | `5.4130 ± 0.0071` | `+0.2349 ± 0.0065` | `0.8498 ± 0.0038` | `5387.7 ± 234.1` | `8.7555 ± 0.4020` | `5.4212 ± 0.3440` | `0.2478 ± 0.0212` | `0.7513 ± 0.0513` |
| `G=2` | `45.935 ± 0.840` | `5.5213 ± 0.0262` | `+0.3433 ± 0.0306` | `0.7884 ± 0.0166` | `4384.3 ± 494.4` | `7.7451 ± 1.3884` | `4.6208 ± 1.0402` | `0.2122 ± 0.0535` | `0.5765 ± 0.1363` |
| `G=3` | `45.986 ± 1.117` | `5.5228 ± 0.0352` | `+0.3448 ± 0.0310` | `0.7876 ± 0.0170` | `3964.7 ± 268.9` | `7.5916 ± 1.2328` | `4.5348 ± 0.9561` | `0.2159 ± 0.0502` | `0.4802 ± 0.1016` |
| `G=4` | `46.041 ± 0.995` | `5.5246 ± 0.0310` | `+0.3466 ± 0.0287` | `0.7866 ± 0.0156` | `3659.3 ± 277.1` | `7.3362 ± 1.3766` | `4.3813 ± 1.0124` | `0.2104 ± 0.0534` | `0.4121 ± 0.0955` |
| `G=5` | `45.410 ± 0.238` | `5.5049 ± 0.0076` | `+0.3269 ± 0.0106` | `0.7973 ± 0.0059` | `3406.0 ± 90.0` | `7.1271 ± 1.2649` | `4.1954 ± 0.9002` | `0.2037 ± 0.0486` | `0.3579 ± 0.0521` |

- **Direct Eigen Copy-Fidelity Fit** `F(G) = PPL(0)/PPL(G) = exp(-mu_eff * G)` (OLS through origin on `ln F(G)`):
  - From 3-seed mean PPL: `mu_eff = 0.06274` nats/gen (`0.09051` bits/gen), `R^2_log = 0.27112`, `R^2_linear = 0.35564`, `RMSE_log = 0.07415`
  - Per-seed mean ± std: `mu_eff = 0.06271 ± 0.00204`, `R^2_log = 0.26571 ± 0.06654`

## 4. Anchor Reduction Tests (`G = 5` vs `ANCHOR_0PCT`)

### `ANCHOR_10PCT_vs_ANCHOR_0PCT`

- `PPL_0pct(G5) / PPL(G0)`: `2.7763 ± 0.0487` (from mean PPL: `2.7764`)
- `PPL_anchor(G5) / PPL(G0)`: `1.5706 ± 0.0153` (from mean PPL: `1.5707`)
- **Strict Per-Seed Win (`PPL_anchor(G5) < PPL_0pct(G5)`):** `3/3` (`all_seeds = True`)
- **PPL Drift Reduction `%`:** `67.88%` (per-seed mean ± std: `67.87% ± 0.61%`)
- **Cross-Entropy Bits Drift Reduction `%`:** `55.79%` (per-seed mean ± std: `55.78% ± 0.62%`)
- **Paired t-test on `PPL(G5)` (`anchor - 0pct`):** `mean_diff = -43.654`, `t(2) = -49.645`, `Cohen_dz = -28.66`, `p_less = 0.00020`, `p_two_sided = 0.00041`
- **Paired t-test on `delta_bits(G5)` (`anchor - 0pct`):** `mean_diff = -0.8217`, `t(2) = -81.358`, `Cohen_dz = -46.97`, `p_less = 0.00008`

### `ANCHOR_25PCT_vs_ANCHOR_0PCT`

- `PPL_0pct(G5) / PPL(G0)`: `2.7763 ± 0.0487` (from mean PPL: `2.7764`)
- `PPL_anchor(G5) / PPL(G0)`: `1.2543 ± 0.0093` (from mean PPL: `1.2543`)
- **Strict Per-Seed Win (`PPL_anchor(G5) < PPL_0pct(G5)`):** `3/3` (`all_seeds = True`)
- **PPL Drift Reduction `%`:** `85.69%` (per-seed mean ± std: `85.67% ± 0.90%`)
- **Cross-Entropy Bits Drift Reduction `%`:** `77.81%` (per-seed mean ± std: `77.80% ± 1.09%`)
- **Paired t-test on `PPL(G5)` (`anchor - 0pct`):** `mean_diff = -55.108`, `t(2) = -42.780`, `Cohen_dz = -24.70`, `p_less = 0.00027`, `p_two_sided = 0.00055`
- **Paired t-test on `delta_bits(G5)` (`anchor - 0pct`):** `mean_diff = -1.1462`, `t(2) = -56.011`, `Cohen_dz = -32.34`, `p_less = 0.00016`

## 5. Per-Seed Exact Test Perplexities (`G = 0..5`)

| Seed | Arm | G=0 | G=1 | G=2 | G=3 | G=4 | G=5 | `PPL(G5)/PPL(G0)` | `mu_eff` | `R^2_log` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `101` | `ANCHOR_0PCT` | `36.078` | `49.978` | `67.208` | `80.058` | `90.178` | `98.168` | `2.7210` | `0.22965` | `0.90586` |
| `101` | `ANCHOR_10PCT` | `36.078` | `46.374` | `53.071` | `54.361` | `54.228` | `56.266` | `1.5595` | `0.11100` | `0.53748` |
| `101` | `ANCHOR_25PCT` | `36.078` | `42.514` | `46.894` | `44.746` | `45.439` | `45.577` | `1.2633` | `0.06229` | `0.20627` |
| `202` | `ANCHOR_0PCT` | `36.274` | `50.528` | `68.702` | `81.075` | `96.797` | `101.407` | `2.7956` | `0.23796` | `0.91178` |
| `202` | `ANCHOR_10PCT` | `36.274` | `46.304` | `53.093` | `56.178` | `59.305` | `56.743` | `1.5643` | `0.11858` | `0.62068` |
| `202` | `ANCHOR_25PCT` | `36.274` | `42.845` | `45.335` | `46.913` | `47.190` | `45.517` | `1.2548` | `0.06494` | `0.33759` |
| `303` | `ANCHOR_0PCT` | `36.261` | `51.115` | `70.295` | `83.776` | `94.697` | `101.980` | `2.8124` | `0.23981` | `0.89289` |
| `303` | `ANCHOR_10PCT` | `36.261` | `46.728` | `54.558` | `56.416` | `54.580` | `57.584` | `1.5881` | `0.11536` | `0.51823` |
| `303` | `ANCHOR_25PCT` | `36.261` | `42.458` | `45.574` | `46.300` | `45.495` | `45.137` | `1.2448` | `0.06092` | `0.25327` |

## 6. Qualitative Samples (Seed 101, Real WikiText-2 Prefixes -> Continuations)

### `block_0`

- **`G0_shared`:** `= Valkyria Chronicles III =   Senjō no Valkyria III was released on November 21, 2006 in Japan . It contains the following story sequences and is the third .   Video Game Synopsis  The game began in the 80s as an arcade game called Valkyria Chronicles , published by Japan 's Game Boy Advance company . The game was rele`
- **`G5_ANCHOR_0PCT`:** `= Valkyria Chronicles III =   Senjō no Valkyria Chronicles IV =   Senjō no Valkyria Chronicles V =   Senjō no Valkyria Chronicles VI =   Senjō no Valkyria Chronicles VII =   Senjō no Valkyria Chronicles VIII =   Senjō no Valkyria Chronicles IX =   Senjō no Valkyria Chronicles XI =   Senjō no Valkyria Chronicles XII =  `
- **`G5_ANCHOR_10PCT`:** `= Valkyria Chronicles III =   Senjō no Valkyria Chronicles IV =   Senjō no Valkyria Chronicles V =   Senjō no Valkyria Chronicles VI =   Senjō no Valkyria Chronicles VII =   Senjō no Valkyria Chronicles VIII =   Senjō no Valkyria Chronicles IX =   Senjō no Valkyria Chronicles XI =   Senjō no Valkyria Chronicles XII =  `
- **`G5_ANCHOR_25PCT`:** `= Valkyria Chronicles III =   Senjō no Valkyria Chronicles IV =           Valkyria Chronicles V =             Valkyria Chronicles VI =               Valkyria Chronicles VII =             Valkyria Chronicles VIII =             Valkyria Chronicles IX =           Valkyria Chronicles XI =`

### `block_100`

- **`G0_shared`:** `of their rule into the remote past .   The High King was said to be buried on the hill 's banks .   At the same time , the royal treasury had been established on a hill in the village of Sibingu , which the Christians had sacked from their homes in 1441 . The churchyard had been built to store the remains of the King ,`
- **`G5_ANCHOR_0PCT`:** `of their rule into the remote past .   The High King was said to have been a member of a noble family and had been the first king to adopt the arts of warfare . He was also the first to build a fortified city on a hill overlooking the river .   = = Early history = = = =   King Henry VIII began his reign in 1454 , when `
- **`G5_ANCHOR_10PCT`:** `of their rule into the remote past .   The High King was said to have ordered the siege of the city by the Persians , and to send envoys to the Persians to build fortifications in the city . The Persians were defeated in the battle , and were forced to withdraw on foot .   = = = = = = = = = = = = = = = = = = = = = = = `
- **`G5_ANCHOR_25PCT`:** `of their rule into the remote past .   The High King was said to have ruled from the top of the Tower of London , and ruled from the top of the tower of London , and ruled from the top of the tower of London , and ruled from the top of the tower of London , and ruled from the top of the tower of London , and ruled from`

### `block_256`

- **`G0_shared`:** `Mexico , producing flooding in Guerrero in combination with Manuel . The impacts from both storms also affected parts of northern Mexico , particularly Guerrero , Guadalajara , Coronado , and Sonora . Many of the towns and villages affected by the hurricanes were heavily damaged , causing heavy damage to the agricultur`
- **`G5_ANCHOR_0PCT`:** `Mexico , producing flooding in Guerrero in combination with Manuel . The impacts from both storms were felt throughout Mexico City and throughout the surrounding region . The storm was predicted to crest in the eastern United States on June 23 , and crest in the northern United States on June 29 . The storm was predict`
- **`G5_ANCHOR_10PCT`:** `Mexico , producing flooding in Guerrero in combination with Manuel . The impacts from both storms are expected to intensify in the next several days , with the potential for more flooding in the region . The National Hurricane Center has issued a mandatory evacuation order for all residents in Guerrero and the state of`
- **`G5_ANCHOR_25PCT`:** `Mexico , producing flooding in Guerrero in combination with Manuel . The impacts from both storms severely damaged areas of Guerrero , and the water level in the village was reported to be three to four meters ( forty feet ) above sea level . The village of La Paz was completely destroyed and the homes of residents and`
