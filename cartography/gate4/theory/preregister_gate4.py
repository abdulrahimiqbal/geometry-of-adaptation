#!/usr/bin/env python3
"""
Project Cartography — Division II (Universal Info Theory & Formal Proofs)
Gate 4 Cryptographic Pre-Registration Commit Script (Strictly Prospective — Pillar 0)

Derives and cryptographically commits TWO formal, quantitative, falsifiable Gate 4
prediction bundles via cartography/oracle/oracle_bus.py (`preregister_prediction`)
into cartography/oracle/preregistrations.jsonl BEFORE Div I, Div III, or Div IV
executes ANY Gate 4 experiment:
  1. PRED_GATE4_BIO_ALIEN (division="div2_theory") —
     - G4_1: Real Open-Source Biological Regulatory Networks (`sybila/biodivine-boolean-models`
       `.bnet` corpus, N in [5, 24])
     - G4_2: Two Truly Alien Non-Lattice Formalisms (`SK_COMBINATORS` + `MASS_ACTION_CRN`)
  2. PRED_GATE4_LLM_GPU   (division="div2_theory") —
     - G4_3: Real Open-Weight LLM Memory Trap (`EleutherAI/pythia-160m` + `gpt2` 124M on Modal A100-40GB)
     - G4_4: Real PyTorch Looped vs. Unshared Transformers under 4-Bit Quantization + Real 16-Ch Growing NCA
     - G4_5: Direct Open-Weight `gpt2` WikiText-2 Recursive Model Collapse (G = 0..5)

Also saves human-readable mirror:
  - /Users/rahim/Downloads/control-leverage-probe/cartography/gate4/theory/gate4_preregistered_predictions.json

Supports `--dry-run` for full structural & cryptographic validation prior to commit.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

THIS_DIR = Path(__file__).resolve().parent
GATE4_DIR = THIS_DIR.parent
CARTO_DIR = GATE4_DIR.parent
ORACLE_DIR = CARTO_DIR / "oracle"
if str(ORACLE_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLE_DIR))

import oracle_bus  # noqa: E402

THEORY_RESULTS_PATH = THIS_DIR / "gate4_theory_results.json"
OUT_READABLE_JSON = THIS_DIR / "gate4_preregistered_predictions.json"


def build_pred_gate4_bio_alien(theory_sha: str, theory_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Construct strictly prospective, falsifiable quantitative predictions for:
      - G4_1: Real biological regulatory networks (biodivine-boolean-models .bnet, N in [5, 24])
      - G4_2: Truly alien non-lattice formalisms (SK_COMBINATORS + MASS_ACTION_CRN)
    Derived strictly from LAW-1, LAW-2, LAW-3, and Gate 4 Theorems G4.1(A,B) & G4.2.
    """
    t1ab = theory_data["theorems"]["G4_1_AB_local_latch_lower_bound_and_global_bypass"]
    assert t1ab["A1_universal_locality_hitting_set"]["n_pairs_verified"] == 36
    assert t1ab["A1_universal_locality_hitting_set"]["all_exact_tight"] is True
    assert t1ab["A2_arbitrary_N_r_P0_to_zero_FP_exact_d1"]["exact_d_min_P0"] == 1

    return {
        "pred_id": "PRED_GATE4_BIO_ALIEN",
        "gate": 4,
        "division": "div2_theory",
        "test_suite": "Gate4_G4_1_Real_Biological_Networks_And_G4_2_Alien_NonLattice_Formalisms",
        "theory_source_artifact": str(THEORY_RESULTS_PATH),
        "theory_source_sha256": theory_sha,
        "derived_from_laws": [
            "LAW-1_Sharpened (Shared-Port Capacity Simplex C_mem + C_step_cond <= m, exact m=3 MSE-surrogate ceiling 3.082408b)",
            "LAW-3_Sharpened (Scale-Free 1-Edit Behavioral Adjacency, universal 2-feature bifurcation signs: P3<->P4 > 0 and P1-chasm < 0, anti-edge-of-chaos ordering)",
            "Theorem_G4.1A (General Local-Latch Persistence Lower Bound d_edit(f_P1, F_zero_FP) >= ceil(m_latch / c_port) vs d_edit(f_P0) = 1)",
            "Theorem_G4.1B (Global-Controller / Master-Regulator Bypass Boundary: c_port = m_latch collapses barrier identically to O(1); predicts trap strictly on locally-latched switches with min 1-edit C_mem > 0)",
        ],
        "mandatory_controls": {
            "dead_rock_all_substrates": {
                "substrates_required": ["BIODIVINE_BNET", "SK_COMBINATORS", "MASS_ACTION_CRN"],
                "C_mem_max": 1e-9,
                "C_step_cond_max": 1e-9,
                "C_equi_max": 1e-9,
                "exact_zero_bits_required": True,
            },
        },
        "experiments": {
            "G4_1_real_biological_regulatory_networks": {
                "corpus": "sybila/biodivine-boolean-models (.bnet real published biological regulatory networks)",
                "node_count_range_N": [5, 24],
                "shared_port_m_bits": 3,
                "predictions": {
                    "G4_1a_real_bio_LAW3_topology": {
                        "offdiag_lift_corr_with_gate12_V5_references_min_r": 0.40,
                        "reference_universes": ["KBN_V5", "TM_V5", "NEURAL_V5"],
                        "min_references_passing_r_and_p": 2,
                        "permutation_p_max": 0.05,
                        "bifurcation_sign_P3_P4_lift_gt_0": True,
                        "bifurcation_sign_P1_to_P2P3P4_mean_lift_lt_0": True,
                        "low_complexity_enrichment_P0_plus_P1_plus_P2_frac_min": 0.65,
                        "chaotic_fraction_P4_max": 0.15,
                        "falsification_trigger": (
                            "FALSIFIED if real biological .bnet networks fail positive off-diagonal lift "
                            "alignment (r < 0.40 or perm p >= 0.05 against >=2 of {KBN, TM, NEURAL} V5), OR "
                            "invert either universal bifurcation sign (P3<->P4 <= 0 or P1<->{P2,P3,P4} >= 0), "
                            "OR sit predominantly at edge-of-chaos (P0+P1+P2 < 65% or P4_CHAOTIC > 15%)."
                        ),
                    },
                    "G4_1b_real_bio_LAW1_simplex": {
                        "same_schedule_max_C_mem_plus_C_step_cond_bits": 3.0824,
                        "zero_violations_above_3_0824b": True,
                        "falsification_trigger": (
                            "FALSIFIED if ANY real biological regulatory network violates same-schedule "
                            "LAW-1 with C_mem + C_step_cond > 3.0824 bits on m = 3."
                        ),
                    },
                    "G4_1c_real_bio_local_latch_trap_G3A": {
                        "active_control_target_metric": "C_step_cond",
                        "active_control_target_threshold_bits": 0.75,
                        "comparison": "Real bio P0 starters vs. locally-latched / multi-attractor bio P1 cell-fate switches (min 1-edit C_mem > 0)",
                        "boundary_condition_G4_1B": (
                            "By Theorem G4.1(B), bio P1 networks containing a single master-repressor global "
                            "bypass (min 1-edit C_mem == 0) are predicted NOT to trap; the trap applies "
                            "specifically to locally-latched multi-attractor bio P1 switches (min 1-edit C_mem > 0)."
                        ),
                        "P0_shorter_distance_or_higher_hit_or_faster_steps_than_P1_locked": True,
                        "non_circular_init_C_mem_le_1_50b_pre_hit_erasure_50pct_frac_min": 0.60,
                        "falsification_trigger": (
                            "FALSIFIED if real evolved locally-latched biological P1 switches (min 1-edit C_mem > 0) "
                            "strictly beat biological P0 starters on BOTH hit rate AND mean/median steps to "
                            "C_step_cond >= 0.75b, OR if non-circular (init_C_mem <= 1.50b) pre-hit >=50% "
                            "memory erasure falls below 60%."
                        ),
                    },
                },
            },
            "G4_2_alien_non_lattice_formalisms": {
                "formalisms": ["SK_COMBINATORS", "MASS_ACTION_CRN"],
                "predictions": {
                    "G4_2a_SK_COMBINATORS": {
                        "substrate_spec": "Non-lattice symbolic term-rewriting combinatory logic (S, K combinators) under 1-edit AST mutations",
                        "dead_rock_zero_bits_max": 1e-9,
                        "core_P1_to_P4_offdiag_lift_corr_with_gate12_min_r": 0.35,
                        "core_P1_to_P4_permutation_p_max": 0.05,
                        "bifurcation_sign_P1_isolation_mean_lift_lt_0": True,
                        "bifurcation_sign_P3_P4_lift_gt_0": True,
                        "honest_falsification_trigger": (
                            "FALSIFIED (honest alien-formalism boundary!) if symbolic SK combinators fail "
                            "positive {P1..P4} core 1-edit adjacency correlation (r < 0.35 or perm p >= 0.05) "
                            "with Gate 1/2 core universes, OR invert P1-isolation (< 0) or P3<->P4 (> 0)."
                        ),
                    },
                    "G4_2b_MASS_ACTION_CRN": {
                        "substrate_spec": "Continuous-time deterministic mass-action chemical reaction networks (ODE kinetics) under 1-reaction edits",
                        "dead_rock_zero_bits_max": 1e-9,
                        "same_schedule_LAW1_max_sum_bits": 3.0824,
                        "zero_LAW1_violations": True,
                        "core_P1_to_P4_offdiag_lift_corr_with_gate12_min_r": 0.35,
                        "core_P1_to_P4_permutation_p_max": 0.05,
                        "bifurcation_sign_P1_chasm_lt_0": True,
                        "bifurcation_sign_P3_P4_lift_gt_0": True,
                        "full_latch_bistable_CRN_P1_locked_slower_or_lower_hit_than_P0": True,
                        "falsification_trigger": (
                            "FALSIFIED if MASS_ACTION_CRN violates same-schedule LAW-1 (> 3.0824b), OR fails "
                            "{P1..P4} adjacency alignment (r < 0.35 or p >= 0.05) / bifurcation signs (P1 < 0, "
                            "P3<->P4 > 0), OR if full-latch bistable CRN P1_locked beats neutral P0 on BOTH "
                            "hit rate and adaptation steps/distance."
                        ),
                    },
                },
            },
        },
    }


def build_pred_gate4_llm_gpu(theory_sha: str, theory_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Construct strictly prospective, falsifiable quantitative predictions for GPU experiments:
      - G4_3: Open-weight LLM Memory Trap (`EleutherAI/pythia-160m` + `gpt2` 124M on Modal A100-40GB)
      - G4_4: PyTorch Looped vs. Unshared Transformers (4-bit quantization) + 16-Ch Growing NCA
      - G4_5: Direct Open-Weight `gpt2` WikiText-2 Recursive Model Collapse (G = 0..5)
    Derived strictly from Theorems G4.1(C) and G4.2(A,B,C,D).
    """
    t1c = theory_data["theorems"]["G4_1_C_continuous_gradient_flow_escape_action_and_lora"]
    t2 = theory_data["theorems"]["G4_2_orthogonal_residual_channel_and_corollary_1_1"]
    assert t1c["C2_exact_escape_times_and_selective_rescue"]["all_WD_and_SnP_selective_interactions_positive"] is True
    g5_col = [r for r in t2["T4_2d_recursive_collapse_anchoring_bound"]["G_checks"] if r["G"] == 5][0]
    assert g5_col["exact_ratio_rho_10pct_fraction"] == "40951/50000"

    return {
        "pred_id": "PRED_GATE4_LLM_GPU",
        "gate": 4,
        "division": "div2_theory",
        "test_suite": "Gate4_G4_3_OpenWeight_LLM_Trap_G4_4_LoopedTrans_NCA_G4_5_RecursiveCollapse",
        "theory_source_artifact": str(THEORY_RESULTS_PATH),
        "theory_source_sha256": theory_sha,
        "derived_from_laws": [
            "Theorem_G4.1C (Continuous Gradient-Flow Escape-Action Barrier: structured P1 subspace antagonism vs O(1/sqrt(d)) isotropic Frobenius-norm-matched dispersion; exact positive selective WD/S&P rescue interaction excess > 0; LoRA orthogonal subspace bypass with zero P1 forgetting)",
            "Theorem_G4.2A_B (Strict d_Z=0 Symmetry Exclusion vs d_Z>=1 Orthogonal Residual-Channel Unlocking & conditional Ashby absorption I(D; Z | Y_dist) > 0)",
            "Theorem_G4.2C (Corollary 1.1 Simultaneous Split: weight-shared Looped Transformer wins whole-sequence viability whenever L > L*, while Unshared Transformer narrows gap or wins localized mean per-token accuracy at high bit-flip noise mu)",
            "Theorem_G4.2D (Eigen Exponential Recursive Collapse F(G) = exp(-mu_eff * G) & Geometric Anchoring Bound: 10% real anchor yields exact 18.10% log-PPL / >=18.1% linear-PPL drift reduction at G=5)",
        ],
        "mandatory_controls": {
            "dead_rock_zero_weight_controls": {
                "substrates": ["G4_4A_TRANSFORMER", "G4_4B_GROWING_NCA"],
                "C_mem_max": 1e-9,
                "C_step_cond_max": 1e-9,
                "I_D_Z_given_Ydist_max": 1e-9,
                "exact_zero_bits_required": True,
            },
            "exact_layerwise_frobenius_norm_matching_G4_3": {
                "arms_matched_to_MEMORIZED_P1": ["NORM_MATCHED_DELTA_RAND", "PERM_DELTA_P1"],
                "max_relative_layerwise_frob_error": 1e-5,
            },
        },
        "experiments": {
            "G4_3_open_weight_LLM_memory_trap": {
                "models": ["EleutherAI/pythia-160m", "gpt2"],
                "hardware": "Modal A100-40GB",
                "n_seeds_primary": 5,
                "p2_threshold_accuracy": 0.80,
                "arms": [
                    "PRETRAINED_BASE",
                    "MEMORIZED_P1",
                    "NORM_MATCHED_DELTA_RAND",
                    "PERM_DELTA_P1",
                    "MEMORIZED_P1_WD",
                    "MEMORIZED_P1_SNP",
                    "NORM_MATCHED_DELTA_RAND_WD_OR_SNP",
                    "MEMORIZED_P1_LORA",
                ],
                "predictions": {
                    "G4_3a_memory_trap_vs_pretrained_base": {
                        "MEMORIZED_P1_worse_than_PRETRAINED_BASE_on_heldout_P2": True,
                        "early_or_mid_acc_diff_P1_minus_base_max": -0.05,
                        "or_steps_to_0_80_ratio_P1_over_base_min": 1.25,
                        "p_value_max": 0.05,
                        "point_forecast_models_passing": 2,
                        "min_models_passing": 1,
                    },
                    "G4_3b_killer_test_vs_norm_matched_and_permuted_controls": {
                        "MEMORIZED_P1_strictly_worse_or_slower_than_NORM_MATCHED_DELTA_RAND": True,
                        "MEMORIZED_P1_strictly_worse_or_slower_than_PERM_DELTA_P1": True,
                        "p_value_max": 0.05,
                        "point_forecast_models_passing": 2,
                        "min_models_passing_out_of_2": 1,
                        "explicit_falsification_trigger": (
                            "FALSIFIED (LLM-scale topological Memory Trap KILLED!) if "
                            "NORM_MATCHED_DELTA_RAND is equally slow/worse or slower/worse than "
                            "MEMORIZED_P1 on BOTH EleutherAI/pythia-160m AND gpt2."
                        ),
                    },
                    "G4_3c_selective_causal_rescues_WD_and_SNP": {
                        "WD_or_SNP_improves_MEMORIZED_P1_heldout_P2_delta_gt_0": True,
                        "rescue_p_value_max": 0.05,
                        "selective_interaction_excess_P1_benefit_minus_RAND_benefit_gt_0": True,
                        "falsification_trigger": (
                            "FALSIFIED if NEITHER MEMORIZED_P1_WD NOR MEMORIZED_P1_SNP significantly "
                            "improves MEMORIZED_P1's P2 adaptation (p >= 0.05) OR if rescue benefit on "
                            "MEMORIZED_P1 does NOT exceed benefit on NORM_MATCHED_DELTA_RAND (interaction <= 0)."
                        ),
                    },
                    "G4_3d_lora_orthogonal_subspace_bypass_and_full_weight_erasure_tradeoff": {
                        "MEMORIZED_P1_LORA_P1_recall_retention_min": 0.90,
                        "MEMORIZED_P1_LORA_P2_accuracy_min": 0.80,
                        "MEMORIZED_P1_LORA_beats_full_weight_P1_on_joint_P1_plus_P2": True,
                        "full_weight_MEMORIZED_P1_at_P2_ge_0_80_P1_recall_drop_min": 0.30,
                        "falsification_trigger": (
                            "FALSIFIED if MEMORIZED_P1_LORA fails to jointly retain P1 recall >= 0.90 "
                            "and reach P2 accuracy >= 0.80 (or fails to beat full-weight MEMORIZED_P1 on "
                            "joint P1_recall + P2_acc), OR if full-weight MEMORIZED_P1 escapes to P2 >= 0.80 "
                            "while shedding < 30% of verbatim P1 recall."
                        ),
                    },
                },
            },
            "G4_4_looped_transformers_4bit_and_16ch_growing_nca": {
                "part_A_pytorch_transformers_LAW2_and_corollary_1_1": {
                    "wider_residual_looped_beats_narrow_looped_on_coexistence": True,
                    "min_joint_capacity_gain_bits_or_higher_coexistence_rate": 0.50,
                    "quantization_bits": 4,
                    "whole_sequence_exact_viability_looped_wins_nonzero_mu_frac_min": 0.70,
                    "high_mu_unshared_narrows_gap_or_wins_mean_per_token_accuracy": True,
                    "falsification_trigger": (
                        "FALSIFIED if Wider-Residual Looped Transformer fails to beat Narrow Looped "
                        "Transformer on (C_mem, C_step_cond) coexistence (gain < +0.50b AND no higher "
                        "coexistence rate), OR if Wider-Residual Looped Transformer fails to win whole-sequence "
                        "exact viability on >= 70% of nonzero 4-bit flip-noise mu levels, OR if Unshared "
                        "Transformer shows zero relative recovery/advantage on mean per-token accuracy at high mu."
                    ),
                },
                "part_B_2D_16ch_mordvintsev_growing_nca": {
                    "grid_size": [40, 40],
                    "permanent_damage_hole_size": [10, 10],
                    "channels_full": 16,
                    "hidden_channels_full": 12,
                    "channels_visible_only": 4,
                    "hidden_channels_visible_only": 0,
                    "16ch_beats_4ch_regen_psnr_or_iou_gain_min": 0.20,
                    "or_16ch_regen_mse_ratio_over_4ch_max": 0.50,
                    "16ch_conditional_ashby_I_D_Z_given_Ydist_min_bits": 0.50,
                    "4ch_dimZ0_conditional_ashby_exact_bits": 0.0,
                    "4ch_dimZ0_tol_max": 1e-9,
                    "falsification_trigger": (
                        "FALSIFIED if 16-ch NCA fails to beat 4-ch NCA by >= +0.20 PSNR/IoU (and MSE > 0.5x "
                        "of 4-ch) on 10x10 permanent-hole regeneration, OR if 16-ch conditional Ashby "
                        "absorption I(D; Z | Y_dist) < 0.50 bits, OR if 4-ch (dim_Z = 0) leaks > 1e-9 bits."
                    ),
                },
            },
            "G4_5_gpt2_wikitext2_recursive_model_collapse": {
                "model": "gpt2",
                "dataset": "WikiText-2",
                "generations": [0, 1, 2, 3, 4, 5],
                "anchor_conditions_pct": [0, 10],
                "theory_anchor_G5_10pct_log_ppl_reduction_exact_pct": 18.098,
                "predictions": {
                    "unanchored_0pct_strictly_monotonic_test_PPL_growth": True,
                    "unanchored_0pct_PPL_G5_over_G0_min_ratio": 1.25,
                    "unanchored_0pct_declining_token_tail_entropy": True,
                    "anchored_10pct_strictly_bounds_collapse_PPL_10pct_lt_0pct_at_G5": True,
                    "anchored_10pct_min_drift_reduction_gap_frac": 0.15,
                    "eigen_exponential_fidelity_fit_R2_min": 0.80,
                    "falsification_trigger": (
                        "FALSIFIED if 0% real-data anchor fails strictly monotonic WikiText-2 test PPL "
                        "growth or PPL(G5) < 1.25 * PPL(G0) or fails tail-entropy decline, OR if 10% real "
                        "anchor fails to reduce G5 PPL drift by >= 15%, OR if unanchored fidelity "
                        "F(G) = PPL_0 / PPL_G fails Eigen exponential fit (R^2 < 0.80)."
                    ),
                },
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 4 Cryptographic Pre-Registration (Div II)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate payloads and hashes without writing to preregistrations.jsonl",
    )
    args = parser.parse_args()

    print("=" * 78)
    print("Project Cartography — Division II Gate 4 Cryptographic Pre-Registration")
    print("=" * 78)

    if not THEORY_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Must run verify_general_theorems.py first! Missing: {THEORY_RESULTS_PATH}"
        )

    theory_sha = oracle_bus.sha256_file(THEORY_RESULTS_PATH)
    with open(THEORY_RESULTS_PATH, "r", encoding="utf-8") as fh:
        theory_data = json.load(fh)
    assert theory_data["metadata"]["all_assertions_passed"] is True

    pred_bio_alien = build_pred_gate4_bio_alien(theory_sha, theory_data)
    pred_llm_gpu = build_pred_gate4_llm_gpu(theory_sha, theory_data)

    # Canonical JSON & SHA-256 validation (forbids NaN/Inf)
    sha_bio = oracle_bus.sha256_obj(pred_bio_alien)
    sha_llm = oracle_bus.sha256_obj(pred_llm_gpu)
    assert len(sha_bio) == 64 and len(sha_llm) == 64
    assert set(pred_bio_alien["experiments"].keys()) == {
        "G4_1_real_biological_regulatory_networks",
        "G4_2_alien_non_lattice_formalisms",
    }
    assert set(pred_llm_gpu["experiments"].keys()) == {
        "G4_3_open_weight_LLM_memory_trap",
        "G4_4_looped_transformers_4bit_and_16ch_growing_nca",
        "G4_5_gpt2_wikitext2_recursive_model_collapse",
    }

    print(f"[1/3] Built & validated both Gate 4 prediction payloads (theory sha256={theory_sha[:16]}...).")
    print(f"      PRED_GATE4_BIO_ALIEN sha256 = {sha_bio}")
    print(f"      PRED_GATE4_LLM_GPU   sha256 = {sha_llm}")

    if args.dry_run:
        print("[DRY-RUN] Validation succeeded; did NOT write to preregistrations.jsonl.")
        return

    entry_bio = oracle_bus.preregister_prediction(
        pred_id="PRED_GATE4_BIO_ALIEN",
        division="div2_theory",
        payload=pred_bio_alien,
    )
    entry_llm = oracle_bus.preregister_prediction(
        pred_id="PRED_GATE4_LLM_GPU",
        division="div2_theory",
        payload=pred_llm_gpu,
    )
    assert entry_bio["prediction_sha256"] == sha_bio
    assert entry_llm["prediction_sha256"] == sha_llm
    print(f"[2/3] Committed PRED_GATE4_BIO_ALIEN -> sha256={entry_bio['prediction_sha256']} at {entry_bio['timestamp']}")
    print(f"      Committed PRED_GATE4_LLM_GPU   -> sha256={entry_llm['prediction_sha256']} at {entry_llm['timestamp']}")

    # Independently re-read preregistrations.jsonl and verify hashes & status
    prereg_path = ORACLE_DIR / oracle_bus.PREREG_FILENAME
    committed = {r["pred_id"]: r for r in oracle_bus._read_jsonl(prereg_path)}
    for pid, payload in (
        ("PRED_GATE4_BIO_ALIEN", pred_bio_alien),
        ("PRED_GATE4_LLM_GPU", pred_llm_gpu),
    ):
        assert pid in committed, f"{pid} missing from preregistrations.jsonl!"
        rec = committed[pid]
        assert rec["division"] == "div2_theory"
        assert rec["prediction_sha256"] == oracle_bus.sha256_obj(payload)
        assert rec["prediction_sha256"] == oracle_bus.sha256_obj(rec["prediction_payload"])
        assert rec["status"] == "PREREGISTERED"

    # Write human-readable mirror
    mirror = {
        "commit_summary": {
            "preregistrations_jsonl": str(prereg_path),
            "theory_source_sha256": theory_sha,
            "PRED_GATE4_BIO_ALIEN": {
                "timestamp": entry_bio["timestamp"],
                "division": entry_bio["division"],
                "prediction_sha256": entry_bio["prediction_sha256"],
                "status": entry_bio["status"],
            },
            "PRED_GATE4_LLM_GPU": {
                "timestamp": entry_llm["timestamp"],
                "division": entry_llm["division"],
                "prediction_sha256": entry_llm["prediction_sha256"],
                "status": entry_llm["status"],
            },
        },
        "PRED_GATE4_BIO_ALIEN": pred_bio_alien,
        "PRED_GATE4_LLM_GPU": pred_llm_gpu,
    }
    OUT_READABLE_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_READABLE_JSON, "w", encoding="utf-8") as fh:
        json.dump(mirror, fh, indent=2)

    print(f"[3/3] Verified commits in {prereg_path} & saved mirror -> {OUT_READABLE_JSON}")
    print("=" * 78)
    print("GATE 4 PRE-REGISTRATION COMPLETE AND CRYPTOGRAPHICALLY VERIFIED.")
    print("=" * 78)


if __name__ == "__main__":
    main()
