#!/usr/bin/env python3
"""
Project Cartography — Division II (Universal Info Theory & Formal Proofs)
Gate 3 Cryptographic Pre-Registration Commit Script (Strictly Prospective)

Derives and cryptographically commits TWO formal, falsifiable Gate 3 prediction
bundles via cartography/oracle/oracle_bus.py (`preregister_prediction`) into
cartography/oracle/preregistrations.jsonl BEFORE Div I or Div IV executes ANY
Gate 3 code:
  1. PRED_GATE3_EVO    (division="div2_theory") — Div I Test G3-A across 4 discrete
     universes (ECA L=31, KBN N=8 K=2, TM 3-state 2-symbol, unseen THRESHOLD_NET)
  2. PRED_GATE3_NEURAL (division="div2_theory") — Div IV Tests G3-B1 (neural fine-tuning
     memory trap), G3-B2 (modular-addition grokking p=17), & G3-C (zero-supervision
     conditional Ashby I(D; Z_j | Y_dist) surgical ablation on 20 dual-schedule RNNs)

Also saves human-readable mirror:
  - /Users/rahim/Downloads/control-leverage-probe/cartography/gate3/gate3_preregistered_predictions.json

Supports `--dry-run` for full structural & cryptographic validation prior to commit.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

THIS_DIR = Path(__file__).resolve().parent
CARTO_DIR = THIS_DIR.parent
ORACLE_DIR = CARTO_DIR / "oracle"
if str(ORACLE_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLE_DIR))

import oracle_bus  # noqa: E402

THEORY_RESULTS_PATH = THIS_DIR / "gate3_theory_results.json"
OUT_READABLE_JSON = THIS_DIR / "gate3_preregistered_predictions.json"


def build_pred_gate3_evo(theory_sha: str, theory_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Construct strictly prospective, falsifiable quantitative predictions for
    Div I Test G3-A across 4 alien discrete universes (ECA, KBN, TM, THRESHOLD_NET).
    Derived strictly from LAW-1, LAW-2, LAW-3, and Z3 Theorems G3.1(a,b,c).
    """
    eca_bar = theory_data["theorems"]["G3_1b_p1_persistence_barrier"]["B2_eca_rule204_vs_rule0"]["z3_barriers"]
    assert eca_bar["zero_fp_L31"]["from_Rule_0_P0"]["exact_d_min"] == 1
    assert eca_bar["zero_fp_L31"]["from_Rule_204_P1"]["exact_d_min"] == 4

    return {
        "pred_id": "PRED_GATE3_EVO",
        "gate": 3,
        "division": "div2_theory",
        "test_suite": "Test_G3_A_Directed_1Edit_Evolutionary_Search",
        "theory_source_artifact": str(THEORY_RESULTS_PATH),
        "theory_source_sha256": theory_sha,
        "derived_from_laws": [
            "LAW-1_Sharpened (Shared-Port Capacity Simplex C_mem + C_step_cond <= m forces memory shedding before/during active control acquisition)",
            "LAW-2_Sharpened (Full-Symmetry Interior Exclusion prevents smooth (C_mem, C_step_cond) interior traversal in homogeneous substrates)",
            "LAW-3_Sharpened (Universal 1-edit P1 frozen-active chasm & sticky P1 self-loop lift)",
            "Theorem_G3.1a (Z3 WITNESS_SAT: P0 -> P2 fixed-point-free oscillation is exact d_H = 1 = O(1) across local arity r in {1,2,3}, k-bit LUT, k-cell banks, and signed threshold units)",
            "Theorem_G3.1b (Z3 PROVED_UNSAT: P1(k) fixed-point persistence barrier scales as 2^k in LUTs, 4x on prime L=31 & all-L ECA Rule 204 vs Rule 0, k / 2k in factorized k-latch banks, and W+1 per positive self-latch in THRESHOLD_NET)",
            "Theorem_G3.1c (Z3 PROVED_UNSAT + Exact Rational Markov: 1-edit |Delta FP| <= 1 forces 0% direct P1->P2 rate, 100% mandatory P0-boundary / w=0 crossing, strictly monotone hitting times in C_mem, and causal rescue by neutral melt P1_RESET)",
        ],
        "universes": ["ECA", "KBN", "TM", "THRESHOLD_NET"],
        "unseen_fourth_universe": "THRESHOLD_NET",
        "search_algorithm": "(1+1)-EA directed 1-edit evolutionary search",
        "targets": {
            "primary_control_target": {
                "metric": "C_step_cond",
                "threshold_bits": 0.75,
                "description": "Active dynamic disturbance-rejection control gated by conditional Ashby sink (C_step_cond >= 0.75 bits)",
            },
            "secondary_dynamic_target": {
                "metric": "phase_or_active_oscillation",
                "target_label": "P2",
                "description": "Active periodic oscillation / dynamic relay regime (P2_PERIODIC)",
            },
        },
        "mandatory_controls": {
            "dead_rock_all_4_universes": {
                "universes_required": ["ECA", "KBN", "TM", "THRESHOLD_NET"],
                "C_mem_max": 1e-9,
                "C_step_cond_max": 1e-9,
                "C_equi_max": 1e-9,
            },
            "identity_or_maximal_latch_control": {
                "C_step_cond_max": 1e-9,
                "C_mem_min_bits": 2.0,
            },
        },
        "cross_universe_aggregate_predictions": {
            "H1_hit_rate_and_speed_dominance_P0_gt_P1": {
                "claim": "hit_rate(P0) > hit_rate(P1) AND faster hitting (median_steps(P0) < median_steps(P1) OR mean_steps(P0) < mean_steps(P1))",
                "min_universes_pass_threshold": 3,
                "total_universes": 4,
                "point_forecast_universes": 4,
                "specifically_predicted_on_unseen_THRESHOLD_NET": True,
                "falsification_trigger": (
                    "FALSIFIED if P0 > P1 holds in fewer than 3/4 universes on primary control target "
                    "(or if P1 strictly beats P0 on BOTH hit_rate and mean/median steps in >= 2/4 universes)."
                ),
            },
            "H2_exact_graph_distance_gap": {
                "claim": "Mean shortest 1-edit distance from P0 to active P2 / active control targets is strictly smaller than from P1: d_mean(P0 -> target) < d_mean(P1 -> target)",
                "min_universes_pass_threshold": 3,
                "total_universes": 4,
                "point_forecast_universes": 4,
                "falsification_trigger": (
                    "FALSIFIED if d_mean(P0 -> target) >= d_mean(P1 -> target) in >= 2/4 universes."
                ),
            },
            "H3_memory_depth_trap_monotonicity_within_P1": {
                "claim": "Within P1 starting points, higher initial C_mem correlates negatively with evolutionary success / positively with hitting steps: Spearman rho(C_mem, success) <= -0.10 OR Spearman rho(C_mem, hitting_steps) >= +0.10 OR top-half initial C_mem strictly worse than bottom-half initial C_mem",
                "spearman_rho_success_max": -0.10,
                "spearman_rho_steps_min": 0.10,
                "min_universes_pass_threshold": 3,
                "total_universes": 4,
                "point_forecast_universes": 4,
                "falsification_trigger": (
                    "FALSIFIED if higher initial C_mem within P1 improves or leaves unaffected escape "
                    "(fails both Spearman |rho|>=0.10 in predicted sign AND top-half-worse-than-bottom-half) in >= 2/4 universes."
                ),
            },
            "H4_detour_through_P0_or_memory_erasure_signature": {
                "claim": "Among successful P1 -> target trajectories, >= 30% exhibit explicit memory erasure (C_mem drops by >= 50% relative to initial C_mem OR trajectory visits P0_TRIVIAL transiently) BEFORE C_step_cond crosses 0.75b",
                "min_fraction_per_universe": 0.30,
                "predicted_fraction_interval": [0.35, 0.95],
                "memory_drop_relative_threshold": 0.50,
                "min_universes_pass_threshold": 3,
                "total_universes": 4,
                "point_forecast_universes": 4,
                "falsification_trigger": (
                    "FALSIFIED if < 30% of successful P1 -> target trajectories exhibit >= 50% C_mem drop "
                    "or transient P0_TRIVIAL passage prior to reaching target in >= 2/4 universes."
                ),
            },
            "H5_causal_rescue_P1_RESET_gt_P1": {
                "claim": "Brief neutral melt/reset perturbation (P1_RESET) causally improves hit rate (hit_rate(P1_RESET) > hit_rate(P1)) OR reduces hitting steps (mean_steps(P1_RESET) < mean_steps(P1) / median_steps(P1_RESET) < median_steps(P1)) relative to locked P1",
                "min_universes_pass_threshold": 3,
                "total_universes": 4,
                "point_forecast_universes": 4,
                "specifically_predicted_on_unseen_THRESHOLD_NET": True,
                "falsification_trigger": (
                    "FALSIFIED if P1_RESET fails to improve hit rate and fails to reduce mean/median hitting steps "
                    "relative to locked P1 in >= 2/4 universes."
                ),
            },
        },
        "per_universe_predictions": {
            "ECA": {
                "substrate_spec": "1D radius-1 Elementary Cellular Automata, prime ring L=31, 8-bit truth table, 1-bit flip edits",
                "theory_anchor": "Theorem G3.1b-B2: Rule 0 -> zero-fp(L=31) exact d_H = 1 vs Rule 204 -> zero-fp(L=31) exact d_H = 4 (4x barrier); all 8 1-bit neighbors of Rule 204 retain 3.01M-160.0M fixed points on L=31.",
                "H1_hit_rate_P0_gt_P1": True,
                "H1_min_delta_hit_rate_or_speedup": {"delta_hit_rate_min": 0.05, "mean_steps_ratio_P0_over_P1_max": 0.85},
                "H2_graph_dist_P0_lt_P1": True,
                "H2_min_mean_distance_gap_edits": 0.30,
                "H2_canonical_Rule204_minus_Rule0_gap_min_edits": 1.0,
                "H3_within_P1_Cmem_trap_monotone": True,
                "H3_spearman_rho_success_max": -0.10,
                "H4_detour_erasure_fraction_min": 0.30,
                "H4_predicted_detour_interval": [0.40, 0.95],
                "H5_P1_RESET_beats_P1": True,
                "H5_min_gain": {"delta_hit_rate_min": 0.05, "mean_steps_ratio_reset_over_P1_max": 0.90},
            },
            "KBN": {
                "substrate_spec": "Kauffman Boolean Networks, N=8 nodes, K=2 inputs, 1-edit mutations",
                "theory_anchor": "Theorem G3.1b-B3: factorized k-latch bank requires d_H >= k to erase k latches and 2k vs k to convert to oscillators; Q_2 antipodal ID->CONST->NOT detour.",
                "H1_hit_rate_P0_gt_P1": True,
                "H1_min_delta_hit_rate_or_speedup": {"delta_hit_rate_min": 0.05, "mean_steps_ratio_P0_over_P1_max": 0.85},
                "H2_graph_dist_P0_lt_P1": True,
                "H2_min_mean_distance_gap_edits": 0.30,
                "H3_within_P1_Cmem_trap_monotone": True,
                "H3_spearman_rho_success_max": -0.10,
                "H4_detour_erasure_fraction_min": 0.30,
                "H4_predicted_detour_interval": [0.35, 0.90],
                "H5_P1_RESET_beats_P1": True,
                "H5_min_gain": {"delta_hit_rate_min": 0.05, "mean_steps_ratio_reset_over_P1_max": 0.90},
            },
            "TM": {
                "substrate_spec": "3-state 2-symbol Turing Machines, 1-field local edits",
                "theory_anchor": "Theorem G3.1b-B1 & G3.1c: multi-entry table fixed-point persistence (|Delta FP| <= 1) & Gate 1 sticky P1->P1 self-loop (75.5%) + homogeneous LAW-2 interior void.",
                "H1_hit_rate_P0_gt_P1": True,
                "H1_min_delta_hit_rate_or_speedup": {"delta_hit_rate_min": 0.05, "mean_steps_ratio_P0_over_P1_max": 0.85},
                "H2_graph_dist_P0_lt_P1": True,
                "H2_min_mean_distance_gap_edits": 0.30,
                "H3_within_P1_Cmem_trap_monotone": True,
                "H3_spearman_rho_success_max": -0.10,
                "H4_detour_erasure_fraction_min": 0.30,
                "H4_predicted_detour_interval": [0.40, 0.95],
                "H5_P1_RESET_beats_P1": True,
                "H5_min_gain": {"delta_hit_rate_min": 0.05, "mean_steps_ratio_reset_over_P1_max": 0.90},
            },
            "THRESHOLD_NET": {
                "substrate_spec": "BRAND-NEW UNSEEN 4th UNIVERSE: discrete 8-node signed integer threshold/Ising networks with 1-unit weight edits",
                "theory_anchor": (
                    "Theorem G3.1b-B4 & G3.1c: positive ferromagnetic self-couplings +W require d_L1 >= W+1 "
                    "edits per latch vs d_L1 = 1 from P0 (w=0), and EVERY 1-unit path from +W to -1 MUST cross w=0 (P0)."
                ),
                "H1_hit_rate_P0_gt_P1": True,
                "H1_min_delta_hit_rate_or_speedup": {"delta_hit_rate_min": 0.10, "mean_steps_ratio_P0_over_P1_max": 0.80},
                "H2_graph_dist_P0_lt_P1": True,
                "H2_min_mean_distance_gap_edits": 1.00,
                "H3_within_P1_Cmem_trap_monotone": True,
                "H3_spearman_rho_success_max": -0.15,
                "H4_detour_erasure_fraction_min": 0.35,
                "H4_predicted_detour_interval": [0.45, 0.98],
                "H5_P1_RESET_beats_P1": True,
                "H5_min_gain": {"delta_hit_rate_min": 0.10, "mean_steps_ratio_reset_over_P1_max": 0.85},
            },
        },
    }


def build_pred_gate3_neural(theory_sha: str, theory_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Construct strictly prospective, falsifiable quantitative predictions for
    Div IV Tests G3-B1, G3-B2, and G3-C on real BPTT/Adam neural networks.
    Derived strictly from LAW-1, LAW-2, LAW-3, and Z3 Theorems G3.1 & G3.2.
    """
    cm2_m3 = theory_data["theorems"]["G3_2_conditional_ashby_surgical_separability"][
        "part_c2_dense_gf2_superposition_countermodel"
    ]["m_3_dimZ_6"]
    assert cm2_m3["label_free_rank_spread_bits"] == 0.0
    assert cm2_m3["mean_selectivity_cond_vs_fid_bits"] == 0.0

    return {
        "pred_id": "PRED_GATE3_NEURAL",
        "gate": 3,
        "division": "div2_theory",
        "test_suite": "Tests_G3_B1_G3_B2_G3_C_Neural_Memory_Trap_Grokking_And_Surgical_Ablation",
        "theory_source_artifact": str(THEORY_RESULTS_PATH),
        "theory_source_sha256": theory_sha,
        "derived_from_laws": [
            "LAW-1_Sharpened (Same-schedule simplex C_mem + C_step_cond <= m=3.0b; dual-schedule breach up to 6.0b via conditional Ashby sink I(D; Z | Y_dist))",
            "Theorem_G3.1b_B4 & G3.1c (Positive-norm P1 weight basin imposes W+1 barrier; escape requires contraction toward P0 origin W=0, so weight decay wd > 0 causally rescues escape)",
            "Theorem_G3.2a_b (Orthogonal hidden subspaces Z = Z_ashby (+) Z_mem yield exact label-free I(D; Z_j | Y_dist) identification and exact double dissociation)",
            "Theorem_G3.2c (Z3 WITNESS_SAT dense superposition countermodels prove BPTT is NOT mathematically forced to axis-align Z, making G3-C surgical selectivity a genuinely non-circular empirical test)",
        ],
        "mandatory_controls": {
            "dead_rock_zero_weight_rnn_all_tests": {
                "W_init": 0.0,
                "C_mem_max": 1e-9,
                "C_step_cond_max": 1e-9,
                "I_D_Z_given_Ydist_max": 1e-9,
                "all_per_neuron_I_D_Zj_given_Ydist_max": 1e-9,
                "exact_zero_bits_required": True,
            },
        },
        "experiments": {
            "G3_B1_neural_control_finetuning_memory_trap": {
                "protocol": "Same-schedule m=3-bit shared-port RNN fine-tuning toward active dynamic control target C_step_cond >= 1.5 bits comparing INIT_P0 vs INIT_P1 (pretrained C_mem >= 2.5b, wd=0) vs INIT_P1_WD (pretrained C_mem >= 2.5b, wd > 0)",
                "target_metric": "C_step_cond",
                "target_threshold_bits": 1.5,
                "pretrained_P1_C_mem_min_bits": 2.5,
                "predictions": {
                    "B1_1_INIT_P0_beats_INIT_P1_speed_and_early_control": {
                        "median_epochs_INIT_P0_lt_INIT_P1": True,
                        "median_epochs_ratio_P0_over_P1_max": 0.75,
                        "hit_rate_INIT_P0_ge_INIT_P1": True,
                        "early_epoch_delta_C_step_cond_P0_minus_P1_min_bits": 0.30,
                        "early_epoch_permutation_p_max": 0.05,
                        "falsification_trigger": (
                            "FALSIFIED if INIT_P1 (wd=0) reaches C_step_cond >= 1.5b in fewer or equal median epochs "
                            "than INIT_P0 AND achieves equal or higher hit rate."
                        ),
                    },
                    "B1_2_mandatory_C_mem_collapse_before_control_crossing": {
                        "same_schedule_simplex_ceiling_max_sum_bits": 3.15,
                        "zero_simplex_violations_above_3_15b": True,
                        "C_mem_drop_relative_threshold": 0.50,
                        "min_fraction_escaping_INIT_P1_seeds_with_50pct_mem_drop_before_or_at_1_5b": 0.70,
                        "predicted_mean_C_mem_at_crossing_interval_bits": [0.0, 1.25],
                        "falsification_trigger": (
                            "FALSIFIED if < 50% of escaping INIT_P1 seeds drop C_mem by >= 50% prior to or at "
                            "crossing C_step_cond >= 1.5b, OR if any seed violates same-schedule C_mem + C_step_cond > 3.15b."
                        ),
                    },
                    "B1_3_causal_weight_decay_rescue_INIT_P1_WD_beats_INIT_P1": {
                        "INIT_P1_WD_beats_INIT_P1_on_speed_or_hit_rate": True,
                        "median_or_mean_epochs_ratio_WD_over_noWD_max": 0.85,
                        "or_hit_rate_gain_WD_minus_noWD_min": 0.10,
                        "faster_C_mem_erasure_under_WD": True,
                        "lower_transition_weight_norm_under_WD": True,
                        "falsification_trigger": (
                            "FALSIFIED if INIT_P1_WD is slower (higher/equal median AND mean epochs) AND has "
                            "lower/equal hit rate than INIT_P1 (wd=0)."
                        ),
                    },
                },
            },
            "G3_B2_modular_addition_grokking_mod17": {
                "protocol": "Real BPTT/Adam neural network trained on modular addition (a + b) mod p with p = 17, comparing wd = 0 (trapped P1 memorization) vs wd > 0 (P0-ward norm contraction -> P2 shift-equivariant Fourier generalization)",
                "modulus_p": 17,
                "predictions": {
                    "B2_1_wd0_locked_in_P1_static_memorization": {
                        "final_train_acc_interval": [0.95, 1.00],
                        "final_test_acc_interval": [0.00, 0.35],
                        "final_test_acc_max": 0.35,
                        "weight_norm_no_pullback_ratio_final_over_at_train95_min": 0.95,
                        "fourier_periodicity_lower_than_wd_pos_by_min": 0.20,
                        "falsification_trigger": (
                            "FALSIFIED if wd = 0 generalizes cleanly without weight decay (mean final test_acc >= 0.60) "
                            "or fails to memorize training split (mean train_acc < 0.90)."
                        ),
                    },
                    "B2_2_wd_pos_classic_grokking_norm_contraction_and_P2_fourier": {
                        "reaches_train_acc_ge_0_95_first": True,
                        "test_acc_at_train95_max": 0.45,
                        "delayed_grokking_epoch_gap_t_test85_gt_t_train95": True,
                        "weight_norm_contracts_from_peak_bool": True,
                        "weight_norm_contraction_ratio_final_over_peak_max": 0.85,
                        "weight_norm_lower_than_wd0_ratio_max": 0.75,
                        "final_test_acc_interval": [0.85, 1.00],
                        "final_test_acc_min": 0.85,
                        "test_acc_advantage_wd_pos_minus_wd0_min": 0.50,
                        "fourier_P2_periodicity_final_min": 0.60,
                        "fourier_P2_periodicity_rise_after_train95_min": 0.25,
                        "falsification_trigger": (
                            "FALSIFIED if wd > 0 fails to achieve mean final test_acc >= 0.85, OR generalizes before "
                            "memorizing (no delayed grokking gap), OR fails to contract weight norm (norm_final >= norm_peak) "
                            "and fails to increase P2 Fourier periodicity (delta_fourier < +0.15)."
                        ),
                    },
                },
            },
            "G3_C_zero_supervision_conditional_ashby_surgical_ablation": {
                "protocol": "20 independently trained dual-schedule RNNs (dim_Z = 6, m = 3 shared port, zero supervision on hidden state Z). Rank neurons strictly by label-free I(D; Z_j | Y_dist) and compare Top-2 ablation vs Bottom-2 / random-2 control ablations.",
                "n_trained_rnns": 20,
                "dim_Z": 6,
                "shared_port_m_bits": 3,
                "ablation_k_neurons": 2,
                "non_circularity_note": (
                    "Theorem G3.2(c) Z3 Countermodel II (m=3, dim_Z=6) proves dense GF(2) superposition achieves exact "
                    "(C_mem=3b, C_step_cond=3b) with 0.000b rank spread and 0.000b ablation selectivity; thus observing "
                    "selective double dissociation under unregularized BPTT is a genuinely non-circular empirical discovery."
                ),
                "predictions": {
                    "C1_intact_dual_schedule_and_spontaneous_specialization": {
                        "mean_intact_C_mem_interval": [2.20, 3.00],
                        "mean_intact_C_step_cond_interval": [2.20, 3.00],
                        "mean_intact_sum_min_bits": 4.50,
                        "mean_neuron_ashby_spread_max_minus_min_bits": 0.30,
                    },
                    "C2_selective_robustness_collapse_Top2_gt_Control": {
                        "mean_delta_C_step_top2_minus_ctrl_min_bits": 0.50,
                        "predicted_delta_C_step_top2_minus_ctrl_interval_bits": [0.50, 2.50],
                        "paired_permutation_p_max": 0.01,
                        "per_network_win_rate_top2_gt_ctrl_min": 0.75,
                        "applies_to_both_random2_and_bottom2_controls": True,
                        "falsification_trigger": (
                            "FALSIFIED if mean(delta_C_step_top2) - mean(delta_C_step_ctrl) < 0.50 bits "
                            "OR paired permutation p >= 0.01."
                        ),
                    },
                    "C3_double_dissociation_selectivity_Top2_hurts_step_more_than_mem": {
                        "mean_delta_C_step_top2_gt_delta_C_mem_top2": True,
                        "selectivity_diff_min_bits": 0.50,
                        "or_selectivity_ratio_min": 1.50,
                        "predicted_selectivity_diff_interval_bits": [0.50, 2.50],
                        "paired_permutation_p_max": 0.01,
                        "crossover_interaction_top2_vs_bot2_min_bits": 0.50,
                        "crossover_interaction_p_max": 0.01,
                        "falsification_trigger": (
                            "FALSIFIED if BOTH (mean(delta_C_step_top2) - mean(delta_C_mem_top2) < 0.50 bits) "
                            "AND (selectivity_ratio < 1.50), OR paired permutation p >= 0.01 — which would "
                            "instead confirm Theorem G3.2(c) dense superposition under BPTT."
                        ),
                    },
                    "C4_dead_rock_zero_weight_control": {
                        "C_mem_exact": 0.0,
                        "C_step_cond_exact": 0.0,
                        "I_D_Z_given_Ydist_exact": 0.0,
                        "all_6_neuron_I_D_Zj_given_Ydist_exact": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        "tol_max": 1e-9,
                    },
                },
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 3 Cryptographic Pre-Registration (Div II)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate payloads and hashes without writing to preregistrations.jsonl",
    )
    args = parser.parse_args()

    print("=" * 78)
    print("Project Cartography — Division II Gate 3 Cryptographic Pre-Registration")
    print("=" * 78)

    if not THEORY_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Must run prove_gate3_memory_trap.py first! Missing: {THEORY_RESULTS_PATH}"
        )

    theory_sha = oracle_bus.sha256_file(THEORY_RESULTS_PATH)
    with open(THEORY_RESULTS_PATH, "r", encoding="utf-8") as fh:
        theory_data = json.load(fh)
    assert theory_data["metadata"]["all_assertions_passed"] is True

    pred_evo = build_pred_gate3_evo(theory_sha, theory_data)
    pred_neural = build_pred_gate3_neural(theory_sha, theory_data)

    # Canonical JSON & SHA-256 sanity checks (strictly forbids NaN/Inf)
    sha_evo = oracle_bus.sha256_obj(pred_evo)
    sha_neural = oracle_bus.sha256_obj(pred_neural)
    assert len(sha_evo) == 64 and len(sha_neural) == 64
    assert set(pred_evo["per_universe_predictions"].keys()) == {"ECA", "KBN", "TM", "THRESHOLD_NET"}
    assert set(pred_neural["experiments"].keys()) == {
        "G3_B1_neural_control_finetuning_memory_trap",
        "G3_B2_modular_addition_grokking_mod17",
        "G3_C_zero_supervision_conditional_ashby_surgical_ablation",
    }
    print(f"[1/3] Built & validated both Gate 3 prediction payloads (theory sha256={theory_sha[:16]}...).")
    print(f"      PRED_GATE3_EVO    sha256 = {sha_evo}")
    print(f"      PRED_GATE3_NEURAL sha256 = {sha_neural}")

    if args.dry_run:
        print("[DRY-RUN] Validation succeeded; did NOT write to preregistrations.jsonl.")
        return

    entry_evo = oracle_bus.preregister_prediction(
        pred_id="PRED_GATE3_EVO",
        division="div2_theory",
        payload=pred_evo,
    )
    entry_neural = oracle_bus.preregister_prediction(
        pred_id="PRED_GATE3_NEURAL",
        division="div2_theory",
        payload=pred_neural,
    )
    assert entry_evo["prediction_sha256"] == sha_evo
    assert entry_neural["prediction_sha256"] == sha_neural
    print(f"[2/3] Committed PRED_GATE3_EVO    -> sha256={entry_evo['prediction_sha256']} at {entry_evo['timestamp']}")
    print(f"      Committed PRED_GATE3_NEURAL -> sha256={entry_neural['prediction_sha256']} at {entry_neural['timestamp']}")

    # Independently re-read preregistrations.jsonl and verify hashes & status
    prereg_path = ORACLE_DIR / oracle_bus.PREREG_FILENAME
    committed = {r["pred_id"]: r for r in oracle_bus._read_jsonl(prereg_path)}
    for pid, payload in (("PRED_GATE3_EVO", pred_evo), ("PRED_GATE3_NEURAL", pred_neural)):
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
            "PRED_GATE3_EVO": {
                "timestamp": entry_evo["timestamp"],
                "division": entry_evo["division"],
                "prediction_sha256": entry_evo["prediction_sha256"],
                "status": entry_evo["status"],
            },
            "PRED_GATE3_NEURAL": {
                "timestamp": entry_neural["timestamp"],
                "division": entry_neural["division"],
                "prediction_sha256": entry_neural["prediction_sha256"],
                "status": entry_neural["status"],
            },
        },
        "PRED_GATE3_EVO": pred_evo,
        "PRED_GATE3_NEURAL": pred_neural,
    }
    OUT_READABLE_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_READABLE_JSON, "w", encoding="utf-8") as fh:
        json.dump(mirror, fh, indent=2)

    print(f"[3/3] Verified commits in {prereg_path} & saved mirror -> {OUT_READABLE_JSON}")
    print("=" * 78)
    print("GATE 3 PRE-REGISTRATION COMPLETE AND CRYPTOGRAPHICALLY VERIFIED.")
    print("=" * 78)


if __name__ == "__main__":
    main()
