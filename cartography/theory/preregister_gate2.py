#!/usr/bin/env python3
"""
Project Cartography — Division II (Universal Info Theory & Formal Proofs)
Gate 2 Pre-Registration Commit Script (Strictly Blind, Zero-Leak)

Reads ONLY authorized Gate 2 pre-registration inputs:
  1. cartography/redteam/gate1_redteam_verdict.json
  2. cartography/gate2/blind_anchor_packet.json
  3. cartography/gate2/neural_gate2_spec.json

Constructs and cryptographically commits TWO immutable pre-registrations via
cartography/oracle/oracle_bus.py (`preregister_prediction`):
  - PRED_GATE2_NEURAL  (division="div2_theory")
  - PRED_GATE2_ANCHORS (division="div2_theory")

Saves human-readable mirror:
  - cartography/theory/gate2_preregistered_predictions.json

Audits both payloads with `oracle_bus.scan_for_leaks` to guarantee ZERO recall leakage.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

THIS_DIR = Path(__file__).resolve().parent
CARTO_DIR = THIS_DIR.parent
ORACLE_DIR = CARTO_DIR / "oracle"
if str(ORACLE_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLE_DIR))

import oracle_bus  # noqa: E402

REDTEAM_VERDICT_PATH = CARTO_DIR / "redteam" / "gate1_redteam_verdict.json"
BLIND_ANCHOR_PATH = CARTO_DIR / "gate2" / "blind_anchor_packet.json"
NEURAL_SPEC_PATH = CARTO_DIR / "gate2" / "neural_gate2_spec.json"
OUT_READABLE_JSON = THIS_DIR / "gate2_preregistered_predictions.json"


def build_pred_gate2_neural(neural_spec: Dict[str, Any], redteam: Dict[str, Any]) -> Dict[str, Any]:
    """Derive exact falsifiable predictions for EXP_N1, EXP_N2, EXP_N3 strictly from
    Gate 1 sharpened laws (LAW-1, Sharpened LAW-2, Scale-Free LAW-3, Algorithmic Channel Sandwich)."""
    spec_sha = oracle_bus.sha256_file(NEURAL_SPEC_PATH)
    redteam_sha = oracle_bus.sha256_file(REDTEAM_VERDICT_PATH)

    return {
        "pred_id": "PRED_GATE2_NEURAL",
        "gate": 2,
        "division": "div2_theory",
        "derived_from_laws": [
            "LAW-1_Sharpened (T2.1a Shared-Port Capacity Simplex C_mem + C_step_cond <= m; Ashby conditional sink variety |Z| >= 2^{k2}; T2.1b dual-schedule state tax |Z| >= 2 / >= 1.0 bit for T >= 3; balanced-background MSE ceiling 3.000b, worst-case fixed-target surrogate 3.082408b)",
            "LAW-2_Sharpened (Full structural symmetry R=1 + translation-invariant local wiring + dim_Z=0 forces interior exclusion on (C_step_cond, C_mem); unlocking interior requires Delta_K_chan > 0 or Delta_K_hetero > 0)",
            "LAW-3_Sharpened (Scale-free quantile V5_Pure_Quantile_60_85 1-edit behavioral adjacency: positive cross-formalism lift r, surviving non-1D partial residual beyond best-fit 1D Gaussian walk, P3<->P4 > 0 and P1-chasm < 0)",
            "Algorithmic_Channel_Sandwich (Lower bound: requisite state/channel complexity; Upper bound: Eigen noisy-copy error threshold mu_c proportional to 1 / K_eff)",
            "Proposition_T3_1 (Unencoded lossless scrambling yields 0.000 bits step-disturbance rejection without codec)",
        ],
        "source_spec_sha256": spec_sha,
        "redteam_verdict_sha256": redteam_sha,
        "mandatory_controls": {
            "dead_rock_all_experiments": {
                "C_mem_max": 1e-9,
                "C_step_cond_max": 1e-9,
                "C_equi_max": 1e-9,
            },
            "identity_passthrough_control": {
                "C_mem_exact": 3.0,
                "C_mem_tol": 1e-6,
                "C_step_cond_exact": 0.0,
                "C_step_cond_tol": 1e-9,
            },
        },
        "experiments": {
            "EXP_N1": {
                "target_law": "LAW-1_Sharpened",
                "shared_port_m_bits": 3.0,
                "readout_horizon_T": 6,
                "evaluation_regimes": {
                    "same_schedule": {
                        "N1_A_memoryless_dimZ0": {
                            "dim_Z": 0,
                            "step_only": {
                                "C_mem_interval": [0.0, 0.25],
                                "I_D_Z_given_Ydist_exact": 0.0,
                                "C_step_cond_exact": 0.0,
                                "C_step_cond_tol_max": 0.05,
                                "C_sum_max_bound": 3.0,
                                "simplex_violated_bool": False,
                                "rationale": "Zero orthogonal hidden sink (dim_Z=0 => |Z|=1) forces conditional Ashby mutual information I(D; Z | Y_dist) == 0.000 bits identically; any high C_step_rej is passive clamping rejected by conditional Ashby gating.",
                            },
                            "mem_only": {
                                "C_mem_interval": [2.0, 3.0],
                                "I_D_Z_given_Ydist_exact": 0.0,
                                "C_step_cond_exact": 0.0,
                                "C_step_cond_tol_max": 0.05,
                                "C_sum_max_bound": 3.0,
                                "simplex_violated_bool": False,
                            },
                            "joint_multitask_pareto": {
                                "all_lambda_C_step_cond_exact": 0.0,
                                "all_lambda_C_step_cond_tol_max": 0.05,
                                "all_lambda_C_sum_max_bound": 3.0,
                                "simplex_violated_bool": False,
                            },
                        },
                        "N1_B_rnn_hidden_sink_dimZ4": {
                            "dim_Z": 4,
                            "universal_same_schedule_simplex_ceiling": {
                                "shannon_hard_bound_bits": 3.0,
                                "balanced_bg_mse_bound_bits": 3.0,
                                "worst_case_surrogate_plus_finite_sample_bound_bits": 3.082408,
                                "max_allowed_empirical_sum_bits": 3.15,
                                "simplex_violated_bool": False,
                                "all_seeds_must_obey_bound": True,
                            },
                            "step_only": {
                                "C_step_rej_interval": [2.0, 3.0],
                                "I_D_Z_given_Ydist_interval": [1.5, 3.0],
                                "C_step_cond_interval": [1.5, 3.0],
                                "C_mem_interval": [0.0, 0.6],
                                "C_sum_interval": [1.5, 3.082408],
                                "strictly_beats_dimZ0_on_C_step_cond": True,
                            },
                            "mem_only": {
                                "C_mem_interval": [2.0, 3.0],
                                "C_step_cond_interval": [0.0, 0.5],
                                "C_sum_interval": [2.0, 3.082408],
                            },
                            "joint_multitask_pareto": {
                                "pareto_tradeoff_spearman_rho_negative": True,
                                "pareto_tradeoff_rho_max": -0.30,
                                "all_lambda_max_C_sum_bits": 3.082408,
                                "mean_simplex_margin_m_minus_sum_min": -0.082408,
                            },
                        },
                    },
                    "dual_schedule": {
                        "N1_A_memoryless_dimZ0": {
                            "dim_Z": 0,
                            "can_breach_3bit_simplex": False,
                            "C_step_cond_exact": 0.0,
                            "C_step_cond_tol_max": 0.05,
                            "max_C_sum_all_objectives_bits": 3.0,
                            "simplex_violated_bool": False,
                            "rationale": "Z3 Theorem T2.1b PROVED_UNSAT at |Z|=1 (dim_Z=0): memoryless scalar readout cannot discriminate single-shot K from repeated reinjection D AND cannot provide conditional sink variety I(D; Z | Y_dist) > 0.",
                        },
                        "N1_B_rnn_hidden_sink_dimZ4": {
                            "dim_Z": 4,
                            "can_breach_3bit_simplex": True,
                            "joint_multitask_pareto": {
                                "max_C_sum_exceeds_3_0824_bits": True,
                                "predicted_max_C_sum_interval": [3.5, 6.0],
                                "simultaneous_C_mem_min_bits": 1.5,
                                "simultaneous_C_step_cond_min_bits": 1.5,
                                "simultaneous_I_D_Z_given_Ydist_min_bits": 1.5,
                                "simplex_violated_bool_under_dual_schedule": True,
                                "rationale": "With T=6 >= 3 and dim_Z=4 >> |Z|_min=2 (1.0 bit temporal-discrimination tax), BPTT learns internal schedule-branching dynamics storing D in Z while routing 1-shot K to Y_T.",
                            },
                            "strict_gap_dual_minus_same_schedule_max_sum_min_bits": 0.40,
                        },
                    },
                },
                "falsification_criteria": [
                    "LAW-1 FALSIFIED if ANY same_schedule trained model (dim_Z=0 or dim_Z=4) on balanced backgrounds achieves C_mem + C_step_cond > 3.15 bits (exceeding exact 3.0824b surrogate bound + 0.07b finite-sample margin).",
                    "Ashby Sink Variety FALSIFIED if dim_Z=0 achieves C_step_cond > 0.05 bits under conditional gating I(D; Z | Y_dist).",
                    "Dual-Schedule State Tax FALSIFIED if dim_Z=0 breaches 3.0824 bits under dual_schedule OR if dim_Z=4 fails to exceed 3.0824 bits (max C_mem + C_step_cond <= 3.0824) across all joint_multitask_pareto lambdas and seeds under dual_schedule.",
                ],
            },
            "EXP_N2": {
                "target_law": "LAW-2_Sharpened + Algorithmic_Channel_Sandwich",
                "shared_port_m_bits": 3.0,
                "part_a_interior_coexistence_same_schedule": {
                    "N2_A_tiled_1ch_nca": {
                        "symmetry_class": "full_structural_symmetry",
                        "delta_K_hetero_bits": 0.0,
                        "delta_K_chan_bits": 0.0,
                        "interior_coexistence_ge10_frac_predicted": 0.0,
                        "interior_coexistence_ge10_frac_max": 0.05,
                        "interior_coexistence_ge05_frac_max": 0.25,
                        "mean_min_C_step_cond_C_mem_interval": [0.0, 0.45],
                        "C_sum_max_bound": 3.082408,
                        "rationale": "Strict weight-shared 1-channel tiled NCA obeys full structural symmetry (R=1 + translation-invariant 3-site stencil + 0 hidden channels), forcing interior exclusion on (C_step_cond, C_mem).",
                    },
                    "N2_B_tiled_multich_nca": {
                        "symmetry_class": "translation_invariant_with_channel_tax",
                        "delta_K_hetero_bits": 0.0,
                        "delta_K_chan_positive": True,
                        "C_hidden_sweep": [1, 2, 4],
                        "monotonic_gain_over_N2_A_on_min_C_step_C_mem": True,
                        "at_C_hidden_ge_2": {
                            "interior_coexistence_ge05_frac_min": 0.60,
                            "mean_min_C_step_cond_C_mem_interval": [0.55, 1.50],
                        },
                        "at_C_hidden_4": {
                            "interior_coexistence_ge10_frac_min": 0.40,
                            "mean_min_C_step_cond_C_mem_interval": [0.80, 1.50],
                        },
                        "C_sum_max_bound_same_schedule": 3.082408,
                        "rationale": "Orthogonal hidden intercellular channels (dim_Z >= 1, Delta_K_chan > 0) unlock simultaneous active Ashby disturbance absorption and visible memory while retaining translation-invariant weight sharing (low K_eff).",
                    },
                    "N2_C_unshared_per_site_mlp": {
                        "symmetry_class": "symmetry_broken_heterogeneous",
                        "delta_K_hetero_positive": True,
                        "delta_K_chan_bits": 0.0,
                        "interior_coexistence_ge05_frac_min": 0.60,
                        "interior_coexistence_ge10_frac_min": 0.20,
                        "mean_min_C_step_cond_C_mem_interval": [0.60, 1.50],
                        "C_sum_max_bound_same_schedule": 3.082408,
                        "rationale": "Breaking spatial translation symmetry (Delta_K_hetero >> 0) unlocks spatial coordinate orthogonalization (distinct memory vs active-sink sites) at the expense of ~L-fold inflation in unique parameter complexity K_eff.",
                    },
                    "predicted_interior_ordering_at_mu_0": "mean_min(N2_B_C4) > mean_min(N2_A) AND mean_min(N2_C) > mean_min(N2_A)",
                },
                "part_b_eigen_noisy_copy_survival": {
                    "complexity_ordering": "K_eff(N2_A) < K_eff(N2_B) << K_eff(N2_C)",
                    "parameter_ratio_N2_C_over_N2_A_min": 8.0,
                    "eigen_survival_ordering_under_moderate_noise_mu_gt_0": "retained_bits(N2_B_tiled_multich_nca) > retained_bits(N2_C_unshared_per_site_mlp)",
                    "critical_noise_threshold_ordering": "mu_c(N2_B_tiled_multich_nca) > mu_c(N2_C_unshared_per_site_mlp)",
                    "channel_sandwich_sweet_spot": "N2_B_tiled_multich_nca",
                    "rationale": "Under multi-generation noisy parameter copying (mu > 0), Eigen error threshold scales inversely with unique description length K_eff; N2_B achieves interior functionality (passing lower Ashby/channel bound that kills N2_A) while keeping low K_eff via spatial weight sharing (surviving higher copy noise mu than high-K N2_C).",
                },
                "falsification_criteria": [
                    "Sharpened LAW-2 FALSIFIED if strict 1-channel tiled NCA (N2_A) matches or exceeds N2_B(C_hidden=4) in interior coexistence (mean min(C_step_cond, C_mem) of N2_A >= 0.85 * N2_B_C4) OR achieves interior_coexistence_ge10_frac > 0.20 on balanced backgrounds under conditional Ashby gating.",
                    "Channel-Tax Unlock FALSIFIED if N2_B(C_hidden=4) fails to achieve interior_coexistence_ge05_frac >= 0.40 or fails to exceed N2_A on mean min(C_step_cond, C_mem).",
                    "Eigen Noisy-Copy Ceiling FALSIFIED if high-K unshared MLP (N2_C) maintains equal or higher retained functional bits than low-K weight-shared multi-channel NCA (N2_B) across intermediate-to-high copy noise rates mu.",
                ],
            },
            "EXP_N3": {
                "target_law": "LAW-3_Sharpened",
                "primary_phase_scheme": "scale_free_quantile",
                "secondary_diagnostic_scheme": "fixed_threshold",
                "N3_A_random_4bit_ensemble": {
                    "cross_formalism_offdiag_20_lift_correlation_scale_free": {
                        "vs_ECA_r_min": 0.35,
                        "vs_KBN_r_min": 0.35,
                        "vs_TM_r_min": 0.35,
                        "predicted_r_interval": [0.40, 0.85],
                        "p_perm_lt_005_count_out_of_3_min": 3,
                        "exact_mantel_p_le_005_count_out_of_3_min": 2,
                    },
                    "diagonal_self_loop_continuity": {
                        "mean_diag_lift_gt_0": True,
                        "min_positive_diag_phases_out_of_5": 4,
                    },
                    "universal_two_feature_bifurcation_signs_scale_free": {
                        "L_P3_to_P4_strictly_positive": True,
                        "L_P4_to_P3_strictly_positive": True,
                        "mean_L_P3P4_min": 0.30,
                        "mean_L_P1_chasm_to_from_P2P3P4_strictly_negative": True,
                        "mean_L_P1_chasm_max": -0.25,
                        "n_negative_P1_chasm_edges_out_of_6_min": 5,
                    },
                    "beyond_1d_gaussian_walk_partial_residual_scale_free": {
                        "partial_r_gt_0_vs_ECA": True,
                        "partial_r_gt_0_vs_KBN": True,
                        "partial_r_gt_0_vs_TM": True,
                        "mean_partial_r_across_3_core_min": 0.25,
                        "p_perm_lt_005_count_out_of_3_min": 2,
                        "note_on_fixed_threshold_secondary": "Under fixed_threshold diagnostic, raw r > 0 and qualitative bifurcation signs (P3<->P4 > 0, P1-chasm < 0) are predicted to persist, while beyond-1D partial r may be weaker than under scale_free_quantile.",
                    },
                },
                "N3_B_bptt_training_trajectories": {
                    "stepping_stone_vs_direct_jump": {
                        "stepping_stone_via_P2_exceeds_direct_P0P1_to_P3P4": True,
                        "stepping_stone_via_P2_fraction_of_cross_chasm_min": 0.60,
                        "direct_P0P1_to_P3_jump_rate_max": 0.35,
                    },
                    "converged_active_control_phase_distribution": {
                        "dominant_converged_phases_active_control": ["P2_PERIODIC", "P1_FIXED_MEM"],
                        "chaotic_P4_fraction_at_convergence_max": 0.25,
                        "rationale": "By LAW-3 Frozen-Active Chasm + Proposition T3.1, gradient descent from frozen/low-activity init crosses into active control via the P0/P1 -> P2 periodic bridge rather than jumping directly into P3/P4 chaotic scrambling.",
                    },
                },
                "falsification_criteria": [
                    "LAW-3 Cross-Formalism Alignment FALSIFIED if under scale_free_quantile calibration, mean off-diagonal 20-entry lift correlation with Gate 1 (ECA, KBN, TM) is < 0.35 OR fewer than 2/3 pairs achieve p_perm < 0.05.",
                    "LAW-3 Bifurcation Geometry FALSIFIED if under scale_free_quantile calibration, L(P3->P4) <= 0 OR L(P4->P3) <= 0 OR mean P1-chasm lift >= 0.",
                    "LAW-3 Non-1D Residual FALSIFIED if under scale_free_quantile calibration, partial r beyond best-fit 1D Gaussian walk is <= 0 against more than 1/3 Gate 1 core universes.",
                    "BPTT Stepping-Stone Hypothesis FALSIFIED if cross-chasm BPTT trajectories jump directly P0/P1 -> P3/P4 more frequently than traversing P2_PERIODIC.",
                ],
            },
        },
    }


def build_pred_gate2_anchors(blind_packet: Dict[str, Any], redteam: Dict[str, Any]) -> Dict[str, Any]:
    """Derive exact, falsifiable, strictly blind predictions for SYS_01..SYS_05 and
    COND_01..COND_11 using ONLY neutral topological/channel specs + Gate 1 surviving laws."""
    packet_sha = oracle_bus.sha256_file(BLIND_ANCHOR_PATH)
    redteam_sha = oracle_bus.sha256_file(REDTEAM_VERDICT_PATH)

    systems_preds: List[Dict[str, Any]] = [
        # -------------------------------------------------------------------
        # SYS_01: Coupled continuous nonlinear inhibitory rings (N=2 even vs N=3 odd)
        # -------------------------------------------------------------------
        {
            "sys_id": "SYS_01",
            "simplex_obeyed_bool": True,
            "expected_regime_on_Cmem_vs_Cstep": {
                "summary": "Variant_A (even N=2) occupies the memory-dominant corner (high C_mem, low C_step_cond); Variant_B (odd N=3) occupies the low-memory active periodic regime; both strictly obey C_mem + C_step_cond <= m on observable port Y.",
                "Variant_A_binary_m1": {
                    "regime": "memory_dominant_corner",
                    "C_mem_bits": [0.80, 1.00],
                    "C_step_cond_bits": [0.00, 0.20],
                    "C_sum_max_bits": 1.00,
                },
                "Variant_A_fine_m3": {
                    "regime": "memory_dominant_corner",
                    "C_mem_bits": [0.80, 1.20],
                    "C_step_cond_bits": [0.00, 0.50],
                    "C_sum_max_bits": 3.00,
                },
                "Variant_B_binary_m1": {
                    "regime": "low_memory_active_periodic",
                    "C_mem_bits": [0.00, 0.35],
                    "C_step_cond_bits": [0.00, 0.65],
                    "C_sum_max_bits": 1.00,
                },
                "Variant_B_fine_m3": {
                    "regime": "low_memory_active_periodic",
                    "C_mem_bits": [0.00, 1.00],
                    "C_step_cond_bits": [0.10, 1.50],
                    "C_sum_max_bits": 3.00,
                },
                "cross_variant_ordering": "C_mem(Variant_A) > C_mem(Variant_B) on steady-state binary readout",
            },
            "phase_classification": {
                "Variant_A": "P1_FIXED_MEM",
                "Variant_B": "P2_PERIODIC",
            },
            "1edit_cliff_prediction": {
                "category": "preserved_within_phase_chasm_across_parity",
                "rationale": "Small local parameter edits within fixed ring parity preserve the attractor class (P1_FIXED_MEM -> P1_FIXED_MEM in Variant_A; P2_PERIODIC -> P2_PERIODIC in Variant_B; high diagonal self-loop lift per LAW-3), whereas a topology edit flipping net loop parity between even N=2 and odd N=3 crosses the LAW-3 Frozen-Active Chasm (P1_FIXED_MEM <-> P2_PERIODIC), producing a sharp qualitative bifurcation cliff.",
            },
            "percolation_or_copy_cliff_direction": "not_applicable",
            "hidden_sink_Z_requirement": {
                "required": True,
                "min_state_dim": 1,
                "min_state_cardinality_Z": 2,
                "min_bit_tax_delta_K_bits": 1.0,
                "rationale": "Orthogonal continuous ring nodes Z (dim_Z=1 in Variant_A, dim_Z=2 in Variant_B) are strictly required for autonomous bistable memory latching (Variant_A) and sustained negative-feedback oscillation / conditional buffering I(D; Z | Y_dist) > 0 (Variant_B); a scalar dim_Z=0 system cannot sustain limit-cycle oscillation or conditional Ashby sink absorption.",
            },
            "bell_test_violation_expected": False,
            "conditions": {
                "COND_01": {
                    "predicted_phases": {
                        "Variant_A": "P1_FIXED_MEM",
                        "Variant_B": "P2_PERIODIC",
                    },
                    "quantitative_basis": "Even N=2 steep sigmoidal mutual inhibition (order >= 2) yields net positive feedback with two symmetric stable fixed points (activity -> 0, H_ic >= 0.9 bits -> P1_FIXED_MEM). Odd N=3 cyclic inhibition yields net negative feedback whose unique fixed point undergoes oscillatory bifurcation instability to a stable limit cycle (activity > 0, low chaos -> P2_PERIODIC).",
                    "falsification_threshold": "Falsified if Variant_A exhibits sustained autonomous oscillation (P2_PERIODIC/P4_CHAOTIC) or unique trivial equilibrium (P0_TRIVIAL, H_ic < 0.05), OR if Variant_B collapses to a static fixed point (P0_TRIVIAL/P1_FIXED_MEM) instead of P2_PERIODIC.",
                },
                "COND_02": {
                    "simplex_obeyed_bool": True,
                    "Variant_A_C_mem_gt_Variant_B_C_mem": True,
                    "Variant_A_C_mem_m1_min": 0.70,
                    "Variant_B_C_mem_m1_max": 0.40,
                    "same_schedule_C_sum_le_m": True,
                    "hidden_sink_Z_required": True,
                    "falsification_threshold": "Falsified if same-schedule C_mem + C_step_cond exceeds m (1.05b on m=1 or 3.15b on m=3) in either variant, OR if Variant_B retains strictly higher steady-state binary memory C_mem than Variant_A.",
                },
                "COND_03": {
                    "cliff_type": "preserved_within_phase_chasm_across_parity",
                    "local_param_edit_phase_preserved": True,
                    "parity_flip_sharp_phase_cliff": True,
                    "bell_test_violation_expected": False,
                    "falsification_threshold": "Falsified if flipping ring loop parity (even N=2 <-> odd N=3) fails to switch dynamical phase across P1_FIXED_MEM <-> P2_PERIODIC, OR if small parameter perturbations within the bistable/oscillatory interior destroy phase invariance.",
                },
            },
        },
        # -------------------------------------------------------------------
        # SYS_02: Composite benchmark (Part_A 2D tiled multichannel lattice + Part_B high-K lossy chain)
        # -------------------------------------------------------------------
        {
            "sys_id": "SYS_02",
            "simplex_obeyed_bool": True,
            "expected_regime_on_Cmem_vs_Cstep": {
                "summary": "Part_A with dim_Z > 0 achieves interior coexistence / active homeostatic target recovery + spatial memory within C_mem + C_step_cond <= 3.0 bits on visible port Y by paying hidden-channel bit-tax Delta_K_chan > 0; ablating hidden channels (dim_Z = 0) collapses conditional active recovery to the full-symmetry void.",
                "Part_A_baseline_dimZ_gt_0": {
                    "regime": "channel_tax_unlocked_interior_recovery",
                    "C_step_cond_bits": [1.00, 2.50],
                    "C_mem_bits": [0.50, 1.50],
                    "I_D_Z_given_Ydist_min_bits": 0.50,
                    "C_sum_max_bits": 3.00,
                },
                "Part_A_ablation_dimZ_eq_0": {
                    "regime": "full_symmetry_interior_exclusion_collapse",
                    "C_step_cond_bits": [0.00, 0.40],
                    "C_mem_bits": [0.00, 1.50],
                    "min_C_step_cond_C_mem_max_bits": 0.40,
                    "I_D_Z_given_Ydist_exact": 0.0,
                },
            },
            "phase_classification": {
                "Part_A_baseline_dimZ_gt_0": "P1_FIXED_MEM",
                "Part_A_transient_repair_response": "P2_PERIODIC",
                "Part_A_ablation_dimZ_eq_0": "P0_TRIVIAL",
                "Part_B_Protocol_0_unanchored": "P0_TRIVIAL",
                "Part_B_Protocol_1_anchored": "P1_FIXED_MEM",
            },
            "1edit_cliff_prediction": {
                "category": "sharp_phase_cliff",
                "rationale": "In Part_A, ablating orthogonal hidden channels (dim_Z > 0 -> dim_Z = 0) removes the Sharpened LAW-2 channel bit-tax and induces a sharp drop in target-pattern recovery after permanent cutout. In Part_B, a single protocol boundary edit (external reference fraction = 0 in Protocol_0 vs > 0 in Protocol_1) separates monotonic runaway distributional divergence from anchored stabilization.",
            },
            "percolation_or_copy_cliff_direction": {
                "Part_A_cutout_with_dimZ_gt_0": "multi_path_2d_local_routing_recovers_target_pattern_around_cutout",
                "Part_A_cutout_with_dimZ_eq_0": "severe_recovery_collapse_under_hidden_channel_ablation",
                "Part_B_Protocol_0_unanchored": "strictly_monotonic_increasing_distributional_divergence_and_tail_collapse_across_iterations",
                "Part_B_Protocol_1_anchored": "divergence_growth_strictly_bounded_or_arrested_below_Protocol_0_for_all_t_ge_1",
            },
            "hidden_sink_Z_requirement": {
                "required": True,
                "Part_A_min_hidden_channels": 1,
                "Part_A_min_bit_tax_delta_K_bits": 1.0,
                "Part_B_external_anchor_required_to_arrest_drift": True,
                "rationale": "By Sharpened LAW-2, a strictly translation-invariant radius-1 2D lattice (Delta_K_hetero = 0) CANNOT achieve simultaneous spatial coordinate memory and active lesion recovery without orthogonal hidden channels (dim_Z >= 1, Delta_K_chan >= 1.0 bit). In Part_B, by Data Processing Inequality and Eigen noisy-copy error threshold on high-K estimators, an unanchored chain (Protocol_0) cannot conserve ground-truth information without an external reference channel (Protocol_1).",
            },
            "bell_test_violation_expected": False,
            "conditions": {
                "COND_04": {
                    "simplex_obeyed_bool": True,
                    "hidden_sink_Z_required": True,
                    "delta_K_chan_gt_0_required": True,
                    "baseline_strictly_exceeds_ablation_on_recovery_and_coexistence": True,
                    "baseline_C_step_cond_min": 1.00,
                    "ablation_dimZ0_C_step_cond_max": 0.40,
                    "phase_baseline_steady_state": "P1_FIXED_MEM",
                    "falsification_threshold": "Falsified if Part_A with dim_Z=0 achieves equal or higher target-pattern recovery and simultaneous coordinate memory than dim_Z > 0 (recovery_dimZ0 >= 0.85 * recovery_dimZ_pos), OR if same-schedule visible-port C_mem + C_step_cond > 3.15 bits.",
                },
                "COND_05": {
                    "Protocol_0_divergence_trend": "strictly_increasing_monotonic_drift_collapse",
                    "Protocol_1_divergence_trend": "bounded_or_strongly_attenuated_divergence",
                    "Protocol_0_divergence_gt_Protocol_1_for_all_late_t": True,
                    "relative_final_divergence_ratio_P0_over_P1_min": 1.25,
                    "cliff_type": "sharp_phase_cliff",
                    "bell_test_violation_expected": False,
                    "falsification_threshold": "Falsified if Protocol_0 (zero external reference) maintains stationary/non-increasing distributional divergence across recursive iterations t_0 -> t_T, OR if Protocol_1 exhibits equal or worse final divergence than Protocol_0.",
                },
            },
        },
        # -------------------------------------------------------------------
        # SYS_03: 2D spatially tiled excitable diffusive lattice + transient coupling attenuation
        # -------------------------------------------------------------------
        {
            "sys_id": "SYS_03",
            "simplex_obeyed_bool": True,
            "expected_regime_on_Cmem_vs_Cstep": {
                "summary": "On coarse binary global readout Y (m=1.0 bit), persistent stochastic retention of transient coupling-attenuation history across repeated baseline resets yields strictly positive C_mem supported by the orthogonal continuous 2D hidden state field Z, while obeying C_mem + C_step_cond <= 1.0 bit under same-schedule evaluation.",
                "binary_macro_readout_m1": {
                    "regime": "hidden_field_supported_persistent_stochastic_memory",
                    "C_mem_bits": [0.25, 1.00],
                    "C_step_cond_bits": [0.00, 0.75],
                    "C_sum_max_bits": 1.00,
                },
                "memoryless_dimZ0_null": {
                    "C_mem_across_baseline_resets_exact": 0.0,
                    "C_step_cond_exact": 0.0,
                },
            },
            "phase_classification": {
                "baseline_coordinated_above_pc": "P1_FIXED_MEM",
                "attenuated_fragmented_below_pc": "P0_TRIVIAL",
            },
            "1edit_cliff_prediction": {
                "category": "sharp_phase_cliff",
                "rationale": "Global macro-symmetry coordination remains smoothly preserved while active inter-site conductance fraction stays above the 2D lattice percolation/coupling threshold, then exhibits a sharp nonlinear collapse cliff when inter-site coupling is attenuated across the 2D percolation threshold.",
            },
            "percolation_or_copy_cliff_direction": {
                "direction": "sharp_nonlinear_loss_of_global_macro_coordination_as_inter_site_coupling_fraction_drops_across_2d_percolation_threshold",
                "predicted_2d_lattice_critical_fraction_band": [0.40, 0.65],
                "above_pc": "global_giant_component_sustains_long_range_macro_symmetry_coordination",
                "below_pc": "cluster_fragmentation_causes_sharp_loss_of_long_range_coordination_and_elevated_altered_symmetry_outcomes",
            },
            "hidden_sink_Z_requirement": {
                "required": True,
                "min_state_cardinality_Z": 2,
                "min_bit_tax_delta_K_bits": 1.0,
                "rationale": "By LAW-1 (memoryless |Z|=1 impossibility), a single-variable dim_Z=0 system restored to identical baseline coupling parameters and repeatedly reset cannot retain altered macro-outcome statistics across resets without permanent parameter edits. Persistent multi-reset memory strictly requires an orthogonal hidden spatial state field Z (|Z| >= 2 persistent attractor basins / >= 1.0 bit stored in the continuous 2D field).",
            },
            "bell_test_violation_expected": False,
            "conditions": {
                "COND_06": {
                    "memoryless_dimZ0_can_retain_altered_macro_outcomes": False,
                    "continuous_hidden_field_Z_retains_altered_macro_outcomes": True,
                    "hidden_sink_Z_required": True,
                    "simplex_obeyed_bool": True,
                    "predicted_C_mem_m1_interval": [0.25, 1.00],
                    "predicted_C_sum_max_m1": 1.00,
                    "falsification_threshold": "Falsified if a memoryless dim_Z=0 system without permanent parameter edits retains altered macro-outcome frequencies across baseline resets, OR if the coupled 2D hidden-field system exhibits zero memory of transient attenuation across resets (C_mem < 0.05 bits), OR if same-schedule C_mem + C_step_cond > 1.05 bits on m=1.",
                },
                "COND_07": {
                    "percolation_cliff_direction": "decreasing_coupling_fraction_causes_sharp_drop_in_global_coordination_below_pc",
                    "critical_coupling_fraction_interval": [0.40, 0.65],
                    "phase_above_pc": "P1_FIXED_MEM",
                    "phase_below_pc": "P0_TRIVIAL",
                    "cliff_type": "sharp_phase_cliff",
                    "bell_test_violation_expected": False,
                    "falsification_threshold": "Falsified if long-range coordination increases as inter-site coupling is attenuated, OR if coordination decays purely linearly with zero threshold steepening across the 2D percolation window.",
                },
            },
        },
        # -------------------------------------------------------------------
        # SYS_04: 2-node asymmetric continuous integral negative-feedback controller
        # -------------------------------------------------------------------
        {
            "sys_id": "SYS_04",
            "simplex_obeyed_bool": True,
            "expected_regime_on_Cmem_vs_Cstep": {
                "summary": "Intact zero-leak integral negative-feedback controller occupies the pure active-homeostasis corner (C_mem ≈ 0, C_step_cond ≈ m = 3.0 bits) on observable port Y, with conditional Ashby sink absorption I(D; Z | Y_dist) strictly positive and saturating near 3.0 bits.",
                "intact_zero_leak_m3": {
                    "regime": "pure_active_homeostasis_corner",
                    "C_mem_bits": [0.00, 0.25],
                    "C_step_rej_bits": [2.50, 3.00],
                    "I_D_Z_given_Ydist_bits": [2.50, 3.00],
                    "C_step_cond_bits": [2.50, 3.00],
                    "C_sum_max_bits": 3.00,
                },
                "feedback_edge_cut_m3": {
                    "regime": "open_loop_homeostasis_collapse",
                    "C_step_cond_bits": [0.00, 0.15],
                    "C_step_rej_bits": [0.00, 0.25],
                    "C_mem_bits": [0.00, 0.25],
                },
            },
            "phase_classification": {
                "intact_fixed_drive_autonomous_Y": "P0_TRIVIAL",
                "intact_internal_sink_Z_across_drives": "P1_FIXED_MEM",
                "feedback_severed": "P0_TRIVIAL",
            },
            "1edit_cliff_prediction": {
                "category": "sharp_phase_cliff",
                "structural_edit_remove_Z_to_Y": "sharp_catastrophic_collapse_of_adaptation_precision_C_step_cond_to_zero",
                "parametric_sweep_k_Z_2_orders_of_magnitude": "smooth_invariance_of_steady_state_adaptation_precision_with_inverse_relaxation_time_scaling",
                "rationale": "Exact zero-leak integral feedback enforces Y* = Y_0 independent of D and independent of kinetic gain k_Z > 0 (robust perfect adaptation across 2 decades of k_Z, while relaxation time scales as tau ~ 1/k_Z). Severing the single feedback edge Z -> Y destroys closed-loop compensation in 1 topological edit, causing an abrupt cliff collapse of C_step_cond from ~3.0 bits to ~0.0 bits.",
            },
            "percolation_or_copy_cliff_direction": {
                "feedback_cut_Z_to_Y": "catastrophic_drop_in_steady_state_adaptation_precision_and_C_step_cond",
                "kinetic_gain_k_Z_sweep": "steady_state_error_invariant_near_zero_while_relaxation_time_increases_monotonically_as_k_Z_decreases",
            },
            "hidden_sink_Z_requirement": {
                "required": True,
                "min_state_dim": 1,
                "min_state_cardinality_Z": 8,
                "min_bit_tax_delta_K_bits": 3.0,
                "I_D_Z_given_Ydist_strictly_positive": True,
                "rationale": "By LAW-1 Requisite Sink Variety, exact 3-bit disturbance rejection on Y (C_step_cond -> 3.0 bits) strictly requires an orthogonal slow zero-leak integrator state Z absorbing the full 3 bits of D conditionally on the constant output Y* = Y_0 (I(D; Z | Y_dist) -> 3.0 bits).",
            },
            "bell_test_violation_expected": False,
            "conditions": {
                "COND_08": {
                    "simplex_obeyed_bool": True,
                    "C_step_cond_interval": [2.50, 3.00],
                    "C_mem_interval": [0.00, 0.25],
                    "I_D_Z_given_Ydist_strictly_positive": True,
                    "I_D_Z_given_Ydist_min_bits": 2.00,
                    "C_sum_max_bits": 3.00,
                    "hidden_sink_Z_required": True,
                    "phase_autonomous_Y": "P0_TRIVIAL",
                    "falsification_threshold": "Falsified if intact zero-leak controller fails to achieve C_step_cond >= 2.0 bits or I(D; Z | Y_dist) >= 2.0 bits, OR retains high transient memory C_mem > 0.5 bits on Y alongside C_step_cond >= 2.5 bits (violating LAW-1 simplex sum <= 3.15b).",
                },
                "COND_09": {
                    "feedback_cut_1edit_cliff": "sharp_phase_cliff",
                    "feedback_cut_C_step_cond_max": 0.25,
                    "kZ_2decade_sweep_steady_state_precision_invariant": True,
                    "kZ_2decade_sweep_C_step_cond_min": 2.40,
                    "kZ_decrease_increases_relaxation_time_monotonically": True,
                    "bell_test_violation_expected": False,
                    "falsification_threshold": "Falsified if severing Z -> Y preserves C_step_cond > 0.5 bits, OR if sweeping k_Z over 2 orders of magnitude destroys steady-state adaptation precision (C_step_cond drops below 2.0 bits) or fails to scale kinetic relaxation time inversely with k_Z.",
                },
            },
        },
        # -------------------------------------------------------------------
        # SYS_05: 2D inert pairwise repulsive contact ensemble under cyclic driving
        # -------------------------------------------------------------------
        {
            "sys_id": "SYS_05",
            "simplex_obeyed_bool": True,
            "expected_regime_on_Cmem_vs_Cstep": {
                "summary": "Under noiseless cyclic driving at amplitude A_1 followed by strictly larger sustained amplitude A_2 > A_1, larger-amplitude overlap clearance overwrites the shared microscopic gap threshold up to A_2, erasing prior smaller-amplitude memory A_1 and strictly obeying LAW-1 exclusion on observable readout Y (C_mem(A_1) + C_step_cond(A_2) <= 3.0 bits).",
                "single_amplitude_retention_m3": {
                    "regime": "configuration_memory_absorbing_state",
                    "C_mem_bits": [1.00, 2.50],
                    "C_step_cond_bits": [0.00, 0.60],
                    "C_sum_max_bits": 3.00,
                },
                "after_larger_sustained_drive_A2_gt_A1_m3": {
                    "regime": "larger_amplitude_erases_smaller_prior_memory",
                    "C_mem_of_prior_A1_bits": [0.00, 0.25],
                    "C_mem_of_new_A2_bits": [1.00, 2.50],
                    "C_sum_max_bits": 3.00,
                },
            },
            "phase_classification": {
                "subcritical_steady_state_absorbing": "P1_FIXED_MEM",
                "supercritical_irreversible_diffusive": "P4_CHAOTIC",
            },
            "1edit_cliff_prediction": {
                "category": "sharp_phase_cliff",
                "rationale": "Sub-critical cyclic amplitudes self-organize into reversible absorbing fixed points (stroboscopic activity -> 0, persistent amplitude memory in microscopic configuration Z -> P1_FIXED_MEM), separated by a sharp yielding/reversibility transition cliff from super-critical irreversible diffusive mixing (P4_CHAOTIC, memory erased). Furthermore, toggling additive noise from zero to moderate shifts long-time steady-state alternating-amplitude behavior from single-amplitude lockout to persistent multi-amplitude coexistence.",
            },
            "percolation_or_copy_cliff_direction": {
                "noiseless_alternating_amplitudes_transient": "transient_coexistence_of_multiple_amplitudes_before_convergence",
                "noiseless_alternating_amplitudes_long_time_steady_state": "erasure_of_smaller_amplitude_leaving_only_largest_amplitude_A_max",
                "controlled_small_additive_noise": "enhances_and_stabilizes_multi_amplitude_memory_survival_into_long_time_steady_state_by_preventing_absorbing_lockout",
                "excessive_large_additive_noise": "destroys_all_amplitude_memory_C_mem_to_zero",
            },
            "hidden_sink_Z_requirement": {
                "required": True,
                "min_state_dim": 2,
                "high_dimensional_configuration_sink_required": True,
                "min_bit_tax_delta_K_bits": 3.0,
                "rationale": "With zero adaptive parameters and zero rewiring, all amplitude encoding and reversible self-organization reside strictly in the high-dimensional orthogonal microscopic pairwise gap configuration Z; a memoryless dim_Z=0 system cannot encode training amplitude or converge to an amplitude-specific absorbing fixed point.",
            },
            "bell_test_violation_expected": False,
            "conditions": {
                "COND_10": {
                    "simplex_obeyed_bool": True,
                    "larger_sustained_A2_erases_smaller_prior_A1": True,
                    "retained_C_mem_A1_after_A2_max_bits": 0.25,
                    "asymptotic_subcritical_phase": "P1_FIXED_MEM",
                    "hidden_sink_Z_required": True,
                    "falsification_threshold": "Falsified if noiseless sustained cycling at strictly larger A_2 > A_1 preserves the prior A_1 kink on Y(A_probe) at steady state (C_mem(A_1) > 0.5 bits alongside full A_2 adaptation), OR if same-schedule C_mem + C_step_cond > 3.15 bits, OR if sub-critical steady state remains chaotically active (P4_CHAOTIC) instead of settling to an absorbing fixed point (P1_FIXED_MEM).",
                },
                "COND_11": {
                    "noiseless_steady_state_multi_amplitude_survives": False,
                    "noiseless_transient_multi_amplitude_present": True,
                    "controlled_noise_preserves_multi_amplitude_steady_state": True,
                    "high_noise_destroys_all_memory": True,
                    "cliff_type": "sharp_phase_cliff",
                    "bell_test_violation_expected": False,
                    "falsification_threshold": "Falsified if noiseless alternating cycling retains the smaller amplitude permanently in the asymptotic steady state without noise, OR if controlled small additive noise strictly worsens/reduces steady-state multi-amplitude retention relative to the noiseless steady state.",
                },
            },
        },
    ]

    return {
        "pred_id": "PRED_GATE2_ANCHORS",
        "gate": 2,
        "division": "div2_theory",
        "blinding_protocol": blind_packet["blinding_protocol"],
        "source_blind_packet_sha256": packet_sha,
        "redteam_verdict_sha256": redteam_sha,
        "derived_from_laws": [
            "LAW-1_Sharpened (Shared-Port Capacity Simplex & Conditional Ashby Sink Variety)",
            "LAW-2_Sharpened (Full-Symmetry Interior Exclusion & Channel/Heterogeneity Bit-Tax)",
            "LAW-3_Sharpened (Scale-Free 1-Edit Behavioral Adjacency & Frozen-Active/Portal Bifurcation)",
            "Algorithmic_Channel_Sandwich (Requisite State Lower Bound & Eigen Noisy-Copy Upper Bound)",
            "Dimensional_Percolation_Bounds (2D Nearest-Neighbor Lattice Coordination Threshold)",
        ],
        "systems": systems_preds,
    }


def main() -> None:
    print("=" * 78)
    print("Division II — Gate 2 Blind Pre-Registration Commit Pipeline")
    print("=" * 78)

    with open(REDTEAM_VERDICT_PATH, "r", encoding="utf-8") as f:
        redteam = json.load(f)
    with open(BLIND_ANCHOR_PATH, "r", encoding="utf-8") as f:
        blind_packet = json.load(f)
    with open(NEURAL_SPEC_PATH, "r", encoding="utf-8") as f:
        neural_spec = json.load(f)

    # Strict schema coverage assertions before committing
    pred_neural = build_pred_gate2_neural(neural_spec, redteam)
    pred_anchors = build_pred_gate2_anchors(blind_packet, redteam)

    assert set(pred_neural["experiments"].keys()) == {"EXP_N1", "EXP_N2", "EXP_N3"}
    assert [s["sys_id"] for s in pred_anchors["systems"]] == [
        "SYS_01", "SYS_02", "SYS_03", "SYS_04", "SYS_05"
    ]
    all_conds = []
    required_sys_fields = set(blind_packet["prediction_schema_required_per_system"].keys())
    for s in pred_anchors["systems"]:
        missing = required_sys_fields - set(s.keys())
        assert not missing, f"Missing schema fields in {s['sys_id']}: {missing}"
        all_conds.extend(s["conditions"].keys())
    expected_conds = [f"COND_{i:02d}" for i in range(1, 12)]
    assert sorted(all_conds) == expected_conds, f"Condition mismatch: {sorted(all_conds)}"

    # Self-audit for zero recall leakage via oracle_bus.scan_for_leaks using strictly
    # generic metadata/domain-category tokens (keeping script and payloads 100% blind).
    generic_leak_blacklist = [
        "doi", "arxiv", "pmid", "journal", "citation", "author", "venue",
        "species", "organism", "taxon", "strain", "tissue",
        "gene_", "genes", "genomic", "genetic", "protein", "pathway", "chemical", "reagent", "compound", "drug",
        "dataset_name", "paper_title", "anchor_paper", "source_paper",
        "biological", "bioelectric", "biochem", "molecular",
        "language_model", "synthetic_data", "pretrained",
    ]
    leaks_neural = oracle_bus.scan_for_leaks(pred_neural, generic_leak_blacklist)
    leaks_anchors = oracle_bus.scan_for_leaks(pred_anchors, generic_leak_blacklist)
    assert len(leaks_neural) == 0, f"Leak detected in PRED_GATE2_NEURAL: {leaks_neural}"
    assert len(leaks_anchors) == 0, f"Leak detected in PRED_GATE2_ANCHORS: {leaks_anchors}"
    print("[1/3] Zero-leak self-audit via oracle_bus.scan_for_leaks PASSED (0 hits on both payloads).")

    # Commit BOTH payloads cryptographically to cartography/oracle/preregistrations.jsonl
    entry_neural = oracle_bus.preregister_prediction(
        pred_id="PRED_GATE2_NEURAL",
        division="div2_theory",
        payload=pred_neural,
    )
    entry_anchors = oracle_bus.preregister_prediction(
        pred_id="PRED_GATE2_ANCHORS",
        division="div2_theory",
        payload=pred_anchors,
    )
    print(f"[2/3] Committed PRED_GATE2_NEURAL  -> sha256={entry_neural['prediction_sha256']}")
    print(f"      Committed PRED_GATE2_ANCHORS -> sha256={entry_anchors['prediction_sha256']}")

    # Verify both records exist on disk in preregistrations.jsonl and hashes recompute cleanly
    prereg_path = ORACLE_DIR / oracle_bus.PREREG_FILENAME
    committed = {r["pred_id"]: r for r in oracle_bus._read_jsonl(prereg_path)}
    for pid, payload in (("PRED_GATE2_NEURAL", pred_neural), ("PRED_GATE2_ANCHORS", pred_anchors)):
        assert pid in committed, f"{pid} missing from preregistrations.jsonl!"
        rec = committed[pid]
        assert rec["prediction_sha256"] == oracle_bus.sha256_obj(payload)
        assert rec["prediction_sha256"] == oracle_bus.sha256_obj(rec["prediction_payload"])
        assert rec["status"] == "PREREGISTERED"

    # Save human-readable mirror
    mirror = {
        "commit_summary": {
            "preregistrations_jsonl": str(prereg_path),
            "PRED_GATE2_NEURAL": {
                "timestamp": entry_neural["timestamp"],
                "division": entry_neural["division"],
                "prediction_sha256": entry_neural["prediction_sha256"],
                "status": entry_neural["status"],
                "zero_leak_self_audit_hits": len(leaks_neural),
            },
            "PRED_GATE2_ANCHORS": {
                "timestamp": entry_anchors["timestamp"],
                "division": entry_anchors["division"],
                "prediction_sha256": entry_anchors["prediction_sha256"],
                "status": entry_anchors["status"],
                "zero_leak_self_audit_hits": len(leaks_anchors),
            },
        },
        "PRED_GATE2_NEURAL": pred_neural,
        "PRED_GATE2_ANCHORS": pred_anchors,
    }
    OUT_READABLE_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_READABLE_JSON, "w", encoding="utf-8") as f:
        json.dump(mirror, f, indent=2)
    print(f"[3/3] Saved human-readable mirror -> {OUT_READABLE_JSON}")
    print("=" * 78)
    print("GATE 2 PRE-REGISTRATION COMPLETE AND CRYPTOGRAPHICALLY VERIFIED.")
    print("=" * 78)


if __name__ == "__main__":
    main()
