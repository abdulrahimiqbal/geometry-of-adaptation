#!/usr/bin/env python3
"""
Project Cartography — Division II (Universal Info Theory & Formal Proofs)
Gate 5 Cryptographic Pre-Registration Commit Script (Strictly Prospective)

Derives, Z3-verifies, and cryptographically commits `PRED_GATE5_LLM_SCALEUP`
via `cartography/oracle/oracle_bus.py` (`preregister_prediction`) into
`cartography/oracle/preregistrations.jsonl` BEFORE Div IV runs ANY Gate 5
Modal GPU experiment:

  1. `G5_1A_QWEN05B_D13_STATE`       — Qwen/Qwen2.5-0.5B (494M, RoPE/RMSNorm/SwiGLU/GQA, N=5) on D13_STATE
  2. `G5_1B_QWEN05B_INCONTEXT_VARBIND` — Qwen/Qwen2.5-0.5B (494M, same P1 checkpoints, N=5) on BRAND-NEW non-modular INCONTEXT_VARBIND
  3. `G5_2_QWEN15B_BILLION`          — Qwen/Qwen2.5-1.5B (1.54B params, A100-80GB, N=3) + Pooled Qwen N=8 (256 exact flips)
  4. `G5_3_PYTHIA160M_CONVERGED`     — EleutherAI/pythia-160m (162M, N=5, T_steps=320 converged + NORM_MATCHED_RAND_SNP)
  5. `G5_META_MULTI_ARCH_POOLED`     — Grand 4-Family Pooled Meta-Test (gpt2 124M + pythia-160m + Qwen2.5-0.5B + Qwen2.5-1.5B, N=18, 262,144 exact flips) + Strictly Prospective Gate-5-Only Pools (N=13 & N=18)

Machine-checked formal basis (Zero prose-only theorems):
  - Links cryptographically to Gate 4 Z3-verified `Theorem G4.1(C)` artifact
    (`cartography/gate4/theory/gate4_theory_results.json`).
  - Runs fresh Gate 5 Z3 (`QF_NRA`) proofs extending `Theorem G4.1(C)` to:
      * Hidden-width scale-up coherent-vs-isotropic separation amplification (`d = 768 -> 896 -> 1536`)
      * Universal Selective Shrink-and-Perturb (`SNP`) Interaction Law in BOTH
        saturated-gate (`0 < g(m) <= g(alpha*m)`) AND non-saturated cross-entropy
        (`d/dm Delta_SNP_CE(m; 1/2) >= 7/16 > 0`) regimes
      * SwiGLU multiplicative gate-value contraction amplification (`1 - alpha^2 = 3/4 > 1 - alpha = 1/2`)
      * Exact combinatorial paired sign-flip permutation power across `N in {3, 5, 8, 13, 18}`.

Also saves human-readable mirror:
  - `/Users/rahim/Downloads/control-leverage-probe/cartography/gate5/gate5_preregistered_predictions.json`
and registers both script and readable JSON mirror in `cartography/oracle/ledger.jsonl`
followed by `oracle_bus.verify_ledger()`.

Supports `--dry-run` for full Z3 + schema + cryptographic validation prior to commit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import z3

THIS_DIR = Path(__file__).resolve().parent
CARTO_DIR = THIS_DIR.parent
ORACLE_DIR = CARTO_DIR / "oracle"
GATE4_THEORY_RESULTS_PATH = CARTO_DIR / "gate4" / "theory" / "gate4_theory_results.json"
GATE4_LLM_RESULTS_PATH = CARTO_DIR / "gate4" / "modal_llm" / "llm_memory_trap_results.json"
GATE4_REDTEAM_VERDICT_PATH = CARTO_DIR / "redteam" / "gate4_redteam_verdict.json"
OUT_READABLE_JSON = THIS_DIR / "gate5_preregistered_predictions.json"

if str(ORACLE_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLE_DIR))

import oracle_bus  # noqa: E402


# ===========================================================================
# 1. Exact Closed-Form Escape Integrals & Gate 5 Z3 Scale-Up Proofs
# ===========================================================================


def _t_sat_closed_form(gamma0: float) -> float:
    """Exact escape time T_sat(gamma0 -> 0; lambda=0) for L(w)=0.5*(tanh(w)+1)^2."""
    return (
        math.exp(2.0 * gamma0) / 16.0
        + 0.375 * gamma0
        + 5.0 / 32.0
        - (3.0 / 16.0) * math.exp(-2.0 * gamma0)
        - (1.0 / 32.0) * math.exp(-4.0 * gamma0)
    )


def _t_ce_to_zero_closed_form(gamma0: float) -> float:
    """Exact escape time T_CE(gamma0 -> 0; lambda=0) for L_CE(m)=log(1+e^m), g_CE(m)=sigma(m)."""
    return gamma0 + 1.0 - math.exp(-gamma0)


def verify_gate5_scaleup_theory() -> Tuple[Dict[str, Any], float]:
    """
    Machine-check Gate 5 formal extensions of Theorem G4.1(C) in Z3 (NRA)
    and exact closed-form arithmetic + exact paired sign-flip combinatorics.
    """
    t0 = time.perf_counter()

    # -----------------------------------------------------------------------
    # Proof G5_T1: Hidden-Width Scale-Up Coherent-vs-Isotropic Amplification
    # For any R > 0, coherent rank r >= 1, and increasing hidden widths d2 > d1 > r:
    #   (i)  Isotropic variance per axis strictly shrinks: R^2 / d2 < R^2 / d1
    #   (ii) Vector-mode separation ratio^2 strictly grows: d2 / r > d1 / r
    #   (iii) Matrix-mode separation ratio^2 strictly grows: d2^2 / r > d1^2 / r
    # -----------------------------------------------------------------------
    R, r, d1, d2 = z3.Reals("R r d1 d2")
    s_t1 = z3.Solver()
    s_t1.add(R > 0, r >= 1, d1 > r, d2 > d1)
    s_t1.add(
        z3.Or(
            (R * R) / d2 >= (R * R) / d1,
            d2 / r <= d1 / r,
            (d2 * d2) / r <= (d1 * d1) / r,
        )
    )
    assert str(s_t1.check()) == "unsat", "G5_T1 width scale-up amplification failed!"

    # -----------------------------------------------------------------------
    # Proof G5_T2a: Universal Selective Shrink-and-Perturb (SNP) Interaction
    # Saturated / Non-Increasing Gradient Regime (0 < g(m) <= g(alpha*m)):
    #   For ALL alpha in (0, 1) and ALL 0 < g_m <= g_am:
    #     d/dm Delta_SNP(m; alpha) = 1/g_m - alpha/g_am > 0
    #   Hence Delta_SNP(m_P1; alpha) - Delta_SNP(m_rand; alpha) > 0 for all m_P1 > m_rand >= 0!
    # -----------------------------------------------------------------------
    alpha, g_m, g_am = z3.Reals("alpha g_m g_am")
    s_t2a = z3.Solver()
    s_t2a.add(alpha > 0, alpha < 1, g_m > 0, g_am >= g_m)
    s_t2a.add((1 / g_m) - (alpha / g_am) <= 0)
    assert str(s_t2a.check()) == "unsat", "G5_T2a saturated selective SNP proof failed!"

    # -----------------------------------------------------------------------
    # Proof G5_T2b: Universal Selective SNP Interaction in Cross-Entropy Regime
    # Even when g_CE(m) = sigma(m) is NON-SATURATED (increasing in m > 0),
    # at Gate 5's exact SNP contraction alpha = 1/2 (u = exp(-m/2) in (0, 1)):
    #   d/dm Delta_SNP_CE(m; 1/2) = 1/2 - (1/2)*u + u^2 = (u - 1/4)^2 + 7/16 >= 7/16 > 0!
    # Prove in Z3 NRA that BOTH (<= 0) AND (< 7/16) are PROVED_UNSAT for ALL u in (0, 1),
    # establishing Delta_SNP_CE(m_P1; 1/2) - Delta_SNP_CE(m_rand; 1/2) >= (7/16)*(m_P1 - m_rand)!
    # -----------------------------------------------------------------------
    u = z3.Real("u")
    deriv_ce_half = z3.Q(1, 2) - z3.Q(1, 2) * u + u * u
    s_t2b_pos = z3.Solver()
    s_t2b_pos.add(u > 0, u < 1, deriv_ce_half <= 0)
    assert str(s_t2b_pos.check()) == "unsat", "G5_T2b CE SNP positivity failed!"

    s_t2b_lb = z3.Solver()
    s_t2b_lb.add(u > 0, u < 1, deriv_ce_half < z3.Q(7, 16))
    assert str(s_t2b_lb.check()) == "unsat", "G5_T2b CE SNP 7/16 lower bound failed!"

    # Also verify exact tightness witness at u = 1/4
    s_t2b_tight = z3.Solver()
    s_t2b_tight.add(u > 0, u < 1, deriv_ce_half == z3.Q(7, 16))
    assert str(s_t2b_tight.check()) == "sat", "G5_T2b CE SNP 7/16 tightness witness failed!"

    # -----------------------------------------------------------------------
    # Proof G5_T3: SwiGLU Multiplicative Gate-Value Contraction Lemma (Qwen2.5)
    # In SwiGLU MLP blocks y(x) = SiLU(x*W_g) * (x*W_u), contracting coherent
    # antagonistic deltas on BOTH gate and up projections by alpha in (0, 1)
    # yields multiplicative fractional contraction (1 - alpha^2) > (1 - alpha) > 0,
    # strictly amplifying selective SNP interaction excess on structured P1 vs rand:
    #   (1 - alpha^2)*(m_p1^2 - m_rnd^2) > (1 - alpha)*(m_p1^2 - m_rnd^2) > 0
    #   for ALL alpha in (0, 1) and ALL m_p1 > m_rnd >= 0.
    # -----------------------------------------------------------------------
    a_sw, mp1, mrnd = z3.Reals("a_sw mp1 mrnd")
    s_t3 = z3.Solver()
    s_t3.add(a_sw > 0, a_sw < 1, mp1 > mrnd, mrnd >= 0)
    diff_sq = mp1 * mp1 - mrnd * mrnd
    s_t3.add(
        z3.Or(
            (1 - a_sw * a_sw) * diff_sq <= (1 - a_sw) * diff_sq,
            (1 - a_sw) * diff_sq <= 0,
        )
    )
    assert str(s_t3.check()) == "unsat", "G5_T3 SwiGLU contraction proof failed!"

    # -----------------------------------------------------------------------
    # Exact Closed-Form Quantitative Table Across Gate 5 LLM Hidden Widths
    # d = 768 (gpt2 / pythia-160m), 896 (Qwen2.5-0.5B), 1536 (Qwen2.5-1.5B)
    # -----------------------------------------------------------------------
    scaleup_table: List[Dict[str, Any]] = []
    for model_label, dim_d in (
        ("gpt2_and_pythia160m", 768),
        ("Qwen2.5-0.5B", 896),
        ("Qwen2.5-1.5B", 1536),
    ):
        for gamma0 in (2.0, 3.0, 4.0):
            g_rand = gamma0 / math.sqrt(dim_d)
            # Saturated gate escape & alpha=0.5 SNP selective interaction
            t0_sat_p1 = _t_sat_closed_form(gamma0)
            t0_sat_rn = _t_sat_closed_form(g_rand)
            snp_sat_p1 = t0_sat_p1 - _t_sat_closed_form(0.5 * gamma0)
            snp_sat_rn = t0_sat_rn - _t_sat_closed_form(0.5 * g_rand)
            inter_sat = snp_sat_p1 - snp_sat_rn

            # Cross-entropy logit-margin escape & alpha=0.5 SNP selective interaction
            t0_ce_p1 = _t_ce_to_zero_closed_form(gamma0)
            t0_ce_rn = _t_ce_to_zero_closed_form(g_rand)
            snp_ce_p1 = t0_ce_p1 - _t_ce_to_zero_closed_form(0.5 * gamma0)
            snp_ce_rn = t0_ce_rn - _t_ce_to_zero_closed_form(0.5 * g_rand)
            inter_ce = snp_ce_p1 - snp_ce_rn
            ce_lb = (7.0 / 16.0) * (gamma0 - g_rand)

            assert t0_sat_p1 > t0_sat_rn and t0_ce_p1 > t0_ce_rn
            assert inter_sat > 0.0
            assert inter_ce >= ce_lb - 1e-12 and inter_ce > 0.0

            scaleup_table.append(
                {
                    "architecture_group": model_label,
                    "hidden_dim_d": dim_d,
                    "gamma0": gamma0,
                    "g_rand_vec_rms": round(g_rand, 5),
                    "coherent_over_rand_vec_ratio": round(math.sqrt(dim_d), 3),
                    "sat_T0_P1": round(t0_sat_p1, 4),
                    "sat_T0_rand": round(t0_sat_rn, 4),
                    "sat_SnP_interaction_excess": round(inter_sat, 4),
                    "ce_T0_P1": round(t0_ce_p1, 4),
                    "ce_T0_rand": round(t0_ce_rn, 4),
                    "ce_SnP_interaction_excess": round(inter_ce, 4),
                    "ce_universal_7_16_lower_bound": round(ce_lb, 4),
                }
            )

    # -----------------------------------------------------------------------
    # Exact Combinatorial Paired Sign-Flip Permutation Power Audit
    # N in {3 (Qwen-1.5B), 5 (Qwen-0.5B / Pythia), 8 (Qwen pool),
    #       13 (Gate-5 D13 pool), 18 (Grand 4-family & Gate-5 all-suite pools)}
    # -----------------------------------------------------------------------
    sign_flip_power: Dict[str, Any] = {}
    for n_pairs, role in (
        (3, "G5_2_Qwen15B_single_suite"),
        (5, "G5_1A_G5_1B_G5_3_single_suites"),
        (8, "Pooled_Qwen05B_plus_Qwen15B_D13"),
        (13, "Prospective_G5_only_D13_3family_pool"),
        (18, "Grand_4family_D13_pool_and_G5_all_suites_pool"),
    ):
        total_flips = 1 << n_pairs
        min_p_1s = 1.0 / total_flips
        min_p_2s = 2.0 / total_flips
        second_p_1s = 2.0 / total_flips
        second_p_2s = 4.0 / total_flips
        sign_flip_power[f"N_{n_pairs}"] = {
            "n_pairs": n_pairs,
            "role": role,
            "exact_sign_flips": total_flips,
            "min_achievable_p_1s": round(min_p_1s, 8),
            "min_achievable_p_2s": round(min_p_2s, 8),
            "second_best_p_1s_if_1_tiny_discordant": round(second_p_1s, 8),
            "second_best_p_2s_if_1_tiny_discordant": round(second_p_2s, 8),
            "can_reach_p1s_lt_0_05": min_p_1s < 0.05,
            "can_reach_p2s_lt_0_01": min_p_2s < 0.01,
            "can_reach_p2s_lt_0_005": min_p_2s < 0.005,
            "can_reach_p2s_lt_0_001": min_p_2s < 0.001,
        }

    # Verify our exact power assertions
    assert sign_flip_power["N_3"]["can_reach_p1s_lt_0_05"] is False  # 1/8 = 0.125
    assert sign_flip_power["N_5"]["min_achievable_p_1s"] == 0.03125
    assert sign_flip_power["N_8"]["min_achievable_p_2s"] == 0.0078125  # < 0.01 (requires 8/8)
    assert sign_flip_power["N_13"]["can_reach_p2s_lt_0_001"] is True  # 2/8192 = 0.00024414
    assert sign_flip_power["N_18"]["can_reach_p2s_lt_0_001"] is True  # 2/262144 = 7.63e-6

    elapsed_sec = round(time.perf_counter() - t0, 4)
    return (
        {
            "z3_version": z3.get_version_string(),
            "z3_nra_proofs": {
                "G5_T1_width_scaleup_projection_amplification": "PROVED_UNSAT",
                "G5_T2a_universal_selective_snp_saturated_gate": "PROVED_UNSAT",
                "G5_T2b_universal_selective_snp_ce_alpha_half_pos": "PROVED_UNSAT",
                "G5_T2b_universal_selective_snp_ce_alpha_half_lb_7_16": "PROVED_UNSAT",
                "G5_T2b_universal_selective_snp_ce_alpha_half_tight_witness": "WITNESS_SAT",
                "G5_T3_swiglu_multiplicative_gate_value_contraction": "PROVED_UNSAT",
            },
            "scaleup_closed_form_table": scaleup_table,
            "exact_sign_flip_combinatorics": sign_flip_power,
            "all_assertions_passed": True,
        },
        elapsed_sec,
    )


# ===========================================================================
# 2. Construct Strictly Prospective Gate 5 Prediction Payload
# ===========================================================================


def build_pred_gate5_llm_scaleup(
    g4_theory_sha: str,
    g4_llm_sha: str,
    g4_rt_sha: str,
    g5_theory_verification: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Build `PRED_GATE5_LLM_SCALEUP` strictly prospectively before Div IV executes
    any Gate 5 Modal GPU suite.
    """
    matched_arms_6 = [
        "PRETRAINED_BASE",
        "MEMORIZED_P1",
        "NORM_MATCHED_DELTA_RAND",
        "PERM_DELTA_P1",
        "MEMORIZED_P1_SNP",
        "NORM_MATCHED_RAND_SNP",
    ]

    return {
        "pred_id": "PRED_GATE5_LLM_SCALEUP",
        "gate": 5,
        "division": "div2_theory",
        "test_suite": "Gate5_BillionParam_ModernArch_MultiTask_And_Converged_LLM_MemoryTrap",
        "strictly_prospective_prior_to_gate5_gpu_execution": True,
        "provenance_anchors": {
            "gate4_theory_artifact": str(GATE4_THEORY_RESULTS_PATH),
            "gate4_theory_sha256": g4_theory_sha,
            "gate4_gpt2_G4_3_artifact": str(GATE4_LLM_RESULTS_PATH),
            "gate4_gpt2_G4_3_sha256": g4_llm_sha,
            "gate4_gpt2_G4_RT1_artifact": str(GATE4_REDTEAM_VERDICT_PATH),
            "gate4_gpt2_G4_RT1_sha256": g4_rt_sha,
        },
        "derived_from_laws": [
            "Theorem_G4.1C (Continuous Gradient-Flow Escape-Action Barrier: structured P1 subspace antagonism vs O(1/sqrt(d)) isotropic Frobenius-norm-matched dispersion; exact positive selective Shrink-and-Perturb rescue interaction excess > 0)",
            "Gate5_Z3_Extension_G5_T1 (Hidden-Width Scale-Up Amplification: increasing d=768->896->1536 strictly increases coherent-to-isotropic separation ratio sqrt(d/r) & d/sqrt(r), independent of LayerNorm vs RMSNorm or abs-pos vs RoPE)",
            "Gate5_Z3_Extension_G5_T2 (Universal Selective SNP Interaction Law: PROVED_UNSAT for non-positive derivative in BOTH saturated-gate regime [all alpha in (0,1)] AND non-saturated cross-entropy regime [exact universal lower bound >= (7/16)*(m_P1 - m_rand) at alpha=0.5])",
            "Gate5_Z3_Extension_G5_T3 (SwiGLU Multiplicative Gate-Value Contraction Lemma: contracting both gate & up deltas by alpha=0.5 gives 1-alpha^2 = 75% multiplicative barrier reduction vs 50% linear)",
            "LAW-1_SharedPort_Erasure_Prerequisite (Full-weight escape to dynamic P2 >= 0.80 under shared-port weights requires erasing static P1 memorization recall >= 50%)",
        ],
        "epistemic_partition": {
            "class_A_universal_mathematical_theorems": [
                "Theorem G4.1(C) (Gate 4 Z3 NRA) + Gate 5 Z3 NRA extensions G5_T1, G5_T2a, G5_T2b, G5_T3.",
                "Exact finite-sample paired sign-flip permutation bounds at N in {3, 5, 8, 13, 18}.",
            ],
            "class_B_falsifiable_empirical_hypotheses": [
                "Modern RoPE + RMSNorm + SwiGLU + GQA open-weight LLMs (Qwen2.5-0.5B 494M, Qwen2.5-1.5B 1.54B) remain in the structured antagonistic-subspace regime rather than routing around P1 via orthogonal residual detours.",
                "The LLM Memory Trap and Selective SNP Interaction generalize beyond modular arithmetic (D13_STATE) to non-modular dynamic in-context register variable binding (INCONTEXT_VARBIND).",
                "Extending EleutherAI/pythia-160m from underpowered T=200 to converged T=320 resolves Gate 4's underconvergence caveat and reveals statistically significant P1 < RAND trap and positive selective SNP interaction.",
            ],
            "class_C_architecture_and_scale_boundaries": [
                "Exact convergence horizon T_steps (200 on gpt2 vs 320 on pythia-160m), bf16/fp32 layerwise Frobenius tolerance (<= 1e-4), and exact per-architecture effect magnitudes.",
                "Explicitly honors Gate 4 DEAD_ENDS: gradual anchored WD rescue (H_GATE4_LLM_DIRECT_ANCHORED_WD_RESCUE) and unswitched active-adapter LoRA (H_GATE4_LLM_UNSWITCHED_LORA_JOINT_P1_P2_BYPASS) remain KILLED and are excluded from Gate 5.",
            ],
        },
        "formal_z3_verification": g5_theory_verification,
        "shared_protocol_and_mandatory_controls": {
            "phase1_static_memorization_lock": {
                "task": "Incompressible 256-entry static key-value lookup table (16 balanced classes)",
                "weight_decay": 0.0,
                "required_min_P1_recall_before_P2": 0.98,
            },
            "six_matched_arms_per_task": matched_arms_6,
            "matched_training_invariants": {
                "identical_P2_batches_per_seed": True,
                "identical_LR_and_T_steps_per_suite": True,
                "snp_contraction_alpha": 0.5,
                "selective_snp_interaction_formula": (
                    "(MEMORIZED_P1_SNP - MEMORIZED_P1) - "
                    "(NORM_MATCHED_RAND_SNP - NORM_MATCHED_DELTA_RAND)"
                ),
            },
            "dead_rock_zero_head_control": {
                "models_required": [
                    "Qwen/Qwen2.5-0.5B",
                    "Qwen/Qwen2.5-1.5B",
                    "EleutherAI/pythia-160m",
                ],
                "C_mem_max_bits": 1e-9,
                "C_step_cond_max_bits": 1e-9,
                "C_equi_max_bits": 1e-9,
                "exact_zero_bits_required": True,
                "exact_chance_checks": {
                    "P1_16way_expected": 0.0625,
                    "D13_STATE_13way_expected": round(1.0 / 13.0, 6),
                    "INCONTEXT_VARBIND_16way_expected": 0.0625,
                    "chance_abs_tol": 0.015,
                    "full_vocab_acc_max": 1e-9,
                },
            },
            "layerwise_frobenius_norm_matching": {
                "NORM_MATCHED_DELTA_RAND_max_rel_err_delta_F": 1e-4,
                "NORM_MATCHED_DELTA_RAND_max_rel_err_W_F": 1e-4,
                "PERM_DELTA_P1_max_rel_err_delta_F": 1e-4,
                "precision_context": "bf16/fp32",
                "step0_P1_recall_destroyed_to_chance_full_vocab_max": 0.02,
            },
            "primary_metrics": [
                "full_auc",
                "early_auc_50pct",
                "steps_to_80",
            ],
            "p2_escape_accuracy_threshold": 0.80,
            "exact_statistical_test": "exact_paired_sign_flip_permutation_test",
        },
        "experiments": {
            "G5_1A_QWEN05B_D13_STATE": {
                "suite_id": "G5_1_QWEN05B_MULTITASK",
                "task_slot": "Task_A_D13_STATE",
                "model": "Qwen/Qwen2.5-0.5B",
                "approx_params": 494000000,
                "hidden_dim_d": 896,
                "architecture_features": ["RoPE", "RMSNorm", "SwiGLU", "GQA"],
                "seeds": [101, 202, 303, 404, 505],
                "n_seeds": 5,
                "exact_sign_flips": 32,
                "p2_task": "Non-abelian D_13 (mod 13) 3-step state tracking + 4 random-position distractors (13-way held-out test)",
                "arms": matched_arms_6,
                "predictions": {
                    "G5_1A_a_structured_memory_trap_vs_baselines": {
                        "MEMORIZED_P1_worse_than_PRETRAINED_BASE": True,
                        "MEMORIZED_P1_worse_than_NORM_MATCHED_DELTA_RAND": True,
                        "MEMORIZED_P1_worse_than_PERM_DELTA_P1": True,
                        "primary_metrics_any_passing": ["full_auc", "early_auc_50pct", "steps_to_80"],
                        "p_one_sided_max": 0.05,
                        "exact_5_of_5_p_one_sided": 0.03125,
                        "or_min_concordant_seeds_out_of_5": 4,
                        "and_if_4_of_5_mean_full_auc_diff_max": -0.02,
                        "point_forecast_concordant_seeds": 5,
                    },
                    "G5_1A_b_selective_snp_interaction": {
                        "interaction_gt_0": True,
                        "primary_metrics_any_passing": ["full_auc", "early_auc_50pct", "steps_to_80"],
                        "p_greater_max": 0.05,
                        "exact_5_of_5_p_greater": 0.03125,
                        "or_min_concordant_seeds_out_of_5": 4,
                        "and_if_4_of_5_mean_full_auc_interaction_min": 0.02,
                        "direct_snp_rescue_P1_SNP_gt_P1_min_seeds": 4,
                        "point_forecast_concordant_seeds": 5,
                    },
                    "G5_1A_c_full_weight_p1_erasure_at_p2_80": {
                        "min_relative_p1_recall_drop": 0.50,
                        "min_fraction_escaped_runs_erasing_ge_50pct": 0.80,
                        "point_forecast_fraction": 1.00,
                    },
                },
                "falsification_trigger": (
                    "FALSIFIED on G5_1A (modern RoPE/RMSNorm/SwiGLU 0.5B architecture escapes the D13 Memory Trap!) if "
                    "(1) MEMORIZED_P1 fails to underperform NORM_MATCHED_DELTA_RAND (neither p_less < 0.05 nor >=4/5 seeds "
                    "with mean full_auc diff <= -0.02 across full_auc/early_auc_50pct/steps_to_80), OR "
                    "(2) MEMORIZED_P1 fails to underperform PERM_DELTA_P1 under the same criterion, OR "
                    "(3) selective SNP interaction (P1_SNP - P1) - (RAND_SNP - RAND) fails to be positive "
                    "(neither p_greater < 0.05 nor >=4/5 seeds with mean interaction >= +0.02), OR "
                    "(4) < 80% of escaped full-weight P1 runs (P2 >= 0.80) shed >= 50% of verbatim P1 recall."
                ),
            },
            "G5_1B_QWEN05B_INCONTEXT_VARBIND": {
                "suite_id": "G5_1_QWEN05B_MULTITASK",
                "task_slot": "Task_B_INCONTEXT_VARBIND",
                "model": "Qwen/Qwen2.5-0.5B",
                "approx_params": 494000000,
                "hidden_dim_d": 896,
                "same_p1_checkpoints_as_G5_1A": True,
                "seeds": [101, 202, 303, 404, 505],
                "n_seeds": 5,
                "exact_sign_flips": 32,
                "p2_task": (
                    "BRAND-NEW NON-MODULAR TASK: Dynamic In-Context Variable Binding & Conditional Overwrite under Distractors "
                    "(4 dynamic register variables R0..R3 assigned values 0..15, 2 conditional copy/swap/overwrite rules "
                    "interleaved with random irrelevant distractor assignments, querying final value of target register "
                    "on strictly unseen held-out test combinations; 16-way chance = 0.0625)."
                ),
                "arms": matched_arms_6,
                "predictions": {
                    "G5_1B_a_task_generality_trap_vs_controls": {
                        "MEMORIZED_P1_worse_than_NORM_MATCHED_DELTA_RAND": True,
                        "MEMORIZED_P1_worse_than_PERM_DELTA_P1": True,
                        "MEMORIZED_P1_worse_than_PRETRAINED_BASE": True,
                        "primary_metrics_any_passing": ["full_auc", "early_auc_50pct", "steps_to_80"],
                        "p_one_sided_max": 0.05,
                        "exact_5_of_5_p_one_sided": 0.03125,
                        "or_min_concordant_seeds_out_of_5": 4,
                        "and_if_4_of_5_mean_full_auc_diff_max": -0.02,
                        "point_forecast_concordant_seeds": 5,
                    },
                    "G5_1B_b_task_generality_selective_snp_interaction": {
                        "interaction_gt_0": True,
                        "primary_metrics_any_passing": ["full_auc", "early_auc_50pct", "steps_to_80"],
                        "p_greater_max": 0.05,
                        "exact_5_of_5_p_greater": 0.03125,
                        "or_min_concordant_seeds_out_of_5": 4,
                        "and_if_4_of_5_mean_full_auc_interaction_min": 0.02,
                        "point_forecast_concordant_seeds": 5,
                    },
                    "G5_1B_c_full_weight_p1_erasure_at_p2_80": {
                        "min_relative_p1_recall_drop": 0.50,
                        "min_fraction_escaped_runs_erasing_ge_50pct": 0.80,
                        "point_forecast_fraction": 1.00,
                    },
                },
                "falsification_trigger": (
                    "FALSIFIED (CROSS-TASK GENERALITY KILLED — Memory Trap restricted to modular arithmetic only!) if "
                    "INCONTEXT_VARBIND shows NO trap against NORM_MATCHED_DELTA_RAND (fails both p_less < 0.05 AND "
                    ">=4/5 seeds with mean full_auc diff <= -0.02 across full_auc/early_auc_50pct/steps_to_80), OR "
                    "shows NO trap against PERM_DELTA_P1, OR shows non-positive selective SNP interaction "
                    "(fails both p_greater < 0.05 AND >=4/5 seeds with mean interaction >= +0.02)."
                ),
            },
            "G5_2_QWEN15B_BILLION": {
                "suite_id": "G5_2_QWEN15B_BILLION",
                "model": "Qwen/Qwen2.5-1.5B",
                "approx_params": 1540000000,
                "hidden_dim_d": 1536,
                "architecture_features": ["RoPE", "RMSNorm", "SwiGLU", "GQA", "bf16_grad_ckpt"],
                "hardware": "Modal A100-80GB",
                "seeds": [101, 202, 303],
                "n_seeds": 3,
                "exact_sign_flips": 8,
                "note_N3_combinatorics": (
                    "At N=3 (2^3=8 flips), min achievable p_1s=0.125 and p_2s=0.250; hence single-model criteria use "
                    "3/3 concordance OR |mean_diff| >= 0.02, while formal p_2s < 0.01 significance is tested on the "
                    "pooled Qwen2.5-0.5B + Qwen2.5-1.5B family (N=8, exact 256 flips) and Grand N=18 meta-test."
                ),
                "primary_p2_task": "D13_STATE",
                "optional_secondary_p2_task_if_within_timeout": "INCONTEXT_VARBIND",
                "arms": matched_arms_6,
                "predictions": {
                    "G5_2_a_billion_scale_trap_vs_controls": {
                        "MEMORIZED_P1_lt_NORM_MATCHED_DELTA_RAND": {
                            "concordant_seeds_required_or_effect": 3,
                            "or_mean_full_auc_diff_max": -0.02,
                            "min_concordant_if_effect_fallback": 2,
                            "exact_3_of_3_p_less": 0.125,
                        },
                        "MEMORIZED_P1_lt_PERM_DELTA_P1": {
                            "concordant_seeds_required_or_effect": 3,
                            "or_mean_full_auc_diff_max": -0.02,
                            "min_concordant_if_effect_fallback": 2,
                            "exact_3_of_3_p_less": 0.125,
                        },
                        "MEMORIZED_P1_lt_PRETRAINED_BASE": {
                            "concordant_seeds_required_or_effect": 3,
                            "or_mean_full_auc_diff_max": -0.02,
                            "min_concordant_if_effect_fallback": 2,
                        },
                        "point_forecast_all_3_of_3_and_diff_le_neg_0_02": True,
                    },
                    "G5_2_b_billion_scale_selective_snp_interaction": {
                        "interaction_gt_0": True,
                        "concordant_seeds_required_or_effect": 3,
                        "or_mean_full_auc_interaction_min": 0.02,
                        "min_concordant_if_effect_fallback": 2,
                        "exact_3_of_3_p_greater": 0.125,
                        "point_forecast_3_of_3_and_interaction_ge_0_02": True,
                    },
                    "G5_2_c_full_weight_p1_erasure_at_p2_80": {
                        "min_relative_p1_recall_drop": 0.50,
                        "min_fraction_escaped_runs_erasing_ge_50pct": 0.80,
                        "point_forecast_fraction": 1.00,
                    },
                    "G5_2_d_pooled_qwen_family_N8_exact_256_flips": {
                        "pooled_suites": ["G5_1A_QWEN05B_D13_STATE", "G5_2_QWEN15B_BILLION"],
                        "n_pairs": 8,
                        "exact_sign_flips": 256,
                        "P1_vs_NORM_MATCHED_DELTA_RAND_two_sided_p_max": 0.01,
                        "SNP_selective_interaction_two_sided_p_max": 0.01,
                        "P1_vs_PERM_DELTA_P1_two_sided_p_max": 0.01,
                        "exact_8_of_8_p_two_sided": 0.0078125,
                        "primary_metrics_any_passing": ["full_auc", "early_auc_50pct"],
                    },
                },
                "falsification_trigger": (
                    "FALSIFIED (BILLION-PARAMETER OVERPARAMETERIZATION DISSOLVES THE MEMORY TRAP!) if "
                    "Qwen2.5-1.5B (1.54B) fails P1 < NORM_MATCHED_DELTA_RAND (fails both 3/3 seeds AND mean full_auc diff <= -0.02) "
                    "OR fails P1 < PERM_DELTA_P1 OR fails positive selective SNP interaction (fails both 3/3 seeds AND mean >= +0.02), "
                    "OR if pooled Qwen2.5-0.5B + Qwen2.5-1.5B (N=8, 256 exact flips) fails two-sided p_2s < 0.01 on EITHER "
                    "P1 vs NORM_MATCHED_DELTA_RAND OR selective SNP interaction."
                ),
            },
            "G5_3_PYTHIA160M_CONVERGED": {
                "suite_id": "G5_3_PYTHIA160M_CONVERGED",
                "model": "EleutherAI/pythia-160m",
                "approx_params": 162322944,
                "hidden_dim_d": 768,
                "architecture_features": ["RoPE", "ParallelAttnMLP", "LayerNorm", "GELU", "UntiedEmbeddings"],
                "seeds": [101, 202, 303, 404, 505],
                "n_seeds": 5,
                "exact_sign_flips": 32,
                "T_steps": 320,
                "p2_task": "D13_STATE",
                "resolves_gate4_caveat": "Underpowered T_steps=200 horizon (where PRETRAINED_BASE only hit 2/5 >=0.80) and missing NORM_MATCHED_RAND_SNP arm",
                "arms": matched_arms_6,
                "predictions": {
                    "G5_3_a_pretrained_base_convergence_resolution": {
                        "PRETRAINED_BASE_min_seeds_hitting_0_80_out_of_5": 4,
                        "point_forecast_seeds_hitting_0_80": 5,
                    },
                    "G5_3_b_converged_trap_vs_controls": {
                        "MEMORIZED_P1_worse_than_NORM_MATCHED_DELTA_RAND_p_less_max": 0.05,
                        "exact_5_of_5_p_less": 0.03125,
                        "MEMORIZED_P1_worse_than_PERM_DELTA_P1_min_seeds": 4,
                        "MEMORIZED_P1_worse_than_PRETRAINED_BASE_min_seeds": 4,
                        "primary_metrics_any_passing": ["full_auc", "early_auc_50pct", "steps_to_80"],
                    },
                    "G5_3_c_converged_selective_snp_interaction": {
                        "interaction_gt_0": True,
                        "p_greater_max": 0.05,
                        "exact_5_of_5_p_greater": 0.03125,
                        "primary_metrics_any_passing": ["full_auc", "early_auc_50pct", "steps_to_80"],
                    },
                    "G5_3_d_full_weight_p1_erasure_at_p2_80": {
                        "min_relative_p1_recall_drop": 0.50,
                        "min_fraction_escaped_runs_erasing_ge_50pct": 0.80,
                        "point_forecast_fraction": 1.00,
                    },
                },
                "falsification_trigger": (
                    "FALSIFIED on G5_3 (Pythia-160M caveat unresolved or architecture-specific exemption!) if "
                    "(1) PRETRAINED_BASE fails to converge >= 4/5 seeds to P2 >= 0.80 within T_steps=320, OR "
                    "(2) MEMORIZED_P1 fails p_less < 0.05 vs NORM_MATCHED_DELTA_RAND across full_auc/early_auc_50pct/steps_to_80, OR "
                    "(3) selective SNP interaction (P1_SNP - P1) - (RAND_SNP - RAND) fails p_greater < 0.05."
                ),
            },
            "G5_META_MULTI_ARCH_POOLED": {
                "suite_id": "G5_META_MULTI_ARCH_POOLED",
                "description": (
                    "Grand Pooled Multi-Architecture LLM Meta-Test spanning 4 distinct open-weight LLM families "
                    "(124M -> 162M -> 494M -> 1.54B params, 12.4x parameter span) on D13_STATE, plus strictly "
                    "prospective Gate-5-only sensitivity pools containing ZERO Gate 4 observations."
                ),
                "grand_4family_D13_pool": {
                    "families": [
                        {
                            "model": "gpt2",
                            "approx_params": 124439808,
                            "n_seeds": 5,
                            "seeds": [101, 202, 303, 404, 505],
                            "source": "Pinned Gate 4 anchor (G4-RT1 lr=1e-4 for 5-arm BASE/P1/RAND/P1_SNP/RAND_SNP; G4-3 for PERM_DELTA_P1)",
                            "source_sha256_G4_RT1": g4_rt_sha,
                            "source_sha256_G4_3": g4_llm_sha,
                        },
                        {
                            "model": "EleutherAI/pythia-160m",
                            "approx_params": 162322944,
                            "n_seeds": 5,
                            "seeds": [101, 202, 303, 404, 505],
                            "source": "Gate 5 prospective G5_3_PYTHIA160M_CONVERGED (T_steps=320)",
                        },
                        {
                            "model": "Qwen/Qwen2.5-0.5B",
                            "approx_params": 494000000,
                            "n_seeds": 5,
                            "seeds": [101, 202, 303, 404, 505],
                            "source": "Gate 5 prospective G5_1A_QWEN05B_D13_STATE",
                        },
                        {
                            "model": "Qwen/Qwen2.5-1.5B",
                            "approx_params": 1540000000,
                            "n_seeds": 3,
                            "seeds": [101, 202, 303],
                            "source": "Gate 5 prospective G5_2_QWEN15B_BILLION",
                        },
                    ],
                    "n_pairs": 18,
                    "exact_sign_flips": 262144,
                    "P1_vs_NORM_MATCHED_DELTA_RAND_two_sided_p_max": 0.001,
                    "SNP_selective_interaction_two_sided_p_max": 0.001,
                    "P1_vs_PERM_DELTA_P1_two_sided_p_max": 0.001,
                    "primary_metrics": ["full_auc", "early_auc_50pct"],
                },
                "strictly_prospective_gate5_only_sensitivity_pools": {
                    "prospective_G5_D13_3family_N13": {
                        "suites": ["G5_3_PYTHIA160M_CONVERGED", "G5_1A_QWEN05B_D13_STATE", "G5_2_QWEN15B_BILLION"],
                        "n_pairs": 13,
                        "exact_sign_flips": 8192,
                        "zero_gate4_data": True,
                        "P1_vs_NORM_MATCHED_DELTA_RAND_two_sided_p_max": 0.005,
                        "SNP_selective_interaction_two_sided_p_max": 0.005,
                    },
                    "prospective_G5_all_suites_multitask_N18": {
                        "suites": [
                            "G5_1A_QWEN05B_D13_STATE",
                            "G5_1B_QWEN05B_INCONTEXT_VARBIND",
                            "G5_2_QWEN15B_BILLION",
                            "G5_3_PYTHIA160M_CONVERGED",
                        ],
                        "n_pairs": 18,
                        "exact_sign_flips": 262144,
                        "zero_gate4_data": True,
                        "P1_vs_NORM_MATCHED_DELTA_RAND_two_sided_p_max": 0.001,
                        "SNP_selective_interaction_two_sided_p_max": 0.001,
                    },
                },
                "falsification_trigger": (
                    "FALSIFIED (MULTI-ARCHITECTURE CROSS-SCALE LLM UNIVERSALITY NOT ESTABLISHED!) if across the "
                    "Grand 4-Family D13_STATE Meta-Test (gpt2 124M + pythia-160m + Qwen2.5-0.5B + Qwen2.5-1.5B, "
                    "N=18 paired seeds, 262,144 exact sign-flips), EITHER MEMORIZED_P1 vs NORM_MATCHED_DELTA_RAND "
                    "OR selective SNP interaction (P1_SNP - P1) - (RAND_SNP - RAND) fails exact two-sided p_2s < 0.001 "
                    "(or if the strictly prospective Gate-5-only N=13 D13_STATE pool fails p_2s < 0.005)."
                ),
            },
        },
    }


def _assert_no_gate5_results_exist() -> None:
    """Enforce Pillar 0 strict causality: NO Gate 5 empirical result files may exist yet."""
    forbidden = [
        p
        for p in THIS_DIR.rglob("*result*.json")
        if p.name != OUT_READABLE_JSON.name
    ]
    if forbidden:
        raise RuntimeError(
            f"CAUSALITY VIOLATION: Gate 5 result file(s) already exist before pre-registration: {forbidden}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gate 5 Cryptographic Pre-Registration (Div II — PRED_GATE5_LLM_SCALEUP)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all Z3 proofs and validate payload & SHA-256 without writing to preregistrations.jsonl or ledger.jsonl.",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("Project Cartography — Division II Gate 5 Cryptographic Pre-Registration")
    print("=" * 80)

    # 0. Strict causality check
    _assert_no_gate5_results_exist()
    for p in (GATE4_THEORY_RESULTS_PATH, GATE4_LLM_RESULTS_PATH, GATE4_REDTEAM_VERDICT_PATH):
        if not p.exists():
            raise FileNotFoundError(f"Required Gate 4 anchor artifact missing: {p}")

    g4_theory_sha = oracle_bus.sha256_file(GATE4_THEORY_RESULTS_PATH)
    g4_llm_sha = oracle_bus.sha256_file(GATE4_LLM_RESULTS_PATH)
    g4_rt_sha = oracle_bus.sha256_file(GATE4_REDTEAM_VERDICT_PATH)

    with open(GATE4_THEORY_RESULTS_PATH, "r", encoding="utf-8") as fh:
        g4_theory = json.load(fh)
    assert g4_theory["metadata"]["all_assertions_passed"] is True
    t1c = g4_theory["theorems"]["G4_1_C_continuous_gradient_flow_escape_action_and_lora"]
    assert all(v == "PROVED_UNSAT" for v in t1c["C1_z3_universal_nra_proofs"].values())
    assert t1c["C2_exact_escape_times_and_selective_rescue"]["all_WD_and_SnP_selective_interactions_positive"] is True

    # 1. Machine-check Gate 5 formal Z3 extensions
    g5_theory_verification, z3_elapsed = verify_gate5_scaleup_theory()
    assert g5_theory_verification["all_assertions_passed"] is True
    print(
        f"[1/4] Gate 5 Z3 ({g5_theory_verification['z3_version']}) formal proofs PASSED in "
        f"{z3_elapsed:.4f}s "
        f"(6/6 Z3 checks + 9/9 scale-up grid points + 5/5 sign-flip power bounds)."
    )

    # 2. Construct and cryptographically validate payload
    payload = build_pred_gate5_llm_scaleup(
        g4_theory_sha=g4_theory_sha,
        g4_llm_sha=g4_llm_sha,
        g4_rt_sha=g4_rt_sha,
        g5_theory_verification=g5_theory_verification,
    )
    pred_sha = oracle_bus.sha256_obj(payload)
    assert len(pred_sha) == 64
    assert set(payload["experiments"].keys()) == {
        "G5_1A_QWEN05B_D13_STATE",
        "G5_1B_QWEN05B_INCONTEXT_VARBIND",
        "G5_2_QWEN15B_BILLION",
        "G5_3_PYTHIA160M_CONVERGED",
        "G5_META_MULTI_ARCH_POOLED",
    }
    print(f"[2/4] Built & validated PRED_GATE5_LLM_SCALEUP canonical payload -> sha256={pred_sha}")

    if args.dry_run:
        print("[DRY-RUN] All Z3 proofs, causality checks, and canonical SHA-256 validation PASSED.")
        print("[DRY-RUN] Did NOT write to preregistrations.jsonl, mirror JSON, or ledger.jsonl.")
        return

    # 3. Commit PRED_GATE5_LLM_SCALEUP into preregistrations.jsonl
    entry = oracle_bus.preregister_prediction(
        pred_id="PRED_GATE5_LLM_SCALEUP",
        division="div2_theory",
        payload=payload,
    )
    assert entry["prediction_sha256"] == pred_sha
    assert entry["status"] == "PREREGISTERED"

    # Independently re-read preregistrations.jsonl and verify commit integrity
    prereg_path = ORACLE_DIR / oracle_bus.PREREG_FILENAME
    committed = {r["pred_id"]: r for r in oracle_bus._read_jsonl(prereg_path)}
    assert "PRED_GATE5_LLM_SCALEUP" in committed
    rec = committed["PRED_GATE5_LLM_SCALEUP"]
    assert rec["division"] == "div2_theory"
    assert rec["prediction_sha256"] == pred_sha
    assert rec["prediction_sha256"] == oracle_bus.sha256_obj(rec["prediction_payload"])
    assert rec["status"] == "PREREGISTERED"

    print(
        f"[3/4] Committed PRED_GATE5_LLM_SCALEUP -> sha256={entry['prediction_sha256']} "
        f"at {entry['timestamp']} in {prereg_path}"
    )

    # Save human-readable mirror JSON
    mirror = {
        "commit_summary": {
            "preregistrations_jsonl": str(prereg_path),
            "PRED_GATE5_LLM_SCALEUP": {
                "timestamp": entry["timestamp"],
                "division": entry["division"],
                "prediction_sha256": entry["prediction_sha256"],
                "status": entry["status"],
            },
        },
        "PRED_GATE5_LLM_SCALEUP": payload,
    }
    OUT_READABLE_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_READABLE_JSON, "w", encoding="utf-8") as fh:
        json.dump(mirror, fh, indent=2)

    # 4. Register BOTH script and readable mirror in ledger.jsonl & verify_ledger()
    script_path = Path(__file__).resolve()
    reg_script = oracle_bus.register_artifact(
        name="gate5_preregister_script",
        filepath=script_path,
        division="div2_theory",
        metadata={
            "gate": 5,
            "role": "preregistration_commit_script",
            "pred_id": "PRED_GATE5_LLM_SCALEUP",
            "prediction_sha256": entry["prediction_sha256"],
            "commit_timestamp": entry["timestamp"],
            "z3_version": g5_theory_verification["z3_version"],
        },
    )
    reg_mirror = oracle_bus.register_artifact(
        name="gate5_preregistered_predictions_json",
        filepath=OUT_READABLE_JSON,
        division="div2_theory",
        metadata={
            "gate": 5,
            "role": "preregistration_readable_mirror",
            "pred_id": "PRED_GATE5_LLM_SCALEUP",
            "prediction_sha256": entry["prediction_sha256"],
            "commit_timestamp": entry["timestamp"],
        },
    )
    ledger_check = oracle_bus.verify_ledger()
    assert ledger_check["ok"] is True and ledger_check["failed"] == 0, f"Ledger verification failed: {ledger_check}"

    print(f"[4/4] Saved mirror -> {OUT_READABLE_JSON}")
    print(f"      Registered {script_path.name} -> sha256={reg_script['sha256']}")
    print(f"      Registered {OUT_READABLE_JSON.name} -> sha256={reg_mirror['sha256']}")
    print(
        f"      oracle_bus.verify_ledger(): ok={ledger_check['ok']}, "
        f"verified={ledger_check['verified']}/{ledger_check['total']}, failed={ledger_check['failed']}"
    )
    print("=" * 80)
    print("GATE 5 PRE-REGISTRATION COMPLETE AND CRYPTOGRAPHICALLY VERIFIED.")
    print("=" * 80)


if __name__ == "__main__":
    main()
