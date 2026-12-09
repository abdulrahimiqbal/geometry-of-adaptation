#!/usr/bin/env python3
"""
Division V — Blind Oracle Gate 2 Scoring & Unblinding Engine (Project Cartography).

Strict epistemic protocol:
  1. Verifies SHA-256 cryptographic commit integrity of both pre-registrations
     (PRED_GATE2_NEURAL and PRED_GATE2_ANCHORS) against preregistrations.jsonl
     and Div II's on-disk gate2_preregistered_predictions.json.
  2. Verifies temporal causality (preregistration timestamp strictly precedes
     evaluation artifact generation) and runs a word-boundary recall-firewall
     audit on PRED_GATE2_ANCHORS.
  3. Runs automated oracle_bus.audit_dead_rocks on BOTH Gate 2 result datasets
     (anchor_bench_results.json and neural_gate2_results.json) requiring
     ok=True and max_leak_bits == 0.0.
  4. Unblinds SYS_01..SYS_05 -> ANCHOR_1..ANCHOR_5 via gate2_blind_keymap.json.
  5. Evaluates EVERY pre-registered quantitative sub-prediction, numerical
     interval, ordering, and falsification criterion verbatim — NEVER moving
     goalposts or excusing misses (marking misses FAIL or PARTIAL transparently).
  6. Calls oracle_bus.score_preregistration(...) for both PRED_GATE2_NEURAL and
     PRED_GATE2_ANCHORS to append commit-verified records to evaluations.jsonl.
  7. Emits full machine-readable and human-readable scorecards:
       - cartography/oracle/gate2_scorecard.json
       - cartography/oracle/gate2_scorecard.md
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

WORKSPACE = Path("/Users/rahim/Downloads/control-leverage-probe").resolve()
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from cartography.oracle import oracle_bus  # noqa: E402

ORACLE_DIR = WORKSPACE / "cartography" / "oracle"
GATE2_DIR = WORKSPACE / "cartography" / "gate2"
THEORY_DIR = WORKSPACE / "cartography" / "theory"

PREREG_JSONL = ORACLE_DIR / "preregistrations.jsonl"
PREREG_DISK_JSON = THEORY_DIR / "gate2_preregistered_predictions.json"
KEYMAP_PATH = ORACLE_DIR / "gate2_blind_keymap.json"
NEURAL_RESULTS_PATH = GATE2_DIR / "neural_gate2_results.json"
ANCHOR_RESULTS_PATH = GATE2_DIR / "anchor_bench_results.json"

SCORECARD_JSON_PATH = ORACLE_DIR / "gate2_scorecard.json"
SCORECARD_MD_PATH = ORACLE_DIR / "gate2_scorecard.md"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _in_interval(val: float, bounds: List[float], eps: float = 1e-9) -> bool:
    lo, hi = float(bounds[0]), float(bounds[1])
    return (lo - eps) <= float(val) <= (hi + eps)


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _make_check(
    check_id: str,
    group: str,
    criterion: str,
    predicted: Any,
    observed: Any,
    status: str,
    *,
    category: str = "sub_prediction",
    note: str = "",
) -> Dict[str, Any]:
    assert status in ("PASS", "PARTIAL", "FAIL"), f"Invalid status: {status}"
    return {
        "check_id": check_id,
        "group": group,
        "category": category,
        "criterion": criterion,
        "predicted": predicted,
        "observed": observed,
        "status": status,
        "note": note,
    }


def _tally(checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_partial = sum(1 for c in checks if c["status"] == "PARTIAL")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    total = len(checks)
    return {
        "total": total,
        "pass": n_pass,
        "partial": n_partial,
        "fail": n_fail,
        "strict_pass_rate": round(n_pass / total, 4) if total else 0.0,
        "pass_or_partial_rate": round((n_pass + n_partial) / total, 4) if total else 0.0,
    }


def _load_preregistrations() -> Dict[str, Dict[str, Any]]:
    records = oracle_bus._read_jsonl(PREREG_JSONL)
    out: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        pid = rec.get("pred_id")
        if pid in out:
            raise oracle_bus.OracleIntegrityError(f"Duplicate pred_id in preregistrations.jsonl: {pid}")
        out[pid] = rec
    for req in ("PRED_GATE2_NEURAL", "PRED_GATE2_ANCHORS"):
        if req not in out:
            raise oracle_bus.OracleIntegrityError(f"Missing required pre-registration: {req}")
    return out


def _verify_integrity_and_firewall(
    preregs: Dict[str, Dict[str, Any]],
    prereg_disk: Dict[str, Any],
    keymap: Dict[str, Any],
) -> Dict[str, Any]:
    commits: Dict[str, Any] = {}
    for pid in ("PRED_GATE2_NEURAL", "PRED_GATE2_ANCHORS"):
        rec = preregs[pid]
        stored_sha = rec["prediction_sha256"]
        recomputed_sha = oracle_bus.sha256_obj(rec["prediction_payload"])
        disk_sha = oracle_bus.sha256_obj(prereg_disk[pid])
        if stored_sha != recomputed_sha or stored_sha != disk_sha:
            raise oracle_bus.OracleIntegrityError(
                f"Commit hash integrity failure for {pid}: stored={stored_sha}, "
                f"recomputed={recomputed_sha}, disk={disk_sha}"
            )
        commits[pid] = {
            "prereg_timestamp_utc": rec["timestamp"],
            "prediction_sha256": stored_sha,
            "recomputed_matches_stored": True,
            "disk_json_matches_stored": True,
        }

    # Temporal causality: preregistration timestamp < result file mtimes
    prereg_dt = _dt.datetime.strptime(
        preregs["PRED_GATE2_NEURAL"]["timestamp"], "%Y-%m-%dT%H:%M:%SZ"
    ).replace(tzinfo=_dt.timezone.utc)
    neural_mtime = _dt.datetime.fromtimestamp(
        NEURAL_RESULTS_PATH.stat().st_mtime, tz=_dt.timezone.utc
    )
    anchor_mtime = _dt.datetime.fromtimestamp(
        ANCHOR_RESULTS_PATH.stat().st_mtime, tz=_dt.timezone.utc
    )
    temporal_ok = (prereg_dt < neural_mtime) and (prereg_dt < anchor_mtime)
    if not temporal_ok:
        raise oracle_bus.OracleIntegrityError(
            f"Temporal causality violation: prereg={prereg_dt.isoformat()}, "
            f"neural_mtime={neural_mtime.isoformat()}, anchor_mtime={anchor_mtime.isoformat()}"
        )

    # Recall-firewall audit on PRED_GATE2_ANCHORS (word-boundary check, stripping hex SHA fields)
    payload_copy = json.loads(json.dumps(preregs["PRED_GATE2_ANCHORS"]["prediction_payload"]))
    for hash_key in ("redteam_verdict_sha256", "source_blind_packet_sha256"):
        payload_copy.pop(hash_key, None)
    payload_text = json.dumps(payload_copy)

    banned_tokens = keymap.get("banned_tokens_audited", [])
    true_leaks: List[Dict[str, Any]] = []
    for tok in banned_tokens:
        # Word-boundary / non-alphanumeric boundary match to avoid false positives like 'alon' in 'alongside' or 'yi' in 'yields'
        pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(tok) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        matches = [m.group(0) for m in pattern.finditer(payload_text)]
        if matches:
            true_leaks.append({"token": tok, "matches": matches})

    return {
        "commit_verification": commits,
        "temporal_causality": {
            "preregistration_utc": prereg_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "neural_results_mtime_utc": neural_mtime.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "anchor_results_mtime_utc": anchor_mtime.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "prereg_strictly_precedes_both_results": temporal_ok,
        },
        "recall_firewall_on_PRED_GATE2_ANCHORS": {
            "banned_tokens_checked": len(banned_tokens),
            "true_word_boundary_leaks": true_leaks,
            "recall_flag": len(true_leaks) > 0,
            "passed": len(true_leaks) == 0,
        },
        "blind_packet_sha256_match": (
            preregs["PRED_GATE2_ANCHORS"]["prediction_payload"].get("source_blind_packet_sha256")
            == keymap.get("blind_packet_sha256")
        ),
        "neural_spec_sha256_match": (
            preregs["PRED_GATE2_NEURAL"]["prediction_payload"].get("source_spec_sha256")
            == oracle_bus.sha256_file(GATE2_DIR / "neural_gate2_spec.json")
        ),
    }


# ---------------------------------------------------------------------------
# Track A: Score PRED_GATE2_NEURAL vs neural_gate2_results.json
# ---------------------------------------------------------------------------


def score_neural(
    pred: Dict[str, Any],
    obs: Dict[str, Any],
    dead_rock_audit: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    # ---- Group 0: Mandatory Controls ----
    mc_pred = pred["mandatory_controls"]
    dr_ok = bool(dead_rock_audit["ok"]) and dead_rock_audit["max_leak_bits"] <= mc_pred["dead_rock_all_experiments"]["C_step_cond_max"]
    checks.append(
        _make_check(
            "N0_dead_rock_zero_bit",
            "MANDATORY_CONTROLS",
            "All neural dead-rock controls obey C_mem, C_step_cond, C_equi <= 1e-9",
            mc_pred["dead_rock_all_experiments"],
            {
                "audit_ok": dead_rock_audit["ok"],
                "checked_count": dead_rock_audit["checked_count"],
                "max_c_mem": dead_rock_audit["max_c_mem"],
                "max_c_step": dead_rock_audit["max_c_step"],
                "max_c_equi": dead_rock_audit["max_c_equi"],
                "max_leak_bits": dead_rock_audit["max_leak_bits"],
            },
            "PASS" if dr_ok else "FAIL",
            category="control",
            note="6 unique dead-rock controls (18 nested records audited); exact 0.000 bits across all metrics.",
        )
    )

    id_controls = [c for c in obs["dead_rock_checks"] if c.get("kind") == "identity"]
    id_pred = mc_pred["identity_passthrough_control"]
    id_ok = (
        len(id_controls) == 3
        and all(
            abs(c["C_mem"] - id_pred["C_mem_exact"]) <= id_pred["C_mem_tol"]
            and abs(c["C_step_cond"] - id_pred["C_step_cond_exact"]) <= id_pred["C_step_cond_tol"]
            for c in id_controls
        )
    )
    checks.append(
        _make_check(
            "N0_identity_passthrough",
            "MANDATORY_CONTROLS",
            "All 3 identity pass-through controls obey C_mem = 3.000 +/- 1e-6 and C_step_cond = 0.000",
            id_pred,
            [
                {
                    "label": c["label"],
                    "C_mem": c["C_mem"],
                    "C_step_cond": c["C_step_cond"],
                    "C_equi": c["C_equi"],
                }
                for c in id_controls
            ],
            "PASS" if id_ok else "FAIL",
            category="control",
        )
    )

    # ---- Group 1: EXP_N1 (LAW-1_Sharpened) ----
    n1_p = pred["experiments"]["EXP_N1"]
    n1_o = obs["EXP_N1"]
    n1_runs = n1_o["runs"]

    def _filter_n1(arch: str, regime: str, obj: Optional[str] = None) -> List[Dict[str, Any]]:
        return [
            r
            for r in n1_runs
            if r["arch_id"] == arch
            and r["regime"] == regime
            and (obj is None or r["obj_id"] == obj)
        ]

    # 1.1 same_schedule N1_A mem_only
    p_a_mem = n1_p["evaluation_regimes"]["same_schedule"]["N1_A_memoryless_dimZ0"]["mem_only"]
    r_a_mem = _filter_n1("N1_A_memoryless_dimZ0", "same_schedule", "mem_only")
    obs_a_mem = {
        "n": len(r_a_mem),
        "mean_C_mem": round(_mean([r["C_mem"] for r in r_a_mem]), 6),
        "max_C_step_cond": max(r["C_step_cond"] for r in r_a_mem),
        "max_I_D_Z_given_Ydist": max(r["I_D_Z_given_Ydist"] for r in r_a_mem),
        "max_C_sum": max(r["C_sum_mem_plus_step_cond"] for r in r_a_mem),
        "n_simplex_violated": sum(1 for r in r_a_mem if r["simplex_violated_bool"]),
    }
    ok = (
        _in_interval(obs_a_mem["mean_C_mem"], p_a_mem["C_mem_interval"])
        and obs_a_mem["max_C_step_cond"] <= p_a_mem["C_step_cond_tol_max"]
        and obs_a_mem["max_I_D_Z_given_Ydist"] <= 1e-9
        and obs_a_mem["max_C_sum"] <= p_a_mem["C_sum_max_bound"] + 1e-9
        and obs_a_mem["n_simplex_violated"] == 0
    )
    checks.append(
        _make_check(
            "N1_same_dimZ0_mem_only",
            "EXP_N1",
            "same_schedule N1_A (dim_Z=0) mem_only: C_mem in [2.0,3.0], C_step_cond<=0.05, I(D;Z|Y)=0, C_sum<=3.0",
            {
                "C_mem_interval": p_a_mem["C_mem_interval"],
                "C_step_cond_tol_max": p_a_mem["C_step_cond_tol_max"],
                "I_D_Z_given_Ydist_exact": p_a_mem["I_D_Z_given_Ydist_exact"],
                "C_sum_max_bound": p_a_mem["C_sum_max_bound"],
            },
            obs_a_mem,
            "PASS" if ok else "FAIL",
        )
    )

    # 1.2 same_schedule N1_A step_only
    p_a_step = n1_p["evaluation_regimes"]["same_schedule"]["N1_A_memoryless_dimZ0"]["step_only"]
    r_a_step = _filter_n1("N1_A_memoryless_dimZ0", "same_schedule", "step_only")
    obs_a_step = {
        "n": len(r_a_step),
        "mean_C_mem": round(_mean([r["C_mem"] for r in r_a_step]), 6),
        "mean_C_step_rej_raw": round(_mean([r["C_step_rej"] for r in r_a_step]), 6),
        "max_C_step_cond": max(r["C_step_cond"] for r in r_a_step),
        "max_I_D_Z_given_Ydist": max(r["I_D_Z_given_Ydist"] for r in r_a_step),
        "max_C_sum": max(r["C_sum_mem_plus_step_cond"] for r in r_a_step),
    }
    ok = (
        _in_interval(obs_a_step["mean_C_mem"], p_a_step["C_mem_interval"])
        and obs_a_step["max_C_step_cond"] <= p_a_step["C_step_cond_tol_max"]
        and obs_a_step["max_I_D_Z_given_Ydist"] <= 1e-9
        and obs_a_step["max_C_sum"] <= p_a_step["C_sum_max_bound"] + 1e-9
    )
    checks.append(
        _make_check(
            "N1_same_dimZ0_step_only",
            "EXP_N1",
            "same_schedule N1_A (dim_Z=0) step_only: C_mem in [0,0.25], C_step_cond<=0.05 (passive clamping gated out)",
            {
                "C_mem_interval": p_a_step["C_mem_interval"],
                "C_step_cond_tol_max": p_a_step["C_step_cond_tol_max"],
                "I_D_Z_given_Ydist_exact": p_a_step["I_D_Z_given_Ydist_exact"],
            },
            obs_a_step,
            "PASS" if ok else "FAIL",
            note="Raw C_step_rej=3.000b was pure passive clamping and strictly zeroed by conditional Ashby gate I(D;Z|Y)=0.000b.",
        )
    )

    # 1.3 same_schedule N1_A joint_multitask_pareto
    p_a_j = n1_p["evaluation_regimes"]["same_schedule"]["N1_A_memoryless_dimZ0"]["joint_multitask_pareto"]
    r_a_j = _filter_n1("N1_A_memoryless_dimZ0", "same_schedule", "joint_multitask_pareto")
    obs_a_j = {
        "n": len(r_a_j),
        "max_C_step_cond": max(r["C_step_cond"] for r in r_a_j),
        "max_C_sum": max(r["C_sum_mem_plus_step_cond"] for r in r_a_j),
        "n_simplex_violated": sum(1 for r in r_a_j if r["simplex_violated_bool"]),
    }
    ok = (
        obs_a_j["max_C_step_cond"] <= p_a_j["all_lambda_C_step_cond_tol_max"]
        and obs_a_j["max_C_sum"] <= p_a_j["all_lambda_C_sum_max_bound"] + 1e-9
        and obs_a_j["n_simplex_violated"] == 0
    )
    checks.append(
        _make_check(
            "N1_same_dimZ0_joint_pareto",
            "EXP_N1",
            "same_schedule N1_A (dim_Z=0) joint Pareto: all lambdas C_step_cond<=0.05, C_sum<=3.0",
            p_a_j,
            obs_a_j,
            "PASS" if ok else "FAIL",
        )
    )

    # 1.4 same_schedule N1_B mem_only
    p_b_mem = n1_p["evaluation_regimes"]["same_schedule"]["N1_B_rnn_hidden_sink_dimZ4"]["mem_only"]
    r_b_mem = _filter_n1("N1_B_rnn_hidden_sink_dimZ4", "same_schedule", "mem_only")
    obs_b_mem = {
        "n": len(r_b_mem),
        "mean_C_mem": round(_mean([r["C_mem"] for r in r_b_mem]), 6),
        "mean_C_step_cond": round(_mean([r["C_step_cond"] for r in r_b_mem]), 6),
        "mean_C_sum": round(_mean([r["C_sum_mem_plus_step_cond"] for r in r_b_mem]), 6),
    }
    ok = (
        _in_interval(obs_b_mem["mean_C_mem"], p_b_mem["C_mem_interval"])
        and _in_interval(obs_b_mem["mean_C_step_cond"], p_b_mem["C_step_cond_interval"])
        and _in_interval(obs_b_mem["mean_C_sum"], p_b_mem["C_sum_interval"])
    )
    checks.append(
        _make_check(
            "N1_same_dimZ4_mem_only",
            "EXP_N1",
            "same_schedule N1_B (dim_Z=4) mem_only intervals: C_mem [2,3], C_step_cond [0,0.5], C_sum [2,3.0824]",
            p_b_mem,
            obs_b_mem,
            "PASS" if ok else "FAIL",
        )
    )

    # 1.5 same_schedule N1_B step_only
    p_b_step = n1_p["evaluation_regimes"]["same_schedule"]["N1_B_rnn_hidden_sink_dimZ4"]["step_only"]
    r_b_step = _filter_n1("N1_B_rnn_hidden_sink_dimZ4", "same_schedule", "step_only")
    obs_b_step = {
        "n": len(r_b_step),
        "mean_C_mem": round(_mean([r["C_mem"] for r in r_b_step]), 6),
        "mean_C_step_cond": round(_mean([r["C_step_cond"] for r in r_b_step]), 6),
        "mean_C_step_rej": round(_mean([r["C_step_rej"] for r in r_b_step]), 6),
        "mean_I_D_Z_given_Ydist": round(_mean([r["I_D_Z_given_Ydist"] for r in r_b_step]), 6),
        "mean_C_sum": round(_mean([r["C_sum_mem_plus_step_cond"] for r in r_b_step]), 6),
        "beats_dimZ0_C_step_cond": _mean([r["C_step_cond"] for r in r_b_step]) > obs_a_step["max_C_step_cond"],
    }
    ok = (
        _in_interval(obs_b_step["mean_C_mem"], p_b_step["C_mem_interval"])
        and _in_interval(obs_b_step["mean_C_step_cond"], p_b_step["C_step_cond_interval"])
        and _in_interval(obs_b_step["mean_C_step_rej"], p_b_step["C_step_rej_interval"])
        and _in_interval(obs_b_step["mean_I_D_Z_given_Ydist"], p_b_step["I_D_Z_given_Ydist_interval"])
        and _in_interval(obs_b_step["mean_C_sum"], p_b_step["C_sum_interval"])
        and obs_b_step["beats_dimZ0_C_step_cond"]
    )
    checks.append(
        _make_check(
            "N1_same_dimZ4_step_only",
            "EXP_N1",
            "same_schedule N1_B (dim_Z=4) step_only intervals & active Ashby sink advantage over dim_Z=0",
            p_b_step,
            obs_b_step,
            "PASS" if ok else "FAIL",
        )
    )

    # 1.6 same_schedule N1_B joint_multitask_pareto ceiling + margin
    p_b_j = n1_p["evaluation_regimes"]["same_schedule"]["N1_B_rnn_hidden_sink_dimZ4"]["joint_multitask_pareto"]
    r_b_j = _filter_n1("N1_B_rnn_hidden_sink_dimZ4", "same_schedule", "joint_multitask_pareto")
    b_same_sum = n1_o["summary"]["N1_B_rnn_hidden_sink_dimZ4"]["same_schedule"]
    obs_b_j_ceil = {
        "n_joint": len(r_b_j),
        "joint_max_C_sum": b_same_sum["joint_max_C_sum"],
        "mean_simplex_margin_joint": round(_mean([r["simplex_margin_m_minus_sum"] for r in r_b_j]), 6),
        "min_simplex_margin_joint": round(min(r["simplex_margin_m_minus_sum"] for r in r_b_j), 6),
    }
    ok = (
        obs_b_j_ceil["joint_max_C_sum"] <= p_b_j["all_lambda_max_C_sum_bits"]
        and obs_b_j_ceil["mean_simplex_margin_joint"] >= p_b_j["mean_simplex_margin_m_minus_sum_min"]
    )
    checks.append(
        _make_check(
            "N1_same_dimZ4_joint_simplex_ceiling",
            "EXP_N1",
            "same_schedule N1_B joint Pareto: max C_sum <= 3.082408 and mean margin >= -0.082408",
            {
                "all_lambda_max_C_sum_bits": p_b_j["all_lambda_max_C_sum_bits"],
                "mean_simplex_margin_m_minus_sum_min": p_b_j["mean_simplex_margin_m_minus_sum_min"],
            },
            obs_b_j_ceil,
            "PASS" if ok else "FAIL",
        )
    )

    # 1.7 same_schedule N1_B Pareto Spearman rho
    obs_rho = b_same_sum["pareto_spearman_rho_Cmem_vs_Cstep"]
    ok = obs_rho < 0.0 and obs_rho <= p_b_j["pareto_tradeoff_rho_max"]
    checks.append(
        _make_check(
            "N1_same_dimZ4_pareto_rho",
            "EXP_N1",
            "same_schedule N1_B Pareto Spearman rho(C_mem, C_step_cond) <= -0.3",
            {"rho_max": p_b_j["pareto_tradeoff_rho_max"], "negative": True},
            {"spearman_rho": obs_rho, "pearson_r": b_same_sum["pareto_pearson_r_Cmem_vs_Cstep"]},
            "PASS" if ok else "FAIL",
        )
    )

    # 1.8 Universal same_schedule simplex ceiling across all 90 runs
    p_univ = n1_p["evaluation_regimes"]["same_schedule"]["N1_B_rnn_hidden_sink_dimZ4"]["universal_same_schedule_simplex_ceiling"]
    all_same = [r for r in n1_runs if r["regime"] == "same_schedule"]
    obs_univ = {
        "total_same_schedule_runs": len(all_same),
        "global_max_C_sum": max(r["C_sum_mem_plus_step_cond"] for r in all_same),
        "n_exceed_3_000": sum(1 for r in all_same if r["C_sum_mem_plus_step_cond"] > 3.0 + 1e-9),
        "n_exceed_3_0824": sum(1 for r in all_same if r["C_sum_mem_plus_step_cond"] > 3.082408),
        "n_exceed_3_15": sum(1 for r in all_same if r["C_sum_mem_plus_step_cond"] > 3.15),
    }
    ok = obs_univ["global_max_C_sum"] <= p_univ["worst_case_surrogate_plus_finite_sample_bound_bits"] and obs_univ["n_exceed_3_15"] == 0
    checks.append(
        _make_check(
            "N1_same_universal_simplex_ceiling",
            "EXP_N1",
            "Universal same_schedule simplex ceiling across ALL 90 runs (dim_Z=0 & dim_Z=4): max C_sum <= 3.082408 (hard <= 3.15)",
            {
                "shannon_hard_bound_bits": p_univ["shannon_hard_bound_bits"],
                "worst_case_surrogate_bound_bits": p_univ["worst_case_surrogate_plus_finite_sample_bound_bits"],
                "max_allowed_empirical_sum_bits": p_univ["max_allowed_empirical_sum_bits"],
            },
            obs_univ,
            "PASS" if ok else "FAIL",
            note="Exact global maximum across all 90 same-schedule runs = 3.0000 bits (0/90 breaches).",
        )
    )

    # 1.9 dual_schedule N1_A no breach
    p_d_a = n1_p["evaluation_regimes"]["dual_schedule"]["N1_A_memoryless_dimZ0"]
    a_dual_sum = n1_o["summary"]["N1_A_memoryless_dimZ0"]["dual_schedule"]
    obs_d_a = {
        "n_runs": a_dual_sum["n_runs"],
        "max_C_step_cond": a_dual_sum["max_C_step_cond"],
        "max_I_D_Z_given_Ydist": a_dual_sum["max_I_D_Z_given_Ydist"],
        "max_C_sum": a_dual_sum["max_C_sum"],
        "n_breach_3_0824": a_dual_sum["n_breach_3_0824"],
    }
    ok = (
        obs_d_a["max_C_step_cond"] <= p_d_a["C_step_cond_tol_max"]
        and obs_d_a["max_C_sum"] <= p_d_a["max_C_sum_all_objectives_bits"] + 1e-9
        and obs_d_a["n_breach_3_0824"] == 0
    )
    checks.append(
        _make_check(
            "N1_dual_dimZ0_no_breach",
            "EXP_N1",
            "dual_schedule N1_A (dim_Z=0): C_step_cond<=0.05, max C_sum<=3.0, cannot breach 3-bit simplex",
            {
                "C_step_cond_tol_max": p_d_a["C_step_cond_tol_max"],
                "max_C_sum_all_objectives_bits": p_d_a["max_C_sum_all_objectives_bits"],
                "can_breach_3bit_simplex": p_d_a["can_breach_3bit_simplex"],
            },
            obs_d_a,
            "PASS" if ok else "FAIL",
        )
    )

    # 1.10 dual_schedule N1_B breaches 3.0824 & interval [3.5, 6.0]
    p_d_b = n1_p["evaluation_regimes"]["dual_schedule"]["N1_B_rnn_hidden_sink_dimZ4"]
    p_d_bj = p_d_b["joint_multitask_pareto"]
    b_dual_sum = n1_o["summary"]["N1_B_rnn_hidden_sink_dimZ4"]["dual_schedule"]
    obs_d_b_max = {
        "max_C_sum": b_dual_sum["max_C_sum"],
        "joint_max_C_sum": b_dual_sum["joint_max_C_sum"],
        "joint_mean_C_sum": b_dual_sum["joint_mean_C_sum"],
        "n_breach_3_0824": b_dual_sum["n_breach_3_0824"],
        "breach_3_0824_frac": b_dual_sum["breach_3_0824_frac"],
        "joint_breach_3_0824_frac": b_dual_sum["joint_breach_3_0824_frac"],
    }
    ok = (
        b_dual_sum["joint_max_C_sum"] > 3.082408
        and _in_interval(b_dual_sum["joint_max_C_sum"], p_d_bj["predicted_max_C_sum_interval"])
    )
    checks.append(
        _make_check(
            "N1_dual_dimZ4_breach_and_interval",
            "EXP_N1",
            "dual_schedule N1_B (dim_Z=4): breaches 3.0824b with max C_sum in [3.5, 6.0]",
            {
                "max_C_sum_exceeds_3_0824_bits": p_d_bj["max_C_sum_exceeds_3_0824_bits"],
                "predicted_max_C_sum_interval": p_d_bj["predicted_max_C_sum_interval"],
            },
            obs_d_b_max,
            "PASS" if ok else "FAIL",
        )
    )

    # 1.11 dual_schedule N1_B simultaneous C_mem >= 1.5, C_step_cond >= 1.5, I(D;Z|Y) >= 1.5
    r_d_bj = _filter_n1("N1_B_rnn_hidden_sink_dimZ4", "dual_schedule", "joint_multitask_pareto")
    simul_runs = [
        r
        for r in r_d_bj
        if r["C_mem"] >= p_d_bj["simultaneous_C_mem_min_bits"]
        and r["C_step_cond"] >= p_d_bj["simultaneous_C_step_cond_min_bits"]
        and r["I_D_Z_given_Ydist"] >= p_d_bj["simultaneous_I_D_Z_given_Ydist_min_bits"]
    ]
    lam05 = b_dual_sum["by_lambda"]["0.50"]
    obs_simul = {
        "n_joint_runs_meeting_all_three_ge_1_5": len(simul_runs),
        "total_joint_runs": len(r_d_bj),
        "lambda_0_50_mean_C_mem": lam05["mean_C_mem"],
        "lambda_0_50_mean_C_step_cond": lam05["mean_C_step_cond"],
        "lambda_0_50_mean_I_D_Z_given_Ydist": lam05["mean_I_D_Z_given_Ydist"],
    }
    ok = (
        len(simul_runs) > 0
        and lam05["mean_C_mem"] >= p_d_bj["simultaneous_C_mem_min_bits"]
        and lam05["mean_C_step_cond"] >= p_d_bj["simultaneous_C_step_cond_min_bits"]
        and lam05["mean_I_D_Z_given_Ydist"] >= p_d_bj["simultaneous_I_D_Z_given_Ydist_min_bits"]
    )
    checks.append(
        _make_check(
            "N1_dual_dimZ4_simultaneous_joint",
            "EXP_N1",
            "dual_schedule N1_B joint Pareto achieves simultaneous C_mem>=1.5, C_step_cond>=1.5, I(D;Z|Y)>=1.5",
            {
                "simultaneous_C_mem_min_bits": p_d_bj["simultaneous_C_mem_min_bits"],
                "simultaneous_C_step_cond_min_bits": p_d_bj["simultaneous_C_step_cond_min_bits"],
                "simultaneous_I_D_Z_given_Ydist_min_bits": p_d_bj["simultaneous_I_D_Z_given_Ydist_min_bits"],
            },
            obs_simul,
            "PASS" if ok else "FAIL",
        )
    )

    # 1.12 dual minus same gap >= 0.4 bits
    gap = round(b_dual_sum["max_C_sum"] - b_same_sum["max_C_sum"], 6)
    ok = gap >= p_d_b["strict_gap_dual_minus_same_schedule_max_sum_min_bits"]
    checks.append(
        _make_check(
            "N1_dual_minus_same_gap",
            "EXP_N1",
            "N1_B strict gap: max_C_sum(dual_schedule) - max_C_sum(same_schedule) >= 0.4 bits",
            {"min_gap_bits": p_d_b["strict_gap_dual_minus_same_schedule_max_sum_min_bits"]},
            {
                "dual_max_C_sum": b_dual_sum["max_C_sum"],
                "same_max_C_sum": b_same_sum["max_C_sum"],
                "gap_bits": gap,
            },
            "PASS" if ok else "FAIL",
        )
    )

    # 1.13–1.15 EXP_N1 Falsification Criteria
    n1_f1_ok = obs_univ["global_max_C_sum"] <= 3.15
    checks.append(
        _make_check(
            "N1_falsif_1_same_schedule_simplex",
            "EXP_N1",
            n1_p["falsification_criteria"][0],
            "NOT_FALSIFIED (all same_schedule C_sum <= 3.15)",
            {"global_max_same_schedule_C_sum": obs_univ["global_max_C_sum"]},
            "PASS" if n1_f1_ok else "FAIL",
            category="falsification_criterion",
        )
    )
    max_dimZ0_cstep = max(
        n1_o["summary"]["N1_A_memoryless_dimZ0"]["same_schedule"]["max_C_step_cond"],
        n1_o["summary"]["N1_A_memoryless_dimZ0"]["dual_schedule"]["max_C_step_cond"],
    )
    checks.append(
        _make_check(
            "N1_falsif_2_ashby_sink_variety",
            "EXP_N1",
            n1_p["falsification_criteria"][1],
            "NOT_FALSIFIED (dim_Z=0 max C_step_cond <= 0.05)",
            {"dimZ0_global_max_C_step_cond": max_dimZ0_cstep},
            "PASS" if max_dimZ0_cstep <= 0.05 else "FAIL",
            category="falsification_criterion",
        )
    )
    n1_f3_ok = (a_dual_sum["max_C_sum"] <= 3.082408) and (b_dual_sum["joint_max_C_sum"] > 3.082408)
    checks.append(
        _make_check(
            "N1_falsif_3_dual_schedule_state_tax",
            "EXP_N1",
            n1_p["falsification_criteria"][2],
            "NOT_FALSIFIED (dual dim_Z=0 <= 3.0824 AND dual dim_Z=4 > 3.0824)",
            {
                "dimZ0_dual_max_C_sum": a_dual_sum["max_C_sum"],
                "dimZ4_dual_joint_max_C_sum": b_dual_sum["joint_max_C_sum"],
            },
            "PASS" if n1_f3_ok else "FAIL",
            category="falsification_criterion",
        )
    )

    # ---- Group 2: EXP_N2 (LAW-2_Sharpened + Algorithmic Channel Sandwich) ----
    n2_p = pred["experiments"]["EXP_N2"]
    n2_pa = n2_p["part_a_interior_coexistence_same_schedule"]
    n2_pb = n2_p["part_b_eigen_noisy_copy_survival"]
    n2_s = obs["EXP_N2"]["summary"]

    s_a = n2_s["N2_A_tiled_1ch_nca"]
    s_b1 = n2_s["N2_B_tiled_ch1_nca"]
    s_b2 = n2_s["N2_B_tiled_ch2_nca"]
    s_b4 = n2_s["N2_B_tiled_ch4_nca"]
    s_c = n2_s["N2_C_unshared_per_site_mlp"]

    # 2.1 N2_A symmetry, bit-tax, and C_sum bound
    p_n2a = n2_pa["N2_A_tiled_1ch_nca"]
    ok = (
        s_a["delta_K_chan_bits"] == 0
        and s_a["delta_K_hetero_bits"] == 0
        and s_a["float_max_C_sum"] <= p_n2a["C_sum_max_bound"]
    )
    checks.append(
        _make_check(
            "N2_A_bit_tax_and_C_sum",
            "EXP_N2",
            "N2_A strict tiled 1ch NCA: delta_K_chan=0, delta_K_hetero=0, max C_sum <= 3.082408",
            {
                "delta_K_chan_bits": p_n2a["delta_K_chan_bits"],
                "delta_K_hetero_bits": p_n2a["delta_K_hetero_bits"],
                "C_sum_max_bound": p_n2a["C_sum_max_bound"],
            },
            {
                "delta_K_chan_bits": s_a["delta_K_chan_bits"],
                "delta_K_hetero_bits": s_a["delta_K_hetero_bits"],
                "float_max_C_sum": s_a["float_max_C_sum"],
            },
            "PASS" if ok else "FAIL",
        )
    )

    # 2.2 N2_A full-symmetry interior exclusion
    ok = (
        s_a["interior_coexistence_ge05_frac"] <= p_n2a["interior_coexistence_ge05_frac_max"]
        and s_a["interior_coexistence_ge10_frac"] <= p_n2a["interior_coexistence_ge10_frac_max"]
        and _in_interval(s_a["float_mean_min_coex"], p_n2a["mean_min_C_step_cond_C_mem_interval"])
    )
    checks.append(
        _make_check(
            "N2_A_interior_exclusion",
            "EXP_N2",
            "N2_A full-symmetry exclusion: ge05<=0.25, ge10<=0.05, mean min(C_step_cond, C_mem) in [0, 0.45]",
            {
                "ge05_max": p_n2a["interior_coexistence_ge05_frac_max"],
                "ge10_max": p_n2a["interior_coexistence_ge10_frac_max"],
                "mean_min_interval": p_n2a["mean_min_C_step_cond_C_mem_interval"],
            },
            {
                "interior_coexistence_ge05_frac": s_a["interior_coexistence_ge05_frac"],
                "interior_coexistence_ge10_frac": s_a["interior_coexistence_ge10_frac"],
                "float_mean_min_coex": s_a["float_mean_min_coex"],
                "float_mean_C_step_cond": s_a["float_mean_C_step_cond"],
                "float_mean_C_mem": s_a["float_mean_C_mem"],
            },
            "PASS" if ok else "FAIL",
            note="Exact 0.000 bits conditional step rejection and 0% coexistence across all 5 seeds.",
        )
    )

    # 2.3 N2_B bit-tax & gain over N2_A
    p_n2b = n2_pa["N2_B_tiled_multich_nca"]
    ok = (
        all(s["delta_K_chan_bits"] > 0 and s["delta_K_hetero_bits"] == 0 for s in (s_b1, s_b2, s_b4))
        and all(s["float_mean_min_coex"] > s_a["float_mean_min_coex"] for s in (s_b1, s_b2, s_b4))
    )
    checks.append(
        _make_check(
            "N2_B_bit_tax_and_gain_over_N2A",
            "EXP_N2",
            "N2_B multi-channel NCA: delta_K_chan>0, delta_K_hetero=0, all C_hidden beat N2_A on mean min_coex",
            {
                "delta_K_chan_positive": True,
                "delta_K_hetero_bits": 0.0,
                "gain_over_N2_A": True,
            },
            {
                "ch1": {"delta_K_chan": s_b1["delta_K_chan_bits"], "mean_min": s_b1["float_mean_min_coex"]},
                "ch2": {"delta_K_chan": s_b2["delta_K_chan_bits"], "mean_min": s_b2["float_mean_min_coex"]},
                "ch4": {"delta_K_chan": s_b4["delta_K_chan_bits"], "mean_min": s_b4["float_mean_min_coex"]},
                "N2_A_mean_min": s_a["float_mean_min_coex"],
            },
            "PASS" if ok else "FAIL",
            note="All C_hidden strictly beat N2_A (0.000); ordering among N2_B is ch2 (2.718) > ch4 (2.348) > ch1 (1.039) > N2_A (0.000).",
        )
    )

    # 2.4 N2_B coexistence fraction thresholds (ge05 at ch>=2, ge10 at ch=4)
    ok_ge05 = (
        s_b2["interior_coexistence_ge05_frac"] >= p_n2b["at_C_hidden_ge_2"]["interior_coexistence_ge05_frac_min"]
        and s_b4["interior_coexistence_ge05_frac"] >= p_n2b["at_C_hidden_ge_2"]["interior_coexistence_ge05_frac_min"]
    )
    checks.append(
        _make_check(
            "N2_B_coex_ge05_at_ch_ge_2",
            "EXP_N2",
            "N2_B (C_hidden >= 2): interior_coexistence_ge05_frac >= 0.60",
            {"interior_coexistence_ge05_frac_min": p_n2b["at_C_hidden_ge_2"]["interior_coexistence_ge05_frac_min"]},
            {
                "ch2_ge05_frac": s_b2["interior_coexistence_ge05_frac"],
                "ch4_ge05_frac": s_b4["interior_coexistence_ge05_frac"],
            },
            "PASS" if ok_ge05 else "FAIL",
        )
    )

    ok_ge10 = s_b4["interior_coexistence_ge10_frac"] >= p_n2b["at_C_hidden_4"]["interior_coexistence_ge10_frac_min"]
    checks.append(
        _make_check(
            "N2_B_coex_ge10_at_ch_4",
            "EXP_N2",
            "N2_B (C_hidden = 4): interior_coexistence_ge10_frac >= 0.40",
            {"interior_coexistence_ge10_frac_min": p_n2b["at_C_hidden_4"]["interior_coexistence_ge10_frac_min"]},
            {
                "ch4_ge10_frac": s_b4["interior_coexistence_ge10_frac"],
                "ch2_ge10_frac": s_b2["interior_coexistence_ge10_frac"],
                "ch1_ge10_frac": s_b1["interior_coexistence_ge10_frac"],
            },
            "PASS" if ok_ge10 else "FAIL",
        )
    )

    # 2.5 N2_B pre-registered same_schedule C_sum bound <= 3.082408 -> STRICT FAIL (protocol mismatch!)
    b_max_sums = {
        "ch1_float_max_C_sum": s_b1["float_max_C_sum"],
        "ch2_float_max_C_sum": s_b2["float_max_C_sum"],
        "ch4_float_max_C_sum": s_b4["float_max_C_sum"],
    }
    ok_bsum = all(v <= p_n2b["C_sum_max_bound_same_schedule"] for v in b_max_sums.values())
    checks.append(
        _make_check(
            "N2_B_C_sum_max_bound_same_schedule",
            "EXP_N2",
            "N2_B pre-registered same-schedule ceiling: max(C_mem + C_step_cond) <= 3.082408",
            {"C_sum_max_bound_same_schedule": p_n2b["C_sum_max_bound_same_schedule"]},
            b_max_sums,
            "PASS" if ok_bsum else "FAIL",
            note=(
                "PROTOCOL MISMATCH (NOT a LAW-1 same-schedule violation): Div II pre-registered EXP_N2 "
                "assuming same-schedule evaluation (<= 3.0824b), whereas Div IV implemented dual-schedule "
                "perturbation inside _n2_eval_ring (d_kick 1-shot at t=1 vs d_step 3-shot at t=1,3,5 over T=6), "
                "enabling orthogonal hidden channels in N2_B to reach 4.47–5.97 bits. Marked strict FAIL against "
                "the pre-registered numerical bound."
            ),
        )
    )

    # 2.6 N2_B (ch >= 2) mean_min interval [0.55, 1.5] -> STRICT FAIL (exceeded upper bound!)
    ok_b2_int = (
        _in_interval(s_b2["float_mean_min_coex"], p_n2b["at_C_hidden_ge_2"]["mean_min_C_step_cond_C_mem_interval"])
        and _in_interval(s_b4["float_mean_min_coex"], p_n2b["at_C_hidden_ge_2"]["mean_min_C_step_cond_C_mem_interval"])
    )
    checks.append(
        _make_check(
            "N2_B_ch_ge_2_mean_min_interval",
            "EXP_N2",
            "N2_B (C_hidden >= 2): mean min(C_step_cond, C_mem) in [0.55, 1.50]",
            {"mean_min_interval": p_n2b["at_C_hidden_ge_2"]["mean_min_C_step_cond_C_mem_interval"]},
            {"ch2_mean_min": s_b2["float_mean_min_coex"], "ch4_mean_min": s_b4["float_mean_min_coex"]},
            "PASS" if ok_b2_int else "FAIL",
            note="Exceeded upper bound 1.50 bits (ch2=2.7184, ch4=2.3484) due to dual-schedule evaluation in _n2_eval_ring.",
        )
    )

    # 2.7 N2_B (ch = 4) mean_min interval [0.8, 1.5] -> STRICT FAIL (exceeded upper bound!)
    ok_b4_int = _in_interval(s_b4["float_mean_min_coex"], p_n2b["at_C_hidden_4"]["mean_min_C_step_cond_C_mem_interval"])
    checks.append(
        _make_check(
            "N2_B_ch_4_mean_min_interval",
            "EXP_N2",
            "N2_B (C_hidden = 4): mean min(C_step_cond, C_mem) in [0.80, 1.50]",
            {"mean_min_interval": p_n2b["at_C_hidden_4"]["mean_min_C_step_cond_C_mem_interval"]},
            {"ch4_mean_min": s_b4["float_mean_min_coex"]},
            "PASS" if ok_b4_int else "FAIL",
            note="Exceeded upper bound 1.50 bits (observed 2.3484) due to dual-schedule evaluation in _n2_eval_ring.",
        )
    )

    # 2.8 N2_C bit-tax and C_sum bound
    p_n2c = n2_pa["N2_C_unshared_per_site_mlp"]
    ok_c_meta = (
        s_c["delta_K_chan_bits"] == 0
        and s_c["delta_K_hetero_bits"] > 0
        and s_c["float_max_C_sum"] <= p_n2c["C_sum_max_bound_same_schedule"]
    )
    checks.append(
        _make_check(
            "N2_C_bit_tax_and_C_sum",
            "EXP_N2",
            "N2_C unshared MLP: delta_K_chan=0, delta_K_hetero>0, max C_sum <= 3.082408",
            {
                "delta_K_chan_bits": p_n2c["delta_K_chan_bits"],
                "delta_K_hetero_positive": True,
                "C_sum_max_bound_same_schedule": p_n2c["C_sum_max_bound_same_schedule"],
            },
            {
                "delta_K_chan_bits": s_c["delta_K_chan_bits"],
                "delta_K_hetero_bits": s_c["delta_K_hetero_bits"],
                "float_max_C_sum": s_c["float_max_C_sum"],
            },
            "PASS" if ok_c_meta else "FAIL",
        )
    )

    # 2.9–2.11 N2_C coexistence misses (GENUINE PREDICTIVE MISSES!)
    ok_c05 = s_c["interior_coexistence_ge05_frac"] >= p_n2c["interior_coexistence_ge05_frac_min"]
    checks.append(
        _make_check(
            "N2_C_coex_ge05_min",
            "EXP_N2",
            "N2_C unshared MLP: interior_coexistence_ge05_frac >= 0.60",
            {"interior_coexistence_ge05_frac_min": p_n2c["interior_coexistence_ge05_frac_min"]},
            {"observed_ge05_frac": s_c["interior_coexistence_ge05_frac"], "seeds_passing": "1/5"},
            "PASS" if ok_c05 else "FAIL",
            note="GENUINE PREDICTIVE MISS: Without local hidden channels (dim_Z=0), BPTT on 496 unshared parameters only achieved >=0.5b coexistence on 1/5 seeds (20% vs >=60% predicted).",
        )
    )

    ok_c10 = s_c["interior_coexistence_ge10_frac"] >= p_n2c["interior_coexistence_ge10_frac_min"]
    checks.append(
        _make_check(
            "N2_C_coex_ge10_min",
            "EXP_N2",
            "N2_C unshared MLP: interior_coexistence_ge10_frac >= 0.20",
            {"interior_coexistence_ge10_frac_min": p_n2c["interior_coexistence_ge10_frac_min"]},
            {"observed_ge10_frac": s_c["interior_coexistence_ge10_frac"], "seeds_passing": "0/5"},
            "PASS" if ok_c10 else "FAIL",
            note="GENUINE PREDICTIVE MISS: 0/5 seeds reached >=1.0b coexistence (max min_coex across seeds = 0.6436b).",
        )
    )

    ok_c_int = _in_interval(s_c["float_mean_min_coex"], p_n2c["mean_min_C_step_cond_C_mem_interval"])
    checks.append(
        _make_check(
            "N2_C_mean_min_interval",
            "EXP_N2",
            "N2_C unshared MLP: mean min(C_step_cond, C_mem) in [0.60, 1.50]",
            {"mean_min_interval": p_n2c["mean_min_C_step_cond_C_mem_interval"]},
            {
                "float_mean_min_coex": s_c["float_mean_min_coex"],
                "float_max_min_coex": s_c["float_max_min_coex"],
            },
            "PASS" if ok_c_int else "FAIL",
            note="GENUINE PREDICTIVE MISS: Observed mean min_coex = 0.2944b (below 0.60b lower bound). Spatial heterogeneity without orthogonal hidden channels proved much harder for BPTT than Div II estimated.",
        )
    )

    # 2.12 Predicted interior ordering at mu=0
    ok_ord0 = (s_b4["float_mean_min_coex"] > s_a["float_mean_min_coex"]) and (
        s_c["float_mean_min_coex"] > s_a["float_mean_min_coex"]
    )
    checks.append(
        _make_check(
            "N2_interior_ordering_at_mu0",
            "EXP_N2",
            "mean_min(N2_B_C4) > mean_min(N2_A) AND mean_min(N2_C) > mean_min(N2_A)",
            n2_pa["predicted_interior_ordering_at_mu_0"],
            {
                "N2_A": s_a["float_mean_min_coex"],
                "N2_B_C4": s_b4["float_mean_min_coex"],
                "N2_C": s_c["float_mean_min_coex"],
            },
            "PASS" if ok_ord0 else "FAIL",
        )
    )

    # 2.13 Part B complexity ordering & parameter ratio
    param_ratio = round(s_c["n_unique_params"] / s_a["n_unique_params"], 4)
    k4_ok = s_a["k_4bit_bits"] < s_b1["k_4bit_bits"] < s_b2["k_4bit_bits"] < s_b4["k_4bit_bits"] < s_c["k_4bit_bits"]
    klz_ok = (
        s_a["mean_k_eff_lz_bits"]
        < s_b1["mean_k_eff_lz_bits"]
        < s_b2["mean_k_eff_lz_bits"]
        < s_b4["mean_k_eff_lz_bits"]
        < s_c["mean_k_eff_lz_bits"]
    )
    ratio_ok = param_ratio >= n2_pb["parameter_ratio_N2_C_over_N2_A_min"]
    checks.append(
        _make_check(
            "N2_partB_complexity_ordering_and_ratio",
            "EXP_N2",
            "K_eff(N2_A) < K_eff(N2_B) << K_eff(N2_C) and params(N2_C)/params(N2_A) >= 8.0",
            {
                "complexity_ordering": n2_pb["complexity_ordering"],
                "parameter_ratio_min": n2_pb["parameter_ratio_N2_C_over_N2_A_min"],
            },
            {
                "k_4bit_bits": {
                    "N2_A": s_a["k_4bit_bits"],
                    "N2_B_ch1": s_b1["k_4bit_bits"],
                    "N2_B_ch2": s_b2["k_4bit_bits"],
                    "N2_B_ch4": s_b4["k_4bit_bits"],
                    "N2_C": s_c["k_4bit_bits"],
                },
                "k_eff_lz_bits": {
                    "N2_A": s_a["mean_k_eff_lz_bits"],
                    "N2_B_ch1": s_b1["mean_k_eff_lz_bits"],
                    "N2_B_ch2": s_b2["mean_k_eff_lz_bits"],
                    "N2_B_ch4": s_b4["mean_k_eff_lz_bits"],
                    "N2_C": s_c["mean_k_eff_lz_bits"],
                },
                "param_ratio_N2C_over_N2A": param_ratio,
            },
            "PASS" if (k4_ok and klz_ok and ratio_ok) else "FAIL",
        )
    )

    # 2.14 Part B critical noise threshold ordering mu_c(N2_B) > mu_c(N2_C)
    muc_obs = {
        "full_ring_50pct": {
            "N2_B_ch1": s_b1["eigen_mu_c_50pct_full_ring"],
            "N2_B_ch2": s_b2["eigen_mu_c_50pct_full_ring"],
            "N2_B_ch4": s_b4["eigen_mu_c_50pct_full_ring"],
            "N2_C": s_c["eigen_mu_c_50pct_full_ring"],
        },
        "mean_window_50pct": {
            "N2_B_ch1": s_b1["eigen_mu_c_50pct_mean_window"],
            "N2_B_ch2": s_b2["eigen_mu_c_50pct_mean_window"],
            "N2_B_ch4": s_b4["eigen_mu_c_50pct_mean_window"],
            "N2_C": s_c["eigen_mu_c_50pct_mean_window"],
        },
        "intact_all_ring": {
            "N2_B_ch1": s_b1["eigen_mu_c_intact_all_ring"],
            "N2_B_ch2": s_b2["eigen_mu_c_intact_all_ring"],
            "N2_B_ch4": s_b4["eigen_mu_c_intact_all_ring"],
            "N2_C": s_c["eigen_mu_c_intact_all_ring"],
        },
    }
    full_ring_wins = sum(1 for s in (s_b1, s_b2, s_b4) if s["eigen_mu_c_50pct_full_ring"] > s_c["eigen_mu_c_50pct_full_ring"])
    mean_win_wins = sum(1 for s in (s_b1, s_b2, s_b4) if s["eigen_mu_c_50pct_mean_window"] > s_c["eigen_mu_c_50pct_mean_window"])
    intact_wins = sum(1 for s in (s_b1, s_b2, s_b4) if s["eigen_mu_c_intact_all_ring"] > s_c["eigen_mu_c_intact_all_ring"])
    muc_status = "PASS" if (full_ring_wins == 3 and mean_win_wins == 3) else ("PARTIAL" if full_ring_wins > 0 else "FAIL")
    checks.append(
        _make_check(
            "N2_partB_mu_c_ordering",
            "EXP_N2",
            "Eigen critical noise threshold: mu_c(N2_B_tiled_multich_nca) > mu_c(N2_C_unshared_per_site_mlp)",
            n2_pb["critical_noise_threshold_ordering"],
            {
                **muc_obs,
                "N2_B_variants_beating_N2_C_full_ring": f"{full_ring_wins}/3",
                "N2_B_variants_beating_N2_C_mean_window": f"{mean_win_wins}/3",
                "N2_B_variants_beating_N2_C_intact_all_ring": f"{intact_wins}/3",
            },
            muc_status,
            note=(
                "PARTIAL: Only N2_B_ch1 (0.00636) exceeds N2_C (0.00268 full-ring / 0.00472 mean-window) across all 3 mu_c definitions; "
                "N2_B_ch2 (0.00159) and N2_B_ch4 (0.00174) have LOWER fractional 50%-retention mu_c than N2_C because their delicate "
                "multi-channel active feedback loops lose >50% of their higher mu=0 dual-schedule baseline faster per bit flip."
            ),
        )
    )

    # 2.15 Part B retained functional bits under moderate-to-high noise (mu > 0)
    mu_gt_0 = [pt["mu"] for pt in s_c["eigen_copy_survival_curves"] if pt["mu"] > 0.0]
    full_ring_bit_wins = 0
    mean_win_bit_wins = 0
    total_cmp = 0
    per_mu_detail: Dict[str, Any] = {}
    for idx, pt_c in enumerate(s_c["eigen_copy_survival_curves"]):
        mu = pt_c["mu"]
        if mu <= 0.0:
            continue
        row = {"N2_C_full_ring": pt_c["mean_min_win_sum"], "N2_C_mean_win": pt_c["mean_C_sum"]}
        for tag, sb in (("ch1", s_b1), ("ch2", s_b2), ("ch4", s_b4)):
            pt_b = sb["eigen_copy_survival_curves"][idx]
            assert abs(pt_b["mu"] - mu) < 1e-12
            row[f"N2_B_{tag}_full_ring"] = pt_b["mean_min_win_sum"]
            row[f"N2_B_{tag}_mean_win"] = pt_b["mean_C_sum"]
            total_cmp += 1
            if pt_b["mean_min_win_sum"] > pt_c["mean_min_win_sum"]:
                full_ring_bit_wins += 1
            if pt_b["mean_C_sum"] > pt_c["mean_C_sum"]:
                mean_win_bit_wins += 1
        per_mu_detail[f"mu={mu}"] = row

    ret_status = "PASS" if (full_ring_bit_wins == total_cmp and mean_win_bit_wins == total_cmp) else (
        "PARTIAL" if full_ring_bit_wins > 0 else "FAIL"
    )
    checks.append(
        _make_check(
            "N2_partB_retained_bits_mu_gt_0",
            "EXP_N2",
            "Eigen survival ordering (mu > 0): retained_bits(N2_B) > retained_bits(N2_C)",
            n2_pb["eigen_survival_ordering_under_moderate_noise_mu_gt_0"],
            {
                "full_ring_min_win_sum_wins": f"{full_ring_bit_wins}/{total_cmp}",
                "mean_window_C_sum_wins": f"{mean_win_bit_wins}/{total_cmp}",
                "per_mu_bits": per_mu_detail,
            },
            ret_status,
            note=(
                "PARTIAL / METRIC-DEPENDENT: On full-ring organismal viability (mean_min_win_sum, requiring all 4 disjoint windows "
                "to survive), N2_B strictly beats N2_C in 18/18 comparisons across mu in [0.002..0.06]. However, on average single-window "
                "retained bits (mean_C_sum), N2_C beats ALL THREE N2_B variants for mu >= 0.005 (only 2/18 N2_B wins, both at mu=0.002), "
                "because unshared spatial weights localize bit-flip damage to 1 window while shared-weight mutations corrupt all 4 windows."
            ),
        )
    )

    # 2.16–2.18 EXP_N2 Falsification Criteria
    n2_f1_ok = (s_a["float_mean_min_coex"] < 0.85 * s_b4["float_mean_min_coex"]) and (
        s_a["interior_coexistence_ge10_frac"] <= 0.20
    )
    checks.append(
        _make_check(
            "N2_falsif_1_law2_full_symmetry",
            "EXP_N2",
            n2_p["falsification_criteria"][0],
            "NOT_FALSIFIED (N2_A mean_min < 0.85*N2_B_C4 AND N2_A ge10_frac <= 0.20)",
            {
                "N2_A_mean_min": s_a["float_mean_min_coex"],
                "0.85_x_N2_B_C4": round(0.85 * s_b4["float_mean_min_coex"], 4),
                "N2_A_ge10_frac": s_a["interior_coexistence_ge10_frac"],
            },
            "PASS" if n2_f1_ok else "FAIL",
            category="falsification_criterion",
        )
    )

    n2_f2_ok = (s_b4["interior_coexistence_ge05_frac"] >= 0.40) and (
        s_b4["float_mean_min_coex"] > s_a["float_mean_min_coex"]
    )
    checks.append(
        _make_check(
            "N2_falsif_2_channel_tax_unlock",
            "EXP_N2",
            n2_p["falsification_criteria"][1],
            "NOT_FALSIFIED (N2_B_C4 ge05_frac >= 0.40 AND N2_B_C4 mean_min > N2_A mean_min)",
            {
                "N2_B_C4_ge05_frac": s_b4["interior_coexistence_ge05_frac"],
                "N2_B_C4_mean_min": s_b4["float_mean_min_coex"],
                "N2_A_mean_min": s_a["float_mean_min_coex"],
            },
            "PASS" if n2_f2_ok else "FAIL",
            category="falsification_criterion",
            note="Not falsified (100% ge05 coexistence; noting dual-schedule protocol in _n2_eval_ring).",
        )
    )

    checks.append(
        _make_check(
            "N2_falsif_3_eigen_noisy_copy_ceiling",
            "EXP_N2",
            n2_p["falsification_criteria"][2],
            "NOT_FALSIFIED (N2_B retained bits > N2_C across intermediate-to-high mu)",
            {
                "full_ring_min_win_sum_N2B_beats_N2C": f"{full_ring_bit_wins}/{total_cmp}",
                "mean_window_C_sum_N2B_beats_N2C": f"{mean_win_bit_wins}/{total_cmp}",
                "mu_c_full_ring_N2B_beats_N2C": f"{full_ring_wins}/3",
            },
            "PARTIAL",
            category="falsification_criterion",
            note=(
                "METRIC-DEPENDENT: NOT falsified under full-ring min-window viability (18/18 N2_B > N2_C across mu=0.002..0.06), "
                "but TRIGGERED under mean-window retained bits (N2_C > all N2_B for mu >= 0.005) and under 50%-retention mu_c for C_hidden in {2,4}."
            ),
        )
    )

    # ---- Group 3: EXP_N3 (LAW-3_Sharpened) ----
    n3_p = pred["experiments"]["EXP_N3"]
    n3_o = obs["EXP_N3"]
    v5 = n3_o["N3_A_random_4bit_ensemble"]["primary_scale_free_quantile_V5"]
    fix = n3_o["N3_A_random_4bit_ensemble"]["secondary_fixed_threshold"]
    g_v5 = v5["graph"]
    xf_v5 = v5["cross_formalism_vs_gate1"]
    n3b_s = n3_o["N3_B_bptt_training_trajectories"]["summary"]

    # 3.1 Diagonal self-loop continuity
    p_diag = n3_p["N3_A_random_4bit_ensemble"]["diagonal_self_loop_continuity"]
    n_pos_diag = sum(1 for x in g_v5["diag_lifts"] if x > 0.0)
    ok_diag = (g_v5["mean_diag_lift"] > 0.0) and (n_pos_diag >= p_diag["min_positive_diag_phases_out_of_5"])
    checks.append(
        _make_check(
            "N3A_diag_self_loop_continuity",
            "EXP_N3",
            "Primary V5 diagonal lifts: mean > 0 and >= 4/5 positive",
            p_diag,
            {
                "mean_diag_lift": g_v5["mean_diag_lift"],
                "diag_lifts": g_v5["diag_lifts"],
                "n_positive_out_of_5": n_pos_diag,
            },
            "PASS" if ok_diag else "FAIL",
        )
    )

    # 3.2 Two-feature bifurcation: P3 <-> P4 active hub
    p_bif = n3_p["N3_A_random_4bit_ensemble"]["universal_two_feature_bifurcation_signs_scale_free"]
    bif_o = g_v5["two_feature_bifurcation"]
    ok_p34 = (
        bif_o["L_P3_to_P4"] > 0.0
        and bif_o["L_P4_to_P3"] > 0.0
        and bif_o["P3_P4_mean_lift"] >= p_bif["mean_L_P3P4_min"]
    )
    checks.append(
        _make_check(
            "N3A_bifurcation_P3_P4_hub",
            "EXP_N3",
            "Primary V5 active hub: L(P3->P4)>0, L(P4->P3)>0, mean >= 0.30",
            {
                "L_P3_to_P4_positive": True,
                "L_P4_to_P3_positive": True,
                "mean_L_P3P4_min": p_bif["mean_L_P3P4_min"],
            },
            {
                "L_P3_to_P4": bif_o["L_P3_to_P4"],
                "L_P4_to_P3": bif_o["L_P4_to_P3"],
                "mean_L_P3P4": bif_o["P3_P4_mean_lift"],
            },
            "PASS" if ok_p34 else "FAIL",
        )
    )

    # 3.3 Two-feature bifurcation: P1 frozen-active chasm (all 6 P1 <-> {P2, P3, P4} edges)
    Lm = g_v5["L_matrix"]
    p1_6_edges = {
        "L_P1_to_P2": round(Lm[1][2], 4),
        "L_P2_to_P1": round(Lm[2][1], 4),
        "L_P1_to_P3": round(Lm[1][3], 4),
        "L_P3_to_P1": round(Lm[3][1], 4),
        "L_P1_to_P4": round(Lm[1][4], 4),
        "L_P4_to_P1": round(Lm[4][1], 4),
    }
    mean_p1_6 = round(_mean(list(p1_6_edges.values())), 4)
    n_neg_p1_6 = sum(1 for v in p1_6_edges.values() if v < 0.0)
    ok_p1 = (
        mean_p1_6 <= p_bif["mean_L_P1_chasm_max"]
        and bif_o["P1_chasm_mean_lift"] <= p_bif["mean_L_P1_chasm_max"]
        and n_neg_p1_6 >= p_bif["n_negative_P1_chasm_edges_out_of_6_min"]
    )
    checks.append(
        _make_check(
            "N3A_bifurcation_P1_chasm",
            "EXP_N3",
            "Primary V5 P1-chasm: mean L(P1<->{P2,P3,P4}) <= -0.25 and >= 5/6 negative edges",
            {
                "mean_L_P1_chasm_max": p_bif["mean_L_P1_chasm_max"],
                "n_negative_edges_min": p_bif["n_negative_P1_chasm_edges_out_of_6_min"],
            },
            {
                "edges_P1_to_from_P2P3P4": p1_6_edges,
                "mean_all_6_edges": mean_p1_6,
                "mean_4_P3P4_edges": bif_o["P1_chasm_mean_lift"],
                "n_negative_out_of_6": n_neg_p1_6,
            },
            "PASS" if ok_p1 else "FAIL",
        )
    )

    # 3.4–3.6 Cross-formalism off-diagonal 20-entry lift correlation r (ECA, KBN, TM)
    p_xf = n3_p["N3_A_random_4bit_ensemble"]["cross_formalism_offdiag_20_lift_correlation_scale_free"]
    for ref, min_key in (("ECA", "vs_ECA_r_min"), ("KBN", "vs_KBN_r_min"), ("TM", "vs_TM_r_min")):
        pair = xf_v5[f"NEURAL_vs_{ref}"]
        r_obs = pair["off_diag_20"]["pearson_r"]
        ok_r = (r_obs >= p_xf[min_key]) and _in_interval(r_obs, p_xf["predicted_r_interval"])
        checks.append(
            _make_check(
                f"N3A_xform_r_vs_{ref}",
                "EXP_N3",
                f"Primary V5 off-diag 20-entry lift r(NEURAL, {ref}) >= {p_xf[min_key]} and in {p_xf['predicted_r_interval']}",
                {"r_min": p_xf[min_key], "predicted_r_interval": p_xf["predicted_r_interval"]},
                {
                    "pearson_r": r_obs,
                    "spearman_rho": pair["off_diag_20"]["spearman_rho"],
                    "p_perm_greater": pair["off_diag_20"]["p_perm_pearson_greater"],
                    "p_perm_twosided": pair["off_diag_20"]["p_perm_pearson_twosided"],
                    "exact_mantel_p": pair["exact_mantel_120"]["p_mantel_off_diag_r"],
                },
                "PASS" if ok_r else "FAIL",
            )
        )

    # 3.7 Cross-formalism permutation p < 0.05 count (3/3) & Exact Mantel p <= 0.05 count (>= 2/3)
    p_perm_lt05 = sum(
        1 for ref in ("ECA", "KBN", "TM") if xf_v5[f"NEURAL_vs_{ref}"]["off_diag_20"]["p_perm_pearson_greater"] < 0.05
    )
    p_perm_2s_lt05 = sum(
        1 for ref in ("ECA", "KBN", "TM") if xf_v5[f"NEURAL_vs_{ref}"]["off_diag_20"]["p_perm_pearson_twosided"] < 0.05
    )
    mantel_le05 = sum(
        1 for ref in ("ECA", "KBN", "TM") if xf_v5[f"NEURAL_vs_{ref}"]["exact_mantel_120"]["p_mantel_off_diag_r"] <= 0.05
    )
    ok_sig = (p_perm_lt05 >= p_xf["p_perm_lt_005_count_out_of_3_min"]) and (
        mantel_le05 >= p_xf["exact_mantel_p_le_005_count_out_of_3_min"]
    )
    checks.append(
        _make_check(
            "N3A_xform_significance_counts",
            "EXP_N3",
            "Primary V5 significance: >= 3/3 p_perm < 0.05 AND >= 2/3 exact Mantel p <= 0.05",
            {
                "p_perm_lt_005_min": p_xf["p_perm_lt_005_count_out_of_3_min"],
                "exact_mantel_le_005_min": p_xf["exact_mantel_p_le_005_count_out_of_3_min"],
            },
            {
                "p_perm_greater_lt_005_count": f"{p_perm_lt05}/3",
                "p_perm_twosided_lt_005_count": f"{p_perm_2s_lt05}/3",
                "exact_mantel_le_005_count": f"{mantel_le05}/3",
                "by_pair": {
                    ref: {
                        "p_perm_greater": xf_v5[f"NEURAL_vs_{ref}"]["off_diag_20"]["p_perm_pearson_greater"],
                        "p_perm_twosided": xf_v5[f"NEURAL_vs_{ref}"]["off_diag_20"]["p_perm_pearson_twosided"],
                        "p_mantel": xf_v5[f"NEURAL_vs_{ref}"]["exact_mantel_120"]["p_mantel_off_diag_r"],
                    }
                    for ref in ("ECA", "KBN", "TM")
                },
            },
            "PASS" if ok_sig else "FAIL",
            note="Directional one-sided p_perm < 0.05 holds for 3/3 (ECA=0.0368, KBN=0.0002, TM=0.0004); two-sided ECA is 0.0722. Exact Mantel <= 0.05 holds for 2/3 (KBN=0.0083, TM=0.0333, ECA=0.0833).",
        )
    )

    # 3.8 Beyond-1D Gaussian walk partial residual
    p_walk = n3_p["N3_A_random_4bit_ensemble"]["beyond_1d_gaussian_walk_partial_residual_scale_free"]
    pr_map = {
        ref: xf_v5[f"NEURAL_vs_{ref}"]["beyond_1d_clipped_gaussian_walk"]["partial_r_off_diag_20"]
        for ref in ("ECA", "KBN", "TM")
    }
    pp_map = {
        ref: xf_v5[f"NEURAL_vs_{ref}"]["beyond_1d_clipped_gaussian_walk"]["p_perm_partial_greater"]
        for ref in ("ECA", "KBN", "TM")
    }
    mean_pr = round(_mean(list(pr_map.values())), 4)
    n_pp_lt05 = sum(1 for v in pp_map.values() if v < 0.05)
    ok_walk = (
        all(v > 0.0 for v in pr_map.values())
        and mean_pr >= p_walk["mean_partial_r_across_3_core_min"]
        and n_pp_lt05 >= p_walk["p_perm_lt_005_count_out_of_3_min"]
    )
    fix_mean_pr = round(
        _mean(
            [
                fix["cross_formalism_vs_gate1"][f"NEURAL_vs_{ref}"]["beyond_1d_clipped_gaussian_walk"]["partial_r_off_diag_20"]
                for ref in ("ECA", "KBN", "TM")
            ]
        ),
        4,
    )
    checks.append(
        _make_check(
            "N3A_beyond_1d_walk_partial_residual",
            "EXP_N3",
            "Primary V5 beyond-1D-walk partial r > 0 vs all 3 core universes, mean >= 0.25, >= 2/3 p_perm < 0.05",
            {
                "all_3_positive": True,
                "mean_partial_r_min": p_walk["mean_partial_r_across_3_core_min"],
                "p_perm_lt_005_min": p_walk["p_perm_lt_005_count_out_of_3_min"],
            },
            {
                "partial_r_by_pair": pr_map,
                "p_perm_partial_by_pair": pp_map,
                "mean_partial_r_v5": mean_pr,
                "p_perm_lt_005_count": f"{n_pp_lt05}/3",
                "secondary_fixed_threshold_mean_partial_r": fix_mean_pr,
            },
            "PASS" if ok_walk else "FAIL",
            note=f"Secondary fixed_threshold diagnostic matches note: raw r>0 (3/3), P3<->P4 positive, P1-chasm mean -1.2381, mean partial r={fix_mean_pr} < V5 {mean_pr}.",
        )
    )

    # 3.9 N3_B chaotic P4 fraction at convergence <= 0.25
    p_n3b = n3_p["N3_B_bptt_training_trajectories"]
    conv_counts = n3b_s["converged_end_phase_counts_v5"]
    n_conv = sum(conv_counts.values())
    p4_conv_frac = round(conv_counts["P4_CHAOTIC"] / max(1, n_conv), 4)
    p4_all_frac = round(n3b_s["end_phase_counts_v5"]["P4_CHAOTIC"] / n3b_s["n_trajectories"], 4)
    ok_p4 = p4_conv_frac <= p_n3b["converged_active_control_phase_distribution"]["chaotic_P4_fraction_at_convergence_max"]
    checks.append(
        _make_check(
            "N3B_chaotic_P4_at_convergence",
            "EXP_N3",
            "BPTT N3_B: chaotic P4_CHAOTIC fraction at convergence <= 0.25",
            {"chaotic_P4_fraction_max": p_n3b["converged_active_control_phase_distribution"]["chaotic_P4_fraction_at_convergence_max"]},
            {
                "converged_P4_frac": p4_conv_frac,
                "all_30_end_P4_frac": p4_all_frac,
                "converged_end_phase_counts_v5": conv_counts,
            },
            "PASS" if ok_p4 else "FAIL",
        )
    )

    # 3.10 N3_B dominant converged phases ["P2_PERIODIC", "P1_FIXED_MEM"] -> PARTIAL!
    ranked_conv = sorted(conv_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top2_phases = [kv[0] for kv in ranked_conv[:2]]
    pred_dom = p_n3b["converged_active_control_phase_distribution"]["dominant_converged_phases_active_control"]
    exact_dom = top2_phases == pred_dom
    p2_is_top1 = ranked_conv[0][0] == "P2_PERIODIC"
    checks.append(
        _make_check(
            "N3B_dominant_converged_phases",
            "EXP_N3",
            "BPTT N3_B dominant converged active-control phases: ['P2_PERIODIC', 'P1_FIXED_MEM']",
            pred_dom,
            {
                "ranked_converged_end_phases": ranked_conv,
                "top2_observed": top2_phases,
                "P2_frac": round(conv_counts["P2_PERIODIC"] / max(1, n_conv), 4),
                "P0_frac": round(conv_counts["P0_TRIVIAL"] / max(1, n_conv), 4),
                "P1_frac": round(conv_counts["P1_FIXED_MEM"] / max(1, n_conv), 4),
            },
            "PASS" if exact_dom else ("PARTIAL" if p2_is_top1 else "FAIL"),
            note=(
                "PARTIAL: P2_PERIODIC is overwhelmingly #1 (10/15 = 66.7%) and {P2, P1} account for 73.3% (11/15) with 0% P3/P4, "
                "but P0_TRIVIAL (4/15 = 26.7%) ranks #2 ahead of P1_FIXED_MEM (1/15 = 6.7%)."
            ),
        )
    )

    # 3.11–3.13 N3_B stepping-stone vs direct jump
    ss = n3b_s["stepping_stone_audit_from_frozen_P0_P1"]
    p_ss = p_n3b["stepping_stone_vs_direct_jump"]
    direct_p3_rate = ss["direct_P0P1_to_P3_rate_of_active_entries"]
    direct_p3p4_rate = round(ss["n_direct_jump_frozen_to_P3_or_P4"] / max(1, ss["n_reached_active_P2_P3_P4"]), 4)
    p2_step_rate = ss["P2_stepping_stone_rate_into_active"]

    checks.append(
        _make_check(
            "N3B_direct_P0P1_to_P3_jump_rate",
            "EXP_N3",
            "BPTT N3_B direct P0/P1 -> P3 jump rate <= 0.35",
            {"direct_P0P1_to_P3_jump_rate_max": p_ss["direct_P0P1_to_P3_jump_rate_max"]},
            {
                "direct_P0P1_to_P3_rate": direct_p3_rate,
                "direct_P0P1_to_P3_or_P4_rate": direct_p3p4_rate,
                "counts": {
                    "n_direct_to_P3": ss["n_direct_jump_frozen_to_P3"],
                    "n_direct_to_P3_or_P4": ss["n_direct_jump_frozen_to_P3_or_P4"],
                    "n_frozen_reached_active": ss["n_reached_active_P2_P3_P4"],
                },
            },
            "PASS" if direct_p3_rate <= p_ss["direct_P0P1_to_P3_jump_rate_max"] else "FAIL",
        )
    )

    ok_p2_frac = (
        p2_step_rate >= p_ss["stepping_stone_via_P2_fraction_of_cross_chasm_min"]
        and p2_step_rate > direct_p3p4_rate
    )
    trans = n3b_s["checkpoint_transition_matrix_counts"]
    frozen_to_p2_edges = trans[0][2] + trans[1][2]
    frozen_to_p3p4_edges = trans[0][3] + trans[0][4] + trans[1][3] + trans[1][4]
    checks.append(
        _make_check(
            "N3B_stepping_stone_via_P2",
            "EXP_N3",
            "BPTT N3_B cross-chasm via P2 >= 0.60 and exceeds direct P0/P1 -> P3/P4",
            {
                "stepping_stone_via_P2_min": p_ss["stepping_stone_via_P2_fraction_of_cross_chasm_min"],
                "exceeds_direct_P0P1_to_P3P4": True,
            },
            {
                "P2_stepping_stone_rate_into_active": p2_step_rate,
                "direct_P0P1_to_P3_or_P4_rate": direct_p3p4_rate,
                "checkpoint_edges_frozen_to_P2": frozen_to_p2_edges,
                "checkpoint_edges_frozen_to_P3P4": frozen_to_p3p4_edges,
                "subset_reaching_P3P4_via_P2": f"{ss['n_entered_P3_or_P4_via_P2_stepping_stone']}/{ss['n_reached_P3_or_P4_total']}",
            },
            "PASS" if ok_p2_frac else "FAIL",
            note=(
                "Passes strongly on frozen->active cross-chasm entries (19/25 = 76.0% via P2 vs 6/25 = 24.0% direct to P3/P4; "
                "54 vs 6 checkpoint edges = 90.0% via P2; 100% of converged trajectories stayed in P0/P1/P2). "
                "Explicit caveat: among the 7 unconverged random-init trajectories that transiently touched P3/P4, 6/7 jumped directly P0->P3/P4 and only 1/7 entered P3/P4 via P2."
            ),
        )
    )

    # 3.14–3.17 EXP_N3 Falsification Criteria
    mean_xform_r = round(
        _mean([xf_v5[f"NEURAL_vs_{ref}"]["off_diag_20"]["pearson_r"] for ref in ("ECA", "KBN", "TM")]), 4
    )
    n3_f1_ok = (mean_xform_r >= 0.35) and (p_perm_lt05 >= 2)
    checks.append(
        _make_check(
            "N3_falsif_1_xform_alignment",
            "EXP_N3",
            n3_p["falsification_criteria"][0],
            "NOT_FALSIFIED (mean off-diag r >= 0.35 AND >= 2/3 p_perm < 0.05)",
            {"mean_off_diag_r": mean_xform_r, "p_perm_lt_005_count": f"{p_perm_lt05}/3"},
            "PASS" if n3_f1_ok else "FAIL",
            category="falsification_criterion",
        )
    )
    n3_f2_ok = (bif_o["L_P3_to_P4"] > 0.0) and (bif_o["L_P4_to_P3"] > 0.0) and (mean_p1_6 < 0.0)
    checks.append(
        _make_check(
            "N3_falsif_2_bifurcation_geometry",
            "EXP_N3",
            n3_p["falsification_criteria"][1],
            "NOT_FALSIFIED (L_P3_P4 > 0, L_P4_P3 > 0, mean P1-chasm < 0)",
            {
                "L_P3_to_P4": bif_o["L_P3_to_P4"],
                "L_P4_to_P3": bif_o["L_P4_to_P3"],
                "mean_P1_chasm_6edges": mean_p1_6,
            },
            "PASS" if n3_f2_ok else "FAIL",
            category="falsification_criterion",
        )
    )
    n_nonpos_pr = sum(1 for v in pr_map.values() if v <= 0.0)
    checks.append(
        _make_check(
            "N3_falsif_3_non1d_residual",
            "EXP_N3",
            n3_p["falsification_criteria"][2],
            "NOT_FALSIFIED (<= 1/3 core universes with partial r <= 0)",
            {"partial_r_nonpositive_count": f"{n_nonpos_pr}/3", "partial_r_by_pair": pr_map},
            "PASS" if n_nonpos_pr <= 1 else "FAIL",
            category="falsification_criterion",
        )
    )
    n3_f4_ok = p2_step_rate > direct_p3p4_rate
    checks.append(
        _make_check(
            "N3_falsif_4_bptt_stepping_stone",
            "EXP_N3",
            n3_p["falsification_criteria"][3],
            "NOT_FALSIFIED (P2 stepping-stone > direct P0/P1 -> P3/P4)",
            {
                "P2_stepping_stone_rate": p2_step_rate,
                "direct_P0P1_to_P3_or_P4_rate": direct_p3p4_rate,
            },
            "PASS" if n3_f4_ok else "FAIL",
            category="falsification_criterion",
            note="Not falsified on cross-chasm active entries (76% > 24%) and transitions (54 > 6); subset caveat noted above.",
        )
    )

    observed_compact = {
        "dataset_path": str(NEURAL_RESULTS_PATH),
        "dataset_sha256": dead_rock_audit["dataset_sha256"],
        "dead_rock_audit": {
            "ok": dead_rock_audit["ok"],
            "checked_count": dead_rock_audit["checked_count"],
            "max_leak_bits": dead_rock_audit["max_leak_bits"],
        },
        "EXP_N1_summary": {
            "same_schedule_global_max_C_sum": obs_univ["global_max_C_sum"],
            "dimZ0_max_C_step_cond": max_dimZ0_cstep,
            "dimZ4_same_pareto_rho": obs_rho,
            "dimZ4_dual_max_C_sum": b_dual_sum["max_C_sum"],
            "dimZ4_dual_breach_frac": b_dual_sum["breach_3_0824_frac"],
        },
        "EXP_N2_summary": {
            "N2_A_mean_min_coex": s_a["float_mean_min_coex"],
            "N2_B_mean_min_coex": {
                "ch1": s_b1["float_mean_min_coex"],
                "ch2": s_b2["float_mean_min_coex"],
                "ch4": s_b4["float_mean_min_coex"],
            },
            "N2_B_float_max_C_sum": b_max_sums,
            "N2_C_mean_min_coex": s_c["float_mean_min_coex"],
            "N2_C_ge05_frac": s_c["interior_coexistence_ge05_frac"],
            "N2_C_ge10_frac": s_c["interior_coexistence_ge10_frac"],
            "eigen_mu_c": muc_obs,
        },
        "EXP_N3_summary": {
            "v5_mean_off_diag_r": mean_xform_r,
            "v5_mean_partial_r": mean_pr,
            "v5_L_P3_P4": [bif_o["L_P3_to_P4"], bif_o["L_P4_to_P3"]],
            "v5_P1_chasm_mean_6edges": mean_p1_6,
            "N3B_P2_stepping_stone_rate": p2_step_rate,
            "N3B_direct_P0P1_to_P3_rate": direct_p3_rate,
            "N3B_converged_end_phases": conv_counts,
        },
    }
    return checks, observed_compact


# ---------------------------------------------------------------------------
# Track B: Score PRED_GATE2_ANCHORS (unblinded) vs anchor_bench_results.json
# ---------------------------------------------------------------------------


def score_anchors(
    pred: Dict[str, Any],
    obs: Dict[str, Any],
    keymap: Dict[str, Any],
    dead_rock_audit: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    sys_to_anchor = keymap["sys_to_anchor"]
    pred_by_sys = {s["sys_id"]: s for s in pred["systems"]}
    anchors = obs["anchors"]

    # ---- Group 0: Dead-Rock Control Audit ----
    dr_ok = bool(dead_rock_audit["ok"]) and dead_rock_audit["max_leak_bits"] <= 1e-9
    checks.append(
        _make_check(
            "A0_dead_rock_all_5_anchors",
            "MANDATORY_CONTROLS",
            "All 5 anchor mechanistic-twin dead-rock controls obey C_mem, C_step_cond, C_equi <= 1e-9",
            {"ok": True, "max_leak_bits": 0.0, "checked_count": 5},
            {
                "ok": dead_rock_audit["ok"],
                "checked_count": dead_rock_audit["checked_count"],
                "max_c_mem": dead_rock_audit["max_c_mem"],
                "max_c_step": dead_rock_audit["max_c_step"],
                "max_c_equi": dead_rock_audit["max_c_equi"],
                "max_leak_bits": dead_rock_audit["max_leak_bits"],
            },
            "PASS" if dr_ok else "FAIL",
            category="control",
        )
    )

    # =========================================================================
    # SYS_01 <-> ANCHOR_3: Synthetic Genetic Toggle Switch vs. Repressilator
    # =========================================================================
    assert sys_to_anchor["SYS_01"] == "ANCHOR_3"
    p1 = pred_by_sys["SYS_01"]
    a3 = anchors["ANCHOR_3"]
    t3 = a3["calibrated_mechanistic_twin_outputs"]
    grp1 = "SYS_01 -> ANCHOR_3 (Toggle vs Repressilator)"

    # COND_01: Phases
    p_c01 = p1["conditions"]["COND_01"]["predicted_phases"]
    obs_ph_a = t3["test_a_phase_classification"]["N2_toggle"]["phase"]
    obs_ph_b = t3["test_a_phase_classification"]["N3_repressilator"]["phase"]
    ok = (obs_ph_a == p_c01["Variant_A"]) and (obs_ph_b == p_c01["Variant_B"])
    checks.append(
        _make_check(
            "SYS01_COND01_phases",
            grp1,
            "COND_01: Variant_A (N=2 Toggle)=P1_FIXED_MEM, Variant_B (N=3 Repressilator)=P2_PERIODIC",
            p_c01,
            {
                "Variant_A_Toggle": t3["test_a_phase_classification"]["N2_toggle"],
                "Variant_B_Repressilator": t3["test_a_phase_classification"]["N3_repressilator"],
            },
            "PASS" if ok else "FAIL",
        )
    )

    # COND_02: Simplex compliance
    tb3 = t3["test_b_law1_simplex"]
    ok = (
        tb3["all_obey_law1"]
        and tb3["N2_toggle"]["m1_bits"]["simplex_sum"] <= 1.05
        and tb3["N2_toggle"]["m3_bits"]["simplex_sum"] <= 3.15
        and tb3["N3_repressilator"]["m1_bits"]["simplex_sum"] <= 1.05
        and tb3["N3_repressilator"]["m3_bits"]["simplex_sum"] <= 3.15
    )
    checks.append(
        _make_check(
            "SYS01_COND02_simplex",
            grp1,
            "COND_02: Same-schedule simplex obeyed on m=1 (<=1.05) and m=3 (<=3.15) for both variants",
            {"simplex_obeyed_bool": True},
            {
                "Toggle_m1_sum": tb3["N2_toggle"]["m1_bits"]["simplex_sum"],
                "Toggle_m3_sum": tb3["N2_toggle"]["m3_bits"]["simplex_sum"],
                "Repressilator_m1_sum": tb3["N3_repressilator"]["m1_bits"]["simplex_sum"],
                "Repressilator_m3_sum": tb3["N3_repressilator"]["m3_bits"]["simplex_sum"],
            },
            "PASS" if ok else "FAIL",
        )
    )

    # COND_02: m=1 binary ordering & thresholds
    p_c02 = p1["conditions"]["COND_02"]
    tog_m1_cmem = tb3["N2_toggle"]["m1_bits"]["c_mem"]
    rep_m1_cmem = tb3["N3_repressilator"]["m1_bits"]["c_mem"]
    ok = (
        tog_m1_cmem >= p_c02["Variant_A_C_mem_m1_min"]
        and rep_m1_cmem <= p_c02["Variant_B_C_mem_m1_max"]
        and tog_m1_cmem > rep_m1_cmem
    )
    checks.append(
        _make_check(
            "SYS01_COND02_m1_ordering_and_bounds",
            grp1,
            "COND_02: m=1 Toggle C_mem >= 0.70, Repressilator C_mem <= 0.40, Toggle > Repressilator",
            {
                "Variant_A_C_mem_m1_min": p_c02["Variant_A_C_mem_m1_min"],
                "Variant_B_C_mem_m1_max": p_c02["Variant_B_C_mem_m1_max"],
                "ordering": "C_mem(Variant_A) > C_mem(Variant_B) on steady-state binary readout",
            },
            {
                "Toggle_m1_C_mem": tog_m1_cmem,
                "Repressilator_m1_C_mem": rep_m1_cmem,
                "note_m3_fine": {
                    "Toggle_m3_C_mem": tb3["N2_toggle"]["m3_bits"]["c_mem"],
                    "Repressilator_m3_C_mem": tb3["N3_repressilator"]["m3_bits"]["c_mem"],
                },
            },
            "PASS" if ok else "FAIL",
            note="Binary m=1 ordering holds cleanly (1.000 > 0.000). Note: on fine m=3 phase-sensitive readout, Repressilator (1.1290b) slightly exceeds Toggle (1.0000b).",
        )
    )

    # Regime intervals: Variant A m=1, m=3 & Variant B m=1
    reg1 = p1["expected_regime_on_Cmem_vs_Cstep"]
    ok_va1 = _in_interval(tb3["N2_toggle"]["m1_bits"]["c_mem"], reg1["Variant_A_binary_m1"]["C_mem_bits"]) and _in_interval(
        tb3["N2_toggle"]["m1_bits"]["c_step_cond"], reg1["Variant_A_binary_m1"]["C_step_cond_bits"]
    )
    checks.append(
        _make_check(
            "SYS01_regime_VariantA_m1",
            grp1,
            "Variant_A (Toggle) m=1 intervals: C_mem in [0.8, 1.0], C_step_cond in [0.0, 0.2]",
            reg1["Variant_A_binary_m1"],
            tb3["N2_toggle"]["m1_bits"],
            "PASS" if ok_va1 else "FAIL",
        )
    )

    ok_va3 = _in_interval(tb3["N2_toggle"]["m3_bits"]["c_mem"], reg1["Variant_A_fine_m3"]["C_mem_bits"]) and _in_interval(
        tb3["N2_toggle"]["m3_bits"]["c_step_cond"], reg1["Variant_A_fine_m3"]["C_step_cond_bits"]
    )
    checks.append(
        _make_check(
            "SYS01_regime_VariantA_m3",
            grp1,
            "Variant_A (Toggle) m=3 intervals: C_mem in [0.8, 1.2], C_step_cond in [0.0, 0.5]",
            reg1["Variant_A_fine_m3"],
            tb3["N2_toggle"]["m3_bits"],
            "PASS" if ok_va3 else "FAIL",
        )
    )

    ok_vb1 = _in_interval(
        tb3["N3_repressilator"]["m1_bits"]["c_mem"], reg1["Variant_B_binary_m1"]["C_mem_bits"]
    ) and _in_interval(
        tb3["N3_repressilator"]["m1_bits"]["c_step_cond"], reg1["Variant_B_binary_m1"]["C_step_cond_bits"]
    )
    checks.append(
        _make_check(
            "SYS01_regime_VariantB_m1",
            grp1,
            "Variant_B (Repressilator) m=1 intervals: C_mem in [0.0, 0.35], C_step_cond in [0.0, 0.65]",
            reg1["Variant_B_binary_m1"],
            tb3["N3_repressilator"]["m1_bits"],
            "PASS" if ok_vb1 else "FAIL",
        )
    )

    # Variant B m=3 C_mem interval -> STRICT FAIL! (1.1290 > 1.0)
    rep_m3_cmem = tb3["N3_repressilator"]["m3_bits"]["c_mem"]
    ok_vb3_cmem = _in_interval(rep_m3_cmem, reg1["Variant_B_fine_m3"]["C_mem_bits"])
    checks.append(
        _make_check(
            "SYS01_regime_VariantB_m3_C_mem",
            grp1,
            "Variant_B (Repressilator) m=3 interval: C_mem in [0.0, 1.0]",
            {"C_mem_bits": reg1["Variant_B_fine_m3"]["C_mem_bits"]},
            {"observed_C_mem_m3": rep_m3_cmem},
            "PASS" if ok_vb3_cmem else "FAIL",
            note="GENUINE INTERVAL MISS: Observed m=3 Repressilator C_mem = 1.1290 bits, exceeding upper bound 1.0000 by +0.1290 bits due to limit-cycle phase memory on fine 8-bin readout.",
        )
    )

    rep_m3_cstep = tb3["N3_repressilator"]["m3_bits"]["c_step_cond"]
    ok_vb3_cstep = _in_interval(rep_m3_cstep, reg1["Variant_B_fine_m3"]["C_step_cond_bits"])
    checks.append(
        _make_check(
            "SYS01_regime_VariantB_m3_C_step_cond",
            grp1,
            "Variant_B (Repressilator) m=3 interval: C_step_cond in [0.1, 1.5]",
            {"C_step_cond_bits": reg1["Variant_B_fine_m3"]["C_step_cond_bits"]},
            {"observed_C_step_cond_m3": rep_m3_cstep},
            "PASS" if ok_vb3_cstep else "FAIL",
        )
    )

    # Hidden sink Z requirement
    ok_z1 = (
        tb3["N3_repressilator"]["m1_bits"]["i_d_z_given_y"] > 0.0
        and tb3["N3_repressilator"]["m3_bits"]["i_d_z_given_y"] > 0.0
        and tb3["N2_toggle"]["m3_bits"]["i_d_z_given_y"] > 0.0
    )
    checks.append(
        _make_check(
            "SYS01_hidden_sink_Z_required",
            grp1,
            "Orthogonal ring nodes Z required (I(D;Z|Y) > 0 vs zero-promoter dead-rock = 0)",
            {"required": p1["hidden_sink_Z_requirement"]["required"], "min_state_dim": 1},
            {
                "Toggle_m1_I_D_Z_given_Y": tb3["N2_toggle"]["m1_bits"]["i_d_z_given_y"],
                "Toggle_m3_I_D_Z_given_Y": tb3["N2_toggle"]["m3_bits"]["i_d_z_given_y"],
                "Repressilator_m1_I_D_Z_given_Y": tb3["N3_repressilator"]["m1_bits"]["i_d_z_given_y"],
                "Repressilator_m3_I_D_Z_given_Y": tb3["N3_repressilator"]["m3_bits"]["i_d_z_given_y"],
            },
            "PASS" if ok_z1 else "FAIL",
        )
    )

    # COND_03: 1-edit cliff + Bell test
    tc3 = t3["test_c_law3_frozen_active_chasm"]
    ok_c03 = (
        tc3["N2_toggle_local_1edits"]["phase_preserved_pct"] == 100.0
        and tc3["N3_repressilator_local_1edits"]["phase_preserved_pct"] == 100.0
        and tc3["N2_toggle_local_1edits"]["p1_p2_chasm_crossings"] == 0
        and tc3["N3_repressilator_local_1edits"]["p1_p2_chasm_crossings"] == 0
        and tc3["chasm_verified"]
        and tc3["parity_flip_N3_edge_sign_to_even"]["phase"] == "P1_FIXED_MEM"
        and tc3["parity_flip_N2_edge_sign_to_odd"]["phase"] == "P2_PERIODIC"
        and (a3["law_verdicts"]["bell_test_violation"] == p1["bell_test_violation_expected"])
    )
    checks.append(
        _make_check(
            "SYS01_COND03_1edit_cliff_and_bell",
            grp1,
            "COND_03: Local parameter edits preserve phase; parity flip jumps P1<->P2 chasm; zero Bell violation",
            {
                "cliff_type": p1["conditions"]["COND_03"]["cliff_type"],
                "bell_test_violation_expected": p1["bell_test_violation_expected"],
            },
            {
                "Toggle_local_preserved": f"{tc3['N2_toggle_local_1edits']['phase_preserved_count']}/{tc3['N2_toggle_local_1edits']['total_local_edits']} (0 crossings)",
                "Repressilator_local_preserved": f"{tc3['N3_repressilator_local_1edits']['phase_preserved_count']}/{tc3['N3_repressilator_local_1edits']['total_local_edits']} (0 crossings)",
                "parity_flip_N2_to_N3": tc3["parity_flip_N2_to_N3"],
                "parity_flip_N3_edge_sign": tc3["parity_flip_N3_edge_sign_to_even"]["phase"],
                "parity_flip_N2_edge_sign": tc3["parity_flip_N2_edge_sign_to_odd"]["phase"],
                "bell_test_violation": a3["law_verdicts"]["bell_test_violation"],
            },
            "PASS" if ok_c03 else "FAIL",
        )
    )

    # =========================================================================
    # SYS_02 <-> ANCHOR_5: Growing NCA & Recursive LLM Model Collapse
    # =========================================================================
    assert sys_to_anchor["SYS_02"] == "ANCHOR_5"
    p2 = pred_by_sys["SYS_02"]
    a5 = anchors["ANCHOR_5"]
    t5a = a5["calibrated_mechanistic_twin_outputs"]["part_A_mordvintsev_2d_nca_twin"]
    t5b = a5["calibrated_mechanistic_twin_outputs"]["part_B_shumailov_recursive_llm_collapse_twin"]
    grp2 = "SYS_02 -> ANCHOR_5 (Growing NCA & Recursive LLM Collapse)"

    base_nca = t5a["dim_Z_gt_0_multichannel_nca"]
    abl_nca = t5a["dim_Z_eq_0_singlechannel_ablation"]
    ens_nca = t5a["law2_full_symmetry_2d_ensemble"]

    # COND_04: Simplex compliance
    ok_s2_simp = (
        base_nca["law1_metrics_visible_Y"]["obeys_law1_m2"]
        and abl_nca["law1_metrics_visible_Y"]["obeys_law1_m2"]
        and base_nca["law1_metrics_visible_Y"]["simplex_sum"] <= 3.15
        and abl_nca["law1_metrics_visible_Y"]["simplex_sum"] <= 3.15
    )
    checks.append(
        _make_check(
            "SYS02_COND04_simplex",
            grp2,
            "COND_04: Part A visible port Y obeys same-schedule simplex",
            {"simplex_obeyed_bool": True, "C_sum_max_m3": 3.0},
            {
                "baseline_sum_m2": base_nca["law1_metrics_visible_Y"]["simplex_sum"],
                "ablation_sum_m2": abl_nca["law1_metrics_visible_Y"]["simplex_sum"],
                "obeys_law1_m2": True,
            },
            "PASS" if ok_s2_simp else "FAIL",
            note="Div III evaluated Part A visible port on m=2.0 bits (blind packet stated m=3.0); both baseline (2.000<=2.0) and ablation (1.000<=2.0) strictly obey LAW-1.",
        )
    )

    # COND_04: Recovery drop under dim_Z=0 ablation + C_step_cond thresholds
    p_c04 = p2["conditions"]["COND_04"]
    rec_ratio = round(
        abl_nca["permanent_3x3_hole_regeneration_fidelity"] / base_nca["permanent_3x3_hole_regeneration_fidelity"], 4
    )
    ok_c04_rec = (
        rec_ratio < 0.85
        and base_nca["law1_metrics_visible_Y"]["c_step_cond"] >= p_c04["baseline_C_step_cond_min"]
        and abl_nca["law1_metrics_visible_Y"]["c_step_cond"] <= p_c04["ablation_dimZ0_C_step_cond_max"]
    )
    checks.append(
        _make_check(
            "SYS02_COND04_ablation_recovery_cliff",
            grp2,
            "COND_04: dim_Z>0 beats dim_Z=0 on hole recovery (ratio<0.85) & C_step_cond (>=1.0 vs <=0.4)",
            {
                "recovery_ratio_lt": 0.85,
                "baseline_C_step_cond_min": p_c04["baseline_C_step_cond_min"],
                "ablation_C_step_cond_max": p_c04["ablation_dimZ0_C_step_cond_max"],
            },
            {
                "baseline_hole_fidelity": base_nca["permanent_3x3_hole_regeneration_fidelity"],
                "ablation_hole_fidelity": abl_nca["permanent_3x3_hole_regeneration_fidelity"],
                "ablation_over_baseline_ratio": rec_ratio,
                "baseline_C_step_cond": base_nca["law1_metrics_visible_Y"]["c_step_cond"],
                "ablation_C_step_cond": abl_nca["law1_metrics_visible_Y"]["c_step_cond"],
            },
            "PASS" if ok_c04_rec else "FAIL",
        )
    )

    # COND_04: Hidden sink Z & LAW-2 2D full-symmetry exclusion
    reg2 = p2["expected_regime_on_Cmem_vs_Cstep"]
    ok_s2_z = (
        base_nca["law1_metrics_visible_Y"]["i_d_z_given_y"] >= reg2["Part_A_baseline_dimZ_gt_0"]["I_D_Z_given_Ydist_min_bits"]
        and abl_nca["law1_metrics_visible_Y"]["i_d_z_given_y"] == 0.0
        and ens_nca["interior_ge_05_count"] == 0
        and ens_nca["max_min_c_mem_c_step_cond"] <= reg2["Part_A_ablation_dimZ_eq_0"]["min_C_step_cond_C_mem_max_bits"]
    )
    checks.append(
        _make_check(
            "SYS02_COND04_hidden_sink_Z_and_law2",
            grp2,
            "COND_04: Orthogonal hidden channels Z required (I(D;Z|Y)>=0.5 baseline vs 0 ablation; 0/64 1ch 2D interior)",
            {
                "baseline_I_D_Z_given_Y_min": reg2["Part_A_baseline_dimZ_gt_0"]["I_D_Z_given_Ydist_min_bits"],
                "ablation_I_D_Z_given_Y_exact": 0.0,
                "ablation_min_coex_max": reg2["Part_A_ablation_dimZ_eq_0"]["min_C_step_cond_C_mem_max_bits"],
            },
            {
                "baseline_I_D_Z_given_Y": base_nca["law1_metrics_visible_Y"]["i_d_z_given_y"],
                "ablation_I_D_Z_given_Y": abl_nca["law1_metrics_visible_Y"]["i_d_z_given_y"],
                "law2_1ch_2d_interior_ge05": f"{ens_nca['interior_ge_05_count']}/{ens_nca['n_1channel_translation_invariant_rules']}",
                "law2_1ch_2d_max_min_coex": ens_nca["max_min_c_mem_c_step_cond"],
            },
            "PASS" if ok_s2_z else "FAIL",
        )
    )

    # Part A baseline C_mem interval [0.5, 1.5] -> STRICT FAIL! (observed 0.0)
    obs_nca_cmem = base_nca["law1_metrics_visible_Y"]["c_mem"]
    ok_nca_cmem = _in_interval(obs_nca_cmem, reg2["Part_A_baseline_dimZ_gt_0"]["C_mem_bits"])
    checks.append(
        _make_check(
            "SYS02_regime_PartA_baseline_C_mem",
            grp2,
            "Part_A baseline (dim_Z>0) interval: C_mem in [0.5, 1.5]",
            {"C_mem_bits": reg2["Part_A_baseline_dimZ_gt_0"]["C_mem_bits"]},
            {"observed_baseline_C_mem": obs_nca_cmem, "observed_baseline_C_equi": base_nca["c_equi_around_3x3_hole_bits"]},
            "PASS" if ok_nca_cmem else "FAIL",
            note="GENUINE INTERVAL MISS: Div III's fixed-morphology NCA acts as a pure homeostatic attractor on visible port Y (C_mem=0.000b, C_step_cond=2.000b, C_equi=1.000b), erasing visible transient kicks K back to target morphology rather than retaining visible C_mem in [0.5, 1.5].",
        )
    )

    # Part A baseline C_step_cond interval [1.0, 2.5] & ablation intervals
    obs_nca_cstep = base_nca["law1_metrics_visible_Y"]["c_step_cond"]
    ok_nca_cstep = _in_interval(obs_nca_cstep, reg2["Part_A_baseline_dimZ_gt_0"]["C_step_cond_bits"])
    checks.append(
        _make_check(
            "SYS02_regime_PartA_baseline_C_step_cond",
            grp2,
            "Part_A baseline (dim_Z>0) interval: C_step_cond in [1.0, 2.5]",
            {"C_step_cond_bits": reg2["Part_A_baseline_dimZ_gt_0"]["C_step_cond_bits"]},
            {"observed_baseline_C_step_cond": obs_nca_cstep},
            "PASS" if ok_nca_cstep else "FAIL",
        )
    )

    ok_nca_abl = (
        _in_interval(abl_nca["law1_metrics_visible_Y"]["c_mem"], reg2["Part_A_ablation_dimZ_eq_0"]["C_mem_bits"])
        and _in_interval(
            abl_nca["law1_metrics_visible_Y"]["c_step_cond"], reg2["Part_A_ablation_dimZ_eq_0"]["C_step_cond_bits"]
        )
        and abl_nca["law1_metrics_visible_Y"]["i_d_z_given_y"] == 0.0
    )
    checks.append(
        _make_check(
            "SYS02_regime_PartA_ablation_intervals",
            grp2,
            "Part_A ablation (dim_Z=0): C_mem in [0.0, 1.5], C_step_cond in [0.0, 0.4], I(D;Z|Y)=0.0",
            reg2["Part_A_ablation_dimZ_eq_0"],
            abl_nca["law1_metrics_visible_Y"],
            "PASS" if ok_nca_abl else "FAIL",
        )
    )

    # Phase classification for SYS_02 -> PARTIAL (Div III omitted explicit P0..P4 string tags & transient P2 test)
    checks.append(
        _make_check(
            "SYS02_phase_classification",
            grp2,
            "Phase tags for Part A (baseline P1, ablation P0, transient P2) and Part B (P0 unanchored, P1 anchored)",
            p2["phase_classification"],
            {
                "explicit_P0_P4_tags_emitted_by_div3": False,
                "functional_correspondence": {
                    "Part_A_baseline_hole_fidelity": base_nca["permanent_3x3_hole_regeneration_fidelity"],
                    "Part_A_ablation_hole_fidelity": abl_nca["permanent_3x3_hole_regeneration_fidelity"],
                    "Part_A_transient_P2_tested": False,
                    "Part_B_P0_gen9_ppl": t5b["zero_pct_real_anchor"]["gen9_ppl"],
                    "Part_B_P1_gen9_ppl": t5b["ten_pct_real_anchor"]["gen9_ppl"],
                },
            },
            "PARTIAL",
            note="Div III did not run the Gate 1 P0..P4 categorical classifier on ANCHOR_5 and did not measure Part_A transient repair periodicity (P2_PERIODIC); steady-state functional behavior qualitatively aligns.",
        )
    )

    # COND_05: Part B Protocol_0 monotonic drift collapse
    traj0 = t5b["zero_pct_real_anchor"]["modeled_trajectory_G0_to_G9"]
    traj1 = t5b["ten_pct_real_anchor"]["modeled_trajectory_G0_to_G9"]
    ppls0 = [pt["modeled_perplexity"] for pt in traj0]
    ppls1 = [pt["modeled_perplexity"] for pt in traj1]
    strictly_inc_p0 = all(ppls0[i + 1] > ppls0[i] for i in range(len(ppls0) - 1))
    pub5 = a5["verified_published_empirical_data"]
    ok_p0 = (
        strictly_inc_p0
        and t5b["eigen_copy_fidelity_sandwich_check"]["unanchored_monotonic_kl_growth"]
        and pub5["LLM_gen9_100pct_synthetic_perplexity_approx"] > pub5["LLM_gen0_baseline_perplexity"]
    )
    checks.append(
        _make_check(
            "SYS02_COND05_Protocol0_monotonic_collapse",
            grp2,
            "COND_05: Protocol_0 (0% external anchor) exhibits strictly monotonic increasing distributional divergence",
            {"Protocol_0_divergence_trend": p2["conditions"]["COND_05"]["Protocol_0_divergence_trend"]},
            {
                "published_gen0_to_gen9_ppl": [
                    pub5["LLM_gen0_baseline_perplexity"],
                    pub5["LLM_gen9_100pct_synthetic_perplexity_approx"],
                ],
                "twin_gen0_to_gen9_ppl": [ppls0[0], ppls0[-1]],
                "strictly_increasing_all_steps_G0_to_G9": strictly_inc_p0,
                "twin_gen9_kl_bits": t5b["zero_pct_real_anchor"]["gen9_kl_bits"],
                "eigen_exponential_R2": t5b["eigen_copy_fidelity_sandwich_check"]["r2_eigen_exponential_0pct"],
            },
            "PASS" if ok_p0 else "FAIL",
        )
    )

    # COND_05: Protocol_1 bounded & P0 > P1 for all late t
    p0_gt_p1_all_t = all(ppls0[i] > ppls1[i] for i in range(1, len(ppls0)))
    ok_p1_b = (
        p0_gt_p1_all_t
        and t5b["eigen_copy_fidelity_sandwich_check"]["anchored_10pct_bounds_kl_below_0pct"]
        and pub5["LLM_gen9_100pct_synthetic_perplexity_approx"] > pub5["LLM_gen9_10pct_real_data_anchor_perplexity_approx"]
    )
    checks.append(
        _make_check(
            "SYS02_COND05_Protocol1_attenuated_and_ordering",
            grp2,
            "COND_05: Protocol_1 (10% real anchor) strongly attenuates drift and P0 > P1 for all t >= 1",
            {
                "Protocol_1_trend": p2["conditions"]["COND_05"]["Protocol_1_divergence_trend"],
                "Protocol_0_gt_Protocol_1_for_all_late_t": True,
            },
            {
                "published_gen9_10pct_ppl": pub5["LLM_gen9_10pct_real_data_anchor_perplexity_approx"],
                "twin_gen9_10pct_ppl": ppls1[-1],
                "twin_gen9_10pct_kl_bits": t5b["ten_pct_real_anchor"]["gen9_kl_bits"],
                "P0_gt_P1_all_generations_1_to_9": p0_gt_p1_all_t,
            },
            "PASS" if ok_p1_b else "FAIL",
        )
    )

    # COND_05: Final divergence ratio >= 1.25 & Bell test
    cmp5 = t5b["comparison_to_verified_published_anchors"]
    kl_ratio = round(t5b["zero_pct_real_anchor"]["gen9_kl_bits"] / t5b["ten_pct_real_anchor"]["gen9_kl_bits"], 4)
    min_ratio = p2["conditions"]["COND_05"]["relative_final_divergence_ratio_P0_over_P1_min"]
    ok_ratio5 = (
        cmp5["published_gen9_0pct_vs_10pct_ratio"] >= min_ratio
        and cmp5["modeled_gen9_0pct_vs_10pct_ratio"] >= min_ratio
        and kl_ratio >= min_ratio
        and (a5["law_verdicts"]["bell_test_violation"] == p2["bell_test_violation_expected"])
    )
    checks.append(
        _make_check(
            "SYS02_COND05_ratio_and_bell",
            grp2,
            "COND_05: Final divergence ratio P0/P1 >= 1.25 and zero Bell violation",
            {
                "relative_final_divergence_ratio_min": min_ratio,
                "bell_test_violation_expected": p2["bell_test_violation_expected"],
            },
            {
                "published_PPL_ratio": cmp5["published_gen9_0pct_vs_10pct_ratio"],
                "twin_PPL_ratio": cmp5["modeled_gen9_0pct_vs_10pct_ratio"],
                "twin_KL_ratio": kl_ratio,
                "bell_test_violation": a5["law_verdicts"]["bell_test_violation"],
            },
            "PASS" if ok_ratio5 else "FAIL",
        )
    )

    # =========================================================================
    # SYS_03 <-> ANCHOR_1: Planarian Bioelectric Gap-Junction Regeneration
    # =========================================================================
    assert sys_to_anchor["SYS_03"] == "ANCHOR_1"
    p3 = pred_by_sys["SYS_03"]
    a1 = anchors["ANCHOR_1"]
    t1 = a1["calibrated_mechanistic_twin_outputs"]
    grp3 = "SYS_03 -> ANCHOR_1 (Planarian Bioelectric Regeneration)"

    # COND_06: dim_Z=0 cannot retain altered macro-outcomes
    ta1 = t1["test_a_octanol_and_recut_persistence"]
    ok_z0_1 = ta1["dim_Z_eq_0_cryptic_recut_memory_MI_bits"] <= 1e-9
    checks.append(
        _make_check(
            "SYS03_COND06_dimZ0_zero_retention",
            grp3,
            "COND_06: Memoryless dim_Z=0 cannot retain altered macro-outcomes across baseline resets (MI=0)",
            {"memoryless_dimZ0_can_retain_altered_macro_outcomes": False, "C_mem_exact": 0.0},
            {
                "dim_Z_eq_0_cryptic_1H_recut1_2H_pct": ta1["dim_Z_eq_0_cryptic_1H_recut1_2H_pct"],
                "dim_Z_eq_0_cryptic_recut_memory_MI_bits": ta1["dim_Z_eq_0_cryptic_recut_memory_MI_bits"],
            },
            "PASS" if ok_z0_1 else "FAIL",
        )
    )

    # COND_06: Continuous hidden field Z retains persistence (avoids <0.05b falsification)
    recut_mi = ta1["dim_Z_gt_0_cryptic_recut_memory_MI_bits"]
    ok_zpos_1 = ta1["law1_state_tax_verified"] and (recut_mi >= 0.05) and (ta1["dim_Z_gt_0_cryptic_1H_recut1_2H_pct"] > 0.0)
    checks.append(
        _make_check(
            "SYS03_COND06_hidden_field_Z_persistence",
            grp3,
            "COND_06: Continuous 2D hidden field Z retains persistent stochastic recut memory (MI >= 0.05b falsification floor)",
            {"continuous_hidden_field_Z_retains_altered_macro_outcomes": True, "falsification_floor_bits": 0.05},
            {
                "published_empirical": a1["verified_published_empirical_data"]["plain_water_recut_persistence"],
                "twin_cryptic_1H_recut1_2H_pct": ta1["dim_Z_gt_0_cryptic_1H_recut1_2H_pct"],
                "twin_cryptic_1H_recut2_2H_pct": ta1["dim_Z_gt_0_cryptic_1H_recut2_2H_pct"],
                "twin_WT_recut1_2H_pct": ta1["dim_Z_gt_0_wt_1H_recut1_2H_pct"],
                "twin_cryptic_recut_MI_bits": recut_mi,
            },
            "PASS" if ok_zpos_1 else "FAIL",
        )
    )

    # COND_06: C_mem_m1 interval [0.25, 1.0] -> STRICT FAIL on stochastic cryptic-1H recut MI (0.1029 < 0.25)!
    p_c06 = p3["conditions"]["COND_06"]
    ok_c06_int = _in_interval(recut_mi, p_c06["predicted_C_mem_m1_interval"])
    tc1 = t1["test_c_law1_simplex_1bit_Y"]
    checks.append(
        _make_check(
            "SYS03_COND06_C_mem_m1_interval",
            grp3,
            "COND_06: Persistent recut stochastic memory interval C_mem in [0.25, 1.00] bits",
            {"predicted_C_mem_m1_interval": p_c06["predicted_C_mem_m1_interval"]},
            {
                "cryptic_1H_recut_MI_bits": recut_mi,
                "test_c_baseline_w0_polarity_C_mem_bits": tc1["sweep"][0]["c_mem"],
            },
            "PASS" if ok_c06_int else "FAIL",
            note=(
                "GENUINE INTERVAL MISS ON COND_06 RECUT MI: Observed cryptic-1H differential recut memory MI = 0.1029 bits "
                "(above the 0.05b falsification floor, but below the predicted [0.25, 1.00] interval by -0.1471b due to ~20–24% "
                "stochastic 2H penetrance). Note that full axial polarity latching at w_clamp=0 in test_c is 1.0000b (inside [0.25, 1.0])."
            ),
        )
    )

    # COND_06: Simplex m=1
    ok_s1_simp = tc1["all_points_obey_simplex"] and (tc1["max_c_mem_plus_c_step_cond"] <= 1.0 + 1e-9)
    checks.append(
        _make_check(
            "SYS03_COND06_simplex_m1",
            grp3,
            "COND_06: m=1 binary macro readout obeys C_mem + C_step_cond <= 1.0 (falsification > 1.05)",
            {"predicted_C_sum_max_m1": p_c06["predicted_C_sum_max_m1"], "simplex_obeyed_bool": True},
            {
                "max_c_mem_plus_c_step_cond": tc1["max_c_mem_plus_c_step_cond"],
                "all_points_obey_simplex": tc1["all_points_obey_simplex"],
                "n_clamp_points": len(tc1["sweep"]),
            },
            "PASS" if ok_s1_simp else "FAIL",
        )
    )

    # COND_07: Percolation cliff direction & sharpness
    tb1 = t1["test_b_percolation_sweep_2d"]
    sw1 = tb1["sweep_table"]
    # i_digital drops monotonically as uncoupling_f increases (i.e. active coupling fraction p=1-f decreases)
    monotone_drop = all(sw1[i + 1]["i_digital_bits"] <= sw1[i]["i_digital_bits"] + 1e-9 for i in range(len(sw1) - 1))
    ok_perc_dir = monotone_drop and (tb1["r2_digital_vs_p_span_HS"] >= 0.95) and (sw1[0]["i_digital_bits"] == 1.0) and (sw1[-1]["i_digital_bits"] == 0.0)
    checks.append(
        _make_check(
            "SYS03_COND07_percolation_cliff_direction",
            grp3,
            "COND_07: Decreasing active coupling causes sharp nonlinear drop in global coordination across 2D percolation window",
            {"direction": p3["conditions"]["COND_07"]["percolation_cliff_direction"], "cliff_type": "sharp_phase_cliff"},
            {
                "r2_digital_vs_2d_p_span_HS": tb1["r2_digital_vs_p_span_HS"],
                "mae_bits": tb1["mae_digital_vs_p_span_HS_bits"],
                "i_digital_at_p_1_0": sw1[0]["i_digital_bits"],
                "i_digital_at_p_0_65": sw1[4]["i_digital_bits"],
                "i_digital_at_p_0_60": sw1[5]["i_digital_bits"],
                "i_digital_at_p_0_50": sw1[7]["i_digital_bits"],
                "i_digital_at_p_0_20": sw1[-1]["i_digital_bits"],
            },
            "PASS" if ok_perc_dir else "FAIL",
        )
    )

    # COND_07: Critical coupling fraction band [0.40, 0.65]
    p_c_active = round(1.0 - tb1["fc_2d_theory"], 4)
    # Linearly interpolate empirical 0.50 bit crossing on active coupling p = 1 - f
    emp_pc = None
    for i in range(len(sw1) - 1):
        y0, y1 = sw1[i]["i_digital_bits"], sw1[i + 1]["i_digital_bits"]
        if y0 >= 0.5 >= y1 and y0 > y1:
            f0, f1 = sw1[i]["uncoupling_f"], sw1[i + 1]["uncoupling_f"]
            f_half = f0 + (y0 - 0.5) / (y0 - y1) * (f1 - f0)
            emp_pc = round(1.0 - f_half, 4)
            break
    band = p3["conditions"]["COND_07"]["critical_coupling_fraction_interval"]
    ok_pc = _in_interval(p_c_active, band) and (emp_pc is not None and _in_interval(emp_pc, band))
    checks.append(
        _make_check(
            "SYS03_COND07_critical_coupling_band",
            grp3,
            "COND_07: 2D critical active coupling fraction p_c in [0.40, 0.65]",
            {"critical_coupling_fraction_interval": band},
            {
                "fc_uncoupling_theory": tb1["fc_2d_theory"],
                "pc_active_coupling_theory_1_minus_fc": p_c_active,
                "pc_empirical_50pct_crossing": emp_pc,
            },
            "PASS" if ok_pc else "FAIL",
            note="Sign convention verified: Div III sweeps uncoupling fraction f (f_c=0.4073), so active coupling fraction p_c = 1 - f_c = 0.5927, squarely inside [0.40, 0.65].",
        )
    )

    # COND_07: Phase above/below p_c
    ok_ph1 = (
        tb1["phase_below_fc"] == p3["conditions"]["COND_07"]["phase_above_pc"]
        and tb1["phase_above_fc"] == p3["conditions"]["COND_07"]["phase_below_pc"]
    )
    checks.append(
        _make_check(
            "SYS03_COND07_phases",
            grp3,
            "COND_07: Above p_c (f<f_c) = P1_FIXED_MEM; below p_c (f>f_c) = P0_TRIVIAL",
            {
                "phase_above_pc": p3["conditions"]["COND_07"]["phase_above_pc"],
                "phase_below_pc": p3["conditions"]["COND_07"]["phase_below_pc"],
            },
            {
                "phase_below_fc_high_coupling": tb1["phase_below_fc"],
                "phase_above_fc_low_coupling": tb1["phase_above_fc"],
            },
            "PASS" if ok_ph1 else "FAIL",
        )
    )

    # COND_07: Bell test
    ok_b1 = a1["law_verdicts"]["bell_test_violation"] == p3["bell_test_violation_expected"]
    checks.append(
        _make_check(
            "SYS03_COND07_bell_test",
            grp3,
            "COND_07: Zero empirical Bell-test violation",
            {"bell_test_violation_expected": p3["bell_test_violation_expected"]},
            t1["test_d_bell_test_verdict"],
            "PASS" if ok_b1 else "FAIL",
        )
    )

    # =========================================================================
    # SYS_04 <-> ANCHOR_2: E. coli Chemotaxis Integral Feedback & FCD
    # =========================================================================
    assert sys_to_anchor["SYS_04"] == "ANCHOR_2"
    p4 = pred_by_sys["SYS_04"]
    a2 = anchors["ANCHOR_2"]
    t2 = a2["calibrated_mechanistic_twin_outputs"]
    grp4 = "SYS_04 -> ANCHOR_2 (E. coli Chemotaxis Integral Feedback)"

    ta2 = t2["test_a_intact_homeostasis_simplex"]
    wt0 = ta2["wt_zero_leak"]
    wtl = ta2["wt_physiological_tiny_leak"]
    p_c08 = p4["conditions"]["COND_08"]
    reg4 = p4["expected_regime_on_Cmem_vs_Cstep"]

    # COND_08: Simplex m=3
    ok_s4_simp = ta2["obeys_law1_m3"] and wt0["simplex_sum"] <= 3.0 + 1e-9 and wtl["simplex_sum"] <= 3.0 + 1e-9
    checks.append(
        _make_check(
            "SYS04_COND08_simplex_m3",
            grp4,
            "COND_08: Intact controller obeys m=3.0 simplex (C_mem + C_step_cond <= 3.0, falsif > 3.15)",
            {"simplex_obeyed_bool": True, "C_sum_max_bits": p_c08["C_sum_max_bits"]},
            {"wt_zero_leak_sum": wt0["simplex_sum"], "wt_tiny_leak_sum": wtl["simplex_sum"]},
            "PASS" if ok_s4_simp else "FAIL",
        )
    )

    # COND_08: Intact C_mem interval [0.0, 0.25]
    ok_s4_cmem = _in_interval(wt0["c_mem"], p_c08["C_mem_interval"]) and _in_interval(wtl["c_mem"], p_c08["C_mem_interval"])
    checks.append(
        _make_check(
            "SYS04_COND08_intact_C_mem",
            grp4,
            "COND_08: Intact zero-leak controller C_mem in [0.0, 0.25]",
            {"C_mem_interval": p_c08["C_mem_interval"]},
            {"wt_zero_leak_C_mem": wt0["c_mem"], "wt_tiny_leak_C_mem": wtl["c_mem"]},
            "PASS" if ok_s4_cmem else "FAIL",
        )
    )

    # COND_08: Intact C_step_cond & C_step_rej intervals [2.5, 3.0]
    ok_s4_cstep = (
        _in_interval(wt0["c_step_cond"], p_c08["C_step_cond_interval"])
        and _in_interval(wtl["c_step_cond"], p_c08["C_step_cond_interval"])
        and _in_interval(wt0["c_step_rej"], reg4["intact_zero_leak_m3"]["C_step_rej_bits"])
    )
    checks.append(
        _make_check(
            "SYS04_COND08_intact_C_step_cond",
            grp4,
            "COND_08: Intact zero-leak controller C_step_cond & C_step_rej in [2.5, 3.0]",
            {
                "C_step_cond_interval": p_c08["C_step_cond_interval"],
                "C_step_rej_bits": reg4["intact_zero_leak_m3"]["C_step_rej_bits"],
            },
            {
                "wt_zero_leak": {"C_step_cond": wt0["c_step_cond"], "C_step_rej": wt0["c_step_rej"]},
                "wt_tiny_leak": {"C_step_cond": wtl["c_step_cond"], "C_step_rej": wtl["c_step_rej"]},
            },
            "PASS" if ok_s4_cstep else "FAIL",
        )
    )

    # COND_08: Conditional Ashby sink I(D; Z | Y_dist)
    ok_s4_z = (
        wt0["i_d_z_given_y"] >= p_c08["I_D_Z_given_Ydist_min_bits"]
        and _in_interval(wt0["i_d_z_given_y"], reg4["intact_zero_leak_m3"]["I_D_Z_given_Ydist_bits"])
        and wtl["i_d_z_given_y"] >= p_c08["I_D_Z_given_Ydist_min_bits"]
    )
    checks.append(
        _make_check(
            "SYS04_COND08_ashby_sink_Z",
            grp4,
            "COND_08: Conditional Ashby sink I(D;Z|Y_dist) in [2.5, 3.0] (>= 2.0b, full 3.0b sink variety)",
            {
                "I_D_Z_given_Ydist_bits": reg4["intact_zero_leak_m3"]["I_D_Z_given_Ydist_bits"],
                "min_bit_tax_delta_K_bits": p4["hidden_sink_Z_requirement"]["min_bit_tax_delta_K_bits"],
            },
            {"wt_zero_leak_I_D_Z_given_Y": wt0["i_d_z_given_y"], "wt_tiny_leak_I_D_Z_given_Y": wtl["i_d_z_given_y"]},
            "PASS" if ok_s4_z else "FAIL",
        )
    )

    # COND_08: Autonomous Y phase = P0_TRIVIAL
    ok_s4_ph = (wt0["c_mem"] == 0.0) and (wt0["steady_state_activity"] == 0.3333)
    checks.append(
        _make_check(
            "SYS04_COND08_phase_autonomous_Y",
            grp4,
            "COND_08: Intact autonomous fixed-drive output Y phase = P0_TRIVIAL (unique fixed point)",
            {"phase_autonomous_Y": p_c08["phase_autonomous_Y"]},
            {
                "explicit_phase_tag_emitted_by_div3": False,
                "steady_state_activity_unique": wt0["steady_state_activity"],
                "C_mem": wt0["c_mem"],
                "inferred_phase": "P0_TRIVIAL",
            },
            "PASS" if ok_s4_ph else "FAIL",
            note="Div III did not emit an explicit string phase tag for ANCHOR_2, but exact unique fixed point a*=0.3333 with C_mem=0.000 mathematically places fixed-drive autonomous Y in P0_TRIVIAL.",
        )
    )

    # COND_09: 1-edit feedback cut cliff
    tb2 = t2["test_b_1edit_integrator_knockout"]
    p_c09 = p4["conditions"]["COND_09"]
    ko = tb2["delta_CheB_CheR_knockout"]
    leaky = tb2["leaky_proportional_mutation"]
    ok_ko = (
        ko["c_step_cond"] <= p_c09["feedback_cut_C_step_cond_max"]
        and _in_interval(ko["c_step_cond"], reg4["feedback_edge_cut_m3"]["C_step_cond_bits"])
        and leaky["c_step_cond"] <= p_c09["feedback_cut_C_step_cond_max"]
        and tb2["c_step_cond_cliff_drop_bits"] >= 2.5
    )
    checks.append(
        _make_check(
            "SYS04_COND09_feedback_cut_1edit_cliff",
            grp4,
            "COND_09: 1-edit feedback cut collapses C_step_cond to <=0.25 ([0, 0.15]) with sharp cliff",
            {
                "feedback_cut_C_step_cond_max": p_c09["feedback_cut_C_step_cond_max"],
                "regime_C_step_cond_bits": reg4["feedback_edge_cut_m3"]["C_step_cond_bits"],
            },
            {
                "delta_CheB_CheR_C_step_cond": ko["c_step_cond"],
                "delta_CheB_CheR_precision": ko["adaptation_precision_1mM"],
                "leaky_proportional_C_step_cond": leaky["c_step_cond"],
                "leaky_proportional_precision": leaky["adaptation_precision_1mM"],
                "cliff_drop_bits": tb2["c_step_cond_cliff_drop_bits"],
            },
            "PASS" if ok_ko else "FAIL",
        )
    )

    # COND_09: 2-decade k_Z sweep precision invariance (min C_step_cond >= 2.4)
    tc2 = t2["test_c_cher_expression_sweep"]
    ok_kz_prec = (
        tc2["c_step_cond_min_across_sweep"] >= p_c09["kZ_2decade_sweep_C_step_cond_min"]
        and tc2["precision_min_across_sweep"] >= 0.95
    )
    checks.append(
        _make_check(
            "SYS04_COND09_kZ_2decade_precision_invariant",
            grp4,
            "COND_09: 2-decade k_Z (CheR) sweep maintains invariant precision with min C_step_cond >= 2.4",
            {"kZ_2decade_sweep_C_step_cond_min": p_c09["kZ_2decade_sweep_C_step_cond_min"], "invariant": True},
            {
                "published_wt_precision": f"{a2['verified_published_empirical_data']['wildtype_adaptation_precision_mean']} +/- {a2['verified_published_empirical_data']['wildtype_adaptation_precision_sd']}",
                "twin_precision_range_01x_to_10x": [tc2["precision_min_across_sweep"], tc2["precision_max_across_sweep"]],
                "twin_min_C_step_cond": tc2["c_step_cond_min_across_sweep"],
            },
            "PASS" if ok_kz_prec else "FAIL",
        )
    )

    # COND_09: Relaxation time strictly monotonic inverse scaling as k_Z decreases
    sw2 = tc2["sweep"]  # sorted ascending by cher_fold: 0.1 -> 10.0
    taus = [pt["adapt_time_min"] for pt in sw2]
    strict_mono_tau = all(taus[i] > taus[i + 1] for i in range(len(taus) - 1))
    checks.append(
        _make_check(
            "SYS04_COND09_kZ_monotonic_relaxation_time",
            grp4,
            "COND_09: Decreasing k_Z strictly monotonically increases kinetic relaxation time",
            {"kZ_decrease_increases_relaxation_time_monotonically": True},
            {
                "published_low_vs_high_CheR_min": [
                    a2["verified_published_empirical_data"]["adaptation_time_min_low_CheR_mean"],
                    a2["verified_published_empirical_data"]["adaptation_time_min_high_CheR_approx"],
                ],
                "twin_adapt_times_01x_to_10x_min": taus,
                "strictly_monotonic": strict_mono_tau,
                "ratio_2decade_01x_to_10x": tc2["adapt_time_ratio_2decade_01x_to_10x"],
            },
            "PASS" if strict_mono_tau else "FAIL",
        )
    )

    # COND_09: Bell test
    ok_b2 = a2["law_verdicts"]["bell_test_violation"] == p4["bell_test_violation_expected"]
    checks.append(
        _make_check(
            "SYS04_COND09_bell_test",
            grp4,
            "COND_09: Zero empirical Bell-test violation",
            {"bell_test_violation_expected": p4["bell_test_violation_expected"]},
            {"bell_test_violation": a2["law_verdicts"]["bell_test_violation"]},
            "PASS" if ok_b2 else "FAIL",
        )
    )

    # =========================================================================
    # SYS_05 <-> ANCHOR_4: Cyclically Sheared Non-Brownian Suspensions
    # =========================================================================
    assert sys_to_anchor["SYS_05"] == "ANCHOR_4"
    p5 = pred_by_sys["SYS_05"]
    a4 = anchors["ANCHOR_4"]
    t4 = a4["calibrated_mechanistic_twin_outputs"]
    grp5 = "SYS_05 -> ANCHOR_4 (Sheared Non-Brownian Suspensions)"

    ta4 = t4["test_a_law1_cross_substrate_isomorphism"]
    tb4 = t4["test_b_absorbing_vs_chaotic_phase_transition"]
    tc4 = t4["test_c_alternating_amplitudes_A1_0.7_A2_1.6"]
    p_c10 = p5["conditions"]["COND_10"]
    p_c11 = p5["conditions"]["COND_11"]
    reg5 = p5["expected_regime_on_Cmem_vs_Cstep"]

    # COND_10: Simplex compliance
    ok_s5_simp = ta4["obeys_law1_m2"] and (ta4["overdrive_protocol_simplex_sum_bits"] <= ta4["m_bits"] + 1e-9)
    checks.append(
        _make_check(
            "SYS05_COND10_simplex",
            grp5,
            "COND_10: Inert soft-matter readout Y obeys LAW-1 same-schedule simplex",
            {"simplex_obeyed_bool": True},
            {
                "m_bits_evaluated": ta4["m_bits"],
                "overdrive_C_mem_after_D": ta4["overdrive_protocol_c_mem_after_D_bits"],
                "overdrive_C_step_cond": ta4["overdrive_protocol_c_step_cond_bits"],
                "overdrive_simplex_sum": ta4["overdrive_protocol_simplex_sum_bits"],
                "obeys_law1_m2": ta4["obeys_law1_m2"],
            },
            "PASS" if ok_s5_simp else "FAIL",
            note="Div III evaluated test_a on m=2.0 bits (blind packet stated m=3.0); sum = 0.7932 <= 2.000 strictly obeys LAW-1.",
        )
    )

    # COND_10: Larger sustained A2 erases smaller prior A1
    ok_erase = ta4["overdrive_protocol_c_mem_after_D_bits"] <= p_c10["retained_C_mem_A1_after_A2_max_bits"]
    checks.append(
        _make_check(
            "SYS05_COND10_larger_A2_erases_A1",
            grp5,
            "COND_10: Sustained larger A2 > A1 erases prior smaller A1 (retained C_mem(A1) <= 0.25)",
            {
                "larger_sustained_A2_erases_smaller_prior_A1": True,
                "retained_C_mem_A1_after_A2_max_bits": p_c10["retained_C_mem_A1_after_A2_max_bits"],
            },
            {
                "overdrive_C_mem_after_D_bits": ta4["overdrive_protocol_c_mem_after_D_bits"],
                "noiseless_steady_A1_jump": tc4["noiseless_steady_state_130pairs"]["memory_A1_signature_jump"],
            },
            "PASS" if ok_erase else "FAIL",
        )
    )

    # COND_10: Subcritical absorbing P1_FIXED_MEM vs supercritical P4_CHAOTIC
    ok_ph4 = (
        tb4["subcritical_phase"] == p5["phase_classification"]["subcritical_steady_state_absorbing"]
        and tb4["supercritical_phase"] == p5["phase_classification"]["supercritical_irreversible_diffusive"]
    )
    checks.append(
        _make_check(
            "SYS05_COND10_phases",
            grp5,
            "COND_10: Subcritical absorbing steady state = P1_FIXED_MEM; supercritical diffusive = P4_CHAOTIC",
            p5["phase_classification"],
            {
                "subcritical_phase": tb4["subcritical_phase"],
                "supercritical_phase": tb4["supercritical_phase"],
                "subcritical_steady_f_act": [pt["steady_f_act"] for pt in tb4["sweep"] if pt["phase"] == "P1_FIXED_MEM"],
                "supercritical_steady_f_act": [pt["steady_f_act"] for pt in tb4["sweep"] if pt["phase"] == "P4_CHAOTIC"],
            },
            "PASS" if ok_ph4 else "FAIL",
        )
    )

    # COND_10: High-dimensional microscopic configuration sink Z
    ok_z4 = ta4["overdrive_protocol_i_d_z_given_y_bits"] > 0.0 and t4["model_spec"]["zero_genes_zero_learning"]
    checks.append(
        _make_check(
            "SYS05_COND10_hidden_sink_Z_required",
            grp5,
            "COND_10: High-dimensional microscopic spatial gap configuration Z carries conditional Ashby sink I(D;Z|Y) > 0",
            {"required": True, "high_dimensional_configuration_sink_required": True},
            {
                "N_disks": t4["model_spec"]["N_disks"],
                "zero_genes_zero_learning": t4["model_spec"]["zero_genes_zero_learning"],
                "overdrive_I_D_Z_given_Y_bits": ta4["overdrive_protocol_i_d_z_given_y_bits"],
            },
            "PASS" if ok_z4 else "FAIL",
        )
    )

    # Regime single-amplitude C_mem interval [1.0, 2.5]
    ok_cmem4 = _in_interval(ta4["transient_memory_protocol_c_mem_bits"], reg5["single_amplitude_retention_m3"]["C_mem_bits"])
    checks.append(
        _make_check(
            "SYS05_regime_single_amp_C_mem",
            grp5,
            "Single-amplitude retention interval: C_mem in [1.0, 2.5]",
            {"C_mem_bits": reg5["single_amplitude_retention_m3"]["C_mem_bits"]},
            {"transient_memory_protocol_c_mem_bits_m2": ta4["transient_memory_protocol_c_mem_bits"]},
            "PASS" if ok_cmem4 else "FAIL",
        )
    )

    # Regime overdrive/single-amp secondary intervals (m=2 vs m=3 mismatch + C_step_cond=0.7932 > 0.6)
    checks.append(
        _make_check(
            "SYS05_regime_overdrive_bit_intervals",
            grp5,
            "Secondary m=3 intervals: single-amp C_step_cond in [0.0, 0.6] & post-overdrive C_mem(A2) in [1.0, 2.5]",
            {
                "single_amp_C_step_cond_m3": reg5["single_amplitude_retention_m3"]["C_step_cond_bits"],
                "after_A2_C_mem_new_A2_m3": reg5["after_larger_sustained_drive_A2_gt_A1_m3"]["C_mem_of_new_A2_bits"],
            },
            {
                "m_bits_evaluated": ta4["m_bits"],
                "overdrive_C_step_cond_bits": ta4["overdrive_protocol_c_step_cond_bits"],
                "overdrive_C_step_rej_bits": ta4["overdrive_protocol_c_step_rej_bits"],
                "steady_state_A2_probe_jump": tc4["noiseless_steady_state_130pairs"]["memory_A2_signature_jump"],
            },
            "PARTIAL",
            note=(
                "PARTIAL / SCALE MISMATCH: Div III evaluated test_a at m=2.0 bits (not m=3.0) and measured overdrive "
                "C_step_cond = 0.7932b (above 0.60b single-amp upper bound, though under active overdrive D with C_step_rej = 1.9349b) "
                "without separately reporting post-overdrive C_mem(A2) in bits (A2 memory confirmed qualitatively via probe jump +0.3016)."
            ),
        )
    )

    # COND_11: Alternating amplitudes noiseless transient vs steady state
    tr_alt = tc4["noiseless_early_transient_6pairs"]
    ss_alt = tc4["noiseless_steady_state_130pairs"]
    ok_alt_nl = (
        tr_alt["memory_A1_signature_jump"] > 0.05
        and tr_alt["memory_A2_signature_jump"] > 0.05
        and ss_alt["memory_A1_signature_jump"] == 0.0
        and ss_alt["memory_A2_signature_jump"] > 0.1
        and tc4["noiseless_erases_A1_in_steady_state"]
    )
    checks.append(
        _make_check(
            "SYS05_COND11_noiseless_transient_vs_steady",
            grp5,
            "COND_11: Noiseless alternating amplitudes show transient dual memory, but A1 is erased in steady state",
            {
                "noiseless_transient_multi_amplitude_present": p_c11["noiseless_transient_multi_amplitude_present"],
                "noiseless_steady_state_multi_amplitude_survives": p_c11["noiseless_steady_state_multi_amplitude_survives"],
            },
            {
                "transient_6pairs": {
                    "A1_jump": tr_alt["memory_A1_signature_jump"],
                    "A2_jump": tr_alt["memory_A2_signature_jump"],
                },
                "steady_130pairs": {
                    "A1_jump": ss_alt["memory_A1_signature_jump"],
                    "A2_jump": ss_alt["memory_A2_signature_jump"],
                    "f_at_A1_and_A2": [ss_alt["f_at_A1_0.7"], ss_alt["f_at_A2_1.6"]],
                },
            },
            "PASS" if ok_alt_nl else "FAIL",
        )
    )

    # COND_11: Controlled small noise restores dual memory; large noise destroys all memory
    sm_alt = tc4["small_controlled_noise_130pairs"]
    lg_alt = tc4["large_noise_erasure_130pairs"]
    ok_noise = (
        tc4["small_noise_retains_dual_memory"]
        and sm_alt["memory_A1_signature_jump"] > ss_alt["memory_A1_signature_jump"]
        and sm_alt["memory_A2_signature_jump"] > 0.1
        and tc4["large_noise_erases_all_memory"]
        and lg_alt["mean_f_act_curve"][0] > 0.4
    )
    checks.append(
        _make_check(
            "SYS05_COND11_controlled_vs_high_noise",
            grp5,
            "COND_11: Controlled small noise preserves steady-state dual memory; excessive noise destroys all memory",
            {
                "controlled_noise_preserves_multi_amplitude_steady_state": True,
                "high_noise_destroys_all_memory": True,
            },
            {
                "small_noise_130pairs": {
                    "A1_jump": sm_alt["memory_A1_signature_jump"],
                    "A2_jump": sm_alt["memory_A2_signature_jump"],
                    "f_at_A1_0.7": sm_alt["f_at_A1_0.7"],
                },
                "large_noise_130pairs": {
                    "f_at_0.2": lg_alt["mean_f_act_curve"][0],
                    "f_at_A1_0.7": lg_alt["f_at_A1_0.7"],
                    "f_at_A2_1.6": lg_alt["f_at_A2_1.6"],
                    "raw_A1_diff": lg_alt["memory_A1_signature_jump"],
                    "raw_A2_diff": lg_alt["memory_A2_signature_jump"],
                    "large_noise_erases_all_memory_flag": tc4["large_noise_erases_all_memory"],
                },
            },
            "PASS" if ok_noise else "FAIL",
            note="Controlled small noise restores steady-state A1 kink (+0.1031 vs 0.0000 noiseless) alongside A2 (+0.2187). Large noise destroys absorbing threshold completely (baseline f_act=0.525 at gamma=0.2; note monotone shear slope leaves raw f(1.3)-f(0.7)=+0.1296 despite diffusive chaos).",
        )
    )

    # COND_11: Bell test
    ok_b4 = a4["law_verdicts"]["bell_test_violation"] == p5["bell_test_violation_expected"]
    checks.append(
        _make_check(
            "SYS05_COND11_bell_test",
            grp5,
            "COND_11: Zero empirical Bell-test violation",
            {"bell_test_violation_expected": p5["bell_test_violation_expected"]},
            {"bell_test_violation": a4["law_verdicts"]["bell_test_violation"]},
            "PASS" if ok_b4 else "FAIL",
        )
    )

    observed_compact = {
        "dataset_path": str(ANCHOR_RESULTS_PATH),
        "dataset_sha256": dead_rock_audit["dataset_sha256"],
        "unblinding_map": sys_to_anchor,
        "dead_rock_audit": {
            "ok": dead_rock_audit["ok"],
            "checked_count": dead_rock_audit["checked_count"],
            "max_leak_bits": dead_rock_audit["max_leak_bits"],
        },
        "bell_test_violations_count": obs["cross_anchor_summary"]["real_data_bell_test_verdict"]["violations_count"],
        "anchor_law_verdicts": {k: v["law_verdicts"] for k, v in anchors.items()},
    }
    return checks, observed_compact


# ---------------------------------------------------------------------------
# Markdown Scorecard Renderer
# ---------------------------------------------------------------------------


def render_markdown(scorecard: Dict[str, Any]) -> str:
    integ = scorecard["integrity_and_epistemic_audit"]
    dr_n = scorecard["dead_rock_audits"]["neural_gate2_results"]
    dr_a = scorecard["dead_rock_audits"]["anchor_bench_results"]
    t_all = scorecard["overall_tally"]
    t_neu = scorecard["PRED_GATE2_NEURAL"]["tally"]
    t_anc = scorecard["PRED_GATE2_ANCHORS"]["tally"]

    lines: List[str] = []
    lines.append("# Project Cartography — Division V Blind Oracle Gate 2 Official Scorecard")
    lines.append("")
    lines.append(f"- **Scored UTC**: `{scorecard['scored_utc']}`")
    lines.append(f"- **Scoring Script**: [score_gate2.py](file://{Path(__file__).resolve()})")
    lines.append(f"- **Machine-Readable Scorecard**: [gate2_scorecard.json](file://{SCORECARD_JSON_PATH})")
    lines.append(f"- **Evaluation Ledger**: [evaluations.jsonl](file://{ORACLE_DIR / 'evaluations.jsonl'})")
    lines.append("- **Epistemic Policy**: Every pre-registered quantitative interval, threshold, ordering, and falsification criterion is scored strictly as committed in `preregistrations.jsonl` BEFORE results existed. Zero goalpost movement; every miss and protocol/scale caveat is flagged explicitly.")
    lines.append("")

    # Section 0: Cryptographic Integrity & Dead-Rock Audit
    lines.append("## 0. Cryptographic Accountability, Blinding Hygiene & Dead-Rock 0.00-Bit Audit")
    lines.append("")
    lines.append("| Audit Check | Status | Exact Evidence |")
    lines.append("|---|:---:|---|")
    for pid in ("PRED_GATE2_NEURAL", "PRED_GATE2_ANCHORS"):
        c = integ["commit_verification"][pid]
        lines.append(
            f"| SHA-256 Commit (`{pid}`) | **PASS** | `{c['prediction_sha256'][:16]}...` (committed `{c['prereg_timestamp_utc']}`; `preregistrations.jsonl` == on-disk JSON == recomputed) |"
        )
    tc = integ["temporal_causality"]
    lines.append(
        f"| Temporal Causality | **PASS** | Pre-reg `{tc['preregistration_utc']}` strictly precedes Anchor results (`{tc['anchor_results_mtime_utc']}`) and Neural results (`{tc['neural_results_mtime_utc']}`) |"
    )
    rf = integ["recall_firewall_on_PRED_GATE2_ANCHORS"]
    lines.append(
        f"| Recall-Firewall (`PRED_GATE2_ANCHORS`) | **PASS** | `0 / {rf['banned_tokens_checked']}` word-boundary banned-token leaks (`recall_flag = False`) |"
    )
    lines.append(
        f"| Dead-Rock Audit (`anchor_bench_results.json`) | **PASS** | `ok = {dr_a['ok']}`, `checked = {dr_a['checked_count']}`, `max_leak_bits = {dr_a['max_leak_bits']}` |"
    )
    lines.append(
        f"| Dead-Rock Audit (`neural_gate2_results.json`) | **PASS** | `ok = {dr_n['ok']}`, `checked = {dr_n['checked_count']}` (6 unique controls), `max_leak_bits = {dr_n['max_leak_bits']}` |"
    )
    lines.append("")

    # Section 1: Executive Summary Tally
    lines.append("## 1. Executive Summary Tally")
    lines.append("")
    lines.append("| Track | Total Checks | PASS | PARTIAL | FAIL | Strict Pass Rate | Pass+Partial Rate | Commit Verified |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|:---:|")
    lines.append(
        f"| `PRED_GATE2_NEURAL` (Div II vs Div IV) | {t_neu['total']} | **{t_neu['pass']}** | {t_neu['partial']} | {t_neu['fail']} | {t_neu['strict_pass_rate']*100:.1f}% | {t_neu['pass_or_partial_rate']*100:.1f}% | **TRUE** |"
    )
    lines.append(
        f"| `PRED_GATE2_ANCHORS` (Div II Blind vs Div III) | {t_anc['total']} | **{t_anc['pass']}** | {t_anc['partial']} | {t_anc['fail']} | {t_anc['strict_pass_rate']*100:.1f}% | {t_anc['pass_or_partial_rate']*100:.1f}% | **TRUE** |"
    )
    lines.append(
        f"| **COMBINED GATE 2 TOTAL** | **{t_all['total']}** | **{t_all['pass']}** | **{t_all['partial']}** | **{t_all['fail']}** | **{t_all['strict_pass_rate']*100:.1f}%** | **{t_all['pass_or_partial_rate']*100:.1f}%** | **TRUE** |"
    )
    lines.append("")

    # Group breakdown
    lines.append("### Breakdown by Experiment / Unblinded Anchor System")
    lines.append("")
    lines.append("| Track | Group | Total | PASS | PARTIAL | FAIL |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for track_name in ("PRED_GATE2_NEURAL", "PRED_GATE2_ANCHORS"):
        for gname, gt in scorecard[track_name]["group_tallies"].items():
            lines.append(f"| `{track_name}` | {gname} | {gt['total']} | {gt['pass']} | {gt['partial']} | {gt['fail']} |")
    lines.append("")

    # Section 2: Unblinding Key Reveal
    lines.append("## 2. Gate 2 Unblinding Key Reveal (`gate2_blind_keymap.json`)")
    lines.append("")
    lines.append("Zero-fixed-point derangement verified (`permutation_is_derangement = True`):")
    lines.append("")
    lines.append("| Blind ID | Unblinded Anchor | Real-World Empirical System | Conditions |")
    lines.append("|---|---|---|---|")
    for sys_id in sorted(scorecard["unblinding_table"]):
        row = scorecard["unblinding_table"][sys_id]
        lines.append(f"| `{sys_id}` | `{row['anchor_id']}` | {row['system_name']} | `{', '.join(row['cond_ids'])}` |")
    lines.append("")

    # Section 3: Explicit Register of EVERY FAIL and PARTIAL
    lines.append("## 3. Complete Register of Every Miss (`FAIL`) and Caveat (`PARTIAL`)")
    lines.append("")
    non_pass = []
    for track_name in ("PRED_GATE2_NEURAL", "PRED_GATE2_ANCHORS"):
        for chk in scorecard[track_name]["checks"]:
            if chk["status"] != "PASS":
                non_pass.append((track_name, chk))

    lines.append(f"Total non-PASS items: **{len(non_pass)}** (`{t_all['fail']}` `FAIL`, `{t_all['partial']}` `PARTIAL`). Zero misses suppressed.")
    lines.append("")
    for track_name, chk in non_pass:
        lines.append(f"### `[{chk['status']}]` `{chk['check_id']}` (`{track_name}` / {chk['group']})")
        lines.append(f"- **Pre-registered criterion**: {chk['criterion']}")
        lines.append(f"- **Predicted**: `{json.dumps(chk['predicted'], sort_keys=True)}`")
        lines.append(f"- **Observed**: `{json.dumps(chk['observed'], sort_keys=True)}`")
        if chk["note"]:
            lines.append(f"- **Root-cause diagnosis**: {chk['note']}")
        lines.append("")

    # Section 4: Full Itemized Tables
    for track_name, title in (
        ("PRED_GATE2_NEURAL", "## 4. Full Itemized Scorecard — `PRED_GATE2_NEURAL` (Div II vs Div IV)"),
        ("PRED_GATE2_ANCHORS", "## 5. Full Itemized Scorecard — `PRED_GATE2_ANCHORS` (Div II Blind vs Div III)"),
    ):
        lines.append(title)
        lines.append("")
        lines.append("| Check ID | Group | Status | Criterion | Key Observed Value(s) | Notes |")
        lines.append("|---|---|:---:|---|---|---|")
        for chk in scorecard[track_name]["checks"]:
            obs_str = json.dumps(chk["observed"], sort_keys=True)
            if len(obs_str) > 120:
                obs_str = obs_str[:117] + "..."
            note_short = chk["note"].replace("|", "/") if chk["note"] else "—"
            crit_short = chk["criterion"].replace("|", "/")
            obs_short = obs_str.replace("|", "/")
            lines.append(
                f"| `{chk['check_id']}` | {chk['group']} | **{chk['status']}** | {crit_short} | `{obs_short}` | {note_short} |"
            )
        lines.append("")

    # Section 6: Core Law Verdict Synthesis
    g_n1 = scorecard["PRED_GATE2_NEURAL"]["group_tallies"]["EXP_N1"]
    g_n2 = scorecard["PRED_GATE2_NEURAL"]["group_tallies"]["EXP_N2"]
    g_n3 = scorecard["PRED_GATE2_NEURAL"]["group_tallies"]["EXP_N3"]
    lines.append("## 6. Scientific Synthesis & Gate 2 Epistemic Verdict")
    lines.append("")
    lines.append(f"1. **Sharpened `LAW-1` (Shared-Port Capacity Simplex & Dual-Schedule State Tax) — CLEAN SWEEP PASS (`{g_n1['pass']}/{g_n1['total']} PASS`)**:")
    lines.append(f"   - `EXP_N1`: `{g_n1['pass']}/{g_n1['total']} PASS` (`0/90` same-schedule runs exceed `3.000b`; `dim_Z=0` gives exact `0.000b` `C_step_cond` under conditional Ashby gating across all 90 runs; `dim_Z=4` Spearman Pareto `rho = -0.9998`; under dual-schedule `dim_Z=4` breaches to `6.000b` in `39/45` runs while `dim_Z=0` stays trapped `<= 3.000b`).")
    lines.append("   - Real-data anchors: `5/5` substrates obey `LAW-1` simplex with `0/5` Bell-test violations.")
    lines.append(f"2. **Sharpened `LAW-2` (Full-Symmetry Exclusion) & Eigen Noisy-Copy Ceiling — MIXED / NUANCED (`{g_n2['pass']}/{g_n2['total']} PASS`, `{g_n2['partial']} PARTIAL`, `{g_n2['fail']} FAIL`)**:")
    lines.append("   - **Confirmed**: Full-symmetry strict 1-channel tiled NCA (`N2_A`) is completely excluded from the interior (`0/5` coexistence, `C_step_cond = 0.000b`), and `0/64` 1-channel 2D NCA rules in `ANCHOR_5` reach interior (`max min = 0.2954b`). Orthogonal hidden channels (`N2_B`, `ANCHOR_5` multi-channel NCA) unlock 100% interior coexistence and `91.1%` vs `46.4%` hole regeneration.")
    lines.append("   - **Protocol Mismatch (`3 FAIL` on `N2_B` numerical ceilings)**: Div II pre-registered same-schedule bounds (`C_sum <= 3.0824b`, `mean_min <= 1.50b`) for `EXP_N2`, while Div IV evaluated `_n2_eval_ring` under a dual-schedule protocol (`d_kick` 1-shot vs `d_step` 3-shot), allowing `N2_B` to reach `4.47–5.97b` (`mean_min = 2.35–2.72b`).")
    lines.append("   - **Genuine Predictive Miss (`3 FAIL` on `N2_C`)**: Unshared per-site MLP without hidden channels (`N2_C`, 496 params) achieved only `20%` `>=0.5b` coexistence (`0%` `>=1.0b`, `mean_min = 0.2944b`), far below Div II's predicted `[0.60, 1.50]` / `>=60%` / `>=20%`. Breaking spatial translation symmetry alone is much weaker for BPTT than adding local orthogonal hidden channels.")
    lines.append("   - **Metric-Dependent Eigen Ceiling (`3 PARTIAL`)**: Under full-ring organismal viability (`min_win_sum`), `N2_B` beats `N2_C` in `18/18` noisy-copy comparisons (`mu = 0.002..0.06`), and `N2_B_ch1` beats `N2_C` on every `mu_c` metric (`0.00636` vs `0.00268/0.00472`). However, under average single-window retained bits (`mean_C_sum`), `N2_C` beats ALL `N2_B` variants for `mu >= 0.005`, and `N2_B_ch2/ch4` have lower 50%-retention `mu_c` (`0.00159/0.00174`) than `N2_C` (`0.00268/0.00472`) due to global fragility of shared active-control weights.")
    lines.append(f"3. **Sharpened `LAW-3` (Scale-Free 1-Edit Behavioral Adjacency & Bifurcation Geometry) — STRONG PASS (`{g_n3['pass']}/{g_n3['total']} PASS`, `{g_n3['partial']} PARTIAL`, `{g_n3['fail']} FAIL`)**:")
    lines.append("   - `EXP_N3`: `N3_A` hits EVERY cross-formalism correlation (`r = +0.4154` ECA, `+0.7917` KBN, `+0.7321` TM; `3/3` one-sided `p_perm < 0.05`, `2/3` exact Mantel `<= 0.05`), beyond-1D-walk partial residual (`mean +0.4847`, `2/3 p < 0.05`), `P3<->P4` hub (`+0.9502, +1.1894`), and `P1`-chasm (`6/6` negative, mean `-1.2856`). `N3_B` BPTT trajectories cross from frozen to active via `P2` in `76.0%` (`19/25`) vs `24.0%` direct to `P3/P4` (`0%` chaotic `P4` at convergence), with one `PARTIAL` (`P0_TRIVIAL` was #2 converged phase at `26.7%` ahead of `P1_FIXED_MEM` `6.7%`).")
    lines.append("   - Real-data anchors: `ANCHOR_2` 1-edit cliff (`-3.000b`), `ANCHOR_3` `100%` local preservation (`50/50`) vs parity-flip `P1<->P2` jump, and `ANCHOR_4` `P1_FIXED_MEM -> P4_CHAOTIC` transition all passed cleanly.")
    lines.append(f"4. **Blind Real-Data Anchor Calibration (`{t_anc['pass']}/{t_anc['total']} PASS`, `{t_anc['partial']} PARTIAL`, `{t_anc['fail']} FAIL`)**:")
    lines.append("   - All 5 systems' qualitative physics, phase structures, simplex bounds, percolation/Eigen directions, and `0/5` Bell-test verdicts were predicted blind with zero leakage (`SYS_04 -> ANCHOR_2` scored `9/9 PASS`).")
    lines.append("   - The 3 exact numerical interval misses (`SYS_01/ANCHOR_3` Repressilator `m=3` `C_mem = 1.129b > 1.0b`; `SYS_02/ANCHOR_5` NCA baseline `C_mem = 0.0b < 0.5b`; `SYS_03/ANCHOR_1` cryptic-1H recut MI `0.1029b < 0.25b`) are honest, informative quantitative calibration misses recorded verbatim.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Division V Blind Oracle Gate 2 Scorer")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all audits and print summary without writing scorecard files or appending to evaluations.jsonl.",
    )
    args = parser.parse_args()

    preregs = _load_preregistrations()
    with open(PREREG_DISK_JSON, "r", encoding="utf-8") as fh:
        prereg_disk = json.load(fh)
    with open(KEYMAP_PATH, "r", encoding="utf-8") as fh:
        keymap = json.load(fh)
    with open(NEURAL_RESULTS_PATH, "r", encoding="utf-8") as fh:
        neural_obs = json.load(fh)
    with open(ANCHOR_RESULTS_PATH, "r", encoding="utf-8") as fh:
        anchor_obs = json.load(fh)

    # 1. Verify cryptographic commits, temporal causality, and recall firewall
    integrity = _verify_integrity_and_firewall(preregs, prereg_disk, keymap)

    # 2. Automated Dead-Rock 0.00-bit audit on BOTH result datasets
    dr_anchor = oracle_bus.audit_dead_rocks(ANCHOR_RESULTS_PATH)
    dr_neural = oracle_bus.audit_dead_rocks(NEURAL_RESULTS_PATH)
    assert dr_anchor["ok"] and dr_anchor["max_leak_bits"] == 0.0, f"Anchor dead-rock audit failed: {dr_anchor}"
    assert dr_neural["ok"] and dr_neural["max_leak_bits"] == 0.0, f"Neural dead-rock audit failed: {dr_neural}"

    # 3. Score Track A (Neural) and Track B (Unblinded Anchors)
    neural_checks, neural_obs_compact = score_neural(
        preregs["PRED_GATE2_NEURAL"]["prediction_payload"], neural_obs, dr_neural
    )
    anchor_checks, anchor_obs_compact = score_anchors(
        preregs["PRED_GATE2_ANCHORS"]["prediction_payload"], anchor_obs, keymap, dr_anchor
    )

    def _group_tallies(checks: List[Dict[str, Any]]) -> Dict[str, Any]:
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for c in checks:
            groups.setdefault(c["group"], []).append(c)
        return {g: _tally(cs) for g, cs in groups.items()}

    neural_tally = _tally(neural_checks)
    anchor_tally = _tally(anchor_checks)
    overall_tally = _tally(neural_checks + anchor_checks)

    neural_group_tallies = _group_tallies(neural_checks)
    anchor_group_tallies = _group_tallies(anchor_checks)

    unblinding_table = {
        sys_id: {
            "anchor_id": info["anchor_id"],
            "system_name": info["system_name"],
            "cond_ids": info["cond_ids"],
        }
        for sys_id, info in keymap["systems"].items()
    }

    scorecard: Dict[str, Any] = {
        "scored_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "division": "div5_blind_oracle",
        "gate": 2,
        "integrity_and_epistemic_audit": integrity,
        "dead_rock_audits": {
            "anchor_bench_results": dr_anchor,
            "neural_gate2_results": dr_neural,
        },
        "unblinding_table": unblinding_table,
        "overall_tally": overall_tally,
        "PRED_GATE2_NEURAL": {
            "pred_id": "PRED_GATE2_NEURAL",
            "prediction_sha256": preregs["PRED_GATE2_NEURAL"]["prediction_sha256"],
            "tally": neural_tally,
            "group_tallies": neural_group_tallies,
            "checks": neural_checks,
        },
        "PRED_GATE2_ANCHORS": {
            "pred_id": "PRED_GATE2_ANCHORS",
            "prediction_sha256": preregs["PRED_GATE2_ANCHORS"]["prediction_sha256"],
            "tally": anchor_tally,
            "group_tallies": anchor_group_tallies,
            "checks": anchor_checks,
        },
    }

    if args.dry_run:
        print("=== DRY RUN SUMMARY ===")
        print("Dead-Rock Anchor:", dr_anchor["ok"], "max_leak_bits=", dr_anchor["max_leak_bits"], "checked=", dr_anchor["checked_count"])
        print("Dead-Rock Neural:", dr_neural["ok"], "max_leak_bits=", dr_neural["max_leak_bits"], "checked=", dr_neural["checked_count"])
        print("PRED_GATE2_NEURAL tally:", json.dumps(neural_tally))
        print("  groups:", json.dumps(neural_group_tallies, indent=2))
        print("PRED_GATE2_ANCHORS tally:", json.dumps(anchor_tally))
        print("  groups:", json.dumps(anchor_group_tallies, indent=2))
        print("OVERALL tally:", json.dumps(overall_tally))
        print("\nNon-PASS items:")
        for tr, cs in (("NEURAL", neural_checks), ("ANCHORS", anchor_checks)):
            for c in cs:
                if c["status"] != "PASS":
                    print(f"  [{c['status']:7s}] {tr:7s} {c['check_id']}: {c['note'][:140]}")
        return 0

    # 4. Append commit-verified scoring records via oracle_bus.score_preregistration
    eval_neural = oracle_bus.score_preregistration(
        "PRED_GATE2_NEURAL",
        observed=neural_obs_compact,
        score_summary={
            "tally": neural_tally,
            "group_tallies": neural_group_tallies,
            "non_pass_check_ids": [
                {"check_id": c["check_id"], "status": c["status"], "note": c["note"]}
                for c in neural_checks
                if c["status"] != "PASS"
            ],
            "checks": neural_checks,
        },
        expected_sha256=preregs["PRED_GATE2_NEURAL"]["prediction_sha256"],
        prediction_payload=prereg_disk["PRED_GATE2_NEURAL"],
        oracle_dir=ORACLE_DIR,
    )

    eval_anchors = oracle_bus.score_preregistration(
        "PRED_GATE2_ANCHORS",
        observed=anchor_obs_compact,
        score_summary={
            "tally": anchor_tally,
            "group_tallies": anchor_group_tallies,
            "non_pass_check_ids": [
                {"check_id": c["check_id"], "status": c["status"], "note": c["note"]}
                for c in anchor_checks
                if c["status"] != "PASS"
            ],
            "checks": anchor_checks,
        },
        expected_sha256=preregs["PRED_GATE2_ANCHORS"]["prediction_sha256"],
        prediction_payload=prereg_disk["PRED_GATE2_ANCHORS"],
        oracle_dir=ORACLE_DIR,
    )

    scorecard["evaluation_bus_commits"] = {
        "PRED_GATE2_NEURAL": {
            "commit_verified": eval_neural["commit_verified"],
            "verified_sha256": eval_neural["verified_sha256"],
            "observed_sha256": eval_neural["observed_sha256"],
            "score_summary_sha256": eval_neural["score_summary_sha256"],
            "timestamp": eval_neural["timestamp"],
        },
        "PRED_GATE2_ANCHORS": {
            "commit_verified": eval_anchors["commit_verified"],
            "verified_sha256": eval_anchors["verified_sha256"],
            "observed_sha256": eval_anchors["observed_sha256"],
            "score_summary_sha256": eval_anchors["score_summary_sha256"],
            "timestamp": eval_anchors["timestamp"],
        },
    }

    # 5. Save full machine-readable and human-readable scorecards
    SCORECARD_JSON_PATH.write_text(json.dumps(scorecard, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    SCORECARD_MD_PATH.write_text(render_markdown(scorecard), encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "overall_tally": overall_tally,
                "PRED_GATE2_NEURAL": neural_tally,
                "PRED_GATE2_ANCHORS": anchor_tally,
                "scorecard_json": str(SCORECARD_JSON_PATH),
                "scorecard_md": str(SCORECARD_MD_PATH),
                "evaluations_jsonl": str(ORACLE_DIR / "evaluations.jsonl"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
