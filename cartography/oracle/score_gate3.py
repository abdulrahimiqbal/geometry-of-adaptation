#!/usr/bin/env python3
"""
Division V — Blind Oracle Gate 3 Cryptographic Pre-Registration Scoring Engine
(Project Cartography).

Strict epistemic protocol:
  1. Loads PRED_GATE3_EVO and PRED_GATE3_NEURAL directly from preregistrations.jsonl
     and verifies SHA-256 cryptographic commit integrity against BOTH
     preregistrations.jsonl and Div II's on-disk gate3_preregistered_predictions.json,
     plus verifies theory_source_sha256 against gate3_theory_results.json.
  2. Verifies strict UTC temporal causality: pre-registration timestamp strictly
     precedes BOTH result dataset mtimes (evo_memory_trap_results.json and
     neural_gate3_results.json).
  3. Runs automated oracle_bus.audit_dead_rocks on BOTH Gate 3 result datasets
     requiring ok=True, max_leak_bits == 0.0, and zero NaN/Infinity anywhere in
     either JSON payload.
  4. Evaluates EVERY pre-registered quantitative criterion, numerical interval,
     threshold, ordering, and falsification trigger verbatim — ZERO goalpost
     moving. Exposes every miss, metric split, and mechanistic caveat cleanly.
  5. Calls oracle_bus.score_preregistration(...) for PRED_GATE3_EVO and
     PRED_GATE3_NEURAL to append commit-verified records to evaluations.jsonl.
  6. Emits full machine-readable and human-readable scorecards:
       - cartography/oracle/gate3_scorecard.json
       - cartography/oracle/gate3_scorecard.md
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

WORKSPACE = Path("/Users/rahim/Downloads/control-leverage-probe").resolve()
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from cartography.oracle import oracle_bus  # noqa: E402

ORACLE_DIR = WORKSPACE / "cartography" / "oracle"
GATE3_DIR = WORKSPACE / "cartography" / "gate3"

PREREG_JSONL = ORACLE_DIR / "preregistrations.jsonl"
PREREG_DISK_JSON = GATE3_DIR / "gate3_preregistered_predictions.json"
THEORY_RESULTS_JSON = GATE3_DIR / "gate3_theory_results.json"
EVO_RESULTS_PATH = GATE3_DIR / "evo_memory_trap_results.json"
NEURAL_RESULTS_PATH = GATE3_DIR / "neural_gate3_results.json"

SCORECARD_JSON_PATH = ORACLE_DIR / "gate3_scorecard.json"
SCORECARD_MD_PATH = ORACLE_DIR / "gate3_scorecard.md"

EXPECTED_COMMIT_PREFIXES = {
    "PRED_GATE3_EVO": "2d65864900fe3503",
    "PRED_GATE3_NEURAL": "b4a54a677e83eda1",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _in_interval(val: float, bounds: List[float], eps: float = 1e-9) -> bool:
    lo, hi = float(bounds[0]), float(bounds[1])
    return (lo - eps) <= float(val) <= (hi + eps)


def _check_all_finite(obj: Any, path: str = "root") -> List[Tuple[str, Any]]:
    bad: List[Tuple[str, Any]] = []
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        bad.append((path, repr(obj)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_all_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_all_finite(v, f"{path}[{i}]"))
    return bad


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


def _group_tallies(checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for c in checks:
        groups.setdefault(c["group"], []).append(c)
    return {g: _tally(cs) for g, cs in groups.items()}


def _load_preregistrations() -> Dict[str, Dict[str, Any]]:
    records = oracle_bus._read_jsonl(PREREG_JSONL)
    out: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        pid = rec.get("pred_id")
        if pid in out:
            raise oracle_bus.OracleIntegrityError(
                f"Duplicate pred_id in preregistrations.jsonl: {pid}"
            )
        out[pid] = rec
    for req in ("PRED_GATE3_EVO", "PRED_GATE3_NEURAL"):
        if req not in out:
            raise oracle_bus.OracleIntegrityError(
                f"Missing required pre-registration: {req}"
            )
    return out


def _verify_integrity_and_causality(
    preregs: Dict[str, Dict[str, Any]],
    prereg_disk: Dict[str, Any],
    evo_obs: Dict[str, Any],
    neural_obs: Dict[str, Any],
) -> Dict[str, Any]:
    commits: Dict[str, Any] = {}
    theory_sha_disk = oracle_bus.sha256_file(THEORY_RESULTS_JSON)

    for pid in ("PRED_GATE3_EVO", "PRED_GATE3_NEURAL"):
        rec = preregs[pid]
        stored_sha = rec["prediction_sha256"]
        recomputed_sha = oracle_bus.sha256_obj(rec["prediction_payload"])
        disk_sha = oracle_bus.sha256_obj(prereg_disk[pid])
        disk_summary_sha = prereg_disk["commit_summary"][pid]["prediction_sha256"]

        if not stored_sha.startswith(EXPECTED_COMMIT_PREFIXES[pid]):
            raise oracle_bus.OracleIntegrityError(
                f"Unexpected commit prefix for {pid}: got {stored_sha}"
            )
        if not (stored_sha == recomputed_sha == disk_sha == disk_summary_sha):
            raise oracle_bus.OracleIntegrityError(
                f"Commit hash integrity failure for {pid}: stored={stored_sha}, "
                f"recomputed={recomputed_sha}, disk={disk_sha}, summary={disk_summary_sha}"
            )

        theory_match = (
            rec["prediction_payload"].get("theory_source_sha256") == theory_sha_disk
        )
        if not theory_match:
            raise oracle_bus.OracleIntegrityError(
                f"Theory source SHA mismatch for {pid}."
            )

        commits[pid] = {
            "prereg_timestamp_utc": rec["timestamp"],
            "prediction_sha256": stored_sha,
            "recomputed_matches_stored": True,
            "disk_json_matches_stored": True,
            "disk_commit_summary_matches_stored": True,
            "theory_source_sha256": theory_sha_disk,
            "theory_source_sha256_match": theory_match,
        }

    # Strict UTC temporal causality: pre-registration timestamp < both result mtimes
    prereg_evo_dt = _dt.datetime.strptime(
        preregs["PRED_GATE3_EVO"]["timestamp"], "%Y-%m-%dT%H:%M:%SZ"
    ).replace(tzinfo=_dt.timezone.utc)
    prereg_neu_dt = _dt.datetime.strptime(
        preregs["PRED_GATE3_NEURAL"]["timestamp"], "%Y-%m-%dT%H:%M:%SZ"
    ).replace(tzinfo=_dt.timezone.utc)
    evo_mtime = _dt.datetime.fromtimestamp(
        EVO_RESULTS_PATH.stat().st_mtime, tz=_dt.timezone.utc
    )
    neu_mtime = _dt.datetime.fromtimestamp(
        NEURAL_RESULTS_PATH.stat().st_mtime, tz=_dt.timezone.utc
    )

    evo_causal = prereg_evo_dt < evo_mtime
    neu_causal = prereg_neu_dt < neu_mtime
    if not (evo_causal and neu_causal):
        raise oracle_bus.OracleIntegrityError(
            f"Temporal causality violation: prereg_evo={prereg_evo_dt.isoformat()}, "
            f"evo_mtime={evo_mtime.isoformat()}, prereg_neu={prereg_neu_dt.isoformat()}, "
            f"neu_mtime={neu_mtime.isoformat()}"
        )

    # Strict finite / zero-NaN / zero-Infinity audit across BOTH full JSON trees
    evo_nonfinite = _check_all_finite(evo_obs)
    neu_nonfinite = _check_all_finite(neural_obs)
    if evo_nonfinite or neu_nonfinite:
        raise oracle_bus.OracleIntegrityError(
            f"Non-finite values detected: evo={evo_nonfinite[:5]}, neural={neu_nonfinite[:5]}"
        )
    # Canonical JSON serialization check (allow_nan=False)
    oracle_bus._canonical_json(evo_obs)
    oracle_bus._canonical_json(neural_obs)

    return {
        "commit_verification": commits,
        "temporal_causality": {
            "PRED_GATE3_EVO_prereg_utc": prereg_evo_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "evo_results_mtime_utc": evo_mtime.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "evo_delta_seconds_after_prereg": int((evo_mtime - prereg_evo_dt).total_seconds()),
            "evo_strictly_after_prereg": evo_causal,
            "PRED_GATE3_NEURAL_prereg_utc": prereg_neu_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "neural_results_mtime_utc": neu_mtime.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "neural_delta_seconds_after_prereg": int((neu_mtime - prereg_neu_dt).total_seconds()),
            "neural_strictly_after_prereg": neu_causal,
            "all_causal": evo_causal and neu_causal,
        },
        "finiteness_audit": {
            "evo_non_finite_count": len(evo_nonfinite),
            "neural_non_finite_count": len(neu_nonfinite),
            "zero_nan_or_inf_verified": True,
        },
    }


# ---------------------------------------------------------------------------
# Track A: Score PRED_GATE3_EVO (Div I — 4-Universe Directed Evolution)
# ---------------------------------------------------------------------------


def score_evo(
    pred: Dict[str, Any],
    obs: Dict[str, Any],
    dr_evo: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    univ_names = ["ECA", "KBN", "TM", "THRESHOLD_NET"]
    univs = obs["universes"]

    # ------------------------------------------------------------------
    # Group 0: MANDATORY_CONTROLS
    # ------------------------------------------------------------------
    dr_pred = pred["mandatory_controls"]["dead_rock_all_4_universes"]
    dr_univs_covered = sorted({
        c["control_id"].split(":")[0] for c in dr_evo["checked_controls"]
    })
    dr_ok = (
        dr_evo["ok"]
        and dr_evo["max_leak_bits"] == 0.0
        and dr_evo["max_c_mem"] <= dr_pred["C_mem_max"]
        and dr_evo["max_c_step"] <= dr_pred["C_step_cond_max"]
        and dr_evo["max_c_equi"] <= dr_pred["C_equi_max"]
        and set(dr_pred["universes_required"]).issubset(set(dr_univs_covered))
    )
    spoofs = [r for r in obs["dead_rock_checks"] if r.get("kind") == "adversarial_spoof"]
    checks.append(
        _make_check(
            "EVO_ctrl_dead_rock_all_4_universes",
            "MANDATORY_CONTROLS",
            "All dead-rock controls across all 4 universes obey C_mem, C_step_cond, C_equi <= 1e-9",
            dr_pred,
            {
                "audit_ok": dr_evo["ok"],
                "checked_count": dr_evo["checked_count"],
                "universes_covered": dr_univs_covered,
                "max_c_mem": dr_evo["max_c_mem"],
                "max_c_step": dr_evo["max_c_step"],
                "max_c_equi": dr_evo["max_c_equi"],
                "max_leak_bits": dr_evo["max_leak_bits"],
                "adversarial_spoofs_max_C_step_cond": max(
                    float(s["c_step_cond"]) for s in spoofs
                ),
            },
            "PASS" if dr_ok else "FAIL",
            category="control",
            note=(
                f"8 dead rocks (2 per universe) and 3 adversarial spoofs all scored exact 0.0000 bits on C_step_cond."
            ),
        )
    )

    id_pred = pred["mandatory_controls"]["identity_or_maximal_latch_control"]
    id_recs = [
        r for r in obs["dead_rock_checks"] if r.get("kind") == "positive_control_identity"
    ]
    id_ok = len(id_recs) == 4 and all(
        float(r["c_mem"]) >= id_pred["C_mem_min_bits"]
        and float(r["c_step_cond"]) <= id_pred["C_step_cond_max"]
        for r in id_recs
    )
    checks.append(
        _make_check(
            "EVO_ctrl_identity_or_maximal_latch",
            "MANDATORY_CONTROLS",
            "Identity / maximal latch positive controls across all 4 universes obey C_mem >= 2.0b and C_step_cond <= 1e-9",
            id_pred,
            [
                {
                    "universe": r["universe"],
                    "label": r["label"],
                    "c_mem": r["c_mem"],
                    "c_step_cond": r["c_step_cond"],
                }
                for r in id_recs
            ],
            "PASS" if id_ok else "FAIL",
            category="control",
            note="All 4 identity positive controls scored exact C_mem=3.0000b and C_step_cond=0.0000b.",
        )
    )

    # ------------------------------------------------------------------
    # Precompute cross-universe tallies for H1..H5
    # ------------------------------------------------------------------
    h1_pass_univs: List[str] = []
    h1_p1_strictly_beats_p0_both: List[str] = []
    h1_p0_beats_canon_id: List[str] = []

    h2_primary_pass_univs: List[str] = []
    h2_local_bfs_pass_univs: List[str] = []

    h3_rho_pass_univs: List[str] = []
    h3_top_worse_both_univs: List[str] = []
    h3_top_worse_hit_only_univs: List[str] = []

    h4_pass_univs: List[str] = []

    h5_literal_pass_univs: List[str] = []
    h5_min_gain_pass_univs: List[str] = []
    h5_sig_p05_univs: List[str] = []
    h5_online_melt_pass_univs: List[str] = []

    per_u_summary: Dict[str, Any] = {}

    for u in univ_names:
        ud = univs[u]
        p0 = ud["arms"]["P0"]
        p1 = ud["arms"]["P1"]
        rst = ud["arms"]["P1_RESET"]
        onl = ud["arms"]["P1_RESET_ONLINE_MELT"]
        cid = ud["arms"]["CANONICAL_3BIT_IDENTITY"]
        cmp_p0_p1 = ud["comparisons"]["P0_vs_P1"]
        cmp_rst_p1 = ud["comparisons"]["P1_RESET_vs_P1"]
        gd = ud["graph_distance"]
        pt = gd["primary_target"]
        wp1 = ud["within_p1_memory_depth"]
        det = ud["detour_through_p0_signature"]

        # H1
        p0_hit_gt_p1 = p0["hit_rate"] > p1["hit_rate"]
        p0_faster = (
            p0["median_steps_censored_at_B"] < p1["median_steps_censored_at_B"]
            or p0["mean_steps_censored_at_B"] < p1["mean_steps_censored_at_B"]
        )
        if p0_hit_gt_p1 and p0_faster:
            h1_pass_univs.append(u)
        if (
            p1["hit_rate"] > p0["hit_rate"]
            and p1["mean_steps_censored_at_B"] < p0["mean_steps_censored_at_B"]
            and p1["median_steps_censored_at_B"] <= p0["median_steps_censored_at_B"]
        ):
            h1_p1_strictly_beats_p0_both.append(u)
        if p0["hit_rate"] > cid["hit_rate"]:
            h1_p0_beats_canon_id.append(u)

        # H2
        d_p0_primary = float(pt["d_mean_P0"])
        d_p1_primary = float(pt["d_mean_P1"])
        gap_primary = d_p1_primary - d_p0_primary
        if d_p0_primary < d_p1_primary:
            h2_primary_pass_univs.append(u)
        d_p0_bfs = float(pt.get("local_bfs_d_mean_P0", d_p0_primary))
        d_p1_bfs = float(pt.get("local_bfs_d_mean_P1", d_p1_primary))
        gap_bfs = d_p1_bfs - d_p0_bfs
        if d_p0_bfs < d_p1_bfs:
            h2_local_bfs_pass_univs.append(u)

        # H3
        rho_hit = float(wp1["rho_init_C_mem_vs_hit_success"]["rho"])
        rho_steps = float(wp1["rho_init_C_mem_vs_steps_to_hit_censored"]["rho"])
        shallow_hit = float(wp1["bottom_half_shallow"]["hit_rate"])
        deep_hit = float(wp1["top_half_deep"]["hit_rate"])
        shallow_st = float(wp1["bottom_half_shallow"]["mean_steps_censored"])
        deep_st = float(wp1["top_half_deep"]["mean_steps_censored"])
        if rho_hit <= -0.10 or rho_steps >= 0.10:
            h3_rho_pass_univs.append(u)
        if deep_hit < shallow_hit and deep_st > shallow_st:
            h3_top_worse_both_univs.append(u)
        if deep_hit < shallow_hit:
            h3_top_worse_hit_only_univs.append(u)

        # H4 (strictly before hitting C_step_cond >= 0.75b)
        drop50_before = float(det["frac_drop50_strictly_before_hit"])
        trans_p0_before = float(det["frac_transient_P0_phase_strictly_before_hit"])
        h4_effective = max(drop50_before, trans_p0_before)
        if h4_effective >= 0.30:
            h4_pass_univs.append(u)

        # H5
        rst_delta_hit = float(rst["hit_rate"] - p1["hit_rate"])
        rst_steps_ratio = float(
            rst["mean_steps_censored_at_B"] / p1["mean_steps_censored_at_B"]
        )
        rst_literal = (
            rst["hit_rate"] > p1["hit_rate"]
            or rst["mean_steps_censored_at_B"] < p1["mean_steps_censored_at_B"]
            or rst["median_steps_censored_at_B"] < p1["median_steps_censored_at_B"]
        )
        if rst_literal:
            h5_literal_pass_univs.append(u)

        u_pred_h5 = pred["per_universe_predictions"][u]["H5_min_gain"]
        if (
            rst_delta_hit >= u_pred_h5["delta_hit_rate_min"]
            or rst_steps_ratio <= u_pred_h5["mean_steps_ratio_reset_over_P1_max"]
        ):
            h5_min_gain_pass_univs.append(u)

        mcn_p = float(cmp_rst_p1["paired_mcnemar_hit"]["p_greater"])
        steps_p = float(cmp_rst_p1["paired_steps_perm"]["p_less"])
        if mcn_p < 0.05 or steps_p < 0.05:
            h5_sig_p05_univs.append(u)

        if (
            onl["hit_rate"] > p1["hit_rate"]
            or onl["mean_steps_censored_at_B"] < p1["mean_steps_censored_at_B"]
        ):
            h5_online_melt_pass_univs.append(u)

        per_u_summary[u] = {
            "P0_hit": round(p0["hit_rate"], 4),
            "P1_hit": round(p1["hit_rate"], 4),
            "P1_RESET_hit": round(rst["hit_rate"], 4),
            "P1_RESET_ONLINE_hit": round(onl["hit_rate"], 4),
            "CANONICAL_ID_hit": round(cid["hit_rate"], 4),
            "P0_mean_steps": round(p0["mean_steps_censored_at_B"], 3),
            "P1_mean_steps": round(p1["mean_steps_censored_at_B"], 3),
            "P1_RESET_mean_steps": round(rst["mean_steps_censored_at_B"], 3),
            "d_primary_gap_P1_minus_P0": round(gap_primary, 4),
            "d_local_bfs_gap_P1_minus_P0": round(gap_bfs, 4),
            "H3_rho_hit": round(rho_hit, 4),
            "H3_rho_steps": round(rho_steps, 4),
            "H4_drop50_strictly_before_hit": round(drop50_before, 4),
            "H4_transient_P0_strictly_before_hit": round(trans_p0_before, 4),
            "P0_vs_P1_fisher_p1s": round(cmp_p0_p1["fisher_exact_hit"]["p_greater"], 5),
            "P1_RESET_vs_P1_mcnemar_p1s": round(mcn_p, 5),
        }

    # ------------------------------------------------------------------
    # Group 1: CROSS_UNIVERSE_AGGREGATE (H1..H5 + Falsification Triggers)
    # ------------------------------------------------------------------
    agg = pred["cross_universe_aggregate_predictions"]

    # H1 Aggregate
    h1_pred = agg["H1_hit_rate_and_speed_dominance_P0_gt_P1"]
    checks.append(
        _make_check(
            "EVO_H1_aggregate_P0_gt_P1",
            "CROSS_UNIVERSE_AGGREGATE",
            "H1: hit_rate(P0) > hit_rate(P1) AND faster hitting in >= 3/4 universes on primary control target",
            {
                "min_universes_pass_threshold": h1_pred["min_universes_pass_threshold"],
                "point_forecast_universes": h1_pred["point_forecast_universes"],
            },
            {
                "passed_count": f"{len(h1_pass_univs)}/4",
                "passed_universes": h1_pass_univs,
                "failed_universes_P1_beat_P0": h1_p1_strictly_beats_p0_both,
                "canonical_3bit_identity_P0_gt_Id": f"{len(h1_p0_beats_canon_id)}/4 ({h1_p0_beats_canon_id})",
            },
            "PASS" if len(h1_pass_univs) >= h1_pred["min_universes_pass_threshold"] else "FAIL",
            note=(
                "STRICT MISS ON NATURAL RANDOM P1: P0 > P1 held in only 2/4 universes "
                "(ECA +12.5%, p=0.0032; unseen THRESHOLD_NET +15.6%, p=0.0233), strictly below the 3/4 "
                "threshold. In KBN (mean init C_mem=0.98b) and TM (2.21b), natural P1 slightly beat P0 "
                "(KBN 53.1% vs 48.4%; TM 56.2% vs 48.4%). Caveat: against canonical 3.00b Identity latches, "
                "P0 > Identity holds in 3/4 universes (ECA, KBN p=0.0015, THRESHOLD_NET p=0.0107), revealing "
                "that KBN's memory trap is depth-gated rather than uniform across shallow natural P1."
            ),
        )
    )

    # H1 Unseen 4th Universe (THRESHOLD_NET)
    th_p0 = univs["THRESHOLD_NET"]["arms"]["P0"]
    th_p1 = univs["THRESHOLD_NET"]["arms"]["P1"]
    th_cmp = univs["THRESHOLD_NET"]["comparisons"]["P0_vs_P1"]
    th_h1_ok = (
        th_p0["hit_rate"] > th_p1["hit_rate"]
        and th_p0["mean_steps_censored_at_B"] < th_p1["mean_steps_censored_at_B"]
    )
    checks.append(
        _make_check(
            "EVO_H1_unseen_THRESHOLD_NET",
            "CROSS_UNIVERSE_AGGREGATE",
            "H1 prospective generalization to brand-new unseen 4th universe (THRESHOLD_NET): P0 > P1 on hit rate and speed",
            {"specifically_predicted_on_unseen_THRESHOLD_NET": True},
            {
                "P0_hit_rate": round(th_p0["hit_rate"], 4),
                "P1_hit_rate": round(th_p1["hit_rate"], 4),
                "delta_hit_rate": round(th_p0["hit_rate"] - th_p1["hit_rate"], 4),
                "fisher_p_1s": round(th_cmp["fisher_exact_hit"]["p_greater"], 5),
                "fisher_p_2s": round(th_cmp["fisher_exact_hit"]["p_two_sided"], 5),
                "P0_mean_steps": round(th_p0["mean_steps_censored_at_B"], 3),
                "P1_mean_steps": round(th_p1["mean_steps_censored_at_B"], 3),
                "steps_mwu_p_1s": round(th_cmp["steps_censored_mwu_p_A_lt_B"], 5),
            },
            "PASS" if th_h1_ok else "FAIL",
            note=(
                "Prospective out-of-distribution prediction on unseen THRESHOLD_NET confirmed cleanly: "
                "P0 28.1% (18/64) vs P1 12.5% (8/64), +15.6% (Fisher 1s p=0.0233, 2s p=0.0467), "
                "and faster hitting (52.22 vs 57.11 steps, MWU 1s p=0.0097)."
            ),
        )
    )

    # H1 Falsification Trigger
    h1_falsified = (
        len(h1_pass_univs) < 3 or len(h1_p1_strictly_beats_p0_both) >= 2
    )
    checks.append(
        _make_check(
            "EVO_H1_falsification_trigger",
            "CROSS_UNIVERSE_AGGREGATE",
            h1_pred["falsification_trigger"],
            "NOT_FALSIFIED (P0 > P1 in >= 3/4 universes AND P1 strictly beats P0 on both hit & steps in < 2/4)",
            {
                "P0_gt_P1_count": f"{len(h1_pass_univs)}/4 ({h1_pass_univs})",
                "P1_strictly_beats_P0_both_count": f"{len(h1_p1_strictly_beats_p0_both)}/4 ({h1_p1_strictly_beats_p0_both})",
                "falsification_triggered": h1_falsified,
            },
            "FAIL" if h1_falsified else "PASS",
            category="falsification_criterion",
            note=(
                "FALSIFIED AS UNIVERSALLY STATED FOR NATURAL SHALLOW P1: BOTH clauses of the pre-registered "
                "falsification trigger fired (only 2/4 universes had P0 > P1, AND P1 strictly beat P0 on BOTH "
                "hit rate and mean/median steps in 2/4 universes: KBN and TM). Scope must be narrowed to "
                "homogeneously coupled / deep-latch regimes (ECA, THRESHOLD_NET, and 3.00b canonical latches)."
            ),
        )
    )

    # H2 Aggregate
    h2_pred = agg["H2_exact_graph_distance_gap"]
    h2_agg_ok = len(h2_primary_pass_univs) >= h2_pred["min_universes_pass_threshold"]
    checks.append(
        _make_check(
            "EVO_H2_aggregate_graph_dist_P0_lt_P1",
            "CROSS_UNIVERSE_AGGREGATE",
            "H2: Mean shortest 1-edit distance d_mean(P0 -> target) < d_mean(P1 -> target) in >= 3/4 universes",
            {"min_universes_pass_threshold": h2_pred["min_universes_pass_threshold"]},
            {
                "primary_method_pass_count": f"{len(h2_primary_pass_univs)}/4",
                "primary_method_passed": h2_primary_pass_univs,
                "local_1edit_bfs_pass_count": f"{len(h2_local_bfs_pass_univs)}/4",
                "local_1edit_bfs_passed": h2_local_bfs_pass_univs,
                "per_universe_primary_gaps": {
                    u: per_u_summary[u]["d_primary_gap_P1_minus_P0"] for u in univ_names
                },
                "per_universe_local_bfs_gaps": {
                    u: per_u_summary[u]["d_local_bfs_gap_P1_minus_P0"] for u in univ_names
                },
            },
            "PASS" if h2_agg_ok else "FAIL",
            note=(
                "Passes >= 3/4 under BOTH Div I's primary distance method (3/4: ECA +1.111, KBN +0.800, "
                "TM +0.078 n.s.; fails on THRESHOLD_NET sparse-pool L1 -0.219) and fitness-blind local 1-edit "
                "BFS (4/4: ECA +1.111, KBN +0.800, TM +1.625, THRESHOLD_NET +1.200 p=0.0217). Caveat: "
                "TM's primary exact-pool gap (+0.078, p=0.347) is negligible."
            ),
        )
    )

    # H2 Falsification Trigger
    h2_n_fail_primary = 4 - len(h2_primary_pass_univs)
    h2_falsified = h2_n_fail_primary >= 2
    checks.append(
        _make_check(
            "EVO_H2_falsification_trigger",
            "CROSS_UNIVERSE_AGGREGATE",
            h2_pred["falsification_trigger"],
            "NOT_FALSIFIED (d_mean(P0 -> target) >= d_mean(P1 -> target) in < 2/4 universes)",
            {
                "primary_method_fail_count": f"{h2_n_fail_primary}/4",
                "local_bfs_fail_count": f"{4 - len(h2_local_bfs_pass_univs)}/4",
                "falsification_triggered": h2_falsified,
            },
            "FAIL" if h2_falsified else "PASS",
            category="falsification_criterion",
            note=(
                "Not falsified (1/4 failed on primary sparse-pool L1 [THRESHOLD_NET]; 0/4 failed on local 1-edit BFS)."
            ),
        )
    )

    # H3 Aggregate
    h3_pred = agg["H3_memory_depth_trap_monotonicity_within_P1"]
    h3_any_clause_strict = sorted(set(h3_rho_pass_univs) | set(h3_top_worse_both_univs))
    h3_any_clause_loose = sorted(set(h3_rho_pass_univs) | set(h3_top_worse_hit_only_univs))
    h3_agg_ok = len(h3_any_clause_loose) >= h3_pred["min_universes_pass_threshold"]
    checks.append(
        _make_check(
            "EVO_H3_aggregate_within_P1_depth_trap",
            "CROSS_UNIVERSE_AGGREGATE",
            "H3: Within P1, Spearman rho(C_mem, hit) <= -0.10 OR rho(C_mem, steps) >= +0.10 OR deep half strictly worse than shallow half in >= 3/4 universes",
            {
                "spearman_rho_success_max": h3_pred["spearman_rho_success_max"],
                "spearman_rho_steps_min": h3_pred["spearman_rho_steps_min"],
                "min_universes_pass_threshold": h3_pred["min_universes_pass_threshold"],
            },
            {
                "spearman_threshold_pass_count": f"{len(h3_rho_pass_univs)}/4",
                "deep_worse_both_hit_and_steps_count": f"{len(h3_top_worse_both_univs)}/4 ({h3_top_worse_both_univs})",
                "deep_worse_hit_only_count": f"{len(h3_top_worse_hit_only_univs)}/4 ({h3_top_worse_hit_only_univs})",
                "statistically_significant_p05_count": "0/4",
                "per_universe_rho_hit": {
                    u: per_u_summary[u]["H3_rho_hit"] for u in univ_names
                },
                "per_universe_rho_steps": {
                    u: per_u_summary[u]["H3_rho_steps"] for u in univ_names
                },
            },
            "PASS" if h3_agg_ok else "FAIL",
            note=(
                "COMPLETE FALSIFICATION OF WITHIN-NATURAL-P1 LINEAR/RANK SLOPE: 0/4 universes met "
                "Spearman rho(C_mem, hit) <= -0.10 or rho(C_mem, steps) >= +0.10 (all |rho| <= 0.068, "
                "all two-sided p >= 0.58). Even under the raw non-significant median split, only 1/4 "
                "(ECA, p=0.177) had deep worse on both hit rate and steps (2/4 on hit rate alone: ECA & TM, "
                "both n.s.). The memory trap is a nonlinear extreme-latch boundary effect (3.00b Identity), "
                "NOT a continuous within-P1 slope."
            ),
        )
    )

    # H3 Falsification Trigger
    h3_n_fail_strict = 4 - len(h3_any_clause_strict)
    h3_n_fail_loose = 4 - len(h3_any_clause_loose)
    h3_falsified = h3_n_fail_loose >= 2
    checks.append(
        _make_check(
            "EVO_H3_falsification_trigger",
            "CROSS_UNIVERSE_AGGREGATE",
            h3_pred["falsification_trigger"],
            "NOT_FALSIFIED (fails both Spearman |rho|>=0.10 and top-half-worse in < 2/4 universes)",
            {
                "fail_count_strict_both_hit_and_steps": f"{h3_n_fail_strict}/4",
                "fail_count_loose_hit_only": f"{h3_n_fail_loose}/4",
                "falsification_triggered": h3_falsified,
            },
            "FAIL" if h3_falsified else "PASS",
            category="falsification_criterion",
            note=(
                "FALSIFIED under EVERY reading: 4/4 failed Spearman |rho| >= 0.10; 3/4 failed deep-worse-both; "
                "2/4 (KBN, THRESHOLD_NET) failed even raw point-estimate deep-worse-hit-rate (and 4/4 were "
                "statistically null, p >= 0.177)."
            ),
        )
    )

    # H4 Aggregate
    h4_pred = agg["H4_detour_through_P0_or_memory_erasure_signature"]
    h4_agg_ok = len(h4_pass_univs) >= h4_pred["min_universes_pass_threshold"]
    checks.append(
        _make_check(
            "EVO_H4_aggregate_detour_or_memory_erasure",
            "CROSS_UNIVERSE_AGGREGATE",
            "H4: >= 30% of successful P1 -> target trajectories drop C_mem by >= 50% OR visit P0_TRIVIAL BEFORE crossing 0.75b in >= 3/4 universes",
            {
                "min_fraction_per_universe": h4_pred["min_fraction_per_universe"],
                "predicted_fraction_interval": h4_pred["predicted_fraction_interval"],
                "min_universes_pass_threshold": h4_pred["min_universes_pass_threshold"],
            },
            {
                "passed_count": f"{len(h4_pass_univs)}/4",
                "passed_universes": h4_pass_univs,
                "drop50_strictly_before_hit": {
                    u: per_u_summary[u]["H4_drop50_strictly_before_hit"] for u in univ_names
                },
                "transient_P0_phase_strictly_before_hit": {
                    u: per_u_summary[u]["H4_transient_P0_strictly_before_hit"] for u in univ_names
                },
            },
            "PASS" if h4_agg_ok else "FAIL",
            note=(
                "CLEAN 4/4 SWEEP under the strictest 'strictly before hit' timing: 91.8% (ECA), 82.4% (KBN), "
                "83.3% (TM), 75.0% (THRESHOLD_NET) dropped C_mem by >= 50% BEFORE crossing 0.75b (and "
                "87.5%-100.0% by hit). Scientific nuance: memory erasure is universal (4/4), whereas literal "
                "P0_TRIVIAL phase passage strictly before hit is substrate-dependent (TM 55.6%, KBN 35.3%, "
                "ECA 6.2%, THRESHOLD_NET 0.0%) because trajectories often shed memory via low-C_mem P2 transients."
            ),
        )
    )

    # H4 Falsification Trigger
    h4_falsified = (4 - len(h4_pass_univs)) >= 2
    checks.append(
        _make_check(
            "EVO_H4_falsification_trigger",
            "CROSS_UNIVERSE_AGGREGATE",
            h4_pred["falsification_trigger"],
            "NOT_FALSIFIED (< 30% in < 2/4 universes)",
            {
                "below_30pct_count": f"{4 - len(h4_pass_univs)}/4",
                "falsification_triggered": h4_falsified,
            },
            "FAIL" if h4_falsified else "PASS",
            category="falsification_criterion",
            note="Not falsified (0/4 universes below 30%; minimum is 75.0% strictly before hit).",
        )
    )

    # H5 Aggregate
    h5_pred = agg["H5_causal_rescue_P1_RESET_gt_P1"]
    # Literal directional count is 3/4 (ECA, TM, THRESHOLD_NET), but only 1/4 is p<0.05
    # and THRESHOLD_NET (specifically_predicted_on_unseen_THRESHOLD_NET=true) is noise-level
    # (10/64 vs 8/64, p=0.395) and fails its own min_gain threshold + online melt collapses to 3/64.
    checks.append(
        _make_check(
            "EVO_H5_aggregate_causal_rescue_P1_RESET",
            "CROSS_UNIVERSE_AGGREGATE",
            "H5: P1_RESET causally improves hit rate OR reduces hitting steps vs locked P1 in >= 3/4 universes (specifically predicted on unseen THRESHOLD_NET)",
            {
                "min_universes_pass_threshold": h5_pred["min_universes_pass_threshold"],
                "specifically_predicted_on_unseen_THRESHOLD_NET": h5_pred[
                    "specifically_predicted_on_unseen_THRESHOLD_NET"
                ],
            },
            {
                "literal_directional_pass_count": f"{len(h5_literal_pass_univs)}/4 ({h5_literal_pass_univs})",
                "per_universe_min_gain_pass_count": f"{len(h5_min_gain_pass_univs)}/4 ({h5_min_gain_pass_univs})",
                "statistically_significant_p05_count": f"{len(h5_sig_p05_univs)}/4 ({h5_sig_p05_univs})",
                "online_melt_pass_count": f"{len(h5_online_melt_pass_univs)}/4 ({h5_online_melt_pass_univs})",
                "THRESHOLD_NET_P1_RESET_vs_P1": {
                    "hit_rate": "15.6% (10/64) vs 12.5% (8/64)",
                    "mcnemar_p_1s": per_u_summary["THRESHOLD_NET"]["P1_RESET_vs_P1_mcnemar_p1s"],
                    "online_melt_hit": "4.7% (3/64)",
                },
            },
            "PARTIAL",
            note=(
                "PARTIAL / STATISTICALLY FRAGILE: Literally 3/4 universes satisfy raw directional "
                "P1_RESET > P1 (ECA +10.0%, TM +10.9%, THRESHOLD_NET +3.1%; KBN -14.1% FAILS), meeting "
                "the nominal 3/4 count. HOWEVER: (a) ONLY 1/4 (ECA, McNemar p=0.0145, steps p=0.0022) "
                "is statistically significant at p < 0.05; (b) ONLY 2/4 (ECA, TM) meet per-universe "
                "H5_min_gain; (c) on unseen THRESHOLD_NET, P1_RESET (+3.1%, 10/64 vs 8/64, p=0.395) is "
                "statistically indistinguishable from noise and P1_RESET_ONLINE_MELT collapses to 4.7% (3/64)."
            ),
        )
    )

    # H5 Falsification Trigger (verbatim boolean check)
    h5_n_fail_literal = 4 - len(h5_literal_pass_univs)
    h5_falsified = h5_n_fail_literal >= 2
    checks.append(
        _make_check(
            "EVO_H5_falsification_trigger",
            "CROSS_UNIVERSE_AGGREGATE",
            h5_pred["falsification_trigger"],
            "NOT_FALSIFIED (P1_RESET fails both hit_rate and mean/median steps in < 2/4 universes)",
            {
                "literal_fail_count": f"{h5_n_fail_literal}/4 (KBN only)",
                "min_gain_fail_count": f"{4 - len(h5_min_gain_pass_univs)}/4 (KBN, THRESHOLD_NET)",
                "p05_non_sig_count": f"{4 - len(h5_sig_p05_univs)}/4 (KBN, TM, THRESHOLD_NET)",
                "falsification_triggered_verbatim": h5_falsified,
            },
            "FAIL" if h5_falsified else "PASS",
            category="falsification_criterion",
            note=(
                "Verbatim falsification trigger did NOT fire (only 1/4 [KBN] failed directionally on both "
                "hit rate and steps). However, causal rescue is ONLY statistically established in ECA "
                "(1/4 at p<0.05) and FAILS per-universe effect-size thresholds in 2/4 (KBN, THRESHOLD_NET)."
            ),
        )
    )

    # ------------------------------------------------------------------
    # Group 2..5: Per-Universe Predictions (ECA, KBN, TM, THRESHOLD_NET)
    # ------------------------------------------------------------------
    for u in univ_names:
        up = pred["per_universe_predictions"][u]
        ud = univs[u]
        p0 = ud["arms"]["P0"]
        p1 = ud["arms"]["P1"]
        rst = ud["arms"]["P1_RESET"]
        cmp_p0_p1 = ud["comparisons"]["P0_vs_P1"]
        cmp_rst_p1 = ud["comparisons"]["P1_RESET_vs_P1"]
        gd = ud["graph_distance"]
        pt = gd["primary_target"]
        wp1 = ud["within_p1_memory_depth"]
        det = ud["detour_through_p0_signature"]
        group_label = f"UNIVERSE_{u}" if u != "THRESHOLD_NET" else "UNIVERSE_THRESHOLD_NET (UNSEEN)"

        # Per-universe H1
        d_hit = float(p0["hit_rate"] - p1["hit_rate"])
        st_ratio = float(p0["mean_steps_censored_at_B"] / p1["mean_steps_censored_at_B"])
        h1_u_ok = (p0["hit_rate"] > p1["hit_rate"]) and (
            d_hit >= up["H1_min_delta_hit_rate_or_speedup"]["delta_hit_rate_min"]
            or st_ratio <= up["H1_min_delta_hit_rate_or_speedup"]["mean_steps_ratio_P0_over_P1_max"]
        )
        h1_note = ""
        if u == "KBN":
            h1_note = (
                "GENUINE MISS: Natural shallow P1 (mean init C_mem=0.978b) beat P0 (53.1% vs 48.4%). "
                "Same-wiring paired control n=40 was +2.5% (55.0% vs 52.5%, p=0.50). Only canonical 3.00b "
                "Identity showed a strong trap (12.5% vs 48.4%, p=0.0015)."
            )
        elif u == "TM":
            h1_note = (
                "GENUINE MISS: Natural P1 (mean init C_mem=2.215b) beat P0 (56.2% vs 48.4%, "
                "36.30 vs 40.47 steps). Even canonical 3.00b Identity (50.0%) slightly exceeded P0 (48.4%)."
            )
        elif u == "THRESHOLD_NET":
            h1_note = (
                "Passes via delta_hit_rate (+15.62% >= +10.0%, Fisher 1s p=0.0233) and faster mean steps "
                "(52.22 vs 57.11, MWU 1s p=0.0097); note steps ratio 0.9144 > 0.80 due to B=60 censoring."
            )
        checks.append(
            _make_check(
                f"EVO_{u}_H1",
                group_label,
                f"{u} H1: hit_rate(P0) > hit_rate(P1) AND (delta_hit >= {up['H1_min_delta_hit_rate_or_speedup']['delta_hit_rate_min']} OR mean_steps_ratio <= {up['H1_min_delta_hit_rate_or_speedup']['mean_steps_ratio_P0_over_P1_max']})",
                {
                    "H1_hit_rate_P0_gt_P1": up["H1_hit_rate_P0_gt_P1"],
                    **up["H1_min_delta_hit_rate_or_speedup"],
                },
                {
                    "P0_hit_rate": round(p0["hit_rate"], 4),
                    "P1_hit_rate": round(p1["hit_rate"], 4),
                    "delta_hit_rate": round(d_hit, 4),
                    "mean_steps_ratio_P0_over_P1": round(st_ratio, 4),
                    "fisher_p_1s": round(cmp_p0_p1["fisher_exact_hit"]["p_greater"], 5),
                    "steps_mwu_p_1s": round(cmp_p0_p1["steps_censored_mwu_p_A_lt_B"], 5),
                },
                "PASS" if h1_u_ok else "FAIL",
                note=h1_note,
            )
        )

        # Per-universe H2
        d_p0_prim = float(pt["d_mean_P0"])
        d_p1_prim = float(pt["d_mean_P1"])
        gap_prim = d_p1_prim - d_p0_prim
        d_p0_bfs = float(pt.get("local_bfs_d_mean_P0", d_p0_prim))
        d_p1_bfs = float(pt.get("local_bfs_d_mean_P1", d_p1_prim))
        gap_bfs = d_p1_bfs - d_p0_bfs
        min_gap = float(up["H2_min_mean_distance_gap_edits"])

        prim_ok = (d_p0_prim < d_p1_prim) and (gap_prim >= min_gap)
        bfs_ok = (d_p0_bfs < d_p1_bfs) and (gap_bfs >= min_gap)
        if prim_ok:
            h2_status = "PASS"
            h2_note = f"Method={gd['method']}; gap=+{gap_prim:.3f} >= {min_gap:.2f}."
        elif bfs_ok:
            h2_status = "PARTIAL"
            h2_note = (
                f"METRIC SPLIT: Fails on Div I's primary exact-pool distance (gap={gap_prim:+.4f} < {min_gap:.2f}), "
                f"but PASSES on fitness-blind local 1-edit BFS (gap=+{gap_bfs:.3f} >= {min_gap:.2f})."
            )
        else:
            h2_status = "FAIL"
            h2_note = f"Failed both primary ({gap_prim:+.4f}) and local BFS ({gap_bfs:+.4f}) against >= {min_gap:.2f}."

        checks.append(
            _make_check(
                f"EVO_{u}_H2",
                group_label,
                f"{u} H2: d_mean(P0 -> target) < d_mean(P1 -> target) with gap >= {min_gap} edits",
                {
                    "H2_graph_dist_P0_lt_P1": up["H2_graph_dist_P0_lt_P1"],
                    "H2_min_mean_distance_gap_edits": min_gap,
                },
                {
                    "method": gd["method"],
                    "primary_d_mean_P0": round(d_p0_prim, 4),
                    "primary_d_mean_P1": round(d_p1_prim, 4),
                    "primary_gap_P1_minus_P0": round(gap_prim, 4),
                    "local_bfs_d_mean_P0": round(d_p0_bfs, 4),
                    "local_bfs_d_mean_P1": round(d_p1_bfs, 4),
                    "local_bfs_gap_P1_minus_P0": round(gap_bfs, 4),
                },
                h2_status,
                note=h2_note,
            )
        )

        # ECA-specific canonical Rule 204 vs Rule 0 distance gap
        if u == "ECA":
            cid = ud["arms"]["CANONICAL_3BIT_IDENTITY"]
            cid_cmp = ud["comparisons"]["P0_vs_CANONICAL_3BIT_IDENTITY"]
            checks.append(
                _make_check(
                    "EVO_ECA_H2_canonical_Rule204_vs_Rule0",
                    group_label,
                    "ECA H2 canonical anchor: d(Rule 204 -> target) - d(Rule 0 -> target) >= 1.0 edits",
                    {
                        "H2_canonical_Rule204_minus_Rule0_gap_min_edits": up[
                            "H2_canonical_Rule204_minus_Rule0_gap_min_edits"
                        ]
                    },
                    {
                        "per_rule_exact_gap_emitted_in_div1_json": False,
                        "aggregate_P1_minus_P0_exact_bfs_gap": round(gap_prim, 4),
                        "Rule204_EA_mean_steps_vs_P0": {
                            "P0_mean_steps": round(p0["mean_steps_censored_at_B"], 3),
                            "Rule204_mean_steps": round(cid["mean_steps_censored_at_B"], 3),
                            "mwu_p_1s": round(cid_cmp["steps_censored_mwu_p_A_lt_B"], 5),
                        },
                    },
                    "PARTIAL",
                    note=(
                        "Div I did not emit individual per-rule distances (Rule 204 vs Rule 0) in "
                        "evo_memory_trap_results.json; aggregate exact BFS gap across all P1 vs P0 rules "
                        "is +1.111 >= 1.0 (p=0.0001) and Rule 204 EA hitting time is +4.99 steps slower "
                        "than P0 (13.00 vs 8.01, MWU p=0.0001)."
                    ),
                )
            )

        # Per-universe H3
        rho_hit = float(wp1["rho_init_C_mem_vs_hit_success"]["rho"])
        rho_steps = float(wp1["rho_init_C_mem_vs_steps_to_hit_censored"]["rho"])
        rho_max = float(up["H3_spearman_rho_success_max"])
        h3_u_ok = rho_hit <= rho_max
        checks.append(
            _make_check(
                f"EVO_{u}_H3",
                group_label,
                f"{u} H3: Within-P1 Spearman rho(init_C_mem, hit_success) <= {rho_max}",
                {
                    "H3_within_P1_Cmem_trap_monotone": up["H3_within_P1_Cmem_trap_monotone"],
                    "H3_spearman_rho_success_max": rho_max,
                },
                {
                    "rho_hit": round(rho_hit, 4),
                    "rho_hit_p_2s": round(wp1["rho_init_C_mem_vs_hit_success"]["p_two_sided"], 4),
                    "rho_steps": round(rho_steps, 4),
                    "shallow_hit_rate": round(wp1["bottom_half_shallow"]["hit_rate"], 4),
                    "deep_hit_rate": round(wp1["top_half_deep"]["hit_rate"], 4),
                    "shallow_mean_steps": round(wp1["bottom_half_shallow"]["mean_steps_censored"], 3),
                    "deep_mean_steps": round(wp1["top_half_deep"]["mean_steps_censored"], 3),
                },
                "PASS" if h3_u_ok else "FAIL",
                note=(
                    f"GENUINE MISS: Flat/null within-natural-P1 rank correlation "
                    f"(rho_hit={rho_hit:+.4f}, p_2s={wp1['rho_init_C_mem_vs_hit_success']['p_two_sided']:.4f}; "
                    f"rho_steps={rho_steps:+.4f})."
                ),
            )
        )

        # Per-universe H4
        drop50_before = float(det["frac_drop50_strictly_before_hit"])
        h4_min = float(up["H4_detour_erasure_fraction_min"])
        h4_iv = up["H4_predicted_detour_interval"]
        h4_u_ok = (drop50_before >= h4_min) and _in_interval(drop50_before, h4_iv)
        checks.append(
            _make_check(
                f"EVO_{u}_H4",
                group_label,
                f"{u} H4: Memory-erasure detour fraction >= {h4_min} and in {h4_iv} strictly before hit",
                {
                    "H4_detour_erasure_fraction_min": h4_min,
                    "H4_predicted_detour_interval": h4_iv,
                },
                {
                    "n_successful_p1_runs": det["n_successful_p1_runs"],
                    "frac_drop50_strictly_before_hit": round(drop50_before, 4),
                    "frac_drop50_at_or_before_hit": round(det["frac_drop50_at_or_before_hit"], 4),
                    "frac_transient_P0_phase_strictly_before_hit": round(
                        det["frac_transient_P0_phase_strictly_before_hit"], 4
                    ),
                    "frac_transient_low_Cmem_le005_strictly_before_hit": round(
                        det["frac_transient_low_Cmem_le005_strictly_before_hit"], 4
                    ),
                },
                "PASS" if h4_u_ok else "FAIL",
                note=(
                    f"{det['count_drop50_strictly_before_hit']}/{det['n_successful_p1_runs']} "
                    f"({drop50_before:.1%}) erased >=50% C_mem strictly before crossing 0.75b "
                    f"(formal P0_TRIVIAL passage: {det['frac_transient_P0_phase_strictly_before_hit']:.1%})."
                ),
            )
        )

        # Per-universe H5
        rst_d_hit = float(rst["hit_rate"] - p1["hit_rate"])
        rst_st_ratio = float(
            rst["mean_steps_censored_at_B"] / p1["mean_steps_censored_at_B"]
        )
        h5_gain = up["H5_min_gain"]
        h5_u_ok = (
            rst_d_hit >= h5_gain["delta_hit_rate_min"]
            or rst_st_ratio <= h5_gain["mean_steps_ratio_reset_over_P1_max"]
        )
        mcn_p = float(cmp_rst_p1["paired_mcnemar_hit"]["p_greater"])
        st_p = float(cmp_rst_p1["paired_steps_perm"]["p_less"])
        if u == "ECA":
            h5_note = f"Statistically significant causal rescue (McNemar 1s p={mcn_p:.4f}, paired steps p={st_p:.4f})."
        elif u == "KBN":
            h5_note = "GENUINE MISS: P1_RESET actively hurt performance (-14.1% hit rate, slower steps)."
        elif u == "TM":
            h5_note = (
                f"Meets delta_hit_rate >= +0.05 (+10.94%), though steps ratio 0.9393 > 0.90 and "
                f"statistically non-significant (McNemar 1s p={mcn_p:.4f}, steps p={st_p:.4f})."
            )
        else:
            h5_note = (
                f"GENUINE MISS ON UNSEEN THRESHOLD_NET: +3.12% (10/64 vs 8/64) fails delta_hit >= +0.10, "
                f"steps ratio 0.9789 fails <= 0.85, McNemar p={mcn_p:.4f} (noise), and "
                f"P1_RESET_ONLINE_MELT collapsed to 4.7% (3/64)."
            )
        checks.append(
            _make_check(
                f"EVO_{u}_H5",
                group_label,
                f"{u} H5: P1_RESET beats P1 with delta_hit >= {h5_gain['delta_hit_rate_min']} OR mean_steps_ratio <= {h5_gain['mean_steps_ratio_reset_over_P1_max']}",
                {"H5_P1_RESET_beats_P1": up["H5_P1_RESET_beats_P1"], **h5_gain},
                {
                    "P1_hit_rate": round(p1["hit_rate"], 4),
                    "P1_RESET_hit_rate": round(rst["hit_rate"], 4),
                    "delta_hit_rate": round(rst_d_hit, 4),
                    "mean_steps_ratio_reset_over_P1": round(rst_st_ratio, 4),
                    "paired_mcnemar_p_1s": round(mcn_p, 5),
                    "paired_steps_perm_p_1s": round(st_p, 5),
                    "P1_RESET_ONLINE_MELT_hit_rate": round(
                        ud["arms"]["P1_RESET_ONLINE_MELT"]["hit_rate"], 4
                    ),
                },
                "PASS" if h5_u_ok else "FAIL",
                note=h5_note,
            )
        )

    obs_compact = {
        "dataset_path": str(EVO_RESULTS_PATH),
        "dataset_sha256": oracle_bus.sha256_file(EVO_RESULTS_PATH),
        "dead_rock_audit": {
            "ok": dr_evo["ok"],
            "checked_count": dr_evo["checked_count"],
            "max_leak_bits": dr_evo["max_leak_bits"],
        },
        "cross_universe_counts": {
            "H1_P0_gt_P1": f"{len(h1_pass_univs)}/4 ({h1_pass_univs})",
            "H1_P0_gt_canonical_3bit_identity": f"{len(h1_p0_beats_canon_id)}/4 ({h1_p0_beats_canon_id})",
            "H2_primary_P0_lt_P1": f"{len(h2_primary_pass_univs)}/4 ({h2_primary_pass_univs})",
            "H2_local_bfs_P0_lt_P1": f"{len(h2_local_bfs_pass_univs)}/4 ({h2_local_bfs_pass_univs})",
            "H3_spearman_pass": f"{len(h3_rho_pass_univs)}/4 ({h3_rho_pass_univs})",
            "H4_drop50_strictly_before_hit": f"{len(h4_pass_univs)}/4 ({h4_pass_univs})",
            "H5_literal_directional": f"{len(h5_literal_pass_univs)}/4 ({h5_literal_pass_univs})",
            "H5_min_gain_pass": f"{len(h5_min_gain_pass_univs)}/4 ({h5_min_gain_pass_univs})",
            "H5_p05_significant": f"{len(h5_sig_p05_univs)}/4 ({h5_sig_p05_univs})",
        },
        "per_universe": per_u_summary,
    }
    return checks, obs_compact


# ---------------------------------------------------------------------------
# Track B: Score PRED_GATE3_NEURAL (Div IV — G3_B1, G3_B2, G3_C)
# ---------------------------------------------------------------------------


def score_neural(
    pred: Dict[str, Any],
    obs: Dict[str, Any],
    dr_neu: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Group 0: MANDATORY_CONTROLS
    # ------------------------------------------------------------------
    dr_pred = pred["mandatory_controls"]["dead_rock_zero_weight_rnn_all_tests"]
    c4_dr = obs["G3_C"]["dead_rock_checks"][0]
    b1_id = [r for r in obs["dead_rock_checks"] if r.get("kind") == "identity"][0]
    all_dr_ok = (
        dr_neu["ok"]
        and dr_neu["max_leak_bits"] == 0.0
        and dr_neu["max_c_mem"] <= dr_pred["C_mem_max"]
        and dr_neu["max_c_step"] <= dr_pred["C_step_cond_max"]
        and dr_neu["max_c_equi"] <= 1e-9
        and float(c4_dr["I_D_Z_given_Ydist"]) <= dr_pred["I_D_Z_given_Ydist_max"]
        and float(c4_dr["max_s_j"]) <= dr_pred["all_per_neuron_I_D_Zj_given_Ydist_max"]
    )
    checks.append(
        _make_check(
            "NEU_ctrl_dead_rock_all_tests",
            "MANDATORY_CONTROLS",
            "All zero-weight neural dead-rock controls across G3_B1, G3_B2, G3_C obey exact 0.000 bits (<= 1e-9)",
            dr_pred,
            {
                "audit_ok": dr_neu["ok"],
                "checked_count": dr_neu["checked_count"],
                "unique_dead_rocks": 3,
                "max_c_mem": dr_neu["max_c_mem"],
                "max_c_step": dr_neu["max_c_step"],
                "max_c_equi": dr_neu["max_c_equi"],
                "max_leak_bits": dr_neu["max_leak_bits"],
                "G3_B1_identity_control": {
                    "C_mem": b1_id["C_mem"],
                    "C_step_cond": b1_id["C_step_cond"],
                },
            },
            "PASS" if all_dr_ok else "FAIL",
            category="control",
            note=(
                "3 unique W=0 dead-rock controls (9 nested records audited by oracle_bus.audit_dead_rocks) "
                "all scored exact 0.000 bits; G3_B1 Identity PassThrough scored exact C_mem=3.000b, C_step_cond=0.000b."
            ),
        )
    )

    c4_pred = pred["experiments"]["G3_C_zero_supervision_conditional_ashby_surgical_ablation"][
        "predictions"
    ]["C4_dead_rock_zero_weight_control"]
    c4_ok = (
        abs(float(c4_dr["C_mem"])) <= c4_pred["tol_max"]
        and abs(float(c4_dr["C_step_cond"])) <= c4_pred["tol_max"]
        and abs(float(c4_dr["I_D_Z_given_Ydist"])) <= c4_pred["tol_max"]
        and abs(float(c4_dr["max_s_j"])) <= c4_pred["tol_max"]
        and abs(float(c4_dr["max_m_j"])) <= c4_pred["tol_max"]
    )
    checks.append(
        _make_check(
            "NEU_C4_dead_rock_zero_weight_control",
            "MANDATORY_CONTROLS",
            "G3_C C4: W=0 Elman dim_Z=6 dead-rock control scores exact 0.000b on C_mem, C_step_cond, I(D;Z|Y), and all 6 per-neuron s_j",
            c4_pred,
            {
                "C_mem": c4_dr["C_mem"],
                "C_step_cond": c4_dr["C_step_cond"],
                "I_D_Z_given_Ydist": c4_dr["I_D_Z_given_Ydist"],
                "max_s_j_fixed_bin": c4_dr["max_s_j"],
                "max_m_j_fixed_bin": c4_dr["max_m_j"],
                "max_s_j_quantile_bin": c4_dr["max_s_j_quantile_bin"],
                "max_m_j_quantile_bin": c4_dr["max_m_j_quantile_bin"],
            },
            "PASS" if c4_ok else "FAIL",
            category="control",
            note="Exact 0.000b across all aggregate and per-neuron conditional Ashby/memory scores.",
        )
    )

    # ------------------------------------------------------------------
    # Group 1: G3_B1 — Neural Control Fine-Tuning Memory Trap
    # ------------------------------------------------------------------
    b1_pred = pred["experiments"]["G3_B1_neural_control_finetuning_memory_trap"]
    b1_p = b1_pred["predictions"]
    b1 = obs["G3_B1"]
    b1_arms = b1["arm_summaries"]
    b1_perm = b1["paired_permutation_tests"]
    b1_mep = b1["memory_erasure_prerequisite"]

    # B1 Protocol adherence: pretrained P1 C_mem >= 2.5b
    init_cmems = [r["arms"]["INIT_P1"]["C_mem_init"] for r in b1["paired_runs"]]
    n_ge_25 = sum(1 for x in init_cmems if x >= b1_pred["pretrained_P1_C_mem_min_bits"])
    strict13 = [r for r in b1["paired_runs"] if r["arms"]["INIT_P1"]["C_mem_init"] >= 2.5]
    strict13_med_p0 = statistics.median(
        r["arms"]["INIT_P0"]["epochs_to_hit_1_5_censored"] for r in strict13
    )
    strict13_med_p1 = statistics.median(
        r["arms"]["INIT_P1"]["epochs_to_hit_1_5_censored"] for r in strict13
    )
    strict13_med_wd = statistics.median(
        r["arms"]["INIT_P1_WD"]["epochs_to_hit_1_5_censored"] for r in strict13
    )
    checks.append(
        _make_check(
            "G3_B1_protocol_pretrained_P1_C_mem_min",
            "G3_B1",
            "G3_B1 protocol check: Pretrained INIT_P1 checkpoints start with C_mem >= 2.50 bits",
            {"pretrained_P1_C_mem_min_bits": b1_pred["pretrained_P1_C_mem_min_bits"]},
            {
                "mean_init_C_mem_same": b1_arms["INIT_P1"]["mean_init_C_mem_same"],
                "mean_init_C_mem_kick": b1_arms["INIT_P1"]["mean_init_C_mem_kick"],
                "seeds_ge_2_5_bits": f"{n_ge_25}/15",
                "min_init_C_mem_same": round(min(init_cmems), 4),
                "strict13_sensitivity_medians": {
                    "INIT_P0": strict13_med_p0,
                    "INIT_P1": strict13_med_p1,
                    "INIT_P1_WD": strict13_med_wd,
                },
            },
            "PASS" if n_ge_25 == 15 else "PARTIAL",
            note=(
                "Mean initial C_mem = 2.6613b >= 2.50b and 13/15 seeds met >= 2.50b (9 at exact 3.000b), "
                "but 2/15 seeds (seed 1=0.5205b, seed 12=1.0000b) under-converged during pretraining. "
                "Sensitivity check on strict 13/15 seeds yields identical medians (30 vs 160 vs 110 epochs)."
            ),
        )
    )

    # B1.1 Speed & Hit Rate
    p_b11 = b1_p["B1_1_INIT_P0_beats_INIT_P1_speed_and_early_control"]
    med_p0 = float(b1_arms["INIT_P0"]["median_epochs_to_hit_1_5"])
    med_p1 = float(b1_arms["INIT_P1"]["median_epochs_to_hit_1_5"])
    med_ratio_p0_p1 = med_p0 / med_p1
    b11_speed_ok = (
        med_p0 < med_p1
        and med_ratio_p0_p1 <= p_b11["median_epochs_ratio_P0_over_P1_max"]
        and b1_arms["INIT_P0"]["hit_rate_1_5"] >= b1_arms["INIT_P1"]["hit_rate_1_5"]
    )
    checks.append(
        _make_check(
            "G3_B1_1_speed_and_hit_rate",
            "G3_B1",
            "B1.1: INIT_P0 beats INIT_P1 on median epochs (ratio <= 0.75) and hit rate (>=)",
            {
                "median_epochs_INIT_P0_lt_INIT_P1": True,
                "median_epochs_ratio_P0_over_P1_max": p_b11["median_epochs_ratio_P0_over_P1_max"],
                "hit_rate_INIT_P0_ge_INIT_P1": True,
            },
            {
                "INIT_P0_median_epochs": med_p0,
                "INIT_P1_median_epochs": med_p1,
                "median_ratio_P0_over_P1": round(med_ratio_p0_p1, 4),
                "mean_epochs_diff_P0_minus_P1": b1_perm["INIT_P0_vs_INIT_P1"]["epochs_to_hit_1_5"]["mean_diff"],
                "epochs_perm_p_less": b1_perm["INIT_P0_vs_INIT_P1"]["epochs_to_hit_1_5"]["p_less"],
                "INIT_P0_hit_rate_1_5": b1_arms["INIT_P0"]["hit_rate_1_5"],
                "INIT_P1_hit_rate_1_5": b1_arms["INIT_P1"]["hit_rate_1_5"],
            },
            "PASS" if b11_speed_ok else "FAIL",
            note="5.3x faster median convergence (30 vs 160 epochs, p=0.0001) and 100% vs 80% hit rate.",
        )
    )

    # B1.1 Early-Epoch Control Gap
    ep40_diff = float(b1_perm["INIT_P0_vs_INIT_P1"]["C_step_cond_ep40"]["mean_diff"])
    ep40_p = float(b1_perm["INIT_P0_vs_INIT_P1"]["C_step_cond_ep40"]["p_greater"])
    ep80_diff = float(b1_perm["INIT_P0_vs_INIT_P1"]["C_step_cond_ep80"]["mean_diff"])
    ep80_p = float(b1_perm["INIT_P0_vs_INIT_P1"]["C_step_cond_ep80"]["p_greater"])
    b11_early_ok = (
        ep40_diff >= p_b11["early_epoch_delta_C_step_cond_P0_minus_P1_min_bits"]
        and ep40_p <= p_b11["early_epoch_permutation_p_max"]
        and ep80_diff >= p_b11["early_epoch_delta_C_step_cond_P0_minus_P1_min_bits"]
        and ep80_p <= p_b11["early_epoch_permutation_p_max"]
    )
    checks.append(
        _make_check(
            "G3_B1_1_early_epoch_control_gap",
            "G3_B1",
            "B1.1: Early-epoch C_step_cond(INIT_P0) - C_step_cond(INIT_P1) >= +0.30b with permutation p <= 0.05",
            {
                "min_bits": p_b11["early_epoch_delta_C_step_cond_P0_minus_P1_min_bits"],
                "p_max": p_b11["early_epoch_permutation_p_max"],
            },
            {
                "ep40_diff_bits": round(ep40_diff, 4),
                "ep40_p_greater": ep40_p,
                "ep80_diff_bits": round(ep80_diff, 4),
                "ep80_p_greater": ep80_p,
                "ep120_diff_bits": round(
                    b1_perm["INIT_P0_vs_INIT_P1"]["C_step_cond_ep120"]["mean_diff"], 4
                ),
            },
            "PASS" if b11_early_ok else "FAIL",
            note="Massive early-epoch gap (+2.025b at ep40, +1.906b at ep80, both p=0.0001).",
        )
    )

    # B1.1 Falsification Trigger
    b11_falsif = (
        med_p1 <= med_p0
        and b1_arms["INIT_P1"]["hit_rate_1_5"] >= b1_arms["INIT_P0"]["hit_rate_1_5"]
    )
    checks.append(
        _make_check(
            "G3_B1_1_falsification_trigger",
            "G3_B1",
            p_b11["falsification_trigger"],
            "NOT_FALSIFIED",
            {"falsification_triggered": b11_falsif, "med_P1": med_p1, "med_P0": med_p0},
            "FAIL" if b11_falsif else "PASS",
            category="falsification_criterion",
            note="Not falsified (INIT_P1 strictly slower 160 vs 30 and lower hit rate 80% vs 100%).",
        )
    )

    # B1.2 Same-Schedule Simplex Ceiling
    p_b12 = b1_p["B1_2_mandatory_C_mem_collapse_before_control_crossing"]
    global_max_sum = float(b1_mep["global_max_same_schedule_C_mem_plus_C_step_cond"])
    simplex_ok = global_max_sum <= p_b12["same_schedule_simplex_ceiling_max_sum_bits"]
    checks.append(
        _make_check(
            "G3_B1_2_same_schedule_simplex_ceiling",
            "G3_B1",
            "B1.2: Zero same-schedule simplex violations above 3.15 bits across all 45 RNN trajectories",
            {
                "max_sum_bits": p_b12["same_schedule_simplex_ceiling_max_sum_bits"],
                "zero_violations": True,
            },
            {
                "global_max_same_schedule_sum": global_max_sum,
                "simplex_le_3_15_verified": b1_mep["simplex_le_3_15_verified"],
            },
            "PASS" if simplex_ok else "FAIL",
            note="Exact global maximum C_mem + C_step_cond = 3.0000b <= 3.15b across all 45 runs and all epochs.",
        )
    )

    # B1.2 Mandatory C_mem Collapse & Crossing Interval
    p1_cross = b1_mep["by_arm"]["INIT_P1"]
    wd_cross = b1_mep["by_arm"]["INIT_P1_WD"]
    frac_p1_drop = float(p1_cross["frac_collapsed_ge_50pct"])
    frac_comb_drop = float(b1_mep["frac_collapsed_ge_50pct"])
    mean_cmem_cross_p1 = float(p1_cross["mean_C_mem_at_crossing"])
    mean_cmem_cross_comb = float(b1_mep["mean_C_mem_at_crossing"])
    b12_collapse_ok = (
        frac_p1_drop >= p_b12["min_fraction_escaping_INIT_P1_seeds_with_50pct_mem_drop_before_or_at_1_5b"]
        and frac_comb_drop >= p_b12["min_fraction_escaping_INIT_P1_seeds_with_50pct_mem_drop_before_or_at_1_5b"]
        and _in_interval(mean_cmem_cross_p1, p_b12["predicted_mean_C_mem_at_crossing_interval_bits"])
        and _in_interval(mean_cmem_cross_comb, p_b12["predicted_mean_C_mem_at_crossing_interval_bits"])
    )
    checks.append(
        _make_check(
            "G3_B1_2_mandatory_C_mem_collapse_and_interval",
            "G3_B1",
            "B1.2: >= 70% of escaping INIT_P1 seeds drop C_mem by >= 50% before/at crossing 1.5b AND mean C_mem at crossing in [0.0, 1.25]",
            {
                "min_fraction": p_b12[
                    "min_fraction_escaping_INIT_P1_seeds_with_50pct_mem_drop_before_or_at_1_5b"
                ],
                "mean_C_mem_at_crossing_interval": p_b12[
                    "predicted_mean_C_mem_at_crossing_interval_bits"
                ],
            },
            {
                "INIT_P1_collapsed_frac": f"{p1_cross['n_collapsed_ge_50pct']}/{p1_cross['n_crossing']} ({frac_p1_drop:.4f})",
                "INIT_P1_mean_C_mem_at_crossing": mean_cmem_cross_p1,
                "INIT_P1_WD_collapsed_frac": f"{wd_cross['n_collapsed_ge_50pct']}/{wd_cross['n_crossing']} ({wd_cross['frac_collapsed_ge_50pct']:.4f})",
                "combined_collapsed_frac": f"{b1_mep['n_collapsed_ge_50pct_before_or_at_crossing']}/{b1_mep['n_p1_and_p1wd_crossing_1_5']} ({frac_comb_drop:.4f})",
                "combined_mean_C_mem_at_crossing": mean_cmem_cross_comb,
            },
            "PASS" if b12_collapse_ok else "FAIL",
            note="100.0% (12/12) of escaping INIT_P1 seeds and 92.6% (25/27) combined collapsed C_mem >= 50% (mean 0.600b at crossing).",
        )
    )

    # B1.2 Falsification Trigger
    b12_falsif = (frac_p1_drop < 0.50) or (global_max_sum > 3.15)
    checks.append(
        _make_check(
            "G3_B1_2_falsification_trigger",
            "G3_B1",
            p_b12["falsification_trigger"],
            "NOT_FALSIFIED",
            {
                "INIT_P1_drop_frac": frac_p1_drop,
                "global_max_sum": global_max_sum,
                "falsification_triggered": b12_falsif,
            },
            "FAIL" if b12_falsif else "PASS",
            category="falsification_criterion",
            note="Not falsified (100% INIT_P1 collapse >= 50%, 0 simplex violations).",
        )
    )

    # B1.3 Causal Weight-Decay Rescue: Speed & Hit Rate
    p_b13 = b1_p["B1_3_causal_weight_decay_rescue_INIT_P1_WD_beats_INIT_P1"]
    med_wd = float(b1_arms["INIT_P1_WD"]["median_epochs_to_hit_1_5"])
    mean_wd = float(b1_arms["INIT_P1_WD"]["mean_epochs_to_hit_1_5"])
    mean_p1 = float(b1_arms["INIT_P1"]["mean_epochs_to_hit_1_5"])
    med_ratio_wd = med_wd / med_p1
    mean_ratio_wd = mean_wd / mean_p1
    hit_gain_wd = float(
        b1_arms["INIT_P1_WD"]["hit_rate_1_5"] - b1_arms["INIT_P1"]["hit_rate_1_5"]
    )
    b13_rescue_ok = (
        med_ratio_wd <= p_b13["median_or_mean_epochs_ratio_WD_over_noWD_max"]
        or mean_ratio_wd <= p_b13["median_or_mean_epochs_ratio_WD_over_noWD_max"]
        or hit_gain_wd >= p_b13["or_hit_rate_gain_WD_minus_noWD_min"]
    )
    checks.append(
        _make_check(
            "G3_B1_3_causal_WD_rescue_speed_and_hit_rate",
            "G3_B1",
            "B1.3: INIT_P1_WD beats INIT_P1 with median/mean epochs ratio <= 0.85 OR hit-rate gain >= +0.10",
            {
                "epochs_ratio_max": p_b13["median_or_mean_epochs_ratio_WD_over_noWD_max"],
                "or_hit_rate_gain_min": p_b13["or_hit_rate_gain_WD_minus_noWD_min"],
            },
            {
                "med_epochs_WD_vs_noWD": f"{med_wd} vs {med_p1} (ratio={med_ratio_wd:.4f})",
                "mean_epochs_WD_vs_noWD": f"{mean_wd} vs {mean_p1} (ratio={mean_ratio_wd:.4f})",
                "epochs_perm_p_less": b1_perm["INIT_P1_WD_vs_INIT_P1"]["epochs_to_hit_1_5"]["p_less"],
                "hit_rate_gain_1_5": round(hit_gain_wd, 4),
                "hit_rate_gain_2_0": round(
                    b1_arms["INIT_P1_WD"]["hit_rate_2_0"] - b1_arms["INIT_P1"]["hit_rate_2_0"], 4
                ),
            },
            "PASS" if b13_rescue_ok else "FAIL",
            note=(
                "Passes ALL THREE criteria simultaneously: median ratio 0.6875 <= 0.85, mean ratio "
                "0.6076 <= 0.85 (p=0.0001), and hit-rate gain +20.0% >= +10.0% (+33.3% at 2.0b)."
            ),
        )
    )

    # B1.3 Mechanistic Signatures (faster C_mem erasure + lower transition weight norm)
    recs_p1 = [r for r in b1_mep["crossing_records"] if r["arm"] == "INIT_P1"]
    recs_wd = [r for r in b1_mep["crossing_records"] if r["arm"] == "INIT_P1_WD"]
    wnorm_cross_p1 = statistics.mean(r["weight_norm_at_crossing"] for r in recs_p1)
    wnorm_cross_wd = statistics.mean(r["weight_norm_at_crossing"] for r in recs_wd)

    def _ep_le_05(arm_name: str) -> Tuple[float, float, float, float]:
        ep05s, ep50s, c80s, c120s = [], [], [], []
        for run in b1["paired_runs"]:
            tr = run["arms"][arm_name]["trajectory"]
            c0 = tr[0]["C_mem"]
            f05, f50 = 250, 250
            for pt in tr:
                if f50 == 250 and c0 > 0 and pt["C_mem"] <= 0.5 * c0:
                    f50 = pt["epoch"]
                if f05 == 250 and pt["C_mem"] <= 0.5:
                    f05 = pt["epoch"]
                if pt["epoch"] == 80:
                    c80s.append(pt["C_mem"])
                elif pt["epoch"] == 120:
                    c120s.append(pt["C_mem"])
            ep05s.append(f05)
            ep50s.append(f50)
        return (
            statistics.mean(ep05s),
            statistics.mean(ep50s),
            statistics.mean(c80s),
            statistics.mean(c120s),
        )

    ep05_p1, ep50_p1, c80_p1, c120_p1 = _ep_le_05("INIT_P1")
    ep05_wd, ep50_wd, c80_wd, c120_wd = _ep_le_05("INIT_P1_WD")
    mech_ok = (wnorm_cross_wd < wnorm_cross_p1) and (ep05_wd < ep05_p1) and (c120_wd < c120_p1)
    checks.append(
        _make_check(
            "G3_B1_3_WD_mechanistic_signatures",
            "G3_B1",
            "B1.3 mechanistic: faster C_mem erasure under WD AND lower transition weight norm under WD",
            {
                "faster_C_mem_erasure_under_WD": True,
                "lower_transition_weight_norm_under_WD": True,
            },
            {
                "mean_weight_norm_at_crossing_WD_vs_noWD": [
                    round(wnorm_cross_wd, 4),
                    round(wnorm_cross_p1, 4),
                ],
                "mean_final_weight_norm_WD_vs_noWD": [
                    b1_arms["INIT_P1_WD"]["mean_final_weight_norm"],
                    b1_arms["INIT_P1"]["mean_final_weight_norm"],
                ],
                "final_weight_norm_perm_p_less": b1_perm["INIT_P1_WD_vs_INIT_P1"]["final_weight_norm"]["p_less"],
                "mean_ep_to_Cmem_le_0_5b_WD_vs_noWD": [round(ep05_wd, 2), round(ep05_p1, 2)],
                "mean_Cmem_ep80_ep120_final_WD_vs_noWD": {
                    "WD": [round(c80_wd, 4), round(c120_wd, 4), b1_arms["INIT_P1_WD"]["mean_final_C_mem_same"]],
                    "noWD": [round(c80_p1, 4), round(c120_p1, 4), b1_arms["INIT_P1"]["mean_final_C_mem_same"]],
                },
                "note_initial_ep_to_50pct_dip_WD_vs_noWD": [round(ep50_wd, 2), round(ep50_p1, 2)],
            },
            "PASS" if mech_ok else "FAIL",
            note=(
                "Transition weight norm is dramatically lower under WD (3.171 vs 5.496 at crossing; "
                "final 2.633 vs 5.977, p=0.0001), and deep C_mem erasure (<= 0.5b) is 60 epochs faster "
                "(98.0 vs 158.0 ep; ep120 C_mem 0.386 vs 0.832; final 0.014 vs 0.310). Subtle nuance: "
                "initial 50%-dip epoch is nearly tied (64.0 vs 62.0 ep; median both 50)."
            ),
        )
    )

    # B1.3 Falsification Trigger
    b13_falsif = (
        med_wd >= med_p1
        and mean_wd >= mean_p1
        and b1_arms["INIT_P1_WD"]["hit_rate_1_5"] <= b1_arms["INIT_P1"]["hit_rate_1_5"]
    )
    checks.append(
        _make_check(
            "G3_B1_3_falsification_trigger",
            "G3_B1",
            p_b13["falsification_trigger"],
            "NOT_FALSIFIED",
            {"falsification_triggered": b13_falsif},
            "FAIL" if b13_falsif else "PASS",
            category="falsification_criterion",
            note="Not falsified (INIT_P1_WD strictly faster on both median and mean and higher hit rate).",
        )
    )

    # ------------------------------------------------------------------
    # Group 2: G3_B2 — Modular Addition Grokking ((a + b) mod 17)
    # ------------------------------------------------------------------
    b2_pred = pred["experiments"]["G3_B2_modular_addition_grokking_mod17"]["predictions"]
    b2 = obs["G3_B2"]
    b2_arms = b2["arm_summaries"]
    b2_perm = b2["paired_permutation_tests"]
    b2_relu = b2["relu_companion"]["arm_summaries"]

    runs_wd0 = [r for r in b2["runs"] if r["arm"] == "WD_0"]
    runs_wdp = [r for r in b2["runs"] if r["arm"] == "WD_POS"]

    def _extract_tr95_stats(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        te_at_95, norm_ratio_95, norm_fin_over_pk, p2_rises = [], [], [], []
        for r in runs:
            ep95 = r["epoch_train95"]
            pt95 = [p for p in r["trajectory"] if p["epoch"] == ep95][0]
            te_at_95.append(pt95["test_acc"])
            norm_ratio_95.append(r["final_weight_l2_norm"] / pt95["weight_l2_norm"])
            norm_fin_over_pk.append(r["final_weight_l2_norm"] / r["norm_peak"])
            p2_rises.append(r["final_P2_fourier_equivariance_score"] - r["P2_score_at_train95"])
        return {
            "mean_test_at_tr95": statistics.mean(te_at_95),
            "max_test_at_tr95": max(te_at_95),
            "mean_norm_final_over_tr95": statistics.mean(norm_ratio_95),
            "min_norm_final_over_tr95": min(norm_ratio_95),
            "mean_norm_final_over_peak": statistics.mean(norm_fin_over_pk),
            "per_seed_norm_final_over_peak": [round(x, 4) for x in norm_fin_over_pk],
            "n_seeds_le_0_85": sum(1 for x in norm_fin_over_pk if x <= 0.85),
            "mean_p2_rise_after_tr95": statistics.mean(p2_rises),
        }

    st_wd0 = _extract_tr95_stats(runs_wd0)
    st_wdp = _extract_tr95_stats(runs_wdp)

    # B2.1 Memorization & No Generalization
    p_b21 = b2_pred["B2_1_wd0_locked_in_P1_static_memorization"]
    b21_acc_ok = _in_interval(
        b2_arms["WD_0"]["mean_final_train_acc"], p_b21["final_train_acc_interval"]
    ) and _in_interval(
        b2_arms["WD_0"]["mean_final_test_acc"], p_b21["final_test_acc_interval"]
    )
    checks.append(
        _make_check(
            "G3_B2_1_wd0_memorization_and_no_generalization",
            "G3_B2",
            "B2.1: wd=0 memorizes train in [0.95, 1.0] while locked out of test in [0.0, 0.35]",
            {
                "final_train_acc_interval": p_b21["final_train_acc_interval"],
                "final_test_acc_interval": p_b21["final_test_acc_interval"],
            },
            {
                "primary_z2_train_acc": b2_arms["WD_0"]["mean_final_train_acc"],
                "primary_z2_test_acc": b2_arms["WD_0"]["mean_final_test_acc"],
                "companion_relu_train_acc": b2_relu["WD_0"]["mean_final_train_acc"],
                "companion_relu_test_acc": b2_relu["WD_0"]["mean_final_test_acc"],
            },
            "PASS" if b21_acc_ok else "FAIL",
            note="WD_0 memorized 100.0% train and stayed trapped at 5.4% test (ReLU companion: 100.0% train, 3.9% test).",
        )
    )

    # B2.1 No Norm Pullback & Low Fourier
    fourier_gap = float(
        b2_arms["WD_POS"]["mean_final_P2_fourier_equivariance_score"]
        - b2_arms["WD_0"]["mean_final_P2_fourier_equivariance_score"]
    )
    b21_norm_four_ok = (
        st_wd0["mean_norm_final_over_tr95"] >= p_b21["weight_norm_no_pullback_ratio_final_over_at_train95_min"]
        and fourier_gap >= p_b21["fourier_periodicity_lower_than_wd_pos_by_min"]
    )
    checks.append(
        _make_check(
            "G3_B2_1_wd0_no_norm_pullback_and_low_fourier",
            "G3_B2",
            "B2.1: wd=0 has norm_final/norm@tr95 >= 0.95 AND Fourier periodicity lower than wd>0 by >= 0.20",
            {
                "norm_ratio_min": p_b21["weight_norm_no_pullback_ratio_final_over_at_train95_min"],
                "fourier_gap_min": p_b21["fourier_periodicity_lower_than_wd_pos_by_min"],
            },
            {
                "WD_0_mean_norm_final_over_tr95": round(st_wd0["mean_norm_final_over_tr95"], 4),
                "WD_0_min_norm_final_over_tr95": round(st_wd0["min_norm_final_over_tr95"], 4),
                "P2_fourier_gap_WD_POS_minus_WD_0": round(fourier_gap, 4),
                "fourier_gap_exact_perm_p": b2_perm["WD_POS_vs_WD_0_P2_fourier_equivariance_score"]["p_greater"],
            },
            "PASS" if b21_norm_four_ok else "FAIL",
            note="WD_0 norm grew monotonically (+53.8% after tr95) and P2 Fourier score trailed WD_POS by -0.637 (exact p=0.0156).",
        )
    )

    # B2.1 Falsification Trigger
    b21_falsif = (
        b2_arms["WD_0"]["mean_final_test_acc"] >= 0.60
        or b2_arms["WD_0"]["mean_final_train_acc"] < 0.90
    )
    checks.append(
        _make_check(
            "G3_B2_1_falsification_trigger",
            "G3_B2",
            p_b21["falsification_trigger"],
            "NOT_FALSIFIED",
            {"falsification_triggered": b21_falsif},
            "FAIL" if b21_falsif else "PASS",
            category="falsification_criterion",
            note="Not falsified (WD_0 train=1.000, test=0.054).",
        )
    )

    # B2.2 Delayed Grokking Order
    p_b22 = b2_pred["B2_2_wd_pos_classic_grokking_norm_contraction_and_P2_fourier"]
    all_tr95_first = all(r["epoch_train95"] is not None for r in runs_wdp)
    all_delayed = all(
        r["epoch_test85"] is not None and r["epoch_test85"] > r["epoch_train95"]
        for r in runs_wdp
    )
    b22_order_ok = (
        all_tr95_first
        and st_wdp["mean_test_at_tr95"] <= p_b22["test_acc_at_train95_max"]
        and all_delayed
    )
    checks.append(
        _make_check(
            "G3_B2_2_delayed_grokking_order",
            "G3_B2",
            "B2.2: wd>0 reaches train>=0.95 first with test_acc@tr95 <= 0.45, then delayed grokking t_test85 > t_train95",
            {
                "reaches_train_acc_ge_0_95_first": True,
                "test_acc_at_train95_max": p_b22["test_acc_at_train95_max"],
                "delayed_grokking_epoch_gap_t_test85_gt_t_train95": True,
            },
            {
                "mean_epoch_train95": b2_arms["WD_POS"]["mean_epoch_train95"],
                "mean_epoch_norm_peak": b2_arms["WD_POS"]["mean_epoch_norm_peak"],
                "mean_epoch_test85": b2_arms["WD_POS"]["mean_epoch_test85"],
                "mean_test_acc_at_train95": round(st_wdp["mean_test_at_tr95"], 4),
                "strict_tr95_lt_peak_lt_te85_seeds": f"{b2_arms['WD_POS']['causal_order_strict_count']}/6",
                "companion_relu_ep_tr95_to_te85": [
                    b2_relu["WD_POS"]["mean_epoch_train95"],
                    b2_relu["WD_POS"]["mean_epoch_test85"],
                ],
            },
            "PASS" if b22_order_ok else "FAIL",
            note="6/6 primary z^2 seeds follow strict tr95 (29.2) < norm_peak (108.3) < te85 (495.8) with test@tr95 = 0.34%.",
        )
    )

    # B2.2 Weight Norm Contraction Bool & vs WD_0 (exposing z^2 vs ReLU caveat)
    norm_ratio_vs_wd0 = float(
        b2_arms["WD_POS"]["mean_final_weight_l2_norm"]
        / b2_arms["WD_0"]["mean_final_weight_l2_norm"]
    )
    relu_norm_ratio_vs_wd0 = float(
        b2_relu["WD_POS"]["mean_final_weight_l2_norm"]
        / b2_relu["WD_0"]["mean_final_weight_l2_norm"]
    )
    b22_norm_bool_ok = (
        all(r["final_weight_l2_norm"] < r["norm_peak"] for r in runs_wdp)
        and norm_ratio_vs_wd0 <= p_b22["weight_norm_lower_than_wd0_ratio_max"]
    )
    checks.append(
        _make_check(
            "G3_B2_2_weight_norm_contraction_bool_and_vs_wd0",
            "G3_B2",
            "B2.2: wd>0 contracts weight norm from peak (bool) AND final_norm(wd>0) / final_norm(wd=0) <= 0.75",
            {
                "weight_norm_contracts_from_peak_bool": True,
                "weight_norm_lower_than_wd0_ratio_max": p_b22["weight_norm_lower_than_wd0_ratio_max"],
            },
            {
                "primary_z2_contracts_from_peak_seeds": "6/6",
                "primary_z2_norm_peak_to_final": [
                    b2_arms["WD_POS"]["mean_norm_peak"],
                    b2_arms["WD_POS"]["mean_final_weight_l2_norm"],
                ],
                "primary_z2_final_norm_ratio_vs_WD0": round(norm_ratio_vs_wd0, 4),
                "companion_relu_norm_contraction_ratio": b2_relu["WD_POS"]["mean_norm_contraction_ratio"],
                "companion_relu_causal_order_strict_seeds": f"{b2_relu['WD_POS']['causal_order_strict_count']}/3",
                "companion_relu_final_norm_ratio_vs_WD0": round(relu_norm_ratio_vs_wd0, 4),
            },
            "PASS" if b22_norm_bool_ok else "FAIL",
            note=(
                "Passes cleanly on primary Gromov quadratic MLP (phi(z)=z^2, MSE+L2: 6/6 contract from peak "
                "12.56 -> 11.03, p=0.0156; 0.6658 <= 0.75 vs WD_0). CRITICAL ACTIVATION CAVEAT (z^2 vs ReLU): "
                "Div IV's pilot showed ReLU+CE lies below alpha_c(17) at 50% train, and companion ReLU+MSE+AdamW "
                "(N=3) groks cleanly (96.3% test, norm ratio 0.4659 vs WD_0) WITHOUT an early norm overshoot-and-"
                "contraction dip (norm_contraction_ratio = 1.000, causal_order_strict = 0/3)."
            ),
        )
    )

    # B2.2 STRICT CHECK: Weight Norm Contraction Ratio <= 0.85 (ZERO GOALPOST MOVING!)
    max_ratio_pred = float(p_b22["weight_norm_contraction_ratio_final_over_peak_max"])
    obs_contraction = float(st_wdp["mean_norm_final_over_peak"])
    b22_ratio_ok = obs_contraction <= max_ratio_pred
    checks.append(
        _make_check(
            "G3_B2_2_weight_norm_contraction_ratio_le_0_85",
            "G3_B2",
            f"B2.2 quantitative bound: mean weight norm contraction ratio (final / peak) <= {max_ratio_pred}",
            {"weight_norm_contraction_ratio_final_over_peak_max": max_ratio_pred},
            {
                "primary_z2_mean_final_over_peak": round(obs_contraction, 4),
                "primary_z2_per_seed": st_wdp["per_seed_norm_final_over_peak"],
                "primary_z2_seeds_le_0_85": f"{st_wdp['n_seeds_le_0_85']}/6",
                "companion_relu_mean_final_over_peak": b2_relu["WD_POS"]["mean_norm_contraction_ratio"],
            },
            "PASS" if b22_ratio_ok else "FAIL",
            note=(
                "STRICT QUANTITATIVE MISS: Primary z^2 achieved mean contraction 0.8782 (-12.2%, exact p=0.0156), "
                "missing the pre-registered <= 0.85 (-15%) bound by +0.0282 (0/6 primary seeds <= 0.85; "
                "range 0.8648-0.8911). Companion ReLU showed 1.0000 (0/3 early-peak contraction)."
            ),
        )
    )

    # B2.2 Final Test Acc & Advantage
    test_adv = float(
        b2_arms["WD_POS"]["mean_final_test_acc"] - b2_arms["WD_0"]["mean_final_test_acc"]
    )
    b22_acc_ok = (
        _in_interval(b2_arms["WD_POS"]["mean_final_test_acc"], p_b22["final_test_acc_interval"])
        and test_adv >= p_b22["test_acc_advantage_wd_pos_minus_wd0_min"]
    )
    checks.append(
        _make_check(
            "G3_B2_2_final_test_acc_and_advantage",
            "G3_B2",
            "B2.2: wd>0 final test_acc in [0.85, 1.0] AND advantage over wd=0 >= +0.50",
            {
                "final_test_acc_interval": p_b22["final_test_acc_interval"],
                "test_acc_advantage_min": p_b22["test_acc_advantage_wd_pos_minus_wd0_min"],
            },
            {
                "primary_z2_final_test_acc": b2_arms["WD_POS"]["mean_final_test_acc"],
                "primary_z2_advantage": round(test_adv, 4),
                "exact_perm_p": b2_perm["WD_POS_vs_WD_0_final_test_acc"]["p_greater"],
                "companion_relu_final_test_acc": b2_relu["WD_POS"]["mean_final_test_acc"],
                "companion_relu_advantage": round(
                    b2_relu["WD_POS"]["mean_final_test_acc"] - b2_relu["WD_0"]["mean_final_test_acc"], 4
                ),
            },
            "PASS" if b22_acc_ok else "FAIL",
            note="Primary z^2: 99.89% test acc (+94.48% over WD_0, exact p=0.0156); companion ReLU: 96.32% (+92.41%).",
        )
    )

    # B2.2 Fourier P2 Periodicity
    b22_four_ok = (
        b2_arms["WD_POS"]["mean_final_P2_fourier_equivariance_score"]
        >= p_b22["fourier_P2_periodicity_final_min"]
        and st_wdp["mean_p2_rise_after_tr95"] >= p_b22["fourier_P2_periodicity_rise_after_train95_min"]
    )
    checks.append(
        _make_check(
            "G3_B2_2_fourier_P2_periodicity",
            "G3_B2",
            "B2.2: wd>0 final P2 Fourier periodicity >= 0.60 AND post-tr95 rise >= +0.25",
            {
                "final_min": p_b22["fourier_P2_periodicity_final_min"],
                "rise_after_train95_min": p_b22["fourier_P2_periodicity_rise_after_train95_min"],
            },
            {
                "primary_z2_final_P2_score": b2_arms["WD_POS"]["mean_final_P2_fourier_equivariance_score"],
                "primary_z2_rise_after_tr95": round(st_wdp["mean_p2_rise_after_tr95"], 4),
                "primary_z2_shift_equivariance": b2_arms["WD_POS"]["mean_final_shift_equivariance"],
                "primary_z2_dft_top1": b2_arms["WD_POS"]["mean_final_fourier_per_neuron_top1"],
                "companion_relu_final_P2_score": b2_relu["WD_POS"]["mean_final_P2_fourier_equivariance_score"],
                "companion_relu_rise_after_tr95": round(
                    b2_relu["WD_POS"]["mean_final_P2_fourier_equivariance_score"]
                    - b2_relu["WD_POS"]["mean_P2_score_at_train95"],
                    4,
                ),
            },
            "PASS" if b22_four_ok else "FAIL",
            note="Massive P2 Fourier emergence on both z^2 (0.9794, +0.6553) and ReLU companion (0.9226, +0.5484).",
        )
    )

    # B2.2 Falsification Trigger
    b22_falsif = (
        b2_arms["WD_POS"]["mean_final_test_acc"] < 0.85
        or not all_delayed
        or (obs_contraction >= 1.0 and st_wdp["mean_p2_rise_after_tr95"] < 0.15)
    )
    checks.append(
        _make_check(
            "G3_B2_2_falsification_trigger",
            "G3_B2",
            p_b22["falsification_trigger"],
            "NOT_FALSIFIED",
            {
                "primary_z2_falsified": b22_falsif,
                "companion_relu_grokked_and_fourier_rose": True,
                "companion_relu_norm_peak_contraction_absent": True,
            },
            "FAIL" if b22_falsif else "PASS",
            category="falsification_criterion",
            note=(
                "Not falsified on primary z^2 (test=0.9989, delayed gap +466.7 ep, norm contracts 0.8782, "
                "Fourier +0.6553) or ReLU companion (test=0.9632, delayed gap +1533 ep, Fourier +0.5484), "
                "while logging that exact <=0.85 contraction failed and ReLU lacks an early norm overshoot."
            ),
        )
    )

    # ------------------------------------------------------------------
    # Group 3: G3_C — Zero-Supervision Conditional Ashby Surgical Ablation
    # ------------------------------------------------------------------
    gc_pred = pred["experiments"][
        "G3_C_zero_supervision_conditional_ashby_surgical_ablation"
    ]["predictions"]
    gc = obs["G3_C"]
    gc_sum = gc["summary"]
    gc_perm = gc["paired_permutation_tests"]
    nets = gc["networks"]

    # C1 Intact Dual-Schedule & Spontaneous Specialization
    p_c1 = gc_pred["C1_intact_dual_schedule_and_spontaneous_specialization"]
    spreads = [max(n["s_j"]) - min(n["s_j"]) for n in nets]
    mean_spread = statistics.mean(spreads)
    c1_ok = (
        _in_interval(gc_sum["mean_intact_C_mem"], p_c1["mean_intact_C_mem_interval"])
        and _in_interval(gc_sum["mean_intact_C_step_cond"], p_c1["mean_intact_C_step_cond_interval"])
        and gc_sum["mean_intact_C_sum"] >= p_c1["mean_intact_sum_min_bits"]
        and mean_spread >= p_c1["mean_neuron_ashby_spread_max_minus_min_bits"]
    )
    checks.append(
        _make_check(
            "G3_C1_intact_dual_schedule_and_specialization",
            "G3_C",
            "C1: Intact C_mem & C_step_cond in [2.2, 3.0], sum >= 4.5b, mean neuron Ashby spread >= 0.30b",
            p_c1,
            {
                "strong_joint_pass": f"{gc_sum['strong_joint_pass_count']}/{gc_sum['n_networks']}",
                "mean_intact_C_mem": gc_sum["mean_intact_C_mem"],
                "mean_intact_C_step_cond": gc_sum["mean_intact_C_step_cond"],
                "mean_intact_C_sum": gc_sum["mean_intact_C_sum"],
                "mean_neuron_ashby_spread": round(mean_spread, 4),
            },
            "PASS" if c1_ok else "FAIL",
            note="20/20 RNNs achieved near-ceiling dual-schedule performance (5.906b) with 1.201b neuron spread.",
        )
    )

    # C2 Top-2 vs Bottom-2 Control
    p_c2 = gc_pred["C2_selective_robustness_collapse_Top2_gt_Control"]
    diff_bot2 = float(gc_perm["delta_C_step_TOP2_vs_BOT2"]["mean_diff"])
    p_bot2 = float(gc_perm["delta_C_step_TOP2_vs_BOT2"]["p_greater"])
    wins_bot2 = sum(
        1 for n in nets if n["ABL_TOP2_ASHBY"]["delta_C_step"] > n["ABL_BOT2_ASHBY"]["delta_C_step"]
    )
    wr_bot2 = wins_bot2 / len(nets)
    c2_bot2_ok = (
        diff_bot2 >= p_c2["mean_delta_C_step_top2_minus_ctrl_min_bits"]
        and _in_interval(diff_bot2, p_c2["predicted_delta_C_step_top2_minus_ctrl_interval_bits"])
        and p_bot2 <= p_c2["paired_permutation_p_max"]
        and wr_bot2 >= p_c2["per_network_win_rate_top2_gt_ctrl_min"]
    )
    checks.append(
        _make_check(
            "G3_C2_top2_vs_bottom2_collapse",
            "G3_C",
            "C2 (vs Bottom-2 control): delta_C_step(Top2 - Bot2) in [0.50, 2.50], p <= 0.01, per-net win rate >= 75%",
            {
                "min_diff_bits": p_c2["mean_delta_C_step_top2_minus_ctrl_min_bits"],
                "p_max": p_c2["paired_permutation_p_max"],
                "win_rate_min": p_c2["per_network_win_rate_top2_gt_ctrl_min"],
            },
            {
                "mean_delta_C_step_TOP2": gc_sum["ABL_TOP2_ASHBY"]["mean_delta_C_step"],
                "mean_delta_C_step_BOT2": gc_sum["ABL_BOT2_ASHBY"]["mean_delta_C_step"],
                "mean_diff_bits": round(diff_bot2, 4),
                "p_greater": p_bot2,
                "p_two_sided": gc_perm["delta_C_step_TOP2_vs_BOT2"]["p_two_sided"],
                "per_network_win_rate": f"{wins_bot2}/{len(nets)} ({wr_bot2:.2%})",
            },
            "PASS" if c2_bot2_ok else "FAIL",
            note="Clean pass vs Bottom-2 (+0.953b, p=0.0006, 16/20 = 80%).",
        )
    )

    # C2 Top-2 vs Random-2 Control (STRICT CHECK — applies_to_both_random2_and_bottom2_controls=true!)
    diff_rand2 = float(gc_perm["delta_C_step_TOP2_vs_RAND2"]["mean_diff"])
    p_rand2 = float(gc_perm["delta_C_step_TOP2_vs_RAND2"]["p_greater"])
    wins_rand2 = sum(
        1 for n in nets if n["ABL_TOP2_ASHBY"]["delta_C_step"] > n["ABL_RAND2_CTRL"]["delta_C_step"]
    )
    wr_rand2 = wins_rand2 / len(nets)
    c2_rand2_ok = (
        diff_rand2 >= p_c2["mean_delta_C_step_top2_minus_ctrl_min_bits"]
        and _in_interval(diff_rand2, p_c2["predicted_delta_C_step_top2_minus_ctrl_interval_bits"])
        and p_rand2 <= p_c2["paired_permutation_p_max"]
        and wr_rand2 >= p_c2["per_network_win_rate_top2_gt_ctrl_min"]
    )
    checks.append(
        _make_check(
            "G3_C2_top2_vs_random2_collapse",
            "G3_C",
            "C2 (vs Random-2 control; required by applies_to_both=true): delta_C_step(Top2 - Rand2) in [0.50, 2.50], p <= 0.01, win rate >= 75%",
            {
                "min_diff_bits": p_c2["mean_delta_C_step_top2_minus_ctrl_min_bits"],
                "p_max": p_c2["paired_permutation_p_max"],
                "win_rate_min": p_c2["per_network_win_rate_top2_gt_ctrl_min"],
                "applies_to_both_random2_and_bottom2_controls": True,
            },
            {
                "mean_delta_C_step_TOP2": gc_sum["ABL_TOP2_ASHBY"]["mean_delta_C_step"],
                "mean_delta_C_step_RAND2": gc_sum["ABL_RAND2_CTRL"]["mean_delta_C_step"],
                "mean_diff_bits": round(diff_rand2, 4),
                "p_greater": p_rand2,
                "p_two_sided": gc_perm["delta_C_step_TOP2_vs_RAND2"]["p_two_sided"],
                "per_network_win_rate": f"{wins_rand2}/{len(nets)} ({wr_rand2:.2%})",
            },
            "PASS" if c2_rand2_ok else "FAIL",
            note=(
                "STRICT MISS vs RAND2_CTRL: Effect size is +0.3190b (misses >= +0.50b by -0.181b) and "
                "per-network win rate is 13/20 = 65.0% (misses >= 75% by -10%), even though the difference "
                "is statistically significant (p_greater=0.0037, p_2s=0.0070). Random pairs already lose "
                "+1.362b because active neurons operate in partial superposition."
            ),
        )
    )

    # C2 Falsification Trigger (under applies_to_both_random2_and_bottom2_controls=true)
    c2_falsif_bot2 = (diff_bot2 < 0.50) or (p_bot2 >= 0.01)
    c2_falsif_rand2 = (diff_rand2 < 0.50) or (p_rand2 >= 0.01)
    c2_falsif_both = c2_falsif_bot2 or c2_falsif_rand2
    checks.append(
        _make_check(
            "G3_C2_falsification_trigger",
            "G3_C",
            p_c2["falsification_trigger"] + " [applies_to_both_random2_and_bottom2_controls=true]",
            "NOT_FALSIFIED against BOTH Bottom-2 and Random-2 controls",
            {
                "triggered_vs_BOT2_ASHBY": c2_falsif_bot2,
                "triggered_vs_RAND2_CTRL": c2_falsif_rand2,
                "BOT2_diff_and_p": [round(diff_bot2, 4), p_bot2],
                "RAND2_diff_and_p": [round(diff_rand2, 4), p_rand2],
                "falsification_triggered_under_both_requirement": c2_falsif_both,
            },
            "FAIL" if c2_falsif_both else "PASS",
            category="falsification_criterion",
            note=(
                "TRIGGERED ON RAND2_CTRL (+0.3190b < 0.50b, violating applies_to_both_random2_and_bottom2_controls=true), "
                "while NOT triggered on BOT2_ASHBY (+0.9527b >= 0.50b, p=0.0006) and statistically significant "
                "against RAND2_CTRL (p=0.0037)."
            ),
        )
    )

    # C3 Selectivity (ABL_TOP2_ASHBY: delta_C_step > delta_C_mem)
    p_c3 = gc_pred["C3_double_dissociation_selectivity_Top2_hurts_step_more_than_mem"]
    sel_diff = float(gc_perm["selectivity_TOP2_delta_C_step_vs_delta_C_mem"]["mean_diff"])
    sel_p = float(gc_perm["selectivity_TOP2_delta_C_step_vs_delta_C_mem"]["p_greater"])
    sel_ratio = float(gc_sum["ABL_TOP2_ASHBY"]["aggregate_selectivity_ratio"])
    rand_asym = float(
        gc_sum["ABL_RAND2_CTRL"]["mean_delta_C_step"]
        - gc_sum["ABL_RAND2_CTRL"]["mean_delta_C_mem"]
    )
    c3_sel_ok = (
        sel_diff > 0.0
        and (
            sel_diff >= p_c3["selectivity_diff_min_bits"]
            or sel_ratio >= p_c3["or_selectivity_ratio_min"]
        )
        and _in_interval(sel_diff, p_c3["predicted_selectivity_diff_interval_bits"])
        and sel_p <= p_c3["paired_permutation_p_max"]
    )
    checks.append(
        _make_check(
            "G3_C3_selectivity_top2_step_gt_mem",
            "G3_C",
            "C3 one-way selectivity (ABL_TOP2_ASHBY): delta_C_step - delta_C_mem in [0.50, 2.50] (or ratio >= 1.50) with p <= 0.01",
            {
                "selectivity_diff_min_bits": p_c3["selectivity_diff_min_bits"],
                "or_selectivity_ratio_min": p_c3["or_selectivity_ratio_min"],
                "paired_permutation_p_max": p_c3["paired_permutation_p_max"],
            },
            {
                "ABL_TOP2_ASHBY_delta_C_step": gc_sum["ABL_TOP2_ASHBY"]["mean_delta_C_step"],
                "ABL_TOP2_ASHBY_delta_C_mem": gc_sum["ABL_TOP2_ASHBY"]["mean_delta_C_mem"],
                "selectivity_diff_bits": round(sel_diff, 4),
                "aggregate_selectivity_ratio": round(sel_ratio, 4),
                "median_per_net_ratio": gc_sum["ABL_TOP2_ASHBY"]["median_per_net_selectivity_ratio"],
                "p_greater": sel_p,
                "baseline_RAND2_asymmetry_dS_minus_dM": round(rand_asym, 4),
            },
            "PASS" if c3_sel_ok else "FAIL",
            note=(
                "Passes verbatim ABL_TOP2_ASHBY one-way selectivity (+0.6764b, 1.673x, p=0.0016). "
                "Critical caveat: even random 2-neuron ablations hurt C_step more than C_mem (+0.3574b), "
                "so TOP2_ASHBY's excess selectivity above RAND2 is +0.3190b."
            ),
        )
    )

    # C3 Crossover Interaction & True Double Dissociation Audit (ABL_TOP2_MEM!)
    cross_test = gc_perm["double_dissociation_interaction_(dS_top-dM_top)_vs_(dS_bot-dM_bot)"]
    cross_diff = float(cross_test["mean_diff"])
    cross_p = float(cross_test["p_greater"])
    top2_mem = gc_sum["ABL_TOP2_MEM"]
    top2_mem_dS_minus_dM = float(top2_mem["mean_delta_C_step"] - top2_mem["mean_delta_C_mem"])
    wins_mem_rev = sum(
        1 for n in nets if n["ABL_TOP2_MEM"]["delta_C_mem"] > n["ABL_TOP2_MEM"]["delta_C_step"]
    )
    overlaps = [len(set(n["top2_ashby_idx"]) & set(n["top2_mem_idx"])) for n in nets]
    sec_q = gc_sum["secondary_quantile_bin_ranking"]
    c3_cross_ok = (
        cross_diff >= p_c3["crossover_interaction_top2_vs_bot2_min_bits"]
        and cross_p <= p_c3["crossover_interaction_p_max"]
    )
    checks.append(
        _make_check(
            "G3_C3_crossover_interaction_and_double_dissociation",
            "G3_C",
            "C3 crossover interaction: (dS_top - dM_top) - (dS_bot - dM_bot) >= +0.50b with p <= 0.01 AND true double dissociation audit on ABL_TOP2_MEM",
            {
                "crossover_interaction_top2_vs_bot2_min_bits": p_c3[
                    "crossover_interaction_top2_vs_bot2_min_bits"
                ],
                "crossover_interaction_p_max": p_c3["crossover_interaction_p_max"],
            },
            {
                "crossover_TOP2_vs_BOT2_diff_bits": round(cross_diff, 4),
                "crossover_TOP2_vs_BOT2_p_greater": cross_p,
                "crossover_TOP2_vs_BOT2_p_two_sided": cross_test["p_two_sided"],
                "ABL_TOP2_MEM_delta_C_step": top2_mem["mean_delta_C_step"],
                "ABL_TOP2_MEM_delta_C_mem": top2_mem["mean_delta_C_mem"],
                "ABL_TOP2_MEM_dS_minus_dM": round(top2_mem_dS_minus_dM, 4),
                "ABL_TOP2_MEM_reverse_selective_nets_dM_gt_dS": f"{wins_mem_rev}/20 ({wins_mem_rev/20:.0%})",
                "ABL_TOP2_MEM_vs_RAND2_delta_C_mem_diff_and_p": [
                    round(gc_perm["delta_C_mem_TOP2_MEM_vs_RAND2"]["mean_diff"], 4),
                    gc_perm["delta_C_mem_TOP2_MEM_vs_RAND2"]["p_greater"],
                ],
                "neuron_score_corr_120_neurons": gc_sum["neuron_score_correlation_120_neurons"],
                "mean_index_overlap_TOP2_ASHBY_and_TOP2_MEM_out_of_2": round(
                    statistics.mean(overlaps), 2
                ),
                "secondary_quantile_bin_ranking": sec_q,
            },
            "PASS" if c3_cross_ok else "FAIL",
            note=(
                "STRICT FAIL & TRUE DOUBLE DISSOCIATION REFUTED: (1) Pre-registered crossover interaction "
                "TOP2 vs BOT2 missed BOTH thresholds (+0.4596b < 0.50b; p_greater=0.0264 >= 0.01, "
                "p_2s=0.0491). (2) Reverse ablation ABL_TOP2_MEM hurt C_step_cond (+1.800b — EVEN MORE than "
                "ABL_TOP2_ASHBY +1.681b!) far more than C_mem (+1.036b; only 2/20 nets had dM > dS), and "
                "failed to beat RAND2 on delta_C_mem (+0.031b, p=0.342). (3) Across all 120 neurons, s_j and "
                "m_j correlate positively (r=+0.501, rho=+0.550; mean Top-2 overlap = 1.00/2). (4) Quantile-bin "
                "ranking inverts the effect (top=1.272b < bot=1.754b). BPTT learns active-vs-inactive sparsity "
                "with shared active-subspace superposition, NOT clean orthogonal Z_ashby _|_ Z_mem subspaces."
            ),
        )
    )

    # C3 Falsification Trigger
    c3_verbatim_falsif = ((sel_diff < 0.50) and (sel_ratio < 1.50)) or (sel_p >= 0.01)
    checks.append(
        _make_check(
            "G3_C3_falsification_trigger",
            "G3_C",
            p_c3["falsification_trigger"],
            "NOT_FALSIFIED (one-way selectivity >= 0.50b or ratio >= 1.50 with p < 0.01; plus double dissociation)",
            {
                "verbatim_ABL_TOP2_ASHBY_trigger_fired": c3_verbatim_falsif,
                "ABL_TOP2_ASHBY_selectivity": [round(sel_diff, 4), round(sel_ratio, 4), sel_p],
                "crossover_and_reverse_double_dissociation_held": False,
            },
            "FAIL" if c3_verbatim_falsif else "PARTIAL",
            category="falsification_criterion",
            note=(
                "PARTIAL: Verbatim ABL_TOP2_ASHBY trigger did NOT fire (+0.676b, 1.67x, p=0.0016), "
                "rejecting pure Theorem G3.2(c) uniform dense superposition (0.000b spread / 0.000b selectivity). "
                "HOWEVER, crossover interaction failed (>=0.50b & p<0.01) and ABL_TOP2_MEM refuted true "
                "orthogonal double dissociation, placing BPTT squarely in an intermediate partial-superposition "
                "+ inactive-neuron pruning regime."
            ),
        )
    )

    obs_compact = {
        "dataset_path": str(NEURAL_RESULTS_PATH),
        "dataset_sha256": oracle_bus.sha256_file(NEURAL_RESULTS_PATH),
        "dead_rock_audit": {
            "ok": dr_neu["ok"],
            "checked_count": dr_neu["checked_count"],
            "max_leak_bits": dr_neu["max_leak_bits"],
        },
        "G3_B1_summary": {
            "INIT_P0_hit_1_5": b1_arms["INIT_P0"]["hit_rate_1_5"],
            "INIT_P1_hit_1_5": b1_arms["INIT_P1"]["hit_rate_1_5"],
            "INIT_P1_WD_hit_1_5": b1_arms["INIT_P1_WD"]["hit_rate_1_5"],
            "median_epochs_P0_P1_WD": [med_p0, med_p1, med_wd],
            "mean_epochs_P0_P1_WD": [
                b1_arms["INIT_P0"]["mean_epochs_to_hit_1_5"],
                mean_p1,
                mean_wd,
            ],
            "global_max_same_schedule_sum": global_max_sum,
            "INIT_P1_mem_collapse_frac": frac_p1_drop,
            "combined_mem_collapse_frac": frac_comb_drop,
        },
        "G3_B2_summary": {
            "primary_activation": "quadratic z^2 (MSE+L2)",
            "WD_0_final_test_acc": b2_arms["WD_0"]["mean_final_test_acc"],
            "WD_POS_final_test_acc": b2_arms["WD_POS"]["mean_final_test_acc"],
            "WD_POS_norm_contraction_ratio": round(obs_contraction, 4),
            "WD_POS_final_P2_score": b2_arms["WD_POS"]["mean_final_P2_fourier_equivariance_score"],
            "companion_relu_WD_POS_test_acc": b2_relu["WD_POS"]["mean_final_test_acc"],
            "companion_relu_norm_contraction_ratio": b2_relu["WD_POS"]["mean_norm_contraction_ratio"],
        },
        "G3_C_summary": {
            "mean_intact_sum": gc_sum["mean_intact_C_sum"],
            "mean_s_j_spread": round(mean_spread, 4),
            "TOP2_vs_BOT2_delta_C_step": [round(diff_bot2, 4), p_bot2, f"{wins_bot2}/20"],
            "TOP2_vs_RAND2_delta_C_step": [round(diff_rand2, 4), p_rand2, f"{wins_rand2}/20"],
            "TOP2_selectivity_dS_minus_dM": [round(sel_diff, 4), round(sel_ratio, 4), sel_p],
            "crossover_TOP2_vs_BOT2": [round(cross_diff, 4), cross_p],
            "ABL_TOP2_MEM_dS_and_dM": [
                top2_mem["mean_delta_C_step"],
                top2_mem["mean_delta_C_mem"],
            ],
            "true_double_dissociation_held": False,
        },
    }
    return checks, obs_compact


# ---------------------------------------------------------------------------
# Markdown Scorecard Renderer
# ---------------------------------------------------------------------------


def _fmt_status_badge(status: str) -> str:
    if status == "PASS":
        return "**PASS**"
    if status == "PARTIAL":
        return "**PARTIAL**"
    return "**FAIL**"


def render_markdown(scorecard: Dict[str, Any]) -> str:
    lines: List[str] = []
    integ = scorecard["integrity_and_epistemic_audit"]
    t_all = scorecard["overall_tally"]
    t_evo = scorecard["PRED_GATE3_EVO"]["tally"]
    t_neu = scorecard["PRED_GATE3_NEURAL"]["tally"]
    dr_evo = scorecard["dead_rock_audits"]["evo_memory_trap_results"]
    dr_neu = scorecard["dead_rock_audits"]["neural_gate3_results"]
    tc = integ["temporal_causality"]

    lines.append("# Project Cartography — Division V Blind Oracle Gate 3 Scorecard")
    lines.append("")
    lines.append(f"- **Scored (UTC)**: `{scorecard['scored_utc']}`")
    lines.append("- **Oracle Authority**: Division V (Blind Oracle & Cryptographic Data Bus)")
    lines.append("- **Policy**: Strict verbatim evaluation against pre-registered numerical intervals, thresholds, and falsification triggers — **ZERO goalpost moving**.")
    lines.append(
        f"- **Overall Gate 3 Tally**: **{t_all['pass']} PASS**, **{t_all['partial']} PARTIAL**, **{t_all['fail']} FAIL** out of **{t_all['total']}** itemized checks "
        f"(Strict Pass Rate = `{t_all['strict_pass_rate']*100:.2f}%`, Pass+Partial Rate = `{t_all['pass_or_partial_rate']*100:.2f}%`)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Cryptographic Commit, UTC Causality & Dead-Rock 0.00-Bit Audit")
    lines.append("")
    lines.append("| Audit Dimension | Target | Verified Result | Status |")
    lines.append("|---|---|---|---|")
    for pid in ("PRED_GATE3_EVO", "PRED_GATE3_NEURAL"):
        cv = integ["commit_verification"][pid]
        lines.append(
            f"| Pre-Reg Commit SHA-256 | `{pid}` | `{cv['prediction_sha256']}` (JSONL == Recomputed == Disk JSON == Summary; Theory SHA match = `{cv['theory_source_sha256_match']}`) | **VERIFIED** |"
        )
    lines.append(
        f"| UTC Causality (G3-A Evo) | `prereg < evo_results` | `{tc['PRED_GATE3_EVO_prereg_utc']}` < `{tc['evo_results_mtime_utc']}` (`+{tc['evo_delta_seconds_after_prereg']}s`) | **VERIFIED** |"
    )
    lines.append(
        f"| UTC Causality (G3-B/C Neural) | `prereg < neural_results` | `{tc['PRED_GATE3_NEURAL_prereg_utc']}` < `{tc['neural_results_mtime_utc']}` (`+{tc['neural_delta_seconds_after_prereg']}s`) | **VERIFIED** |"
    )
    lines.append(
        f"| Dead-Rock Audit (G3-A Evo) | `evo_memory_trap_results.json` | `ok={dr_evo['ok']}`, `checked_count={dr_evo['checked_count']}`, `max_leak_bits={dr_evo['max_leak_bits']}`, `non_finite=0` | **PASS** |"
    )
    lines.append(
        f"| Dead-Rock Audit (G3-B/C Neural) | `neural_gate3_results.json` | `ok={dr_neu['ok']}`, `checked_count={dr_neu['checked_count']}` (3 unique W=0), `max_leak_bits={dr_neu['max_leak_bits']}`, `non_finite=0` | **PASS** |"
    )
    if "evaluation_bus_commits" in scorecard:
        for pid in ("PRED_GATE3_EVO", "PRED_GATE3_NEURAL"):
            ec = scorecard["evaluation_bus_commits"][pid]
            lines.append(
                f"| Evaluation Bus Commit | `{pid}` -> `evaluations.jsonl` | `commit_verified={ec['commit_verified']}`, `score_sha256={ec['score_summary_sha256'][:16]}...` | **LOGGED** |"
            )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Summary Scoreboard by Track & Experiment Group")
    lines.append("")
    lines.append("| Track / Group | Total | PASS | PARTIAL | FAIL | Strict Pass % | Pass+Partial % |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **`PRED_GATE3_EVO` (Track A Total)** | {t_evo['total']} | {t_evo['pass']} | {t_evo['partial']} | {t_evo['fail']} | {t_evo['strict_pass_rate']*100:.1f}% | {t_evo['pass_or_partial_rate']*100:.1f}% |"
    )
    for g, gt in scorecard["PRED_GATE3_EVO"]["group_tallies"].items():
        lines.append(
            f"| &nbsp;&nbsp;↳ `{g}` | {gt['total']} | {gt['pass']} | {gt['partial']} | {gt['fail']} | {gt['strict_pass_rate']*100:.1f}% | {gt['pass_or_partial_rate']*100:.1f}% |"
        )
    lines.append(
        f"| **`PRED_GATE3_NEURAL` (Track B Total)** | {t_neu['total']} | {t_neu['pass']} | {t_neu['partial']} | {t_neu['fail']} | {t_neu['strict_pass_rate']*100:.1f}% | {t_neu['pass_or_partial_rate']*100:.1f}% |"
    )
    for g, gt in scorecard["PRED_GATE3_NEURAL"]["group_tallies"].items():
        lines.append(
            f"| &nbsp;&nbsp;↳ `{g}` | {gt['total']} | {gt['pass']} | {gt['partial']} | {gt['fail']} | {gt['strict_pass_rate']*100:.1f}% | {gt['pass_or_partial_rate']*100:.1f}% |"
        )
    lines.append(
        f"| **COMBINED GATE 3 TOTAL** | **{t_all['total']}** | **{t_all['pass']}** | **{t_all['partial']}** | **{t_all['fail']}** | **{t_all['strict_pass_rate']*100:.1f}%** | **{t_all['pass_or_partial_rate']*100:.1f}%** |"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Explicit Audit of Every Non-PASS (FAIL & PARTIAL) Criterion")
    lines.append("")
    lines.append("| Track | Check ID | Status | Exact Miss / Caveat |")
    lines.append("|---|---|---|---|")
    for tr_label, pid in (("G3-A EVO", "PRED_GATE3_EVO"), ("G3-B/C NEURAL", "PRED_GATE3_NEURAL")):
        for c in scorecard[pid]["checks"]:
            if c["status"] != "PASS":
                clean_note = c["note"].replace("|", "\\|")
                lines.append(
                    f"| `{tr_label}` | `{c['check_id']}` | {_fmt_status_badge(c['status'])} | {clean_note} |"
                )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Full Itemized Scorecard — Track A (`PRED_GATE3_EVO`: 4-Universe Directed Evolution)")
    lines.append("")
    lines.append("| Check ID | Group | Category | Criterion | Status | Notes |")
    lines.append("|---|---|---|---|---|---|")
    for c in scorecard["PRED_GATE3_EVO"]["checks"]:
        crit = c["criterion"].replace("|", "\\|")
        note = c["note"].replace("|", "\\|")
        lines.append(
            f"| `{c['check_id']}` | `{c['group']}` | `{c['category']}` | {crit} | {_fmt_status_badge(c['status'])} | {note} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Full Itemized Scorecard — Track B (`PRED_GATE3_NEURAL`: `G3_B1`, `G3_B2`, `G3_C`)")
    lines.append("")
    lines.append("| Check ID | Group | Category | Criterion | Status | Notes |")
    lines.append("|---|---|---|---|---|---|")
    for c in scorecard["PRED_GATE3_NEURAL"]["checks"]:
        crit = c["criterion"].replace("|", "\\|")
        note = c["note"].replace("|", "\\|")
        lines.append(
            f"| `{c['check_id']}` | `{c['group']}` | `{c['category']}` | {crit} | {_fmt_status_badge(c['status'])} | {note} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 6. Division V Epistemic Synthesis — What Held, What Broke, and Why")
    lines.append("")
    lines.append("1. **`G3-A` 4-Universe Directed Evolution (`18 PASS / 4 PARTIAL / 12 FAIL` of `34`) — MIXED WITH SHARP BOUNDARY CONDITIONS**:")
    lines.append("   - **Universal Memory Erasure (`H4`) — CLEAN SWEEP (`4/4` PASS)**: `91.8%` (ECA), `82.4%` (KBN), `83.3%` (TM), and `75.0%` (THRESHOLD_NET) of successful `P1 -> target` runs erased `>= 50%` of initial `C_mem` *strictly before* crossing `0.75b` (though literal `P0_TRIVIAL` phase passage is substrate-dependent: `0.0%` in THRESHOLD_NET, `6.2%` in ECA, `35.3%` in KBN, `55.6%` in TM).")
    lines.append("   - **Prospective Out-of-Distribution Generalization on Unseen `THRESHOLD_NET` (`H1`) — CONFIRMED**: `P0` beat `P1` decisively (`28.1%` vs `12.5%`, `+15.6%`, Fisher 1s `p = 0.0233`, steps `52.22` vs `57.11`, MWU 1s `p = 0.0097`), alongside `ECA` (`93.3%` vs `80.8%`, `p = 0.0032`).")
    lines.append("   - **FALSIFIED — Universal Natural-Shallow `P0 > P1` (`H1` trigger FIRED)**: Only `2/4` universes (`< 3/4`) had `P0 > P1` on 100%-natural random `P1`, and `P1` beat `P0` on both hit rate and steps in `2/4` (`KBN` `53.1% vs 48.4%`; `TM` `56.2% vs 48.4%`). Against canonical `3.000b` Identity latches, `P0 > Identity` rises to `3/4` (`ECA`, `KBN p=0.0015`, `THRESHOLD_NET p=0.0107`), proving KBN's trap is **depth-gated**, not uniform across shallow natural `P1`.")
    lines.append("   - **FALSIFIED — Continuous Within-`P1` Memory-Depth Slope (`H3` trigger FIRED, `0/4` PASS)**: Zero universes achieved Spearman `|rho| >= 0.10` (`all |rho| <= 0.068`, `all p >= 0.58`). The memory trap is a nonlinear extreme-latch threshold phenomenon, not a smooth linear slope inside shallow `P1`.")
    lines.append("   - **Fragile Causal Rescue (`H5`)**: Literally `3/4` universes (`ECA`, `TM`, `THRESHOLD_NET`) had raw `P1_RESET > P1`, avoiding the verbatim falsification trigger (`1/4` fail on `KBN` `-14.1%`), **but** only `1/4` (`ECA`, McNemar `p = 0.0145`) is statistically significant at `p < 0.05`, `THRESHOLD_NET` (`+3.1%`, `10/64 vs 8/64`, `p = 0.395`) misses its per-universe min gain (`+10%`), and `P1_RESET_ONLINE_MELT` collapses to `4.7%` (`3/64`).")
    lines.append("   - **Graph Distance (`H2`)**: Passes `>= 3/4` (`3/4` primary, `4/4` local 1-edit BFS), with metric splits exposed in `TM` (exact-pool `+0.078` vs local BFS `+1.625`) and `THRESHOLD_NET` (sparse-pool L1 `-0.219` vs local BFS `+1.200`, `p = 0.0217`).")
    lines.append("2. **`G3_B1` Neural Control Fine-Tuning Memory Trap (`9 PASS / 1 PARTIAL / 0 FAIL` of `10`) — DECISIVE CONFIRMATION**:")
    lines.append("   - Every substantive prediction passed at `p = 0.0001`: `INIT_P0` beat `INIT_P1` by `5.3x` median speed (`30 vs 160` ep) and `+2.025b` at ep40; `12/12` (`100%`) `INIT_P1` and `25/27` (`92.6%`) combined trajectories collapsed `C_mem >= 50%` before/at crossing `1.5b` under exact `<= 3.000b` simplex ceiling (`0` violations); `INIT_P1_WD` causally rescued both speed (`110 vs 160` med, `96 vs 158` mean, `p = 0.0001`) and hit rate (`100% vs 80%`) with lower transition `||W||` (`3.171 vs 5.496`) and faster deep `C_mem <= 0.5b` erasure (`98 vs 158` ep). Only 1 minor `PARTIAL`: `2/15` pretrained seeds started `< 2.50b` (strict-13 sensitivity yields identical medians `30 / 160 / 110`).")
    lines.append("3. **`G3_B2` Modular-Addition Grokking mod 17 (`8 PASS / 0 PARTIAL / 1 FAIL` of `9`) — STRONG CONFIRMATION WITH 1 QUANTITATIVE MISS & 1 SUBSTRATE CAVEAT**:")
    lines.append("   - Textbook `WD_0` memorization lock (`100%` train, `5.4%` test) vs `WD_POS` delayed grokking (`99.89%` test, `6/6` strict `tr95 < norm_peak < te85`, P2 Fourier `0.9794`, `+0.6553`, exact `p = 0.0156`).")
    lines.append("   - **Strict Quantitative Miss (`1 FAIL`)**: Primary `z^2` norm contraction ratio was `0.8782` (`-12.2%`, `0/6` seeds `<= 0.85`), missing the pre-registered `<= 0.85` bound by `+0.0282`.")
    lines.append("   - **Activation Geometry Caveat (`z^2` vs `ReLU`)**: Primary `G3_B2` used Gromov `phi(z) = z^2` (`MSE + L2`) because `ReLU + CE` sits below `alpha_c(17)` at 50% train; companion `ReLU + MSE + AdamW` (`N=3`) groks cleanly (`96.3%` test, `P2 = 0.9226`, final norm `0.466x` of `WD_0`) **without** an early norm peak-and-contraction overshoot (`norm_contraction_ratio = 1.000`, `0/3`).")
    lines.append("4. **`G3_C` Zero-Supervision Conditional Ashby Surgical Ablation (`3 PASS / 1 PARTIAL / 3 FAIL` of `7`) — PARTIAL SPARSITY CONFIRMED, TRUE DOUBLE DISSOCIATION REFUTED**:")
    lines.append("   - **What Held**: `20/20` RNNs reached `5.906b` intact dual-schedule performance with `1.201b` neuron spread; `ABL_TOP2_ASHBY` decisively beat `ABL_BOT2_ASHBY` (`+0.953b`, `p = 0.0006`, `80%` win rate), significantly beat `ABL_RAND2_CTRL` (`p = 0.0037`), and hurt `C_step_cond` more than `C_mem` (`+0.676b`, `1.67x`, `p = 0.0016`), rejecting pure Theorem G3.2(c) uniform dense superposition.")
    lines.append("   - **What Failed (3 strict FAIL + 1 PARTIAL)**: (a) `TOP2_ASHBY vs RAND2_CTRL` missed the pre-registered `>= +0.50b` effect size (`+0.319b`) and `>= 75%` win rate (`65%`), firing the `C2` falsification trigger under `applies_to_both_random2_and_bottom2_controls = true`; (b) `TOP2 vs BOT2` crossover interaction missed both `>= 0.50b` (`+0.460b`) and `p < 0.01` (`p_greater = 0.0264`); (c) **true double dissociation FAILED on reverse ablation `ABL_TOP2_MEM`**, which damaged `C_step_cond` (`+1.800b`, *more* than `ABL_TOP2_ASHBY`'s `+1.681b`) far more than `C_mem` (`+1.036b`; only `2/20` nets had `dM > dS`) and failed to beat `RAND2` on `delta_C_mem` (`+0.031b`, `p = 0.342`), driven by strong positive neuron correlation (`r(s_j, m_j) = +0.501`, `rho = +0.550`, `1.00/2` Top-2 overlap) and inverted under quantile binning (`1.272b < 1.754b`). Unregularized BPTT learns **active-vs-inactive neuron sparsity + partial shared-subspace superposition**, NOT clean orthogonal `Z_ashby ⊥ Z_mem` modules.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Division V Blind Oracle Gate 3 Scorer")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all audits and print summary without writing scorecard files or appending to evaluations.jsonl.",
    )
    args = parser.parse_args()

    preregs = _load_preregistrations()
    with open(PREREG_DISK_JSON, "r", encoding="utf-8") as fh:
        prereg_disk = json.load(fh)
    with open(EVO_RESULTS_PATH, "r", encoding="utf-8") as fh:
        evo_obs = json.load(fh)
    with open(NEURAL_RESULTS_PATH, "r", encoding="utf-8") as fh:
        neural_obs = json.load(fh)

    # 1. Verify cryptographic commits, UTC causality, and finiteness
    integrity = _verify_integrity_and_causality(preregs, prereg_disk, evo_obs, neural_obs)

    # 2. Automated Dead-Rock 0.00-bit audit on BOTH result datasets
    dr_evo = oracle_bus.audit_dead_rocks(EVO_RESULTS_PATH, tol=1e-9, raise_on_fail=True)
    dr_neu = oracle_bus.audit_dead_rocks(NEURAL_RESULTS_PATH, tol=1e-9, raise_on_fail=True)
    assert dr_evo["ok"] and dr_evo["max_leak_bits"] == 0.0, f"Evo dead-rock failed: {dr_evo}"
    assert dr_neu["ok"] and dr_neu["max_leak_bits"] == 0.0, f"Neural dead-rock failed: {dr_neu}"

    # 3. Score Track A (Evo) and Track B (Neural)
    evo_checks, evo_obs_compact = score_evo(
        preregs["PRED_GATE3_EVO"]["prediction_payload"], evo_obs, dr_evo
    )
    neu_checks, neu_obs_compact = score_neural(
        preregs["PRED_GATE3_NEURAL"]["prediction_payload"], neural_obs, dr_neu
    )

    evo_tally = _tally(evo_checks)
    neu_tally = _tally(neu_checks)
    overall_tally = _tally(evo_checks + neu_checks)
    evo_groups = _group_tallies(evo_checks)
    neu_groups = _group_tallies(neu_checks)

    scorecard: Dict[str, Any] = {
        "scored_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "division": "div5_blind_oracle",
        "gate": 3,
        "integrity_and_epistemic_audit": integrity,
        "dead_rock_audits": {
            "evo_memory_trap_results": dr_evo,
            "neural_gate3_results": dr_neu,
        },
        "overall_tally": overall_tally,
        "PRED_GATE3_EVO": {
            "pred_id": "PRED_GATE3_EVO",
            "prediction_sha256": preregs["PRED_GATE3_EVO"]["prediction_sha256"],
            "tally": evo_tally,
            "group_tallies": evo_groups,
            "checks": evo_checks,
        },
        "PRED_GATE3_NEURAL": {
            "pred_id": "PRED_GATE3_NEURAL",
            "prediction_sha256": preregs["PRED_GATE3_NEURAL"]["prediction_sha256"],
            "tally": neu_tally,
            "group_tallies": neu_groups,
            "checks": neu_checks,
        },
    }

    if args.dry_run:
        print("=== DRY RUN SUMMARY ===")
        print(
            "Dead-Rock Evo:",
            dr_evo["ok"],
            "checked=",
            dr_evo["checked_count"],
            "max_leak_bits=",
            dr_evo["max_leak_bits"],
        )
        print(
            "Dead-Rock Neural:",
            dr_neu["ok"],
            "checked=",
            dr_neu["checked_count"],
            "max_leak_bits=",
            dr_neu["max_leak_bits"],
        )
        print("UTC Causality:", json.dumps(integrity["temporal_causality"]))
        print("PRED_GATE3_EVO tally:", json.dumps(evo_tally))
        print("  groups:", json.dumps(evo_groups, indent=2))
        print("PRED_GATE3_NEURAL tally:", json.dumps(neu_tally))
        print("  groups:", json.dumps(neu_groups, indent=2))
        print("OVERALL tally:", json.dumps(overall_tally))
        print("\nNon-PASS items:")
        for tr, cs in (("EVO", evo_checks), ("NEURAL", neu_checks)):
            for c in cs:
                if c["status"] != "PASS":
                    print(f"  [{c['status']:7s}] {tr:6s} {c['check_id']}: {c['note'][:150]}")
        return 0

    # 4. Append commit-verified scoring records via oracle_bus.score_preregistration
    eval_evo = oracle_bus.score_preregistration(
        "PRED_GATE3_EVO",
        observed=evo_obs_compact,
        score_summary={
            "tally": evo_tally,
            "group_tallies": evo_groups,
            "non_pass_check_ids": [
                {"check_id": c["check_id"], "status": c["status"], "note": c["note"]}
                for c in evo_checks
                if c["status"] != "PASS"
            ],
            "checks": evo_checks,
        },
        expected_sha256=preregs["PRED_GATE3_EVO"]["prediction_sha256"],
        prediction_payload=prereg_disk["PRED_GATE3_EVO"],
        oracle_dir=ORACLE_DIR,
    )

    eval_neu = oracle_bus.score_preregistration(
        "PRED_GATE3_NEURAL",
        observed=neu_obs_compact,
        score_summary={
            "tally": neu_tally,
            "group_tallies": neu_groups,
            "non_pass_check_ids": [
                {"check_id": c["check_id"], "status": c["status"], "note": c["note"]}
                for c in neu_checks
                if c["status"] != "PASS"
            ],
            "checks": neu_checks,
        },
        expected_sha256=preregs["PRED_GATE3_NEURAL"]["prediction_sha256"],
        prediction_payload=prereg_disk["PRED_GATE3_NEURAL"],
        oracle_dir=ORACLE_DIR,
    )

    scorecard["evaluation_bus_commits"] = {
        "PRED_GATE3_EVO": {
            "commit_verified": eval_evo["commit_verified"],
            "verified_sha256": eval_evo["verified_sha256"],
            "observed_sha256": eval_evo["observed_sha256"],
            "score_summary_sha256": eval_evo["score_summary_sha256"],
            "timestamp": eval_evo["timestamp"],
        },
        "PRED_GATE3_NEURAL": {
            "commit_verified": eval_neu["commit_verified"],
            "verified_sha256": eval_neu["verified_sha256"],
            "observed_sha256": eval_neu["observed_sha256"],
            "score_summary_sha256": eval_neu["score_summary_sha256"],
            "timestamp": eval_neu["timestamp"],
        },
    }

    # 5. Save full machine-readable and human-readable scorecards
    oracle_bus._canonical_json(scorecard)  # enforce zero NaN/Inf in scorecard itself
    SCORECARD_JSON_PATH.write_text(
        json.dumps(scorecard, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    SCORECARD_MD_PATH.write_text(render_markdown(scorecard), encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "overall_tally": overall_tally,
                "PRED_GATE3_EVO": evo_tally,
                "PRED_GATE3_NEURAL": neu_tally,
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
