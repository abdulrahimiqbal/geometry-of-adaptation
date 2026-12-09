#!/usr/bin/env python3
"""
Project Cartography — Gate 4, Division I (Formal Ocean Cartography)
Workstream G4-2: Two Truly Alien Non-Lattice Formalisms
=======================================================

Tests the Ocean structural & evolutionary laws (LAW-1, LAW-3, and G3-A) on two
completely non-lattice, non-neural, non-Boolean-truth-table formal universes:

  Universe A — SK_COMBINATORS (Pure Symbolic Term Rewriting):
    - Pure Turing-complete {S, K, I} combinatory logic binary ASTs (5..9 leaves)
      under leftmost-outermost normal-order reduction:
          I x -> x,   K x y -> x,   S x y z -> (x z) (y z)
      bounded by R_max = 80 reduction steps and S_max = 128 AST leaves.
    - Pure-SKI normal-form 3-bit token encodings ENC[0..7] = (K ATOM[0..7]) with
      zero-hash deterministic structural readout (Y_out, Z_out) in {0..7}^2.
    - Exact 1-edit AST leaf substitution operator (S <-> K <-> I):
      360 diverse base combinators x 8 exact 1-edit mutations = 2,880 edges.
    - Dead-rock controls (K c_0, K c_7 -> exact 0.000b) and Identity positive
      control (I -> exact 3.000b C_mem, 0.000b C_step_cond, 0.000b C_equi).

  Universe B — MASS_ACTION_CRN (Continuous Mass-Action Chemical Reaction Networks):
    - N = 4 continuous chemical species [X0, X1, X2, X3] in [0, 10], adaptive
      clipped RK2 ODE integration with natural degradation (-k_deg * X_i) and
      mild self-crowding (-k_crowd * X_i^2) plus order-<=2 elementary mass-action
      reactions (synthesis, conversion, catalysis, autocatalysis, predation,
      bimolecular complex/annihilation, catalyzed decay, saturation/decay) with
      discrete rate constants k in {0.5, 1.0, 2.0}.
    - Observable Y = 8-bin fixed quantization of X0 on [0, 10]; internal sink
      Z = [X1, X2, X3] strictly gated by conditional Ashby MI I_adj(D; Z | Y_dist).
    - Dead-rock CRN (0 reactions -> exact 0.000b), passive-drain spoof check
      (uncoupled X0 decay -> exact 0.000b C_step_cond), Conserved-species control
      (dX0/dt = 0 -> exact 3.000b C_mem, 0.000b C_step_cond), and Homeostatic CRN.
    - Exact 1-edit chemical mutation (add 1 reaction, delete 1 reaction, or step
      1 rate constant by 1 discrete notch 0.5 <-> 1.0 <-> 2.0):
      320 diverse base CRNs x 8 exact 1-edit mutations = 2,560 edges.
    - Tests LAW-1 same-schedule simplex, LAW-3 cross-formalism lift correlations
      (5x5 off-diag 20 entries & {P1..P4} core 12 entries) vs Gate 1 (ECA, KBN,
      TM), Gate 2 (NEURAL), and SK_COMBINATORS, plus G3-A Local-Latch Memory Trap
      via (1+1)-EA (F = C_step_cond >= 0.75b, B = 50, 48 runs/arm) comparing
      100% natural unbiased P0 vs P1 locked CRNs and paired P1_RESET!

Zero external dependencies (Python 3.14 stdlib + repo info_metrics.py).
Fixed master seed: 20261205. Deterministic parallel execution via ProcessPoolExecutor.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Ensure workspace root is importable for info_metrics.py
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from info_metrics import (
    compressed_bits,
    debiased_mutual_information,
    kmeans,
    residual_information_bits,
    shannon_entropy,
)

# =============================================================================
# Global Constants & Paths
# =============================================================================

MASTER_SEED = 20261205
N_WORKERS = min(8, os.cpu_count() or 8)
PHASES = ["P0_TRIVIAL", "P1_FIXED_MEM", "P2_PERIODIC", "P3_COMPLEX", "P4_CHAOTIC"]

GATE1_RESULTS_PATH = REPO_ROOT / "cartography" / "gate1" / "gate1_results.json"
GATE2_RESULTS_PATH = REPO_ROOT / "cartography" / "gate2" / "neural_gate2_results.json"
OUT_JSON_PATH = THIS_DIR / "alien_formalisms_results.json"
OUT_MD_PATH = THIS_DIR / "alien_formalisms_summary.md"

LAW1_SIMPLEX_CEILING = 3.0824

# SK_COMBINATORS parameters
SK_N_BASE = 360
SK_N_EDITS = 8
SK_R_MAX = 80
SK_S_MAX = 128
SK_T_STEPS = 12

# MASS_ACTION_CRN parameters
CRN_N_BASE = 320
CRN_N_EDITS = 8
CRN_K_VALS = (0.5, 1.0, 2.0)
CRN_K_DEG = 0.30
CRN_K_CROWD = 0.05
CRN_X_MAX = 10.0
CRN_R_CAP = 14
CRN_FROZEN_ACT = 0.005

# G3-A Continuous Chemistry Memory Trap parameters
G3A_TARGET_BITS = 0.75
G3A_BUDGET = 50
G3A_RUNS_PER_ARM = 48
G3A_RESET_K = 3
G3A_P0_MEM_MAX = 0.05
G3A_P1_MEM_MIN = 0.50
G3A_STARTER_STEP_MAX = 0.05


# =============================================================================
# Pure-Python Statistical & Validation Helpers
# =============================================================================

def assert_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite_json(v, f"{path}[{i}]")


def content_seed(tag: str) -> int:
    return (zlib.crc32(tag.encode("ascii")) ^ MASTER_SEED) & 0x7FFFFFFF


def mean_val(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def median_val(xs: Sequence[float]) -> float:
    return float(statistics.median(xs)) if xs else 0.0


def std_val(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean_val(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    if dx * dy < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def _avg_ranks(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(vals[order[j + 1]] - vals[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    return pearson_r(_avg_ranks(xs), _avg_ranks(ys))


def spearman_perm_test(
    xs: Sequence[float],
    ys: Sequence[float],
    n_perm: int = 10000,
    seed: int = 101,
) -> Dict[str, float]:
    rho = spearman_rho(xs, ys)
    if len(xs) < 3 or len(set(xs)) <= 1 or len(set(ys)) <= 1:
        return {"rho": round(rho, 4), "p_two_sided": 1.0, "p_less": 1.0, "p_greater": 1.0}
    rx = _avg_ranks(xs)
    ry = list(_avg_ranks(ys))
    rng = random.Random(seed)
    ge_abs = le_obs = ge_obs = 0
    for _ in range(n_perm):
        rng.shuffle(ry)
        r = pearson_r(rx, ry)
        if abs(r) >= abs(rho) - 1e-12:
            ge_abs += 1
        if r <= rho + 1e-12:
            le_obs += 1
        if r >= rho - 1e-12:
            ge_obs += 1
    return {
        "rho": round(rho, 4),
        "p_two_sided": round((ge_abs + 1) / (n_perm + 1), 6),
        "p_less": round((le_obs + 1) / (n_perm + 1), 6),
        "p_greater": round((ge_obs + 1) / (n_perm + 1), 6),
    }


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> Dict[str, float]:
    n1 = a + b
    n2 = c + d
    k = a + c
    n = n1 + n2
    if n == 0 or n1 == 0 or n2 == 0:
        return {"p_greater": 1.0, "p_less": 1.0, "p_two_sided": 1.0, "odds_ratio_ha": 1.0}
    denom = math.comb(n, k)

    def prob(x: int) -> float:
        return (math.comb(n1, x) * math.comb(n2, k - x)) / denom

    lo = max(0, k - n2)
    hi = min(n1, k)
    p_obs = prob(a)
    p_greater = sum(prob(x) for x in range(a, hi + 1))
    p_less = sum(prob(x) for x in range(lo, a + 1))
    p_two = sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs + 1e-15)
    odds_ratio = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    return {
        "p_greater": round(min(1.0, p_greater), 6),
        "p_less": round(min(1.0, p_less), 6),
        "p_two_sided": round(min(1.0, p_two), 6),
        "odds_ratio_ha": round(odds_ratio, 4),
    }


def mcnemar_exact(b_10: int, c_01: int) -> Dict[str, Any]:
    n = b_10 + c_01
    if n == 0:
        return {"b_10": 0, "c_01": 0, "p_greater": 1.0, "p_two_sided": 1.0}
    denom = 2 ** n
    p_greater = sum(math.comb(n, k) for k in range(b_10, n + 1)) / denom
    m_min = min(b_10, c_01)
    p_two = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, m_min + 1)) / denom)
    return {
        "b_10": b_10,
        "c_01": c_01,
        "p_greater": round(min(1.0, p_greater), 6),
        "p_two_sided": round(min(1.0, p_two), 6),
    }


def bootstrap_ci(vals: Sequence[float], n_boot: int = 2000, seed: int = 7) -> Tuple[float, float]:
    if not vals:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4))


def two_sample_perm_and_mwu(
    xs: Sequence[float],
    ys: Sequence[float],
    n_perm: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    nx = len(xs)
    ny = len(ys)
    if nx == 0 or ny == 0:
        return {
            "diff_mean": 0.0,
            "p_diff_two_sided": 1.0,
            "p_diff_greater": 1.0,
            "p_diff_less": 1.0,
            "mwu_u": 0.0,
            "rank_biserial": 0.0,
            "p_mwu_two_sided": 1.0,
            "p_mwu_less": 1.0,
        }
    obs_diff = mean_val(xs) - mean_val(ys)
    pooled = list(xs) + list(ys)
    ranks = _avg_ranks(pooled)
    r_x = sum(ranks[:nx])
    u_x = r_x - nx * (nx + 1) / 2.0
    rb = (2.0 * u_x / (nx * ny)) - 1.0

    rng = random.Random(seed)
    ge_abs = ge_gt = le_lt = 0
    mwu_ge_abs = mwu_le = 0
    u_center = 0.5 * nx * ny
    obs_u_dev = abs(u_x - u_center)

    idxs = list(range(nx + ny))
    for _ in range(n_perm):
        rng.shuffle(idxs)
        s_x = sum(pooled[i] for i in idxs[:nx])
        s_y = sum(pooled[i] for i in idxs[nx:])
        d = (s_x / nx) - (s_y / ny)
        if abs(d) >= abs(obs_diff) - 1e-12:
            ge_abs += 1
        if d >= obs_diff - 1e-12:
            ge_gt += 1
        if d <= obs_diff + 1e-12:
            le_lt += 1
        ru = sum(ranks[i] for i in idxs[:nx]) - nx * (nx + 1) / 2.0
        if abs(ru - u_center) >= obs_u_dev - 1e-12:
            mwu_ge_abs += 1
        if ru <= u_x + 1e-12:
            mwu_le += 1

    return {
        "diff_mean": round(obs_diff, 4),
        "p_diff_two_sided": round((ge_abs + 1) / (n_perm + 1), 6),
        "p_diff_greater": round((ge_gt + 1) / (n_perm + 1), 6),
        "p_diff_less": round((le_lt + 1) / (n_perm + 1), 6),
        "mwu_u": round(u_x, 2),
        "rank_biserial": round(rb, 4),
        "p_mwu_two_sided": round((mwu_ge_abs + 1) / (n_perm + 1), 6),
        "p_mwu_less": round((mwu_le + 1) / (n_perm + 1), 6),
    }


def paired_sign_perm_test(
    xs: Sequence[float],
    ys: Sequence[float],
    n_perm: int = 5000,
    seed: int = 99,
) -> Dict[str, float]:
    diffs = [a - b for a, b in zip(xs, ys)]
    n = len(diffs)
    if n == 0:
        return {"mean_diff": 0.0, "p_two_sided": 1.0, "p_greater": 1.0, "p_less": 1.0}
    obs = mean_val(diffs)
    rng = random.Random(seed)
    ge_abs = ge_gt = le_lt = 0
    for _ in range(n_perm):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs) / n
        if abs(s) >= abs(obs) - 1e-12:
            ge_abs += 1
        if s >= obs - 1e-12:
            ge_gt += 1
        if s <= obs + 1e-12:
            le_lt += 1
    return {
        "mean_diff": round(obs, 4),
        "p_two_sided": round((ge_abs + 1) / (n_perm + 1), 6),
        "p_greater": round((ge_gt + 1) / (n_perm + 1), 6),
        "p_less": round((le_lt + 1) / (n_perm + 1), 6),
    }


def bit_sum_residual_bits(
    b_codes: Sequence[int],
    y_codes: Sequence[int],
    open_codes: Sequence[int],
) -> float:
    total = 0.0
    for bit in range(3):
        b_b = [(v >> bit) & 1 for v in b_codes]
        y_b = [(v >> bit) & 1 for v in y_codes]
        o_b = [(v >> bit) & 1 for v in open_codes]
        total += residual_information_bits(b_b, y_b, o_b, n_bins=2)
    return min(3.0, total)


def cmi_discrete_debiased(
    d_vals: Sequence[int],
    y_strata: Sequence[int],
    z_vals: Sequence[int],
    n_perm: int = 30,
    seed: int = 12345,
) -> float:
    """Exact stratified conditional Ashby MI I_adj(D; Z | Y_dist) for discrete Z."""
    n = len(d_vals)
    if n == 0 or len(set(z_vals)) <= 1:
        return 0.0
    strata: Dict[int, Tuple[List[int], List[int]]] = {}
    for d, y, z in zip(d_vals, y_strata, z_vals):
        strata.setdefault(y, ([], []))
        strata[y][0].append(d)
        strata[y][1].append(z)
    total = 0.0
    for idx, (_y, (ds_s, zs_s)) in enumerate(sorted(strata.items())):
        if len(ds_s) < 4 or len(set(ds_s)) <= 1 or len(set(zs_s)) <= 1:
            continue
        mi_y = debiased_mutual_information(ds_s, zs_s, n_perm=n_perm, seed=seed + 31 * idx + 7)
        total += (len(ds_s) / n) * mi_y
    return max(0.0, min(3.0, total))


def cmi_continuous_ashby(
    d_vals: Sequence[int],
    z_vecs: Sequence[Sequence[float]],
    y_strata: Sequence[int],
    n_perm: int = 25,
    seed: int = 12345,
) -> float:
    """
    Div VI Conditional Ashby Sink Gating for continuous Z:
      I_adj(D; Z | Y_dist) = sum_y P(Y_dist = y) * I_adj(D; k-means(Z) | Y_dist = y)
    Strictly 0.0 whenever Z is constant globally or within every Y stratum.
    100% unsupervised k-means (never sees D!).
    """
    n = len(d_vals)
    if n == 0 or not z_vecs or len(z_vecs[0]) == 0:
        return 0.0
    dz = len(z_vecs[0])
    global_span = max(
        max(v[j] for v in z_vecs) - min(v[j] for v in z_vecs) for j in range(dz)
    )
    if global_span < 1e-9:
        return 0.0
    strata: Dict[int, Tuple[List[int], List[List[float]]]] = {}
    for d, z, y in zip(d_vals, z_vecs, y_strata):
        strata.setdefault(y, ([], []))
        strata[y][0].append(d)
        strata[y][1].append(list(z))
    total = 0.0
    for idx, (_y, (ds_s, zs_s)) in enumerate(sorted(strata.items())):
        if len(ds_s) < 6 or len(set(ds_s)) <= 1:
            continue
        span = max(
            max(v[j] for v in zs_s) - min(v[j] for v in zs_s) for j in range(dz)
        )
        if span < 1e-9:
            continue
        k_eff = min(8, max(2, len(ds_s) // 3))
        lbls, _, _ = kmeans(zs_s, k=k_eff, n_init=3, max_iter=20, seed=seed + 37 * idx)
        if len(set(lbls)) <= 1:
            continue
        mi_y = debiased_mutual_information(ds_s, lbls, n_perm=n_perm, seed=seed + 101 * idx + 7)
        total += (len(ds_s) / n) * mi_y
    return max(0.0, min(3.0, total))


# =============================================================================
# Transition Graph, Marginal-Preserving Null, & Cross-Formalism Lift Statistics
# =============================================================================

def classify_phase_v5(
    activity: float,
    h_ic: float,
    d2: float,
    q60: float,
    q85: float,
    frozen_act: float = 0.01,
) -> int:
    if activity < frozen_act:
        return 0 if h_ic < 0.05 else 1
    if d2 < q60:
        return 2
    if d2 < q85:
        return 3
    return 4


def classify_phase_fixed(
    activity: float,
    h_ic: float,
    d2: float,
    d4: float,
    frozen_act: float = 0.01,
) -> int:
    if activity < frozen_act:
        return 0 if h_ic < 0.05 else 1
    if d2 >= 0.55 or d4 >= 0.72:
        return 4
    if d2 < 0.35 and d4 < 0.55:
        return 2
    return 3


def build_transition_graph(
    base_phases: Sequence[int],
    nbr_phases_list: Sequence[Sequence[int]],
    null_draws: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    counts = [[0] * 5 for _ in range(5)]
    base_counts = [0] * 5
    target_counts = [0] * 5
    n_edges = 0
    for a, nbrs in zip(base_phases, nbr_phases_list):
        base_counts[a] += 1
        for b in nbrs:
            counts[a][b] += 1
            target_counts[b] += 1
            n_edges += 1
    n_base = len(base_phases)
    pi_base = [c / max(1, n_base) for c in base_counts]
    pi_target = [c / max(1, n_edges) for c in target_counts]

    def _compute_L(cnts: List[List[int]], pi_t: List[float]) -> Tuple[List[List[float]], List[List[float]]]:
        T_m = []
        for a in range(5):
            rs = sum(cnts[a])
            T_m.append([cnts[a][b] / rs if rs > 0 else 0.0 for b in range(5)])
        L_m = [
            [math.log2((T_m[a][b] + 0.01) / (pi_t[b] + 0.01)) for b in range(5)]
            for a in range(5)
        ]
        return T_m, L_m

    T_mat, L_mat = _compute_L(counts, pi_target)
    diag_lifts = [L_mat[i][i] for i in range(5)]
    off_diag_lifts = [L_mat[a][b] for a in range(5) for b in range(5) if a != b]
    obs_diag = mean_val(diag_lifts)
    obs_p34 = 0.5 * (L_mat[3][4] + L_mat[4][3])
    obs_p1c = 0.25 * (L_mat[1][3] + L_mat[3][1] + L_mat[1][4] + L_mat[4][1])

    # Exact size-matched marginal-preserving edge-permutation null model:
    # Preserve exact row sums (outgoing edges per phase) & exact column sums (target counts)!
    rng = random.Random(seed)
    row_lens = [sum(counts[a]) for a in range(5)]
    flat_targets = []
    for b in range(5):
        flat_targets.extend([b] * target_counts[b])
    null_diags: List[float] = []
    null_p34s: List[float] = []
    null_p1cs: List[float] = []
    ge_diag = ge_p34 = le_p1c = 0
    for _ in range(null_draws):
        rng.shuffle(flat_targets)
        nc = [[0] * 5 for _ in range(5)]
        pos = 0
        for a in range(5):
            rl = row_lens[a]
            for j in range(pos, pos + rl):
                nc[a][flat_targets[j]] += 1
            pos += rl
        _, nL = _compute_L(nc, pi_target)
        nd = mean_val([nL[i][i] for i in range(5)])
        np34 = 0.5 * (nL[3][4] + nL[4][3])
        np1c = 0.25 * (nL[1][3] + nL[3][1] + nL[1][4] + nL[4][1])
        null_diags.append(nd)
        null_p34s.append(np34)
        null_p1cs.append(np1c)
        if nd >= obs_diag - 1e-12:
            ge_diag += 1
        if np34 >= obs_p34 - 1e-12:
            ge_p34 += 1
        if np1c <= obs_p1c + 1e-12:
            le_p1c += 1

    return {
        "n_base": n_base,
        "n_edges": n_edges,
        "phase_counts_base": {PHASES[i]: base_counts[i] for i in range(5)},
        "phase_counts_targets": {PHASES[i]: target_counts[i] for i in range(5)},
        "pi_base": [round(x, 6) for x in pi_base],
        "pi_target": [round(x, 6) for x in pi_target],
        "counts": counts,
        "T_matrix": [[round(x, 6) for x in row] for row in T_mat],
        "L_matrix": [[round(x, 6) for x in row] for row in L_mat],
        "diag_lifts": [round(x, 6) for x in diag_lifts],
        "off_diag_lifts": [round(x, 6) for x in off_diag_lifts],
        "mean_diag_lift": round(obs_diag, 6),
        "mean_off_diag_lift": round(mean_val(off_diag_lifts), 6),
        "mean_self_loop_prob": round(mean_val([T_mat[i][i] for i in range(5)]), 6),
        "two_feature_bifurcation": {
            "L_P3_to_P4": round(L_mat[3][4], 4),
            "L_P4_to_P3": round(L_mat[4][3], 4),
            "P3_P4_mean_lift": round(obs_p34, 4),
            "P3_P4_both_positive": bool(L_mat[3][4] > 0.0 and L_mat[4][3] > 0.0),
            "L_P1_to_P3": round(L_mat[1][3], 4),
            "L_P3_to_P1": round(L_mat[3][1], 4),
            "L_P1_to_P4": round(L_mat[1][4], 4),
            "L_P4_to_P1": round(L_mat[4][1], 4),
            "P1_chasm_mean_lift": round(obs_p1c, 4),
            "P1_chasm_all_negative": bool(
                L_mat[1][3] < 0.0
                and L_mat[3][1] < 0.0
                and L_mat[1][4] < 0.0
                and L_mat[4][1] < 0.0
            ),
        },
        "marginal_preserving_null": {
            "n_draws": null_draws,
            "null_mean_diag_lift": round(mean_val(null_diags), 4),
            "p_diag_lift_gt_null": round((ge_diag + 1) / (null_draws + 1), 6),
            "null_mean_P3_P4_lift": round(mean_val(null_p34s), 4),
            "p_P3_P4_gt_null": round((ge_p34 + 1) / (null_draws + 1), 6),
            "null_mean_P1_chasm_lift": round(mean_val(null_p1cs), 4),
            "p_P1_chasm_lt_null": round((le_p1c + 1) / (null_draws + 1), 6),
        },
    }


def _clipped_gauss_walk_lift(sigma: float, n_states: int = 5) -> List[List[float]]:
    def cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    T = []
    for a in range(n_states):
        row = []
        for b in range(n_states):
            lo = -1e9 if b == 0 else (b - 0.5 - a) / sigma
            hi = 1e9 if b == n_states - 1 else (b + 0.5 - a) / sigma
            p = (1.0 if hi > 1e8 else cdf(hi)) - (0.0 if lo < -1e8 else cdf(lo))
            row.append(max(0.0, p))
        s = sum(row)
        T.append([p / s for p in row])
    pi = [sum(T[a][b] for a in range(n_states)) / float(n_states) for b in range(n_states)]
    return [
        [math.log2((T[a][b] + 0.01) / (pi[b] + 0.01)) for b in range(n_states)]
        for a in range(n_states)
    ]


def _analyze_submatrix_corr(
    L_a: Sequence[Sequence[float]],
    L_b: Sequence[Sequence[float]],
    indices: Sequence[int],
    n_perm: int,
    seed: int,
) -> Dict[str, Any]:
    k = len(indices)
    off_a = [L_a[i][j] for i in indices for j in indices if i != j]
    off_b = [L_b[i][j] for i in indices for j in indices if i != j]
    r_off = pearson_r(off_a, off_b)
    rho_off = spearman_rho(off_a, off_b)

    rng = random.Random(seed)
    b_shuf = list(off_b)
    ge_r = ge_abs_r = ge_rho = 0
    for _ in range(n_perm):
        rng.shuffle(b_shuf)
        rp = pearson_r(off_a, b_shuf)
        rhp = spearman_rho(off_a, b_shuf)
        if rp >= r_off - 1e-12:
            ge_r += 1
        if abs(rp) >= abs(r_off) - 1e-12:
            ge_abs_r += 1
        if rhp >= rho_off - 1e-12:
            ge_rho += 1

    # Exact k! Mantel test (simultaneous row+col relabelings of `indices`)
    m_total = math.factorial(k)
    m_ge_r = m_ge_rho = 0
    for perm in itertools.permutations(indices):
        p_off = [L_b[perm[ii]][perm[jj]] for ii in range(k) for jj in range(k) if ii != jj]
        if pearson_r(off_a, p_off) >= r_off - 1e-12:
            m_ge_r += 1
        if spearman_rho(off_a, p_off) >= rho_off - 1e-12:
            m_ge_rho += 1

    # Beyond-1D clipped Gaussian walk partial correlation
    best_s = 1.0
    best_r2 = -1.0
    best_w_off: List[float] = []
    for step in range(10, 201):
        sig = step * 0.02
        Lw = _clipped_gauss_walk_lift(sig, n_states=5)
        w_off = [Lw[i][j] for i in indices for j in indices if i != j]
        r_aw = pearson_r(off_a, w_off)
        r_bw = pearson_r(off_b, w_off)
        if r_aw * r_aw + r_bw * r_bw > best_r2:
            best_r2 = r_aw * r_aw + r_bw * r_bw
            best_s = sig
            best_w_off = w_off

    r_aw = pearson_r(off_a, best_w_off)
    r_bw = pearson_r(off_b, best_w_off)
    denom = math.sqrt(max(1e-12, (1.0 - r_aw * r_aw) * (1.0 - r_bw * r_bw)))
    partial_r = max(-1.0, min(1.0, (r_off - r_aw * r_bw) / denom))

    def _resid(v: Sequence[float], w: Sequence[float]) -> List[float]:
        mv = mean_val(v)
        mw = mean_val(w)
        vw = sum((wi - mw) ** 2 for wi in w)
        beta = sum((vi - mv) * (wi - mw) for vi, wi in zip(v, w)) / max(1e-12, vw)
        return [(vi - mv) - beta * (wi - mw) for vi, wi in zip(v, w)]

    res_a = _resid(off_a, best_w_off)
    res_b = _resid(off_b, best_w_off)
    res_b_shuf = list(res_b)
    p_ge_partial = 0
    for _ in range(n_perm):
        rng.shuffle(res_b_shuf)
        if pearson_r(res_a, res_b_shuf) >= partial_r - 1e-12:
            p_ge_partial += 1

    return {
        "n_entries": len(off_a),
        "pearson_r": round(r_off, 4),
        "spearman_rho": round(rho_off, 4),
        "p_perm_pearson_greater": round((ge_r + 1) / (n_perm + 1), 6),
        "p_perm_pearson_twosided": round((ge_abs_r + 1) / (n_perm + 1), 6),
        "p_perm_spearman_greater": round((ge_rho + 1) / (n_perm + 1), 6),
        "mantel_n_perms": m_total,
        "p_mantel_r": round(m_ge_r / m_total, 6),
        "p_mantel_rho": round(m_ge_rho / m_total, 6),
        "beyond_1d_walk": {
            "best_fit_sigma": round(best_s, 3),
            "r_a_vs_walk": round(r_aw, 4),
            "r_b_vs_walk": round(r_bw, 4),
            "partial_r": round(partial_r, 4),
            "p_perm_partial_greater": round((p_ge_partial + 1) / (n_perm + 1), 6),
        },
    }


def compare_lift_matrices(
    L_a: Sequence[Sequence[float]],
    L_b: Sequence[Sequence[float]],
    n_perm: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    full_a = [L_a[i][j] for i in range(5) for j in range(5)]
    full_b = [L_b[i][j] for i in range(5) for j in range(5)]
    r_full = pearson_r(full_a, full_b)
    rho_full = spearman_rho(full_a, full_b)
    m_full = sum(
        1
        for perm in itertools.permutations(range(5))
        if pearson_r(full_a, [L_b[perm[i]][perm[j]] for i in range(5) for j in range(5)])
        >= r_full - 1e-12
    )
    return {
        "off_diag_20": _analyze_submatrix_corr(L_a, L_b, [0, 1, 2, 3, 4], n_perm=n_perm, seed=seed),
        "core_P1_P4_12": _analyze_submatrix_corr(L_a, L_b, [1, 2, 3, 4], n_perm=n_perm, seed=seed + 777),
        "full_5x5_25": {
            "pearson_r": round(r_full, 4),
            "spearman_rho": round(rho_full, 4),
            "p_mantel_120_r": round(m_full / 120.0, 6),
        },
    }


# =============================================================================
# UNIVERSE A: SK_COMBINATORS (Pure Symbolic Term Rewriting)
# =============================================================================

# Canonical 8 S-headed pure-SKI normal-form atoms (100% disjoint from ENC[v] = ("K", ATOM[v])!):
SK_ATOMS: Tuple[Any, ...] = (
    ("S", "I"),
    ("S", "K"),
    ("S", "S"),
    (("S", "I"), "I"),
    (("S", "I"), "K"),
    (("S", "K"), "I"),
    (("S", "K"), "K"),
    (("S", "S"), "I"),
)
SK_ENC: Tuple[Any, ...] = tuple(("K", a) for a in SK_ATOMS)
SK_ATOM_TO_IDX: Dict[Any, int] = {a: i for i, a in enumerate(SK_ATOMS)}
SK_ENC_TO_IDX: Dict[Any, int] = {e: i for i, e in enumerate(SK_ENC)}
assert set(SK_ATOMS).isdisjoint(set(SK_ENC)) and len(SK_ATOM_TO_IDX) == 8 and len(SK_ENC_TO_IDX) == 8


def sk_ast_size(t: Any) -> int:
    if isinstance(t, str):
        return 1
    return sk_ast_size(t[0]) + sk_ast_size(t[1])


def sk_ast_to_str(t: Any) -> str:
    if isinstance(t, str):
        return t
    return f"({sk_ast_to_str(t[0])} {sk_ast_to_str(t[1])})"


def sk_step_normal_order(t: Any) -> Tuple[Any, bool]:
    """Single leftmost-outermost normal-order SKI reduction step."""
    spine: List[Any] = []
    cur = t
    while isinstance(cur, tuple):
        spine.append(cur[1])
        cur = cur[0]
    n = len(spine)
    if cur == "I" and n >= 1:
        res = spine[-1]
        for i in range(n - 2, -1, -1):
            res = (res, spine[i])
        return res, True
    if cur == "K" and n >= 2:
        res = spine[-1]
        for i in range(n - 3, -1, -1):
            res = (res, spine[i])
        return res, True
    if cur == "S" and n >= 3:
        x, y, z = spine[-1], spine[-2], spine[-3]
        res = ((x, z), (y, z))
        for i in range(n - 4, -1, -1):
            res = (res, spine[i])
        return res, True
    for idx in range(n - 1, -1, -1):
        new_arg, ok = sk_step_normal_order(spine[idx])
        if ok:
            res = cur
            for j in range(n - 1, -1, -1):
                res = (res, new_arg if j == idx else spine[j])
            return res, True
    return t, False


def sk_reduce(t: Any, r_max: int = SK_R_MAX, s_max: int = SK_S_MAX) -> Tuple[Any, int, bool]:
    steps = 0
    capped = False
    for _ in range(r_max):
        nt, ok = sk_step_normal_order(t)
        if not ok:
            break
        if sk_ast_size(nt) > s_max:
            capped = True
            steps += 1
            break
        t = nt
        steps += 1
    return t, steps, capped


def _sk_leaf_counts_and_depth(t: Any) -> Tuple[int, int, int, int]:
    if isinstance(t, str):
        if t == "S":
            return (1, 0, 0, 0)
        if t == "K":
            return (0, 1, 0, 0)
        return (0, 0, 1, 0)
    s0, k0, i0, d0 = _sk_leaf_counts_and_depth(t[0])
    s1, k1, i1, d1 = _sk_leaf_counts_and_depth(t[1])
    return (s0 + s1, k0 + k1, i0 + i1, 1 + (d0 if d0 >= d1 else d1))


def sk_readout_yz(nf: Any, steps: int, capped: bool) -> Tuple[int, int]:
    """
    Deterministic pure-structural readout (ZERO cryptographic hashing!):
      - Exact inverse on canonical atoms/encodings (ATOM[v] -> (v, 0), ENC[v] -> (v, 0)).
      - On general reduced ASTs:
          Y_out = 3-bit structural parity of (n_S, n_K, n_I + ast_depth)
          Z_out = 3-bit internal right-subtree structural state + reduction-step bucket
    """
    if nf in SK_ATOM_TO_IDX:
        return SK_ATOM_TO_IDX[nf], 0
    if nf in SK_ENC_TO_IDX:
        return SK_ENC_TO_IDX[nf], 0
    ns, nk, ni, d = _sk_leaf_counts_and_depth(nf)
    y = (ns & 1) | ((nk & 1) << 1) | (((ni + d) & 1) << 2)
    if isinstance(nf, tuple):
        rns, rnk, rni, _ = _sk_leaf_counts_and_depth(nf[1])
    else:
        rns, rnk, rni = ns, nk, ni
    z = (
        ((rns + rnk) & 1)
        | (((rni + (1 if capped else 0)) & 1) << 1)
        | (((steps // 4) & 1) << 2)
    )
    return y, z


def sk_build_table(P: Any) -> List[Tuple[int, int, int, int]]:
    """
    Precompute exact 64-entry transition table for combinator P over all (y, z) in {0..7}^2:
      table[(y << 3) | z] = (ny, nz, ast_size(nf), steps)
    """
    table: List[Tuple[int, int, int, int]] = [None] * 64  # type: ignore[list-item]
    for y in range(8):
        ey = SK_ENC[y]
        p_ey = (P, ey)
        for z in range(8):
            nf, steps, cap = sk_reduce((p_ey, SK_ENC[z]))
            ny, nz = sk_readout_yz(nf, steps, cap)
            table[(y << 3) | z] = (ny, nz, sk_ast_size(nf), steps)
    return table


def _sk_lz_bounds() -> Tuple[float, float]:
    n_chars = 8 * SK_T_STEPS * 3
    c0 = compressed_bits("0" * n_chars)
    rng = random.Random(MASTER_SEED + 101)
    cr = compressed_bits("".join(str(rng.randrange(8)) for _ in range(n_chars)))
    return c0, cr


SK_LZ_C0, SK_LZ_CR = _sk_lz_bounds()


def sk_eval_dynamics(P: Any, table: Optional[List[Tuple[int, int, int, int]]] = None) -> Dict[str, Any]:
    """
    Exact dynamical characterization over ALL 64 (y0, z0) initial pairs for T = 12 steps:
      - activity   : step-to-step (y, z) change fraction over late steps t = 6..11
      - h_ic       : Shannon entropy of final state (y_T, z_T) across all 64 ICs
      - D2_derrida : exact mean trajectory sensitivity (t = 4..12) across all 6 single-bit
                     flips of (y0, z0), combining 3-bit output Hamming distance & AST-size divergence
      - D4_lz_ratio: normalized zlib compression ratio of step-by-step symbolic trace
    """
    if table is None:
        table = sk_build_table(P)

    # Pre-rollout all 64 trajectories
    y_hists: List[List[int]] = []
    z_hists: List[List[int]] = []
    sz_hists: List[List[int]] = []
    finals: List[int] = []
    flips = 0
    tot_late = 0
    trace_parts: List[str] = []

    for s0 in range(64):
        y = s0 >> 3
        z = s0 & 7
        yh = [y]
        zh = [z]
        szh = [2]
        for t in range(SK_T_STEPS):
            ny, nz, sz, st = table[(y << 3) | z]
            if t >= 6:
                if ny != y or nz != z:
                    flips += 1
                tot_late += 1
            y, z = ny, nz
            yh.append(y)
            zh.append(z)
            szh.append(sz)
            if (s0 & 7) == (s0 >> 3):  # 8 balanced diagonal ICs for trace compression
                trace_parts.append(f"{y}{z}{min(7, st // 10)}")
        y_hists.append(yh)
        z_hists.append(zh)
        sz_hists.append(szh)
        finals.append((y << 3) | z)

    activity = flips / tot_late
    h_ic = shannon_entropy(finals)

    # Exact Derrida sensitivity across all 64 states x 6 single-bit flips of (y0, z0)
    d2_sum = 0.0
    d2_cnt = 0
    for s0 in range(64):
        yh = y_hists[s0]
        szh = sz_hists[s0]
        for bit in range(6):
            sp = s0 ^ (1 << bit)
            yhp = y_hists[sp]
            szhp = sz_hists[sp]
            acc = 0.0
            for t in range(4, SK_T_STEPS + 1):
                hd = (yh[t] ^ yhp[t]).bit_count() / 3.0
                sd = abs(szh[t] - szhp[t]) / max(1.0, max(szh[t], szhp[t]))
                val = 1.4 * hd + 0.3 * sd
                acc += 1.0 if val > 1.0 else val
            d2_sum += acc / (SK_T_STEPS - 3)
            d2_cnt += 1
    d2 = d2_sum / d2_cnt

    cb = compressed_bits("".join(trace_parts))
    d4 = max(0.0, min(1.0, (cb - SK_LZ_C0) / max(1e-9, SK_LZ_CR - SK_LZ_C0)))

    return {
        "activity": round(activity, 6),
        "h_ic": round(h_ic, 6),
        "D2_derrida": round(d2, 6),
        "D4_lz_ratio": round(d4, 6),
    }


def sk_eval_probes(
    P: Any,
    table: Optional[List[Tuple[int, int, int, int]]] = None,
    seed: int = 777,
) -> Dict[str, float]:
    """
    Balanced uniform 8 x 8 = 64-trial active competency probes on SK_COMBINATORS:
      - C_mem       : 1-shot transient kick memory (y0 = u, z0 = b, T=12 autonomous)
      - C_step_cond : sustained disturbance at t in {0, 4, 8} via y <- y ^ d,
                      strictly gated by conditional Ashby MI I_adj(D; Z | Y_dist)
      - C_mem_same  : same sustained-disturbance schedule memory I_adj(D; Y_dist) (LAW-1)
      - C_equi      : equifinality (fixed setpoint context z = b, varied x0 = y0 in 0..7)
    """
    if table is None:
        table = sk_build_table(P)

    # 1. C_mem (transient kick at t=0, balanced 8 bgs x 8 kicks = 64 trials)
    ks: List[int] = []
    yk_out: List[int] = []
    for b in range(8):
        for u in range(8):
            y, z = u, b
            for _ in range(SK_T_STEPS):
                y, z, _, _ = table[(y << 3) | z]
            ks.append(u)
            yk_out.append(y)
    c_mem = debiased_mutual_information(ks, yk_out, n_perm=30, seed=seed + 11)

    # 2. C_step_cond & C_mem_same (sustained disturbance at t in {0, 4, 8}, 64 trials)
    # 8 balanced initial (y_bg, z_bg) pairs covering all 8 y and all 8 z levels once each
    b_y_base: List[int] = []
    for b in range(8):
        y, z = b, (b * 3 + 1) & 7
        for _ in range(SK_T_STEPS):
            y, z, _, _ = table[(y << 3) | z]
        b_y_base.append(y)

    ds: List[int] = []
    y_base_l: List[int] = []
    y_dist_l: List[int] = []
    y_open_l: List[int] = []
    z_dist_l: List[int] = []
    for b in range(8):
        z_bg = (b * 3 + 1) & 7
        yb = b_y_base[b]
        for d in range(8):
            y, z = b, z_bg
            for t in range(SK_T_STEPS):
                if t in (0, 4, 8):
                    y = y ^ d
                y, z, _, _ = table[(y << 3) | z]
            ds.append(d)
            y_base_l.append(yb)
            y_dist_l.append(y)
            y_open_l.append(yb ^ d)
            z_dist_l.append(z)

    c_mem_same = debiased_mutual_information(ds, y_dist_l, n_perm=30, seed=seed + 23)
    c_step_rej = bit_sum_residual_bits(y_base_l, y_dist_l, y_open_l)
    idz = cmi_discrete_debiased(ds, y_dist_l, z_dist_l, n_perm=30, seed=seed + 37)
    c_step_cond = min(c_step_rej, idz)

    # 3. C_equi (fixed setpoint b in z channel, varied x0 in y channel, 64 trials)
    eq_b: List[int] = []
    eq_x0: List[int] = []
    eq_y: List[int] = []
    for b in range(8):
        for x0 in range(8):
            y = x0
            for _ in range(SK_T_STEPS):
                y, _, _, _ = table[(y << 3) | b]
            eq_b.append(b)
            eq_x0.append(x0)
            eq_y.append(y)
    if len(set(eq_y)) <= 1:
        c_equi = 0.0
    else:
        mi_by = debiased_mutual_information(eq_b, eq_y, n_perm=30, seed=seed + 53)
        # Mode target per b
        targ_b = [Counter(eq_y[b * 8 : (b + 1) * 8]).most_common(1)[0][0] for b in range(8)]
        targ_l = [targ_b[b] for b in eq_b]
        rej_eq = bit_sum_residual_bits(targ_l, eq_y, eq_x0)
        c_equi = min(mi_by, rej_eq)

    return {
        "C_mem": round(c_mem, 6),
        "C_mem_same": round(c_mem_same, 6),
        "C_step_rej": round(c_step_rej, 6),
        "I_D_Z_given_Ydist": round(idz, 6),
        "C_step_cond": round(c_step_cond, 6),
        "C_equi": round(c_equi, 6),
        "C_sum_same": round(c_mem_same + c_step_cond, 6),
    }


def _sk_rand_ast(n_leaves: int, rng: random.Random) -> Any:
    if n_leaves == 1:
        return rng.choice(("S", "K", "I"))
    k = rng.randrange(1, n_leaves)
    return (_sk_rand_ast(k, rng), _sk_rand_ast(n_leaves - k, rng))


def _sk_list_leaf_paths(t: Any, prefix: Tuple[int, ...] = ()) -> List[Tuple[Tuple[int, ...], str]]:
    if isinstance(t, str):
        return [(prefix, t)]
    return _sk_list_leaf_paths(t[0], prefix + (0,)) + _sk_list_leaf_paths(t[1], prefix + (1,))


def _sk_replace_leaf(t: Any, path: Tuple[int, ...], new_sym: str) -> Any:
    if not path:
        return new_sym
    if path[0] == 0:
        return (_sk_replace_leaf(t[0], path[1:], new_sym), t[1])
    return (t[0], _sk_replace_leaf(t[1], path[1:], new_sym))


def sk_one_edit_neighbors(P: Any, n_edits: int, rng: random.Random) -> List[Any]:
    """Sample `n_edits` distinct exact 1-leaf AST substitutions (S <-> K <-> I)."""
    leaves = _sk_list_leaf_paths(P)
    all_edits: List[Tuple[Tuple[int, ...], str]] = []
    for path, sym in leaves:
        for alt in ("S", "K", "I"):
            if alt != sym:
                all_edits.append((path, alt))
    chosen = rng.sample(all_edits, min(n_edits, len(all_edits)))
    return [_sk_replace_leaf(P, path, alt) for path, alt in chosen]


def _sk_worker_eval_unit(task: Tuple[int, Any, List[Any], bool]) -> Dict[str, Any]:
    idx, base_P, nbrs, eval_law1 = task
    base_tbl = sk_build_table(base_P)
    base_dyn = sk_eval_dynamics(base_P, base_tbl)
    base_probes = sk_eval_probes(base_P, base_tbl, seed=MASTER_SEED + 10000 + idx * 17) if eval_law1 else None
    nbr_dyns = [sk_eval_dynamics(np) for np in nbrs]
    return {
        "idx": idx,
        "base_str": sk_ast_to_str(base_P),
        "n_leaves": sk_ast_size(base_P),
        "base_dyn": base_dyn,
        "base_probes": base_probes,
        "nbr_dyns": nbr_dyns,
    }


def run_sk_combinators(
    pool: ProcessPoolExecutor,
    ref_L_mats: Dict[str, List[List[float]]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[List[float]]]:
    t0 = time.time()
    rng = random.Random(MASTER_SEED + 1000)

    # Sample SK_N_BASE unique diverse combinators (5..9 leaves) + 8 exact 1-leaf edits each
    seen: set = set()
    tasks: List[Tuple[int, Any, List[Any], bool]] = []
    while len(tasks) < SK_N_BASE:
        n_leaves = rng.randint(5, 9)
        P = _sk_rand_ast(n_leaves, rng)
        s = sk_ast_to_str(P)
        if s in seen:
            continue
        seen.add(s)
        nbrs = sk_one_edit_neighbors(P, SK_N_EDITS, rng)
        tasks.append((len(tasks), P, nbrs, True))

    results = list(pool.map(_sk_worker_eval_unit, tasks, chunksize=8))

    # Calibrate V5_Pure_Quantile_60_85 strictly on base ensemble active combinators
    active_d2 = sorted(r["base_dyn"]["D2_derrida"] for r in results if r["base_dyn"]["activity"] >= 0.01)
    assert len(active_d2) >= 20, f"Too few active SK combinators: {len(active_d2)}"
    q60 = active_d2[int(0.60 * len(active_d2))]
    q85 = active_d2[int(0.85 * len(active_d2))]

    base_v5 = [
        classify_phase_v5(r["base_dyn"]["activity"], r["base_dyn"]["h_ic"], r["base_dyn"]["D2_derrida"], q60, q85, frozen_act=0.01)
        for r in results
    ]
    nbrs_v5 = [
        [
            classify_phase_v5(nd["activity"], nd["h_ic"], nd["D2_derrida"], q60, q85, frozen_act=0.01)
            for nd in r["nbr_dyns"]
        ]
        for r in results
    ]
    graph_v5 = build_transition_graph(base_v5, nbrs_v5, null_draws=500, seed=MASTER_SEED + 1500)

    base_fix = [
        classify_phase_fixed(r["base_dyn"]["activity"], r["base_dyn"]["h_ic"], r["base_dyn"]["D2_derrida"], r["base_dyn"]["D4_lz_ratio"], frozen_act=0.01)
        for r in results
    ]
    nbrs_fix = [
        [
            classify_phase_fixed(nd["activity"], nd["h_ic"], nd["D2_derrida"], nd["D4_lz_ratio"], frozen_act=0.01)
            for nd in r["nbr_dyns"]
        ]
        for r in results
    ]
    graph_fix = build_transition_graph(base_fix, nbrs_fix, null_draws=500, seed=MASTER_SEED + 1600)

    # Cross-formalism lift correlations against Gate 1 (ECA, KBN, TM) & Gate 2 (NEURAL)
    cross_v5: Dict[str, Any] = {}
    cross_fix: Dict[str, Any] = {}
    for idx_r, (rname, L_ref) in enumerate(ref_L_mats.items()):
        cross_v5[f"SK_vs_{rname}"] = compare_lift_matrices(
            graph_v5["L_matrix"], L_ref, n_perm=5000, seed=MASTER_SEED + 2000 + idx_r * 37
        )
        cross_fix[f"SK_vs_{rname}"] = compare_lift_matrices(
            graph_fix["L_matrix"], L_ref, n_perm=5000, seed=MASTER_SEED + 2500 + idx_r * 37
        )

    # LAW-1 bonus telemetry across the 360 base combinators
    sums_same = [r["base_probes"]["C_sum_same"] for r in results]
    cmems = [r["base_probes"]["C_mem"] for r in results]
    csteps = [r["base_probes"]["C_step_cond"] for r in results]
    law1_sk = {
        "n_evaluated": len(results),
        "max_C_sum_same": round(max(sums_same), 6),
        "violations_gt_3_0824": sum(1 for x in sums_same if x > LAW1_SIMPLEX_CEILING),
        "violations_gt_3_0000": sum(1 for x in sums_same if x > 3.0 + 1e-9),
        "mean_C_mem": round(mean_val(cmems), 4),
        "max_C_mem": round(max(cmems), 4),
        "mean_C_step_cond": round(mean_val(csteps), 4),
        "max_C_step_cond": round(max(csteps), 4),
    }

    # Explicit Dead-Rock & Positive Controls for SK_COMBINATORS
    controls: List[Dict[str, Any]] = []
    for lbl, expr in (
        ("SK_DeadRock_K_c0", ("K", SK_ENC[0])),
        ("SK_DeadRock_K_c7", ("K", SK_ENC[7])),
    ):
        tbl = sk_build_table(expr)
        dyn = sk_eval_dynamics(expr, tbl)
        pr = sk_eval_probes(expr, tbl, seed=content_seed(lbl))
        assert pr["C_mem"] == 0.0, f"{lbl} C_mem leaked: {pr}"
        assert pr["C_step_cond"] == 0.0, f"{lbl} C_step_cond leaked: {pr}"
        assert pr["C_equi"] == 0.0, f"{lbl} C_equi leaked: {pr}"
        assert classify_phase_v5(dyn["activity"], dyn["h_ic"], dyn["D2_derrida"], q60, q85, 0.01) == 0
        controls.append({
            "universe": "SK_COMBINATORS",
            "label": lbl,
            "expression": sk_ast_to_str(expr),
            "kind": "dead_rock",
            "expected": "0.000 / 0.000 / 0.000",
            "phase_v5": "P0_TRIVIAL",
            "C_mem": pr["C_mem"],
            "C_step": pr["C_step_cond"],
            "C_step_cond": pr["C_step_cond"],
            "I_D_Z_given_Ydist": pr["I_D_Z_given_Ydist"],
            "C_equi": pr["C_equi"],
            "status": "PASS",
        })

    # Identity positive control: I
    tbl_i = sk_build_table("I")
    dyn_i = sk_eval_dynamics("I", tbl_i)
    pr_i = sk_eval_probes("I", tbl_i, seed=content_seed("SK_Identity_I"))
    assert abs(pr_i["C_mem"] - 3.0) <= 1e-6, f"SK Identity I C_mem failed: {pr_i}"
    assert pr_i["C_step_cond"] == 0.0, f"SK Identity I C_step_cond failed: {pr_i}"
    assert pr_i["C_equi"] == 0.0, f"SK Identity I C_equi failed: {pr_i}"
    assert classify_phase_v5(dyn_i["activity"], dyn_i["h_ic"], dyn_i["D2_derrida"], q60, q85, 0.01) == 1
    controls.append({
        "universe": "SK_COMBINATORS",
        "label": "SK_Identity_I",
        "expression": "I",
        "kind": "identity",
        "expected": "3.000 / 0.000 / 0.000",
        "phase_v5": "P1_FIXED_MEM",
        "C_mem": pr_i["C_mem"],
        "C_step": pr_i["C_step_cond"],
        "C_step_cond": pr_i["C_step_cond"],
        "I_D_Z_given_Ydist": pr_i["I_D_Z_given_Ydist"],
        "C_equi": pr_i["C_equi"],
        "status": "PASS",
    })

    # Equifinality positive control: (K I) projects context setpoint b -> y
    tbl_ki = sk_build_table(("K", "I"))
    pr_ki = sk_eval_probes(("K", "I"), tbl_ki, seed=content_seed("SK_Equifinal_KI"))
    assert pr_ki["C_mem"] == 0.0 and pr_ki["C_step_cond"] == 0.0 and abs(pr_ki["C_equi"] - 3.0) <= 1e-6
    controls.append({
        "universe": "SK_COMBINATORS",
        "label": "SK_Equifinal_KI",
        "expression": "(K I)",
        "kind": "positive_control",
        "expected": "0.000 / 0.000 / 3.000",
        "C_mem": pr_ki["C_mem"],
        "C_step": pr_ki["C_step_cond"],
        "C_step_cond": pr_ki["C_step_cond"],
        "I_D_Z_given_Ydist": pr_ki["I_D_Z_given_Ydist"],
        "C_equi": pr_ki["C_equi"],
        "status": "PASS",
    })

    elapsed = round(time.time() - t0, 2)
    payload = {
        "universe": "SK_COMBINATORS",
        "elapsed_sec": elapsed,
        "spec": {
            "basis": "{S, K, I} leftmost-outermost normal-order reduction",
            "ast_leaves_range": [5, 9],
            "R_max": SK_R_MAX,
            "S_max": SK_S_MAX,
            "T_steps": SK_T_STEPS,
            "encoding": "pure-SKI normal forms ENC[0..7] = (K ATOM[0..7])",
            "readout": "zero-hash deterministic structural leaf-parity & depth readout",
            "mutation_operator": "exact 1-leaf AST substitution (S <-> K <-> I)",
            "n_base": SK_N_BASE,
            "edits_per_base": SK_N_EDITS,
            "n_edges": SK_N_BASE * SK_N_EDITS,
        },
        "v5_thresholds": {
            "frozen_activity_lt": 0.01,
            "frozen_h_ic_lt": 0.05,
            "n_active_base": len(active_d2),
            "q60_D2": round(q60, 6),
            "q85_D2": round(q85, 6),
            "active_D2_min": round(active_d2[0], 6),
            "active_D2_max": round(active_d2[-1], 6),
        },
        "primary_V5_Pure_Quantile_60_85": {
            "graph": graph_v5,
            "cross_formalism": cross_v5,
        },
        "secondary_fixed_threshold": {
            "graph": graph_fix,
            "cross_formalism": cross_fix,
        },
        "law1_same_schedule_check": law1_sk,
        "controls": controls,
    }
    return payload, controls, graph_v5["L_matrix"]


# =============================================================================
# UNIVERSE B: MASS_ACTION_CRN (Continuous Mass-Action Chemical Reaction Networks)
# =============================================================================

# Canonical finite catalog of order-<=2 elementary mass-action reaction templates on N=4 species
CRN_RXN_TYPES: Dict[str, List[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = {
    "synth":   [((), (i,)) for i in range(4)],
    "conv":    [((j,), (i,)) for i in range(4) for j in range(4) if i != j],
    "cat_syn": [((j,), (j, i)) for i in range(4) for j in range(4) if i != j],
    "autocat": [((i,), (i, i)) for i in range(4)],
    "pred":    [((i, j), (i, i)) for i in range(4) for j in range(4) if i != j],
    "cat_dec": [((i, j), (j,)) for i in range(4) for j in range(4) if i != j],
    "annih":   [((j, k), ()) for j in range(4) for k in range(j + 1, 4)],
    "bimol_c": [((j, k), (i,)) for j in range(4) for k in range(j + 1, 4) for i in range(4)],
    "decay":   [((i,), ()) for i in range(4)],
    "crowd":   [((i, i), (i,)) for i in range(4)],
}
CRN_TEMPLATES: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
CRN_TYPE_RANGES: Dict[str, Tuple[int, int]] = {}
for _tn, _lst in CRN_RXN_TYPES.items():
    _lo = len(CRN_TEMPLATES)
    CRN_TEMPLATES.extend(_lst)
    CRN_TYPE_RANGES[_tn] = (_lo, len(CRN_TEMPLATES))

CRN_TYPE_NAMES: Tuple[str, ...] = tuple(CRN_RXN_TYPES.keys())
# Balanced reactive chemistry prior over the 10 elementary reaction classes
CRN_TYPE_WEIGHTS: Tuple[int, ...] = (1, 1, 1, 4, 6, 3, 2, 2, 1, 1)

CRN_PAIR_IDX: Dict[Tuple[int, int], int] = {}
_pidx = 5
for _a in range(4):
    for _b in range(_a, 4):
        CRN_PAIR_IDX[(_a, _b)] = _pidx
        CRN_PAIR_IDX[(_b, _a)] = _pidx
        _pidx += 1

CRN_TMPL_MONO: List[Tuple[int, Tuple[int, int, int, int]]] = []
for _rct, _prd in CRN_TEMPLATES:
    if len(_rct) == 0:
        _m = 0
    elif len(_rct) == 1:
        _m = 1 + _rct[0]
    else:
        _m = CRN_PAIR_IDX[(_rct[0], _rct[1])]
    _d = [0, 0, 0, 0]
    for _r in _rct:
        _d[_r] -= 1
    for _p in _prd:
        _d[_p] += 1
    CRN_TMPL_MONO.append((_m, (_d[0], _d[1], _d[2], _d[3])))


def crn_find_tmpl(rct: Tuple[int, ...], prd: Tuple[int, ...]) -> int:
    return CRN_TEMPLATES.index((rct, prd))


def crn_tag(rxns: Sequence[Tuple[int, int]]) -> str:
    return ";".join(f"{ti}:{ki}" for ti, ki in sorted(rxns))


def crn_compile_poly(
    rxns: Sequence[Tuple[int, int]],
    k_deg: float = CRN_K_DEG,
    k_crowd: float = CRN_K_CROWD,
    conserve_x0: bool = False,
) -> Tuple[Tuple[Tuple[int, float], ...], ...]:
    mat = [[0.0] * 15 for _ in range(4)]
    for i in range(4):
        if conserve_x0 and i == 0:
            continue
        mat[i][1 + i] -= k_deg
        mat[i][CRN_PAIR_IDX[(i, i)]] -= k_crowd
    for ti, ki in rxns:
        m, d = CRN_TMPL_MONO[ti]
        k = CRN_K_VALS[ki]
        for i in range(4):
            if d[i]:
                mat[i][m] += d[i] * k
    return tuple(
        tuple((m, c) for m, c in enumerate(mat[i]) if abs(c) > 1e-12)
        for i in range(4)
    )


def crn_rk2_hist(
    poly: Tuple[Tuple[Tuple[int, float], ...], ...],
    x0: Tuple[float, float, float, float],
    T_end: float = 16.0,
    dt_base: float = 0.08,
    n_samples: int = 16,
    influx0: float = 0.0,
    influx1: float = 0.0,
    max_sub: int = 280,
) -> List[Tuple[float, float, float, float]]:
    p0, p1, p2, p3 = poly
    a, b, c, d = x0
    t = 0.0
    sdt = T_end / n_samples
    next_s = sdt
    hist: List[Tuple[float, float, float, float]] = []
    steps = 0
    xmax = CRN_X_MAX
    while len(hist) < n_samples and steps < max_sub:
        mon = (1.0, a, b, c, d, a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d)
        da = influx0
        for m, w in p0:
            da += w * mon[m]
        db = influx1
        for m, w in p1:
            db += w * mon[m]
        dc = 0.0
        for m, w in p2:
            dc += w * mon[m]
        dd = 0.0
        for m, w in p3:
            dd += w * mon[m]
        mr = max(
            abs(da) / (0.35 + a),
            abs(db) / (0.35 + b),
            abs(dc) / (0.35 + c),
            abs(dd) / (0.35 + d),
        )
        dt = dt_base if mr * dt_base <= 0.32 else max(0.015, 0.32 / mr)
        if t + dt > next_s:
            dt = next_s - t
        h = 0.5 * dt
        ma = a + h * da
        ma = 0.0 if ma < 0.0 else (xmax if ma > xmax else ma)
        mb = b + h * db
        mb = 0.0 if mb < 0.0 else (xmax if mb > xmax else mb)
        mc = c + h * dc
        mc = 0.0 if mc < 0.0 else (xmax if mc > xmax else mc)
        md = d + h * dd
        md = 0.0 if md < 0.0 else (xmax if md > xmax else md)
        mon2 = (1.0, ma, mb, mc, md, ma * ma, ma * mb, ma * mc, ma * md, mb * mb, mb * mc, mb * md, mc * mc, mc * md, md * md)
        ea = influx0
        for m, w in p0:
            ea += w * mon2[m]
        eb = influx1
        for m, w in p1:
            eb += w * mon2[m]
        ec = 0.0
        for m, w in p2:
            ec += w * mon2[m]
        ed = 0.0
        for m, w in p3:
            ed += w * mon2[m]
        a += dt * ea
        a = 0.0 if a < 0.0 else (xmax if a > xmax else a)
        b += dt * eb
        b = 0.0 if b < 0.0 else (xmax if b > xmax else b)
        c += dt * ec
        c = 0.0 if c < 0.0 else (xmax if c > xmax else c)
        d += dt * ed
        d = 0.0 if d < 0.0 else (xmax if d > xmax else d)
        t += dt
        steps += 1
        if t >= next_s - 1e-9:
            hist.append((a, b, c, d))
            next_s += sdt
    while len(hist) < n_samples:
        hist.append((a, b, c, d))
    return hist


def crn_rk2_end(
    poly: Tuple[Tuple[Tuple[int, float], ...], ...],
    x0: Tuple[float, float, float, float],
    T_end: float = 12.0,
    dt_base: float = 0.09,
    influx0: float = 0.0,
    influx1: float = 0.0,
    max_sub: int = 220,
) -> Tuple[float, float, float, float]:
    p0, p1, p2, p3 = poly
    a, b, c, d = x0
    t = 0.0
    steps = 0
    xmax = CRN_X_MAX
    while t < T_end - 1e-9 and steps < max_sub:
        mon = (1.0, a, b, c, d, a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d)
        da = influx0
        for m, w in p0:
            da += w * mon[m]
        db = influx1
        for m, w in p1:
            db += w * mon[m]
        dc = 0.0
        for m, w in p2:
            dc += w * mon[m]
        dd = 0.0
        for m, w in p3:
            dd += w * mon[m]
        mr = max(
            abs(da) / (0.35 + a),
            abs(db) / (0.35 + b),
            abs(dc) / (0.35 + c),
            abs(dd) / (0.35 + d),
        )
        dt = dt_base if mr * dt_base <= 0.34 else max(0.015, 0.34 / mr)
        if t + dt > T_end:
            dt = T_end - t
        h = 0.5 * dt
        ma = a + h * da
        ma = 0.0 if ma < 0.0 else (xmax if ma > xmax else ma)
        mb = b + h * db
        mb = 0.0 if mb < 0.0 else (xmax if mb > xmax else mb)
        mc = c + h * dc
        mc = 0.0 if mc < 0.0 else (xmax if mc > xmax else mc)
        md = d + h * dd
        md = 0.0 if md < 0.0 else (xmax if md > xmax else md)
        mon2 = (1.0, ma, mb, mc, md, ma * ma, ma * mb, ma * mc, ma * md, mb * mb, mb * mc, mb * md, mc * mc, mc * md, md * md)
        ea = influx0
        for m, w in p0:
            ea += w * mon2[m]
        eb = influx1
        for m, w in p1:
            eb += w * mon2[m]
        ec = 0.0
        for m, w in p2:
            ec += w * mon2[m]
        ed = 0.0
        for m, w in p3:
            ed += w * mon2[m]
        a += dt * ea
        a = 0.0 if a < 0.0 else (xmax if a > xmax else a)
        b += dt * eb
        b = 0.0 if b < 0.0 else (xmax if b > xmax else b)
        c += dt * ec
        c = 0.0 if c < 0.0 else (xmax if c > xmax else c)
        d += dt * ed
        d = 0.0 if d < 0.0 else (xmax if d > xmax else d)
        t += dt
        steps += 1
    return (a, b, c, d)


# Fixed deterministic balanced suites for MASS_ACTION_CRN
_CRN_IC_RNG = random.Random(MASTER_SEED + 505)
CRN_ICS: Tuple[Tuple[float, float, float, float], ...] = tuple(
    (
        _CRN_IC_RNG.uniform(0.3, 8.5),
        _CRN_IC_RNG.uniform(0.3, 4.0),
        _CRN_IC_RNG.uniform(0.3, 4.0),
        _CRN_IC_RNG.uniform(0.3, 4.0),
    )
    for _ in range(8)
)

# Balanced uniform 8 backgrounds (exact 8 X0 bin centers x orthogonal Latin Z in [0.6, 3.4]^3)
CRN_BIN_CENTERS: Tuple[float, ...] = tuple((i + 0.5) * (CRN_X_MAX / 8.0) for i in range(8))
CRN_BG_Z: Tuple[Tuple[float, float, float], ...] = (
    (0.6, 0.6, 0.6),
    (1.0, 2.2, 3.0),
    (1.4, 3.4, 1.4),
    (1.8, 1.4, 2.6),
    (2.2, 2.6, 1.0),
    (2.6, 1.0, 3.4),
    (3.0, 3.0, 2.2),
    (3.4, 1.8, 1.8),
)
CRN_D_FLUXES: Tuple[float, ...] = tuple(u * 0.50 for u in range(8))
_CRN_PASSIVE_POLY = crn_compile_poly([])
CRN_OPEN_SHIFT: Tuple[float, ...] = tuple(
    crn_rk2_end(_CRN_PASSIVE_POLY, (0.0, 0.0, 0.0, 0.0), T_end=12.0, influx0=df)[0]
    for df in CRN_D_FLUXES
)


def _crn_lz_bounds() -> Tuple[float, float]:
    n_chars = 4 * 16 * 4
    c0 = compressed_bits("0" * n_chars)
    rng = random.Random(MASTER_SEED + 509)
    cr = compressed_bits("".join(str(rng.randrange(8)) for _ in range(n_chars)))
    return c0, cr


CRN_LZ_C0, CRN_LZ_CR = _crn_lz_bounds()


def _crn_bin8(val: float) -> int:
    b = int(val / CRN_X_MAX * 8.0)
    return 0 if b < 0 else (7 if b > 7 else b)


def crn_eval_dynamics(
    poly: Tuple[Tuple[Tuple[int, float], ...], ...],
    compute_d2: bool = True,
) -> Dict[str, float]:
    """
    Continuous mass-action dynamical signatures across 8 diverse initial conditions:
      - activity   : late mean L1 concentration velocity normalized by scale 4.0
      - h_ic       : Shannon entropy of 8-bin final 4-species state across 8 ICs
      - D2_derrida : mean late trajectory divergence under +0.15 concentration nudge
      - D4_lz_ratio: normalized zlib compression ratio of quantized 4-species trajectory
    """
    late_deltas: List[float] = []
    finals: List[Tuple[int, int, int, int]] = []
    d2_vals: List[float] = []
    trace_chars: List[str] = []

    for m, ic in enumerate(CRN_ICS):
        h = crn_rk2_hist(poly, ic, T_end=16.0, dt_base=0.08, n_samples=16)
        for t in range(8, 15):
            dl = (
                abs(h[t + 1][0] - h[t][0])
                + abs(h[t + 1][1] - h[t][1])
                + abs(h[t + 1][2] - h[t][2])
                + abs(h[t + 1][3] - h[t][3])
            ) / 16.0
            late_deltas.append(dl)
        finals.append((_crn_bin8(h[-1][0]), _crn_bin8(h[-1][1]), _crn_bin8(h[-1][2]), _crn_bin8(h[-1][3])))
        if m < 4:
            for st in h:
                trace_chars.append(f"{_crn_bin8(st[0])}{_crn_bin8(st[1])}{_crn_bin8(st[2])}{_crn_bin8(st[3])}")
        if compute_d2:
            sp = m & 3
            icp = (
                ic[0] + (0.15 if sp == 0 else 0.0),
                ic[1] + (0.15 if sp == 1 else 0.0),
                ic[2] + (0.15 if sp == 2 else 0.0),
                ic[3] + (0.15 if sp == 3 else 0.0),
            )
            hp = crn_rk2_hist(poly, icp, T_end=16.0, dt_base=0.08, n_samples=16)
            div = 0.0
            for t in range(6, 16):
                div += (
                    abs(h[t][0] - hp[t][0])
                    + abs(h[t][1] - hp[t][1])
                    + abs(h[t][2] - hp[t][2])
                    + abs(h[t][3] - hp[t][3])
                ) / 4.0
            d2_vals.append(min(1.0, div / 10.0))

    act = mean_val(late_deltas)
    cnt = Counter(finals)
    n_ic = len(finals)
    h_ic = -sum((c / n_ic) * math.log2(c / n_ic) for c in cnt.values())
    d2 = mean_val(d2_vals) if compute_d2 else 0.0
    cb = compressed_bits("".join(trace_chars))
    d4 = max(0.0, min(1.0, (cb - CRN_LZ_C0) / max(1e-9, CRN_LZ_CR - CRN_LZ_C0)))
    return {
        "activity": round(act, 6),
        "h_ic": round(h_ic, 6),
        "D2_derrida": round(d2, 6),
        "D4_lz_ratio": round(d4, 6),
    }


def crn_eval_c_mem(poly: Tuple[Tuple[Tuple[int, float], ...], ...], seed: int) -> float:
    ks: List[int] = []
    yk_bins: List[int] = []
    for b in range(8):
        z1, z2, z3 = CRN_BG_Z[b]
        for u in range(8):
            xf = crn_rk2_end(poly, (CRN_BIN_CENTERS[u], z1, z2, z3), T_end=12.0)
            ks.append(u)
            yk_bins.append(_crn_bin8(xf[0]))
    return debiased_mutual_information(ks, yk_bins, n_perm=25, seed=seed + 11)


def crn_eval_c_step_and_same(
    poly: Tuple[Tuple[Tuple[int, float], ...], ...],
    seed: int,
) -> Dict[str, float]:
    base_x0 = [
        crn_rk2_end(poly, (CRN_BIN_CENTERS[b], CRN_BG_Z[b][0], CRN_BG_Z[b][1], CRN_BG_Z[b][2]), T_end=12.0)[0]
        for b in range(8)
    ]
    ds: List[int] = []
    yd_bins: List[int] = []
    z_vecs: List[List[float]] = []
    y_base_l: List[float] = []
    y_dist_l: List[float] = []
    y_open_l: List[float] = []

    for b in range(8):
        z1, z2, z3 = CRN_BG_Z[b]
        xb = base_x0[b]
        x0b = CRN_BIN_CENTERS[b]
        for u in range(8):
            xf = crn_rk2_end(poly, (x0b, z1, z2, z3), T_end=12.0, influx0=CRN_D_FLUXES[u])
            ds.append(u)
            yd_bins.append(_crn_bin8(xf[0]))
            z_vecs.append([xf[1], xf[2], xf[3]])
            y_base_l.append(xb)
            y_dist_l.append(xf[0])
            y_open_l.append(min(CRN_X_MAX, xb + CRN_OPEN_SHIFT[u]))

    c_mem_same = debiased_mutual_information(ds, yd_bins, n_perm=25, seed=seed + 23)
    c_rej = residual_information_bits(y_base_l, y_dist_l, y_open_l, n_bins=8)
    idz = cmi_continuous_ashby(ds, z_vecs, yd_bins, n_perm=25, seed=seed + 37)
    c_step_cond = min(c_rej, idz)
    return {
        "C_mem_same": round(c_mem_same, 6),
        "C_step_rej": round(c_rej, 6),
        "I_D_Z_given_Ydist": round(idz, 6),
        "C_step_cond": round(c_step_cond, 6),
        "C_sum_same": round(c_mem_same + c_step_cond, 6),
    }


def crn_eval_c_equi(poly: Tuple[Tuple[Tuple[int, float], ...], ...], seed: int) -> float:
    eb: List[int] = []
    ey_bins: List[int] = []
    ey_vals: List[float] = []
    ex0_vals: List[float] = []
    for b in range(8):
        inf1 = b * 0.50
        for x0i in range(8):
            xf = crn_rk2_end(poly, (CRN_BIN_CENTERS[x0i], 1.0, 1.0, 1.0), T_end=12.0, influx1=inf1)
            eb.append(b)
            ey_bins.append(_crn_bin8(xf[0]))
            ey_vals.append(xf[0])
            ex0_vals.append(CRN_BIN_CENTERS[x0i])
    if len(set(ey_bins)) <= 1:
        return 0.0
    mi_by = debiased_mutual_information(eb, ey_bins, n_perm=25, seed=seed + 53)
    targ_b = [sum(ey_vals[b * 8 : (b + 1) * 8]) / 8.0 for b in range(8)]
    t_list = [targ_b[b] for b in eb]
    rej_eq = residual_information_bits(t_list, ey_vals, ex0_vals, n_bins=8)
    return round(min(mi_by, rej_eq), 6)


def crn_eval_full_probes(
    poly: Tuple[Tuple[Tuple[int, float], ...], ...],
    seed: int,
    eval_equi: bool = True,
) -> Dict[str, float]:
    c_mem = crn_eval_c_mem(poly, seed=seed)
    st = crn_eval_c_step_and_same(poly, seed=seed)
    c_equi = crn_eval_c_equi(poly, seed=seed) if eval_equi else 0.0
    return {
        "C_mem": round(c_mem, 6),
        **st,
        "C_equi": round(c_equi, 6),
    }


def crn_sample_random(rng: random.Random, n_min: int = 5, n_max: int = 11) -> List[Tuple[int, int]]:
    n_rxn = rng.randint(n_min, n_max)
    used: set = set()
    rxns: List[Tuple[int, int]] = []
    while len(rxns) < n_rxn:
        tn = rng.choices(CRN_TYPE_NAMES, weights=CRN_TYPE_WEIGHTS, k=1)[0]
        lo, hi = CRN_TYPE_RANGES[tn]
        ti = rng.randrange(lo, hi)
        if ti not in used:
            used.add(ti)
            rxns.append((ti, rng.randrange(3)))
    rxns.sort()
    return rxns


def crn_one_edit_mutate(rxns: Sequence[Tuple[int, int]], rng: random.Random) -> List[Tuple[int, int]]:
    """Exact 1-edit chemical mutation: add 1 reaction, delete 1 reaction, or step 1 rate notch."""
    out = list(rxns)
    present = {ti for ti, _ in out}
    ops: List[str] = []
    if len(out) < CRN_R_CAP:
        ops.append("add")
    if len(out) > 0:
        ops.extend(["del", "rate"])
    op = rng.choice(ops)
    if op == "add":
        for _ in range(40):
            tn = rng.choices(CRN_TYPE_NAMES, weights=CRN_TYPE_WEIGHTS, k=1)[0]
            lo, hi = CRN_TYPE_RANGES[tn]
            ti = rng.randrange(lo, hi)
            if ti not in present:
                out.append((ti, rng.randrange(3)))
                break
    elif op == "del":
        out.pop(rng.randrange(len(out)))
    else:
        idx = rng.randrange(len(out))
        ti, ki = out[idx]
        nki = 1 if ki in (0, 2) else rng.choice((0, 2))
        out[idx] = (ti, nki)
    out.sort()
    return out


def crn_sample_distinct_neighbors(
    rxns: Sequence[Tuple[int, int]],
    n_edits: int,
    rng: random.Random,
) -> List[List[Tuple[int, int]]]:
    seen = {crn_tag(rxns)}
    nbrs: List[List[Tuple[int, int]]] = []
    attempts = 0
    while len(nbrs) < n_edits and attempts < 80:
        attempts += 1
        cand = crn_one_edit_mutate(rxns, rng)
        tg = crn_tag(cand)
        if tg not in seen:
            seen.add(tg)
            nbrs.append(cand)
    return nbrs


def _crn_worker_law3_unit(task: Tuple[int, List[Tuple[int, int]], List[List[Tuple[int, int]]]]) -> Dict[str, Any]:
    idx, base_rxns, nbr_list = task
    poly = crn_compile_poly(base_rxns)
    base_dyn = crn_eval_dynamics(poly, compute_d2=True)
    # Also evaluate LAW-1 same-schedule probes + C_mem on every base CRN!
    base_probes = crn_eval_full_probes(poly, seed=content_seed(crn_tag(base_rxns)), eval_equi=False)
    nbr_dyns = [crn_eval_dynamics(crn_compile_poly(nr), compute_d2=True) for nr in nbr_list]
    return {
        "idx": idx,
        "n_rxns": len(base_rxns),
        "base_dyn": base_dyn,
        "base_probes": base_probes,
        "nbr_dyns": nbr_dyns,
    }


def _crn_worker_screen_chunk(task: Tuple[int, int]) -> Tuple[List[Tuple[List[Tuple[int, int]], float]], List[Tuple[List[Tuple[int, int]], float]]]:
    """Screen `n_draw` 100%-uniform-random CRNs for unbiased natural P0 and natural P1 starters."""
    seed, n_draw = task
    rng = random.Random(seed)
    p0_cands: List[Tuple[List[Tuple[int, int]], float]] = []
    p1_cands: List[Tuple[List[Tuple[int, int]], float]] = []
    for _ in range(n_draw):
        rxns = crn_sample_random(rng)
        poly = crn_compile_poly(rxns)
        dyn = crn_eval_dynamics(poly, compute_d2=False)
        if dyn["activity"] < CRN_FROZEN_ACT:
            tg = crn_tag(rxns)
            if dyn["h_ic"] < 0.05:
                if len(p0_cands) < 20:
                    cm = crn_eval_c_mem(poly, seed=content_seed(tg))
                    if cm <= G3A_P0_MEM_MAX:
                        st = crn_eval_c_step_and_same(poly, seed=content_seed(tg))
                        if st["C_step_cond"] <= G3A_STARTER_STEP_MAX:
                            p0_cands.append((rxns, round(cm, 6)))
            else:
                cm = crn_eval_c_mem(poly, seed=content_seed(tg))
                if cm >= G3A_P1_MEM_MIN:
                    st = crn_eval_c_step_and_same(poly, seed=content_seed(tg))
                    if st["C_step_cond"] <= G3A_STARTER_STEP_MAX:
                        p1_cands.append((rxns, round(cm, 6)))
    return p0_cands, p1_cands


def _crn_worker_ea_run(
    task: Tuple[int, str, List[Tuple[int, int]], float, float, float, int],
) -> Dict[str, Any]:
    """
    Single deterministic (1+1)-EA run on MASS_ACTION_CRN:
      Fitness F = C_step_cond, target >= 0.75b, exact budget B = 50 1-edit chemical mutations.
      Arm P1_RESET spends exact G3A_RESET_K = 3 edits deleting 3 random reactions from the
      same P1 starter before running the remaining (B - 3) steps of (1+1)-EA.
    """
    run_idx, arm, start_rxns, init_cm, q60, q85, seed = task
    rng = random.Random(seed)
    cur = list(start_rxns)
    cache: Dict[str, Dict[str, float]] = {}

    def eval_step(rx: List[Tuple[int, int]]) -> Dict[str, float]:
        tg = crn_tag(rx)
        if tg not in cache:
            cache[tg] = crn_eval_c_step_and_same(crn_compile_poly(rx), seed=content_seed(tg))
        return cache[tg]

    init_st = eval_step(cur)
    fit = init_st["C_step_cond"]
    used = 0
    acc_hist: List[Tuple[int, List[Tuple[int, int]], float]] = [(0, list(cur), fit)]

    if arm == "P1_RESET":
        k_del = min(G3A_RESET_K, len(cur))
        for _ in range(k_del):
            cur.pop(rng.randrange(len(cur)))
            used += 1
        cur.sort()
        st_rst = eval_step(cur)
        fit = st_rst["C_step_cond"]
        acc_hist.append((used, list(cur), fit))

    hit_step: Optional[int] = used if fit >= G3A_TARGET_BITS else None
    for step in range(used + 1, G3A_BUDGET + 1):
        cand = crn_one_edit_mutate(cur, rng)
        cst = eval_step(cand)
        cf = cst["C_step_cond"]
        if cf >= fit:
            cur = cand
            fit = cf
            acc_hist.append((step, list(cur), fit))
            if hit_step is None and fit >= G3A_TARGET_BITS:
                hit_step = step

    # Final full telemetry (including LAW-1 same-schedule simplex & phase!)
    fin_poly = crn_compile_poly(cur)
    fin_st = eval_step(cur)
    fin_cm = crn_eval_c_mem(fin_poly, seed=content_seed(crn_tag(cur)))
    fin_dyn = crn_eval_dynamics(fin_poly, compute_d2=True)
    fin_phase = PHASES[
        classify_phase_v5(
            fin_dyn["activity"], fin_dyn["h_ic"], fin_dyn["D2_derrida"], q60, q85, frozen_act=CRN_FROZEN_ACT
        )
    ]

    # Exact pre-hit memory erasure trajectory audit along every accepted step for P1 / P1_RESET
    min_cm_sb = init_cm
    min_cm_bh = init_cm
    ent_p0_sb = False
    ent_lm_sb = False
    ent_p0_bh = False
    ent_lm_bh = False
    cm_at_hit = fin_cm

    if arm in ("P1", "P1_RESET"):
        cutoff = hit_step if hit_step is not None else G3A_BUDGET
        for s_t, rx_st, _ in acc_hist:
            if s_t == 0:
                continue
            p_st = crn_compile_poly(rx_st)
            tg_st = crn_tag(rx_st)
            cm_st = crn_eval_c_mem(p_st, seed=content_seed(tg_st))
            dyn_st = crn_eval_dynamics(p_st, compute_d2=False)
            is_p0 = (
                dyn_st["activity"] < CRN_FROZEN_ACT
                and dyn_st["h_ic"] < 0.05
                and cm_st <= G3A_P0_MEM_MAX
            )
            is_low = cm_st <= G3A_P0_MEM_MAX
            if s_t < cutoff:
                if cm_st < min_cm_sb:
                    min_cm_sb = cm_st
                if is_p0:
                    ent_p0_sb = True
                if is_low:
                    ent_lm_sb = True
            if s_t <= cutoff:
                if cm_st < min_cm_bh:
                    min_cm_bh = cm_st
                if is_p0:
                    ent_p0_bh = True
                if is_low:
                    ent_lm_bh = True
            if hit_step is not None and s_t == hit_step:
                cm_at_hit = cm_st

    return {
        "run_idx": run_idx,
        "arm": arm,
        "init_n_rxns": len(start_rxns),
        "final_n_rxns": len(cur),
        "init_C_mem": round(init_cm, 6),
        "reset_steps_used": used,
        "hit": hit_step is not None,
        "hit_step": hit_step,
        "steps_censored": hit_step if hit_step is not None else G3A_BUDGET,
        "final_C_step_cond": round(fit, 6),
        "final_C_mem": round(fin_cm, 6),
        "final_C_mem_same": fin_st["C_mem_same"],
        "final_C_sum_same": fin_st["C_sum_same"],
        "final_phase_v5": fin_phase,
        "final_activity": fin_dyn["activity"],
        "min_cm_strict_before": round(min_cm_sb, 6),
        "min_cm_by_hit": round(min_cm_bh, 6),
        "cm_at_hit": round(cm_at_hit, 6),
        "mem_drop50_strict_before": bool(init_cm > 0 and min_cm_sb <= 0.5 * init_cm),
        "mem_drop50_by_hit": bool(init_cm > 0 and min_cm_bh <= 0.5 * init_cm),
        "entered_p0_strict_before": ent_p0_sb,
        "entered_lowmem_strict_before": ent_lm_sb,
        "entered_p0_by_hit": ent_p0_bh,
        "entered_lowmem_by_hit": ent_lm_bh,
    }


def _summarize_ea_arm(runs: List[Dict[str, Any]], seed_off: int) -> Dict[str, Any]:
    n = len(runs)
    hits_bin = [1.0 if r["hit"] else 0.0 for r in runs]
    n_hits = sum(1 for r in runs if r["hit"])
    hit_steps = [float(r["hit_step"]) for r in runs if r["hit"] and r["hit_step"] is not None]
    cens = [float(r["steps_censored"]) for r in runs]
    finals = [float(r["final_C_step_cond"]) for r in runs]
    init_cms = [float(r["init_C_mem"]) for r in runs]
    fin_cms = [float(r["final_C_mem"]) for r in runs]
    hr_ci = bootstrap_ci(hits_bin, seed=MASTER_SEED + seed_off + 1)
    st_ci = bootstrap_ci(cens, seed=MASTER_SEED + seed_off + 2)
    return {
        "n_runs": n,
        "budget": G3A_BUDGET,
        "hits": n_hits,
        "hit_rate": round(n_hits / n, 4) if n else 0.0,
        "hit_rate_ci95": [hr_ci[0], hr_ci[1]],
        "mean_steps_to_hit_uncensored": round(mean_val(hit_steps), 3) if hit_steps else float(G3A_BUDGET),
        "median_steps_to_hit_uncensored": round(median_val(hit_steps), 3) if hit_steps else float(G3A_BUDGET),
        "mean_steps_censored_at_B": round(mean_val(cens), 3),
        "median_steps_censored_at_B": round(median_val(cens), 3),
        "steps_censored_ci95": [st_ci[0], st_ci[1]],
        "mean_final_C_step_cond": round(mean_val(finals), 4),
        "std_final_C_step_cond": round(std_val(finals), 4),
        "mean_init_n_rxns": round(mean_val([float(r["init_n_rxns"]) for r in runs]), 3),
        "mean_init_C_mem": round(mean_val(init_cms), 4),
        "min_init_C_mem": round(min(init_cms), 4) if init_cms else 0.0,
        "max_init_C_mem": round(max(init_cms), 4) if init_cms else 0.0,
        "mean_final_C_mem": round(mean_val(fin_cms), 4),
        "final_phase_counts_v5": dict(Counter(r["final_phase_v5"] for r in runs)),
    }


def _compare_ea_arms(
    runs_a: List[Dict[str, Any]],
    runs_b: List[Dict[str, Any]],
    paired: bool,
    seed: int,
) -> Dict[str, Any]:
    na, nb = len(runs_a), len(runs_b)
    ha = sum(1 for r in runs_a if r["hit"])
    hb = sum(1 for r in runs_b if r["hit"])
    hits_a = [1.0 if r["hit"] else 0.0 for r in runs_a]
    hits_b = [1.0 if r["hit"] else 0.0 for r in runs_b]
    st_a = [float(r["steps_censored"]) for r in runs_a]
    st_b = [float(r["steps_censored"]) for r in runs_b]
    fn_a = [float(r["final_C_step_cond"]) for r in runs_a]
    fn_b = [float(r["final_C_step_cond"]) for r in runs_b]

    p_hit = two_sample_perm_and_mwu(hits_a, hits_b, seed=seed + 1)
    p_st = two_sample_perm_and_mwu(st_a, st_b, seed=seed + 2)
    p_fn = two_sample_perm_and_mwu(fn_a, fn_b, seed=seed + 3)

    out: Dict[str, Any] = {
        "hit_rate_diff_A_minus_B": round((ha / na if na else 0.0) - (hb / nb if nb else 0.0), 4),
        "fisher_exact_hit": fisher_exact_2x2(ha, na - ha, hb, nb - hb),
        "perm_hit_rate_p_two_sided": p_hit["p_diff_two_sided"],
        "perm_hit_rate_p_A_gt_B": p_hit["p_diff_greater"],
        "steps_censored_diff_A_minus_B": p_st["diff_mean"],
        "steps_censored_perm_p_two_sided": p_st["p_diff_two_sided"],
        "steps_censored_perm_p_A_lt_B": p_st["p_diff_less"],
        "steps_censored_mwu_u": p_st["mwu_u"],
        "steps_censored_rank_biserial": p_st["rank_biserial"],
        "steps_censored_mwu_p_two_sided": p_st["p_mwu_two_sided"],
        "steps_censored_mwu_p_A_lt_B": p_st["p_mwu_less"],
        "final_C_step_cond_diff_A_minus_B": p_fn["diff_mean"],
        "final_C_step_cond_perm_p_two_sided": p_fn["p_diff_two_sided"],
        "final_C_step_cond_perm_p_A_gt_B": p_fn["p_diff_greater"],
    }
    if paired and na == nb:
        b10 = sum(1 for ra, rb in zip(runs_a, runs_b) if ra["hit"] and not rb["hit"])
        c01 = sum(1 for ra, rb in zip(runs_a, runs_b) if (not ra["hit"]) and rb["hit"])
        out["paired_mcnemar_hit"] = mcnemar_exact(b10, c01)
        out["paired_steps_perm"] = paired_sign_perm_test(st_a, st_b, seed=seed + 10)
        out["paired_final_C_step_perm"] = paired_sign_perm_test(fn_a, fn_b, seed=seed + 11)
    return out


def _analyze_p1_erasure(p1_runs: List[Dict[str, Any]], label: str, seed: int) -> Dict[str, Any]:
    init_cms = [float(r["init_C_mem"]) for r in p1_runs]
    hits_bin = [1.0 if r["hit"] else 0.0 for r in p1_runs]
    steps_c = [float(r["steps_censored"]) for r in p1_runs]
    finals = [float(r["final_C_step_cond"]) for r in p1_runs]
    succ = [r for r in p1_runs if r["hit"]]
    fail = [r for r in p1_runs if not r["hit"]]
    ns, nf = len(succ), len(fail)

    return {
        "subset": label,
        "n_runs": len(p1_runs),
        "n_successful": ns,
        "n_failed": nf,
        "init_C_mem_range": [round(min(init_cms), 4), round(max(init_cms), 4)] if init_cms else [0.0, 0.0],
        "rho_init_C_mem_vs_hit": spearman_perm_test(init_cms, hits_bin, seed=seed + 1),
        "rho_init_C_mem_vs_steps": spearman_perm_test(init_cms, steps_c, seed=seed + 2),
        "rho_init_C_mem_vs_final_C_step_cond": spearman_perm_test(init_cms, finals, seed=seed + 3),
        "succ_count_drop50_strictly_before_hit": sum(1 for r in succ if r["mem_drop50_strict_before"]),
        "succ_frac_drop50_strictly_before_hit": round(sum(1 for r in succ if r["mem_drop50_strict_before"]) / ns, 4) if ns else 0.0,
        "succ_count_drop50_by_hit": sum(1 for r in succ if r["mem_drop50_by_hit"]),
        "succ_frac_drop50_by_hit": round(sum(1 for r in succ if r["mem_drop50_by_hit"]) / ns, 4) if ns else 0.0,
        "succ_count_entered_lowmem_strictly_before_hit": sum(1 for r in succ if r["entered_lowmem_strict_before"]),
        "succ_frac_entered_lowmem_strictly_before_hit": round(sum(1 for r in succ if r["entered_lowmem_strict_before"]) / ns, 4) if ns else 0.0,
        "succ_count_entered_P0_strictly_before_hit": sum(1 for r in succ if r["entered_p0_strict_before"]),
        "succ_frac_entered_P0_strictly_before_hit": round(sum(1 for r in succ if r["entered_p0_strict_before"]) / ns, 4) if ns else 0.0,
        "succ_mean_init_C_mem": round(mean_val([r["init_C_mem"] for r in succ]), 4) if ns else 0.0,
        "succ_mean_min_C_mem_strictly_before_hit": round(mean_val([r["min_cm_strict_before"] for r in succ]), 4) if ns else 0.0,
        "succ_mean_min_C_mem_by_hit": round(mean_val([r["min_cm_by_hit"] for r in succ]), 4) if ns else 0.0,
        "succ_mean_C_mem_at_hit": round(mean_val([r["cm_at_hit"] for r in succ]), 4) if ns else 0.0,
        "succ_mean_ratio_min_sb_over_init": round(
            mean_val([r["min_cm_strict_before"] / r["init_C_mem"] for r in succ if r["init_C_mem"] > 0]), 4
        ) if ns else 0.0,
        "fail_count_drop50": sum(1 for r in fail if r["mem_drop50_by_hit"]),
        "fail_frac_drop50": round(sum(1 for r in fail if r["mem_drop50_by_hit"]) / nf, 4) if nf else 0.0,
        "fail_mean_min_C_mem": round(mean_val([r["min_cm_by_hit"] for r in fail]), 4) if nf else 0.0,
        "fisher_succ_vs_fail_drop50_strict_before": fisher_exact_2x2(
            sum(1 for r in succ if r["mem_drop50_strict_before"]),
            ns - sum(1 for r in succ if r["mem_drop50_strict_before"]),
            sum(1 for r in fail if r["mem_drop50_strict_before"]),
            nf - sum(1 for r in fail if r["mem_drop50_strict_before"]),
        ),
    }


def run_mass_action_crn(
    pool: ProcessPoolExecutor,
    ref_L_mats: Dict[str, List[List[float]]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[List[float]]]:
    t0 = time.time()
    rng = random.Random(MASTER_SEED + 5000)

    # -------------------------------------------------------------------------
    # 1. LAW-3 1-Edit Chemical Mutation Adjacency Graph (320 base x 8 edits = 2,560 edges)
    # -------------------------------------------------------------------------
    seen_crn: set = set()
    law3_tasks: List[Tuple[int, List[Tuple[int, int]], List[List[Tuple[int, int]]]]] = []
    while len(law3_tasks) < CRN_N_BASE:
        rxns = crn_sample_random(rng)
        tg = crn_tag(rxns)
        if tg in seen_crn:
            continue
        seen_crn.add(tg)
        nbrs = crn_sample_distinct_neighbors(rxns, CRN_N_EDITS, rng)
        law3_tasks.append((len(law3_tasks), rxns, nbrs))

    law3_res = list(pool.map(_crn_worker_law3_unit, law3_tasks, chunksize=8))

    # Calibrate V5_Pure_Quantile_60_85 strictly on base ensemble active CRNs
    active_d2 = sorted(r["base_dyn"]["D2_derrida"] for r in law3_res if r["base_dyn"]["activity"] >= CRN_FROZEN_ACT)
    assert len(active_d2) >= 20, f"Too few active CRNs: {len(active_d2)}"
    q60 = active_d2[int(0.60 * len(active_d2))]
    q85 = active_d2[int(0.85 * len(active_d2))]

    base_v5 = [
        classify_phase_v5(r["base_dyn"]["activity"], r["base_dyn"]["h_ic"], r["base_dyn"]["D2_derrida"], q60, q85, frozen_act=CRN_FROZEN_ACT)
        for r in law3_res
    ]
    nbrs_v5 = [
        [
            classify_phase_v5(nd["activity"], nd["h_ic"], nd["D2_derrida"], q60, q85, frozen_act=CRN_FROZEN_ACT)
            for nd in r["nbr_dyns"]
        ]
        for r in law3_res
    ]
    graph_v5 = build_transition_graph(base_v5, nbrs_v5, null_draws=500, seed=MASTER_SEED + 5500)

    # Sensitivity check at exact Gate 1 frozen threshold activity < 0.01
    act_d2_01 = sorted(r["base_dyn"]["D2_derrida"] for r in law3_res if r["base_dyn"]["activity"] >= 0.01)
    q60_01 = act_d2_01[int(0.60 * len(act_d2_01))]
    q85_01 = act_d2_01[int(0.85 * len(act_d2_01))]
    base_v5_01 = [
        classify_phase_v5(r["base_dyn"]["activity"], r["base_dyn"]["h_ic"], r["base_dyn"]["D2_derrida"], q60_01, q85_01, frozen_act=0.01)
        for r in law3_res
    ]
    nbrs_v5_01 = [
        [
            classify_phase_v5(nd["activity"], nd["h_ic"], nd["D2_derrida"], q60_01, q85_01, frozen_act=0.01)
            for nd in r["nbr_dyns"]
        ]
        for r in law3_res
    ]
    graph_v5_01 = build_transition_graph(base_v5_01, nbrs_v5_01, null_draws=500, seed=MASTER_SEED + 5550)

    # Fixed threshold secondary graph
    base_fix = [
        classify_phase_fixed(r["base_dyn"]["activity"], r["base_dyn"]["h_ic"], r["base_dyn"]["D2_derrida"], r["base_dyn"]["D4_lz_ratio"], frozen_act=CRN_FROZEN_ACT)
        for r in law3_res
    ]
    nbrs_fix = [
        [
            classify_phase_fixed(nd["activity"], nd["h_ic"], nd["D2_derrida"], nd["D4_lz_ratio"], frozen_act=CRN_FROZEN_ACT)
            for nd in r["nbr_dyns"]
        ]
        for r in law3_res
    ]
    graph_fix = build_transition_graph(base_fix, nbrs_fix, null_draws=500, seed=MASTER_SEED + 5600)

    # Cross-formalism lift comparisons against ECA, KBN, TM, NEURAL, and SK_COMBINATORS
    cross_v5: Dict[str, Any] = {}
    cross_v5_01: Dict[str, Any] = {}
    cross_fix: Dict[str, Any] = {}
    for idx_r, (rname, L_ref) in enumerate(ref_L_mats.items()):
        cross_v5[f"CRN_vs_{rname}"] = compare_lift_matrices(
            graph_v5["L_matrix"], L_ref, n_perm=5000, seed=MASTER_SEED + 6000 + idx_r * 37
        )
        cross_v5_01[f"CRN_vs_{rname}"] = compare_lift_matrices(
            graph_v5_01["L_matrix"], L_ref, n_perm=5000, seed=MASTER_SEED + 6300 + idx_r * 37
        )
        cross_fix[f"CRN_vs_{rname}"] = compare_lift_matrices(
            graph_fix["L_matrix"], L_ref, n_perm=5000, seed=MASTER_SEED + 6600 + idx_r * 37
        )

    # -------------------------------------------------------------------------
    # 2. G3-A Local-Latch Memory Trap in Continuous Chemistry
    #    100% Pure Natural Unbiased P0 & P1 Starter Screening + 48 Runs/Arm
    # -------------------------------------------------------------------------
    t_g3a = time.time()
    p0_pool: List[Tuple[List[Tuple[int, int]], float]] = []
    p1_pool: List[Tuple[List[Tuple[int, int]], float]] = []
    seen_screen: set = set()
    total_screened = 0
    batch_id = 0
    while len(p0_pool) < G3A_RUNS_PER_ARM or len(p1_pool) < G3A_RUNS_PER_ARM:
        per_worker = 450 if batch_id == 0 else 250
        sc_tasks = [(MASTER_SEED + 7000 + batch_id * 100 + wi, per_worker) for wi in range(N_WORKERS)]
        total_screened += per_worker * N_WORKERS
        for c0, c1 in pool.map(_crn_worker_screen_chunk, sc_tasks):
            for rx, cm in c0:
                tg = crn_tag(rx)
                if tg not in seen_screen:
                    seen_screen.add(tg)
                    p0_pool.append((rx, cm))
            for rx, cm in c1:
                tg = crn_tag(rx)
                if tg not in seen_screen:
                    seen_screen.add(tg)
                    p1_pool.append((rx, cm))
        batch_id += 1
        if batch_id >= 4:
            break

    assert len(p0_pool) >= G3A_RUNS_PER_ARM, f"Short natural CRN P0 pool: {len(p0_pool)}"
    assert len(p1_pool) >= G3A_RUNS_PER_ARM, f"Short natural CRN P1 pool: {len(p1_pool)}"

    p0_starters = p0_pool[:G3A_RUNS_PER_ARM]
    # Stratify P1 starters evenly across full natural C_mem quantile range
    p1_pool.sort(key=lambda x: (x[1], crn_tag(x[0])))
    idxs = [int(round(i * (len(p1_pool) - 1) / (G3A_RUNS_PER_ARM - 1))) for i in range(G3A_RUNS_PER_ARM)]
    p1_starters = [p1_pool[i] for i in idxs]

    ea_tasks: List[Tuple[int, str, List[Tuple[int, int]], float, float, float, int]] = []
    for i, (rx, cm) in enumerate(p0_starters):
        ea_tasks.append((i, "P0", rx, cm, q60, q85, MASTER_SEED + 8000 + i * 31))
    for i, (rx, cm) in enumerate(p1_starters):
        ea_tasks.append((i, "P1", rx, cm, q60, q85, MASTER_SEED + 9000 + i * 31))
        ea_tasks.append((i, "P1_RESET", rx, cm, q60, q85, MASTER_SEED + 10000 + i * 31))

    ea_all = list(pool.map(_crn_worker_ea_run, ea_tasks, chunksize=3))
    runs_p0 = sorted([r for r in ea_all if r["arm"] == "P0"], key=lambda x: x["run_idx"])
    runs_p1 = sorted([r for r in ea_all if r["arm"] == "P1"], key=lambda x: x["run_idx"])
    runs_rst = sorted([r for r in ea_all if r["arm"] == "P1_RESET"], key=lambda x: x["run_idx"])

    p1_le_150 = [r for r in runs_p1 if r["init_C_mem"] <= 1.50 + 1e-9]
    g3a_payload = {
        "spec": {
            "fitness": "C_step_cond",
            "target_bits": G3A_TARGET_BITS,
            "budget_B": G3A_BUDGET,
            "runs_per_arm": G3A_RUNS_PER_ARM,
            "reset_k_deletions": G3A_RESET_K,
            "pure_natural_unbiased_screening": True,
            "total_random_CRNs_screened": total_screened,
            "natural_P1_found": len(p1_pool),
            "elapsed_sec": round(time.time() - t_g3a, 2),
        },
        "arms": {
            "P0": _summarize_ea_arm(runs_p0, 8100),
            "P1": _summarize_ea_arm(runs_p1, 8200),
            "P1_RESET": _summarize_ea_arm(runs_rst, 8300),
        },
        "comparisons": {
            "P0_vs_P1": _compare_ea_arms(runs_p0, runs_p1, paired=False, seed=MASTER_SEED + 8500),
            "P1_RESET_vs_P1": _compare_ea_arms(runs_rst, runs_p1, paired=True, seed=MASTER_SEED + 8600),
        },
        "pre_hit_memory_erasure_all_P1": _analyze_p1_erasure(runs_p1, "all_natural_P1", seed=MASTER_SEED + 8700),
        "pre_hit_memory_erasure_init_Cmem_le_150": _analyze_p1_erasure(
            p1_le_150, "strict_init_C_mem_le_1.50b", seed=MASTER_SEED + 8800
        ),
    }

    # -------------------------------------------------------------------------
    # 3. LAW-1 Same-Schedule Simplex across 320 base CRNs + 144 evolved EA endpoints
    # -------------------------------------------------------------------------
    base_sums = [r["base_probes"]["C_sum_same"] for r in law3_res]
    base_cmems_same = [r["base_probes"]["C_mem_same"] for r in law3_res]
    base_csteps = [r["base_probes"]["C_step_cond"] for r in law3_res]
    ea_sums = [r["final_C_sum_same"] for r in ea_all]
    ea_cmems_same = [r["final_C_mem_same"] for r in ea_all]
    ea_csteps = [r["final_C_step_cond"] for r in ea_all]
    all_sums = base_sums + ea_sums
    all_cmems_same = base_cmems_same + ea_cmems_same
    all_csteps = base_csteps + ea_csteps

    law1_crn = {
        "n_base_random": len(base_sums),
        "n_evolved_ea_endpoints": len(ea_sums),
        "n_total_audited": len(all_sums),
        "base_max_C_sum_same": round(max(base_sums), 6),
        "evolved_max_C_sum_same": round(max(ea_sums), 6),
        "overall_max_C_sum_same": round(max(all_sums), 6),
        "violations_gt_3_0824": sum(1 for x in all_sums if x > LAW1_SIMPLEX_CEILING),
        "violations_gt_3_0000": sum(1 for x in all_sums if x > 3.0 + 1e-9),
        "base_mean_C_mem_same": round(mean_val(base_cmems_same), 4),
        "base_mean_C_step_cond": round(mean_val(base_csteps), 4),
        "evolved_mean_C_mem_same": round(mean_val(ea_cmems_same), 4),
        "evolved_mean_C_step_cond": round(mean_val(ea_csteps), 4),
        "evolved_max_C_step_cond": round(max(ea_csteps), 4),
        "tradeoff_spearman_C_mem_same_vs_C_step_cond_all": spearman_perm_test(
            all_cmems_same, all_csteps, n_perm=5000, seed=MASTER_SEED + 9100
        ),
        "tradeoff_spearman_evolved_only": spearman_perm_test(
            ea_cmems_same, ea_csteps, n_perm=5000, seed=MASTER_SEED + 9150
        ),
    }

    # -------------------------------------------------------------------------
    # 4. Explicit Dead-Rock, Spoof-Immunity & Positive Controls for MASS_ACTION_CRN
    # -------------------------------------------------------------------------
    controls: List[Dict[str, Any]] = []

    # Dead Rock 1: Zero reactions, pure natural decay
    poly_dead = crn_compile_poly([])
    dyn_dead = crn_eval_dynamics(poly_dead, compute_d2=True)
    pr_dead = crn_eval_full_probes(poly_dead, seed=content_seed("CRN_DeadRock_ZeroRxns"), eval_equi=True)
    assert pr_dead["C_mem"] == 0.0, f"CRN Dead Rock C_mem leaked: {pr_dead}"
    assert pr_dead["C_step_cond"] == 0.0, f"CRN Dead Rock C_step_cond leaked: {pr_dead}"
    assert pr_dead["C_equi"] == 0.0, f"CRN Dead Rock C_equi leaked: {pr_dead}"
    assert classify_phase_v5(dyn_dead["activity"], dyn_dead["h_ic"], dyn_dead["D2_derrida"], q60, q85, CRN_FROZEN_ACT) == 0
    controls.append({
        "universe": "MASS_ACTION_CRN",
        "label": "CRN_DeadRock_ZeroRxns_PureDecay",
        "kind": "dead_rock",
        "expected": "0.000 / 0.000 / 0.000",
        "phase_v5": "P0_TRIVIAL",
        "C_mem": pr_dead["C_mem"],
        "C_step": pr_dead["C_step_cond"],
        "C_step_cond": pr_dead["C_step_cond"],
        "I_D_Z_given_Ydist": pr_dead["I_D_Z_given_Ydist"],
        "C_equi": pr_dead["C_equi"],
        "status": "PASS",
    })

    # Dead Rock 2 (Passive-Drain Spoof Check): strong X0->0 & 2X0->0, zero coupling to Z
    spoof_rxns = [
        (crn_find_tmpl((0,), ()), 2),
        (crn_find_tmpl((0, 0), (0,)), 2),
    ]
    poly_spoof = crn_compile_poly(spoof_rxns)
    pr_spoof = crn_eval_full_probes(poly_spoof, seed=content_seed("CRN_DeadRock_PassiveDrainSpoof"), eval_equi=True)
    assert pr_spoof["C_mem"] == 0.0, f"CRN Spoof C_mem leaked: {pr_spoof}"
    assert pr_spoof["C_step_cond"] == 0.0, f"CRN Spoof C_step_cond leaked: {pr_spoof}"
    assert pr_spoof["C_equi"] == 0.0, f"CRN Spoof C_equi leaked: {pr_spoof}"
    controls.append({
        "universe": "MASS_ACTION_CRN",
        "label": "CRN_DeadRock_PassiveDrainSpoof_UncoupledZ",
        "kind": "dead_rock",
        "expected": "0.000 / 0.000 / 0.000 (despite passive C_step_rej > 0)",
        "C_mem": pr_spoof["C_mem"],
        "C_step": pr_spoof["C_step_cond"],
        "C_step_cond": pr_spoof["C_step_cond"],
        "C_step_rej_unfiltered": pr_spoof["C_step_rej"],
        "I_D_Z_given_Ydist": pr_spoof["I_D_Z_given_Ydist"],
        "C_equi": pr_spoof["C_equi"],
        "status": "PASS",
    })

    # Conserved-Species Positive Control: dX0/dt = 0 (zero degradation/crowding on X0, zero rxns)
    poly_cons = crn_compile_poly([], conserve_x0=True)
    dyn_cons = crn_eval_dynamics(poly_cons, compute_d2=True)
    pr_cons = crn_eval_full_probes(poly_cons, seed=content_seed("CRN_ConservedSpecies_X0"), eval_equi=True)
    assert abs(pr_cons["C_mem"] - 3.0) <= 1e-6, f"CRN Conserved X0 C_mem failed: {pr_cons}"
    assert pr_cons["C_step_cond"] == 0.0, f"CRN Conserved X0 C_step_cond failed: {pr_cons}"
    assert pr_cons["C_equi"] == 0.0, f"CRN Conserved X0 C_equi failed: {pr_cons}"
    assert classify_phase_v5(dyn_cons["activity"], dyn_cons["h_ic"], dyn_cons["D2_derrida"], q60, q85, CRN_FROZEN_ACT) == 1
    controls.append({
        "universe": "MASS_ACTION_CRN",
        "label": "CRN_ConservedSpecies_dX0dt_0",
        "kind": "identity",
        "expected": "3.000 / 0.000 / 0.000",
        "phase_v5": "P1_FIXED_MEM",
        "C_mem": pr_cons["C_mem"],
        "C_step": pr_cons["C_step_cond"],
        "C_step_cond": pr_cons["C_step_cond"],
        "I_D_Z_given_Ydist": pr_cons["I_D_Z_given_Ydist"],
        "C_equi": pr_cons["C_equi"],
        "status": "PASS",
    })

    # Homeostatic Mass-Action Positive Control (catalytic feedback + sink storage)
    homeo_rxns = [
        (crn_find_tmpl((), (0,)), 1),
        (crn_find_tmpl((0,), (0, 1)), 2),
        (crn_find_tmpl((0, 1), (1,)), 2),
        (crn_find_tmpl((0, 1), (2,)), 1),
    ]
    pr_homeo = crn_eval_full_probes(crn_compile_poly(homeo_rxns), seed=content_seed("CRN_Homeostatic_Feedback"), eval_equi=True)
    assert pr_homeo["C_step_cond"] >= 2.0, f"CRN Homeostatic control too low: {pr_homeo}"
    controls.append({
        "universe": "MASS_ACTION_CRN",
        "label": "CRN_Homeostatic_CatalyticFeedback",
        "kind": "positive_control",
        "expected": "C_step_cond >= 2.000",
        "C_mem": pr_homeo["C_mem"],
        "C_step": pr_homeo["C_step_cond"],
        "C_step_cond": pr_homeo["C_step_cond"],
        "C_step_rej": pr_homeo["C_step_rej"],
        "I_D_Z_given_Ydist": pr_homeo["I_D_Z_given_Ydist"],
        "C_equi": pr_homeo["C_equi"],
        "C_sum_same": pr_homeo["C_sum_same"],
        "status": "PASS",
    })

    elapsed = round(time.time() - t0, 2)
    payload = {
        "universe": "MASS_ACTION_CRN",
        "elapsed_sec": elapsed,
        "spec": {
            "n_species": 4,
            "concentration_domain": [0.0, CRN_X_MAX],
            "integrator": "adaptive clipped RK2 midpoint ODE",
            "k_deg_natural": CRN_K_DEG,
            "k_crowd_natural": CRN_K_CROWD,
            "rate_constants": list(CRN_K_VALS),
            "n_elementary_templates_order_le_2": len(CRN_TEMPLATES),
            "observable_Y": "8-bin fixed quantization of X0 on [0, 10] (m = 3.0 bits)",
            "internal_sink_Z": "[X1, X2, X3] gated by unsupervised stratified conditional Ashby MI",
            "mutation_operator": "add 1 reaction, delete 1 reaction, or step 1 rate notch (0.5 <-> 1.0 <-> 2.0)",
            "n_base": CRN_N_BASE,
            "edits_per_base": CRN_N_EDITS,
            "n_edges": CRN_N_BASE * CRN_N_EDITS,
        },
        "v5_thresholds": {
            "frozen_activity_lt": CRN_FROZEN_ACT,
            "frozen_h_ic_lt": 0.05,
            "n_active_base": len(active_d2),
            "q60_D2": round(q60, 6),
            "q85_D2": round(q85, 6),
            "active_D2_min": round(active_d2[0], 6),
            "active_D2_max": round(active_d2[-1], 6),
        },
        "law1_same_schedule_simplex": law1_crn,
        "law3_adjacency": {
            "primary_V5_Pure_Quantile_60_85": {
                "graph": graph_v5,
                "cross_formalism": cross_v5,
            },
            "sensitivity_V5_act001": {
                "q60_D2": round(q60_01, 6),
                "q85_D2": round(q85_01, 6),
                "graph": graph_v5_01,
                "cross_formalism": cross_v5_01,
            },
            "secondary_fixed_threshold": {
                "graph": graph_fix,
                "cross_formalism": cross_fix,
            },
        },
        "g3a_memory_trap_continuous_chemistry": g3a_payload,
        "controls": controls,
    }
    return payload, controls, graph_v5["L_matrix"]


# =============================================================================
# Markdown Report Generator (100% Generated Directly from Executed JSON!)
# =============================================================================

def write_markdown_summary(data: Dict[str, Any]) -> str:
    sk = data["SK_COMBINATORS"]
    crn = data["MASS_ACTION_CRN"]
    lines: List[str] = [
        "# Gate 4 Workstream G4-2: Two Truly Alien Non-Lattice Formalisms",
        "",
        f"- **Master Seed:** `{data['metadata']['master_seed']}`",
        f"- **Python / Platform:** `{data['metadata']['python_version']}` / `{data['metadata']['platform']}`",
        f"- **Total Wall-Clock Runtime:** `{data['metadata']['total_elapsed_sec']}s` ({data['metadata']['n_workers']} CPUs)",
        "",
        "## 1. Dead-Rock 0.000-Bit & Positive Control Sanity Audit",
        "",
        "| Universe | Control | Kind | `C_mem` (b) | `C_step_cond` (b) | `I(D;Z\\|Y)` (b) | `C_equi` (b) | Status |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for c in data["dead_rock_checks"]:
        lines.append(
            f"| {c['universe']} | `{c['label']}` | {c['kind']} | "
            f"{c['C_mem']:.4f} | {c['C_step_cond']:.4f} | {c['I_D_Z_given_Ydist']:.4f} | {c['C_equi']:.4f} | **{c['status']}** |"
        )

    # Universe A: SK_COMBINATORS
    sk_g = sk["primary_V5_Pure_Quantile_60_85"]["graph"]
    sk_b = sk_g["two_feature_bifurcation"]
    lines.extend([
        "",
        "## 2. Universe A — `SK_COMBINATORS` (Pure Symbolic Term Rewriting)",
        "",
        f"- **Ensemble:** `{sk['spec']['n_base']}` diverse pure `{{S, K, I}}` ASTs (`5..9` leaves) x `{sk['spec']['edits_per_base']}` exact 1-leaf edits = **`{sk['spec']['n_edges']}` directed 1-edit edges** (`{sk['elapsed_sec']}s`).",
        f"- **V5 Quantile Calibration:** `n_active = {sk['v5_thresholds']['n_active_base']}`, `q60(D2) = {sk['v5_thresholds']['q60_D2']:.4f}`, `q85(D2) = {sk['v5_thresholds']['q85_D2']:.4f}`.",
        f"- **Base Phase Counts (V5):** `{sk_g['phase_counts_base']}`.",
        f"- **Self-Loop Diagonal Lift:** mean `{sk_g['mean_diag_lift']:+.4f}` vs marginal-preserving null `{sk_g['marginal_preserving_null']['null_mean_diag_lift']:+.4f}` (`p = {sk_g['marginal_preserving_null']['p_diag_lift_gt_null']:.4f}`).",
        f"- **2-Feature Bifurcation (V5):**",
        f"  - `P3 -> P4 = {sk_b['L_P3_to_P4']:+.4f}`, `P4 -> P3 = {sk_b['L_P4_to_P3']:+.4f}` (mean `{sk_b['P3_P4_mean_lift']:+.4f}`, both > 0: **`{sk_b['P3_P4_both_positive']}`**, null `p = {sk_g['marginal_preserving_null']['p_P3_P4_gt_null']:.4f}`)",
        f"  - `P1` Chasm: `P1->P3 = {sk_b['L_P1_to_P3']:+.4f}`, `P3->P1 = {sk_b['L_P3_to_P1']:+.4f}`, `P1->P4 = {sk_b['L_P1_to_P4']:+.4f}`, `P4->P1 = {sk_b['L_P4_to_P1']:+.4f}` (mean `{sk_b['P1_chasm_mean_lift']:+.4f}`, all < 0: **`{sk_b['P1_chasm_all_negative']}`**, null `p = {sk_g['marginal_preserving_null']['p_P1_chasm_lt_null']:.4f}`)",
        f"- **LAW-1 Same-Schedule Check (360 base SK):** `max(C_mem_same + C_step_cond) = {sk['law1_same_schedule_check']['max_C_sum_same']:.4f}b`, violations `> 3.0824b`: **`{sk['law1_same_schedule_check']['violations_gt_3_0824']}`**.",
        "",
        "### `SK_COMBINATORS` Cross-Formalism Lift Correlations (`V5_Pure_Quantile_60_85`)",
        "",
        "| Pair | 5x5 Off-Diag `r` (20) | `rho` (20) | Mantel `p` (120) | Beyond-1D Partial `r` (20) | Partial `p` | `{P1..P4}` Core `r` (12) | Core `rho` (12) | Core Mantel `p` (24) | Core Partial `r` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pair, c in sk["primary_V5_Pure_Quantile_60_85"]["cross_formalism"].items():
        o20 = c["off_diag_20"]
        c12 = c["core_P1_P4_12"]
        lines.append(
            f"| `{pair}` | {o20['pearson_r']:+.4f} | {o20['spearman_rho']:+.4f} | {o20['p_mantel_r']:.4f} | "
            f"{o20['beyond_1d_walk']['partial_r']:+.4f} | {o20['beyond_1d_walk']['p_perm_partial_greater']:.4f} | "
            f"{c12['pearson_r']:+.4f} | {c12['spearman_rho']:+.4f} | {c12['p_mantel_r']:.4f} | {c12['beyond_1d_walk']['partial_r']:+.4f} |"
        )

    # Universe B: MASS_ACTION_CRN
    crn_g = crn["law3_adjacency"]["primary_V5_Pure_Quantile_60_85"]["graph"]
    crn_b = crn_g["two_feature_bifurcation"]
    l1 = crn["law1_same_schedule_simplex"]
    g3 = crn["g3a_memory_trap_continuous_chemistry"]
    p0_a = g3["arms"]["P0"]
    p1_a = g3["arms"]["P1"]
    rs_a = g3["arms"]["P1_RESET"]
    cmp_01 = g3["comparisons"]["P0_vs_P1"]
    cmp_r1 = g3["comparisons"]["P1_RESET_vs_P1"]
    er_150 = g3["pre_hit_memory_erasure_init_Cmem_le_150"]
    er_all = g3["pre_hit_memory_erasure_all_P1"]

    lines.extend([
        "",
        "## 3. Universe B — `MASS_ACTION_CRN` (Continuous Mass-Action Chemical Reaction Networks)",
        "",
        f"- **Ensemble:** `{crn['spec']['n_base']}` diverse 4-species mass-action CRNs x `{crn['spec']['edits_per_base']}` exact 1-edit chemical mutations = **`{crn['spec']['n_edges']}` directed 1-edit edges** (`{crn['elapsed_sec']}s` total incl. G3-A).",
        f"- **V5 Quantile Calibration:** `n_active = {crn['v5_thresholds']['n_active_base']}`, `q60(D2) = {crn['v5_thresholds']['q60_D2']:.4f}`, `q85(D2) = {crn['v5_thresholds']['q85_D2']:.4f}`.",
        f"- **Base Phase Counts (V5):** `{crn_g['phase_counts_base']}`.",
        "",
        "### B.1 `LAW-1` Same-Schedule Capacity Simplex",
        "",
        f"- **Audited CRNs:** `{l1['n_total_audited']}` (`{l1['n_base_random']}` random base + `{l1['n_evolved_ea_endpoints']}` evolved EA endpoints; max evolved `C_step_cond = {l1['evolved_max_C_step_cond']:.4f}b`).",
        f"- **`max(C_mem_same + C_step_cond)`:** **`{l1['overall_max_C_sum_same']:.4f}b`** (base max `{l1['base_max_C_sum_same']:.4f}b`, evolved max `{l1['evolved_max_C_sum_same']:.4f}b`).",
        f"- **Simplex Violations `> 3.0824b`:** **`{l1['violations_gt_3_0824']} / {l1['n_total_audited']}`** (violations `> 3.0000b`: `{l1['violations_gt_3_0000']}`).",
        f"- **Tradeoff Correlation (evolved frontier):** Spearman `rho = {l1['tradeoff_spearman_evolved_only']['rho']:+.4f}` (`p = {l1['tradeoff_spearman_evolved_only']['p_two_sided']:.4f}`).",
        "",
        "### B.2 `LAW-3` Chemical Adjacency & Cross-Formalism Lift Correlations (`V5_Pure_Quantile_60_85`)",
        "",
        f"- **Self-Loop Diagonal Lift:** mean `{crn_g['mean_diag_lift']:+.4f}` vs marginal-preserving null `{crn_g['marginal_preserving_null']['null_mean_diag_lift']:+.4f}` (`p = {crn_g['marginal_preserving_null']['p_diag_lift_gt_null']:.4f}`).",
        f"- **2-Feature Bifurcation (V5):**",
        f"  - `P3 -> P4 = {crn_b['L_P3_to_P4']:+.4f}`, `P4 -> P3 = {crn_b['L_P4_to_P3']:+.4f}` (mean `{crn_b['P3_P4_mean_lift']:+.4f}`, both > 0: **`{crn_b['P3_P4_both_positive']}`**, null `p = {crn_g['marginal_preserving_null']['p_P3_P4_gt_null']:.4f}`)",
        f"  - `P1` Chasm: `P1->P3 = {crn_b['L_P1_to_P3']:+.4f}`, `P3->P1 = {crn_b['L_P3_to_P1']:+.4f}`, `P1->P4 = {crn_b['L_P1_to_P4']:+.4f}`, `P4->P1 = {crn_b['L_P4_to_P1']:+.4f}` (mean `{crn_b['P1_chasm_mean_lift']:+.4f}`, all < 0: **`{crn_b['P1_chasm_all_negative']}`**, null `p = {crn_g['marginal_preserving_null']['p_P1_chasm_lt_null']:.4f}`)",
        "",
        "| Pair | 5x5 Off-Diag `r` (20) | `rho` (20) | Mantel `p` (120) | Beyond-1D Partial `r` (20) | Partial `p` | `{P1..P4}` Core `r` (12) | Core `rho` (12) | Core Mantel `p` (24) | Core Partial `r` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pair, c in crn["law3_adjacency"]["primary_V5_Pure_Quantile_60_85"]["cross_formalism"].items():
        o20 = c["off_diag_20"]
        c12 = c["core_P1_P4_12"]
        lines.append(
            f"| `{pair}` | {o20['pearson_r']:+.4f} | {o20['spearman_rho']:+.4f} | {o20['p_mantel_r']:.4f} | "
            f"{o20['beyond_1d_walk']['partial_r']:+.4f} | {o20['beyond_1d_walk']['p_perm_partial_greater']:.4f} | "
            f"{c12['pearson_r']:+.4f} | {c12['spearman_rho']:+.4f} | {c12['p_mantel_r']:.4f} | {c12['beyond_1d_walk']['partial_r']:+.4f} |"
        )

    lines.extend([
        "",
        "### B.3 `G3-A` Local-Latch Memory Trap in Continuous Chemistry (`(1+1)-EA`, `F = C_step_cond >= 0.75b`, `B = 50`)",
        "",
        f"- **Unbiased Screening:** Screened `{g3['spec']['total_random_CRNs_screened']}` uniform-random CRNs -> found `{g3['spec']['natural_P1_found']}` natural locked `P1` CRNs (`C_mem >= 0.50b`, `C_step_cond <= 0.05b`, `activity < 0.005`).",
        "",
        "| Arm | Runs | Mean `init_C_mem` | Mean `init_n_rxns` | Hits `>= 0.75b` | Hit Rate (95% CI) | Mean Censored Steps | Mean Final `C_step_cond` |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
        f"| `P0` (neutral) | {p0_a['n_runs']} | {p0_a['mean_init_C_mem']:.3f} | {p0_a['mean_init_n_rxns']:.2f} | {p0_a['hits']}/{p0_a['n_runs']} | {p0_a['hit_rate']:.3f} `[{p0_a['hit_rate_ci95'][0]:.3f}, {p0_a['hit_rate_ci95'][1]:.3f}]` | {p0_a['mean_steps_censored_at_B']:.2f} | {p0_a['mean_final_C_step_cond']:.4f} |",
        f"| `P1` (locked) | {p1_a['n_runs']} | {p1_a['mean_init_C_mem']:.3f} | {p1_a['mean_init_n_rxns']:.2f} | {p1_a['hits']}/{p1_a['n_runs']} | {p1_a['hit_rate']:.3f} `[{p1_a['hit_rate_ci95'][0]:.3f}, {p1_a['hit_rate_ci95'][1]:.3f}]` | {p1_a['mean_steps_censored_at_B']:.2f} | {p1_a['mean_final_C_step_cond']:.4f} |",
        f"| `P1_RESET` (del 3 rxns) | {rs_a['n_runs']} | {rs_a['mean_init_C_mem']:.3f} | {rs_a['mean_init_n_rxns']:.2f} | {rs_a['hits']}/{rs_a['n_runs']} | {rs_a['hit_rate']:.3f} `[{rs_a['hit_rate_ci95'][0]:.3f}, {rs_a['hit_rate_ci95'][1]:.3f}]` | {rs_a['mean_steps_censored_at_B']:.2f} | {rs_a['mean_final_C_step_cond']:.4f} |",
        "",
        f"- **`P0` vs `P1`:** hit-rate diff `{cmp_01['hit_rate_diff_A_minus_B']:+.4f}` (Fisher 2-sided `p = {cmp_01['fisher_exact_hit']['p_two_sided']:.4f}`, 1-sided `p = {cmp_01['fisher_exact_hit']['p_greater']:.4f}`); censored steps diff `{cmp_01['steps_censored_diff_A_minus_B']:+.2f}` (perm `p_less = {cmp_01['steps_censored_perm_p_A_lt_B']:.4f}`, MWU `p_2s = {cmp_01['steps_censored_mwu_p_two_sided']:.4f}`); final `C_step_cond` diff `{cmp_01['final_C_step_cond_diff_A_minus_B']:+.4f}` (`p_gt = {cmp_01['final_C_step_cond_perm_p_A_gt_B']:.4f}`).",
        f"- **Paired `P1_RESET` vs `P1`:** hit-rate diff `{cmp_r1['hit_rate_diff_A_minus_B']:+.4f}` (McNemar `b10={cmp_r1['paired_mcnemar_hit']['b_10']}, c01={cmp_r1['paired_mcnemar_hit']['c_01']}, p_2s = {cmp_r1['paired_mcnemar_hit']['p_two_sided']:.4f}`); paired steps diff `{cmp_r1['paired_steps_perm']['mean_diff']:+.2f}` (`p_less = {cmp_r1['paired_steps_perm']['p_less']:.4f}`); paired final `C_step_cond` diff `{cmp_r1['paired_final_C_step_perm']['mean_diff']:+.4f}` (`p_gt = {cmp_r1['paired_final_C_step_perm']['p_greater']:.4f}`).",
        f"- **Pre-Hit Memory Erasure (strict `init_C_mem <= 1.50b`, `n = {er_150['n_runs']}`, hits `= {er_150['n_successful']}`):**",
        f"  - `>= 50%` memory drop strictly BEFORE hit: **`{er_150['succ_count_drop50_strictly_before_hit']}/{er_150['n_successful']}` (`{er_150['succ_frac_drop50_strictly_before_hit']*100:.1f}%`)**; at-or-before hit: **`{er_150['succ_count_drop50_by_hit']}/{er_150['n_successful']}` (`{er_150['succ_frac_drop50_by_hit']*100:.1f}%`)**.",
        f"  - Entered low-memory (`<= 0.05b`) strictly before hit: `{er_150['succ_count_entered_lowmem_strictly_before_hit']}/{er_150['n_successful']}` (`{er_150['succ_frac_entered_lowmem_strictly_before_hit']*100:.1f}%`); entered `P0` strictly before hit: `{er_150['succ_count_entered_P0_strictly_before_hit']}/{er_150['n_successful']}` (`{er_150['succ_frac_entered_P0_strictly_before_hit']*100:.1f}%`).",
        f"  - Mean `init_C_mem` = `{er_150['succ_mean_init_C_mem']:.3f}b` -> mean `min_C_mem` strictly before hit = `{er_150['succ_mean_min_C_mem_strictly_before_hit']:.3f}b` -> mean `C_mem` at hit = `{er_150['succ_mean_C_mem_at_hit']:.3f}b`.",
        f"  - Within-`P1` (`<= 1.50b`) depth correlation: `rho(init_C_mem, hit) = {er_150['rho_init_C_mem_vs_hit']['rho']:+.4f}` (`p = {er_150['rho_init_C_mem_vs_hit']['p_two_sided']:.4f}`), `rho(init_C_mem, steps) = {er_150['rho_init_C_mem_vs_steps']['rho']:+.4f}` (`p = {er_150['rho_init_C_mem_vs_steps']['p_two_sided']:.4f}`).",
        f"- **Pre-Hit Memory Erasure (all natural `P1`, `n = {er_all['n_runs']}`, range `{er_all['init_C_mem_range']}`):** drop50 strictly before hit = `{er_all['succ_count_drop50_strictly_before_hit']}/{er_all['n_successful']}` (`{er_all['succ_frac_drop50_strictly_before_hit']*100:.1f}%`), at-or-before hit = `{er_all['succ_count_drop50_by_hit']}/{er_all['n_successful']}` (`{er_all['succ_frac_drop50_by_hit']*100:.1f}%`).",
        "",
    ])
    return "\n".join(lines)


# =============================================================================
# Main Execution Entrypoint
# =============================================================================

def main() -> None:
    t_start = time.time()
    print(f"[G4-2 Alien Formalisms] Starting with seed={MASTER_SEED}, workers={N_WORKERS}")

    # Load ONLY Gate 1 (ECA, KBN, TM) & Gate 2 (NEURAL) L_matrix entries
    with open(GATE1_RESULTS_PATH, "r", encoding="utf-8") as f:
        g1 = json.load(f)
    with open(GATE2_RESULTS_PATH, "r", encoding="utf-8") as f:
        g2 = json.load(f)

    ref_L: Dict[str, List[List[float]]] = {
        "ECA": g1["target1"]["graphs"]["ECA"]["L_matrix"],
        "KBN": g1["target1"]["graphs"]["KBN"]["L_matrix"],
        "TM": g1["target1"]["graphs"]["TM"]["L_matrix"],
        "NEURAL": g2["EXP_N3"]["N3_A_random_4bit_ensemble"]["primary_scale_free_quantile_V5"]["graph"]["L_matrix"],
    }

    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        print("[1/2] Running Universe A: SK_COMBINATORS (pure {S, K, I} term rewriting)...")
        sk_payload, sk_controls, L_sk = run_sk_combinators(pool, ref_L)
        print(
            f"      SK_COMBINATORS done in {sk_payload['elapsed_sec']}s | "
            f"phases={sk_payload['primary_V5_Pure_Quantile_60_85']['graph']['phase_counts_base']}"
        )

        print("[2/2] Running Universe B: MASS_ACTION_CRN (continuous mass-action ODE chemistry)...")
        ref_L_with_sk = {**ref_L, "SK_COMBINATORS": L_sk}
        crn_payload, crn_controls, L_crn = run_mass_action_crn(pool, ref_L_with_sk)
        print(
            f"      MASS_ACTION_CRN done in {crn_payload['elapsed_sec']}s | "
            f"phases={crn_payload['law3_adjacency']['primary_V5_Pure_Quantile_60_85']['graph']['phase_counts_base']}"
        )

    # Also add SK_vs_MASS_ACTION_CRN symmetrically into SK_COMBINATORS cross_formalism!
    sk_payload["primary_V5_Pure_Quantile_60_85"]["cross_formalism"]["SK_vs_MASS_ACTION_CRN"] = compare_lift_matrices(
        L_sk, L_crn, n_perm=5000, seed=MASTER_SEED + 2900
    )
    sk_payload["secondary_fixed_threshold"]["cross_formalism"]["SK_vs_MASS_ACTION_CRN"] = compare_lift_matrices(
        sk_payload["secondary_fixed_threshold"]["graph"]["L_matrix"],
        crn_payload["law3_adjacency"]["secondary_fixed_threshold"]["graph"]["L_matrix"],
        n_perm=5000,
        seed=MASTER_SEED + 2950,
    )

    total_elapsed = round(time.time() - t_start, 2)
    all_controls = sk_controls + crn_controls

    final_data: Dict[str, Any] = {
        "metadata": {
            "workstream": "G4-2_Alien_Non_Lattice_Formalisms",
            "division": "div1_cartography",
            "master_seed": MASTER_SEED,
            "n_workers": N_WORKERS,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "total_elapsed_sec": total_elapsed,
            "epistemic_isolation": "Read ONLY Gate 1 (ECA, KBN, TM) and Gate 2 (NEURAL) L_matrix entries.",
        },
        "dead_rock_checks": all_controls,
        "SK_COMBINATORS": sk_payload,
        "MASS_ACTION_CRN": crn_payload,
    }

    assert_finite_json(final_data)
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(final_data, f, indent=2, sort_keys=True, allow_nan=False)

    md_text = write_markdown_summary(final_data)
    with open(OUT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(f"[G4-2 DONE] Total elapsed: {total_elapsed}s")
    print(f"  JSON -> {OUT_JSON_PATH}")
    print(f"  MD   -> {OUT_MD_PATH}")


if __name__ == "__main__":
    main()
