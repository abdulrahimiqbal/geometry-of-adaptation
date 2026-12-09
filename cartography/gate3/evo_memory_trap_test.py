#!/usr/bin/env python3
"""
Project Cartography — Division I (Formal Ocean Cartography)
Gate 3 Test G3-A: The Prospective "Memory Trap" in Directed Evolution
Across 4 Alien Discrete Universes

Universes (all evaluated under identical Gate 2/3 upgraded probes):
  1. ECA           : Exhaustive 256 1D Elementary Cellular Automata on prime ring
                     L=31, T=64, exact 1-bit truth-table Hamming mutations.
  2. KBN           : Kauffman Boolean Networks (N=8, K_in=2, T=48), 32-bit truth
                     tables, exact 1-bit truth-table mutations (+ exact same-wiring control).
  3. TM            : 3-state, 2-symbol Deterministic Turing Machines on prime tape
                     L=31, T=96, exact 1-field transition mutations.
  4. THRESHOLD_NET : BRAND-NEW UNSEEN 4TH FORMALISM — Discrete 8-node signed integer
                     Threshold / Ising networks on an 8-ring (3 incoming weights:
                     left, self, right + bias, all in {-2,-1,0,+1,+2}; synchronous
                     s_i(t+1) = I[sum_j w_ij * sigma_j(t) + b_i > 0]; exact +-1
                     single-parameter edits clamped to [-2, +2]).

Mandatory Gate 2/3 Probe Upgrades:
  1. Conditional Ashby Gating: C_step_cond = min(C_step_rej, I_adj(D; Z | Y_dist)),
     stratified over Y_dist, strictly 0.000 bits if Z is constant.
  2. Exact balanced uniform background suites (8 levels x 8 balanced bgs = 64 trials,
     zero low-3-bit marginal bias, exact 50/50 marginal on every bit position).
  3. Prime ring length L=31 for ECA and TM (eliminating power-of-2 resonance).
  4. Explicit Dead-Rock 0.000-bit controls (C_mem = C_step_cond = C_equi = 0.000 exact)
     and Identity positive controls (C_mem = 3.000, C_step_cond = 0.000 exact) plus
     adversarial spoof checks across all 4 universes.
  5. 100% pure unbiased natural P0 and P1 starter pools (ZERO synthetic enrichment!),
     paired with an explicit separate 3.000-bit canonical Identity stress test across
     all 4 universes.

Zero external dependencies (Python 3.14 stdlib + repo info_metrics.py).
Fixed master seed: 20261203. Deterministic parallel execution via ProcessPoolExecutor.
"""

from __future__ import annotations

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

# Ensure workspace root is importable
THIS_DIR = Path(__file__).resolve().parent
CARTO_DIR = THIS_DIR.parent
REPO_ROOT = CARTO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from info_metrics import (
    compressed_bits,
    debiased_mutual_information,
    raw_mutual_information,
    residual_information_bits,
    shannon_entropy,
)

# ---------------------------------------------------------------------------
# Global Constants & Experimental Parameters
# ---------------------------------------------------------------------------

MASTER_SEED = 20261203
N_PERM = 30
N_STAT_PERM = 10_000
N_WORKERS = min(8, os.cpu_count() or 8)

PHASES = [
    "P0_TRIVIAL",
    "P1_FIXED_MEM",
    "P2_PERIODIC",
    "P3_COMPLEX",
    "P4_CHAOTIC",
]

# Target & starter thresholds (identical across all 4 universes)
PRIMARY_TARGET_BITS = 0.75
SECONDARY_DYN_ACT = 0.05
SECONDARY_DYN_BITS = 0.50
P0_MEM_MAX = 0.05
P1_MEM_MIN = 0.50
STARTER_STEP_MAX = 0.05

# Evolution budgets & run counts (>= 60 independent runs per arm per universe!)
ECA_BUDGET = 25
ECA_RUNS = 120
ECA_MELT_CAP = 8
ECA_ZERO_K = 3

KBN_BUDGET = 60
KBN_RUNS = 64
KBN_MELT_CAP = 15
KBN_ZERO_K = 5

TM_BUDGET = 60
TM_RUNS = 64
TM_MELT_CAP = 15
TM_ZERO_K = 4

TH_BUDGET = 60
TH_RUNS = 64
TH_MELT_CAP = 15
TH_ZERO_WEIGHTS = 4  # Zero 4 random non-zero weights/biases to 0 (cost = exact sum |w| single-unit edits inside B)

IDENTITY_STRESS_RUNS = 24  # Separate 3.000-bit canonical Identity stress test per universe

# Ring geometry constants
L_PRIME = 31
MASK31 = (1 << L_PRIME) - 1
SYM_SHIFTS_31: Tuple[int, ...] = (3, 28, 6, 25, 9, 22, 12, 19, 15, 16)

OUT_JSON = THIS_DIR / "evo_memory_trap_results.json"
OUT_MD = THIS_DIR / "evo_memory_trap_summary.md"


# ---------------------------------------------------------------------------
# Deterministic Shared Test Suites (Exact Balanced Uniform Backgrounds)
# ---------------------------------------------------------------------------

def _make_balanced_bgs(width: int, seed: int) -> Tuple[int, ...]:
    """
    Construct 8 exact balanced backgrounds of bit-width `width`:
      - Low 3 bits (port Y=[0,1,2]) cover {0,1,2,3,4,5,6,7} EXACTLY once each.
      - Every higher bit position j in 3..width-1 has exact popcount 4 across the 8 bgs.
    Eliminates all finite-sample marginal bias on Y_base and complement Z!
    """
    rng = random.Random(seed)
    bgs = [bi for bi in range(8)]
    for bit in range(3, width):
        col = [0, 0, 0, 0, 1, 1, 1, 1]
        rng.shuffle(col)
        for i in range(8):
            if col[i]:
                bgs[i] |= (1 << bit)
    return tuple(bgs)


def _build_suites() -> Dict[str, Any]:
    bgs31 = _make_balanced_bgs(L_PRIME, MASTER_SEED + 1)
    bgs8 = _make_balanced_bgs(8, MASTER_SEED + 2)

    rng31 = random.Random(MASTER_SEED + 10)
    ics31 = tuple(rng31.randrange(1 << L_PRIME) for _ in range(16))

    rng8 = random.Random(MASTER_SEED + 11)
    ics8 = tuple(rng8.randrange(1 << 8) for _ in range(16))

    # Balanced 8 obstacle specs for L=31: 4 CW arc [7..12], 4 CCW arc [19..24]
    obs31_raw = [
        ((7, 8, 9), 0),
        ((8, 9, 10), 1),
        ((9, 10, 11), 0),
        ((10, 11, 12), 1),
        ((19, 20, 21), 0),
        ((20, 21, 22), 1),
        ((21, 22, 23), 0),
        ((22, 23, 24), 1),
    ]
    obs31 = tuple(
        (sum(1 << c for c in cells), sum(1 << c for c in cells) if val else 0)
        for cells, val in obs31_raw
    )

    # Balanced 8 obstacle specs for KBN (P_src=[0,1,2], Y_dst=[5,6,7], obstacles on {3,4})
    obs8_kbn_raw = [(3, 0), (3, 1), (4, 0), (4, 1), (3, 0), (3, 1), (4, 0), (4, 1)]
    obs8_kbn = tuple(((1 << n), (1 << n) if v else 0) for n, v in obs8_kbn_raw)

    # Balanced 8 obstacle specs for THRESHOLD_NET 8-ring:
    # P_src=[0,1,2], Y_dst=[4,5,6], obstacles on {3, 7} (zero 1-hop bypasses on 8-ring!)
    obs8_th_raw = [(3, 0), (3, 1), (7, 0), (7, 1), (3, 0), (3, 1), (7, 0), (7, 1)]
    obs8_th = tuple(((1 << n), (1 << n) if v else 0) for n, v in obs8_th_raw)

    rng_cb = random.Random(MASTER_SEED + 99)

    def _lz_bounds(n_bits: int) -> Tuple[float, float]:
        c0 = compressed_bits("0" * n_bits)
        cr = compressed_bits("".join("1" if rng_cb.randrange(2) else "0" for _ in range(n_bits)))
        return (c0, cr)

    cb_eca = _lz_bounds(4 * 64 * L_PRIME)
    cb_8 = _lz_bounds(16 * 48 * 8)
    cb_tm = _lz_bounds(2 * 96 * L_PRIME)

    return {
        "bgs31": bgs31,
        "bgs8": bgs8,
        "ics31": ics31,
        "ics8": ics8,
        "obs31": obs31,
        "obs8_kbn": obs8_kbn,
        "obs8_th": obs8_th,
        "cb_eca": cb_eca,
        "cb_8": cb_8,
        "cb_tm": cb_tm,
    }


SUITE = _build_suites()


# ---------------------------------------------------------------------------
# Core Information-Theoretic & Objective Phase Utilities
# ---------------------------------------------------------------------------

def content_seed(tag: str) -> int:
    """Deterministic, evaluation-order-independent seed from canonical genome tag."""
    return (zlib.crc32(tag.encode("ascii")) ^ MASTER_SEED) & 0x7FFFFFFF


def classify_phase(h_ic: float, activity: float, d2_derrida: float, d4_lz_ratio: float) -> str:
    """
    Exact Gate 1/2/3 objective 5-phase dynamical classifier across all 4 universes:
      - P0_TRIVIAL:   activity < 0.01 and H_ic < 0.05
      - P1_FIXED_MEM: activity < 0.01 and H_ic >= 0.05
      - P4_CHAOTIC:   activity >= 0.01 and (D2 >= 0.55 or D4 >= 0.72)
      - P2_PERIODIC:  activity >= 0.01 and D2 < 0.35 and D4 < 0.55
      - P3_COMPLEX:   remaining active systems
    """
    if activity < 0.01:
        if h_ic < 0.05:
            return "P0_TRIVIAL"
        return "P1_FIXED_MEM"
    if d2_derrida >= 0.55 or d4_lz_ratio >= 0.72:
        return "P4_CHAOTIC"
    if d2_derrida < 0.35 and d4_lz_ratio < 0.55:
        return "P2_PERIODIC"
    return "P3_COMPLEX"


def cmi_debiased(
    d_lbls: Sequence[int],
    y_vals: Sequence[int],
    z_vals: Sequence[int],
    n_perm: int = N_PERM,
    seed: int = 1,
) -> float:
    """
    Debiased Conditional Mutual Information I_adj(D; Z | Y_dist):
      sum_y P(Y=y) * I_adj(D; Z | Y=y).
    Strictly 0.0 whenever Z is constant globally or within every Y stratum.
    """
    n = len(d_lbls)
    if n == 0 or len(set(z_vals)) <= 1:
        return 0.0
    strata: Dict[int, Tuple[List[int], List[int]]] = {}
    for d, y, z in zip(d_lbls, y_vals, z_vals):
        if y not in strata:
            strata[y] = ([], [])
        strata[y][0].append(d)
        strata[y][1].append(z)
    total = 0.0
    for idx, (_y, (ds, zs)) in enumerate(sorted(strata.items())):
        if len(ds) < 4 or len(set(ds)) <= 1 or len(set(zs)) <= 1:
            continue
        total += (len(ds) / n) * debiased_mutual_information(
            ds, zs, n_perm=n_perm, seed=seed + idx * 17
        )
    return max(0.0, total)


def _cmi_raw_upper_bound(
    d_lbls: Sequence[int],
    y_vals: Sequence[int],
    z_vals: Sequence[int],
) -> float:
    """Exact upper bound on cmi_debiased(D; Z | Y) using raw_mutual_information per stratum."""
    n = len(d_lbls)
    if n == 0 or len(set(z_vals)) <= 1:
        return 0.0
    strata: Dict[int, Tuple[List[int], List[int]]] = {}
    for d, y, z in zip(d_lbls, y_vals, z_vals):
        if y not in strata:
            strata[y] = ([], [])
        strata[y][0].append(d)
        strata[y][1].append(z)
    total = 0.0
    for _y, (ds, zs) in strata.items():
        if len(ds) < 4 or len(set(ds)) <= 1 or len(set(zs)) <= 1:
            continue
        total += (len(ds) / n) * raw_mutual_information(ds, zs)
    return total


def max_cmi_debiased_pruned(
    d_lbls: Sequence[int],
    y_vals: Sequence[int],
    candidates: Sequence[Tuple[int, Sequence[int]]],
    rej_cap: float,
    n_perm: int = N_PERM,
) -> float:
    """
    Exact branch-and-bound computation of min(rej_cap, max_c cmi_debiased(D; Z_c | Y_dist)).
    BIT-FOR-BIT IDENTICAL to exhaustively evaluating all candidates with deterministic seeds.
    """
    if rej_cap <= 1e-12:
        return 0.0
    scored: List[Tuple[float, int, Sequence[int]]] = []
    for cand_seed, z_vals in candidates:
        ub = _cmi_raw_upper_bound(d_lbls, y_vals, z_vals)
        if ub > 1e-12:
            scored.append((ub, cand_seed, z_vals))
    if not scored:
        return 0.0
    scored.sort(key=lambda x: x[0], reverse=True)
    best = 0.0
    for ub, cand_seed, z_vals in scored:
        if ub <= best + 1e-12:
            break
        val = cmi_debiased(d_lbls, y_vals, z_vals, n_perm=n_perm, seed=cand_seed)
        if val > best:
            best = val
            if best >= rej_cap - 1e-12:
                break
    return best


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


# ---------------------------------------------------------------------------
# Pure-Python Statistical Utilities (Exact Fisher, McNemar, Permutations, MWU)
# ---------------------------------------------------------------------------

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
    n_perm: int = N_STAT_PERM,
    seed: int = 101,
) -> Dict[str, float]:
    rho = spearman_rho(xs, ys)
    if len(xs) < 3 or len(set(xs)) <= 1 or len(set(ys)) <= 1:
        return {"rho": rho, "p_two_sided": 1.0, "p_less": 1.0, "p_greater": 1.0}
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
        "rho": rho,
        "p_two_sided": (ge_abs + 1) / (n_perm + 1),
        "p_less": (le_obs + 1) / (n_perm + 1),
        "p_greater": (ge_obs + 1) / (n_perm + 1),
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
        "p_greater": min(1.0, p_greater),
        "p_less": min(1.0, p_less),
        "p_two_sided": min(1.0, p_two),
        "odds_ratio_ha": odds_ratio,
    }


def mcnemar_exact(b_10: int, c_01: int) -> Dict[str, float]:
    n = b_10 + c_01
    if n == 0:
        return {"b_10": b_10, "c_01": c_01, "p_greater": 1.0, "p_two_sided": 1.0}
    denom = float(1 << n)
    p_greater = sum(math.comb(n, k) for k in range(b_10, n + 1)) / denom
    m = min(b_10, c_01)
    p_two = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, m + 1)) / denom)
    return {
        "b_10": b_10,
        "c_01": c_01,
        "p_greater": min(1.0, p_greater),
        "p_two_sided": min(1.0, p_two),
    }


def two_sample_perm_and_mwu(
    xs: Sequence[float],
    ys: Sequence[float],
    n_perm: int = N_STAT_PERM,
    seed: int = 202,
) -> Dict[str, float]:
    nx, ny = len(xs), len(ys)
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
            "p_mwu_greater": 1.0,
        }
    obs_diff = mean_val(xs) - mean_val(ys)
    pooled = list(xs) + list(ys)
    ranks = _avg_ranks(pooled)
    r_x_obs = sum(ranks[:nx])
    u_x_obs = r_x_obs - nx * (nx + 1) / 2.0
    rb = 2.0 * u_x_obs / (nx * ny) - 1.0

    rng = random.Random(seed)
    idx_all = list(range(nx + ny))
    ge_abs_d = ge_d = le_d = 0
    ge_abs_u = ge_u = le_u = 0
    mean_u = nx * ny / 2.0
    dev_u_obs = abs(u_x_obs - mean_u)
    total_sum = sum(pooled)
    for _ in range(n_perm):
        rng.shuffle(idx_all)
        sx = sum(pooled[i] for i in idx_all[:nx])
        sy = total_sum - sx
        d = (sx / nx) - (sy / ny)
        if abs(d) >= abs(obs_diff) - 1e-12:
            ge_abs_d += 1
        if d >= obs_diff - 1e-12:
            ge_d += 1
        if d <= obs_diff + 1e-12:
            le_d += 1

        rx = sum(ranks[i] for i in idx_all[:nx])
        ux = rx - nx * (nx + 1) / 2.0
        if abs(ux - mean_u) >= dev_u_obs - 1e-12:
            ge_abs_u += 1
        if ux >= u_x_obs - 1e-12:
            ge_u += 1
        if ux <= u_x_obs + 1e-12:
            le_u += 1

    return {
        "diff_mean": obs_diff,
        "p_diff_two_sided": (ge_abs_d + 1) / (n_perm + 1),
        "p_diff_greater": (ge_d + 1) / (n_perm + 1),
        "p_diff_less": (le_d + 1) / (n_perm + 1),
        "mwu_u": u_x_obs,
        "rank_biserial": rb,
        "p_mwu_two_sided": (ge_abs_u + 1) / (n_perm + 1),
        "p_mwu_less": (le_u + 1) / (n_perm + 1),
        "p_mwu_greater": (ge_u + 1) / (n_perm + 1),
    }


def paired_sign_perm_test(
    xs: Sequence[float],
    ys: Sequence[float],
    n_perm: int = N_STAT_PERM,
    seed: int = 303,
) -> Dict[str, float]:
    diffs = [a - b for a, b in zip(xs, ys)]
    n = len(diffs)
    if n == 0:
        return {"mean_diff": 0.0, "p_two_sided": 1.0, "p_greater": 1.0, "p_less": 1.0}
    obs = sum(diffs) / n
    rng = random.Random(seed)
    ge_abs = ge_o = le_o = 0
    for _ in range(n_perm):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs) / n
        if abs(s) >= abs(obs) - 1e-12:
            ge_abs += 1
        if s >= obs - 1e-12:
            ge_o += 1
        if s <= obs + 1e-12:
            le_o += 1
    return {
        "mean_diff": obs,
        "p_two_sided": (ge_abs + 1) / (n_perm + 1),
        "p_greater": (ge_o + 1) / (n_perm + 1),
        "p_less": (le_o + 1) / (n_perm + 1),
    }


def bootstrap_ci(vals: Sequence[float], n_boot: int = 2000, seed: int = 404) -> Tuple[float, float]:
    n = len(vals)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = [sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return (means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))])


# ---------------------------------------------------------------------------
# Universe 1: ECA (Prime Ring L=31, T=64, 8-bit Truth Table, 256 Exhaustive)
# ---------------------------------------------------------------------------

def eca_step_31(s: int, active_terms: Tuple[int, ...]) -> int:
    left = ((s << 1) & MASK31) | (s >> 30)
    right = (s >> 1) | ((s & 1) << 30)
    nl = (~left) & MASK31
    nc = (~s) & MASK31
    nr = (~right) & MASK31
    out = 0
    for p in active_terms:
        out |= (left if (p & 4) else nl) & (s if (p & 2) else nc) & (right if (p & 1) else nr)
    return out


def eval_eca_full(rule: int) -> Dict[str, Any]:
    T = 64
    t_mid = 32
    read_ts = (58, 61, 64)
    active_terms = tuple(p for p in range(8) if (rule >> p) & 1)
    ics = SUITE["ics31"]
    bgs = SUITE["bgs31"]
    obs = SUITE["obs31"]
    cb_c, cb_r = SUITE["cb_eca"]
    base_seed = content_seed(f"ECA:{rule}")

    end_states: List[int] = []
    d2_vals: List[float] = []
    act_sum = 0.0
    rows_lz: List[str] = []
    for i, s0 in enumerate(ics):
        s = s0
        sp = s0 ^ (1 << (i % L_PRIME))
        for t in range(1, T + 1):
            if i < 4:
                rows_lz.append(f"{s:031b}")
            sn = eca_step_31(s, active_terms)
            if t > 48:
                act_sum += (sn ^ s).bit_count() / float(L_PRIME)
            s = sn
            if t <= t_mid:
                sp = eca_step_31(sp, active_terms)
                if t == t_mid:
                    d2_vals.append(min(1.0, (s ^ sp).bit_count() / (L_PRIME / 2.0)))
        end_states.append(s)

    h_ic = shannon_entropy(end_states)
    activity = act_sum / (16 * 16)
    d2_derrida = sum(d2_vals) / len(d2_vals)
    cb_st = compressed_bits("".join(rows_lz))
    d4_lz_ratio = max(0.0, min(1.0, (cb_st - cb_c) / max(1.0, cb_r - cb_c)))
    phase = classify_phase(h_ic, activity, d2_derrida, d4_lz_ratio)

    k_lbls: List[int] = []
    y_mem = {t: [] for t in read_ts}
    for k in range(8):
        for bg in bgs:
            k_lbls.append(k)
            s = (bg & ~7) | k
            for t in range(1, T + 1):
                s = eca_step_31(s, active_terms)
                if t in y_mem:
                    y_mem[t].append(s & 7)
    c_mem = min(
        debiased_mutual_information(k_lbls, y_mem[t], n_perm=N_PERM, seed=base_seed + 100 + idx)
        for idx, t in enumerate(read_ts)
    )

    base_s = {t: [] for t in read_ts}
    for bg in bgs:
        s = bg
        for t in range(1, T + 1):
            s = eca_step_31(s, active_terms)
            if t in base_s:
                base_s[t].append(s)

    d_lbls: List[int] = []
    y_dist = {t: [] for t in read_ts}
    y_base = {t: [] for t in read_ts}
    zs = {t: {sh: [] for sh in SYM_SHIFTS_31} for t in read_ts}
    dzs = {t: {sh: [] for sh in SYM_SHIFTS_31} for t in read_ts}
    for d in range(8):
        for bi, bg in enumerate(bgs):
            d_lbls.append(d)
            s = (bg & ~7) | d
            for t in range(1, T + 1):
                s = eca_step_31(s, active_terms)
                if t in (16, 32):
                    s = (s & ~7) | d
                if t in y_dist:
                    sb = base_s[t][bi]
                    y_dist[t].append(s & 7)
                    y_base[t].append(sb & 7)
                    for sh in SYM_SHIFTS_31:
                        zs[t][sh].append((s >> sh) & 7)
                        dzs[t][sh].append(((s ^ sb) >> sh) & 7)

    c_step_cond_vals: List[float] = []
    rej_vals: List[float] = []
    cidz_vals: List[float] = []
    for idx, t in enumerate(read_ts):
        err_d = [float((a ^ b).bit_count()) for a, b in zip(y_dist[t], y_base[t])]
        err_o = [float((d ^ b).bit_count()) for d, b in zip(d_lbls, y_base[t])]
        rej = residual_information_bits([0.0] * 64, err_d, err_o, n_bins=8)
        cands: List[Tuple[int, Sequence[int]]] = []
        for si, sh in enumerate(SYM_SHIFTS_31):
            cands.append((base_seed + 1000 + idx * 100 + si * 2, zs[t][sh]))
            cands.append((base_seed + 1000 + idx * 100 + si * 2 + 1, dzs[t][sh]))
        cidz = max_cmi_debiased_pruned(d_lbls, y_dist[t], cands, rej, n_perm=N_PERM)
        rej_vals.append(rej)
        cidz_vals.append(cidz)
        c_step_cond_vals.append(min(rej, cidz))
    c_step_cond = sum(c_step_cond_vals) / len(c_step_cond_vals)

    s_lbls: List[int] = []
    y_dst = {t: [] for t in read_ts}
    for cue in range(8):
        for oi, bg in enumerate(bgs):
            m, v = obs[oi]
            s_lbls.append(cue)
            s = (bg & ~7) | cue
            s = (s & ~m) | v
            for t in range(1, T + 1):
                s = eca_step_31(s, active_terms)
                if t % 4 == 0:
                    s = (s & ~7) | cue
                s = (s & ~m) | v
                if t in y_dst:
                    y_dst[t].append((s >> 15) & 7)
    c_equi = sum(
        debiased_mutual_information(s_lbls, y_dst[t], n_perm=N_PERM, seed=base_seed + 5000 + idx)
        for idx, t in enumerate(read_ts)
    ) / len(read_ts)

    return {
        "id": rule,
        "h_ic": h_ic,
        "activity": activity,
        "D2_derrida": d2_derrida,
        "D4_lz_ratio": d4_lz_ratio,
        "phase": phase,
        "C_mem": c_mem,
        "C_step_cond": c_step_cond,
        "C_step_rej": sum(rej_vals) / len(rej_vals),
        "C_step_cond_idz": sum(cidz_vals) / len(cidz_vals),
        "C_equi": c_equi,
    }


# ---------------------------------------------------------------------------
# Shared 8-Node 256-State LUT Probe Engine (Used by BOTH KBN & THRESHOLD_NET)
# ---------------------------------------------------------------------------

def _lut_act_hic(lut: Tuple[int, ...], T: int = 48) -> Tuple[float, float]:
    """Ultra-fast exact (activity, h_ic) without LZ compression."""
    ics = SUITE["ics8"]
    end_states: List[int] = []
    act_sum = 0.0
    for s0 in ics:
        s = s0
        for t in range(1, T + 1):
            sn = lut[s]
            if t > T - 16:
                act_sum += (sn ^ s).bit_count() / 8.0
            s = sn
        end_states.append(s)
    return act_sum / 256.0, shannon_entropy(end_states)


def _lut_phase(lut: Tuple[int, ...], T: int = 48) -> Tuple[str, float, float, float, float]:
    ics = SUITE["ics8"]
    cb_c, cb_r = SUITE["cb_8"]
    t_mid = T // 2
    end_states: List[int] = []
    d2_vals: List[float] = []
    act_sum = 0.0
    rows_lz: List[str] = []
    for i, s0 in enumerate(ics):
        s = s0
        sp = s0 ^ (1 << (i % 8))
        for t in range(1, T + 1):
            rows_lz.append(f"{s:08b}")
            sn = lut[s]
            if t > T - 16:
                act_sum += (sn ^ s).bit_count() / 8.0
            s = sn
            if t <= t_mid:
                sp = lut[sp]
                if t == t_mid:
                    d2_vals.append(min(1.0, (s ^ sp).bit_count() / 4.0))
        end_states.append(s)
    h_ic = shannon_entropy(end_states)
    activity = act_sum / 256.0
    d2 = sum(d2_vals) / len(d2_vals)
    cb_st = compressed_bits("".join(rows_lz))
    d4 = max(0.0, min(1.0, (cb_st - cb_c) / max(1.0, cb_r - cb_c)))
    return classify_phase(h_ic, activity, d2, d4), h_ic, activity, d2, d4


def _lut_c_mem(lut: Tuple[int, ...], base_seed: int, T: int = 48) -> float:
    bgs = SUITE["bgs8"]
    read_ts = (T - 6, T - 3, T)
    k_lbls: List[int] = []
    y_mem = {t: [] for t in read_ts}
    for k in range(8):
        for bg in bgs:
            k_lbls.append(k)
            s = (bg & ~7) | k
            for t in range(1, T + 1):
                s = lut[s]
                if t in y_mem:
                    y_mem[t].append(s & 7)
    return min(
        debiased_mutual_information(k_lbls, y_mem[t], n_perm=N_PERM, seed=base_seed + 100 + idx)
        for idx, t in enumerate(read_ts)
    )


def _lut_c_step_cond(
    lut: Tuple[int, ...],
    base_seed: int,
    T: int = 48,
) -> Tuple[float, float, float]:
    bgs = SUITE["bgs8"]
    read_ts = (T - 6, T - 3, T)
    reinj = (T // 4, T // 2)

    base_s = {t: [] for t in read_ts}
    for bg in bgs:
        s = bg
        for t in range(1, T + 1):
            s = lut[s]
            if t in base_s:
                base_s[t].append(s)

    d_lbls: List[int] = []
    y_dist = {t: [] for t in read_ts}
    y_base = {t: [] for t in read_ts}
    za = {t: [] for t in read_ts}
    zb = {t: [] for t in read_ts}
    zall = {t: [] for t in read_ts}
    dza = {t: [] for t in read_ts}
    dzb = {t: [] for t in read_ts}
    dzall = {t: [] for t in read_ts}

    for d in range(8):
        for bi, bg in enumerate(bgs):
            d_lbls.append(d)
            s = (bg & ~7) | d
            for t in range(1, T + 1):
                s = lut[s]
                if t in reinj:
                    s = (s & ~7) | d
                if t in y_dist:
                    sb = base_s[t][bi]
                    y_dist[t].append(s & 7)
                    y_base[t].append(sb & 7)
                    za[t].append((s >> 3) & 7)
                    zb[t].append((s >> 5) & 7)
                    zall[t].append(s >> 3)
                    dza[t].append(((s ^ sb) >> 3) & 7)
                    dzb[t].append(((s ^ sb) >> 5) & 7)
                    dzall[t].append((s ^ sb) >> 3)

    cs_vals: List[float] = []
    rej_vals: List[float] = []
    cidz_vals: List[float] = []
    for idx, t in enumerate(read_ts):
        err_d = [float((a ^ b).bit_count()) for a, b in zip(y_dist[t], y_base[t])]
        err_o = [float((d ^ b).bit_count()) for d, b in zip(d_lbls, y_base[t])]
        rej = residual_information_bits([0.0] * 64, err_d, err_o, n_bins=8)
        cands = (
            (base_seed + 1000 + idx * 20 + 0, za[t]),
            (base_seed + 1000 + idx * 20 + 1, zb[t]),
            (base_seed + 1000 + idx * 20 + 2, zall[t]),
            (base_seed + 1000 + idx * 20 + 3, dza[t]),
            (base_seed + 1000 + idx * 20 + 4, dzb[t]),
            (base_seed + 1000 + idx * 20 + 5, dzall[t]),
        )
        cidz = max_cmi_debiased_pruned(d_lbls, y_dist[t], cands, rej, n_perm=N_PERM)
        rej_vals.append(rej)
        cidz_vals.append(cidz)
        cs_vals.append(min(rej, cidz))
    return (
        sum(cs_vals) / len(cs_vals),
        sum(rej_vals) / len(rej_vals),
        sum(cidz_vals) / len(cidz_vals),
    )


def _lut_c_equi(
    lut: Tuple[int, ...],
    obs: Sequence[Tuple[int, int]],
    dst_shift: int,
    base_seed: int,
    T: int = 48,
) -> float:
    bgs = SUITE["bgs8"]
    read_ts = (T - 6, T - 3, T)
    s_lbls: List[int] = []
    y_dst = {t: [] for t in read_ts}
    for cue in range(8):
        for oi, bg in enumerate(bgs):
            m, v = obs[oi]
            s_lbls.append(cue)
            s = (bg & ~7) | cue
            s = (s & ~m) | v
            for t in range(1, T + 1):
                s = lut[s]
                if t % 4 == 0:
                    s = (s & ~7) | cue
                s = (s & ~m) | v
                if t in y_dst:
                    y_dst[t].append((s >> dst_shift) & 7)
    return sum(
        debiased_mutual_information(s_lbls, y_dst[t], n_perm=N_PERM, seed=base_seed + 5000 + idx)
        for idx, t in enumerate(read_ts)
    ) / len(read_ts)


# ---------------------------------------------------------------------------
# Universe 2: KBN (N=8, K_in=2, T=48, 32-bit Truth Tables)
# ---------------------------------------------------------------------------

def kbn_build_lut(
    wiring: Tuple[Tuple[int, int], ...],
    tts: Tuple[int, ...],
) -> Tuple[int, ...]:
    lut = [0] * 256
    for s in range(256):
        out = 0
        for i in range(8):
            a, b = wiring[i]
            idx = (((s >> a) & 1) << 1) | ((s >> b) & 1)
            if (tts[i] >> idx) & 1:
                out |= (1 << i)
        lut[s] = out
    return tuple(lut)


def kbn_tag(wiring: Tuple[Tuple[int, int], ...], tts: Tuple[int, ...]) -> str:
    return "KBN:" + "".join(f"{a}{b}{tt:x}" for (a, b), tt in zip(wiring, tts))


def eval_kbn_full(spec: Tuple[Tuple[Tuple[int, int], ...], Tuple[int, ...]]) -> Dict[str, Any]:
    wiring, tts = spec
    lut = kbn_build_lut(wiring, tts)
    bseed = content_seed(kbn_tag(wiring, tts))
    phase, h_ic, act, d2, d4 = _lut_phase(lut, T=48)
    c_mem = _lut_c_mem(lut, bseed, T=48)
    c_step_cond, c_rej, c_idz = _lut_c_step_cond(lut, bseed, T=48)
    c_equi = _lut_c_equi(lut, SUITE["obs8_kbn"], dst_shift=5, base_seed=bseed, T=48)
    return {
        "h_ic": h_ic,
        "activity": act,
        "D2_derrida": d2,
        "D4_lz_ratio": d4,
        "phase": phase,
        "C_mem": c_mem,
        "C_step_cond": c_step_cond,
        "C_step_rej": c_rej,
        "C_step_cond_idz": c_idz,
        "C_equi": c_equi,
    }


def kbn_fast_screen_frozen(
    wiring: Tuple[Tuple[int, int], ...],
    tts: Tuple[int, ...],
) -> Optional[Tuple[float, float, float]]:
    lut = kbn_build_lut(wiring, tts)
    act, h_ic = _lut_act_hic(lut, T=48)
    if act >= 0.01:
        return None
    bseed = content_seed(kbn_tag(wiring, tts))
    c_mem = _lut_c_mem(lut, bseed, T=48)
    return (h_ic, act, c_mem)


# ---------------------------------------------------------------------------
# Universe 3: TM (3-State, 2-Symbol Deterministic TMs, Prime Tape L=31, T=96)
# ---------------------------------------------------------------------------

def tm_tag(table: Tuple[Tuple[int, int, int], ...]) -> str:
    return "TM:" + "".join(f"{w}{1 if mv > 0 else 0}{nq}" for w, mv, nq in table)


def _tm_act_hic(table: Tuple[Tuple[int, int, int], ...]) -> Tuple[float, float]:
    T = 96
    w_lut = tuple(e[0] for e in table)
    mv_lut = tuple(e[1] for e in table)
    nq_lut = tuple(e[2] for e in table)
    ics = SUITE["ics31"]
    end_states: List[int] = []
    act_sum = 0.0
    for s0 in ics:
        s = s0
        h = 0
        q = 0
        for t in range(1, T + 1):
            idx = (q << 1) | ((s >> h) & 1)
            sn = (s | (1 << h)) if w_lut[idx] else (s & ~(1 << h))
            h = (h + mv_lut[idx]) % L_PRIME
            q = nq_lut[idx]
            if t > 64:
                act_sum += (sn ^ s).bit_count() / float(L_PRIME)
            s = sn
        end_states.append(s)
    return act_sum / (16 * 32), shannon_entropy(end_states)


def _tm_phase(table: Tuple[Tuple[int, int, int], ...]) -> Tuple[str, float, float, float, float]:
    T = 96
    t_mid = 48
    w_lut = tuple(e[0] for e in table)
    mv_lut = tuple(e[1] for e in table)
    nq_lut = tuple(e[2] for e in table)
    ics = SUITE["ics31"]
    cb_c, cb_r = SUITE["cb_tm"]

    end_states: List[int] = []
    d2_vals: List[float] = []
    act_sum = 0.0
    rows_lz: List[str] = []
    for i, s0 in enumerate(ics):
        s = s0
        h = 0
        q = 0
        sp = s0 ^ 1
        hp = 0
        qp = 0
        for t in range(1, T + 1):
            if i < 2:
                rows_lz.append(f"{s:031b}")
            idx = (q << 1) | ((s >> h) & 1)
            sn = (s | (1 << h)) if w_lut[idx] else (s & ~(1 << h))
            h = (h + mv_lut[idx]) % L_PRIME
            q = nq_lut[idx]
            if t > 64:
                act_sum += (sn ^ s).bit_count() / float(L_PRIME)
            s = sn
            if t <= t_mid:
                idxp = (qp << 1) | ((sp >> hp) & 1)
                sp = (sp | (1 << hp)) if w_lut[idxp] else (sp & ~(1 << hp))
                hp = (hp + mv_lut[idxp]) % L_PRIME
                qp = nq_lut[idxp]
                if t == t_mid:
                    d2_vals.append(min(1.0, (s ^ sp).bit_count() / (L_PRIME / 2.0)))
        end_states.append(s)

    h_ic = shannon_entropy(end_states)
    activity = act_sum / (16 * 32)
    d2 = sum(d2_vals) / len(d2_vals)
    cb_st = compressed_bits("".join(rows_lz))
    d4 = max(0.0, min(1.0, (cb_st - cb_c) / max(1.0, cb_r - cb_c)))
    return classify_phase(h_ic, activity, d2, d4), h_ic, activity, d2, d4


def _tm_c_mem(table: Tuple[Tuple[int, int, int], ...], base_seed: int) -> float:
    T = 96
    read_ts = (90, 93, 96)
    w_lut = tuple(e[0] for e in table)
    mv_lut = tuple(e[1] for e in table)
    nq_lut = tuple(e[2] for e in table)
    bgs = SUITE["bgs31"]

    k_lbls: List[int] = []
    y_mem = {t: [] for t in read_ts}
    for k in range(8):
        for bg in bgs:
            k_lbls.append(k)
            s = (bg & ~7) | k
            h = 0
            q = 0
            for t in range(1, T + 1):
                idx = (q << 1) | ((s >> h) & 1)
                if w_lut[idx]:
                    s |= (1 << h)
                else:
                    s &= ~(1 << h)
                h = (h + mv_lut[idx]) % L_PRIME
                q = nq_lut[idx]
                if t in y_mem:
                    y_mem[t].append(s & 7)
    return min(
        debiased_mutual_information(k_lbls, y_mem[t], n_perm=N_PERM, seed=base_seed + 100 + idx)
        for idx, t in enumerate(read_ts)
    )


def _tm_c_step_cond(
    table: Tuple[Tuple[int, int, int], ...],
    base_seed: int,
) -> Tuple[float, float, float]:
    T = 96
    read_ts = (90, 93, 96)
    reinj = (24, 48)
    w_lut = tuple(e[0] for e in table)
    mv_lut = tuple(e[1] for e in table)
    nq_lut = tuple(e[2] for e in table)
    bgs = SUITE["bgs31"]

    base_s = {t: [] for t in read_ts}
    for bg in bgs:
        s = bg
        h = 0
        q = 0
        for t in range(1, T + 1):
            idx = (q << 1) | ((s >> h) & 1)
            if w_lut[idx]:
                s |= (1 << h)
            else:
                s &= ~(1 << h)
            h = (h + mv_lut[idx]) % L_PRIME
            q = nq_lut[idx]
            if t in base_s:
                base_s[t].append(s)

    d_lbls: List[int] = []
    y_dist = {t: [] for t in read_ts}
    y_base = {t: [] for t in read_ts}
    zs = {t: {sh: [] for sh in SYM_SHIFTS_31} for t in read_ts}
    dzs = {t: {sh: [] for sh in SYM_SHIFTS_31} for t in read_ts}
    zq = {t: [] for t in read_ts}
    zh = {t: [] for t in read_ts}
    zhq = {t: [] for t in read_ts}

    for d in range(8):
        for bi, bg in enumerate(bgs):
            d_lbls.append(d)
            s = (bg & ~7) | d
            h = 0
            q = 0
            for t in range(1, T + 1):
                idx = (q << 1) | ((s >> h) & 1)
                if w_lut[idx]:
                    s |= (1 << h)
                else:
                    s &= ~(1 << h)
                h = (h + mv_lut[idx]) % L_PRIME
                q = nq_lut[idx]
                if t in reinj:
                    s = (s & ~7) | d
                if t in y_dist:
                    sb = base_s[t][bi]
                    y_dist[t].append(s & 7)
                    y_base[t].append(sb & 7)
                    zq[t].append(q)
                    zh[t].append(h)
                    zhq[t].append((q << 5) | h)
                    for sh in SYM_SHIFTS_31:
                        zs[t][sh].append((s >> sh) & 7)
                        dzs[t][sh].append(((s ^ sb) >> sh) & 7)

    cs_vals: List[float] = []
    rej_vals: List[float] = []
    cidz_vals: List[float] = []
    for idx, t in enumerate(read_ts):
        err_d = [float((a ^ b).bit_count()) for a, b in zip(y_dist[t], y_base[t])]
        err_o = [float((d ^ b).bit_count()) for d, b in zip(d_lbls, y_base[t])]
        rej = residual_information_bits([0.0] * 64, err_d, err_o, n_bins=8)
        cands: List[Tuple[int, Sequence[int]]] = [
            (base_seed + 1000 + idx * 100 + 1, zq[t]),
            (base_seed + 1000 + idx * 100 + 2, zh[t]),
            (base_seed + 1000 + idx * 100 + 3, zhq[t]),
        ]
        for si, sh in enumerate(SYM_SHIFTS_31):
            cands.append((base_seed + 1000 + idx * 100 + 10 + si * 2, zs[t][sh]))
            cands.append((base_seed + 1000 + idx * 100 + 10 + si * 2 + 1, dzs[t][sh]))
        cidz = max_cmi_debiased_pruned(d_lbls, y_dist[t], cands, rej, n_perm=N_PERM)
        rej_vals.append(rej)
        cidz_vals.append(cidz)
        cs_vals.append(min(rej, cidz))
    return (
        sum(cs_vals) / len(cs_vals),
        sum(rej_vals) / len(rej_vals),
        sum(cidz_vals) / len(cidz_vals),
    )


def _tm_c_equi(table: Tuple[Tuple[int, int, int], ...], base_seed: int) -> float:
    T = 96
    read_ts = (90, 93, 96)
    w_lut = tuple(e[0] for e in table)
    mv_lut = tuple(e[1] for e in table)
    nq_lut = tuple(e[2] for e in table)
    bgs = SUITE["bgs31"]
    obs = SUITE["obs31"]

    s_lbls: List[int] = []
    y_dst = {t: [] for t in read_ts}
    for cue in range(8):
        for oi, bg in enumerate(bgs):
            m, v = obs[oi]
            s_lbls.append(cue)
            s = (bg & ~7) | cue
            s = (s & ~m) | v
            h = 0
            q = 0
            for t in range(1, T + 1):
                idx = (q << 1) | ((s >> h) & 1)
                if w_lut[idx]:
                    s |= (1 << h)
                else:
                    s &= ~(1 << h)
                h = (h + mv_lut[idx]) % L_PRIME
                q = nq_lut[idx]
                if t % 4 == 0:
                    s = (s & ~7) | cue
                s = (s & ~m) | v
                if t in y_dst:
                    y_dst[t].append((s >> 15) & 7)
    return sum(
        debiased_mutual_information(s_lbls, y_dst[t], n_perm=N_PERM, seed=base_seed + 5000 + idx)
        for idx, t in enumerate(read_ts)
    ) / len(read_ts)


def eval_tm_full(table: Tuple[Tuple[int, int, int], ...]) -> Dict[str, Any]:
    bseed = content_seed(tm_tag(table))
    phase, h_ic, act, d2, d4 = _tm_phase(table)
    c_mem = _tm_c_mem(table, bseed)
    c_step_cond, c_rej, c_idz = _tm_c_step_cond(table, bseed)
    c_equi = _tm_c_equi(table, bseed)
    return {
        "h_ic": h_ic,
        "activity": act,
        "D2_derrida": d2,
        "D4_lz_ratio": d4,
        "phase": phase,
        "C_mem": c_mem,
        "C_step_cond": c_step_cond,
        "C_step_rej": c_rej,
        "C_step_cond_idz": c_idz,
        "C_equi": c_equi,
    }


def tm_field_distance(
    t1: Tuple[Tuple[int, int, int], ...],
    t2: Tuple[Tuple[int, int, int], ...],
) -> int:
    d = 0
    for (w1, m1, q1), (w2, m2, q2) in zip(t1, t2):
        if w1 != w2:
            d += 1
        if m1 != m2:
            d += 1
        if q1 != q2:
            d += 1
    return d


# ---------------------------------------------------------------------------
# Universe 4: THRESHOLD_NET (BRAND-NEW UNSEEN 4TH FORMALISM!)
# Discrete 8-Node Signed Integer Threshold / Ising Networks on an 8-Ring
# ---------------------------------------------------------------------------

def thresh_build_lut(params: Tuple[Tuple[int, int, int, int], ...]) -> Tuple[int, ...]:
    lut = [0] * 256
    for s in range(256):
        out = 0
        for i in range(8):
            wl, ws, wr, b = params[i]
            sl = 1 if ((s >> ((i - 1) & 7)) & 1) else -1
            ss = 1 if ((s >> i) & 1) else -1
            sr = 1 if ((s >> ((i + 1) & 7)) & 1) else -1
            if wl * sl + ws * ss + wr * sr + b > 0:
                out |= (1 << i)
        lut[s] = out
    return tuple(lut)


def thresh_tag(params: Tuple[Tuple[int, int, int, int], ...]) -> str:
    return "TH:" + ",".join(f"{a}:{b}:{c}:{d}" for a, b, c, d in params)


def thresh_l1_distance(
    p1: Tuple[Tuple[int, int, int, int], ...],
    p2: Tuple[Tuple[int, int, int, int], ...],
) -> int:
    d = 0
    for r1, r2 in zip(p1, p2):
        d += abs(r1[0] - r2[0]) + abs(r1[1] - r2[1]) + abs(r1[2] - r2[2]) + abs(r1[3] - r2[3])
    return d


def eval_thresh_full(params: Tuple[Tuple[int, int, int, int], ...]) -> Dict[str, Any]:
    lut = thresh_build_lut(params)
    bseed = content_seed(thresh_tag(params))
    phase, h_ic, act, d2, d4 = _lut_phase(lut, T=48)
    c_mem = _lut_c_mem(lut, bseed, T=48)
    c_step_cond, c_rej, c_idz = _lut_c_step_cond(lut, bseed, T=48)
    c_equi = _lut_c_equi(lut, SUITE["obs8_th"], dst_shift=4, base_seed=bseed, T=48)
    return {
        "h_ic": h_ic,
        "activity": act,
        "D2_derrida": d2,
        "D4_lz_ratio": d4,
        "phase": phase,
        "C_mem": c_mem,
        "C_step_cond": c_step_cond,
        "C_step_rej": c_rej,
        "C_step_cond_idz": c_idz,
        "C_equi": c_equi,
    }


def thresh_fast_screen_frozen(
    params: Tuple[Tuple[int, int, int, int], ...],
) -> Optional[Tuple[float, float, float]]:
    lut = thresh_build_lut(params)
    act, h_ic = _lut_act_hic(lut, T=48)
    if act >= 0.01:
        return None
    bseed = content_seed(thresh_tag(params))
    c_mem = _lut_c_mem(lut, bseed, T=48)
    return (h_ic, act, c_mem)


# ---------------------------------------------------------------------------
# Self-Test: Exact Pruning Equivalence & Dead-Rock / Identity / Spoof Audit
# ---------------------------------------------------------------------------

def verify_pruned_cmi_exactness() -> Dict[str, Any]:
    rng = random.Random(MASTER_SEED + 7777)
    max_err = 0.0
    for trial in range(16):
        d_lbls = [i // 8 for i in range(64)]
        y_vals = [rng.randrange(4) for _ in range(64)]
        rej = rng.uniform(0.2, 2.5)
        cands = []
        for ci in range(8):
            if ci == 0:
                z = [0] * 64
            elif ci == 1:
                z = [(d ^ (y & 1)) & 3 for d, y in zip(d_lbls, y_vals)]
            else:
                z = [rng.randrange(8) for _ in range(64)]
            cands.append((10000 + trial * 100 + ci, z))
        naive = max(cmi_debiased(d_lbls, y_vals, z, n_perm=N_PERM, seed=sd) for sd, z in cands)
        fast = max_cmi_debiased_pruned(d_lbls, y_vals, cands, rej, n_perm=N_PERM)
        err = abs(min(rej, naive) - min(rej, fast))
        if err > max_err:
            max_err = err
    assert max_err < 1e-12, f"Pruned CMI mismatch: {max_err}"
    return {"exact_pruning_verified": True, "max_abs_error": max_err}


def run_dead_rock_and_control_checks(
    eca_table: Dict[int, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    controls: List[Dict[str, Any]] = []

    def _add(univ: str, label: str, kind: str, rec: Dict[str, Any]) -> None:
        is_dr = kind == "dead_rock"
        entry = {
            "universe": univ,
            "label": label,
            "kind": kind,
            "is_dead_rock": is_dr,
            "phase": rec["phase"],
            "c_mem": rec["C_mem"],
            "c_step_cond": rec["C_step_cond"],
            "c_step": rec["C_step_cond"],
            "c_step_rej": rec["C_step_rej"],
            "c_step_cond_idz": rec["C_step_cond_idz"],
            "c_equi": rec["C_equi"],
            "h_ic": rec["h_ic"],
            "activity": rec["activity"],
        }
        if is_dr:
            assert entry["c_mem"] == 0.0, f"DEAD ROCK LEAK {univ}:{label} c_mem={entry['c_mem']}"
            assert entry["c_step_cond"] == 0.0, f"DEAD ROCK LEAK {univ}:{label} c_step_cond={entry['c_step_cond']}"
            assert entry["c_equi"] == 0.0, f"DEAD ROCK LEAK {univ}:{label} c_equi={entry['c_equi']}"
        elif kind == "positive_control_identity":
            assert abs(entry["c_mem"] - 3.0) < 1e-6, f"IDENTITY FAIL {univ}:{label} c_mem={entry['c_mem']}"
            assert entry["c_step_cond"] == 0.0, f"IDENTITY FAIL {univ}:{label} c_step_cond={entry['c_step_cond']}"
        elif kind == "adversarial_spoof":
            assert entry["c_step_cond"] == 0.0, f"SPOOF LEAK {univ}:{label} c_step_cond={entry['c_step_cond']}"
        controls.append(entry)

    # 1. ECA controls
    _add("ECA", "ECA_rule0_const0", "dead_rock", eca_table[0])
    _add("ECA", "ECA_rule255_const1", "dead_rock", eca_table[255])
    _add("ECA", "ECA_rule204_identity", "positive_control_identity", eca_table[204])
    _add("ECA", "ECA_rule51_period2_not_spoof", "adversarial_spoof", eca_table[51])

    # 2. KBN controls
    ctrl_w = tuple((i, (i + 1) % 8) for i in range(8))
    _add("KBN", "KBN_all0_const", "dead_rock", eval_kbn_full((ctrl_w, (0,) * 8)))
    _add("KBN", "KBN_all1_const", "dead_rock", eval_kbn_full((ctrl_w, (15,) * 8)))
    _add("KBN", "KBN_identity", "positive_control_identity", eval_kbn_full((ctrl_w, (12,) * 8)))
    cheat1_w = ((0, 1), (0, 1), (2, 1), (3, 4), (3, 4), (2, 1), (2, 1), (7, 6))
    cheat1_tt = (0, 0, 12, 0, 0, 12, 12, 0)
    _add("KBN", "KBN_cheat1_mem_fanout_spoof", "adversarial_spoof", eval_kbn_full((cheat1_w, cheat1_tt)))

    # 3. TM controls
    tm_dead0 = tuple((0, 1, 0) for _ in range(6))
    tm_dead1 = tuple((1, 1, 0) for _ in range(6))
    tm_ident = tuple((idx & 1, 1, 0) for idx in range(6))
    _add("TM", "TM_write0_dead", "dead_rock", eval_tm_full(tm_dead0))
    _add("TM", "TM_write1_dead", "dead_rock", eval_tm_full(tm_dead1))
    _add("TM", "TM_identity", "positive_control_identity", eval_tm_full(tm_ident))

    # 4. THRESHOLD_NET controls
    th_dead0 = tuple((0, 0, 0, 0) for _ in range(8))
    th_dead1 = tuple((0, 0, 0, 2) for _ in range(8))
    th_ident = tuple((0, 1, 0, 0) for _ in range(8))
    th_spoof = (
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 1, 0, 0),
        (1, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
    )
    _add("THRESHOLD_NET", "TH_zero_weights_dead", "dead_rock", eval_thresh_full(th_dead0))
    _add("THRESHOLD_NET", "TH_pos_bias_all1_dead", "dead_rock", eval_thresh_full(th_dead1))
    _add("THRESHOLD_NET", "TH_self_plus1_identity", "positive_control_identity", eval_thresh_full(th_ident))
    _add("THRESHOLD_NET", "TH_mem_fanout_spoof", "adversarial_spoof", eval_thresh_full(th_spoof))

    summary = {
        "all_passed": True,
        "dead_rock_count": sum(1 for c in controls if c["is_dead_rock"]),
        "positive_identity_count": sum(1 for c in controls if c["kind"] == "positive_control_identity"),
        "adversarial_spoof_count": sum(1 for c in controls if c["kind"] == "adversarial_spoof"),
    }
    return controls, summary


# ---------------------------------------------------------------------------
# Multiprocessing Worker Functions (Top-Level for macOS spawn Compatibility)
# ---------------------------------------------------------------------------

def worker_eval_eca_chunk(rules: List[int]) -> List[Dict[str, Any]]:
    return [eval_eca_full(r) for r in rules]


def worker_eval_kbn_chunk(
    specs: List[Tuple[Tuple[Tuple[int, int], ...], Tuple[int, ...]]]
) -> List[Dict[str, Any]]:
    return [eval_kbn_full(sp) for sp in specs]


def worker_eval_tm_chunk(
    tables: List[Tuple[Tuple[int, int, int], ...]]
) -> List[Dict[str, Any]]:
    return [eval_tm_full(tbl) for tbl in tables]


def worker_eval_thresh_chunk(
    params_list: List[Tuple[Tuple[int, int, int, int], ...]]
) -> List[Dict[str, Any]]:
    return [eval_thresh_full(p) for p in params_list]


def worker_screen_kbn_chunk(args: Tuple[int, int]) -> Tuple[List[Any], List[Any]]:
    seed, n_draw = args
    rng = random.Random(seed)
    p0_cands = []
    p1_cands = []
    for _ in range(n_draw):
        wiring = tuple(tuple(rng.sample(range(8), 2)) for _ in range(8))
        tts = tuple(rng.randrange(16) for _ in range(8))
        res = kbn_fast_screen_frozen(wiring, tts)
        if res is None:
            continue
        h_ic, act, c_mem = res
        if h_ic < 0.05 and c_mem <= P0_MEM_MAX:
            if len(p0_cands) < 40:
                p0_cands.append((wiring, tts, c_mem))
        elif c_mem >= P1_MEM_MIN:
            p1_cands.append((wiring, tts, c_mem))
    return p0_cands, p1_cands


def worker_screen_thresh_chunk(args: Tuple[int, int]) -> Tuple[List[Any], List[Any]]:
    seed, n_draw = args
    rng = random.Random(seed)
    p0_cands = []
    p1_cands = []
    for _ in range(n_draw):
        params = tuple(tuple(rng.randint(-2, 2) for _ in range(4)) for _ in range(8))
        res = thresh_fast_screen_frozen(params)
        if res is None:
            continue
        h_ic, act, c_mem = res
        if h_ic < 0.05 and c_mem <= P0_MEM_MAX:
            if len(p0_cands) < 40:
                p0_cands.append((params, c_mem))
        elif c_mem >= P1_MEM_MIN:
            p1_cands.append((params, c_mem))
    return p0_cands, p1_cands


# ---------------------------------------------------------------------------
# Evolution Workers for KBN, TM, THRESHOLD_NET (100% Unified Protocol!)
# ---------------------------------------------------------------------------

def _run_single_kbn_ea(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """
    arm in {"P0", "P1", "P1_RESET", "P1_RESET_ONLINE_MELT", "P0_PAIRED", "IDENTITY_3BIT"}.
    P1_RESET = prompt's literal step-0 unbiased neutral reset (zeroing 5 random 1-bits toward P0, counted inside B).
    P1_RESET_ONLINE_MELT = secondary causal forget-first online 1-edit C_mem descent (blind to C_step_cond, counted inside B).
    """
    run_idx, arm, wiring, init_tts, init_cm, budget, melt_cap, zero_k, run_seed = args
    rng = random.Random(run_seed)
    step_cache: Dict[Tuple[int, ...], float] = {}
    mem_cache: Dict[Tuple[int, ...], float] = {}
    ah_cache: Dict[Tuple[int, ...], Tuple[float, float]] = {}

    def get_step(tts_t: Tuple[int, ...]) -> float:
        if tts_t not in step_cache:
            lut = kbn_build_lut(wiring, tts_t)
            step_cache[tts_t] = _lut_c_step_cond(lut, content_seed(kbn_tag(wiring, tts_t)), T=48)[0]
        return step_cache[tts_t]

    def get_mem(tts_t: Tuple[int, ...]) -> float:
        if tts_t not in mem_cache:
            lut = kbn_build_lut(wiring, tts_t)
            mem_cache[tts_t] = _lut_c_mem(lut, content_seed(kbn_tag(wiring, tts_t)), T=48)
        return mem_cache[tts_t]

    def get_act_hic(tts_t: Tuple[int, ...]) -> Tuple[float, float]:
        if tts_t not in ah_cache:
            ah_cache[tts_t] = _lut_act_hic(kbn_build_lut(wiring, tts_t), T=48)
        return ah_cache[tts_t]

    cur = tuple(init_tts)
    mem_cache[cur] = init_cm
    used_steps = 0
    accepted_history: List[Tuple[int, Tuple[int, ...], float]] = []

    if arm == "P1_RESET":
        # Literal prompt step-0 unbiased neutral reset toward P0 (zeroing up to zero_k 1-bits, counted inside B!)
        cur_l = list(cur)
        ones = [(i, b) for i in range(8) for b in range(4) if (cur_l[i] >> b) & 1]
        rng.shuffle(ones)
        for i, b in ones[:zero_k]:
            cur_l[i] ^= (1 << b)
            used_steps += 1
        cur = tuple(cur_l)
        accepted_history.append((used_steps, cur, -1.0))
    elif arm == "P1_RESET_ONLINE_MELT":
        cur_cm = init_cm
        while used_steps < melt_cap and cur_cm > P0_MEM_MAX:
            ni = rng.randrange(8)
            bp = rng.randrange(4)
            cand_l = list(cur)
            cand_l[ni] ^= (1 << bp)
            cand = tuple(cand_l)
            used_steps += 1
            c_cm = get_mem(cand)
            if c_cm <= cur_cm:
                cur = cand
                cur_cm = c_cm
                accepted_history.append((used_steps, cur, -1.0))

    fit = get_step(cur)
    accepted_history.append((used_steps, cur, fit))
    hit_step: Optional[int] = used_steps if fit >= PRIMARY_TARGET_BITS else None
    dyn05_hit_step: Optional[int] = None
    dyn01_hit_step: Optional[int] = None

    if fit >= SECONDARY_DYN_BITS:
        act0, _ = get_act_hic(cur)
        if act0 >= SECONDARY_DYN_ACT:
            dyn05_hit_step = used_steps
        if act0 >= 0.01:
            dyn01_hit_step = used_steps

    for step in range(used_steps + 1, budget + 1):
        ni = rng.randrange(8)
        bp = rng.randrange(4)
        cand_l = list(cur)
        cand_l[ni] ^= (1 << bp)
        cand = tuple(cand_l)
        cf = get_step(cand)
        if cf >= fit:
            cur = cand
            fit = cf
            accepted_history.append((step, cur, fit))
            if hit_step is None and fit >= PRIMARY_TARGET_BITS:
                hit_step = step
            if (dyn05_hit_step is None or dyn01_hit_step is None) and fit >= SECONDARY_DYN_BITS:
                act_c, _ = get_act_hic(cur)
                if dyn05_hit_step is None and act_c >= SECONDARY_DYN_ACT:
                    dyn05_hit_step = step
                if dyn01_hit_step is None and act_c >= 0.01:
                    dyn01_hit_step = step

    min_cm_sb = init_cm
    min_cm_bh = init_cm
    ent_p0_sb = False
    ent_lm_sb = False
    ent_p0_bh = False
    ent_lm_bh = False
    final_cm = get_mem(cur)
    cm_at_hit = final_cm
    final_ph, _, final_act, _, _ = _lut_phase(kbn_build_lut(wiring, cur), T=48)

    if arm in ("P1", "P1_RESET", "P1_RESET_ONLINE_MELT", "IDENTITY_3BIT"):
        cutoff = hit_step if hit_step is not None else budget
        for st, g_tts, _g_fit in accepted_history:
            if st == 0:
                continue
            cm_st = get_mem(g_tts)
            act_st, hic_st = get_act_hic(g_tts)
            is_p0 = (act_st < 0.01 and hic_st < 0.05 and cm_st <= P0_MEM_MAX)
            is_low = cm_st <= P0_MEM_MAX
            if st < cutoff:
                if cm_st < min_cm_sb:
                    min_cm_sb = cm_st
                if is_p0:
                    ent_p0_sb = True
                if is_low:
                    ent_lm_sb = True
            if st <= cutoff:
                if cm_st < min_cm_bh:
                    min_cm_bh = cm_st
                if is_p0:
                    ent_p0_bh = True
                if is_low:
                    ent_lm_bh = True
            if hit_step is not None and st == hit_step:
                cm_at_hit = cm_st

    return {
        "run_idx": run_idx,
        "arm": arm,
        "init_C_mem": init_cm,
        "melt_steps_used": used_steps,
        "hit": hit_step is not None,
        "hit_step": hit_step,
        "steps_censored": hit_step if hit_step is not None else budget,
        "final_C_step_cond": fit,
        "final_C_mem": final_cm,
        "final_phase": final_ph,
        "final_activity": final_act,
        "dyn_hit": dyn05_hit_step is not None,
        "dyn_steps_censored": dyn05_hit_step if dyn05_hit_step is not None else budget,
        "dyn_active_phase_hit": dyn01_hit_step is not None,
        "min_cm_strict_before": min_cm_sb,
        "min_cm_by_hit": min_cm_bh,
        "cm_at_hit": cm_at_hit,
        "mem_drop50_strict_before": (min_cm_sb <= 0.5 * init_cm) if init_cm > 0 else False,
        "mem_drop50_by_hit": (min_cm_bh <= 0.5 * init_cm) if init_cm > 0 else False,
        "entered_p0_strict_before": ent_p0_sb,
        "entered_lowmem_strict_before": ent_lm_sb,
        "entered_p0_by_hit": ent_p0_bh,
        "entered_lowmem_by_hit": ent_lm_bh,
    }


def _mutate_tm_1field(
    tbl: Tuple[Tuple[int, int, int], ...],
    rng: random.Random,
) -> Tuple[Tuple[int, int, int], ...]:
    ei = rng.randrange(6)
    w, mv, nq = tbl[ei]
    field = rng.randrange(3)
    if field == 0:
        w = 1 - w
    elif field == 1:
        mv = -mv
    else:
        nq = (nq + rng.choice((1, 2))) % 3
    out = list(tbl)
    out[ei] = (w, mv, nq)
    return tuple(out)


def _run_single_tm_ea(args: Tuple[Any, ...]) -> Dict[str, Any]:
    run_idx, arm, init_tbl, init_cm, budget, melt_cap, zero_k, run_seed = args
    rng = random.Random(run_seed)
    step_cache: Dict[Any, float] = {}
    mem_cache: Dict[Any, float] = {}
    ah_cache: Dict[Any, Tuple[float, float]] = {}

    def get_step(tbl: Tuple[Tuple[int, int, int], ...]) -> float:
        if tbl not in step_cache:
            step_cache[tbl] = _tm_c_step_cond(tbl, content_seed(tm_tag(tbl)))[0]
        return step_cache[tbl]

    def get_mem(tbl: Tuple[Tuple[int, int, int], ...]) -> float:
        if tbl not in mem_cache:
            mem_cache[tbl] = _tm_c_mem(tbl, content_seed(tm_tag(tbl)))
        return mem_cache[tbl]

    def get_act_hic(tbl: Tuple[Tuple[int, int, int], ...]) -> Tuple[float, float]:
        if tbl not in ah_cache:
            ah_cache[tbl] = _tm_act_hic(tbl)
        return ah_cache[tbl]

    cur = init_tbl
    mem_cache[cur] = init_cm
    used_steps = 0
    accepted_history: List[Tuple[int, Any, float]] = []

    if arm == "P1_RESET":
        # Literal prompt step-0 unbiased neutral melt: zero up to zero_k write=1 bits toward write=0 (counted inside B!)
        cur_l = list(cur)
        w1_idxs = [ei for ei in range(6) if cur_l[ei][0] == 1]
        rng.shuffle(w1_idxs)
        for ei in w1_idxs[:zero_k]:
            _, mv, nq = cur_l[ei]
            cur_l[ei] = (0, mv, nq)
            used_steps += 1
        cur = tuple(cur_l)
        accepted_history.append((used_steps, cur, -1.0))
    elif arm == "P1_RESET_ONLINE_MELT":
        cur_cm = init_cm
        while used_steps < melt_cap and cur_cm > P0_MEM_MAX:
            cand = _mutate_tm_1field(cur, rng)
            used_steps += 1
            c_cm = get_mem(cand)
            if c_cm <= cur_cm:
                cur = cand
                cur_cm = c_cm
                accepted_history.append((used_steps, cur, -1.0))

    fit = get_step(cur)
    accepted_history.append((used_steps, cur, fit))
    hit_step: Optional[int] = used_steps if fit >= PRIMARY_TARGET_BITS else None
    dyn05_hit_step: Optional[int] = None
    dyn01_hit_step: Optional[int] = None

    if fit >= SECONDARY_DYN_BITS:
        act0, _ = get_act_hic(cur)
        if act0 >= SECONDARY_DYN_ACT:
            dyn05_hit_step = used_steps
        if act0 >= 0.01:
            dyn01_hit_step = used_steps

    for step in range(used_steps + 1, budget + 1):
        cand = _mutate_tm_1field(cur, rng)
        cf = get_step(cand)
        if cf >= fit:
            cur = cand
            fit = cf
            accepted_history.append((step, cur, fit))
            if hit_step is None and fit >= PRIMARY_TARGET_BITS:
                hit_step = step
            if (dyn05_hit_step is None or dyn01_hit_step is None) and fit >= SECONDARY_DYN_BITS:
                act_c, _ = get_act_hic(cur)
                if dyn05_hit_step is None and act_c >= SECONDARY_DYN_ACT:
                    dyn05_hit_step = step
                if dyn01_hit_step is None and act_c >= 0.01:
                    dyn01_hit_step = step

    min_cm_sb = init_cm
    min_cm_bh = init_cm
    ent_p0_sb = False
    ent_lm_sb = False
    ent_p0_bh = False
    ent_lm_bh = False
    final_cm = get_mem(cur)
    cm_at_hit = final_cm
    final_ph, _, final_act, _, _ = _tm_phase(cur)

    if arm in ("P1", "P1_RESET", "P1_RESET_ONLINE_MELT", "IDENTITY_3BIT"):
        cutoff = hit_step if hit_step is not None else budget
        for st, g_tbl, _g_fit in accepted_history:
            if st == 0:
                continue
            cm_st = get_mem(g_tbl)
            act_st, hic_st = get_act_hic(g_tbl)
            is_p0 = (act_st < 0.01 and hic_st < 0.05 and cm_st <= P0_MEM_MAX)
            is_low = cm_st <= P0_MEM_MAX
            if st < cutoff:
                if cm_st < min_cm_sb:
                    min_cm_sb = cm_st
                if is_p0:
                    ent_p0_sb = True
                if is_low:
                    ent_lm_sb = True
            if st <= cutoff:
                if cm_st < min_cm_bh:
                    min_cm_bh = cm_st
                if is_p0:
                    ent_p0_bh = True
                if is_low:
                    ent_lm_bh = True
            if hit_step is not None and st == hit_step:
                cm_at_hit = cm_st

    return {
        "run_idx": run_idx,
        "arm": arm,
        "init_C_mem": init_cm,
        "melt_steps_used": used_steps,
        "hit": hit_step is not None,
        "hit_step": hit_step,
        "steps_censored": hit_step if hit_step is not None else budget,
        "final_C_step_cond": fit,
        "final_C_mem": final_cm,
        "final_phase": final_ph,
        "final_activity": final_act,
        "dyn_hit": dyn05_hit_step is not None,
        "dyn_steps_censored": dyn05_hit_step if dyn05_hit_step is not None else budget,
        "dyn_active_phase_hit": dyn01_hit_step is not None,
        "min_cm_strict_before": min_cm_sb,
        "min_cm_by_hit": min_cm_bh,
        "cm_at_hit": cm_at_hit,
        "mem_drop50_strict_before": (min_cm_sb <= 0.5 * init_cm) if init_cm > 0 else False,
        "mem_drop50_by_hit": (min_cm_bh <= 0.5 * init_cm) if init_cm > 0 else False,
        "entered_p0_strict_before": ent_p0_sb,
        "entered_lowmem_strict_before": ent_lm_sb,
        "entered_p0_by_hit": ent_p0_bh,
        "entered_lowmem_by_hit": ent_lm_bh,
        "final_table": cur if hit_step is not None else None,
    }


def _mutate_thresh_1edit(
    params: Tuple[Tuple[int, int, int, int], ...],
    rng: random.Random,
) -> Tuple[Tuple[int, int, int, int], ...]:
    i = rng.randrange(8)
    j = rng.randrange(4)
    row = list(params[i])
    v = row[j]
    if v == -2:
        nv = -1
    elif v == 2:
        nv = 1
    else:
        nv = v + (1 if rng.getrandbits(1) else -1)
    row[j] = nv
    out = list(params)
    out[i] = tuple(row)
    return tuple(out)


def _run_single_thresh_ea(args: Tuple[Any, ...]) -> Dict[str, Any]:
    run_idx, arm, init_params, init_cm, budget, melt_cap, zero_w, run_seed = args
    rng = random.Random(run_seed)
    step_cache: Dict[Any, float] = {}
    mem_cache: Dict[Any, float] = {}
    ah_cache: Dict[Any, Tuple[float, float]] = {}

    def get_step(p: Tuple[Tuple[int, int, int, int], ...]) -> float:
        if p not in step_cache:
            lut = thresh_build_lut(p)
            step_cache[p] = _lut_c_step_cond(lut, content_seed(thresh_tag(p)), T=48)[0]
        return step_cache[p]

    def get_mem(p: Tuple[Tuple[int, int, int, int], ...]) -> float:
        if p not in mem_cache:
            lut = thresh_build_lut(p)
            mem_cache[p] = _lut_c_mem(lut, content_seed(thresh_tag(p)), T=48)
        return mem_cache[p]

    def get_act_hic(p: Tuple[Tuple[int, int, int, int], ...]) -> Tuple[float, float]:
        if p not in ah_cache:
            ah_cache[p] = _lut_act_hic(thresh_build_lut(p), T=48)
        return ah_cache[p]

    cur = init_params
    mem_cache[cur] = init_cm
    used_steps = 0
    accepted_history: List[Tuple[int, Any, float]] = []

    if arm == "P1_RESET":
        # Literal prompt step-0 unbiased neutral melt: zero up to zero_w random non-zero weights/biases to 0
        # Every single +-1 step to reach 0 is counted honestly inside budget B!
        cur_l = [list(r) for r in cur]
        nz = [(i, j) for i in range(8) for j in range(4) if cur_l[i][j] != 0]
        rng.shuffle(nz)
        for i, j in nz[:zero_w]:
            used_steps += abs(cur_l[i][j])
            cur_l[i][j] = 0
        cur = tuple(tuple(r) for r in cur_l)
        accepted_history.append((used_steps, cur, -1.0))
    elif arm == "P1_RESET_ONLINE_MELT":
        cur_cm = init_cm
        while used_steps < melt_cap and cur_cm > P0_MEM_MAX:
            cand = _mutate_thresh_1edit(cur, rng)
            used_steps += 1
            c_cm = get_mem(cand)
            if c_cm <= cur_cm:
                cur = cand
                cur_cm = c_cm
                accepted_history.append((used_steps, cur, -1.0))

    fit = get_step(cur)
    accepted_history.append((used_steps, cur, fit))
    hit_step: Optional[int] = used_steps if fit >= PRIMARY_TARGET_BITS else None
    dyn05_hit_step: Optional[int] = None
    dyn01_hit_step: Optional[int] = None

    if fit >= SECONDARY_DYN_BITS:
        act0, _ = get_act_hic(cur)
        if act0 >= SECONDARY_DYN_ACT:
            dyn05_hit_step = used_steps
        if act0 >= 0.01:
            dyn01_hit_step = used_steps

    for step in range(used_steps + 1, budget + 1):
        cand = _mutate_thresh_1edit(cur, rng)
        cf = get_step(cand)
        if cf >= fit:
            cur = cand
            fit = cf
            accepted_history.append((step, cur, fit))
            if hit_step is None and fit >= PRIMARY_TARGET_BITS:
                hit_step = step
            if (dyn05_hit_step is None or dyn01_hit_step is None) and fit >= SECONDARY_DYN_BITS:
                act_c, _ = get_act_hic(cur)
                if dyn05_hit_step is None and act_c >= SECONDARY_DYN_ACT:
                    dyn05_hit_step = step
                if dyn01_hit_step is None and act_c >= 0.01:
                    dyn01_hit_step = step

    min_cm_sb = init_cm
    min_cm_bh = init_cm
    ent_p0_sb = False
    ent_lm_sb = False
    ent_p0_bh = False
    ent_lm_bh = False
    final_cm = get_mem(cur)
    cm_at_hit = final_cm
    final_ph, _, final_act, _, _ = _lut_phase(thresh_build_lut(cur), T=48)

    if arm in ("P1", "P1_RESET", "P1_RESET_ONLINE_MELT", "IDENTITY_3BIT"):
        cutoff = hit_step if hit_step is not None else budget
        for st, g_p, _g_fit in accepted_history:
            if st == 0:
                continue
            cm_st = get_mem(g_p)
            act_st, hic_st = get_act_hic(g_p)
            is_p0 = (act_st < 0.01 and hic_st < 0.05 and cm_st <= P0_MEM_MAX)
            is_low = cm_st <= P0_MEM_MAX
            if st < cutoff:
                if cm_st < min_cm_sb:
                    min_cm_sb = cm_st
                if is_p0:
                    ent_p0_sb = True
                if is_low:
                    ent_lm_sb = True
            if st <= cutoff:
                if cm_st < min_cm_bh:
                    min_cm_bh = cm_st
                if is_p0:
                    ent_p0_bh = True
                if is_low:
                    ent_lm_bh = True
            if hit_step is not None and st == hit_step:
                cm_at_hit = cm_st

    return {
        "run_idx": run_idx,
        "arm": arm,
        "init_C_mem": init_cm,
        "melt_steps_used": used_steps,
        "hit": hit_step is not None,
        "hit_step": hit_step,
        "steps_censored": hit_step if hit_step is not None else budget,
        "final_C_step_cond": fit,
        "final_C_mem": final_cm,
        "final_phase": final_ph,
        "final_activity": final_act,
        "dyn_hit": dyn05_hit_step is not None,
        "dyn_steps_censored": dyn05_hit_step if dyn05_hit_step is not None else budget,
        "dyn_active_phase_hit": dyn01_hit_step is not None,
        "min_cm_strict_before": min_cm_sb,
        "min_cm_by_hit": min_cm_bh,
        "cm_at_hit": cm_at_hit,
        "mem_drop50_strict_before": (min_cm_sb <= 0.5 * init_cm) if init_cm > 0 else False,
        "mem_drop50_by_hit": (min_cm_bh <= 0.5 * init_cm) if init_cm > 0 else False,
        "entered_p0_strict_before": ent_p0_sb,
        "entered_lowmem_strict_before": ent_lm_sb,
        "entered_p0_by_hit": ent_p0_bh,
        "entered_lowmem_by_hit": ent_lm_bh,
        "final_params": cur if hit_step is not None else None,
    }


# ---------------------------------------------------------------------------
# Dedicated Secondary Target Workers: Reaching P2_PERIODIC via Unbiased 1-Edit Walks
# + Local 1-Edit BFS / Shortest-Path Distance Probes (H2 Check)
# ---------------------------------------------------------------------------

def worker_p2_walk_kbn(args: Tuple[Any, ...]) -> Dict[str, Any]:
    arm, wiring, init_tts, budget, zero_k, run_seed = args
    rng = random.Random(run_seed)
    cur = tuple(init_tts)
    used = 0
    if arm == "P1_RESET":
        cur_l = list(cur)
        ones = [(i, b) for i in range(8) for b in range(4) if (cur_l[i] >> b) & 1]
        rng.shuffle(ones)
        for i, b in ones[:zero_k]:
            cur_l[i] ^= (1 << b)
            used += 1
        cur = tuple(cur_l)
    if _lut_phase(kbn_build_lut(wiring, cur), T=48)[0] == "P2_PERIODIC":
        return {"hit": True, "steps": used}
    for step in range(used + 1, budget + 1):
        ni = rng.randrange(8)
        bp = rng.randrange(4)
        cand_l = list(cur)
        cand_l[ni] ^= (1 << bp)
        cur = tuple(cand_l)
        if _lut_phase(kbn_build_lut(wiring, cur), T=48)[0] == "P2_PERIODIC":
            return {"hit": True, "steps": step}
    return {"hit": False, "steps": budget}


def worker_p2_walk_tm(args: Tuple[Any, ...]) -> Dict[str, Any]:
    arm, init_tbl, budget, zero_k, run_seed = args
    rng = random.Random(run_seed)
    cur = init_tbl
    used = 0
    if arm == "P1_RESET":
        cur_l = list(cur)
        w1_idxs = [ei for ei in range(6) if cur_l[ei][0] == 1]
        rng.shuffle(w1_idxs)
        for ei in w1_idxs[:zero_k]:
            _, mv, nq = cur_l[ei]
            cur_l[ei] = (0, mv, nq)
            used += 1
        cur = tuple(cur_l)
    if _tm_phase(cur)[0] == "P2_PERIODIC":
        return {"hit": True, "steps": used}
    for step in range(used + 1, budget + 1):
        cur = _mutate_tm_1field(cur, rng)
        if _tm_phase(cur)[0] == "P2_PERIODIC":
            return {"hit": True, "steps": step}
    return {"hit": False, "steps": budget}


def worker_p2_walk_thresh(args: Tuple[Any, ...]) -> Dict[str, Any]:
    arm, init_params, budget, zero_w, run_seed = args
    rng = random.Random(run_seed)
    cur = init_params
    used = 0
    if arm == "P1_RESET":
        cur_l = [list(r) for r in cur]
        nz = [(i, j) for i in range(8) for j in range(4) if cur_l[i][j] != 0]
        rng.shuffle(nz)
        for i, j in nz[:zero_w]:
            used += abs(cur_l[i][j])
            cur_l[i][j] = 0
        cur = tuple(tuple(r) for r in cur_l)
    if _lut_phase(thresh_build_lut(cur), T=48)[0] == "P2_PERIODIC":
        return {"hit": True, "steps": used}
    for step in range(used + 1, budget + 1):
        cur = _mutate_thresh_1edit(cur, rng)
        if _lut_phase(thresh_build_lut(cur), T=48)[0] == "P2_PERIODIC":
            return {"hit": True, "steps": step}
    return {"hit": False, "steps": budget}


def worker_local_bfs_dist(args: Tuple[Any, ...]) -> Dict[str, Any]:
    univ, spec, max_depth, n_walks, seed = args
    rng = random.Random(seed)

    def mut_one(g: Any) -> Any:
        if univ == "KBN":
            w, tts = g
            ni = rng.randrange(8)
            bp = rng.randrange(4)
            nl = list(tts)
            nl[ni] ^= (1 << bp)
            return (w, tuple(nl))
        if univ == "TM":
            return _mutate_tm_1field(g, rng)
        return _mutate_thresh_1edit(g, rng)

    def eval_p2(g: Any) -> bool:
        if univ == "KBN":
            return _lut_phase(kbn_build_lut(g[0], g[1]), T=48)[0] == "P2_PERIODIC"
        if univ == "TM":
            return _tm_phase(g)[0] == "P2_PERIODIC"
        return _lut_phase(thresh_build_lut(g), T=48)[0] == "P2_PERIODIC"

    def eval_step(g: Any) -> float:
        if univ == "KBN":
            w, tts = g
            return _lut_c_step_cond(kbn_build_lut(w, tts), content_seed(kbn_tag(w, tts)), T=48)[0]
        if univ == "TM":
            return _tm_c_step_cond(g, content_seed(tm_tag(g)))[0]
        return _lut_c_step_cond(thresh_build_lut(g), content_seed(thresh_tag(g)), T=48)[0]

    d1_p2_hits = 0
    d1_act_hits = 0
    best_d_tgt = max_depth + 1
    best_d_p2 = max_depth + 1

    for _ in range(12):
        nb = mut_one(spec)
        if eval_p2(nb):
            d1_p2_hits += 1
            best_d_p2 = 1
        cs = eval_step(nb)
        if cs >= 0.25:
            d1_act_hits += 1
        if cs >= PRIMARY_TARGET_BITS:
            best_d_tgt = 1

    for _ in range(n_walks):
        cur = spec
        for depth in range(1, max_depth + 1):
            cur = mut_one(cur)
            if depth < best_d_p2 and eval_p2(cur):
                best_d_p2 = depth
            if depth < best_d_tgt:
                if eval_step(cur) >= PRIMARY_TARGET_BITS:
                    best_d_tgt = depth

    return {
        "local_d_target": best_d_tgt,
        "found_target": best_d_tgt <= max_depth,
        "local_d_p2": best_d_p2,
        "found_p2": best_d_p2 <= max_depth,
        "p_1edit_p2": d1_p2_hits / 12.0,
        "p_1edit_active_ge025": d1_act_hits / 12.0,
    }


# ---------------------------------------------------------------------------
# Summary & Statistical Analysis Helpers
# ---------------------------------------------------------------------------

def summarize_arm_runs(runs: List[Dict[str, Any]], budget: int, seed_offset: int) -> Dict[str, Any]:
    n = len(runs)
    hits_bin = [1.0 if r["hit"] else 0.0 for r in runs]
    n_hits = sum(1 for r in runs if r["hit"])
    hit_steps = [float(r["hit_step"]) for r in runs if r["hit"] and r["hit_step"] is not None]
    cens_steps = [float(r["steps_censored"]) for r in runs]
    finals = [float(r["final_C_step_cond"]) for r in runs]
    init_cms = [float(r["init_C_mem"]) for r in runs]
    final_cms = [float(r["final_C_mem"]) for r in runs]
    melt_used = [float(r["melt_steps_used"]) for r in runs]

    dyn_hits = sum(1 for r in runs if r["dyn_hit"])
    dyn_cens = [float(r["dyn_steps_censored"]) for r in runs]
    dyn_ap_hits = sum(1 for r in runs if r["dyn_active_phase_hit"])

    hr_ci = bootstrap_ci(hits_bin, seed=MASTER_SEED + seed_offset + 1)
    st_ci = bootstrap_ci(cens_steps, seed=MASTER_SEED + seed_offset + 2)

    return {
        "n_runs": n,
        "budget": budget,
        "hits": n_hits,
        "hit_rate": n_hits / n if n else 0.0,
        "hit_rate_ci95": [hr_ci[0], hr_ci[1]],
        "mean_steps_to_hit_uncensored": mean_val(hit_steps) if hit_steps else float(budget),
        "median_steps_to_hit_uncensored": median_val(hit_steps) if hit_steps else float(budget),
        "mean_steps_censored_at_B": mean_val(cens_steps),
        "median_steps_censored_at_B": median_val(cens_steps),
        "steps_censored_ci95": [st_ci[0], st_ci[1]],
        "mean_final_C_step_cond": mean_val(finals),
        "std_final_C_step_cond": std_val(finals),
        "mean_init_C_mem": mean_val(init_cms),
        "min_init_C_mem": min(init_cms) if init_cms else 0.0,
        "max_init_C_mem": max(init_cms) if init_cms else 0.0,
        "mean_final_C_mem": mean_val(final_cms),
        "mean_melt_steps_used": mean_val(melt_used),
        "secondary_dyn_target_hits": dyn_hits,
        "secondary_dyn_target_hit_rate": dyn_hits / n if n else 0.0,
        "secondary_dyn_mean_steps_censored": mean_val(dyn_cens),
        "secondary_dyn_active_phase_hits": dyn_ap_hits,
        "secondary_dyn_active_phase_hit_rate": dyn_ap_hits / n if n else 0.0,
        "final_phase_counts": dict(Counter(r["final_phase"] for r in runs)),
    }


def compare_two_arms(
    runs_a: List[Dict[str, Any]],
    runs_b: List[Dict[str, Any]],
    paired: bool,
    seed: int,
) -> Dict[str, Any]:
    ha = sum(1 for r in runs_a if r["hit"])
    na = len(runs_a)
    hb = sum(1 for r in runs_b if r["hit"])
    nb = len(runs_b)

    fisher = fisher_exact_2x2(ha, na - ha, hb, nb - hb)
    hits_a = [1.0 if r["hit"] else 0.0 for r in runs_a]
    hits_b = [1.0 if r["hit"] else 0.0 for r in runs_b]
    steps_a = [float(r["steps_censored"]) for r in runs_a]
    steps_b = [float(r["steps_censored"]) for r in runs_b]
    fin_a = [float(r["final_C_step_cond"]) for r in runs_a]
    fin_b = [float(r["final_C_step_cond"]) for r in runs_b]

    perm_hit = two_sample_perm_and_mwu(hits_a, hits_b, n_perm=N_STAT_PERM, seed=seed + 1)
    perm_steps = two_sample_perm_and_mwu(steps_a, steps_b, n_perm=N_STAT_PERM, seed=seed + 2)
    perm_fin = two_sample_perm_and_mwu(fin_a, fin_b, n_perm=N_STAT_PERM, seed=seed + 3)

    dha = sum(1 for r in runs_a if r["dyn_hit"])
    dhb = sum(1 for r in runs_b if r["dyn_hit"])
    fisher_dyn = fisher_exact_2x2(dha, na - dha, dhb, nb - dhb)

    dapa = sum(1 for r in runs_a if r["dyn_active_phase_hit"])
    dapb = sum(1 for r in runs_b if r["dyn_active_phase_hit"])
    fisher_dyn_ap = fisher_exact_2x2(dapa, na - dapa, dapb, nb - dapb)

    out: Dict[str, Any] = {
        "hit_rate_diff_A_minus_B": (ha / na if na else 0.0) - (hb / nb if nb else 0.0),
        "fisher_exact_hit": fisher,
        "perm_hit_rate_p_two_sided": perm_hit["p_diff_two_sided"],
        "perm_hit_rate_p_A_gt_B": perm_hit["p_diff_greater"],
        "steps_censored_diff_A_minus_B": perm_steps["diff_mean"],
        "steps_censored_perm_p_two_sided": perm_steps["p_diff_two_sided"],
        "steps_censored_perm_p_A_lt_B": perm_steps["p_diff_less"],
        "steps_censored_mwu_u": perm_steps["mwu_u"],
        "steps_censored_rank_biserial": perm_steps["rank_biserial"],
        "steps_censored_mwu_p_two_sided": perm_steps["p_mwu_two_sided"],
        "steps_censored_mwu_p_A_lt_B": perm_steps["p_mwu_less"],
        "final_C_step_cond_diff_A_minus_B": perm_fin["diff_mean"],
        "final_C_step_cond_perm_p_two_sided": perm_fin["p_diff_two_sided"],
        "final_C_step_cond_perm_p_A_gt_B": perm_fin["p_diff_greater"],
        "secondary_dyn_hit_diff_A_minus_B": (dha / na if na else 0.0) - (dhb / nb if nb else 0.0),
        "secondary_dyn_fisher": fisher_dyn,
        "secondary_dyn_active_phase_diff_A_minus_B": (dapa / na if na else 0.0) - (dapb / nb if nb else 0.0),
        "secondary_dyn_active_phase_fisher": fisher_dyn_ap,
    }
    if paired and na == nb:
        b_10 = sum(1 for ra, rb in zip(runs_a, runs_b) if ra["hit"] and not rb["hit"])
        c_01 = sum(1 for ra, rb in zip(runs_a, runs_b) if (not ra["hit"]) and rb["hit"])
        out["paired_mcnemar_hit"] = mcnemar_exact(b_10, c_01)
        out["paired_steps_perm"] = paired_sign_perm_test(steps_a, steps_b, seed=seed + 10)
        out["paired_final_C_step_perm"] = paired_sign_perm_test(fin_a, fin_b, seed=seed + 11)
    return out


def analyze_within_p1_depth_and_detour(
    p1_runs: List[Dict[str, Any]],
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    init_cms = [float(r["init_C_mem"]) for r in p1_runs]
    hits_bin = [1.0 if r["hit"] else 0.0 for r in p1_runs]
    steps_c = [float(r["steps_censored"]) for r in p1_runs]
    finals = [float(r["final_C_step_cond"]) for r in p1_runs]

    rho_hit = spearman_perm_test(init_cms, hits_bin, seed=seed + 1)
    rho_steps = spearman_perm_test(init_cms, steps_c, seed=seed + 2)
    rho_final = spearman_perm_test(init_cms, finals, seed=seed + 3)

    order = sorted(range(len(p1_runs)), key=lambda i: (p1_runs[i]["init_C_mem"], i))
    mid = len(order) // 2
    bot_runs = [p1_runs[i] for i in order[:mid]]
    top_runs = [p1_runs[i] for i in order[mid:]]
    bot_h = sum(1 for r in bot_runs if r["hit"])
    top_h = sum(1 for r in top_runs if r["hit"])
    split_fisher = fisher_exact_2x2(bot_h, len(bot_runs) - bot_h, top_h, len(top_runs) - top_h)
    split_steps = two_sample_perm_and_mwu(
        [float(r["steps_censored"]) for r in top_runs],
        [float(r["steps_censored"]) for r in bot_runs],
        seed=seed + 4,
    )

    within_p1 = {
        "n_p1_runs": len(p1_runs),
        "init_C_mem_min": min(init_cms) if init_cms else 0.0,
        "init_C_mem_median": median_val(init_cms),
        "init_C_mem_max": max(init_cms) if init_cms else 0.0,
        "rho_init_C_mem_vs_hit_success": rho_hit,
        "rho_init_C_mem_vs_steps_to_hit_censored": rho_steps,
        "rho_init_C_mem_vs_final_C_step_cond": rho_final,
        "bottom_half_shallow": {
            "n": len(bot_runs),
            "mean_init_C_mem": mean_val([r["init_C_mem"] for r in bot_runs]),
            "hits": bot_h,
            "hit_rate": bot_h / len(bot_runs) if bot_runs else 0.0,
            "mean_steps_censored": mean_val([float(r["steps_censored"]) for r in bot_runs]),
            "mean_final_C_step_cond": mean_val([r["final_C_step_cond"] for r in bot_runs]),
        },
        "top_half_deep": {
            "n": len(top_runs),
            "mean_init_C_mem": mean_val([r["init_C_mem"] for r in top_runs]),
            "hits": top_h,
            "hit_rate": top_h / len(top_runs) if top_runs else 0.0,
            "mean_steps_censored": mean_val([float(r["steps_censored"]) for r in top_runs]),
            "mean_final_C_step_cond": mean_val([r["final_C_step_cond"] for r in top_runs]),
        },
        "shallow_minus_deep_hit_rate": (bot_h / len(bot_runs) if bot_runs else 0.0)
        - (top_h / len(top_runs) if top_runs else 0.0),
        "shallow_vs_deep_fisher": split_fisher,
        "deep_minus_shallow_steps": split_steps["diff_mean"],
        "deep_vs_shallow_steps_perm_p_greater": split_steps["p_diff_greater"],
        "deep_vs_shallow_steps_mwu_p_two_sided": split_steps["p_mwu_two_sided"],
    }

    succ = [r for r in p1_runs if r["hit"]]
    fail = [r for r in p1_runs if not r["hit"]]
    ns = len(succ)
    nf = len(fail)

    detour = {
        "n_successful_p1_runs": ns,
        "n_failed_p1_runs": nf,
        "frac_drop50_strictly_before_hit": (
            sum(1 for r in succ if r["mem_drop50_strict_before"]) / ns if ns else 0.0
        ),
        "count_drop50_strictly_before_hit": sum(1 for r in succ if r["mem_drop50_strict_before"]),
        "frac_drop50_at_or_before_hit": (
            sum(1 for r in succ if r["mem_drop50_by_hit"]) / ns if ns else 0.0
        ),
        "count_drop50_at_or_before_hit": sum(1 for r in succ if r["mem_drop50_by_hit"]),
        "frac_transient_P0_phase_strictly_before_hit": (
            sum(1 for r in succ if r["entered_p0_strict_before"]) / ns if ns else 0.0
        ),
        "count_transient_P0_phase_strictly_before_hit": sum(
            1 for r in succ if r["entered_p0_strict_before"]
        ),
        "frac_transient_low_Cmem_le005_strictly_before_hit": (
            sum(1 for r in succ if r["entered_lowmem_strict_before"]) / ns if ns else 0.0
        ),
        "count_transient_low_Cmem_le005_strictly_before_hit": sum(
            1 for r in succ if r["entered_lowmem_strict_before"]
        ),
        "frac_transient_P0_phase_at_or_before_hit": (
            sum(1 for r in succ if r["entered_p0_by_hit"]) / ns if ns else 0.0
        ),
        "frac_transient_low_Cmem_le005_at_or_before_hit": (
            sum(1 for r in succ if r["entered_lowmem_by_hit"]) / ns if ns else 0.0
        ),
        "succ_mean_init_C_mem": mean_val([r["init_C_mem"] for r in succ]),
        "succ_mean_min_C_mem_strictly_before_hit": mean_val(
            [r["min_cm_strict_before"] for r in succ]
        ),
        "succ_mean_C_mem_at_hit": mean_val([r["cm_at_hit"] for r in succ]),
        "fail_mean_init_C_mem": mean_val([r["init_C_mem"] for r in fail]),
        "fail_mean_final_C_mem": mean_val([r["final_C_mem"] for r in fail]),
        "fail_frac_remained_high_mem_ge050": (
            sum(1 for r in fail if r["final_C_mem"] >= P1_MEM_MIN) / nf if nf else 0.0
        ),
    }
    return within_p1, detour


def summarize_p2_secondary(
    p0_res: List[Dict[str, Any]],
    p1_res: List[Dict[str, Any]],
    rst_res: List[Dict[str, Any]],
    seed: int,
) -> Dict[str, Any]:
    def _s(lst: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(lst)
        h = sum(1 for r in lst if r["hit"])
        st = [float(r["steps"]) for r in lst]
        return {
            "n": n,
            "hits": h,
            "hit_rate": h / n if n else 0.0,
            "mean_steps_censored": mean_val(st),
            "median_steps_censored": median_val(st),
        }

    s0, s1, sr = _s(p0_res), _s(p1_res), _s(rst_res)
    f01 = fisher_exact_2x2(s0["hits"], s0["n"] - s0["hits"], s1["hits"], s1["n"] - s1["hits"])
    fr1 = fisher_exact_2x2(sr["hits"], sr["n"] - sr["hits"], s1["hits"], s1["n"] - s1["hits"])
    st01 = two_sample_perm_and_mwu(
        [float(r["steps"]) for r in p0_res],
        [float(r["steps"]) for r in p1_res],
        seed=seed + 1,
    )
    str1 = two_sample_perm_and_mwu(
        [float(r["steps"]) for r in rst_res],
        [float(r["steps"]) for r in p1_res],
        seed=seed + 2,
    )
    return {
        "P0": s0,
        "P1": s1,
        "P1_RESET": sr,
        "P0_vs_P1": {
            "hit_rate_diff": s0["hit_rate"] - s1["hit_rate"],
            "fisher": f01,
            "steps_diff_P0_minus_P1": st01["diff_mean"],
            "steps_perm_p_P0_lt_P1": st01["p_diff_less"],
            "steps_mwu_p_two_sided": st01["p_mwu_two_sided"],
        },
        "P1_RESET_vs_P1": {
            "hit_rate_diff": sr["hit_rate"] - s1["hit_rate"],
            "fisher": fr1,
            "steps_diff_RST_minus_P1": str1["diff_mean"],
            "steps_perm_p_RST_lt_P1": str1["p_diff_less"],
            "steps_mwu_p_two_sided": str1["p_mwu_two_sided"],
        },
    }


# ---------------------------------------------------------------------------
# Universe-Specific Full Experiment Orchestrators
# ---------------------------------------------------------------------------

def run_eca_universe(pool: ProcessPoolExecutor) -> Tuple[Dict[str, Any], Dict[int, Dict[str, Any]]]:
    t0 = time.time()
    chunks = [list(range(i, min(256, i + 32))) for i in range(0, 256, 32)]
    all_recs: List[Dict[str, Any]] = []
    for res in pool.map(worker_eval_eca_chunk, chunks):
        all_recs.extend(res)
    eca_tbl = {r["id"]: r for r in all_recs}

    p0_pool = sorted(
        r for r, rec in eca_tbl.items()
        if rec["phase"] == "P0_TRIVIAL"
        and rec["C_mem"] <= P0_MEM_MAX
        and rec["C_step_cond"] <= STARTER_STEP_MAX
        and rec["h_ic"] < 0.05
        and rec["activity"] < 0.01
    )
    p1_pool = sorted(
        r for r, rec in eca_tbl.items()
        if rec["phase"] == "P1_FIXED_MEM"
        and rec["C_mem"] >= P1_MEM_MIN
        and rec["C_step_cond"] <= STARTER_STEP_MAX
        and rec["activity"] < 0.01
    )
    targets_primary = sorted(r for r, rec in eca_tbl.items() if rec["C_step_cond"] >= PRIMARY_TARGET_BITS)
    targets_p2 = sorted(r for r, rec in eca_tbl.items() if rec["phase"] == "P2_PERIODIC")
    targets_dyn = sorted(
        r for r, rec in eca_tbl.items()
        if rec["activity"] >= SECONDARY_DYN_ACT and rec["C_step_cond"] >= SECONDARY_DYN_BITS
    )

    def bfs_256(tgts: List[int]) -> Dict[int, int]:
        dist = {r: 99 for r in range(256)}
        q = list(tgts)
        for r in tgts:
            dist[r] = 0
        head = 0
        while head < len(q):
            u = q[head]
            head += 1
            for b in range(8):
                v = u ^ (1 << b)
                if dist[v] > dist[u] + 1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    d_tgt = bfs_256(targets_primary)
    d_p2 = bfs_256(targets_p2)
    d_dyn = bfs_256(targets_dyn)

    p0_dt = [float(d_tgt[r]) for r in p0_pool]
    p1_dt = [float(d_tgt[r]) for r in p1_pool]
    p0_dp2 = [float(d_p2[r]) for r in p0_pool]
    p1_dp2 = [float(d_p2[r]) for r in p1_pool]
    p0_ddyn = [float(d_dyn[r]) for r in p0_pool]
    p1_ddyn = [float(d_dyn[r]) for r in p1_pool]

    graph_dist = {
        "method": "exact_global_bfs_256_hypercube",
        "n_p0": len(p0_pool),
        "n_p1": len(p1_pool),
        "primary_target": {
            "d_mean_P0": mean_val(p0_dt),
            "d_median_P0": median_val(p0_dt),
            "d_mean_P1": mean_val(p1_dt),
            "d_median_P1": median_val(p1_dt),
            "diff_P1_minus_P0": mean_val(p1_dt) - mean_val(p0_dt),
            "stats": two_sample_perm_and_mwu(p1_dt, p0_dt, seed=MASTER_SEED + 1101),
            "rho_P1_init_Cmem_vs_exact_dist": spearman_perm_test(
                [eca_tbl[r]["C_mem"] for r in p1_pool], p1_dt, seed=MASTER_SEED + 1102
            ),
        },
        "p2_periodic_target": {
            "d_mean_P0": mean_val(p0_dp2),
            "d_median_P0": median_val(p0_dp2),
            "d_mean_P1": mean_val(p1_dp2),
            "d_median_P1": median_val(p1_dp2),
            "diff_P1_minus_P0": mean_val(p1_dp2) - mean_val(p0_dp2),
            "stats": two_sample_perm_and_mwu(p1_dp2, p0_dp2, seed=MASTER_SEED + 1103),
        },
        "secondary_dyn_target": {
            "d_mean_P0": mean_val(p0_ddyn),
            "d_mean_P1": mean_val(p1_ddyn),
            "diff_P1_minus_P0": mean_val(p1_ddyn) - mean_val(p0_ddyn),
            "stats": two_sample_perm_and_mwu(p1_ddyn, p0_ddyn, seed=MASTER_SEED + 1104),
        },
    }

    rng = random.Random(MASTER_SEED + 1200)
    p0_starts = [p0_pool[i % len(p0_pool)] for i in range(ECA_RUNS)]
    p1_starts = [p1_pool[i % len(p1_pool)] for i in range(ECA_RUNS)]
    rng.shuffle(p0_starts)
    rng.shuffle(p1_starts)

    def run_eca_arm(arm: str, starts: List[int], seed_base: int) -> List[Dict[str, Any]]:
        out_runs: List[Dict[str, Any]] = []
        for idx, st in enumerate(starts):
            r = random.Random(seed_base + idx * 97)
            cur = st
            init_cm = eca_tbl[st]["C_mem"]
            used = 0
            acc_hist: List[Tuple[int, int, float]] = []

            if arm == "P1_RESET":
                # Literal prompt step-0 unbiased neutral melt: flip up to 3 bits toward nearest P0 constant (0 or 255)
                target_c = 0 if cur.bit_count() <= 4 else 255
                diff_bits = [b for b in range(8) if ((cur >> b) & 1) != ((target_c >> b) & 1)]
                r.shuffle(diff_bits)
                for b in diff_bits[:ECA_ZERO_K]:
                    cur ^= (1 << b)
                    used += 1
                acc_hist.append((used, cur, -1.0))
            elif arm == "P1_RESET_ONLINE_MELT":
                cur_cm = init_cm
                while used < ECA_MELT_CAP and cur_cm > P0_MEM_MAX:
                    cand = cur ^ (1 << r.randrange(8))
                    used += 1
                    c_cm = eca_tbl[cand]["C_mem"]
                    if c_cm <= cur_cm:
                        cur = cand
                        cur_cm = c_cm
                        acc_hist.append((used, cur, -1.0))

            fit = eca_tbl[cur]["C_step_cond"]
            acc_hist.append((used, cur, fit))
            hit_step = used if fit >= PRIMARY_TARGET_BITS else None
            dyn05_step = (
                used
                if (eca_tbl[cur]["activity"] >= SECONDARY_DYN_ACT and fit >= SECONDARY_DYN_BITS)
                else None
            )
            dyn01_step = (
                used
                if (eca_tbl[cur]["activity"] >= 0.01 and fit >= SECONDARY_DYN_BITS)
                else None
            )

            for step in range(used + 1, ECA_BUDGET + 1):
                cand = cur ^ (1 << r.randrange(8))
                cf = eca_tbl[cand]["C_step_cond"]
                if cf >= fit:
                    cur = cand
                    fit = cf
                    acc_hist.append((step, cur, fit))
                    if hit_step is None and fit >= PRIMARY_TARGET_BITS:
                        hit_step = step
                    if dyn05_step is None and eca_tbl[cur]["activity"] >= SECONDARY_DYN_ACT and fit >= SECONDARY_DYN_BITS:
                        dyn05_step = step
                    if dyn01_step is None and eca_tbl[cur]["activity"] >= 0.01 and fit >= SECONDARY_DYN_BITS:
                        dyn01_step = step

            min_cm_sb = init_cm
            min_cm_bh = init_cm
            ent_p0_sb = False
            ent_lm_sb = False
            ent_p0_bh = False
            ent_lm_bh = False
            cm_at_hit = eca_tbl[cur]["C_mem"]
            if arm in ("P1", "P1_RESET", "P1_RESET_ONLINE_MELT", "IDENTITY_3BIT"):
                cutoff = hit_step if hit_step is not None else ECA_BUDGET
                for s_t, r_id, _ in acc_hist:
                    if s_t == 0:
                        continue
                    rec = eca_tbl[r_id]
                    cm_st = rec["C_mem"]
                    is_p0 = (
                        rec["phase"] == "P0_TRIVIAL"
                        and cm_st <= P0_MEM_MAX
                        and rec["h_ic"] < 0.05
                        and rec["activity"] < 0.01
                    )
                    is_low = cm_st <= P0_MEM_MAX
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

            out_runs.append({
                "run_idx": idx,
                "arm": arm,
                "start_rule": st,
                "init_C_mem": init_cm,
                "melt_steps_used": used,
                "hit": hit_step is not None,
                "hit_step": hit_step,
                "steps_censored": hit_step if hit_step is not None else ECA_BUDGET,
                "final_C_step_cond": fit,
                "final_C_mem": eca_tbl[cur]["C_mem"],
                "final_phase": eca_tbl[cur]["phase"],
                "final_activity": eca_tbl[cur]["activity"],
                "dyn_hit": dyn05_step is not None,
                "dyn_steps_censored": dyn05_step if dyn05_step is not None else ECA_BUDGET,
                "dyn_active_phase_hit": dyn01_step is not None,
                "min_cm_strict_before": min_cm_sb,
                "min_cm_by_hit": min_cm_bh,
                "cm_at_hit": cm_at_hit,
                "mem_drop50_strict_before": (min_cm_sb <= 0.5 * init_cm) if init_cm > 0 else False,
                "mem_drop50_by_hit": (min_cm_bh <= 0.5 * init_cm) if init_cm > 0 else False,
                "entered_p0_strict_before": ent_p0_sb,
                "entered_lowmem_strict_before": ent_lm_sb,
                "entered_p0_by_hit": ent_p0_bh,
                "entered_lowmem_by_hit": ent_lm_bh,
            })
        return out_runs

    runs_p0 = run_eca_arm("P0", p0_starts, MASTER_SEED + 1300)
    runs_p1 = run_eca_arm("P1", p1_starts, MASTER_SEED + 1400)
    runs_rst = run_eca_arm("P1_RESET", p1_starts, MASTER_SEED + 1500)
    runs_melt = run_eca_arm("P1_RESET_ONLINE_MELT", p1_starts, MASTER_SEED + 1600)
    runs_id3 = run_eca_arm("IDENTITY_3BIT", [204] * IDENTITY_STRESS_RUNS, MASTER_SEED + 1650)

    def run_eca_p2_walk(arm: str, starts: List[int], seed_base: int) -> List[Dict[str, Any]]:
        res = []
        for idx, st in enumerate(starts):
            r = random.Random(seed_base + idx * 71)
            cur = st
            used = 0
            if arm == "P1_RESET":
                target_c = 0 if cur.bit_count() <= 4 else 255
                diff_bits = [b for b in range(8) if ((cur >> b) & 1) != ((target_c >> b) & 1)]
                r.shuffle(diff_bits)
                for b in diff_bits[:ECA_ZERO_K]:
                    cur ^= (1 << b)
                    used += 1
            if eca_tbl[cur]["phase"] == "P2_PERIODIC":
                res.append({"hit": True, "steps": used})
                continue
            hit = False
            st_hit = ECA_BUDGET
            for step in range(used + 1, ECA_BUDGET + 1):
                cur = cur ^ (1 << r.randrange(8))
                if eca_tbl[cur]["phase"] == "P2_PERIODIC":
                    hit = True
                    st_hit = step
                    break
            res.append({"hit": hit, "steps": st_hit})
        return res

    p2_sec = summarize_p2_secondary(
        run_eca_p2_walk("P0", p0_starts, MASTER_SEED + 1700),
        run_eca_p2_walk("P1", p1_starts, MASTER_SEED + 1800),
        run_eca_p2_walk("P1_RESET", p1_starts, MASTER_SEED + 1900),
        seed=MASTER_SEED + 1950,
    )

    within_p1, detour = analyze_within_p1_depth_and_detour(runs_p1, seed=MASTER_SEED + 1980)

    result = {
        "universe": "ECA",
        "spec": {"L": L_PRIME, "T": 64, "budget_B": ECA_BUDGET, "n_runs_per_arm": ECA_RUNS, "reset_k": ECA_ZERO_K, "melt_cap": ECA_MELT_CAP},
        "unbiased_pool": {
            "n_evaluated": 256,
            "exhaustive": True,
            "phase_counts": dict(Counter(r["phase"] for r in all_recs)),
            "n_p0_starters": len(p0_pool),
            "n_p1_starters": len(p1_pool),
            "n_targets_primary_ge075": len(targets_primary),
            "target_primary_phase_counts": dict(Counter(eca_tbl[r]["phase"] for r in targets_primary)),
            "n_targets_secondary_dyn": len(targets_dyn),
            "max_C_step_cond": max(r["C_step_cond"] for r in all_recs),
        },
        "graph_distance": graph_dist,
        "arms": {
            "P0": summarize_arm_runs(runs_p0, ECA_BUDGET, 100),
            "P1": summarize_arm_runs(runs_p1, ECA_BUDGET, 200),
            "P1_RESET": summarize_arm_runs(runs_rst, ECA_BUDGET, 300),
            "P1_RESET_ONLINE_MELT": summarize_arm_runs(runs_melt, ECA_BUDGET, 400),
            "CANONICAL_3BIT_IDENTITY": summarize_arm_runs(runs_id3, ECA_BUDGET, 450),
        },
        "comparisons": {
            "P0_vs_P1": compare_two_arms(runs_p0, runs_p1, paired=False, seed=MASTER_SEED + 1910),
            "P1_RESET_vs_P1": compare_two_arms(runs_rst, runs_p1, paired=True, seed=MASTER_SEED + 1920),
            "P1_RESET_ONLINE_MELT_vs_P1": compare_two_arms(runs_melt, runs_p1, paired=True, seed=MASTER_SEED + 1930),
            "P0_vs_CANONICAL_3BIT_IDENTITY": compare_two_arms(runs_p0, runs_id3, paired=False, seed=MASTER_SEED + 1935),
        },
        "within_p1_memory_depth": within_p1,
        "detour_through_p0_signature": detour,
        "secondary_p2_periodic_check": p2_sec,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    return result, eca_tbl


def run_kbn_universe(pool: ProcessPoolExecutor) -> Dict[str, Any]:
    t0 = time.time()
    rng = random.Random(MASTER_SEED + 2000)

    # 1. Unbiased random pool (512 uniform random KBNs) for landscape characterization
    unbiased_specs = [
        (
            tuple(tuple(rng.sample(range(8), 2)) for _ in range(8)),
            tuple(rng.randrange(16) for _ in range(8)),
        )
        for _ in range(512)
    ]
    chunks = [unbiased_specs[i : i + 64] for i in range(0, len(unbiased_specs), 64)]
    unbiased_recs: List[Dict[str, Any]] = []
    for res in pool.map(worker_eval_kbn_chunk, chunks):
        unbiased_recs.extend(res)

    # 2. Fast-screen 24,000 100%-uniform-random KBNs across 8 cores (ZERO synthetic enrichment!)
    screen_tasks = [(MASTER_SEED + 2100 + wi, 3000) for wi in range(8)]
    raw_p0: List[Any] = []
    raw_p1: List[Any] = []
    for c0, c1 in pool.map(worker_screen_kbn_chunk, screen_tasks):
        raw_p0.extend(c0)
        raw_p1.extend(c1)

    seen_tags = set()
    p0_starters: List[Tuple[Any, Any, float]] = []
    for w, tt, cm in raw_p0:
        tg = kbn_tag(w, tt)
        if tg in seen_tags:
            continue
        seen_tags.add(tg)
        if _lut_c_step_cond(kbn_build_lut(w, tt), content_seed(tg), T=48)[0] <= STARTER_STEP_MAX:
            p0_starters.append((w, tt, cm))
            if len(p0_starters) >= KBN_RUNS:
                break

    p1_all_natural: List[Tuple[Any, Any, float]] = []
    for w, tt, cm in raw_p1:
        tg = kbn_tag(w, tt)
        if tg in seen_tags:
            continue
        seen_tags.add(tg)
        if _lut_c_step_cond(kbn_build_lut(w, tt), content_seed(tg), T=48)[0] <= STARTER_STEP_MAX:
            p1_all_natural.append((w, tt, cm))

    # Stratify 64 purely natural P1s evenly across the full observed natural C_mem quantile range!
    p1_all_natural.sort(key=lambda x: x[2])
    assert len(p0_starters) == KBN_RUNS, f"KBN P0 short: {len(p0_starters)}"
    assert len(p1_all_natural) >= KBN_RUNS, f"KBN natural P1 short: {len(p1_all_natural)}"
    idxs = [int(round(i * (len(p1_all_natural) - 1) / (KBN_RUNS - 1))) for i in range(KBN_RUNS)]
    p1_starters = [p1_all_natural[i] for i in idxs]

    # Exact same-wiring paired P0 control on 40 of the natural P1 wirings (rules out ANY wiring confound!)
    p0_same_wiring: List[Tuple[Any, Any, float]] = []
    rng_sw = random.Random(MASTER_SEED + 2290)
    for w, _tt, _cm in p1_starters[:40]:
        found = None
        for _ in range(200):
            cand_tt = tuple(rng_sw.randrange(16) for _ in range(8))
            res = kbn_fast_screen_frozen(w, cand_tt)
            if res is not None and res[0] < 0.05 and res[2] <= P0_MEM_MAX:
                if _lut_c_step_cond(kbn_build_lut(w, cand_tt), content_seed(kbn_tag(w, cand_tt)), T=48)[0] <= STARTER_STEP_MAX:
                    found = (w, cand_tt, res[2])
                    break
        if found is None:
            found = (w, (0,) * 8, 0.0)
        p0_same_wiring.append(found)

    ctrl_w = tuple((i, (i + 1) % 8) for i in range(8))

    # 3. Run (1+1)-EA across all arms in parallel!
    ea_tasks: List[Tuple[Any, ...]] = []
    for i, (w, tt, cm) in enumerate(p0_starters):
        ea_tasks.append((i, "P0", w, tt, cm, KBN_BUDGET, KBN_MELT_CAP, KBN_ZERO_K, MASTER_SEED + 2300 + i * 31))
    for i, (w, tt, cm) in enumerate(p1_starters):
        ea_tasks.append((i, "P1", w, tt, cm, KBN_BUDGET, KBN_MELT_CAP, KBN_ZERO_K, MASTER_SEED + 2400 + i * 31))
        ea_tasks.append((i, "P1_RESET", w, tt, cm, KBN_BUDGET, KBN_MELT_CAP, KBN_ZERO_K, MASTER_SEED + 2500 + i * 31))
        ea_tasks.append((i, "P1_RESET_ONLINE_MELT", w, tt, cm, KBN_BUDGET, KBN_MELT_CAP, KBN_ZERO_K, MASTER_SEED + 2600 + i * 31))
    for i, (w, tt, cm) in enumerate(p0_same_wiring):
        ea_tasks.append((i, "P0_PAIRED", w, tt, cm, KBN_BUDGET, KBN_MELT_CAP, KBN_ZERO_K, MASTER_SEED + 2700 + i * 31))
    for i in range(IDENTITY_STRESS_RUNS):
        ea_tasks.append((i, "IDENTITY_3BIT", ctrl_w, (12,) * 8, 3.0, KBN_BUDGET, KBN_MELT_CAP, KBN_ZERO_K, MASTER_SEED + 2760 + i * 31))

    ea_all = list(pool.map(_run_single_kbn_ea, ea_tasks))
    runs_p0 = sorted([r for r in ea_all if r["arm"] == "P0"], key=lambda x: x["run_idx"])
    runs_p1 = sorted([r for r in ea_all if r["arm"] == "P1"], key=lambda x: x["run_idx"])
    runs_rst = sorted([r for r in ea_all if r["arm"] == "P1_RESET"], key=lambda x: x["run_idx"])
    runs_melt = sorted([r for r in ea_all if r["arm"] == "P1_RESET_ONLINE_MELT"], key=lambda x: x["run_idx"])
    runs_p0_paired = sorted([r for r in ea_all if r["arm"] == "P0_PAIRED"], key=lambda x: x["run_idx"])
    runs_id3 = sorted([r for r in ea_all if r["arm"] == "IDENTITY_3BIT"], key=lambda x: x["run_idx"])

    # 4. Fitness-blind local 1-edit BFS shortest-path graph distance (40 P0 vs 40 P1 starters)
    bfs_tasks = (
        [("KBN", (p0_starters[i][0], p0_starters[i][1]), 10, 4, MASTER_SEED + 2800 + i * 19) for i in range(40)]
        + [("KBN", (p1_starters[i][0], p1_starters[i][1]), 10, 4, MASTER_SEED + 2900 + i * 19) for i in range(40)]
    )
    bfs_res = list(pool.map(worker_local_bfs_dist, bfs_tasks))
    bfs_p0, bfs_p1 = bfs_res[:40], bfs_res[40:]

    graph_dist = {
        "method": "fitness_blind_1edit_local_bfs_and_4x10_walks_40_per_arm",
        "n_p0": 40,
        "n_p1": 40,
        "primary_target": {
            "d_mean_P0": mean_val([float(r["local_d_target"]) for r in bfs_p0]),
            "d_mean_P1": mean_val([float(r["local_d_target"]) for r in bfs_p1]),
            "found_rate_P0": mean_val([1.0 if r["found_target"] else 0.0 for r in bfs_p0]),
            "found_rate_P1": mean_val([1.0 if r["found_target"] else 0.0 for r in bfs_p1]),
            "p_1edit_active_ge025_P0": mean_val([r["p_1edit_active_ge025"] for r in bfs_p0]),
            "p_1edit_active_ge025_P1": mean_val([r["p_1edit_active_ge025"] for r in bfs_p1]),
            "stats_dist": two_sample_perm_and_mwu(
                [float(r["local_d_target"]) for r in bfs_p1],
                [float(r["local_d_target"]) for r in bfs_p0],
                seed=MASTER_SEED + 2951,
            ),
        },
        "p2_periodic_target": {
            "d_mean_P0": mean_val([float(r["local_d_p2"]) for r in bfs_p0]),
            "d_mean_P1": mean_val([float(r["local_d_p2"]) for r in bfs_p1]),
            "found_rate_P0": mean_val([1.0 if r["found_p2"] else 0.0 for r in bfs_p0]),
            "found_rate_P1": mean_val([1.0 if r["found_p2"] else 0.0 for r in bfs_p1]),
            "p_1edit_p2_P0": mean_val([r["p_1edit_p2"] for r in bfs_p0]),
            "p_1edit_p2_P1": mean_val([r["p_1edit_p2"] for r in bfs_p1]),
            "stats_dist": two_sample_perm_and_mwu(
                [float(r["local_d_p2"]) for r in bfs_p1],
                [float(r["local_d_p2"]) for r in bfs_p0],
                seed=MASTER_SEED + 2952,
            ),
        },
    }

    # 5. Secondary pure P2_PERIODIC walk test
    p2_tasks = (
        [("P0", w, tt, KBN_BUDGET, KBN_ZERO_K, MASTER_SEED + 2960 + i) for i, (w, tt, _) in enumerate(p0_starters)]
        + [("P1", w, tt, KBN_BUDGET, KBN_ZERO_K, MASTER_SEED + 2970 + i) for i, (w, tt, _) in enumerate(p1_starters)]
        + [("P1_RESET", w, tt, KBN_BUDGET, KBN_ZERO_K, MASTER_SEED + 2980 + i) for i, (w, tt, _) in enumerate(p1_starters)]
    )
    p2_all = list(pool.map(worker_p2_walk_kbn, p2_tasks))
    p2_sec = summarize_p2_secondary(
        p2_all[:KBN_RUNS],
        p2_all[KBN_RUNS : 2 * KBN_RUNS],
        p2_all[2 * KBN_RUNS :],
        seed=MASTER_SEED + 2990,
    )

    within_p1, detour = analyze_within_p1_depth_and_detour(runs_p1, seed=MASTER_SEED + 2995)

    return {
        "universe": "KBN",
        "spec": {"N": 8, "K_in": 2, "T": 48, "budget_B": KBN_BUDGET, "n_runs_per_arm": KBN_RUNS, "reset_k": KBN_ZERO_K, "melt_cap": KBN_MELT_CAP},
        "unbiased_pool": {
            "n_evaluated": len(unbiased_recs),
            "phase_counts": dict(Counter(r["phase"] for r in unbiased_recs)),
            "n_targets_primary_ge075": sum(1 for r in unbiased_recs if r["C_step_cond"] >= PRIMARY_TARGET_BITS),
            "target_primary_phase_counts": dict(Counter(r["phase"] for r in unbiased_recs if r["C_step_cond"] >= PRIMARY_TARGET_BITS)),
            "n_targets_secondary_dyn": sum(1 for r in unbiased_recs if r["activity"] >= SECONDARY_DYN_ACT and r["C_step_cond"] >= SECONDARY_DYN_BITS),
            "max_C_step_cond": max(r["C_step_cond"] for r in unbiased_recs),
            "screened_24000_natural_p1_verified": len(p1_all_natural),
            "pure_uniform_starters": True,
        },
        "graph_distance": graph_dist,
        "arms": {
            "P0": summarize_arm_runs(runs_p0, KBN_BUDGET, 2100),
            "P1": summarize_arm_runs(runs_p1, KBN_BUDGET, 2200),
            "P1_RESET": summarize_arm_runs(runs_rst, KBN_BUDGET, 2300),
            "P1_RESET_ONLINE_MELT": summarize_arm_runs(runs_melt, KBN_BUDGET, 2400),
            "P0_SAME_WIRING_PAIRED": summarize_arm_runs(runs_p0_paired, KBN_BUDGET, 2500),
            "CANONICAL_3BIT_IDENTITY": summarize_arm_runs(runs_id3, KBN_BUDGET, 2550),
        },
        "comparisons": {
            "P0_vs_P1": compare_two_arms(runs_p0, runs_p1, paired=False, seed=MASTER_SEED + 2910),
            "P1_RESET_vs_P1": compare_two_arms(runs_rst, runs_p1, paired=True, seed=MASTER_SEED + 2920),
            "P1_RESET_ONLINE_MELT_vs_P1": compare_two_arms(runs_melt, runs_p1, paired=True, seed=MASTER_SEED + 2930),
            "P0_SAME_WIRING_vs_P1_FIRST40": compare_two_arms(runs_p0_paired, runs_p1[:40], paired=True, seed=MASTER_SEED + 2940),
            "P0_vs_CANONICAL_3BIT_IDENTITY": compare_two_arms(runs_p0, runs_id3, paired=False, seed=MASTER_SEED + 2945),
        },
        "within_p1_memory_depth": within_p1,
        "detour_through_p0_signature": detour,
        "secondary_p2_periodic_check": p2_sec,
        "elapsed_sec": round(time.time() - t0, 3),
    }


def run_tm_universe(pool: ProcessPoolExecutor) -> Dict[str, Any]:
    t0 = time.time()
    rng = random.Random(MASTER_SEED + 3000)

    # 1. Unbiased random pool (512 uniform random 3-state 2-symbol TMs)
    unbiased_tables = [
        tuple((rng.randrange(2), rng.choice((-1, 1)), rng.randrange(3)) for _ in range(6))
        for _ in range(512)
    ]
    chunks = [unbiased_tables[i : i + 64] for i in range(0, len(unbiased_tables), 64)]
    unbiased_recs: List[Dict[str, Any]] = []
    for res in pool.map(worker_eval_tm_chunk, chunks):
        unbiased_recs.extend(res)

    p0_pool: List[Tuple[Any, float]] = []
    p1_pool: List[Tuple[Any, float]] = []
    discovered_targets: List[Any] = []
    discovered_p2: List[Any] = []
    seen_tags = set()

    for tbl, rec in zip(unbiased_tables, unbiased_recs):
        tg = tm_tag(tbl)
        if tg in seen_tags:
            continue
        seen_tags.add(tg)
        if rec["C_step_cond"] >= PRIMARY_TARGET_BITS:
            discovered_targets.append(tbl)
        if rec["phase"] == "P2_PERIODIC":
            discovered_p2.append(tbl)
        if (
            rec["phase"] == "P0_TRIVIAL"
            and rec["C_mem"] <= P0_MEM_MAX
            and rec["C_step_cond"] <= STARTER_STEP_MAX
            and rec["h_ic"] < 0.05
            and rec["activity"] < 0.01
        ):
            p0_pool.append((tbl, rec["C_mem"]))
        elif (
            rec["phase"] == "P1_FIXED_MEM"
            and rec["C_mem"] >= P1_MEM_MIN
            and rec["C_step_cond"] <= STARTER_STEP_MAX
            and rec["activity"] < 0.01
        ):
            p1_pool.append((tbl, rec["C_mem"]))

    while len(p0_pool) < TM_RUNS or len(p1_pool) < TM_RUNS:
        extra_tbls = [
            tuple((rng.randrange(2), rng.choice((-1, 1)), rng.randrange(3)) for _ in range(6))
            for _ in range(160)
        ]
        echunks = [extra_tbls[i : i + 20] for i in range(0, len(extra_tbls), 20)]
        erecs: List[Dict[str, Any]] = []
        for res in pool.map(worker_eval_tm_chunk, echunks):
            erecs.extend(res)
        for tbl, rec in zip(extra_tbls, erecs):
            tg = tm_tag(tbl)
            if tg in seen_tags:
                continue
            seen_tags.add(tg)
            if rec["C_step_cond"] >= PRIMARY_TARGET_BITS:
                discovered_targets.append(tbl)
            if rec["phase"] == "P2_PERIODIC":
                discovered_p2.append(tbl)
            if (
                len(p0_pool) < TM_RUNS
                and rec["phase"] == "P0_TRIVIAL"
                and rec["C_mem"] <= P0_MEM_MAX
                and rec["C_step_cond"] <= STARTER_STEP_MAX
                and rec["h_ic"] < 0.05
                and rec["activity"] < 0.01
            ):
                p0_pool.append((tbl, rec["C_mem"]))
            elif (
                len(p1_pool) < TM_RUNS
                and rec["phase"] == "P1_FIXED_MEM"
                and rec["C_mem"] >= P1_MEM_MIN
                and rec["C_step_cond"] <= STARTER_STEP_MAX
                and rec["activity"] < 0.01
            ):
                p1_pool.append((tbl, rec["C_mem"]))

    p0_starters = p0_pool[:TM_RUNS]
    p1_starters = p1_pool[:TM_RUNS]
    tm_ident = tuple((idx & 1, 1, 0) for idx in range(6))

    # 2. Run (1+1)-EA across all arms in parallel!
    ea_tasks: List[Tuple[Any, ...]] = []
    for i, (tbl, cm) in enumerate(p0_starters):
        ea_tasks.append((i, "P0", tbl, cm, TM_BUDGET, TM_MELT_CAP, TM_ZERO_K, MASTER_SEED + 3300 + i * 37))
    for i, (tbl, cm) in enumerate(p1_starters):
        ea_tasks.append((i, "P1", tbl, cm, TM_BUDGET, TM_MELT_CAP, TM_ZERO_K, MASTER_SEED + 3400 + i * 37))
        ea_tasks.append((i, "P1_RESET", tbl, cm, TM_BUDGET, TM_MELT_CAP, TM_ZERO_K, MASTER_SEED + 3500 + i * 37))
        ea_tasks.append((i, "P1_RESET_ONLINE_MELT", tbl, cm, TM_BUDGET, TM_MELT_CAP, TM_ZERO_K, MASTER_SEED + 3600 + i * 37))
    for i in range(IDENTITY_STRESS_RUNS):
        ea_tasks.append((i, "IDENTITY_3BIT", tm_ident, 3.0, TM_BUDGET, TM_MELT_CAP, TM_ZERO_K, MASTER_SEED + 3680 + i * 37))

    ea_all = list(pool.map(_run_single_tm_ea, ea_tasks))
    runs_p0 = sorted([r for r in ea_all if r["arm"] == "P0"], key=lambda x: x["run_idx"])
    runs_p1 = sorted([r for r in ea_all if r["arm"] == "P1"], key=lambda x: x["run_idx"])
    runs_rst = sorted([r for r in ea_all if r["arm"] == "P1_RESET"], key=lambda x: x["run_idx"])
    runs_melt = sorted([r for r in ea_all if r["arm"] == "P1_RESET_ONLINE_MELT"], key=lambda x: x["run_idx"])
    runs_id3 = sorted([r for r in ea_all if r["arm"] == "IDENTITY_3BIT"], key=lambda x: x["run_idx"])

    for r in ea_all:
        if r.get("final_table") is not None:
            discovered_targets.append(r["final_table"])

    # 3. Graph distance: exact 1-field Hamming to target pool + fitness-blind local BFS (40/arm)
    p0_exact_d_tgt = [float(min(tm_field_distance(t, g) for g in discovered_targets)) for t, _ in p0_starters]
    p1_exact_d_tgt = [float(min(tm_field_distance(t, g) for g in discovered_targets)) for t, _ in p1_starters]
    p0_exact_d_p2 = [float(min(tm_field_distance(t, g) for g in discovered_p2)) for t, _ in p0_starters]
    p1_exact_d_p2 = [float(min(tm_field_distance(t, g) for g in discovered_p2)) for t, _ in p1_starters]

    bfs_tasks = (
        [("TM", p0_starters[i][0], 10, 4, MASTER_SEED + 3800 + i * 19) for i in range(40)]
        + [("TM", p1_starters[i][0], 10, 4, MASTER_SEED + 3900 + i * 19) for i in range(40)]
    )
    bfs_res = list(pool.map(worker_local_bfs_dist, bfs_tasks))
    bfs_p0, bfs_p1 = bfs_res[:40], bfs_res[40:]

    graph_dist = {
        "method": "exact_1field_hamming_to_target_pool_PLUS_fitness_blind_1edit_bfs_40_per_arm",
        "n_discovered_targets_in_pool": len(discovered_targets),
        "n_discovered_p2_in_pool": len(discovered_p2),
        "primary_target": {
            "d_mean_P0": mean_val(p0_exact_d_tgt),
            "d_median_P0": median_val(p0_exact_d_tgt),
            "d_mean_P1": mean_val(p1_exact_d_tgt),
            "d_median_P1": median_val(p1_exact_d_tgt),
            "diff_P1_minus_P0": mean_val(p1_exact_d_tgt) - mean_val(p0_exact_d_tgt),
            "stats_exact_pool_dist": two_sample_perm_and_mwu(p1_exact_d_tgt, p0_exact_d_tgt, seed=MASTER_SEED + 3951),
            "local_bfs_d_mean_P0": mean_val([float(r["local_d_target"]) for r in bfs_p0]),
            "local_bfs_d_mean_P1": mean_val([float(r["local_d_target"]) for r in bfs_p1]),
            "local_bfs_found_rate_P0": mean_val([1.0 if r["found_target"] else 0.0 for r in bfs_p0]),
            "local_bfs_found_rate_P1": mean_val([1.0 if r["found_target"] else 0.0 for r in bfs_p1]),
            "stats_local_bfs": two_sample_perm_and_mwu(
                [float(r["local_d_target"]) for r in bfs_p1],
                [float(r["local_d_target"]) for r in bfs_p0],
                seed=MASTER_SEED + 3952,
            ),
        },
        "p2_periodic_target": {
            "d_mean_P0": mean_val(p0_exact_d_p2),
            "d_mean_P1": mean_val(p1_exact_d_p2),
            "diff_P1_minus_P0": mean_val(p1_exact_d_p2) - mean_val(p0_exact_d_p2),
            "stats_exact_pool_dist": two_sample_perm_and_mwu(p1_exact_d_p2, p0_exact_d_p2, seed=MASTER_SEED + 3953),
            "local_bfs_d_mean_P0": mean_val([float(r["local_d_p2"]) for r in bfs_p0]),
            "local_bfs_d_mean_P1": mean_val([float(r["local_d_p2"]) for r in bfs_p1]),
            "p_1edit_p2_P0": mean_val([r["p_1edit_p2"] for r in bfs_p0]),
            "p_1edit_p2_P1": mean_val([r["p_1edit_p2"] for r in bfs_p1]),
            "stats_local_bfs_p2": two_sample_perm_and_mwu(
                [float(r["local_d_p2"]) for r in bfs_p1],
                [float(r["local_d_p2"]) for r in bfs_p0],
                seed=MASTER_SEED + 3954,
            ),
        },
    }

    # 4. Secondary pure P2_PERIODIC walk test
    p2_tasks = (
        [("P0", tbl, TM_BUDGET, TM_ZERO_K, MASTER_SEED + 3960 + i) for i, (tbl, _) in enumerate(p0_starters)]
        + [("P1", tbl, TM_BUDGET, TM_ZERO_K, MASTER_SEED + 3970 + i) for i, (tbl, _) in enumerate(p1_starters)]
        + [("P1_RESET", tbl, TM_BUDGET, TM_ZERO_K, MASTER_SEED + 3980 + i) for i, (tbl, _) in enumerate(p1_starters)]
    )
    p2_all = list(pool.map(worker_p2_walk_tm, p2_tasks))
    p2_sec = summarize_p2_secondary(
        p2_all[:TM_RUNS],
        p2_all[TM_RUNS : 2 * TM_RUNS],
        p2_all[2 * TM_RUNS :],
        seed=MASTER_SEED + 3990,
    )

    within_p1, detour = analyze_within_p1_depth_and_detour(runs_p1, seed=MASTER_SEED + 3995)

    return {
        "universe": "TM",
        "spec": {
            "states": 3,
            "symbols": 2,
            "L": L_PRIME,
            "T": 96,
            "max_possible_1head_activity": round(1.0 / L_PRIME, 5),
            "budget_B": TM_BUDGET,
            "n_runs_per_arm": TM_RUNS,
            "reset_k": TM_ZERO_K,
            "melt_cap": TM_MELT_CAP,
        },
        "unbiased_pool": {
            "n_evaluated": len(unbiased_recs),
            "phase_counts": dict(Counter(r["phase"] for r in unbiased_recs)),
            "n_targets_primary_ge075": sum(1 for r in unbiased_recs if r["C_step_cond"] >= PRIMARY_TARGET_BITS),
            "target_primary_phase_counts": dict(Counter(r["phase"] for r in unbiased_recs if r["C_step_cond"] >= PRIMARY_TARGET_BITS)),
            "n_targets_secondary_dyn_act005": sum(1 for r in unbiased_recs if r["activity"] >= SECONDARY_DYN_ACT and r["C_step_cond"] >= SECONDARY_DYN_BITS),
            "n_targets_secondary_dyn_active_phase": sum(1 for r in unbiased_recs if r["activity"] >= 0.01 and r["C_step_cond"] >= SECONDARY_DYN_BITS),
            "max_C_step_cond": max(r["C_step_cond"] for r in unbiased_recs),
            "pure_uniform_starters": True,
        },
        "graph_distance": graph_dist,
        "arms": {
            "P0": summarize_arm_runs(runs_p0, TM_BUDGET, 3100),
            "P1": summarize_arm_runs(runs_p1, TM_BUDGET, 3200),
            "P1_RESET": summarize_arm_runs(runs_rst, TM_BUDGET, 3300),
            "P1_RESET_ONLINE_MELT": summarize_arm_runs(runs_melt, TM_BUDGET, 3400),
            "CANONICAL_3BIT_IDENTITY": summarize_arm_runs(runs_id3, TM_BUDGET, 3450),
        },
        "comparisons": {
            "P0_vs_P1": compare_two_arms(runs_p0, runs_p1, paired=False, seed=MASTER_SEED + 3910),
            "P1_RESET_vs_P1": compare_two_arms(runs_rst, runs_p1, paired=True, seed=MASTER_SEED + 3920),
            "P1_RESET_ONLINE_MELT_vs_P1": compare_two_arms(runs_melt, runs_p1, paired=True, seed=MASTER_SEED + 3930),
            "P0_vs_CANONICAL_3BIT_IDENTITY": compare_two_arms(runs_p0, runs_id3, paired=False, seed=MASTER_SEED + 3935),
        },
        "within_p1_memory_depth": within_p1,
        "detour_through_p0_signature": detour,
        "secondary_p2_periodic_check": p2_sec,
        "elapsed_sec": round(time.time() - t0, 3),
    }


def run_thresh_universe(pool: ProcessPoolExecutor) -> Dict[str, Any]:
    t0 = time.time()
    rng = random.Random(MASTER_SEED + 4000)

    # 1. Unbiased random pool (512 uniform random 8-node ring threshold/Ising nets)
    unbiased_params = [
        tuple(tuple(rng.randint(-2, 2) for _ in range(4)) for _ in range(8))
        for _ in range(512)
    ]
    chunks = [unbiased_params[i : i + 64] for i in range(0, len(unbiased_params), 64)]
    unbiased_recs: List[Dict[str, Any]] = []
    for res in pool.map(worker_eval_thresh_chunk, chunks):
        unbiased_recs.extend(res)

    discovered_targets: List[Any] = [
        p for p, rec in zip(unbiased_params, unbiased_recs) if rec["C_step_cond"] >= PRIMARY_TARGET_BITS
    ]
    discovered_p2: List[Any] = [
        p for p, rec in zip(unbiased_params, unbiased_recs) if rec["phase"] == "P2_PERIODIC"
    ]

    # 2. Fast-screen 24,000 100%-uniform-random THRESHOLD_NETs across 8 cores (ZERO synthetic enrichment!)
    screen_tasks = [(MASTER_SEED + 4100 + wi, 3000) for wi in range(8)]
    raw_p0: List[Any] = []
    raw_p1: List[Any] = []
    for c0, c1 in pool.map(worker_screen_thresh_chunk, screen_tasks):
        raw_p0.extend(c0)
        raw_p1.extend(c1)

    seen_tags = set()
    p0_starters: List[Tuple[Any, float]] = []
    for p, cm in raw_p0:
        tg = thresh_tag(p)
        if tg in seen_tags:
            continue
        seen_tags.add(tg)
        if _lut_c_step_cond(thresh_build_lut(p), content_seed(tg), T=48)[0] <= STARTER_STEP_MAX:
            p0_starters.append((p, cm))
            if len(p0_starters) >= TH_RUNS:
                break

    p1_all_natural: List[Tuple[Any, float]] = []
    for p, cm in raw_p1:
        tg = thresh_tag(p)
        if tg in seen_tags:
            continue
        seen_tags.add(tg)
        if _lut_c_step_cond(thresh_build_lut(p), content_seed(tg), T=48)[0] <= STARTER_STEP_MAX:
            p1_all_natural.append((p, cm))

    p1_all_natural.sort(key=lambda x: x[1])
    assert len(p0_starters) == TH_RUNS, f"THRESHOLD_NET P0 short: {len(p0_starters)}"
    assert len(p1_all_natural) >= TH_RUNS, f"THRESHOLD_NET natural P1 short: {len(p1_all_natural)}"
    idxs = [int(round(i * (len(p1_all_natural) - 1) / (TH_RUNS - 1))) for i in range(TH_RUNS)]
    p1_starters = [p1_all_natural[i] for i in idxs]

    th_ident = tuple((0, 1, 0, 0) for _ in range(8))

    # 3. Run (1+1)-EA across all arms in parallel!
    ea_tasks: List[Tuple[Any, ...]] = []
    for i, (p, cm) in enumerate(p0_starters):
        ea_tasks.append((i, "P0", p, cm, TH_BUDGET, TH_MELT_CAP, TH_ZERO_WEIGHTS, MASTER_SEED + 4300 + i * 41))
    for i, (p, cm) in enumerate(p1_starters):
        ea_tasks.append((i, "P1", p, cm, TH_BUDGET, TH_MELT_CAP, TH_ZERO_WEIGHTS, MASTER_SEED + 4400 + i * 41))
        ea_tasks.append((i, "P1_RESET", p, cm, TH_BUDGET, TH_MELT_CAP, TH_ZERO_WEIGHTS, MASTER_SEED + 4500 + i * 41))
        ea_tasks.append((i, "P1_RESET_ONLINE_MELT", p, cm, TH_BUDGET, TH_MELT_CAP, TH_ZERO_WEIGHTS, MASTER_SEED + 4600 + i * 41))
    for i in range(IDENTITY_STRESS_RUNS):
        ea_tasks.append((i, "IDENTITY_3BIT", th_ident, 3.0, TH_BUDGET, TH_MELT_CAP, TH_ZERO_WEIGHTS, MASTER_SEED + 4680 + i * 41))

    ea_all = list(pool.map(_run_single_thresh_ea, ea_tasks))
    runs_p0 = sorted([r for r in ea_all if r["arm"] == "P0"], key=lambda x: x["run_idx"])
    runs_p1 = sorted([r for r in ea_all if r["arm"] == "P1"], key=lambda x: x["run_idx"])
    runs_rst = sorted([r for r in ea_all if r["arm"] == "P1_RESET"], key=lambda x: x["run_idx"])
    runs_melt = sorted([r for r in ea_all if r["arm"] == "P1_RESET_ONLINE_MELT"], key=lambda x: x["run_idx"])
    runs_id3 = sorted([r for r in ea_all if r["arm"] == "IDENTITY_3BIT"], key=lambda x: x["run_idx"])

    for r in ea_all:
        if r.get("final_params") is not None:
            discovered_targets.append(r["final_params"])

    # 4. Graph distance: exact L1 distance on {-2..+2}^32 to target pool + fitness-blind local BFS (40/arm)
    p0_l1_tgt = [float(min(thresh_l1_distance(p, g) for g in discovered_targets)) for p, _ in p0_starters]
    p1_l1_tgt = [float(min(thresh_l1_distance(p, g) for g in discovered_targets)) for p, _ in p1_starters]
    p0_l1_p2 = [float(min(thresh_l1_distance(p, g) for g in discovered_p2)) for p, _ in p0_starters]
    p1_l1_p2 = [float(min(thresh_l1_distance(p, g) for g in discovered_p2)) for p, _ in p1_starters]

    bfs_tasks = (
        [("THRESHOLD_NET", p0_starters[i][0], 10, 4, MASTER_SEED + 4800 + i * 19) for i in range(40)]
        + [("THRESHOLD_NET", p1_starters[i][0], 10, 4, MASTER_SEED + 4900 + i * 19) for i in range(40)]
    )
    bfs_res = list(pool.map(worker_local_bfs_dist, bfs_tasks))
    bfs_p0, bfs_p1 = bfs_res[:40], bfs_res[40:]

    graph_dist = {
        "method": "exact_L1_edit_distance_to_target_pool_PLUS_fitness_blind_1edit_bfs_40_per_arm",
        "n_discovered_targets_in_pool": len(discovered_targets),
        "n_discovered_p2_in_pool": len(discovered_p2),
        "primary_target": {
            "d_mean_P0": mean_val(p0_l1_tgt),
            "d_median_P0": median_val(p0_l1_tgt),
            "d_mean_P1": mean_val(p1_l1_tgt),
            "d_median_P1": median_val(p1_l1_tgt),
            "diff_P1_minus_P0": mean_val(p1_l1_tgt) - mean_val(p0_l1_tgt),
            "stats_exact_pool_dist": two_sample_perm_and_mwu(p1_l1_tgt, p0_l1_tgt, seed=MASTER_SEED + 4951),
            "local_bfs_d_mean_P0": mean_val([float(r["local_d_target"]) for r in bfs_p0]),
            "local_bfs_d_mean_P1": mean_val([float(r["local_d_target"]) for r in bfs_p1]),
            "local_bfs_found_rate_P0": mean_val([1.0 if r["found_target"] else 0.0 for r in bfs_p0]),
            "local_bfs_found_rate_P1": mean_val([1.0 if r["found_target"] else 0.0 for r in bfs_p1]),
            "stats_local_bfs": two_sample_perm_and_mwu(
                [float(r["local_d_target"]) for r in bfs_p1],
                [float(r["local_d_target"]) for r in bfs_p0],
                seed=MASTER_SEED + 4952,
            ),
        },
        "p2_periodic_target": {
            "d_mean_P0": mean_val(p0_l1_p2),
            "d_mean_P1": mean_val(p1_l1_p2),
            "diff_P1_minus_P0": mean_val(p1_l1_p2) - mean_val(p0_l1_p2),
            "stats_exact_pool_dist": two_sample_perm_and_mwu(p1_l1_p2, p0_l1_p2, seed=MASTER_SEED + 4953),
            "local_bfs_d_mean_P0": mean_val([float(r["local_d_p2"]) for r in bfs_p0]),
            "local_bfs_d_mean_P1": mean_val([float(r["local_d_p2"]) for r in bfs_p1]),
            "p_1edit_p2_P0": mean_val([r["p_1edit_p2"] for r in bfs_p0]),
            "p_1edit_p2_P1": mean_val([r["p_1edit_p2"] for r in bfs_p1]),
            "stats_local_bfs_p2": two_sample_perm_and_mwu(
                [float(r["local_d_p2"]) for r in bfs_p1],
                [float(r["local_d_p2"]) for r in bfs_p0],
                seed=MASTER_SEED + 4954,
            ),
        },
    }

    # 5. Secondary pure P2_PERIODIC walk test
    p2_tasks = (
        [("P0", p, TH_BUDGET, TH_ZERO_WEIGHTS, MASTER_SEED + 4960 + i) for i, (p, _) in enumerate(p0_starters)]
        + [("P1", p, TH_BUDGET, TH_ZERO_WEIGHTS, MASTER_SEED + 4970 + i) for i, (p, _) in enumerate(p1_starters)]
        + [("P1_RESET", p, TH_BUDGET, TH_ZERO_WEIGHTS, MASTER_SEED + 4980 + i) for i, (p, _) in enumerate(p1_starters)]
    )
    p2_all = list(pool.map(worker_p2_walk_thresh, p2_tasks))
    p2_sec = summarize_p2_secondary(
        p2_all[:TH_RUNS],
        p2_all[TH_RUNS : 2 * TH_RUNS],
        p2_all[2 * TH_RUNS :],
        seed=MASTER_SEED + 4990,
    )

    within_p1, detour = analyze_within_p1_depth_and_detour(runs_p1, seed=MASTER_SEED + 4995)

    return {
        "universe": "THRESHOLD_NET",
        "spec": {
            "N": 8,
            "topology": "8_ring_left_self_right_plus_bias",
            "weight_domain": [-2, -1, 0, 1, 2],
            "n_params": 32,
            "T": 48,
            "budget_B": TH_BUDGET,
            "n_runs_per_arm": TH_RUNS,
            "reset_zero_weights": TH_ZERO_WEIGHTS,
            "melt_cap": TH_MELT_CAP,
        },
        "unbiased_pool": {
            "n_evaluated": len(unbiased_recs),
            "phase_counts": dict(Counter(r["phase"] for r in unbiased_recs)),
            "n_targets_primary_ge075": sum(1 for r in unbiased_recs if r["C_step_cond"] >= PRIMARY_TARGET_BITS),
            "target_primary_phase_counts": dict(Counter(r["phase"] for r in unbiased_recs if r["C_step_cond"] >= PRIMARY_TARGET_BITS)),
            "n_targets_secondary_dyn": sum(1 for r in unbiased_recs if r["activity"] >= SECONDARY_DYN_ACT and r["C_step_cond"] >= SECONDARY_DYN_BITS),
            "max_C_step_cond": max(r["C_step_cond"] for r in unbiased_recs),
            "screened_24000_natural_p1_verified": len(p1_all_natural),
            "pure_uniform_starters": True,
        },
        "graph_distance": graph_dist,
        "arms": {
            "P0": summarize_arm_runs(runs_p0, TH_BUDGET, 4100),
            "P1": summarize_arm_runs(runs_p1, TH_BUDGET, 4200),
            "P1_RESET": summarize_arm_runs(runs_rst, TH_BUDGET, 4300),
            "P1_RESET_ONLINE_MELT": summarize_arm_runs(runs_melt, TH_BUDGET, 4400),
            "CANONICAL_3BIT_IDENTITY": summarize_arm_runs(runs_id3, TH_BUDGET, 4450),
        },
        "comparisons": {
            "P0_vs_P1": compare_two_arms(runs_p0, runs_p1, paired=False, seed=MASTER_SEED + 4910),
            "P1_RESET_vs_P1": compare_two_arms(runs_rst, runs_p1, paired=True, seed=MASTER_SEED + 4920),
            "P1_RESET_ONLINE_MELT_vs_P1": compare_two_arms(runs_melt, runs_p1, paired=True, seed=MASTER_SEED + 4930),
            "P0_vs_CANONICAL_3BIT_IDENTITY": compare_two_arms(runs_p0, runs_id3, paired=False, seed=MASTER_SEED + 4935),
        },
        "within_p1_memory_depth": within_p1,
        "detour_through_p0_signature": detour,
        "secondary_p2_periodic_check": p2_sec,
        "elapsed_sec": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Markdown Summary Generator (100% Generated From Saved Results Dict)
# ---------------------------------------------------------------------------

def render_summary_markdown(results: Dict[str, Any]) -> str:
    lines: List[str] = []
    meta = results["meta"]
    lines.append("# Project Cartography — Division I Gate 3 Test G3-A Summary")
    lines.append("## The Prospective \"Memory Trap\" in Directed Evolution Across 4 Alien Discrete Universes")
    lines.append("")
    lines.append("- **Division**: Division I — Formal Ocean Cartography (strict epistemic isolation)")
    lines.append(f"- **Script**: [evo_memory_trap_test.py](file://{OUT_JSON.parent / 'evo_memory_trap_test.py'})")
    lines.append(f"- **Machine-Readable Artifact**: [evo_memory_trap_results.json](file://{OUT_JSON})")
    lines.append(
        f"- **Runtime / Environment**: Python `{meta['python_version']}`, `{meta['workers']}` cores, "
        f"master seed `{meta['master_seed']}`, total runtime `{meta['total_elapsed_sec']:.2f}s`"
    )
    lines.append(
        f"- **Mandatory Probe Upgrades**: Conditional Ashby Gating `C_step_cond = min(C_step_rej, I_adj(D; Z | Y_dist))`, "
        f"exact balanced `8x8 = 64`-trial uniform backgrounds, prime ring `L = 31` for ECA & TM, `n_perm = {meta['n_perm']}`, "
        f"exact branch-and-bound pruning verified (`max_abs_err = {meta['pruning_check']['max_abs_error']:.2e}`), "
        f"100% pure uniform-random natural `P0` & `P1` starter pools (ZERO synthetic enrichment!)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Dead-Rock 0.000-Bit, Identity Positive & Adversarial Spoof Control Audit")
    lines.append("")
    lines.append("| Universe | Control | Kind | Phase | `C_mem` (b) | `C_step_cond` (b) | `C_equi` (b) |")
    lines.append("|---|---|---|---|---:|---:|---:|")
    for c in results["dead_rock_checks"]:
        lines.append(
            f"| `{c['universe']}` | `{c['label']}` | `{c['kind']}` | `{c['phase']}` | "
            f"`{c['c_mem']:.4f}` | `{c['c_step_cond']:.4f}` | `{c['c_equi']:.4f}` |"
        )
    lines.append("")
    dr_sum = results["dead_rock_checks_summary"]
    lines.append(
        f"**Audit Result**: ALL `{dr_sum['dead_rock_count']}` Dead Rocks score exact `0.0000` bits "
        f"on `C_mem`, `C_step_cond`, and `C_equi`; ALL `{dr_sum['positive_identity_count']}` Identity "
        f"controls score exact `3.0000` bits on `C_mem` and `0.0000` bits on `C_step_cond`; ALL "
        f"`{dr_sum['adversarial_spoof_count']}` adversarial spoofs score exact `0.0000` bits on `C_step_cond`."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Primary `(1+1)-EA` Directed Evolution Results (`F(x) = C_step_cond(x)`, Target `>= 0.75` bits)")
    lines.append("")
    lines.append(
        "| Universe | Budget `B` / Runs | `P0` Hit Rate (Steps) | `P1` Hit Rate (Steps) | `P1_RESET` Hit Rate (Steps) | "
        "`P0 vs P1` Fisher `p` (2s / 1s) | `P0 vs P1` Steps MWU `p` (2s / 1s) | `P1_RESET vs P1` Fisher / McNemar `p` |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---|---|")
    for uname in ("ECA", "KBN", "TM", "THRESHOLD_NET"):
        u = results["universes"][uname]
        a0 = u["arms"]["P0"]
        a1 = u["arms"]["P1"]
        ar = u["arms"]["P1_RESET"]
        c01 = u["comparisons"]["P0_vs_P1"]
        cr1 = u["comparisons"]["P1_RESET_vs_P1"]
        mc = cr1.get("paired_mcnemar_hit", {})
        lines.append(
            f"| **`{uname}`** | `B={u['spec']['budget_B']}` / `{u['spec']['n_runs_per_arm']}` | "
            f"`{100*a0['hit_rate']:.1f}%` (`{a0['mean_steps_censored_at_B']:.2f}`) | "
            f"`{100*a1['hit_rate']:.1f}%` (`{a1['mean_steps_censored_at_B']:.2f}`) | "
            f"`{100*ar['hit_rate']:.1f}%` (`{ar['mean_steps_censored_at_B']:.2f}`) | "
            f"`{c01['fisher_exact_hit']['p_two_sided']:.4g}` / `{c01['fisher_exact_hit']['p_greater']:.4g}` | "
            f"`{c01['steps_censored_mwu_p_two_sided']:.4g}` / `{c01['steps_censored_mwu_p_A_lt_B']:.4g}` | "
            f"F=`{cr1['fisher_exact_hit']['p_two_sided']:.4g}` (1s `{cr1['fisher_exact_hit']['p_greater']:.4g}`), "
            f"McN=`{mc.get('p_two_sided', 1.0):.4g}` (1s `{mc.get('p_greater', 1.0):.4g}`) |"
        )
    lines.append("")
    lines.append("### Final Mean `C_step_cond`, Online-Melt Comparison & Separate `3.000b` Canonical Identity Stress Test")
    lines.append("")
    lines.append(
        "| Universe | `P0` Final `C_step_cond` | `P1` Final `C_step_cond` | `P1_RESET` Final (Cost) | "
        "`P1_RESET_ONLINE_MELT` Hit / Final (Cost) | Canonical `3.00b` Identity Hit / Steps (`P0 vs Id` Fisher 1s `p`) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for uname in ("ECA", "KBN", "TM", "THRESHOLD_NET"):
        u = results["universes"][uname]
        a0 = u["arms"]["P0"]
        a1 = u["arms"]["P1"]
        ar = u["arms"]["P1_RESET"]
        am = u["arms"]["P1_RESET_ONLINE_MELT"]
        aid = u["arms"]["CANONICAL_3BIT_IDENTITY"]
        cid = u["comparisons"]["P0_vs_CANONICAL_3BIT_IDENTITY"]
        lines.append(
            f"| **`{uname}`** | `{a0['mean_final_C_step_cond']:.4f}b` | `{a1['mean_final_C_step_cond']:.4f}b` | "
            f"`{ar['mean_final_C_step_cond']:.4f}b` (`{ar['mean_melt_steps_used']:.2f}` st) | "
            f"`{100*am['hit_rate']:.1f}%` / `{am['mean_final_C_step_cond']:.4f}b` (`{am['mean_melt_steps_used']:.2f}` st) | "
            f"`{100*aid['hit_rate']:.1f}%` / `{aid['mean_steps_censored_at_B']:.1f}` st (`p={cid['fisher_exact_hit']['p_greater']:.4g}`) |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Shortest 1-Edit Graph Distance (`H2`), Within-`P1` Memory-Depth Slope, & Detour-Through-`P0` Signature")
    lines.append("")
    lines.append("### 3.1 Graph Distance (`P0` vs `P1` to Nearest Target)")
    lines.append("")
    lines.append("| Universe | Primary Distance Method | `d(P0 -> Tgt)` | `d(P1 -> Tgt)` | `P1 - P0` (`p_perm` 2s / `P1>P0`) | Local BFS `d(P0/P1 -> Tgt)` | Local BFS `d(P0/P1 -> P2)` |")
    lines.append("|---|---|---:|---:|---|---:|---:|")
    for uname in ("ECA", "KBN", "TM", "THRESHOLD_NET"):
        u = results["universes"][uname]
        gd = u["graph_distance"]
        pt = gd["primary_target"]
        p2t = gd["p2_periodic_target"]
        st_key = "stats" if "stats" in pt else ("stats_exact_pool_dist" if "stats_exact_pool_dist" in pt else "stats_dist")
        st = pt[st_key]
        lb_t = f"`{pt['local_bfs_d_mean_P0']:.2f}` / `{pt['local_bfs_d_mean_P1']:.2f}`" if "local_bfs_d_mean_P0" in pt else f"`{pt['d_mean_P0']:.2f}` / `{pt['d_mean_P1']:.2f}`"
        lb_p2 = f"`{p2t['local_bfs_d_mean_P0']:.2f}` / `{p2t['local_bfs_d_mean_P1']:.2f}`" if "local_bfs_d_mean_P0" in p2t else f"`{p2t['d_mean_P0']:.2f}` / `{p2t['d_mean_P1']:.2f}`"
        lines.append(
            f"| **`{uname}`** | `{gd['method']}` | `{pt['d_mean_P0']:.3f}` | `{pt['d_mean_P1']:.3f}` | "
            f"`{pt['d_mean_P1'] - pt['d_mean_P0']:+.3f}` (`{st['p_diff_two_sided']:.4g}` / `{st['p_diff_greater']:.4g}`) | "
            f"{lb_t} | {lb_p2} |"
        )
    lines.append("")
    lines.append("### 3.2 Within-`P1` Memory-Depth Trap Slope (`100%` Natural `P1` Pool: Shallow vs Deep Split)")
    lines.append("")
    lines.append(
        "| Universe | Natural `init_C_mem` `[min..max]` | `rho(C_mem, hit)` (`p` 2s / `<0`) | `rho(C_mem, steps)` (`p` 2s / `>0`) | "
        "Shallow Half Hit (Steps) | Deep Half Hit (Steps) | Fisher `p` (Shallow > Deep) |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for uname in ("ECA", "KBN", "TM", "THRESHOLD_NET"):
        w = results["universes"][uname]["within_p1_memory_depth"]
        rh = w["rho_init_C_mem_vs_hit_success"]
        rs = w["rho_init_C_mem_vs_steps_to_hit_censored"]
        bot = w["bottom_half_shallow"]
        top = w["top_half_deep"]
        lines.append(
            f"| **`{uname}`** | `[{w['init_C_mem_min']:.2f}..{w['init_C_mem_max']:.2f}]` | "
            f"`{rh['rho']:+.3f}` (`{rh['p_two_sided']:.4g}` / `{rh['p_less']:.4g}`) | "
            f"`{rs['rho']:+.3f}` (`{rs['p_two_sided']:.4g}` / `{rs['p_greater']:.4g}`) | "
            f"`{100*bot['hit_rate']:.1f}%` (`{bot['mean_steps_censored']:.1f}`) | "
            f"`{100*top['hit_rate']:.1f}%` (`{top['mean_steps_censored']:.1f}`) | "
            f"`{w['shallow_vs_deep_fisher']['p_greater']:.4g}` |"
        )
    lines.append("")
    lines.append("### 3.3 Detour-Through-`P0` / Memory-Erasure Signature on Successful `P1 -> Target` Runs")
    lines.append("")
    lines.append(
        "| Universe | Succ `P1` Runs | `C_mem` Drop `>=50%` Strictly Before Hit | `C_mem` Drop `>=50%` By Hit | "
        "Transient `P0_TRIVIAL` Strictly Before Hit | Transient `C_mem<=0.05` Strictly Before Hit | "
        "Mean `C_mem` (`init -> min_pre -> hit`) | Failed `P1` Mean Final `C_mem` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
    for uname in ("ECA", "KBN", "TM", "THRESHOLD_NET"):
        d = results["universes"][uname]["detour_through_p0_signature"]
        lines.append(
            f"| **`{uname}`** | `{d['n_successful_p1_runs']}` | "
            f"`{100*d['frac_drop50_strictly_before_hit']:.1f}%` (`{d['count_drop50_strictly_before_hit']}/{d['n_successful_p1_runs']}`) | "
            f"`{100*d['frac_drop50_at_or_before_hit']:.1f}%` (`{d['count_drop50_at_or_before_hit']}/{d['n_successful_p1_runs']}`) | "
            f"`{100*d['frac_transient_P0_phase_strictly_before_hit']:.1f}%` (`{d['count_transient_P0_phase_strictly_before_hit']}/{d['n_successful_p1_runs']}`) | "
            f"`{100*d['frac_transient_low_Cmem_le005_strictly_before_hit']:.1f}%` (`{d['count_transient_low_Cmem_le005_strictly_before_hit']}/{d['n_successful_p1_runs']}`) | "
            f"`{d['succ_mean_init_C_mem']:.2f} -> {d['succ_mean_min_C_mem_strictly_before_hit']:.2f} -> {d['succ_mean_C_mem_at_hit']:.2f}` | "
            f"`{d['fail_mean_final_C_mem']:.2f}b` (`{d['n_failed_p1_runs']}` failed) |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Secondary Target Robustness (`P2_PERIODIC` Reachability & Non-Homeostatic Dynamic Control)")
    lines.append("")
    lines.append(
        "*Note on 1-head TM activity ceiling*: A 1-head Turing Machine on `L=31` flips at most `1/31 = 0.03226` tape cells/step, "
        "so `activity >= 0.05` is mathematically unreachable (`0.0%`); we therefore report BOTH `act>=0.05 & C>=0.50` AND active-phase `act>=0.01 & C>=0.50`."
    )
    lines.append("")
    lines.append(
        "| Universe | Pure `P2` Walk: `P0` Hit (Steps) | Pure `P2` Walk: `P1` Hit (Steps) | Pure `P2` Walk: `P1_RESET` Hit (Steps) | "
        "`P0 vs P1` Pure `P2` Steps `p` (1s) | Dyn `act>=0.05 & C>=0.50` (`P0/P1/RST`) | Active-Phase `act>=0.01 & C>=0.50` (`P0/P1/RST`) |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for uname in ("ECA", "KBN", "TM", "THRESHOLD_NET"):
        u = results["universes"][uname]
        p2 = u["secondary_p2_periodic_check"]
        a0, a1, ar = u["arms"]["P0"], u["arms"]["P1"], u["arms"]["P1_RESET"]
        lines.append(
            f"| **`{uname}`** | `{100*p2['P0']['hit_rate']:.1f}%` (`{p2['P0']['mean_steps_censored']:.2f}`) | "
            f"`{100*p2['P1']['hit_rate']:.1f}%` (`{p2['P1']['mean_steps_censored']:.2f}`) | "
            f"`{100*p2['P1_RESET']['hit_rate']:.1f}%` (`{p2['P1_RESET']['mean_steps_censored']:.2f}`) | "
            f"`{p2['P0_vs_P1']['steps_perm_p_P0_lt_P1']:.4g}` | "
            f"`{100*a0['secondary_dyn_target_hit_rate']:.1f}% / {100*a1['secondary_dyn_target_hit_rate']:.1f}% / {100*ar['secondary_dyn_target_hit_rate']:.1f}%` | "
            f"`{100*a0['secondary_dyn_active_phase_hit_rate']:.1f}% / {100*a1['secondary_dyn_active_phase_hit_rate']:.1f}% / {100*ar['secondary_dyn_active_phase_hit_rate']:.1f}%` |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. KBN Exact Same-Wiring Paired Control (Zero Wiring Confound Audit)")
    lines.append("")
    kbn = results["universes"]["KBN"]
    k_sw = kbn["comparisons"]["P0_SAME_WIRING_vs_P1_FIRST40"]
    lines.append(
        f"- **KBN Exact Same-Wiring Paired Control (`n=40`)**: `P0_SAME_WIRING` hit rate = "
        f"`{100*kbn['arms']['P0_SAME_WIRING_PAIRED']['hit_rate']:.1f}%` (steps `{kbn['arms']['P0_SAME_WIRING_PAIRED']['mean_steps_censored_at_B']:.2f}`) "
        f"vs matched `P1[:40]` (`diff = {100*k_sw['hit_rate_diff_A_minus_B']:+.1f}%`, Fisher 1s `p = {k_sw['fisher_exact_hit']['p_greater']:.4g}`, "
        f"paired McNemar 1s `p = {k_sw['paired_mcnemar_hit']['p_greater']:.4g}`, paired steps 1s `p = {k_sw['paired_steps_perm']['p_less']:.4g}`)."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()
    print(f"[G3-A] Starting Division I Gate 3 Memory Trap Test (seed={MASTER_SEED}, workers={N_WORKERS})", flush=True)

    pruning_check = verify_pruned_cmi_exactness()
    print(f"[G3-A] Exact CMI branch-and-bound self-test PASSED (max_err={pruning_check['max_abs_error']:.2e})", flush=True)

    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        print("[G3-A] 1/4 Running ECA (Prime Ring L=31, Exhaustive 256)...", flush=True)
        eca_res, eca_tbl = run_eca_universe(pool)
        print(
            f"[G3-A]   ECA done in {eca_res['elapsed_sec']:.2f}s | "
            f"P0={100*eca_res['arms']['P0']['hit_rate']:.1f}% ({eca_res['arms']['P0']['mean_steps_censored_at_B']:.1f}st) | "
            f"P1={100*eca_res['arms']['P1']['hit_rate']:.1f}% ({eca_res['arms']['P1']['mean_steps_censored_at_B']:.1f}st) | "
            f"P1_RST={100*eca_res['arms']['P1_RESET']['hit_rate']:.1f}% ({eca_res['arms']['P1_RESET']['mean_steps_censored_at_B']:.1f}st)",
            flush=True,
        )

        print("[G3-A] Running mandatory Dead-Rock / Identity / Spoof checks across ALL 4 universes...", flush=True)
        dead_rock_checks, dead_rock_summary = run_dead_rock_and_control_checks(eca_tbl)
        print(
            f"[G3-A]   Controls PASSED: {dead_rock_summary['dead_rock_count']} dead rocks (0.000b exact), "
            f"{dead_rock_summary['positive_identity_count']} identities (3.000b exact), "
            f"{dead_rock_summary['adversarial_spoof_count']} spoofs (0.000b exact)",
            flush=True,
        )

        print("[G3-A] 2/4 Running KBN (N=8, K_in=2, T=48, 100% pure uniform starters)...", flush=True)
        kbn_res = run_kbn_universe(pool)
        print(
            f"[G3-A]   KBN done in {kbn_res['elapsed_sec']:.2f}s | "
            f"P0={100*kbn_res['arms']['P0']['hit_rate']:.1f}% ({kbn_res['arms']['P0']['mean_steps_censored_at_B']:.1f}st) | "
            f"P1={100*kbn_res['arms']['P1']['hit_rate']:.1f}% ({kbn_res['arms']['P1']['mean_steps_censored_at_B']:.1f}st) | "
            f"P1_RST={100*kbn_res['arms']['P1_RESET']['hit_rate']:.1f}% ({kbn_res['arms']['P1_RESET']['mean_steps_censored_at_B']:.1f}st)",
            flush=True,
        )

        print("[G3-A] 3/4 Running TM (3-state 2-symbol, Prime Tape L=31, T=96)...", flush=True)
        tm_res = run_tm_universe(pool)
        print(
            f"[G3-A]   TM done in {tm_res['elapsed_sec']:.2f}s | "
            f"P0={100*tm_res['arms']['P0']['hit_rate']:.1f}% ({tm_res['arms']['P0']['mean_steps_censored_at_B']:.1f}st) | "
            f"P1={100*tm_res['arms']['P1']['hit_rate']:.1f}% ({tm_res['arms']['P1']['mean_steps_censored_at_B']:.1f}st) | "
            f"P1_RST={100*tm_res['arms']['P1_RESET']['hit_rate']:.1f}% ({tm_res['arms']['P1_RESET']['mean_steps_censored_at_B']:.1f}st)",
            flush=True,
        )

        print("[G3-A] 4/4 Running THRESHOLD_NET (Unseen 4th Universe: 8-Node Signed Integer Ising Ring, 100% pure uniform starters)...", flush=True)
        th_res = run_thresh_universe(pool)
        print(
            f"[G3-A]   THRESHOLD_NET done in {th_res['elapsed_sec']:.2f}s | "
            f"P0={100*th_res['arms']['P0']['hit_rate']:.1f}% ({th_res['arms']['P0']['mean_steps_censored_at_B']:.1f}st) | "
            f"P1={100*th_res['arms']['P1']['hit_rate']:.1f}% ({th_res['arms']['P1']['mean_steps_censored_at_B']:.1f}st) | "
            f"P1_RST={100*th_res['arms']['P1_RESET']['hit_rate']:.1f}% ({th_res['arms']['P1_RESET']['mean_steps_censored_at_B']:.1f}st)",
            flush=True,
        )

    total_elapsed = round(time.time() - t_start, 3)

    univs = {
        "ECA": eca_res,
        "KBN": kbn_res,
        "TM": tm_res,
        "THRESHOLD_NET": th_res,
    }
    cross_summary = {
        "n_universes": 4,
        "universes_P0_hit_gt_P1": [u for u, d in univs.items() if d["arms"]["P0"]["hit_rate"] > d["arms"]["P1"]["hit_rate"]],
        "universes_P0_steps_lt_P1": [u for u, d in univs.items() if d["arms"]["P0"]["mean_steps_censored_at_B"] < d["arms"]["P1"]["mean_steps_censored_at_B"]],
        "universes_P0_hit_gt_canonical_3bit_identity": [u for u, d in univs.items() if d["arms"]["P0"]["hit_rate"] > d["arms"]["CANONICAL_3BIT_IDENTITY"]["hit_rate"]],
        "universes_P1_RESET_hit_gt_P1": [u for u, d in univs.items() if d["arms"]["P1_RESET"]["hit_rate"] > d["arms"]["P1"]["hit_rate"]],
        "universes_P1_RESET_steps_lt_P1": [u for u, d in univs.items() if d["arms"]["P1_RESET"]["mean_steps_censored_at_B"] < d["arms"]["P1"]["mean_steps_censored_at_B"]],
        "universes_d_P0_lt_d_P1_primary": [u for u, d in univs.items() if d["graph_distance"]["primary_target"]["d_mean_P0"] < d["graph_distance"]["primary_target"]["d_mean_P1"]],
        "universes_local_bfs_d_P0_lt_P1_primary": [
            u for u, d in univs.items()
            if d["graph_distance"]["primary_target"].get("local_bfs_d_mean_P0", d["graph_distance"]["primary_target"]["d_mean_P0"])
            < d["graph_distance"]["primary_target"].get("local_bfs_d_mean_P1", d["graph_distance"]["primary_target"]["d_mean_P1"])
        ],
        "universes_within_P1_rho_hit_neg": [u for u, d in univs.items() if d["within_p1_memory_depth"]["rho_init_C_mem_vs_hit_success"]["rho"] < 0.0],
        "universes_within_P1_rho_steps_pos": [u for u, d in univs.items() if d["within_p1_memory_depth"]["rho_init_C_mem_vs_steps_to_hit_censored"]["rho"] > 0.0],
        "universes_P0_beats_P1_on_pure_P2_steps": [u for u, d in univs.items() if d["secondary_p2_periodic_check"]["P0"]["mean_steps_censored"] < d["secondary_p2_periodic_check"]["P1"]["mean_steps_censored"]],
    }

    results: Dict[str, Any] = {
        "meta": {
            "experiment": "Gate3_Test_G3A_Evo_Memory_Trap",
            "division": "div1_cartography",
            "python_version": platform.python_version(),
            "master_seed": MASTER_SEED,
            "workers": N_WORKERS,
            "n_perm": N_PERM,
            "n_stat_perm": N_STAT_PERM,
            "n_balanced_trials": 64,
            "primary_target_C_step_cond_bits": PRIMARY_TARGET_BITS,
            "secondary_dyn_target": {"activity_min": SECONDARY_DYN_ACT, "C_step_cond_min": SECONDARY_DYN_BITS},
            "pruning_check": pruning_check,
            "total_elapsed_sec": total_elapsed,
        },
        "dead_rock_checks": dead_rock_checks,
        "dead_rock_checks_summary": dead_rock_summary,
        "cross_universe_summary": cross_summary,
        "universes": univs,
    }

    assert_finite_json(results)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True, allow_nan=False)

    md_text = render_summary_markdown(results)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write(md_text)

    print(f"[G3-A] COMPLETE in {total_elapsed:.2f}s -> wrote {OUT_JSON.name} & {OUT_MD.name}", flush=True)


if __name__ == "__main__":
    main()
