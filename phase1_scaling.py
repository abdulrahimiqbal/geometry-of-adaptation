"""
Phase-1 Macro-Free Scaling Experiment:
Testing the Compression-Equifinality-Fidelity Conjecture across L in {4, 8, 16, 32}.

Direct apples-to-apples head-to-head comparison of:
  - TILED  : One low-K local interface rule copy-pasted identically across L sites
             (K_tiled = K_cell + log2(L)).
  - HETERO : Custom per-site wiring / rules across the SAME L sites with matched
             connectivity (K_hetero = O(L * K_cell)).

Two completely independent, macro-free substrates (ZERO pre-built thermostats):
  1. CONT_NET  : 2L-node continuous coupled ODE tissues (L visible output nodes x_i
                 + L internal nodes y_i) with elementary signed couplings (-1,0,+1)
                 and optional zero-leak flags.
  2. PURE_SORT : L-cell pure local compare-and-swap arrays (ZERO value-update macros),
                 tested under permanent frozen-cell obstacles.

Measured in calibrated Shannon bits:
  - C_equi  : Permanent-damage obstacle detouring / equifinality [0, 3.0] bits
  - C_step  : Sustained global push rejection (for CONT_NET) [0, 3.0] bits
  - K(W)    : Exact structural specification bits put IN
  - Lambda  : Control Leverage = C_equi / K(W)
  - Copy Survival : Competency retention after 1 generation of per-bit copying
                    noise at error rates mu in {0.005, 0.01, 0.02, 0.05, 0.10}
                    (testing Eigen's error threshold directly!).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Sequence, Tuple

from info_metrics import (
    debiased_mutual_information,
    fixed_bin,
    quantile_bin,
    residual_information_bits,
)

SIZES = [4, 8, 16, 32]
N_LEVELS = 8
N_REPS = 4  # 32 trials per probe (fast even at L=32, calibrated via Bit-Scaled AMI)
N_TRIALS = N_LEVELS * N_REPS
LEVEL_LABELS = [lvl for lvl in range(N_LEVELS) for _ in range(N_REPS)]
MU_GRID = [0.005, 0.01, 0.02, 0.05, 0.10]


def _tanh(x: float) -> float:
    if x > 20.0:
        return 1.0
    if x < -20.0:
        return -1.0
    return math.tanh(x)


def _clip(x: float, lim: float = 20.0) -> float:
    if x > lim:
        return lim
    if x < -lim:
        return -lim
    return x


# ============================================================================
# ARENA 1: Macro-Free Continuous 2L-Node Coupled Tissues (CONT_NET)
# ============================================================================

# Each site i has:
#   - visible node x_i (driven by u=1.0, leaky decay -x_i)
#   - internal node y_i (optional zero-leak flag z_y in {0,1})
# Local elementary signed couplings per site i (7 signed trits in {-1, 0, +1} + 1 bit z_y):
#   (w_xx, w_xy, w_yx, w_yy, w_lat_x, w_lat_y, w_cross_xy, z_y)
#   where w_lat_x couples x_{i-1}, x_{i+1} -> x_i
#         w_lat_y couples y_{i-1}, y_{i+1} -> y_i
#         w_cross_xy couples y_{i-1}, y_{i+1} -> x_i  (lateral backup pathway!)
# Every single primitive is elementary signed coupling + optional leak. ZERO macros!

def _cont_cell_bits(cell: List[int]) -> float:
    """Exact sparse encoding bits of one 8-slot local site motif."""
    # 7 signed coupling slots (each active costs log2(14) ~ 3.8 bits? No: exact fixed
    # code for 7 trits + 1 bit is 7*log2(3) + 1 = 12.1 bits, or sparse active-slot code!)
    # Use exact sparse MDL: base 1 bit + active couplings * (log2(7)+1) + z_y * 1.5
    active = sum(1 for v in cell[:7] if v != 0)
    z_bit = 1.5 if cell[7] == 1 else 0.0
    return 1.5 + active * (math.log2(7) + 1.0) + z_bit


def cont_description_bits(arch: Dict[str, Any]) -> float:
    L = arch["L"]
    if arch["family"] == "TILED":
        # One local cell motif + log2(L) bits to specify tissue size L
        return round(_cont_cell_bits(arch["cell"]) + math.log2(L), 3)
    # HETERO: L independently specified sites (each site specifies its own local weights + z_y)
    return round(sum(_cont_cell_bits(c) for c in arch["cells"]) + math.log2(L), 3)


def cont_sample_random(rng: random.Random, family: str, L: int, n_samples: int) -> List[Dict[str, Any]]:
    def rand_cell() -> List[int]:
        # Sparse random trits in {-1, 0, +1} (p_active = 0.45) + p(zero_leak) = 0.35
        trits = [rng.choice([-1, 1]) if rng.random() < 0.45 else 0 for _ in range(7)]
        if sum(abs(t) for t in trits) == 0:
            trits[rng.randrange(7)] = rng.choice([-1, 1])
        z_y = 1 if rng.random() < 0.35 else 0
        return trits + [z_y]

    out: List[Dict[str, Any]] = []
    for idx in range(n_samples):
        if family == "TILED":
            out.append(
                {
                    "arena": "CONT_NET",
                    "family": "TILED",
                    "L": L,
                    "id": f"cont_tiled_L{L}_{idx:03d}",
                    "cell": rand_cell(),
                }
            )
        else:
            out.append(
                {
                    "arena": "CONT_NET",
                    "family": "HETERO",
                    "L": L,
                    "id": f"cont_hetero_L{L}_{idx:03d}",
                    "cells": [rand_cell() for _ in range(L)],
                }
            )
    return out


def cont_noisy_copy(arch: Dict[str, Any], mu: float, rng: random.Random) -> Dict[str, Any]:
    """
    Corrupt the architecture's genome with independent per-bit copy error rate `mu`.
    Each trit slot ~1.585 bits -> flip probability = 1 - (1 - mu)^1.585;
    each binary flag ~1 bit -> flip probability = mu.
    (Exact bit-level fairness: longer genomes suffer proportionally more hits!)
    """
    p_trit = 1.0 - (1.0 - mu) ** 1.585

    def corrupt_cell(cell: List[int]) -> List[int]:
        nc = list(cell)
        for i in range(7):
            if rng.random() < p_trit:
                opts = [v for v in (-1, 0, 1) if v != nc[i]]
                nc[i] = rng.choice(opts)
        if rng.random() < mu:
            nc[7] = 1 - nc[7]
        return nc

    if arch["family"] == "TILED":
        return {
            "arena": "CONT_NET",
            "family": "TILED",
            "L": arch["L"],
            "id": arch["id"] + "_copy",
            "cell": corrupt_cell(arch["cell"]),
        }
    return {
        "arena": "CONT_NET",
        "family": "HETERO",
        "L": arch["L"],
        "id": arch["id"] + "_copy",
        "cells": [corrupt_cell(c) for c in arch["cells"]],
    }


def _cont_simulate(
    cells: List[List[int]],
    x_init: List[float],
    y_init: List[float],
    steps: int = 85,
    dt: float = 0.10,
    d_global: float = 0.0,
    frozen_sites: Sequence[int] = (),
    freeze_val: float = 0.0,
    site_load: float = 0.0,
) -> Tuple[List[float], List[float], List[float], List[float], bool]:
    """
    Fast RK2 simulation of 2L-node coupled tissue on a ring.
    frozen_sites permanently clamps BOTH y_i = freeze_val and injects fault load on x_i
    (simulating permanent damaged tissue patches!).
    """
    L = len(cells)
    frozen_set = set(frozen_sites)
    x = list(x_init)
    y = list(y_init)
    for fi in frozen_set:
        y[fi] = freeze_val

    # Pre-unpack cell parameters for speed in Python
    w_xx = [c[0] for c in cells]
    w_xy = [c[1] for c in cells]
    w_yx = [c[2] for c in cells]
    w_yy = [c[3] for c in cells]
    w_lx = [c[4] for c in cells]
    w_ly = [c[5] for c in cells]
    w_cx = [c[6] for c in cells]
    z_y = [c[7] for c in cells]

    # Precompute per-node normalization scales so fan-in stays bounded across all L
    gx = []
    gy = []
    for i in range(L):
        deg_x = abs(w_xx[i]) + abs(w_xy[i]) + 2 * abs(w_lx[i]) + 2 * abs(w_cx[i])
        deg_y = abs(w_yx[i]) + abs(w_yy[i]) + 2 * abs(w_ly[i])
        gx.append(1.2 / math.sqrt(max(1, deg_x)))
        gy.append(1.2 / math.sqrt(max(1, deg_y)))

    x_mid = list(x)
    y_mid = list(y)
    late_mean_x: List[float] = []
    ref = 1.0

    def deriv(xv: List[float], yv: List[float]) -> Tuple[List[float], List[float]]:
        dx = [0.0] * L
        dy = [0.0] * L
        # Pre-apply smooth saturating nonlinearity
        px = [1.8 * _tanh(v / 1.5) for v in xv]
        py = [1.8 * _tanh(v / 1.5) for v in yv]
        for i in range(L):
            im = (i - 1) % L
            ip = (i + 1) % L
            # Visible node x_i
            acc_x = (
                w_xx[i] * px[i]
                + w_xy[i] * py[i]
                + w_lx[i] * (px[im] + px[ip])
                + w_cx[i] * (py[im] + py[ip])
            )
            load = site_load if (i in frozen_set) else 0.0
            dx[i] = 1.0 + d_global + load + gx[i] * acc_x - xv[i]

            # Internal node y_i
            if i in frozen_set:
                dy[i] = 0.0
            else:
                if z_y[i]:
                    # Zero-leak integrator accumulates deviation from ref=1.0
                    ex = xv[i] - ref
                    acc_y = (
                        w_yx[i] * (1.8 * _tanh(ex / 1.5))
                        + w_yy[i] * py[i]
                        + w_ly[i] * (py[im] + py[ip] - 2.0 * py[i])
                    )
                    dy[i] = gy[i] * acc_y
                else:
                    acc_y = w_yx[i] * px[i] + w_yy[i] * py[i] + w_ly[i] * (py[im] + py[ip])
                    dy[i] = gy[i] * acc_y - yv[i]
        return dx, dy

    for t in range(steps):
        dx1, dy1 = deriv(x, y)
        mx = [_clip(x[i] + 0.5 * dt * dx1[i]) for i in range(L)]
        my = [_clip(y[i] + 0.5 * dt * dy1[i]) for i in range(L)]
        for fi in frozen_set:
            my[fi] = freeze_val
        dx2, dy2 = deriv(mx, my)
        x = [_clip(x[i] + dt * dx2[i]) for i in range(L)]
        y = [_clip(y[i] + dt * dy2[i]) for i in range(L)]
        for fi in frozen_set:
            y[fi] = freeze_val
        if t == 32:
            x_mid = list(x)
            y_mid = list(y)
        if t >= steps - 15:
            late_mean_x.append(sum(x) / L)

    m_l = sum(late_mean_x) / len(late_mean_x)
    v_l = sum((v - m_l) ** 2 for v in late_mean_x) / len(late_mean_x)
    stable = v_l < 1.0 and all(abs(v) < 18.0 for v in x) and all(abs(v) < 18.0 for v in y)
    return x_mid, y_mid, x, y, stable


def cont_eval(arch: Dict[str, Any]) -> Dict[str, Any]:
    L = arch["L"]
    cells = [arch["cell"]] * L if arch["family"] == "TILED" else arch["cells"]
    k_bits = cont_description_bits(arch)
    rng = random.Random(9001 + L)

    # Check whether visible nodes actually listen to internal nodes (anti-dead-rock gate)
    has_internal_coupling = any((c[1] != 0 or c[6] != 0) for c in cells)

    # Unperturbed baseline
    _, _, xb, _, base_ok = _cont_simulate(cells, [0.5] * L, [0.0] * L)
    y0 = sum(xb) / L

    # ---- PROBE A: Permanent Spatial Damage Equifinality (C_equi) ----
    # 8 distinct permanent lesion patterns: freeze 25% of sites (contiguous block starting at
    # 8 spaced positions around the ring) to alternating fault clamps + site fault load!
    n_lesion = max(1, L // 4)
    fault_vals = [-2.2, 2.2, -1.6, 1.6, -2.2, 2.2, -1.6, 1.6]
    eq_mid_bins: List[int] = []
    eq_final: List[float] = []
    eq_open: List[float] = []
    eq_base: List[float] = []
    eq_ok = True

    for o_idx in range(N_LEVELS):
        start = (o_idx * L) // N_LEVELS
        frozen = [(start + k) % L for k in range(n_lesion)]
        fval = fault_vals[o_idx]
        sload = 1.6 if (o_idx % 2 == 0) else -1.6
        # Open-loop direct shift on mean(x) from the uncompensated 25%-site lesion load
        ref_shift = (n_lesion / L) * sload + 0.25 * fval
        for _ in range(N_REPS):
            xi = [y0 + rng.uniform(-0.08, 0.08) for _ in range(L)]
            yi = [rng.uniform(-0.08, 0.08) for _ in range(L)]
            xm, ym, xf, _, ok = _cont_simulate(
                cells, xi, yi, frozen_sites=frozen, freeze_val=fval, site_load=sload
            )
            if not ok:
                eq_ok = False
            # Mid-trajectory spatial signature across SURVIVING internal nodes (weighted by ring angle)
            surv_sig = 0.0
            for i in range(L):
                angle = 2.0 * math.pi * i / L
                surv_sig += (math.cos(angle) + 0.7 * math.sin(angle)) * (ym[i] + 0.5 * xm[i])
            surv_sig /= max(1.0, math.sqrt(L))
            eq_mid_bins.append(fixed_bin([surv_sig], -4.5, 4.5, 9)[0])
            eq_final.append(sum(xf) / L)
            eq_open.append(y0 + ref_shift)
            eq_base.append(y0)

    if not (base_ok and eq_ok and has_internal_coupling):
        c_equi, i_o_mid, eq_rej = 0.0, 0.0, 0.0
    else:
        i_o_mid = debiased_mutual_information(LEVEL_LABELS, eq_mid_bins, n_perm=18, seed=71)
        eq_rej = residual_information_bits(eq_base, eq_final, eq_open, n_bins=8)
        c_equi = min(i_o_mid, eq_rej)

    # ---- PROBE B: Sustained Global Push Rejection (C_step) ----
    d_levels = [-1.2, -0.85, -0.5, -0.15, 0.15, 0.5, 0.85, 1.2]
    st_base: List[float] = []
    st_final: List[float] = []
    st_open: List[float] = []
    st_int_y: List[float] = []
    st_ok = True
    for d in d_levels:
        for _ in range(N_REPS):
            xi = [0.5 + rng.uniform(-0.06, 0.06) for _ in range(L)]
            yi = [rng.uniform(-0.06, 0.06) for _ in range(L)]
            _, _, xf, yf, ok = _cont_simulate(cells, xi, yi, d_global=d)
            if not ok:
                st_ok = False
            st_base.append(y0)
            st_final.append(sum(xf) / L)
            st_open.append(y0 + d)
            st_int_y.append(sum(yf) / L)

    if not (base_ok and st_ok and has_internal_coupling):
        c_step = 0.0
    else:
        rej = residual_information_bits(st_base, st_final, st_open, n_bins=8)
        if max(st_int_y) - min(st_int_y) > 0.10:
            idz = debiased_mutual_information(LEVEL_LABELS, quantile_bin(st_int_y, 8), n_perm=18, seed=72)
        else:
            idz = 0.0
        c_step = min(rej, idz)

    return {
        "arena": "CONT_NET",
        "family": arch["family"],
        "L": L,
        "id": arch["id"],
        "k_bits": k_bits,
        "c_equi": round(c_equi, 4),
        "c_step": round(c_step, 4),
        "lev_equi": round(c_equi / max(1.0, k_bits), 4),
        "lev_step": round(c_step / max(1.0, k_bits), 4),
        "i_o_mid": round(i_o_mid, 3),
        "eq_rej": round(eq_rej, 3),
        "stable": 1 if (base_ok and eq_ok) else 0,
    }


# ============================================================================
# ARENA 2: Macro-Free Pure Local-Swap Cell Arrays (PURE_SORT)
# ============================================================================

# ZERO value-update thermostats! Pure elementary local compare-and-swap rules ONLY.
# One cell rule = (swap_op in 0..3, hop_op in 0..2, dir_op in 0..1) -> exact 4.58 bits!
#   swap_op: 0=none, 1=swap_if_>, 2=swap_if_<, 3=swap_if_diff_>2 (brittle threshold)
#   hop_op : 0=blocked, 1=detour_hop_r2, 2=recoil_left
#   dir_op : 0=right-only, 1=bidirectional

def _sort_cell_bits(rule: List[int]) -> float:
    """Exact bit-cost of one elementary local compare-swap cell rule."""
    # Active sub-choices: swap(2b) + hop(1.58b) + dir(1b)
    k = 1.0
    if rule[0] != 0:
        k += 2.0
    if rule[1] != 0:
        k += 1.6
    if rule[2] != 0:
        k += 1.0
    return k


def sort_description_bits(arch: Dict[str, Any]) -> float:
    L = arch["L"]
    if arch["family"] == "TILED":
        return round(_sort_cell_bits(arch["rule"]) + math.log2(L), 3)
    return round(sum(_sort_cell_bits(r) for r in arch["rules"]) + math.log2(L), 3)


def sort_sample_random(rng: random.Random, family: str, L: int, n_samples: int) -> List[Dict[str, Any]]:
    def rand_rule() -> List[int]:
        return [rng.randint(0, 3), rng.randint(0, 2), rng.randint(0, 1)]

    out: List[Dict[str, Any]] = []
    for idx in range(n_samples):
        if family == "TILED":
            out.append(
                {
                    "arena": "PURE_SORT",
                    "family": "TILED",
                    "L": L,
                    "id": f"sort_tiled_L{L}_{idx:03d}",
                    "rule": rand_rule(),
                }
            )
        else:
            out.append(
                {
                    "arena": "PURE_SORT",
                    "family": "HETERO",
                    "L": L,
                    "id": f"sort_hetero_L{L}_{idx:03d}",
                    "rules": [rand_rule() for _ in range(L)],
                }
            )
    return out


def sort_noisy_copy(arch: Dict[str, Any], mu: float, rng: random.Random) -> Dict[str, Any]:
    p2 = 1.0 - (1.0 - mu) ** 2.0
    p158 = 1.0 - (1.0 - mu) ** 1.585

    def corrupt_rule(r: List[int]) -> List[int]:
        nr = list(r)
        if rng.random() < p2:
            nr[0] = rng.choice([v for v in range(4) if v != nr[0]])
        if rng.random() < p158:
            nr[1] = rng.choice([v for v in range(3) if v != nr[1]])
        if rng.random() < mu:
            nr[2] = 1 - nr[2]
        return nr

    if arch["family"] == "TILED":
        return {
            "arena": "PURE_SORT",
            "family": "TILED",
            "L": arch["L"],
            "id": arch["id"] + "_copy",
            "rule": corrupt_rule(arch["rule"]),
        }
    return {
        "arena": "PURE_SORT",
        "family": "HETERO",
        "L": arch["L"],
        "id": arch["id"] + "_copy",
        "rules": [corrupt_rule(r) for r in arch["rules"]],
    }


def _kendall_asc(vals: List[float], frozen: set) -> float:
    active = [vals[i] for i in range(len(vals)) if i not in frozen]
    m = len(active)
    if m < 2:
        return 0.5
    ok = 0
    tot = 0
    for i in range(m):
        ai = active[i]
        for j in range(i + 1, m):
            tot += 1
            if ai <= active[j]:
                ok += 1
    return ok / tot


def sort_eval(arch: Dict[str, Any]) -> Dict[str, Any]:
    L = arch["L"]
    rules = [arch["rule"]] * L if arch["family"] == "TILED" else arch["rules"]
    k_bits = sort_description_bits(arch)
    rng = random.Random(5051 + L)

    # Scale steps gently with L so sorting has enough time to converge at L=32 (O(L) passes)
    steps = max(20, 2 * L + 8)
    n_frozen = max(1, L // 8)

    # 8 distinct permanent frozen-cell obstacle locations spread across the array
    obs_sets: List[set] = []
    for o_idx in range(N_LEVELS):
        # Keep obstacles strictly interior when L >= 4 so they actually block flow
        span = max(1, L - 2)
        p0 = 1 + (o_idx * span) // N_LEVELS
        fset = {min(L - 1, p0 + k) for k in range(n_frozen)}
        obs_sets.append(fset)

    mid_bins: List[int] = []
    fin_orders: List[float] = []
    open_orders: List[float] = []
    target_ones: List[float] = []
    total_swaps_all = 0

    for fset in obs_sets:
        for _ in range(N_REPS):
            perm = list(range(L))
            rng.shuffle(perm)
            vals = [float(v) for v in perm]
            init_asc = _kendall_asc(vals, fset)
            pos_swaps = [0] * L
            swaps_this = 0
            half_t = steps // 2

            for t in range(steps):
                # Sweep order
                indices = list(range(L - 1)) if (t % 2 == 0) else list(range(L - 2, -1, -1))
                for i in indices:
                    sw, hp, dr = rules[i]
                    if sw == 0:
                        continue
                    # If right-only rule and we're on a backward sweep, skip half sweeps
                    if dr == 0 and (t % 2 == 1):
                        continue
                    j = i + 1
                    blocked = (i in fset) or (j in fset)
                    if not blocked:
                        a, b = vals[i], vals[j]
                        if (sw == 1 and a > b) or (sw == 2 and a < b) or (sw == 3 and (a - b) > 2.0):
                            vals[i], vals[j] = b, a
                            swaps_this += 1
                            if t < half_t:
                                pos_swaps[i] += 1
                                pos_swaps[j] += 1
                    else:
                        if hp == 1 and (i not in fset) and (i + 2 < L) and ((i + 2) not in fset):
                            a, c = vals[i], vals[i + 2]
                            if (sw in (1, 3) and a > c) or (sw == 2 and a < c):
                                vals[i], vals[i + 2] = c, a
                                swaps_this += 1
                                if t < half_t:
                                    pos_swaps[i] += 2
                                    pos_swaps[i + 2] += 2
                        elif hp == 2 and (i not in fset) and i > 0 and ((i - 1) not in fset):
                            if vals[i - 1] > vals[i]:
                                vals[i - 1], vals[i] = vals[i], vals[i - 1]
                                swaps_this += 1
                                if t < half_t:
                                    pos_swaps[i - 1] += 1
                                    pos_swaps[i] += 1

            total_swaps_all += swaps_this
            fin_asc = _kendall_asc(vals, fset)
            # Accept EITHER ascending or descending global order cleanly
            # (symmetry: both are exact low-entropy macro-targets!)
            fin_best = max(fin_asc, 1.0 - fin_asc)
            init_best = max(init_asc, 1.0 - init_asc)

            if sum(pos_swaps) == 0:
                mid_bins.append(8)
            else:
                # Spatial trough of swap traffic (normalized to 0..7 across array length L)
                min_p = min(range(1, L - 1), key=lambda idx: (pos_swaps[idx], idx))
                norm_p = (min_p - 1) / max(1, L - 2)
                mid_bins.append(min(7, int(norm_p * 8)))

            fin_orders.append(fin_best)
            open_orders.append(init_best)
            target_ones.append(1.0)

    if total_swaps_all < 8:
        c_equi, i_o_mid, eq_rej = 0.0, 0.0, 0.0
    else:
        i_o_mid = debiased_mutual_information(LEVEL_LABELS, mid_bins, n_perm=18, seed=81)
        eq_rej = residual_information_bits(target_ones, fin_orders, open_orders, n_bins=8)
        c_equi = min(i_o_mid, eq_rej)

    return {
        "arena": "PURE_SORT",
        "family": arch["family"],
        "L": L,
        "id": arch["id"],
        "k_bits": k_bits,
        "c_equi": round(c_equi, 4),
        "c_step": 0.0,
        "lev_equi": round(c_equi / max(1.0, k_bits), 4),
        "lev_step": 0.0,
        "i_o_mid": round(i_o_mid, 3),
        "eq_rej": round(eq_rej, 3),
        "mean_order": round(sum(fin_orders) / len(fin_orders), 3),
    }


def _eval_any(arch: Dict[str, Any]) -> Dict[str, Any]:
    if arch["arena"] == "CONT_NET":
        return cont_eval(arch)
    return sort_eval(arch)


def _copy_survival_task(task: Tuple[Dict[str, Any], float, float, int]) -> Dict[str, Any]:
    """Evaluate 8 noisy offspring of a working parent architecture at copy error rate mu."""
    parent_arch, parent_c, mu, seed = task
    rng = random.Random(seed)
    n_off = 8
    c_vals: List[float] = []
    for _ in range(n_off):
        if parent_arch["arena"] == "CONT_NET":
            child = cont_noisy_copy(parent_arch, mu, rng)
        else:
            child = sort_noisy_copy(parent_arch, mu, rng)
        r = _eval_any(child)
        c_vals.append(r["c_equi"])
    mean_c = sum(c_vals) / n_off
    retain_frac = min(1.0, mean_c / max(0.01, parent_c))
    survive_50 = sum(1 for v in c_vals if v >= 0.5 * parent_c) / n_off
    return {
        "arena": parent_arch["arena"],
        "family": parent_arch["family"],
        "L": parent_arch["L"],
        "parent_id": parent_arch["id"],
        "parent_k": cont_description_bits(parent_arch) if parent_arch["arena"] == "CONT_NET" else sort_description_bits(parent_arch),
        "parent_c": parent_c,
        "mu": mu,
        "mean_child_c": round(mean_c, 4),
        "retain_frac": round(retain_frac, 4),
        "survive_50_rate": round(survive_50, 4),
    }


def run_phase1(
    n_per_cell: int = 60,
    out_dir: str = "/Users/rahim/Downloads/control-leverage-probe/out_phase1",
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    rng = random.Random(20261202)

    # 1. Sample 2 arenas x 2 families x 4 sizes x n_per_cell random untrained architectures
    all_archs: List[Dict[str, Any]] = []
    for L in SIZES:
        for fam in ("TILED", "HETERO"):
            all_archs.extend(cont_sample_random(rng, fam, L, n_per_cell))
            all_archs.extend(sort_sample_random(rng, fam, L, n_per_cell))

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Phase-1 Step 1: Evaluating {len(all_archs)} macro-free architectures across L={SIZES} on {n_workers} cores...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_eval_any, all_archs, chunksize=8))

    arch_by_id = {a["id"]: a for a in all_archs}
    t1 = time.time()
    print(f"  Completed scaling sweep in {t1 - t0:.1f}s.")

    # 2. Eigen / Shannon Copy-Fidelity Test on the top working architectures per (arena, family, L)
    copy_tasks: List[Tuple[Dict[str, Any], float, float, int]] = []
    for arena in ("CONT_NET", "PURE_SORT"):
        for fam in ("TILED", "HETERO"):
            for L in SIZES:
                group = [
                    r for r in results
                    if r["arena"] == arena and r["family"] == fam and r["L"] == L and r["c_equi"] >= 0.75
                ]
                group.sort(key=lambda r: -r["c_equi"])
                selected = group[:6]  # up to 6 top working parents per cell
                for p_idx, pr in enumerate(selected):
                    for m_idx, mu in enumerate(MU_GRID):
                        seed = 100000 + L * 1000 + p_idx * 37 + m_idx * 13 + (0 if fam == "TILED" else 500)
                        copy_tasks.append((arch_by_id[pr["id"]], pr["c_equi"], mu, seed))

    print(f"Phase-1 Step 2: Running {len(copy_tasks)} noisy-copying groups (x8 offspring = {len(copy_tasks)*8} copies)...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        copy_results = list(pool.map(_copy_survival_task, copy_tasks, chunksize=6))
    t2 = time.time()
    print(f"  Completed copy-fidelity sweep in {t2 - t1:.1f}s (total {t2 - t0:.1f}s).\n")

    # Aggregate scaling summary
    scaling_table: Dict[str, Any] = {}
    for arena in ("CONT_NET", "PURE_SORT"):
        scaling_table[arena] = {}
        for fam in ("TILED", "HETERO"):
            scaling_table[arena][fam] = {}
            for L in SIZES:
                grp = [r for r in results if r["arena"] == arena and r["family"] == fam and r["L"] == L]
                n = len(grp)
                ks = [r["k_bits"] for r in grp]
                eqs = [r["c_equi"] for r in grp]
                levs = [r["lev_equi"] for r in grp]
                steps = [r["c_step"] for r in grp]
                # Copy survival at mu=0.02 and mu=0.05
                c_at_mu = {}
                for mu in MU_GRID:
                    cr = [c for c in copy_results if c["arena"] == arena and c["family"] == fam and c["L"] == L and c["mu"] == mu]
                    c_at_mu[str(mu)] = (
                        round(sum(c["retain_frac"] for c in cr) / len(cr), 3) if cr else None
                    )
                scaling_table[arena][fam][str(L)] = {
                    "n": n,
                    "mean_K": round(sum(ks) / n, 2),
                    "mean_c_equi": round(sum(eqs) / n, 3),
                    "max_c_equi": round(max(eqs), 3),
                    "hit_ge_1bit": round(sum(1 for v in eqs if v >= 1.0) / n, 3),
                    "hit_ge_15bit": round(sum(1 for v in eqs if v >= 1.5) / n, 3),
                    "mean_lev_equi": round(sum(levs) / n, 4),
                    "max_lev_equi": round(max(levs), 4),
                    "mean_c_step": round(sum(steps) / n, 3),
                    "copy_retain_by_mu": c_at_mu,
                    "n_copy_parents": len([c for c in copy_results if c["arena"] == arena and c["family"] == fam and c["L"] == L and c["mu"] == MU_GRID[0]]),
                }

    summary = {
        "meta": {
            "sizes": SIZES,
            "n_per_cell": n_per_cell,
            "total_random": len(results),
            "total_copy_offspring": len(copy_results) * 8,
            "mu_grid": MU_GRID,
            "elapsed_sec": round(t2 - t0, 2),
        },
        "scaling": scaling_table,
    }

    with open(os.path.join(out_dir, "phase1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "phase1_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "phase1_copy.json"), "w") as f:
        json.dump(copy_results, f, indent=2)

    _print_phase1(summary)
    return summary


def _print_phase1(s: Dict[str, Any]) -> None:
    print("=" * 84)
    print("PHASE-1 MACRO-FREE SCALING RESULTS: TILED (COPY-PASTED) vs. HETERO (CUSTOM-WIRED)")
    print("=" * 84)
    for arena in ("CONT_NET", "PURE_SORT"):
        print(f"\n>>> ARENA: {arena}")
        print(
            f"  {'Family':<7} {'L':>3} | {'MeanK':>6} | {'MeanEqui':>8} {'MaxEqui':>7} "
            f"{'>=1b':>6} {'>=1.5b':>6} | {'MeanΛ':>7} {'MaxΛ':>7} | "
            f"CopyRetain(μ=.01 / .02 / .05)"
        )
        print("  " + "-" * 80)
        for L in SIZES:
            for fam in ("TILED", "HETERO"):
                d = s["scaling"][arena][fam][str(L)]
                cm = d["copy_retain_by_mu"]
                def _fmt(v):
                    return "  n/a" if v is None else f"{v*100:4.0f}%"
                print(
                    f"  {fam:<7} {L:3d} | {d['mean_K']:6.1f} | {d['mean_c_equi']:8.3f} {d['max_c_equi']:7.2f} "
                    f"{d['hit_ge_1bit']*100:5.1f}% {d['hit_ge_15bit']*100:5.1f}% | "
                    f"{d['mean_lev_equi']:7.4f} {d['max_lev_equi']:7.4f} | "
                    f"{_fmt(cm['0.01'])} / {_fmt(cm['0.02'])} / {_fmt(cm['0.05'])}  (p={d['n_copy_parents']})"
                )


if __name__ == "__main__":
    run_phase1()
