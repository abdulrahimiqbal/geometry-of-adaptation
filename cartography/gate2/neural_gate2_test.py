#!/usr/bin/env python3
"""
Project Cartography — Gate 2, Division IV (Frontier Neural & AI Substrates)
===========================================================================

Tests the three Gate 1 surviving Ocean invariants (LAW-1, LAW-2, LAW-3) plus the
Algorithmic Channel Sandwich directly on REAL analytical-BPTT + Adam gradient-trained
neural networks in pure Python 3.14 (stdlib only + info_metrics.py).

Experiments:
  EXP_N1 : LAW-1 Shared-Port Capacity Simplex & Dual-Schedule State Tax
           (dim_Z=0 memoryless 3-unit RNN vs dim_Z=4 hidden-sink RNN;
            same_schedule Pareto simplex vs dual_schedule temporal discrimination)
  EXP_N2 : LAW-2 Full-Symmetry Weight-Shared Tiled NCA vs Orthogonal Hidden
           Channels vs Unshared Per-Site MLP + Eigen 5-Gen Noisy Copy Ceiling
           (100% autonomous L=16 periodic 1D ring, radius-1 stencil, 3-cell window Y)
  EXP_N3 : LAW-3 1-Edit Quantized Weight-Mutation Behavioral Adjacency & BPTT
           Stepping-Stone Trajectories (256 base 4-bit quantized 1D Tiled NCAs x
           8 exact 1-bit flips = 2,048 1-edit edges; V5_Pure_Quantile_60_85 +
           fixed thresholds; cross-formalism correlation vs Gate 1 ECA/KBN/TM
           with exact 120-perm Mantel & beyond-1D-walk partial correlation;
           30 QAT-STE BPTT trajectories + converged 1-bit neighborhood audit)

Mandatory Epistemic & Probe Standards:
  - Upgraded Conditional Ashby Sink Gating:
      C_step_cond = min(C_step_rej, I_adj(D; Z | Y_dist))
  - Explicit Dead-Rock (W=0 -> exact 0.000 bits on C_mem, C_step_cond, C_equi)
    and Identity Pass-Through (C_mem = 3.000 bits, C_step_cond = 0.000 bits)
    controls across ALL 3 experiments, plus size-matched random-weight null models.
  - Balanced uniform background suites across all 8 levels 0..7 (8x8x4 = 256 trials).
  - Zero NaN / Infinity in all JSON outputs.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import platform
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Sequence, Tuple

# Ensure workspace root is importable for info_metrics.py
ROOT_DIR = "/Users/rahim/Downloads/control-leverage-probe"
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from info_metrics import (
    compressed_bits,
    debiased_mutual_information,
    kmeans,
    residual_information_bits,
    shannon_entropy,
)

MASTER_SEED = 20261202
PHASES = ["P0_TRIVIAL", "P1_FIXED_MEM", "P2_PERIODIC", "P3_COMPLEX", "P4_CHAOTIC"]
GATE1_RESULTS_PATH = os.path.join(ROOT_DIR, "cartography", "gate1", "gate1_results.json")
OUT_JSON_PATH = os.path.join(ROOT_DIR, "cartography", "gate2", "neural_gate2_results.json")
OUT_MD_PATH = os.path.join(ROOT_DIR, "cartography", "gate2", "neural_gate2_summary.md")


# =============================================================================
# Core Numerics, Strict JSON & Information-Theoretic Probes
# =============================================================================

def _tanh(x: float) -> float:
    if x > 18.0:
        return 1.0
    if x < -18.0:
        return -1.0
    return math.tanh(x)


def bits_vec(code: int, amp: float) -> List[float]:
    return [amp if ((code >> k) & 1) else -amp for k in range(3)]


def vec_to_code3(v: Sequence[float]) -> int:
    return (
        (1 if v[0] >= 0.0 else 0)
        | ((1 if v[1] >= 0.0 else 0) << 1)
        | ((1 if v[2] >= 0.0 else 0) << 2)
    )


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


def mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def std(vals: Sequence[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def pearson_r(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    if dx * dy < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def _ranks(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(vals[order[j + 1]] - vals[order[i]]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg_rank
        i = j + 1
    return r


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 2:
        return 0.0
    return pearson_r(_ranks(x), _ranks(y))


def conditional_ashby_mi(
    d_vals: Sequence[int],
    z_vecs: Sequence[Sequence[float]],
    y_strata: Sequence[int],
    n_perm: int = 30,
    seed: int = 12345,
) -> float:
    """
    Upgraded Div VI Conditional Ashby Sink Gating:
        I_adj(D; Z | Y_dist) = sum_y P(Y_dist = y) * I_adj(D; Z | Y_dist = y)
    Strictly 0.0 whenever dim_Z == 0 or Z is constant within strata.
    Uses 100% unsupervised k-means (k=8, from info_metrics.py) on Z_sub inside
    each stratum (never sees D!), preventing both fan-out spoofing and multi-dim
    manifold collapse.
    """
    n = len(d_vals)
    if n == 0 or not z_vecs or len(z_vecs[0]) == 0:
        return 0.0
    dz = len(z_vecs[0])
    # Global constant-Z fast check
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
        if len(ds_s) < 12 or len(set(ds_s)) <= 1:
            continue
        span = max(
            max(v[j] for v in zs_s) - min(v[j] for v in zs_s) for j in range(dz)
        )
        if span < 1e-9:
            continue
        k_eff = min(8, max(2, len(ds_s) // 3))
        lbls, _, _ = kmeans(zs_s, k=k_eff, n_init=4, max_iter=25, seed=seed + 37 * idx)
        if len(set(lbls)) <= 1:
            continue
        mi_y = debiased_mutual_information(
            ds_s, lbls, n_perm=n_perm, seed=seed + 101 * idx + 7
        )
        total += (len(ds_s) / n) * mi_y
    return max(0.0, min(3.0, total))


def bit_sum_residual_bits(
    b_codes: Sequence[int],
    y_codes: Sequence[int],
    open_codes: Sequence[int],
) -> float:
    """Permutation-symmetric 3-bit residual_information_bits across 3 binary port channels."""
    total = 0.0
    for bit in range(3):
        b_b = [(v >> bit) & 1 for v in b_codes]
        y_b = [(v >> bit) & 1 for v in y_codes]
        o_b = [(v >> bit) & 1 for v in open_codes]
        total += residual_information_bits(b_b, y_b, o_b, n_bins=2)
    return min(3.0, total)


def compute_c_equi_bits(
    b_codes: Sequence[int],
    y_codes: Sequence[int],
    x0_codes: Sequence[int],
    seed: int = 999,
) -> float:
    """
    Equifinality probe: convergence to target setpoint B regardless of balanced
    initial state X0 (gated by both residual reduction from X0 and MI(B; Y)).
    Dead rock (constant Y) -> 0.000 exact; Identity (Y = X0) -> 0.000 exact.
    """
    if len(set(y_codes)) <= 1:
        return 0.0
    mi_by = debiased_mutual_information(b_codes, y_codes, n_perm=30, seed=seed)
    rej_x0 = bit_sum_residual_bits(b_codes, y_codes, x0_codes)
    return min(mi_by, rej_x0)


# 4-bit uniform signed quantization (q in 0..15, exact 0.0 at q=8)
Q4_STEP = 0.35


def q4_encode(w: float, step: float = Q4_STEP) -> int:
    return max(0, min(15, int(round(w / step)) + 8))


def q4_decode(q: int, step: float = Q4_STEP) -> float:
    return (q - 8) * step


def q4_corrupt_flat(qvec: Sequence[int], mu: float, rng: random.Random) -> List[int]:
    if mu <= 0.0:
        return list(qvec)
    out: List[int] = []
    for q in qvec:
        nq = q
        for b in range(4):
            if rng.random() < mu:
                nq ^= (1 << b)
        out.append(nq)
    return out


# =============================================================================
# EXP_N1: Sharpened LAW-1 (Shared-Port Capacity Simplex & Dual-Schedule Tax)
# =============================================================================

N1_NH = 12
N1_T = 6
N1_ZERO3 = [0.0, 0.0, 0.0]


def _n1_make_net(dz: int, seed: int, scale: float = 0.5) -> Tuple[List[List[float]], List[List[float]]]:
    rng = random.Random(seed)
    nin = 3 + dz + 3 + 1
    nout = 3 + dz
    s1 = scale / math.sqrt(nin)
    s2 = scale / math.sqrt(N1_NH)
    W1 = [[rng.uniform(-s1, s1) for _ in range(nin)] for _ in range(N1_NH)]
    W2 = [[rng.uniform(-s2, s2) for _ in range(N1_NH + 1)] for _ in range(nout)]
    return W1, W2


def _n1_zero_net(dz: int) -> Tuple[List[List[float]], List[List[float]]]:
    nin = 3 + dz + 3 + 1
    nout = 3 + dz
    return (
        [[0.0] * nin for _ in range(N1_NH)],
        [[0.0] * (N1_NH + 1) for _ in range(nout)],
    )


def _n1_fwd_bptt(
    W1: List[List[float]],
    W2: List[List[float]],
    dz: int,
    c_B: Sequence[float],
    d_seq: Sequence[Sequence[float]],
    target: Sequence[float],
    y_init: Sequence[float] = N1_ZERO3,
    compute_grad: bool = True,
) -> Tuple[float, List[float], List[float], Any, Any]:
    T = len(d_seq)
    nh = len(W1)
    nin = len(W1[0])
    nout = 3 + dz
    Y = [y_init[0], y_init[1], y_init[2]]
    Z = [0.0] * dz
    xs: List[List[float]] = []
    hs: List[List[float]] = []
    as_r: List[List[float]] = []
    ys_h: List[List[float]] = [list(Y)]
    zs_h: List[List[float]] = [list(Z)]

    for t in range(T):
        x = Y + Z + [c_B[0], c_B[1], c_B[2], 1.0]
        xs.append(x)
        h = [_tanh(sum(W1[j][i] * x[i] for i in range(nin))) for j in range(nh)]
        hs.append(h)
        h1 = h + [1.0]
        raw = [sum(W2[o][j] * h1[j] for j in range(nh + 1)) for o in range(nout)]
        at = [_tanh(raw[k]) for k in range(3)]
        as_r.append(at)
        dt = d_seq[t]
        Y = [_tanh(2.4 * at[k] + dt[k]) for k in range(3)]
        Z = [_tanh(raw[3 + k]) for k in range(dz)]
        ys_h.append(Y)
        zs_h.append(Z)

    loss = ((Y[0] - target[0]) ** 2 + (Y[1] - target[1]) ** 2 + (Y[2] - target[2]) ** 2) / 3.0
    if not compute_grad:
        return loss, Y, Z, None, None

    gW1 = [[0.0] * nin for _ in range(nh)]
    gW2 = [[0.0] * (nh + 1) for _ in range(nout)]
    dY = [(2.0 / 3.0) * (Y[k] - target[k]) for k in range(3)]
    dZ = [0.0] * dz

    for t in range(T - 1, -1, -1):
        Yt1 = ys_h[t + 1]
        Zt1 = zs_h[t + 1]
        at = as_r[t]
        h = hs[t]
        x = xs[t]
        dr = [0.0] * nout
        for k in range(3):
            dr[k] = dY[k] * (1.0 - Yt1[k] * Yt1[k]) * 2.4 * (1.0 - at[k] * at[k])
        for k in range(dz):
            dr[3 + k] = dZ[k] * (1.0 - Zt1[k] * Zt1[k])
        dh = [0.0] * nh
        for o in range(nout):
            dro = dr[o]
            g2o = gW2[o]
            w2o = W2[o]
            for j in range(nh):
                g2o[j] += dro * h[j]
                dh[j] += dro * w2o[j]
            g2o[nh] += dro
        dYp = [0.0, 0.0, 0.0]
        dZp = [0.0] * dz
        for j in range(nh):
            dph = dh[j] * (1.0 - h[j] * h[j])
            g1j = gW1[j]
            w1j = W1[j]
            for i in range(nin):
                g1j[i] += dph * x[i]
            dYp[0] += dph * w1j[0]
            dYp[1] += dph * w1j[1]
            dYp[2] += dph * w1j[2]
            for k in range(dz):
                dZp[k] += dph * w1j[3 + k]
        dY, dZ = dYp, dZp
    return loss, Y, Z, gW1, gW2


def _n1_eval_model(
    W1: List[List[float]],
    W2: List[List[float]],
    dz: int,
    regime: str,
    seed: int = 777,
    is_identity: bool = False,
) -> Dict[str, float]:
    """
    Balanced 8 backgrounds x 8 perturbations x 4 replicates = 256 trials.
    regime == 'same_schedule': single sustained perturbation schedule for BOTH C_mem & C_step_cond.
    regime == 'dual_schedule': 1-shot kick K at t=0 vs sustained D at t=0,2,4,5 on SAME port Y_6.
    """
    bs: List[int] = []
    ks: List[int] = []
    yk_codes: List[int] = []
    ds: List[int] = []
    yd_codes: List[int] = []
    zd_vecs: List[List[float]] = []

    for b in range(8):
        for u in range(8):
            for rep in range(4):
                cb = [v + (rep - 1.5) * 0.03 for v in bits_vec(b, 0.5)]
                uv = bits_vec(u, 0.95)
                d_step = [uv, N1_ZERO3, uv, N1_ZERO3, uv, uv]
                d_kick = d_step if regime == "same_schedule" else [uv, N1_ZERO3, N1_ZERO3, N1_ZERO3, N1_ZERO3, N1_ZERO3]

                if is_identity:
                    # Exact pass-through identity: preserves transient kick K, passes through D open-loop, Z=0
                    yk = [_tanh(uv[k]) for k in range(3)]
                    yd = [_tanh(uv[k]) for k in range(3)]
                    zd = [0.0] * dz
                else:
                    _, yk, _, _, _ = _n1_fwd_bptt(W1, W2, dz, cb, d_kick, N1_ZERO3, compute_grad=False)
                    _, yd, zd, _, _ = _n1_fwd_bptt(W1, W2, dz, cb, d_step, N1_ZERO3, compute_grad=False)

                bs.append(b)
                ks.append(u)
                yk_codes.append(vec_to_code3(yk))
                ds.append(u)
                yd_codes.append(vec_to_code3(yd))
                zd_vecs.append(zd)

    c_mem = debiased_mutual_information(ks, yk_codes, n_perm=30, seed=seed + 11)
    c_step_rej = bit_sum_residual_bits(bs, yd_codes, ds)
    c_step_rej_int8 = residual_information_bits(bs, yd_codes, ds, n_bins=8)
    i_d_z_given_y = 0.0 if dz == 0 else conditional_ashby_mi(ds, zd_vecs, yd_codes, n_perm=30, seed=seed + 41)
    c_step_cond = min(c_step_rej, i_d_z_given_y)
    c_step_cond_int8 = min(c_step_rej_int8, i_d_z_given_y)
    c_sum = c_mem + c_step_cond

    # Also evaluate C_equi (balanced 8 targets x 8 initial states x 4 reps = 256 trials, d=0)
    eq_b: List[int] = []
    eq_x0: List[int] = []
    eq_y: List[int] = []
    for b in range(8):
        for x0c in range(8):
            for rep in range(4):
                cb = [v + (rep - 1.5) * 0.03 for v in bits_vec(b, 0.5)]
                x0v = bits_vec(x0c, 0.85)
                if is_identity:
                    ye = x0v
                else:
                    _, ye, _, _, _ = _n1_fwd_bptt(W1, W2, dz, cb, [N1_ZERO3] * N1_T, N1_ZERO3, y_init=x0v, compute_grad=False)
                eq_b.append(b)
                eq_x0.append(x0c)
                eq_y.append(vec_to_code3(ye))
    c_equi = compute_c_equi_bits(eq_b, eq_y, eq_x0, seed=seed + 91)

    return {
        "C_mem": round(c_mem, 6),
        "C_step_rej": round(c_step_rej, 6),
        "C_step_rej_int8": round(c_step_rej_int8, 6),
        "I_D_Z_given_Ydist": round(i_d_z_given_y, 6),
        "C_step_cond": round(c_step_cond, 6),
        "C_step_cond_int8": round(c_step_cond_int8, 6),
        "C_sum_mem_plus_step_cond": round(c_sum, 6),
        "C_sum_raw_mem_plus_rej": round(c_mem + c_step_rej, 6),
        "C_equi": round(c_equi, 6),
        "simplex_margin_m_minus_sum": round(3.0 - c_sum, 6),
        "simplex_violated_bool": bool(c_sum > 3.0824),
        "strict_simplex_exceeded_3_01": bool(c_sum > 3.01),
    }


def _n1_worker(task: Tuple[str, int, str, float, int]) -> Dict[str, Any]:
    arch_id, dz, regime, lam, seed = task
    epochs = 175
    lr = 0.026
    W1, W2 = _n1_make_net(dz, seed=seed)
    m1 = [[0.0] * len(r) for r in W1]
    v1 = [[0.0] * len(r) for r in W1]
    m2 = [[0.0] * len(r) for r in W2]
    v2 = [[0.0] * len(r) for r in W2]
    rng = random.Random(seed + 1009)
    final_loss = 0.0

    for ep in range(1, epochs + 1):
        gW1 = [[0.0] * len(r) for r in W1]
        gW2 = [[0.0] * len(r) for r in W2]
        tot_loss = 0.0
        batch = 16
        for _ in range(batch):
            b = rng.randrange(8)
            u = rng.randrange(8)
            cb = bits_vec(b, 0.5)
            uv = bits_vec(u, 0.95)
            tk = bits_vec(u, 0.5)
            d_step = [uv, N1_ZERO3, uv, N1_ZERO3, uv, uv]
            d_kick = d_step if regime == "same_schedule" else [uv, N1_ZERO3, N1_ZERO3, N1_ZERO3, N1_ZERO3, N1_ZERO3]

            loss_item = 0.0
            if lam < 1.0 - 1e-9:
                l_s, _, _, g1s, g2s = _n1_fwd_bptt(W1, W2, dz, cb, d_step, cb, compute_grad=True)
                loss_item += (1.0 - lam) * l_s
                w_s = (1.0 - lam) / batch
                for j in range(N1_NH):
                    g1j = gW1[j]
                    s1j = g1s[j]
                    for i in range(len(g1j)):
                        g1j[i] += w_s * s1j[i]
                for o in range(len(W2)):
                    g2o = gW2[o]
                    s2o = g2s[o]
                    for j in range(N1_NH + 1):
                        g2o[j] += w_s * s2o[j]

            if lam > 1e-9:
                l_m, _, _, g1m, g2m = _n1_fwd_bptt(W1, W2, dz, cb, d_kick, tk, compute_grad=True)
                loss_item += lam * l_m
                w_m = lam / batch
                for j in range(N1_NH):
                    g1j = gW1[j]
                    m1j = g1m[j]
                    for i in range(len(g1j)):
                        g1j[i] += w_m * m1j[i]
                for o in range(len(W2)):
                    g2o = gW2[o]
                    m2o = g2m[o]
                    for j in range(N1_NH + 1):
                        g2o[j] += w_m * m2o[j]
            tot_loss += loss_item

        final_loss = tot_loss / batch
        b1c = 1.0 - 0.9 ** ep
        b2c = 1.0 - 0.999 ** ep
        for W, g, m, v in ((W1, gW1, m1, v1), (W2, gW2, m2, v2)):
            for r in range(len(W)):
                Wr, gr, mr, vr = W[r], g[r], m[r], v[r]
                for c in range(len(Wr)):
                    gc = max(-3.0, min(3.0, gr[c])) + 1e-4 * Wr[c]
                    mr[c] = 0.9 * mr[c] + 0.1 * gc
                    vr[c] = 0.999 * vr[c] + 0.001 * gc * gc
                    Wr[c] = max(-3.5, min(3.5, Wr[c] - lr * (mr[c] / b1c) / (math.sqrt(vr[c] / b2c) + 1e-8)))

    obj_id = "step_only" if lam == 0.0 else ("mem_only" if lam == 1.0 else "joint_multitask_pareto")
    metrics = _n1_eval_model(W1, W2, dz, regime=regime, seed=seed + 3000)
    return {
        "arch_id": arch_id,
        "dim_Z": dz,
        "regime": regime,
        "obj_id": obj_id,
        "lambda": lam,
        "seed": seed,
        "final_loss": round(final_loss, 6),
        **metrics,
    }


def run_exp_n1(pool: ProcessPoolExecutor) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.time()
    lambdas = [0.0, 0.1, 0.25, 0.3, 0.5, 0.7, 0.75, 0.9, 1.0]
    n_seeds = 5
    archs = [
        ("N1_A_memoryless_dimZ0", 0),
        ("N1_B_rnn_hidden_sink_dimZ4", 4),
    ]
    tasks = []
    idx = 0
    for arch_id, dz in archs:
        for regime in ("same_schedule", "dual_schedule"):
            for lam in lambdas:
                for s in range(n_seeds):
                    tasks.append((arch_id, dz, regime, lam, MASTER_SEED + 1000 + idx * 17))
                    idx += 1

    runs = list(pool.map(_n1_worker, tasks))

    # Dead-rock & Identity controls for EXP_N1 (evaluated under standard dual_schedule 3-axis probe)
    controls: List[Dict[str, Any]] = []
    for label, dz in (("N1_A_dimZ0_DeadRock_W0", 0), ("N1_B_dimZ4_DeadRock_W0", 4)):
        W1z, W2z = _n1_zero_net(dz)
        m = _n1_eval_model(W1z, W2z, dz, regime="dual_schedule", seed=MASTER_SEED + 50 + dz)
        assert m["C_mem"] <= 1e-9 and m["C_step_cond"] <= 1e-9 and m["C_equi"] <= 1e-9, f"Dead rock failed: {m}"
        controls.append({
            "experiment": "EXP_N1",
            "universe": "NEURAL_N1",
            "label": label,
            "kind": "dead_rock",
            "expected": "0.000 / 0.000 / 0.000",
            "C_mem": m["C_mem"],
            "C_step": m["C_step_cond"],
            "C_step_cond": m["C_step_cond"],
            "I_D_Z_given_Ydist": m["I_D_Z_given_Ydist"],
            "C_equi": m["C_equi"],
            "status": "PASS",
        })

    m_id = _n1_eval_model([], [], 0, regime="dual_schedule", seed=MASTER_SEED + 60, is_identity=True)
    assert abs(m_id["C_mem"] - 3.0) <= 1e-6 and m_id["C_step_cond"] <= 1e-9 and m_id["C_equi"] <= 1e-9, f"Identity failed: {m_id}"
    controls.append({
        "experiment": "EXP_N1",
        "universe": "NEURAL_N1",
        "label": "N1_Identity_PassThrough",
        "kind": "identity",
        "expected": "3.000 / 0.000 / 0.000",
        "C_mem": m_id["C_mem"],
        "C_step": m_id["C_step_cond"],
        "C_step_cond": m_id["C_step_cond"],
        "I_D_Z_given_Ydist": m_id["I_D_Z_given_Ydist"],
        "C_equi": m_id["C_equi"],
        "status": "PASS",
    })

    # Size-matched random-weight null models (untrained, 10 seeds per arch)
    random_nulls: Dict[str, Any] = {}
    for arch_id, dz in archs:
        null_rows = []
        for s in range(10):
            W1r, W2r = _n1_make_net(dz, seed=MASTER_SEED + 9000 + dz * 100 + s, scale=1.0)
            null_rows.append(_n1_eval_model(W1r, W2r, dz, regime="dual_schedule", seed=MASTER_SEED + 9500 + s))
        random_nulls[arch_id] = {
            "n_samples": len(null_rows),
            "mean_C_mem": round(mean([r["C_mem"] for r in null_rows]), 4),
            "mean_C_step_cond": round(mean([r["C_step_cond"] for r in null_rows]), 4),
            "max_C_sum": round(max(r["C_sum_mem_plus_step_cond"] for r in null_rows), 4),
            "mean_I_D_Z_given_Ydist": round(mean([r["I_D_Z_given_Ydist"] for r in null_rows]), 4),
        }

    # Aggregate summaries by (arch_id, regime) and by lambda
    summary: Dict[str, Any] = {}
    for arch_id, dz in archs:
        summary[arch_id] = {}
        for regime in ("same_schedule", "dual_schedule"):
            sub = [r for r in runs if r["arch_id"] == arch_id and r["regime"] == regime]
            c_mems = [r["C_mem"] for r in sub]
            c_steps = [r["C_step_cond"] for r in sub]
            c_sums = [r["C_sum_mem_plus_step_cond"] for r in sub]
            idzs = [r["I_D_Z_given_Ydist"] for r in sub]
            n_breach = sum(1 for r in sub if r["simplex_violated_bool"])
            by_lambda = {}
            for lam in lambdas:
                ls = [r for r in sub if abs(r["lambda"] - lam) < 1e-9]
                by_lambda[f"{lam:.2f}"] = {
                    "n": len(ls),
                    "mean_C_mem": round(mean([r["C_mem"] for r in ls]), 4),
                    "mean_C_step_rej": round(mean([r["C_step_rej"] for r in ls]), 4),
                    "mean_I_D_Z_given_Ydist": round(mean([r["I_D_Z_given_Ydist"] for r in ls]), 4),
                    "mean_C_step_cond": round(mean([r["C_step_cond"] for r in ls]), 4),
                    "mean_C_sum": round(mean([r["C_sum_mem_plus_step_cond"] for r in ls]), 4),
                    "max_C_sum": round(max(r["C_sum_mem_plus_step_cond"] for r in ls), 4),
                    "breach_3_0824_frac": round(sum(1 for r in ls if r["simplex_violated_bool"]) / len(ls), 4),
                }
            # Joint multitask subset (0 < lam < 1)
            joint = [r for r in sub if 0.0 < r["lambda"] < 1.0]
            summary[arch_id][regime] = {
                "n_runs": len(sub),
                "max_C_sum": round(max(c_sums), 4),
                "mean_C_sum": round(mean(c_sums), 4),
                "min_simplex_margin": round(min(r["simplex_margin_m_minus_sum"] for r in sub), 4),
                "n_breach_3_0824": n_breach,
                "breach_3_0824_frac": round(n_breach / len(sub), 4),
                "joint_max_C_sum": round(max(r["C_sum_mem_plus_step_cond"] for r in joint), 4),
                "joint_mean_C_sum": round(mean([r["C_sum_mem_plus_step_cond"] for r in joint]), 4),
                "joint_breach_3_0824_frac": round(sum(1 for r in joint if r["simplex_violated_bool"]) / len(joint), 4),
                "pareto_spearman_rho_Cmem_vs_Cstep": round(spearman_rho(c_mems, c_steps), 4),
                "pareto_pearson_r_Cmem_vs_Cstep": round(pearson_r(c_mems, c_steps), 4),
                "max_C_step_cond": round(max(c_steps), 4),
                "max_I_D_Z_given_Ydist": round(max(idzs), 4),
                "by_lambda": by_lambda,
            }

    elapsed = round(time.time() - t0, 2)
    return (
        {
            "exp_id": "EXP_N1",
            "elapsed_sec": elapsed,
            "config": {
                "m_bits": 3.0,
                "T_steps": N1_T,
                "nh": N1_NH,
                "lambdas": lambdas,
                "n_seeds_per_condition": n_seeds,
                "epochs": 175,
                "optimizer": "Adam (lr=0.026, wd=1e-4, analytical BPTT)",
                "eval_trials": 256,
            },
            "summary": summary,
            "random_weight_nulls": random_nulls,
            "dead_rock_checks": controls,
            "runs": runs,
        },
        controls,
    )


# =============================================================================
# EXP_N2: Sharpened LAW-2 (Full-Symmetry Tiled NCA vs Multi-Ch NCA vs Unshared
#         Per-Site MLP + Eigen 5-Gen Noisy Copy Ceiling)
# =============================================================================

N2_L = 16
N2_NH = 6
N2_T = 6
N2_ZERO3 = [0.0, 0.0, 0.0]


def _n2_make_net(ch: int, tiled: bool, seed: int, scale: float = 0.5) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
    rng = random.Random(seed)
    nin = 4 + 3 * ch  # 100% autonomous: [u_{i-1}, u_i, u_{i+1}, (h_{i-1}, h_i, h_{i+1}), 1.0]
    nout = 1 + ch
    n_sites = 1 if tiled else N2_L
    s1 = scale / math.sqrt(nin)
    s2 = scale / math.sqrt(N2_NH)
    W1 = [[[rng.uniform(-s1, s1) for _ in range(nin)] for _ in range(N2_NH)] for _ in range(n_sites)]
    W2 = [[[rng.uniform(-s2, s2) for _ in range(N2_NH + 1)] for _ in range(nout)] for _ in range(n_sites)]
    return W1, W2


def _n2_zero_net(ch: int, tiled: bool) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
    nin = 4 + 3 * ch
    nout = 1 + ch
    n_sites = 1 if tiled else N2_L
    return (
        [[[0.0] * nin for _ in range(N2_NH)] for _ in range(n_sites)],
        [[[0.0] * (N2_NH + 1) for _ in range(nout)] for _ in range(n_sites)],
    )


def _n2_flatten_quantize_fullrange(
    W1: List[List[List[float]]], W2: List[List[List[float]]]
) -> Tuple[List[int], float]:
    """Full-dynamic-range uniform 4-bit signed quantization (q=8 -> exact 0.0)."""
    vals: List[float] = []
    for s in W1:
        for row in s:
            vals.extend(row)
    for s in W2:
        for row in s:
            vals.extend(row)
    mabs = max(0.35, max(abs(v) for v in vals)) if vals else 0.35
    step = mabs / 7.0
    qvec = [max(0, min(15, int(round(v / step)) + 8)) for v in vals]
    return qvec, step


def _n2_unflatten_dequantize_fullrange(
    qvec: Sequence[int], step: float, ch: int, tiled: bool
) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
    nin = 4 + 3 * ch
    nout = 1 + ch
    n_sites = 1 if tiled else N2_L
    idx = 0
    W1: List[List[List[float]]] = []
    for _ in range(n_sites):
        site_w1 = []
        for _ in range(N2_NH):
            site_w1.append([(qvec[idx + k] - 8) * step for k in range(nin)])
            idx += nin
        W1.append(site_w1)
    W2: List[List[List[float]]] = []
    for _ in range(n_sites):
        site_w2 = []
        for _ in range(nout):
            site_w2.append([(qvec[idx + k] - 8) * step for k in range(N2_NH + 1)])
            idx += N2_NH + 1
        W2.append(site_w2)
    return W1, W2


def _n2_fwd_bptt(
    W1: List[List[List[float]]],
    W2: List[List[List[float]]],
    ch: int,
    tiled: bool,
    u_init: Sequence[float],
    d_win_seq: Sequence[Sequence[float]],
    target_win: Sequence[float],
    compute_grad: bool = True,
) -> Tuple[float, List[float], Any, Any, Any]:
    T = len(d_win_seq)
    nin = 4 + 3 * ch
    nout = 1 + ch
    u = list(u_init)
    h = [[0.0] * ch for _ in range(N2_L)] if ch > 0 else None
    u_hist = [list(u)]
    h_hist = [[list(r) for r in h]] if ch > 0 else None
    x_hist = []
    mid_hist = []
    a_hist = []

    for t in range(T):
        u_next = [0.0] * N2_L
        h_next = [[0.0] * ch for _ in range(N2_L)] if ch > 0 else None
        x_step = [None] * N2_L
        mid_step = [None] * N2_L
        a_step = [0.0] * N2_L
        dt = d_win_seq[t]

        for i in range(N2_L):
            im = (i - 1) & 15
            ip = (i + 1) & 15
            if ch > 0:
                xi = [u[im], u[i], u[ip]] + h[im] + h[i] + h[ip] + [1.0]
            else:
                xi = [u[im], u[i], u[ip], 1.0]
            x_step[i] = xi
            wi = 0 if tiled else i
            w1 = W1[wi]
            w2 = W2[wi]
            mid = [0.0] * N2_NH
            for j in range(N2_NH):
                w1j = w1[j]
                s_val = 0.0
                for k in range(nin):
                    s_val += w1j[k] * xi[k]
                mid[j] = _tanh(s_val)
            mid_step[i] = mid
            w20 = w2[0]
            r0 = w20[N2_NH]
            for j in range(N2_NH):
                r0 += w20[j] * mid[j]
            ai = _tanh(r0)
            a_step[i] = ai
            di = dt[i] if i < 3 else 0.0
            u_next[i] = _tanh(2.4 * ai + di)
            if ch > 0:
                hi = h_next[i]
                for c in range(ch):
                    w2c = w2[1 + c]
                    rc = w2c[N2_NH]
                    for j in range(N2_NH):
                        rc += w2c[j] * mid[j]
                    hi[c] = _tanh(rc)

        x_hist.append(x_step)
        mid_hist.append(mid_step)
        a_hist.append(a_step)
        u_hist.append(u_next)
        if ch > 0:
            h_hist.append(h_next)
        u, h = u_next, h_next

    loss = ((u[0] - target_win[0]) ** 2 + (u[1] - target_win[1]) ** 2 + (u[2] - target_win[2]) ** 2) / 3.0
    if not compute_grad:
        return loss, u, h, None, None

    n_sites = 1 if tiled else N2_L
    gW1 = [[[0.0] * nin for _ in range(N2_NH)] for _ in range(n_sites)]
    gW2 = [[[0.0] * (N2_NH + 1) for _ in range(nout)] for _ in range(n_sites)]
    du = [(2.0 / 3.0) * (u[k] - target_win[k]) if k < 3 else 0.0 for k in range(N2_L)]
    dh_st = [[0.0] * ch for _ in range(N2_L)] if ch > 0 else None

    for t in range(T - 1, -1, -1):
        u_t1 = u_hist[t + 1]
        h_t1 = h_hist[t + 1] if ch > 0 else None
        x_step = x_hist[t]
        mid_step = mid_hist[t]
        a_step = a_hist[t]
        du_prev = [0.0] * N2_L
        dh_prev = [[0.0] * ch for _ in range(N2_L)] if ch > 0 else None

        for i in range(N2_L):
            dui = du[i]
            dhi = dh_st[i] if ch > 0 else None
            if dui == 0.0 and (ch == 0 or not any(dhi)):
                continue
            wi = 0 if tiled else i
            w1 = W1[wi]
            w2 = W2[wi]
            gw1 = gW1[wi]
            gw2 = gW2[wi]
            mid = mid_step[i]
            xi = x_step[i]
            ai = a_step[i]

            d_raw0 = dui * (1.0 - u_t1[i] * u_t1[i]) * 2.4 * (1.0 - ai * ai)
            dmid = [0.0] * N2_NH
            gw20 = gw2[0]
            w20 = w2[0]
            for j in range(N2_NH):
                gw20[j] += d_raw0 * mid[j]
                dmid[j] += d_raw0 * w20[j]
            gw20[N2_NH] += d_raw0

            if ch > 0:
                ht1i = h_t1[i]
                for c in range(ch):
                    dhic = dhi[c]
                    if dhic == 0.0:
                        continue
                    drc = dhic * (1.0 - ht1i[c] * ht1i[c])
                    gw2c = gw2[1 + c]
                    w2c = w2[1 + c]
                    for j in range(N2_NH):
                        gw2c[j] += drc * mid[j]
                        dmid[j] += drc * w2c[j]
                    gw2c[N2_NH] += drc

            im = (i - 1) & 15
            ip = (i + 1) & 15
            for j in range(N2_NH):
                dpm = dmid[j] * (1.0 - mid[j] * mid[j])
                if dpm == 0.0:
                    continue
                gw1j = gw1[j]
                w1j = w1[j]
                for k in range(nin):
                    gw1j[k] += dpm * xi[k]
                du_prev[im] += dpm * w1j[0]
                du_prev[i] += dpm * w1j[1]
                du_prev[ip] += dpm * w1j[2]
                if ch > 0:
                    off = 3
                    for c in range(ch):
                        dh_prev[im][c] += dpm * w1j[off + c]
                    off += ch
                    for c in range(ch):
                        dh_prev[i][c] += dpm * w1j[off + c]
                    off += ch
                    for c in range(ch):
                        dh_prev[ip][c] += dpm * w1j[off + c]

        du, dh_st = du_prev, dh_prev
    return loss, u, h, gW1, gW2


# Fixed balanced non-window background suites (4 balanced replicates, all sites in {-0.5, +0.5})
_N2_BG_RNG = random.Random(20260402)
N2_REP_BGS = [[_N2_BG_RNG.choice([-0.5, 0.5]) for _ in range(N2_L - 3)] for _ in range(4)]


def _n2_eval_ring(
    W1: List[List[List[float]]],
    W2: List[List[List[float]]],
    ch: int,
    tiled: bool,
    n_reps: int = 4,
    seed: int = 777,
    is_identity: bool = False,
    eval_equi: bool = False,
) -> Dict[str, float]:
    """
    Balanced 8 window baselines x 8 perturbations x n_reps replicates (default 256 trials;
    n_reps=2 -> 128 trials with 16/stratum for fast Eigen Monte Carlo copy chains).
    """
    bs: List[int] = []
    ks: List[int] = []
    yk_codes: List[int] = []
    ds: List[int] = []
    yd_codes: List[int] = []
    z_vecs: List[List[float]] = []

    for b in range(8):
        for u in range(8):
            for rep in range(n_reps):
                bv = [v + (rep - 0.5 * (n_reps - 1)) * 0.02 for v in bits_vec(b, 0.5)]
                u_init = bv + N2_REP_BGS[rep]
                uv = bits_vec(u, 0.95)
                d_kick = [N2_ZERO3, uv, N2_ZERO3, N2_ZERO3, N2_ZERO3, N2_ZERO3]
                d_step = [N2_ZERO3, uv, N2_ZERO3, uv, N2_ZERO3, uv]
                if is_identity:
                    uk = [_tanh(uv[k]) for k in range(3)]
                    ud = [_tanh(uv[k]) for k in range(3)] + list(N2_REP_BGS[rep])
                    hd = [[0.0] * ch for _ in range(N2_L)] if ch > 0 else None
                else:
                    _, uk, _, _, _ = _n2_fwd_bptt(W1, W2, ch, tiled, u_init, d_kick, N2_ZERO3, compute_grad=False)
                    _, ud, hd, _, _ = _n2_fwd_bptt(W1, W2, ch, tiled, u_init, d_step, N2_ZERO3, compute_grad=False)
                bs.append(b)
                ks.append(u)
                yk_codes.append(vec_to_code3(uk))
                ds.append(u)
                yd_codes.append(vec_to_code3(ud))
                if ch > 0:
                    zv = list(hd[0]) + list(hd[1]) + list(hd[2]) + [ud[15], ud[3]]
                else:
                    zv = [ud[14], ud[15], ud[3], ud[4]]
                z_vecs.append(zv)

    n_perm = 25 if n_reps == 4 else 18
    c_mem = debiased_mutual_information(ks, yk_codes, n_perm=n_perm, seed=seed + 13)
    c_step_rej = bit_sum_residual_bits(bs, yd_codes, ds)
    c_step_rej_int8 = residual_information_bits(bs, yd_codes, ds, n_bins=8)
    i_d_z_given_y = conditional_ashby_mi(ds, z_vecs, yd_codes, n_perm=n_perm, seed=seed + 53)
    c_step_cond = min(c_step_rej, i_d_z_given_y)

    c_equi = 0.0
    if eval_equi:
        # Autonomous equifinality: fixed balanced non-window context vs perturbed initial window X0
        eq_b: List[int] = []
        eq_x0: List[int] = []
        eq_y: List[int] = []
        for b in range(8):
            for x0c in range(8):
                for rep in range(n_reps):
                    # Target context B encoded in surrounding ring, window initialized to X0
                    x0v = bits_vec(x0c, 0.85)
                    bg = [v for v in bits_vec(b, 0.5)] * 4 + [bits_vec(b, 0.5)[0]]
                    u_init = x0v + bg
                    if is_identity:
                        ye = x0v
                    else:
                        _, ye, _, _, _ = _n2_fwd_bptt(W1, W2, ch, tiled, u_init, [N2_ZERO3] * N2_T, N2_ZERO3, compute_grad=False)
                    eq_b.append(b)
                    eq_x0.append(x0c)
                    eq_y.append(vec_to_code3(ye))
        c_equi = compute_c_equi_bits(eq_b, eq_y, eq_x0, seed=seed + 97)

    return {
        "C_mem": round(c_mem, 6),
        "C_step_rej": round(c_step_rej, 6),
        "C_step_rej_int8": round(c_step_rej_int8, 6),
        "I_D_Z_given_Ydist": round(i_d_z_given_y, 6),
        "C_step_cond": round(c_step_cond, 6),
        "min_C_step_cond_C_mem": round(min(c_step_cond, c_mem), 6),
        "C_sum_step_plus_mem": round(c_step_cond + c_mem, 6),
        "C_equi": round(c_equi, 6),
    }


def _n2_eval_ring_window(
    W1: List[List[List[float]]],
    W2: List[List[List[float]]],
    ch: int,
    tiled: bool,
    win_start: int = 0,
    n_reps: int = 4,
    seed: int = 777,
) -> Dict[str, float]:
    """Evaluate 3-cell observable window (win_start, win_start+1, win_start+2) mod 16."""
    if tiled or win_start == 0:
        return _n2_eval_ring(W1, W2, ch, tiled, n_reps=n_reps, seed=seed)
    return _n2_eval_ring(
        W1[win_start:] + W1[:win_start],
        W2[win_start:] + W2[:win_start],
        ch,
        False,
        n_reps=n_reps,
        seed=seed,
    )


def _n2_eval_whole_ring(
    W1: List[List[List[float]]],
    W2: List[List[List[float]]],
    ch: int,
    tiled: bool,
    n_reps: int = 4,
    seed: int = 777,
) -> Dict[str, float]:
    """
    Whole-ring translation-invariant evaluation across 4 disjoint 3-cell windows
    (0,1,2), (4,5,6), (8,9,10), (12,13,14) covering all 16 ring sites (incl. flanks).
    For weight-shared tiled NCAs, all 4 windows are mathematically identical by
    exact translation symmetry (so mean == min_window == window 0).
    For unshared per-site MLPs, evaluates all 4 windows and returns both mean-window
    competency and worst-window (organism-wide full-ring) competency.
    """
    if tiled:
        m = _n2_eval_ring(W1, W2, ch, True, n_reps=n_reps, seed=seed)
        m["min_win_C_sum"] = m["C_sum_step_plus_mem"]
        m["min_win_C_step_cond"] = m["C_step_cond"]
        m["min_win_C_mem"] = m["C_mem"]
        m["min_win_coex"] = m["min_C_step_cond_C_mem"]
        return m
    ms = [
        _n2_eval_ring_window(W1, W2, ch, False, ws, n_reps=n_reps, seed=seed + ws * 19)
        for ws in (0, 4, 8, 12)
    ]
    c_mem = mean([x["C_mem"] for x in ms])
    c_rej = mean([x["C_step_rej"] for x in ms])
    c_rej_int8 = mean([x["C_step_rej_int8"] for x in ms])
    idz = mean([x["I_D_Z_given_Ydist"] for x in ms])
    c_step = mean([x["C_step_cond"] for x in ms])
    return {
        "C_mem": round(c_mem, 6),
        "C_step_rej": round(c_rej, 6),
        "C_step_rej_int8": round(c_rej_int8, 6),
        "I_D_Z_given_Ydist": round(idz, 6),
        "C_step_cond": round(c_step, 6),
        "min_C_step_cond_C_mem": round(min(c_step, c_mem), 6),
        "C_sum_step_plus_mem": round(c_step + c_mem, 6),
        "C_equi": 0.0,
        "min_win_C_sum": round(min(x["C_sum_step_plus_mem"] for x in ms), 6),
        "min_win_C_step_cond": round(min(x["C_step_cond"] for x in ms), 6),
        "min_win_C_mem": round(min(x["C_mem"] for x in ms), 6),
        "min_win_coex": round(min(x["min_C_step_cond_C_mem"] for x in ms), 6),
    }


def _n2_worker(task: Tuple[str, int, bool, int]) -> Dict[str, Any]:
    arch_id, ch, tiled, seed = task
    epochs = 220 if tiled else 340
    lr0 = 0.025 if tiled else 0.035
    W1, W2 = _n2_make_net(ch, tiled, seed=seed)
    m1 = [[[0.0] * len(r) for r in s] for s in W1]
    v1 = [[[0.0] * len(r) for r in s] for s in W1]
    m2 = [[[0.0] * len(r) for r in s] for s in W2]
    v2 = [[[0.0] * len(r) for r in s] for s in W2]
    rng = random.Random(seed + 2003)
    final_loss = 0.0

    for ep in range(1, epochs + 1):
        lr = lr0 * (0.25 if ep > int(0.75 * epochs) else 1.0)
        gW1 = [[[0.0] * len(r) for r in s] for s in W1]
        gW2 = [[[0.0] * len(r) for r in s] for s in W2]
        tot = 0.0
        batch = 12 if tiled else 16
        for bi in range(batch):
            b = rng.randrange(8)
            u = rng.randrange(8)
            bv = bits_vec(b, 0.5)
            uv = bits_vec(u, 0.95)
            tk = bits_vec(u, 0.5)
            bg_rest = [rng.choice([-0.5, 0.5]) for _ in range(N2_L - 3)]
            u_init = bv + bg_rest
            d_kick = [N2_ZERO3, uv, N2_ZERO3, N2_ZERO3, N2_ZERO3, N2_ZERO3]
            d_step = [N2_ZERO3, uv, N2_ZERO3, uv, N2_ZERO3, uv]
            # Train across all 4 disjoint 3-cell ring windows (0,4,8,12) so ALL 16 sites of N2_C carry functional load
            ws = 0 if tiled else 4 * (bi & 3)
            W1u = W1 if ws == 0 else W1[ws:] + W1[:ws]
            W2u = W2 if ws == 0 else W2[ws:] + W2[:ws]
            l1, _, _, g1a, g2a = _n2_fwd_bptt(W1u, W2u, ch, tiled, u_init, d_kick, tk, compute_grad=True)
            l2, _, _, g1b, g2b = _n2_fwd_bptt(W1u, W2u, ch, tiled, u_init, d_step, bv, compute_grad=True)
            tot += 0.5 * (l1 + l2)
            inv2b = 0.5 / batch
            for s in range(len(W1)):
                di = 0 if tiled else ((s + ws) & 15)
                g1s, a1s, b1s = gW1[di], g1a[s], g1b[s]
                for j in range(N2_NH):
                    g1sj, a1sj, b1sj = g1s[j], a1s[j], b1s[j]
                    for k in range(len(g1sj)):
                        g1sj[k] += (a1sj[k] + b1sj[k]) * inv2b
                g2s, a2s, b2s = gW2[di], g2a[s], g2b[s]
                for o in range(len(g2s)):
                    g2so, a2so, b2so = g2s[o], a2s[o], b2s[o]
                    for j in range(N2_NH + 1):
                        g2so[j] += (a2so[j] + b2so[j]) * inv2b

        final_loss = tot / batch
        b1c = 1.0 - 0.9 ** ep
        b2c = 1.0 - 0.999 ** ep
        for W, g, m, v in ((W1, gW1, m1, v1), (W2, gW2, m2, v2)):
            for s in range(len(W)):
                for r in range(len(W[s])):
                    Wr, gr, mr, vr = W[s][r], g[s][r], m[s][r], v[s][r]
                    for c in range(len(Wr)):
                        gc = max(-3.0, min(3.0, gr[c])) + 3e-4 * Wr[c]
                        mr[c] = 0.9 * mr[c] + 0.1 * gc
                        vr[c] = 0.999 * vr[c] + 0.001 * gc * gc
                        Wr[c] = max(-2.5, min(2.5, Wr[c] - lr * (mr[c] / b1c) / (math.sqrt(vr[c] / b2c) + 1e-8)))

    # Evaluate continuous trained weights across whole ring (4 windows for N2_C, exact equivalent for tiled)
    m_float = _n2_eval_whole_ring(W1, W2, ch, tiled, n_reps=4 if tiled else 2, seed=seed + 4000)

    # Full-dynamic-range 4-bit quantized genome + algorithmic description length
    qvec, q_step = _n2_flatten_quantize_fullrange(W1, W2)
    n_unique_params = len(qvec)
    k_4bit_bits = 4 * n_unique_params
    canon_str = "".join(f"{q:x}" for q in qvec)
    k_eff_lz = compressed_bits(canon_str)

    W1q, W2q = _n2_unflatten_dequantize_fullrange(qvec, q_step, ch, tiled)
    m_q0 = _n2_eval_whole_ring(W1q, W2q, ch, tiled, n_reps=2, seed=seed + 4500)

    # Eigen 5-generation noisy copy survival on 4-bit quantized weights
    mu_grid = [0.0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.06]
    eigen_curve = []
    rng_eig = random.Random(seed + 8000)
    base_sum_q0 = m_q0["C_sum_step_plus_mem"]
    base_min_win_q0 = m_q0["min_win_C_sum"]

    for mu in mu_grid:
        if mu == 0.0:
            eigen_curve.append({
                "mu": 0.0,
                "mean_C_step_cond": m_q0["C_step_cond"],
                "mean_C_mem": m_q0["C_mem"],
                "mean_C_sum": base_sum_q0,
                "mean_min_win_sum": base_min_win_q0,
                "retain_sum_frac": 1.0 if base_sum_q0 > 0.05 else 0.0,
                "retain_full_ring_frac": 1.0 if base_min_win_q0 > 0.05 else 0.0,
                "intact_all_ring_50pct_frac": 1.0 if base_min_win_q0 > 0.05 else 0.0,
            })
            continue
        n_chains = 8
        sums = []
        min_wins = []
        csteps = []
        cmems = []
        intact_50 = 0
        for ci in range(n_chains):
            cur_q = list(qvec)
            for _g in range(5):
                cur_q = q4_corrupt_flat(cur_q, mu, rng_eig)
            W1c, W2c = _n2_unflatten_dequantize_fullrange(cur_q, q_step, ch, tiled)
            mc = _n2_eval_whole_ring(W1c, W2c, ch, tiled, n_reps=2, seed=seed + 8100 + ci * 13)
            csteps.append(mc["C_step_cond"])
            cmems.append(mc["C_mem"])
            sums.append(mc["C_sum_step_plus_mem"])
            min_wins.append(mc["min_win_C_sum"])
            if base_min_win_q0 > 0.05 and mc["min_win_C_sum"] >= 0.5 * base_min_win_q0:
                intact_50 += 1
        msum = mean(sums)
        mminw = mean(min_wins)
        eigen_curve.append({
            "mu": mu,
            "mean_C_step_cond": round(mean(csteps), 4),
            "mean_C_mem": round(mean(cmems), 4),
            "mean_C_sum": round(msum, 4),
            "mean_min_win_sum": round(mminw, 4),
            "retain_sum_frac": round(min(1.0, msum / base_sum_q0), 4) if base_sum_q0 > 0.05 else 0.0,
            "retain_full_ring_frac": round(min(1.0, mminw / base_min_win_q0), 4) if base_min_win_q0 > 0.05 else 0.0,
            "intact_all_ring_50pct_frac": round(intact_50 / n_chains, 4),
        })

    return {
        "arch_id": arch_id,
        "n_hidden_channels": ch,
        "weight_sharing": tiled,
        "seed": seed,
        "n_unique_params": n_unique_params,
        "k_4bit_bits": k_4bit_bits,
        "k_eff_lz_bits": round(k_eff_lz, 2),
        "q4_step": round(q_step, 5),
        "final_loss": round(final_loss, 6),
        "float_metrics": m_float,
        "q4_metrics": m_q0,
        "eigen_5gen_curve": eigen_curve,
    }


def _estimate_mu_c(curve: List[Dict[str, Any]], key: str = "retain_sum_frac", thresh: float = 0.5) -> float:
    """Linearly interpolate critical bit-flip rate mu_c where retention crosses thresh."""
    if not curve or curve[0][key] < thresh:
        return 0.0
    for i in range(1, len(curve)):
        y0 = curve[i - 1][key]
        y1 = curve[i][key]
        m0 = curve[i - 1]["mu"]
        m1 = curve[i]["mu"]
        if y1 <= thresh:
            if abs(y0 - y1) < 1e-12:
                return round(m1, 5)
            frac = (y0 - thresh) / (y0 - y1)
            return round(m0 + frac * (m1 - m0), 5)
    return round(curve[-1]["mu"], 5)


def run_exp_n2(pool: ProcessPoolExecutor) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.time()
    n_seeds = 5
    arch_specs = [
        ("N2_A_tiled_1ch_nca", 0, True),
        ("N2_B_tiled_ch1_nca", 1, True),
        ("N2_B_tiled_ch2_nca", 2, True),
        ("N2_B_tiled_ch4_nca", 4, True),
        ("N2_C_unshared_per_site_mlp", 0, False),
    ]
    tasks = []
    idx = 0
    for arch_id, ch, tiled in arch_specs:
        for s in range(n_seeds):
            tasks.append((arch_id, ch, tiled, MASTER_SEED + 30000 + idx * 29))
            idx += 1

    runs = list(pool.map(_n2_worker, tasks))

    # Dead-rock & Identity controls for EXP_N2
    controls: List[Dict[str, Any]] = []
    for label, ch, tiled in (
        ("N2_A_Tiled1ch_DeadRock_W0", 0, True),
        ("N2_B_TiledCh2_DeadRock_W0", 2, True),
        ("N2_C_Unshared_DeadRock_W0", 0, False),
    ):
        W1z, W2z = _n2_zero_net(ch, tiled)
        m = _n2_eval_ring(W1z, W2z, ch, tiled, n_reps=4, seed=MASTER_SEED + 70 + ch + (0 if tiled else 10), eval_equi=True)
        assert m["C_mem"] <= 1e-9 and m["C_step_cond"] <= 1e-9 and m["C_equi"] <= 1e-9, f"N2 Dead rock failed: {m}"
        controls.append({
            "experiment": "EXP_N2",
            "universe": "NEURAL_N2",
            "label": label,
            "kind": "dead_rock",
            "expected": "0.000 / 0.000 / 0.000",
            "C_mem": m["C_mem"],
            "C_step": m["C_step_cond"],
            "C_step_cond": m["C_step_cond"],
            "I_D_Z_given_Ydist": m["I_D_Z_given_Ydist"],
            "C_equi": m["C_equi"],
            "status": "PASS",
        })

    m_id = _n2_eval_ring([], [], 0, True, n_reps=4, seed=MASTER_SEED + 85, is_identity=True, eval_equi=True)
    assert abs(m_id["C_mem"] - 3.0) <= 1e-6 and m_id["C_step_cond"] <= 1e-9 and m_id["C_equi"] <= 1e-9, f"N2 Identity failed: {m_id}"
    controls.append({
        "experiment": "EXP_N2",
        "universe": "NEURAL_N2",
        "label": "N2_Identity_PassThrough",
        "kind": "identity",
        "expected": "3.000 / 0.000 / 0.000",
        "C_mem": m_id["C_mem"],
        "C_step": m_id["C_step_cond"],
        "C_step_cond": m_id["C_step_cond"],
        "I_D_Z_given_Ydist": m_id["I_D_Z_given_Ydist"],
        "C_equi": m_id["C_equi"],
        "status": "PASS",
    })

    # Size-matched random-weight null models (untrained, 5 seeds per arch)
    random_nulls: Dict[str, Any] = {}
    for arch_id, ch, tiled in arch_specs:
        null_rows = []
        for s in range(5):
            W1r, W2r = _n2_make_net(ch, tiled, seed=MASTER_SEED + 35000 + ch * 50 + (0 if tiled else 500) + s, scale=1.0)
            null_rows.append(_n2_eval_ring(W1r, W2r, ch, tiled, n_reps=4, seed=MASTER_SEED + 36000 + s))
        random_nulls[arch_id] = {
            "n_samples": len(null_rows),
            "mean_C_mem": round(mean([r["C_mem"] for r in null_rows]), 4),
            "mean_C_step_cond": round(mean([r["C_step_cond"] for r in null_rows]), 4),
            "max_min_coex": round(max(r["min_C_step_cond_C_mem"] for r in null_rows), 4),
            "interior_ge05_frac": round(sum(1 for r in null_rows if r["min_C_step_cond_C_mem"] >= 0.5) / len(null_rows), 4),
        }

    # Summarize per architecture
    base_k_n2a = 4 * 31  # 124 bits
    summary: Dict[str, Any] = {}
    mu_grid = [0.0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.06]
    for arch_id, ch, tiled in arch_specs:
        sub = [r for r in runs if r["arch_id"] == arch_id]
        k4 = sub[0]["k_4bit_bits"]
        delta_k_chan = (k4 - base_k_n2a) if (tiled and ch > 0) else 0
        delta_k_hetero = (k4 - base_k_n2a) if (not tiled) else 0

        fm = [r["float_metrics"] for r in sub]
        qm = [r["q4_metrics"] for r in sub]

        agg_curve = []
        for mi, mu in enumerate(mu_grid):
            rows_mu = [r["eigen_5gen_curve"][mi] for r in sub]
            agg_curve.append({
                "mu": mu,
                "mean_C_step_cond": round(mean([x["mean_C_step_cond"] for x in rows_mu]), 4),
                "mean_C_mem": round(mean([x["mean_C_mem"] for x in rows_mu]), 4),
                "mean_C_sum": round(mean([x["mean_C_sum"] for x in rows_mu]), 4),
                "mean_min_win_sum": round(mean([x["mean_min_win_sum"] for x in rows_mu]), 4),
                "retain_sum_frac": round(mean([x["retain_sum_frac"] for x in rows_mu]), 4),
                "retain_full_ring_frac": round(mean([x["retain_full_ring_frac"] for x in rows_mu]), 4),
                "intact_all_ring_50pct_frac": round(mean([x["intact_all_ring_50pct_frac"] for x in rows_mu]), 4),
            })

        summary[arch_id] = {
            "n_seeds": len(sub),
            "n_hidden_channels": ch,
            "weight_sharing": tiled,
            "n_unique_params": sub[0]["n_unique_params"],
            "k_4bit_bits": k4,
            "mean_k_eff_lz_bits": round(mean([r["k_eff_lz_bits"] for r in sub]), 2),
            "delta_K_chan_bits": delta_k_chan,
            "delta_K_hetero_bits": delta_k_hetero,
            "float_mean_C_step_cond": round(mean([x["C_step_cond"] for x in fm]), 4),
            "float_mean_C_mem": round(mean([x["C_mem"] for x in fm]), 4),
            "float_mean_min_coex": round(mean([x["min_C_step_cond_C_mem"] for x in fm]), 4),
            "float_max_C_sum": round(max(x["C_sum_step_plus_mem"] for x in fm), 4),
            "float_max_min_coex": round(max(x["min_C_step_cond_C_mem"] for x in fm), 4),
            "interior_coexistence_ge05_frac": round(sum(1 for x in fm if x["C_step_cond"] >= 0.5 and x["C_mem"] >= 0.5) / len(fm), 4),
            "interior_coexistence_ge10_frac": round(sum(1 for x in fm if x["C_step_cond"] >= 1.0 and x["C_mem"] >= 1.0) / len(fm), 4),
            "q4_mean_C_step_cond": round(mean([x["C_step_cond"] for x in qm]), 4),
            "q4_mean_C_mem": round(mean([x["C_mem"] for x in qm]), 4),
            "q4_mean_C_sum": round(mean([x["C_sum_step_plus_mem"] for x in qm]), 4),
            "q4_mean_min_win_sum": round(mean([x["min_win_C_sum"] for x in qm]), 4),
            "eigen_copy_survival_curves": agg_curve,
            "eigen_mu_c_50pct_mean_window": _estimate_mu_c(agg_curve, "retain_sum_frac", 0.5),
            "eigen_mu_c_50pct_full_ring": _estimate_mu_c(agg_curve, "retain_full_ring_frac", 0.5),
            "eigen_mu_c_intact_all_ring": _estimate_mu_c(agg_curve, "intact_all_ring_50pct_frac", 0.5),
        }

    elapsed = round(time.time() - t0, 2)
    return (
        {
            "exp_id": "EXP_N2",
            "elapsed_sec": elapsed,
            "config": {
                "geometry": "1D periodic ring L=16, radius-1 stencil, 100% autonomous (zero external c_i)",
                "observable_window_Y": "4 disjoint 3-cell windows (0,1,2), (4,5,6), (8,9,10), (12,13,14) covering full L=16 ring; m=3.0 bits/window",
                "local_mlp_nh": N2_NH,
                "T_steps": N2_T,
                "n_seeds_per_arch": n_seeds,
                "eigen_generations_G": 5,
                "eigen_mu_grid": mu_grid,
                "eigen_chains_per_mu_per_seed": 8,
                "weight_bits": 4,
                "quantization": "full-dynamic-range uniform 4-bit signed (q=8 -> exact 0.0)",
            },
            "summary": summary,
            "random_weight_nulls": random_nulls,
            "dead_rock_checks": controls,
            "runs": runs,
        },
        controls,
    )


# =============================================================================
# EXP_N3: Sharpened LAW-3 (1-Edit 4-bit Quantized Neural Adjacency & BPTT
#         Stepping-Stone Trajectories)
# =============================================================================

N3_L = 16
N3_NPARAMS = 29   # Ch1 NH3 1D Tiled NCA: 3*7 + 2*4 = 29 4-bit weights = 116 bits
N3_NBITS = 4 * N3_NPARAMS  # 116 bits

_N3_IC_RNG = random.Random(20260606)
N3_ICS = [[1.0 if _N3_IC_RNG.random() < 0.5 else -1.0 for _ in range(N3_L)] for _ in range(16)]
_N3_BG_RNG = random.Random(20260607)
N3_REP_BGS = [[_N3_BG_RNG.choice([-0.5, 0.5]) for _ in range(N3_L - 3)] for _ in range(4)]


def _n3_eval_dynamics(qvec: Sequence[int]) -> Tuple[float, float, float]:
    """
    Evaluate autonomous dynamical observables (activity, h_ic, D2_derrida) of a
    4-bit quantized 29-weight (116-bit) 1D periodic ring Tiled NCA (L=16).
    """
    w = [q4_decode(q) for q in qvec]
    w0, w1, w2, w3, w4, w5, w6 = w[0:7]
    w7, w8, w9, w10, w11, w12, w13 = w[7:14]
    w14, w15, w16, w17, w18, w19, w20 = w[14:21]
    w21, w22, w23, w24, w25, w26, w27, w28 = w[21:29]

    act_flips = 0
    act_total = 0
    finals: List[int] = []
    d2_sum = 0.0
    d2_cnt = 0

    for m, x0 in enumerate(N3_ICS):
        u = list(x0)
        h = [0.0] * N3_L
        pb = [1 if v >= 0.0 else 0 for v in u]
        for t in range(24):
            un = [0.0] * N3_L
            hn = [0.0] * N3_L
            for i in range(N3_L):
                im = (i - 1) & 15
                ip = (i + 1) & 15
                ul, uc, ur = u[im], u[i], u[ip]
                hl, hc, hr = h[im], h[i], h[ip]
                m0 = _tanh(w0 * ul + w1 * uc + w2 * ur + w3 * hl + w4 * hc + w5 * hr + w6)
                m1 = _tanh(w7 * ul + w8 * uc + w9 * ur + w10 * hl + w11 * hc + w12 * hr + w13)
                m2 = _tanh(w14 * ul + w15 * uc + w16 * ur + w17 * hl + w18 * hc + w19 * hr + w20)
                un[i] = _tanh(2.4 * _tanh(w21 * m0 + w22 * m1 + w23 * m2 + w24))
                hn[i] = _tanh(w25 * m0 + w26 * m1 + w27 * m2 + w28)
            u, h = un, hn
            cb = [1 if v >= 0.0 else 0 for v in u]
            if t >= 12:
                for i in range(N3_L):
                    if cb[i] != pb[i]:
                        act_flips += 1
                act_total += N3_L
            pb = cb
        # Encode 16-bit binary final state as int
        code = 0
        for i in range(N3_L):
            if pb[i]:
                code |= (1 << i)
        finals.append(code)

        # Derrida 1-bit damage spread
        ua = list(x0)
        ha = [0.0] * N3_L
        up = list(x0)
        hp = [0.0] * N3_L
        up[m & 15] = -up[m & 15]
        for t in range(12):
            uan = [0.0] * N3_L
            han = [0.0] * N3_L
            upn = [0.0] * N3_L
            hpn = [0.0] * N3_L
            for i in range(N3_L):
                im = (i - 1) & 15
                ip = (i + 1) & 15
                ul, uc, ur = ua[im], ua[i], ua[ip]
                hl, hc, hr = ha[im], ha[i], ha[ip]
                m0 = _tanh(w0 * ul + w1 * uc + w2 * ur + w3 * hl + w4 * hc + w5 * hr + w6)
                m1 = _tanh(w7 * ul + w8 * uc + w9 * ur + w10 * hl + w11 * hc + w12 * hr + w13)
                m2 = _tanh(w14 * ul + w15 * uc + w16 * ur + w17 * hl + w18 * hc + w19 * hr + w20)
                uan[i] = _tanh(2.4 * _tanh(w21 * m0 + w22 * m1 + w23 * m2 + w24))
                han[i] = _tanh(w25 * m0 + w26 * m1 + w27 * m2 + w28)

                ul, uc, ur = up[im], up[i], up[ip]
                hl, hc, hr = hp[im], hp[i], hp[ip]
                m0 = _tanh(w0 * ul + w1 * uc + w2 * ur + w3 * hl + w4 * hc + w5 * hr + w6)
                m1 = _tanh(w7 * ul + w8 * uc + w9 * ur + w10 * hl + w11 * hc + w12 * hr + w13)
                m2 = _tanh(w14 * ul + w15 * uc + w16 * ur + w17 * hl + w18 * hc + w19 * hr + w20)
                upn[i] = _tanh(2.4 * _tanh(w21 * m0 + w22 * m1 + w23 * m2 + w24))
                hpn[i] = _tanh(w25 * m0 + w26 * m1 + w27 * m2 + w28)
            ua, ha, up, hp = uan, han, upn, hpn
            if t >= 4:
                hd = sum(1 for i in range(N3_L) if (ua[i] >= 0.0) != (up[i] >= 0.0)) / N3_L
                d2_sum += min(1.0, 2.0 * hd)
                d2_cnt += 1

    return act_flips / act_total, shannon_entropy(finals), d2_sum / d2_cnt


def _classify_phase_idx(activity: float, h_ic: float, d2: float, q60: float, q85: float) -> int:
    if activity <= 0.005:
        return 0 if h_ic <= 0.5 else 1
    if d2 < q60:
        return 2
    if d2 < q85:
        return 3
    return 4


def _n3_flip_bit(qvec: Sequence[int], bit_pos: int) -> List[int]:
    out = list(qvec)
    out[bit_pos >> 2] ^= (1 << (bit_pos & 3))
    return out


def _n3_base_and_neighbors_worker(task: Tuple[int, List[int], List[int]]) -> Dict[str, Any]:
    idx, qbase, flip_positions = task
    base_obs = _n3_eval_dynamics(qbase)
    nbr_obs = [_n3_eval_dynamics(_n3_flip_bit(qbase, bp)) for bp in flip_positions]
    return {"idx": idx, "base": base_obs, "nbrs": nbr_obs}


def _n3_fwd_bptt(
    w: Sequence[float],
    u_init: Sequence[float],
    d_win_seq: Sequence[Sequence[float]],
    target_win: Sequence[float],
    compute_grad: bool = True,
) -> Tuple[float, List[float], List[float], Any]:
    T = len(d_win_seq)
    u = list(u_init)
    h = [0.0] * N3_L
    uh = [list(u)]
    hh = [list(h)]
    xh, mh, ah = [], [], []
    w0, w1, w2, w3, w4, w5, w6 = w[0:7]
    w7, w8, w9, w10, w11, w12, w13 = w[7:14]
    w14, w15, w16, w17, w18, w19, w20 = w[14:21]
    w21, w22, w23, w24, w25, w26, w27, w28 = w[21:29]

    for t in range(T):
        un = [0.0] * N3_L
        hn = [0.0] * N3_L
        xs = [None] * N3_L
        ms = [None] * N3_L
        as_ = [0.0] * N3_L
        dt = d_win_seq[t]
        for i in range(N3_L):
            im = (i - 1) & 15
            ip = (i + 1) & 15
            ul, uc, ur = u[im], u[i], u[ip]
            hl, hc, hr = h[im], h[i], h[ip]
            xs[i] = (ul, uc, ur, hl, hc, hr, 1.0)
            m0 = _tanh(w0 * ul + w1 * uc + w2 * ur + w3 * hl + w4 * hc + w5 * hr + w6)
            m1 = _tanh(w7 * ul + w8 * uc + w9 * ur + w10 * hl + w11 * hc + w12 * hr + w13)
            m2 = _tanh(w14 * ul + w15 * uc + w16 * ur + w17 * hl + w18 * hc + w19 * hr + w20)
            ms[i] = (m0, m1, m2)
            ai = _tanh(w21 * m0 + w22 * m1 + w23 * m2 + w24)
            as_[i] = ai
            di = dt[i] if i < 3 else 0.0
            un[i] = _tanh(2.4 * ai + di)
            hn[i] = _tanh(w25 * m0 + w26 * m1 + w27 * m2 + w28)
        xh.append(xs)
        mh.append(ms)
        ah.append(as_)
        uh.append(un)
        hh.append(hn)
        u, h = un, hn

    loss = ((u[0] - target_win[0]) ** 2 + (u[1] - target_win[1]) ** 2 + (u[2] - target_win[2]) ** 2) / 3.0
    if not compute_grad:
        return loss, u, h, None

    gw = [0.0] * N3_NPARAMS
    du = [(2.0 / 3.0) * (u[k] - target_win[k]) if k < 3 else 0.0 for k in range(N3_L)]
    dh = [0.0] * N3_L
    for t in range(T - 1, -1, -1):
        ut1 = uh[t + 1]
        ht1 = hh[t + 1]
        xs = xh[t]
        ms = mh[t]
        as_ = ah[t]
        dup = [0.0] * N3_L
        dhp = [0.0] * N3_L
        for i in range(N3_L):
            dui = du[i]
            dhi = dh[i]
            if dui == 0.0 and dhi == 0.0:
                continue
            m0, m1, m2 = ms[i]
            xi = xs[i]
            ai = as_[i]
            dru = dui * (1.0 - ut1[i] * ut1[i]) * 2.4 * (1.0 - ai * ai)
            drh = dhi * (1.0 - ht1[i] * ht1[i])
            gw[21] += dru * m0
            gw[22] += dru * m1
            gw[23] += dru * m2
            gw[24] += dru
            gw[25] += drh * m0
            gw[26] += drh * m1
            gw[27] += drh * m2
            gw[28] += drh
            dm0 = (dru * w21 + drh * w25) * (1.0 - m0 * m0)
            dm1 = (dru * w22 + drh * w26) * (1.0 - m1 * m1)
            dm2 = (dru * w23 + drh * w27) * (1.0 - m2 * m2)
            im = (i - 1) & 15
            ip = (i + 1) & 15
            for k in range(7):
                xik = xi[k]
                gw[k] += dm0 * xik
                gw[7 + k] += dm1 * xik
                gw[14 + k] += dm2 * xik
            dup[im] += dm0 * w0 + dm1 * w7 + dm2 * w14
            dup[i] += dm0 * w1 + dm1 * w8 + dm2 * w15
            dup[ip] += dm0 * w2 + dm1 * w9 + dm2 * w16
            dhp[im] += dm0 * w3 + dm1 * w10 + dm2 * w17
            dhp[i] += dm0 * w4 + dm1 * w11 + dm2 * w18
            dhp[ip] += dm0 * w5 + dm1 * w12 + dm2 * w19
        du, dh = dup, dhp
    return loss, u, h, gw


def _n3_eval_control_4bit(
    qvec: Sequence[int],
    n_reps: int = 4,
    seed: int = 777,
    is_identity: bool = False,
    eval_mem_equi: bool = False,
) -> Dict[str, float]:
    """Evaluate 4-bit quantized N3 network on the homeostatic step_only active control task."""
    wq = [q4_decode(q) for q in qvec] if not is_identity else []
    zero3 = [0.0, 0.0, 0.0]
    ds: List[int] = []
    yd_bins: List[int] = []
    z_vecs: List[List[float]] = []
    y_base_flat: List[float] = []
    y_dist_flat: List[float] = []
    y_open_flat: List[float] = []

    for b in range(8):
        for u in range(8):
            for rep in range(n_reps):
                bv = [v + (rep - 0.5 * (n_reps - 1)) * 0.02 for v in bits_vec(b, 0.5)]
                u_init = bv + N3_REP_BGS[rep]
                uv = bits_vec(u, 1.25)
                if is_identity:
                    ub = list(bv)
                    ud = [_tanh(uv[k]) for k in range(3)] + list(N3_REP_BGS[rep])
                    hd = [0.0] * N3_L
                else:
                    _, ub, _, _ = _n3_fwd_bptt(wq, u_init, [zero3] * 6, zero3, compute_grad=False)
                    _, ud, hd, _ = _n3_fwd_bptt(wq, u_init, [uv, zero3, uv, zero3, uv, uv], zero3, compute_grad=False)
                # Centered 3-level per cell (-1, 0, +1) -> deadzone [-0.25, +0.25] keeps 0.0 inside one stratum!
                b0 = 0 if ud[0] < -0.25 else (2 if ud[0] > 0.25 else 1)
                b1 = 0 if ud[1] < -0.25 else (2 if ud[1] > 0.25 else 1)
                b2 = 0 if ud[2] < -0.25 else (2 if ud[2] > 0.25 else 1)
                yd_bins.append(b0 + 3 * b1 + 9 * b2)
                ds.append(u)
                z_vecs.append([hd[0], hd[1], hd[2], ud[15], ud[3]])
                for k in range(3):
                    y_base_flat.append(ub[k])
                    y_dist_flat.append(ud[k])
                    y_open_flat.append(_tanh(uv[k]))

    c_rej = residual_information_bits(y_base_flat, y_dist_flat, y_open_flat, n_bins=8)
    n_perm = 25 if n_reps == 4 else 18
    idz = conditional_ashby_mi(ds, z_vecs, yd_bins, n_perm=n_perm, seed=seed + 31)
    c_step_cond = min(c_rej, idz)

    out = {
        "C_step_rej": round(c_rej, 6),
        "I_D_Z_given_Ydist": round(idz, 6),
        "C_step_cond": round(c_step_cond, 6),
    }
    if eval_mem_equi:
        ks: List[int] = []
        yk_codes: List[int] = []
        eq_b: List[int] = []
        eq_x0: List[int] = []
        eq_y: List[int] = []
        for b in range(8):
            for u in range(8):
                for rep in range(n_reps):
                    bv = [v + (rep - 0.5 * (n_reps - 1)) * 0.02 for v in bits_vec(b, 0.5)]
                    u_init = bv + N3_REP_BGS[rep]
                    uv = bits_vec(u, 1.25)
                    if is_identity:
                        uk = [_tanh(uv[k]) for k in range(3)]
                        ye = bits_vec(u, 0.85)
                    else:
                        _, uk, _, _ = _n3_fwd_bptt(wq, u_init, [uv, zero3, zero3, zero3, zero3, zero3], zero3, compute_grad=False)
                        bg = bits_vec(b, 0.5) * 4 + [bits_vec(b, 0.5)[0]]
                        _, ye, _, _ = _n3_fwd_bptt(wq, bits_vec(u, 0.85) + bg, [zero3] * 6, zero3, compute_grad=False)
                    ks.append(u)
                    yk_codes.append(vec_to_code3(uk))
                    eq_b.append(b)
                    eq_x0.append(u)
                    eq_y.append(vec_to_code3(ye))
        out["C_mem"] = round(debiased_mutual_information(ks, yk_codes, n_perm=25, seed=seed + 71), 6)
        out["C_equi"] = round(compute_c_equi_bits(eq_b, eq_y, eq_x0, seed=seed + 93), 6)
    return out


def _n3_bptt_traj_worker(task: Tuple[int, str, float, int, float, float]) -> Dict[str, Any]:
    traj_id, init_regime, init_scale, seed, q60, q85 = task
    rng = random.Random(seed)
    w_lat = [rng.uniform(-init_scale, init_scale) for _ in range(N3_NPARAMS)]
    ma = [0.0] * N3_NPARAMS
    va = [0.0] * N3_NPARAMS
    zero3 = [0.0, 0.0, 0.0]
    checkpoints_ep = {0, 10, 20, 35, 50, 70, 90, 115, 140, 170, 200}
    ckpts: List[Dict[str, Any]] = []

    def record_ckpt(ep: int, loss_val: float, eval_ctrl: bool) -> None:
        qv = [q4_encode(v) for v in w_lat]
        act, hic, d2 = _n3_eval_dynamics(qv)
        p_v5 = _classify_phase_idx(act, hic, d2, q60, q85)
        p_fix = _classify_phase_idx(act, hic, d2, 0.35, 0.55)
        rec: Dict[str, Any] = {
            "epoch": ep,
            "train_loss": round(loss_val, 5),
            "activity": round(act, 5),
            "h_ic": round(hic, 5),
            "D2_derrida": round(d2, 5),
            "phase_v5": PHASES[p_v5],
            "phase_v5_idx": p_v5,
            "phase_fixed": PHASES[p_fix],
        }
        if eval_ctrl:
            mc = _n3_eval_control_4bit(qv, n_reps=2, seed=seed + ep * 17)
            rec["C_step_cond"] = mc["C_step_cond"]
            rec["C_step_rej"] = mc["C_step_rej"]
            rec["I_D_Z_given_Ydist"] = mc["I_D_Z_given_Ydist"]
        ckpts.append(rec)

    record_ckpt(0, 1.0, eval_ctrl=True)
    for ep in range(1, 201):
        # Gradual STE quantization-aware BPTT
        alpha = 0.0 if ep < 70 else (1.0 if ep >= 150 else (ep - 70) / 80.0)
        we = [(1.0 - alpha) * v + alpha * q4_decode(q4_encode(v)) for v in w_lat]
        gw = [0.0] * N3_NPARAMS
        tot = 0.0
        batch = 12
        for _ in range(batch):
            b = rng.randrange(8)
            u = rng.randrange(8)
            bv = bits_vec(b, 0.5)
            uv = bits_vec(u, 1.25)
            bg = [rng.choice([-0.5, 0.5]) for _ in range(N3_L - 3)]
            u_init = bv + bg
            l0, _, _, g0 = _n3_fwd_bptt(we, u_init, [zero3] * 6, zero3, compute_grad=True)
            l1, _, _, g1 = _n3_fwd_bptt(we, u_init, [uv, zero3, uv, zero3, uv, uv], zero3, compute_grad=True)
            tot += 0.5 * (l0 + l1)
            inv2b = 0.5 / batch
            for k in range(N3_NPARAMS):
                gw[k] += (g0[k] + g1[k]) * inv2b
        b1c = 1.0 - 0.9 ** ep
        b2c = 1.0 - 0.999 ** ep
        for k in range(N3_NPARAMS):
            gc = max(-3.0, min(3.0, gw[k]))
            ma[k] = 0.9 * ma[k] + 0.1 * gc
            va[k] = 0.999 * va[k] + 0.001 * gc * gc
            w_lat[k] = max(-2.8, min(2.45, w_lat[k] - 0.035 * (ma[k] / b1c) / (math.sqrt(va[k] / b2c) + 1e-8)))
        if ep in checkpoints_ep:
            record_ckpt(ep, tot / batch, eval_ctrl=(ep in {0, 50, 115, 200}))

    # Final full 256-trial 4-bit control evaluation + 8 exact 1-bit flip neighborhood audit
    q_final = [q4_encode(v) for v in w_lat]
    final_ctrl = _n3_eval_control_4bit(q_final, n_reps=4, seed=seed + 9001)
    ckpts[-1]["C_step_cond_full"] = final_ctrl["C_step_cond"]
    ckpts[-1]["C_step_rej_full"] = final_ctrl["C_step_rej"]
    ckpts[-1]["I_D_Z_given_Ydist_full"] = final_ctrl["I_D_Z_given_Ydist"]

    rng_nb = random.Random(seed + 9999)
    flip_bits = rng_nb.sample(range(N3_NBITS), 8)
    nbr_phases: List[int] = []
    nbr_csteps: List[float] = []
    for bp in flip_bits:
        qn = _n3_flip_bit(q_final, bp)
        a_n, h_n, d2_n = _n3_eval_dynamics(qn)
        nbr_phases.append(_classify_phase_idx(a_n, h_n, d2_n, q60, q85))
        if final_ctrl["C_step_cond"] >= 0.5:
            mc_n = _n3_eval_control_4bit(qn, n_reps=2, seed=seed + 9500 + bp)
            nbr_csteps.append(mc_n["C_step_cond"])

    return {
        "traj_id": traj_id,
        "init_regime": init_regime,
        "seed": seed,
        "start_phase_v5": ckpts[0]["phase_v5"],
        "end_phase_v5": ckpts[-1]["phase_v5"],
        "final_C_step_cond": final_ctrl["C_step_cond"],
        "final_C_step_rej": final_ctrl["C_step_rej"],
        "final_I_D_Z_given_Ydist": final_ctrl["I_D_Z_given_Ydist"],
        "converged_ge05": bool(final_ctrl["C_step_cond"] >= 0.5),
        "converged_ge10": bool(final_ctrl["C_step_cond"] >= 1.0),
        "checkpoints": ckpts,
        "converged_1bit_nbr_phases_v5": [PHASES[p] for p in nbr_phases],
        "converged_1bit_nbr_same_phase_frac": round(
            sum(1 for p in nbr_phases if p == ckpts[-1]["phase_v5_idx"]) / len(nbr_phases), 4
        ),
        "converged_1bit_nbr_mean_C_step_cond": round(mean(nbr_csteps), 4) if nbr_csteps else None,
    }


def _build_transition_graph(
    base_phases: Sequence[int],
    nbr_phases_list: Sequence[Sequence[int]],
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
    T_mat = []
    for a in range(5):
        rs = sum(counts[a])
        T_mat.append([counts[a][b] / rs if rs > 0 else 0.0 for b in range(5)])
    L_mat = [
        [math.log2((T_mat[a][b] + 0.01) / (pi_target[b] + 0.01)) for b in range(5)]
        for a in range(5)
    ]
    diag_lifts = [L_mat[i][i] for i in range(5)]
    off_diag_lifts = [L_mat[a][b] for a in range(5) for b in range(5) if a != b]
    return {
        "n_base": n_base,
        "n_edges": n_edges,
        "phase_counts_base": {PHASES[i]: base_counts[i] for i in range(5)},
        "pi_base": [round(x, 6) for x in pi_base],
        "pi_target": [round(x, 6) for x in pi_target],
        "counts": counts,
        "T_matrix": [[round(x, 6) for x in row] for row in T_mat],
        "L_matrix": [[round(x, 6) for x in row] for row in L_mat],
        "diag_lifts": [round(x, 6) for x in diag_lifts],
        "off_diag_lifts": [round(x, 6) for x in off_diag_lifts],
        "mean_diag_lift": round(mean(diag_lifts), 6),
        "mean_off_diag_lift": round(mean(off_diag_lifts), 6),
        "mean_self_loop_prob": round(mean([T_mat[i][i] for i in range(5)]), 6),
        "two_feature_bifurcation": {
            "L_P3_to_P4": round(L_mat[3][4], 4),
            "L_P4_to_P3": round(L_mat[4][3], 4),
            "P3_P4_mean_lift": round(0.5 * (L_mat[3][4] + L_mat[4][3]), 4),
            "P3_P4_both_positive": bool(L_mat[3][4] > 0.0 and L_mat[4][3] > 0.0),
            "L_P1_to_P3": round(L_mat[1][3], 4),
            "L_P3_to_P1": round(L_mat[3][1], 4),
            "L_P1_to_P4": round(L_mat[1][4], 4),
            "L_P4_to_P1": round(L_mat[4][1], 4),
            "P1_chasm_mean_lift": round(0.25 * (L_mat[1][3] + L_mat[3][1] + L_mat[1][4] + L_mat[4][1]), 4),
            "P1_chasm_all_negative": bool(L_mat[1][3] < 0.0 and L_mat[3][1] < 0.0 and L_mat[1][4] < 0.0 and L_mat[4][1] < 0.0),
        },
    }


def _clipped_gauss_walk_lift(sigma: float) -> List[List[float]]:
    def cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    T = []
    for a in range(5):
        row = []
        for b in range(5):
            lo = -1e9 if b == 0 else (b - 0.5 - a) / sigma
            hi = 1e9 if b == 4 else (b + 0.5 - a) / sigma
            p = (1.0 if hi > 1e8 else cdf(hi)) - (0.0 if lo < -1e8 else cdf(lo))
            row.append(max(0.0, p))
        s = sum(row)
        T.append([p / s for p in row])
    pi = [sum(T[a][b] for a in range(5)) / 5.0 for b in range(5)]
    return [[math.log2((T[a][b] + 0.01) / (pi[b] + 0.01)) for b in range(5)] for a in range(5)]


def _compare_lift_matrices(
    L_a: Sequence[Sequence[float]],
    L_b: Sequence[Sequence[float]],
    n_perm: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    off_a = [L_a[i][j] for i in range(5) for j in range(5) if i != j]
    off_b = [L_b[i][j] for i in range(5) for j in range(5) if i != j]
    full_a = [L_a[i][j] for i in range(5) for j in range(5)]
    full_b = [L_b[i][j] for i in range(5) for j in range(5)]

    r_off = pearson_r(off_a, off_b)
    rho_off = spearman_rho(off_a, off_b)
    r_full = pearson_r(full_a, full_b)
    rho_full = spearman_rho(full_a, full_b)

    # 5,000 entry permutations on off-diagonal 20 entries
    rng = random.Random(seed)
    b_shuf = list(off_b)
    ge_r = 0
    ge_abs_r = 0
    ge_rho = 0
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

    # Exact 120-permutation Mantel test (all 5! simultaneous row+col relabelings)
    m_ge_r_off = 0
    m_ge_rho_off = 0
    m_ge_r_full = 0
    for perm in itertools.permutations(range(5)):
        p_off = [L_b[perm[i]][perm[j]] for i in range(5) for j in range(5) if i != j]
        p_full = [L_b[perm[i]][perm[j]] for i in range(5) for j in range(5)]
        if pearson_r(off_a, p_off) >= r_off - 1e-12:
            m_ge_r_off += 1
        if spearman_rho(off_a, p_off) >= rho_off - 1e-12:
            m_ge_rho_off += 1
        if pearson_r(full_a, p_full) >= r_full - 1e-12:
            m_ge_r_full += 1

    # Beyond-1D-walk partial correlation controlling for best-fit 1D clipped Gaussian walk
    best_s = 1.0
    best_r2 = -1.0
    best_w_off: List[float] = []
    for k in range(10, 201):
        sig = k * 0.02
        Lw = _clipped_gauss_walk_lift(sig)
        w_off = [Lw[i][j] for i in range(5) for j in range(5) if i != j]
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

    # Residuals after linear regression on best-fit 1D walk for permutation p-value
    def resid(v: Sequence[float], w: Sequence[float]) -> List[float]:
        mv = mean(v)
        mw = mean(w)
        vw = sum((wi - mw) ** 2 for wi in w)
        beta = sum((vi - mv) * (wi - mw) for vi, wi in zip(v, w)) / max(1e-12, vw)
        return [(vi - mv) - beta * (wi - mw) for vi, wi in zip(v, w)]

    res_a = resid(off_a, best_w_off)
    res_b = resid(off_b, best_w_off)
    res_b_shuf = list(res_b)
    p_ge_partial = 0
    for _ in range(n_perm):
        rng.shuffle(res_b_shuf)
        if pearson_r(res_a, res_b_shuf) >= partial_r - 1e-12:
            p_ge_partial += 1

    return {
        "off_diag_20": {
            "pearson_r": round(r_off, 4),
            "spearman_rho": round(rho_off, 4),
            "p_perm_pearson_greater": round((ge_r + 1) / (n_perm + 1), 6),
            "p_perm_pearson_twosided": round((ge_abs_r + 1) / (n_perm + 1), 6),
            "p_perm_spearman_greater": round((ge_rho + 1) / (n_perm + 1), 6),
        },
        "full_5x5": {
            "pearson_r": round(r_full, 4),
            "spearman_rho": round(rho_full, 4),
        },
        "exact_mantel_120": {
            "p_mantel_off_diag_r": round(m_ge_r_off / 120.0, 6),
            "p_mantel_off_diag_rho": round(m_ge_rho_off / 120.0, 6),
            "p_mantel_full_5x5_r": round(m_ge_r_full / 120.0, 6),
        },
        "beyond_1d_clipped_gaussian_walk": {
            "best_fit_sigma": round(best_s, 3),
            "r_neural_vs_walk": round(r_aw, 4),
            "r_ref_vs_walk": round(r_bw, 4),
            "partial_r_off_diag_20": round(partial_r, 4),
            "p_perm_partial_greater": round((p_ge_partial + 1) / (n_perm + 1), 6),
        },
    }


def run_exp_n3(pool: ProcessPoolExecutor) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.time()
    n_base = 256
    n_flips = 8
    rng = random.Random(MASTER_SEED + 50000)
    tasks_a = []
    for idx in range(n_base):
        qbase = [rng.randrange(16) for _ in range(N3_NPARAMS)]
        flip_positions = rng.sample(range(N3_NBITS), n_flips)
        tasks_a.append((idx, qbase, flip_positions))

    res_a = list(pool.map(_n3_base_and_neighbors_worker, tasks_a))

    # Scale-free quantile thresholds V5_Pure_Quantile_60_85 calibrated on base ensemble active networks
    active_d2 = sorted(r["base"][2] for r in res_a if r["base"][0] > 0.005)
    q60 = active_d2[int(0.60 * len(active_d2))]
    q85 = active_d2[int(0.85 * len(active_d2))]

    base_v5 = [_classify_phase_idx(*r["base"], q60, q85) for r in res_a]
    nbrs_v5 = [[_classify_phase_idx(*obs, q60, q85) for obs in r["nbrs"]] for r in res_a]
    graph_v5 = _build_transition_graph(base_v5, nbrs_v5)

    base_fix = [_classify_phase_idx(*r["base"], 0.35, 0.55) for r in res_a]
    nbrs_fix = [[_classify_phase_idx(*obs, 0.35, 0.55) for obs in r["nbrs"]] for r in res_a]
    graph_fix = _build_transition_graph(base_fix, nbrs_fix)

    # Load ONLY Gate 1 off-diagonal/5x5 lift matrices for ECA, KBN, TM
    with open(GATE1_RESULTS_PATH, "r") as f:
        g1_data = json.load(f)
    cross_v5: Dict[str, Any] = {}
    cross_fix: Dict[str, Any] = {}
    for ref_name in ("ECA", "KBN", "TM"):
        L_ref = g1_data["target1"]["graphs"][ref_name]["L_matrix"]
        cross_v5[f"NEURAL_vs_{ref_name}"] = _compare_lift_matrices(
            graph_v5["L_matrix"], L_ref, n_perm=5000, seed=MASTER_SEED + 60000 + len(cross_v5) * 19
        )
        cross_fix[f"NEURAL_vs_{ref_name}"] = _compare_lift_matrices(
            graph_fix["L_matrix"], L_ref, n_perm=5000, seed=MASTER_SEED + 61000 + len(cross_fix) * 19
        )

    # N3_B: 30 QAT-STE BPTT training trajectories (15 low-activity init + 15 random init)
    tasks_b = []
    for tid in range(30):
        if tid < 15:
            tasks_b.append((tid, "low_activity_init", 0.22, MASTER_SEED + 70000 + tid * 31, q60, q85))
        else:
            tasks_b.append((tid, "random_init", 1.10, MASTER_SEED + 70000 + tid * 31, q60, q85))

    trajs = list(pool.map(_n3_bptt_traj_worker, tasks_b))

    # Aggregate BPTT stepping-stone statistics
    bptt_trans = [[0] * 5 for _ in range(5)]
    phase_visit_counts = [0] * 5
    start_phase_counts = [0] * 5
    end_phase_counts = [0] * 5
    n_start_frozen = 0
    n_frozen_reach_active = 0
    n_direct_frozen_to_p3 = 0
    n_stepping_via_p2_or_p4 = 0
    n_direct_frozen_to_p3_or_p4 = 0
    n_frozen_reach_p3_p4 = 0
    converged_end_phases = [0] * 5

    for tr in trajs:
        ck = tr["checkpoints"]
        p_seq = [c["phase_v5_idx"] for c in ck]
        start_phase_counts[p_seq[0]] += 1
        end_phase_counts[p_seq[-1]] += 1
        if tr["converged_ge05"]:
            converged_end_phases[p_seq[-1]] += 1
        for p in set(p_seq):
            phase_visit_counts[p] += 1
        for i in range(len(p_seq) - 1):
            bptt_trans[p_seq[i]][p_seq[i + 1]] += 1

        # Audit stepping-stone path for trajectories starting in frozen phases (P0 or P1)
        if p_seq[0] in (0, 1):
            n_start_frozen += 1
            first_active_idx = next((i for i, p in enumerate(p_seq) if p >= 2), None)
            if first_active_idx is not None:
                n_frozen_reach_active += 1
                first_active_phase = p_seq[first_active_idx]
                if first_active_phase == 3:
                    n_direct_frozen_to_p3 += 1
                if first_active_phase in (3, 4):
                    n_direct_frozen_to_p3_or_p4 += 1
            first_p3p4 = next((i for i, p in enumerate(p_seq) if p in (3, 4)), None)
            if first_p3p4 is not None:
                n_frozen_reach_p3_p4 += 1
                if any(p == 2 for p in p_seq[:first_p3p4]):
                    n_stepping_via_p2_or_p4 += 1

    conv_trajs = [tr for tr in trajs if tr["converged_ge05"]]
    conv_ge10 = [tr for tr in trajs if tr["converged_ge10"]]
    bptt_summary = {
        "n_trajectories": len(trajs),
        "n_converged_Cstep_ge05": len(conv_trajs),
        "n_converged_Cstep_ge10": len(conv_ge10),
        "mean_final_C_step_cond": round(mean([tr["final_C_step_cond"] for tr in trajs]), 4),
        "max_final_C_step_cond": round(max(tr["final_C_step_cond"] for tr in trajs), 4),
        "mean_converged_C_step_cond": round(mean([tr["final_C_step_cond"] for tr in conv_trajs]), 4) if conv_trajs else 0.0,
        "start_phase_counts_v5": {PHASES[i]: start_phase_counts[i] for i in range(5)},
        "end_phase_counts_v5": {PHASES[i]: end_phase_counts[i] for i in range(5)},
        "converged_end_phase_counts_v5": {PHASES[i]: converged_end_phases[i] for i in range(5)},
        "phase_ever_visited_counts_v5": {PHASES[i]: phase_visit_counts[i] for i in range(5)},
        "checkpoint_transition_matrix_counts": bptt_trans,
        "stepping_stone_audit_from_frozen_P0_P1": {
            "n_started_in_P0_or_P1": n_start_frozen,
            "n_reached_active_P2_P3_P4": n_frozen_reach_active,
            "n_direct_jump_frozen_to_P3": n_direct_frozen_to_p3,
            "n_direct_jump_frozen_to_P3_or_P4": n_direct_frozen_to_p3_or_p4,
            "n_reached_P3_or_P4_total": n_frozen_reach_p3_p4,
            "n_entered_P3_or_P4_via_P2_stepping_stone": n_stepping_via_p2_or_p4,
            "direct_P0P1_to_P3_rate_of_active_entries": round(
                n_direct_frozen_to_p3 / max(1, n_frozen_reach_active), 4
            ),
            "P2_stepping_stone_rate_into_active": round(
                (n_frozen_reach_active - n_direct_frozen_to_p3_or_p4) / max(1, n_frozen_reach_active), 4
            ),
        },
        "converged_1bit_neighborhood": {
            "n_converged_audited": len(conv_trajs),
            "mean_same_phase_1bit_frac": round(
                mean([tr["converged_1bit_nbr_same_phase_frac"] for tr in conv_trajs]), 4
            ) if conv_trajs else 0.0,
            "mean_1bit_nbr_C_step_cond": round(
                mean([tr["converged_1bit_nbr_mean_C_step_cond"] for tr in conv_trajs if tr["converged_1bit_nbr_mean_C_step_cond"] is not None]), 4
            ) if conv_trajs else 0.0,
        },
    }

    # Dead-rock & Identity controls for EXP_N3
    controls: List[Dict[str, Any]] = []
    q_dead = [8] * N3_NPARAMS
    a_d, h_d, d2_d = _n3_eval_dynamics(q_dead)
    m_dead = _n3_eval_control_4bit(q_dead, n_reps=4, seed=MASTER_SEED + 88001, eval_mem_equi=True)
    assert m_dead["C_mem"] <= 1e-9 and m_dead["C_step_cond"] <= 1e-9 and m_dead["C_equi"] <= 1e-9, f"N3 Dead rock failed: {m_dead}"
    assert _classify_phase_idx(a_d, h_d, d2_d, q60, q85) == 0
    controls.append({
        "experiment": "EXP_N3",
        "universe": "NEURAL_N3",
        "label": "N3_4bit_DeadRock_W0",
        "kind": "dead_rock",
        "expected": "0.000 / 0.000 / 0.000",
        "phase": "P0_TRIVIAL",
        "C_mem": m_dead["C_mem"],
        "C_step": m_dead["C_step_cond"],
        "C_step_cond": m_dead["C_step_cond"],
        "I_D_Z_given_Ydist": m_dead["I_D_Z_given_Ydist"],
        "C_equi": m_dead["C_equi"],
        "status": "PASS",
    })

    m_id = _n3_eval_control_4bit(q_dead, n_reps=4, seed=MASTER_SEED + 88002, is_identity=True, eval_mem_equi=True)
    q_id_dyn = [8] * N3_NPARAMS
    q_id_dyn[1] = 15
    q_id_dyn[21] = 15
    a_i, h_i, d2_i = _n3_eval_dynamics(q_id_dyn)
    assert abs(m_id["C_mem"] - 3.0) <= 1e-6 and m_id["C_step_cond"] <= 1e-9 and m_id["C_equi"] <= 1e-9, f"N3 Identity failed: {m_id}"
    assert _classify_phase_idx(a_i, h_i, d2_i, q60, q85) == 1
    controls.append({
        "experiment": "EXP_N3",
        "universe": "NEURAL_N3",
        "label": "N3_4bit_Identity_PassThrough",
        "kind": "identity",
        "expected": "3.000 / 0.000 / 0.000",
        "phase": "P1_FIXED_MEM",
        "C_mem": m_id["C_mem"],
        "C_step": m_id["C_step_cond"],
        "C_step_cond": m_id["C_step_cond"],
        "I_D_Z_given_Ydist": m_id["I_D_Z_given_Ydist"],
        "C_equi": m_id["C_equi"],
        "status": "PASS",
    })

    # Size-matched random 4-bit control null (10 untrained random 4-bit nets)
    rng_null = random.Random(MASTER_SEED + 89000)
    n3_nulls = [
        _n3_eval_control_4bit([rng_null.randrange(16) for _ in range(N3_NPARAMS)], n_reps=4, seed=MASTER_SEED + 89100 + s)
        for s in range(10)
    ]
    random_null_summary = {
        "n_samples": len(n3_nulls),
        "mean_C_step_cond": round(mean([x["C_step_cond"] for x in n3_nulls]), 4),
        "max_C_step_cond": round(max(x["C_step_cond"] for x in n3_nulls), 4),
        "mean_I_D_Z_given_Ydist": round(mean([x["I_D_Z_given_Ydist"] for x in n3_nulls]), 4),
    }

    elapsed = round(time.time() - t0, 2)
    return (
        {
            "exp_id": "EXP_N3",
            "elapsed_sec": elapsed,
            "config": {
                "model_family": "1D Periodic Ring (L=16) 2-Channel 4-bit Quantized Tiled NCA (Ch1 NH3)",
                "n_params": N3_NPARAMS,
                "weight_bit_width": 4,
                "genome_bits_B": N3_NBITS,
                "n_base_random_nets": n_base,
                "n_1bit_flips_per_base": n_flips,
                "total_1edit_edges": n_base * n_flips,
                "v5_quantile_thresholds": {"q60_D2": round(q60, 6), "q85_D2": round(q85, 6)},
                "fixed_thresholds": {"q_low_D2": 0.35, "q_high_D2": 0.55},
                "null_permutations": 5000,
                "mantel_permutations_exact": 120,
            },
            "N3_A_random_4bit_ensemble": {
                "primary_scale_free_quantile_V5": {
                    "graph": graph_v5,
                    "cross_formalism_vs_gate1": cross_v5,
                },
                "secondary_fixed_threshold": {
                    "graph": graph_fix,
                    "cross_formalism_vs_gate1": cross_fix,
                },
            },
            "N3_B_bptt_training_trajectories": {
                "summary": bptt_summary,
                "trajectories": trajs,
            },
            "random_weight_nulls": random_null_summary,
            "dead_rock_checks": controls,
        },
        controls,
    )


# =============================================================================
# Summary Markdown Writer & Main Entrypoint
# =============================================================================

def write_summary_md(results: Dict[str, Any]) -> str:
    n1 = results["EXP_N1"]
    n2 = results["EXP_N2"]
    n3 = results["EXP_N3"]

    lines: List[str] = []
    lines.append("# Project Cartography — Gate 2 Division IV (Frontier Neural & AI Substrates) Summary")
    lines.append("")
    lines.append(f"- **Master Seed**: `{results['metadata']['master_seed']}`")
    lines.append(f"- **Runtime**: `{results['metadata']['total_elapsed_sec']}s` on `{results['metadata']['cpu_count']}` CPUs (Python `{results['metadata']['python_version']}`, stdlib + `info_metrics.py`, real analytical BPTT + Adam)")
    lines.append(f"- **Dead-Rock & Identity Controls**: `{len(results['dead_rock_checks'])}` total controls — **ALL PASSED** (`all_passed = {results['dead_rock_sanity_audit']['all_passed']}`)")
    lines.append("")

    # Dead rock table
    lines.append("## 0. Mandatory Dead-Rock (0.000-bit) & Identity Pass-Through Audit")
    lines.append("")
    lines.append("| Experiment | Control | Kind | `C_mem` (b) | `C_step_cond` (b) | `I(D;Z\\|Y)` (b) | `C_equi` (b) | Status |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|")
    for c in results["dead_rock_checks"]:
        lines.append(
            f"| {c['experiment']} | {c['label']} | {c['kind']} | "
            f"{c['C_mem']:.3f} | {c['C_step_cond']:.3f} | {c['I_D_Z_given_Ydist']:.3f} | {c['C_equi']:.3f} | **{c['status']}** |"
        )
    lines.append("")

    # EXP_N1
    lines.append("## 1. `EXP_N1` — Sharpened `LAW-1` (Shared-Port Capacity Simplex & Dual-Schedule State Tax)")
    lines.append("")
    lines.append("| Architecture | Regime | Max `C_mem+C_step_cond` | Joint Mean Sum | Breach `>3.0824` | Max `C_step_cond` | Max `I(D;Z\\|Y)` | Pareto `rho` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for aid in ("N1_A_memoryless_dimZ0", "N1_B_rnn_hidden_sink_dimZ4"):
        for reg in ("same_schedule", "dual_schedule"):
            s = n1["summary"][aid][reg]
            lines.append(
                f"| `{aid}` | `{reg}` | {s['max_C_sum']:.3f} | {s['joint_mean_C_sum']:.3f} | "
                f"{s['n_breach_3_0824']}/{s['n_runs']} ({s['breach_3_0824_frac']*100:.1f}%) | "
                f"{s['max_C_step_cond']:.3f} | {s['max_I_D_Z_given_Ydist']:.3f} | {s['pareto_spearman_rho_Cmem_vs_Cstep']:.3f} |"
            )
    lines.append("")
    lines.append("### `EXP_N1` Pareto Sweep (`N1_B_rnn_hidden_sink_dimZ4`)")
    lines.append("")
    lines.append("| `lambda` | Same `C_mem` | Same `C_step_cond` | Same Sum | Dual `C_mem` | Dual `C_step_cond` | Dual `I(D;Z\\|Y)` | Dual Sum |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lam in n1["config"]["lambdas"]:
        lk = f"{lam:.2f}"
        ss = n1["summary"]["N1_B_rnn_hidden_sink_dimZ4"]["same_schedule"]["by_lambda"][lk]
        ds = n1["summary"]["N1_B_rnn_hidden_sink_dimZ4"]["dual_schedule"]["by_lambda"][lk]
        lines.append(
            f"| {lam:.2f} | {ss['mean_C_mem']:.3f} | {ss['mean_C_step_cond']:.3f} | {ss['mean_C_sum']:.3f} | "
            f"{ds['mean_C_mem']:.3f} | {ds['mean_C_step_cond']:.3f} | {ds['mean_I_D_Z_given_Ydist']:.3f} | {ds['mean_C_sum']:.3f} |"
        )
    lines.append("")

    # EXP_N2
    lines.append("## 2. `EXP_N2` — Sharpened `LAW-2` (Full-Symmetry Tiled NCA vs. Hidden Channels vs. Unshared MLP + Eigen Ceiling)")
    lines.append("")
    lines.append("| Architecture | Params | `K_4bit` (b) | `K_LZ` (b) | Mean `C_mem` | Mean `C_step_cond` | Max Sum | Coex `>=0.5` | Coex `>=1.0` | Eigen `mu_c` (full-ring) | Eigen `mu_c` (mean-win) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for aid in ("N2_A_tiled_1ch_nca", "N2_B_tiled_ch1_nca", "N2_B_tiled_ch2_nca", "N2_B_tiled_ch4_nca", "N2_C_unshared_per_site_mlp"):
        s = n2["summary"][aid]
        lines.append(
            f"| `{aid}` | {s['n_unique_params']} | {s['k_4bit_bits']} | {s['mean_k_eff_lz_bits']:.1f} | "
            f"{s['float_mean_C_mem']:.3f} | {s['float_mean_C_step_cond']:.3f} | {s['float_max_C_sum']:.3f} | "
            f"{s['interior_coexistence_ge05_frac']*100:.1f}% | {s['interior_coexistence_ge10_frac']*100:.1f}% | "
            f"{s['eigen_mu_c_50pct_full_ring']:.4f} | {s['eigen_mu_c_50pct_mean_window']:.4f} |"
        )
    lines.append("")
    lines.append("### `EXP_N2` Eigen 5-Generation Noisy Copy Retention (`full-ring min-window % / mean-window %` across bit-flip rate `mu`)")
    lines.append("")
    mus = n2["config"]["eigen_mu_grid"]
    lines.append("| Architecture | `K_4bit` | " + " | ".join(f"`mu={m}`" for m in mus) + " |")
    lines.append("|---|---:|" + "|".join(["---:"] * len(mus)) + "|")
    for aid in ("N2_A_tiled_1ch_nca", "N2_B_tiled_ch1_nca", "N2_B_tiled_ch2_nca", "N2_B_tiled_ch4_nca", "N2_C_unshared_per_site_mlp"):
        s = n2["summary"][aid]
        vals = " | ".join(
            f"{c['retain_full_ring_frac']*100:.1f}%/{c['retain_sum_frac']*100:.1f}% ({c['mean_min_win_sum']:.2f}b)"
            for c in s["eigen_copy_survival_curves"]
        )
        lines.append(f"| `{aid}` | {s['k_4bit_bits']}b | {vals} |")
    lines.append("")

    # EXP_N3
    lines.append("## 3. `EXP_N3` — Sharpened `LAW-3` (1-Edit 4-bit Quantized Neural Adjacency & BPTT Stepping-Stone Trajectories)")
    lines.append("")
    g5 = n3["N3_A_random_4bit_ensemble"]["primary_scale_free_quantile_V5"]["graph"]
    c5 = n3["N3_A_random_4bit_ensemble"]["primary_scale_free_quantile_V5"]["cross_formalism_vs_gate1"]
    tf = g5["two_feature_bifurcation"]
    lines.append(f"- **Primary (`V5_Pure_Quantile_60_85`) Base Phase Counts** (`N=256`, `2,048` 1-bit flip edges, `q60={n3['config']['v5_quantile_thresholds']['q60_D2']:.3f}`, `q85={n3['config']['v5_quantile_thresholds']['q85_D2']:.3f}`): `{g5['phase_counts_base']}`")
    lines.append(f"- **Two-Feature Bifurcation Signs**:")
    lines.append(f"  - `P3 <-> P4` active hub: `L[3][4]={tf['L_P3_to_P4']:+.3f}`, `L[4][3]={tf['L_P4_to_P3']:+.3f}` (mean `{tf['P3_P4_mean_lift']:+.3f}`, both positive = `{tf['P3_P4_both_positive']}`)")
    lines.append(f"  - `P1` frozen-active chasm: `L[1][3]={tf['L_P1_to_P3']:+.3f}`, `L[3][1]={tf['L_P3_to_P1']:+.3f}`, `L[1][4]={tf['L_P1_to_P4']:+.3f}`, `L[4][1]={tf['L_P4_to_P1']:+.3f}` (mean `{tf['P1_chasm_mean_lift']:+.3f}`, all negative = `{tf['P1_chasm_all_negative']}`)")
    lines.append("")
    lines.append("### Cross-Formalism Off-Diagonal Lift Correlation (`V5_Pure_Quantile_60_85` vs Gate 1 ECA / KBN / TM)")
    lines.append("")
    lines.append("| Pair | Off-Diag `r` | Off-Diag `rho` | Perm `p` (5000) | Exact Mantel `p` (120) | Beyond-1D-Walk Partial `r` | Partial Perm `p` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for ref in ("ECA", "KBN", "TM"):
        m = c5[f"NEURAL_vs_{ref}"]
        lines.append(
            f"| `NEURAL vs {ref}` | {m['off_diag_20']['pearson_r']:+.4f} | {m['off_diag_20']['spearman_rho']:+.4f} | "
            f"{m['off_diag_20']['p_perm_pearson_greater']:.5f} | {m['exact_mantel_120']['p_mantel_off_diag_r']:.5f} | "
            f"{m['beyond_1d_clipped_gaussian_walk']['partial_r_off_diag_20']:+.4f} | {m['beyond_1d_clipped_gaussian_walk']['p_perm_partial_greater']:.5f} |"
        )
    lines.append("")
    bs = n3["N3_B_bptt_training_trajectories"]["summary"]
    ss_a = bs["stepping_stone_audit_from_frozen_P0_P1"]
    lines.append("### `N3_B` BPTT Gradient-Training Trajectories (`N=30`, QAT-STE 4-bit)")
    lines.append("")
    lines.append(f"- **Convergence**: `{bs['n_converged_Cstep_ge05']}/30` reached `C_step_cond >= 0.5b`, `{bs['n_converged_Cstep_ge10']}/30` reached `>= 1.0b` (max `C_step_cond = {bs['max_final_C_step_cond']:.3f}b`, mean converged `{bs['mean_converged_C_step_cond']:.3f}b`).")
    lines.append(f"- **Start Phase Distribution (`V5`)**: `{bs['start_phase_counts_v5']}`")
    lines.append(f"- **End Phase Distribution (`V5`)**: `{bs['end_phase_counts_v5']}` (converged only: `{bs['converged_end_phase_counts_v5']}`)")
    lines.append(f"- **Stepping-Stone Audit from Frozen (`P0`/`P1`)**: `{ss_a['n_started_in_P0_or_P1']}` started frozen -> `{ss_a['n_reached_active_P2_P3_P4']}` entered active phases; direct frozen->P3 jumps = `{ss_a['n_direct_jump_frozen_to_P3']}` (`{ss_a['direct_P0P1_to_P3_rate_of_active_entries']*100:.1f}%`), P2 stepping-stone entry rate = `{ss_a['P2_stepping_stone_rate_into_active']*100:.1f}%`, entered P3/P4 via P2 = `{ss_a['n_entered_P3_or_P4_via_P2_stepping_stone']}/{ss_a['n_reached_P3_or_P4_total']}`.")
    lines.append(f"- **Converged 1-Bit-Flip Neighborhood**: mean same-phase fraction = `{bs['converged_1bit_neighborhood']['mean_same_phase_1bit_frac']*100:.1f}%`, mean 1-bit neighbor `C_step_cond` = `{bs['converged_1bit_neighborhood']['mean_1bit_nbr_C_step_cond']:.3f}b`.")
    lines.append("")

    md_text = "\n".join(lines)
    with open(OUT_MD_PATH, "w") as f:
        f.write(md_text)
    return md_text


def main() -> None:
    t_start = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print(f"[Div IV Gate 2] Launching real analytical-BPTT + Adam neural suite on {n_workers} CPUs (seed={MASTER_SEED})...")

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        print("  -> Running EXP_N1 (LAW-1 Shared-Port Simplex & Dual-Schedule State Tax)...")
        exp_n1, ctrl_n1 = run_exp_n1(pool)
        print(f"     EXP_N1 done in {exp_n1['elapsed_sec']}s.")

        print("  -> Running EXP_N2 (LAW-2 Tiled NCA vs Hidden Channels vs Unshared MLP + Eigen Ceiling)...")
        exp_n2, ctrl_n2 = run_exp_n2(pool)
        print(f"     EXP_N2 done in {exp_n2['elapsed_sec']}s.")

        print("  -> Running EXP_N3 (LAW-3 4-bit Quantized 1-Edit Adjacency & 30 BPTT Trajectories)...")
        exp_n3, ctrl_n3 = run_exp_n3(pool)
        print(f"     EXP_N3 done in {exp_n3['elapsed_sec']}s.")

    all_controls = ctrl_n1 + ctrl_n2 + ctrl_n3
    total_elapsed = round(time.time() - t_start, 2)

    results: Dict[str, Any] = {
        "metadata": {
            "project": "Project Cartography",
            "gate": 2,
            "division": "div4_neural",
            "master_seed": MASTER_SEED,
            "python_version": platform.python_version(),
            "cpu_count": n_workers,
            "total_elapsed_sec": total_elapsed,
            "probe_standard": "Div VI Conditional Ashby Sink Gating: C_step_cond = min(C_step_rej, I_adj(D; Z | Y_dist))",
            "phases": PHASES,
        },
        "dead_rock_checks": all_controls,
        "dead_rock_sanity_audit": {
            "all_passed": all(c["status"] == "PASS" for c in all_controls),
            "controls": all_controls,
        },
        "EXP_N1": exp_n1,
        "EXP_N2": exp_n2,
        "EXP_N3": exp_n3,
    }

    assert_finite_json(results)
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w") as f:
        json.dump(results, f, indent=2, allow_nan=False)

    md_text = write_summary_md(results)
    print(f"\n[Div IV Gate 2] Complete in {total_elapsed}s. Outputs written to:\n  - {OUT_JSON_PATH}\n  - {OUT_MD_PATH}\n")
    print(md_text)


if __name__ == "__main__":
    main()
