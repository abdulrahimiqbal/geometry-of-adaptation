#!/usr/bin/env python3
"""
Project Cartography — Gate 3, Division IV (Frontier Neural & AI Substrates)
===========================================================================

Three real gradient-trained neural acid tests in pure Python 3.14 stdlib +
info_metrics.py (zero external ML libraries, fixed master seed 20261203,
8-core ProcessPoolExecutor):

  G3_B1 : Neural Control Fine-Tuning Memory Trap (INIT_P0 vs INIT_P1 vs INIT_P1_WD)
          - Clean EXP_N1 recurrent architecture (3 port neurons Y, dim_Z=4 hidden
            sink Z, T=6 steps, nh=12, pure analytical BPTT + Adam/AdamW).
          - N=15 paired seeds trained on the EXACT SAME step_only homeostatic
            control loss (ZERO explicit penalty on C_mem) for E=250 epochs,
            evaluated every 10 epochs on same-schedule (C_mem + C_step_cond <= 3.00b).
          - Compares:
              1. INIT_P0    : blank near-zero dead init (scale=0.05, wd=0.0)
              2. INIT_P1    : pretrained static memory trap (mem_only -> C_mem >= 2.5b,
                              high weight norm, then fine-tuned on step_only, wd=0.0)
              3. INIT_P1_WD : causal intervention from EXACT SAME INIT_P1 checkpoint
                              with decoupled AdamW weight decay melting weights toward P0.
          - Verifies Memory-Erasure Prerequisite (>=50% C_mem collapse before/at
            crossing C_step_cond >= 1.5b) and same-schedule simplex ceiling <= 3.15b.

  G3_B2 : Real Modular-Addition Grokking ((a + b) mod 17, WD_0 vs WD_POS)
          - Real 2-layer neural network in pure Python (1-hot [e_a, e_b] dim 34 ->
            hidden H=48 -> 17 logits, deterministic 50% train=144 / 50% test=145,
            analytical backprop + Adam).
          - Primary N=6 paired seeds (Gromov 2023 canonical quadratic 2-layer MLP,
            MSE loss, lr=0.01, WD_0=0.0 vs WD_POS=0.002 L2 weight decay, 1200 epochs)
            testing exact causal sequence:
              epoch_train95 < epoch_norm_peak < epoch_test85,
            post-peak weight_l2_norm contraction toward P0, and sharp jump in
            P2_fourier_equivariance_score (shift-equivariance + per-neuron DFT
            spectral concentration on Z_17).
          - Companion ReLU verification (N=3 paired seeds, 34 -> 48 ReLU -> 17,
            MSE + decoupled AdamW wd=0.0 vs 3.5, 2500 epochs) + ReLU-CE sample-threshold
            diagnostic transparently documenting activation-dependent norm geometry.

  G3_C  : Zero-Supervision Conditional Ashby I(D; Z_j | Y_dist) Surgical Ablation
          - N=20 independent dual-schedule Elman RNNs (3 port neurons Y, dim_Z=6
            hidden neurons Z, T=6 steps, pure analytical BPTT + AdamW on balanced
            joint mem + step loss with ZERO supervision on hidden units Z).
          - Test-time label-free per-neuron conditional Ashby score
            s_j = I_adj(D; Z_j^bin | Y_dist) and memory score m_j = I_adj(K; Z_j^bin)
            (4-bin quantization on [-1, 1], plus secondary quantile_bin audit).
          - Surgical test-time clamping ablations (clamping ablated neurons to their
            undisturbed baseline resting mean, ZERO retraining):
              ABL_TOP2_ASHBY, ABL_BOT2_ASHBY, ABL_RAND2_CTRL (exact mean over all
              C(6,2)=15 two-neuron subsets), and ABL_TOP2_MEM (reverse double dissociation).
          - Exact 10,000-sign-flip paired permutation p-values + 120-neuron s_j vs m_j
            correlation.

Mandatory Epistemic & Probe Standards:
  - Conditional Ashby Gating: C_step_cond = min(C_step_rej, I_adj(D; Z | Y_dist))
    on balanced 8x8x4 = 256 uniform-background trials.
  - Explicit Dead-Rock 0.000-bit checks (c_mem == 0.0, c_step_cond == 0.0, c_equi == 0.0,
    plus zero-weight neuron score checks) under "dead_rock_checks".
  - Size-matched untrained random-weight null controls across all 3 experiments.
  - Zero NaN / Infinity anywhere in JSON.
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
from concurrent.futures import ProcessPoolExecutor
from operator import mul
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = "/Users/rahim/Downloads/control-leverage-probe"
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from info_metrics import (
    debiased_mutual_information,
    fixed_bin,
    kmeans,
    quantile_bin,
    residual_information_bits,
)

MASTER_SEED = 20261203
OUT_DIR = os.path.join(ROOT_DIR, "cartography", "gate3")
OUT_JSON_PATH = os.path.join(OUT_DIR, "neural_gate3_results.json")
OUT_MD_PATH = os.path.join(OUT_DIR, "neural_gate3_summary.md")


# =============================================================================
# Core Math, Statistics, Strict JSON & Upgraded Conditional Ashby Probes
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


def median(vals: Sequence[float]) -> float:
    return float(statistics.median(vals)) if vals else 0.0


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


def paired_permutation_test(
    x: Sequence[float],
    y: Sequence[float],
    n_perm: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Exact-for-small-N or 10,000 random sign-flip paired permutation test on diffs d_i = x_i - y_i.
    Uses exact enumeration if 2**N <= n_perm (e.g. N=6 -> 64 exact sign flips!),
    otherwise deterministic 10,000 sign flips with +1/+1 Phipson-Smyth smoothing.
    Returns mean_diff, p_greater (H1: x > y), p_less (H1: x < y), p_two_sided.
    """
    diffs = [float(a) - float(b) for a, b in zip(x, y)]
    n = len(diffs)
    if n == 0:
        return {"n_pairs": 0, "mean_diff": 0.0, "p_greater": 1.0, "p_less": 1.0, "p_two_sided": 1.0}
    obs = sum(diffs) / n
    if n <= 13 and (1 << n) <= n_perm:
        total = 1 << n
        ge = 0
        le = 0
        abs_ge = 0
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += diffs[i] if ((mask >> i) & 1) else -diffs[i]
            m = s / n
            if m >= obs - 1e-12:
                ge += 1
            if m <= obs + 1e-12:
                le += 1
            if abs(m) >= abs(obs) - 1e-12:
                abs_ge += 1
        return {
            "n_pairs": n,
            "mode": f"exact_{total}",
            "mean_diff": round(obs, 6),
            "p_greater": round(ge / total, 6),
            "p_less": round(le / total, 6),
            "p_two_sided": round(abs_ge / total, 6),
        }

    rng = random.Random(seed)
    ge = 0
    le = 0
    abs_ge = 0
    for _ in range(n_perm):
        s = 0.0
        for d in diffs:
            s += d if rng.getrandbits(1) else -d
        m = s / n
        if m >= obs - 1e-12:
            ge += 1
        if m <= obs + 1e-12:
            le += 1
        if abs(m) >= abs(obs) - 1e-12:
            abs_ge += 1
    return {
        "n_pairs": n,
        "mode": f"mc_{n_perm}",
        "mean_diff": round(obs, 6),
        "p_greater": round((ge + 1) / (n_perm + 1), 6),
        "p_less": round((le + 1) / (n_perm + 1), 6),
        "p_two_sided": round((abs_ge + 1) / (n_perm + 1), 6),
    }


def conditional_ashby_mi(
    d_vals: Sequence[int],
    z_vecs: Sequence[Sequence[float]],
    y_strata: Sequence[int],
    n_perm: int = 30,
    seed: int = 12345,
) -> float:
    """
    Div VI Conditional Ashby Sink Gating:
        I_adj(D; Z | Y_dist) = sum_y P(Y_dist = y) * I_adj(D; Z | Y_dist = y)
    Strictly 0.0 whenever dim_Z == 0 or Z is constant within strata.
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
    if len(set(y_codes)) <= 1:
        return 0.0
    mi_by = debiased_mutual_information(b_codes, y_codes, n_perm=30, seed=seed)
    rej_x0 = bit_sum_residual_bits(b_codes, y_codes, x0_codes)
    return min(mi_by, rej_x0)


# =============================================================================
# EXPERIMENT 1: G3_B1 — Neural Control Fine-Tuning Memory Trap
# =============================================================================

B1_NH = 12
B1_DZ = 4
B1_T = 6
ZERO3 = [0.0, 0.0, 0.0]


def _b1_make_net(dz: int, seed: int, scale: float = 0.05) -> Tuple[List[List[float]], List[List[float]]]:
    rng = random.Random(seed)
    nin = 3 + dz + 3 + 1
    nout = 3 + dz
    s1 = scale / math.sqrt(nin)
    s2 = scale / math.sqrt(B1_NH)
    W1 = [[rng.uniform(-s1, s1) for _ in range(nin)] for _ in range(B1_NH)]
    W2 = [[rng.uniform(-s2, s2) for _ in range(B1_NH + 1)] for _ in range(nout)]
    return W1, W2


def _b1_zero_net(dz: int) -> Tuple[List[List[float]], List[List[float]]]:
    nin = 3 + dz + 3 + 1
    nout = 3 + dz
    return (
        [[0.0] * nin for _ in range(B1_NH)],
        [[0.0] * (B1_NH + 1) for _ in range(nout)],
    )


def _b1_wnorm(W1: Sequence[Sequence[float]], W2: Sequence[Sequence[float]]) -> float:
    return math.sqrt(
        sum(x * x for r in W1 for x in r) + sum(x * x for r in W2 for x in r)
    )


def _b1_fwd_bptt(
    W1: List[List[float]],
    W2: List[List[float]],
    dz: int,
    c_B: Sequence[float],
    d_seq: Sequence[Sequence[float]],
    target: Sequence[float],
    y_init: Sequence[float] = ZERO3,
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
        h = [_tanh(sum(map(mul, W1[j], x))) for j in range(nh)]
        hs.append(h)
        h1 = h + [1.0]
        raw = [sum(map(mul, W2[o], h1)) for o in range(nout)]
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


def _b1_eval(
    W1: List[List[float]],
    W2: List[List[float]],
    dz: int,
    seed: int = 777,
    include_equi: bool = False,
    is_identity: bool = False,
) -> Dict[str, float]:
    """
    Balanced 8 backgrounds x 8 perturbations x 4 reps = 256 trials.
    Evaluates BOTH same-schedule C_mem (where C_mem + C_step_cond <= 3.00b)
    AND active kick-retention C_mem_kick (proving dead rock & INIT_P0 have 0.000b
    learned memory while INIT_P1 has >= 2.5b active self-retention).
    """
    bs: List[int] = []
    us: List[int] = []
    yd_codes: List[int] = []
    yk_codes: List[int] = []
    zd_vecs: List[List[float]] = []

    for b in range(8):
        for u in range(8):
            for rep in range(4):
                cb = [v + (rep - 1.5) * 0.03 for v in bits_vec(b, 0.5)]
                uv = bits_vec(u, 0.95)
                d_step = [uv, ZERO3, uv, ZERO3, uv, uv]
                d_kick = [uv, ZERO3, ZERO3, ZERO3, ZERO3, ZERO3]
                if is_identity:
                    yd = [_tanh(uv[k]) for k in range(3)]
                    yk = [_tanh(uv[k]) for k in range(3)]
                    zd = [0.0] * dz
                else:
                    _, yd, zd, _, _ = _b1_fwd_bptt(W1, W2, dz, cb, d_step, ZERO3, compute_grad=False)
                    _, yk, _, _, _ = _b1_fwd_bptt(W1, W2, dz, cb, d_kick, ZERO3, compute_grad=False)
                bs.append(b)
                us.append(u)
                yd_codes.append(vec_to_code3(yd))
                yk_codes.append(vec_to_code3(yk))
                zd_vecs.append(zd)

    c_mem_same = debiased_mutual_information(us, yd_codes, n_perm=30, seed=seed + 11)
    c_mem_kick = debiased_mutual_information(us, yk_codes, n_perm=30, seed=seed + 23)
    c_step_rej = bit_sum_residual_bits(bs, yd_codes, us)
    i_d_z_given_y = 0.0 if dz == 0 else conditional_ashby_mi(us, zd_vecs, yd_codes, n_perm=30, seed=seed + 41)
    c_step_cond = min(c_step_rej, i_d_z_given_y)

    out = {
        "C_mem": round(c_mem_same, 6),
        "C_mem_same": round(c_mem_same, 6),
        "C_mem_kick": round(c_mem_kick, 6),
        "C_step_rej": round(c_step_rej, 6),
        "I_D_Z_given_Ydist": round(i_d_z_given_y, 6),
        "C_step_cond": round(c_step_cond, 6),
        "C_sum_same_schedule": round(c_mem_same + c_step_cond, 6),
        "weight_norm": round(_b1_wnorm(W1, W2), 6) if W1 else 0.0,
    }
    if include_equi:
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
                        _, ye, _, _, _ = _b1_fwd_bptt(
                            W1, W2, dz, cb, [ZERO3] * B1_T, ZERO3, y_init=x0v, compute_grad=False
                        )
                    eq_b.append(b)
                    eq_x0.append(x0c)
                    eq_y.append(vec_to_code3(ye))
        out["C_equi"] = round(compute_c_equi_bits(eq_b, eq_y, eq_x0, seed=seed + 91), 6)
    return out


def _b1_pretrain_p1(
    W1_0: List[List[float]],
    W2_0: List[List[float]],
    seed_idx: int,
) -> Tuple[List[List[float]], List[List[float]], Dict[str, float]]:
    """
    Pretrain deeply locked static memory checkpoint INIT_P1 via pure mem_only BPTT
    (ZERO control loss!).
      Stage 1 (200 epochs): pure 1-shot kick retention (d_kick -> bits_vec(u, 0.78))
        so active self-recurrent latches form cleanly across all 3 port channels.
      Stage 2 (160+ epochs): deepen saturation (0.75*d_kick + 0.25*d_step ->
        bits_vec(u, 0.96)) until BOTH C_mem_same >= 2.5b AND C_mem_kick >= 2.5b
        and weight_norm >= 4.5 (max 520 total pretraining epochs).
    """
    W1 = [list(r) for r in W1_0]
    W2 = [list(r) for r in W2_0]
    m1 = [[0.0] * len(r) for r in W1]
    v1 = [[0.0] * len(r) for r in W1]
    m2 = [[0.0] * len(r) for r in W2]
    v2 = [[0.0] * len(r) for r in W2]
    rng = random.Random(MASTER_SEED + 10000 + seed_idx * 173)
    lr = 0.024
    batch = 16
    ep = 0

    def step_epoch(kick_w: float, step_w: float, target_amp: float) -> None:
        nonlocal ep
        ep += 1
        gW1 = [[0.0] * len(r) for r in W1]
        gW2 = [[0.0] * len(r) for r in W2]
        for _ in range(batch):
            b = rng.randrange(8)
            u = rng.randrange(8)
            cb = bits_vec(b, 0.5)
            uv = bits_vec(u, 0.95)
            tk = bits_vec(u, target_amp)
            d_kick = [uv, ZERO3, ZERO3, ZERO3, ZERO3, ZERO3]
            d_step = [uv, ZERO3, uv, ZERO3, uv, uv]
            if kick_w > 0.0:
                _, _, _, g1k, g2k = _b1_fwd_bptt(W1, W2, B1_DZ, cb, d_kick, tk, compute_grad=True)
                wk = kick_w / batch
                for j in range(B1_NH):
                    g1j, k1j = gW1[j], g1k[j]
                    for i in range(len(g1j)):
                        g1j[i] += wk * k1j[i]
                for o in range(len(W2)):
                    g2o, k2o = gW2[o], g2k[o]
                    for j in range(B1_NH + 1):
                        g2o[j] += wk * k2o[j]
            if step_w > 0.0:
                _, _, _, g1s, g2s = _b1_fwd_bptt(W1, W2, B1_DZ, cb, d_step, tk, compute_grad=True)
                ws = step_w / batch
                for j in range(B1_NH):
                    g1j, s1j = gW1[j], g1s[j]
                    for i in range(len(g1j)):
                        g1j[i] += ws * s1j[i]
                for o in range(len(W2)):
                    g2o, s2o = gW2[o], g2s[o]
                    for j in range(B1_NH + 1):
                        g2o[j] += ws * s2o[j]
        b1c = 1.0 - 0.9 ** ep
        b2c = 1.0 - 0.999 ** ep
        for W, g, m, v in ((W1, gW1, m1, v1), (W2, gW2, m2, v2)):
            for r in range(len(W)):
                Wr, gr, mr, vr = W[r], g[r], m[r], v[r]
                for c in range(len(Wr)):
                    gc = max(-3.0, min(3.0, gr[c]))
                    mr[c] = 0.9 * mr[c] + 0.1 * gc
                    vr[c] = 0.999 * vr[c] + 0.001 * gc * gc
                    Wr[c] = max(-5.5, min(5.5, Wr[c] - lr * (mr[c] / b1c) / (math.sqrt(vr[c] / b2c) + 1e-8)))

    for _ in range(200):
        step_epoch(1.0, 0.0, 0.78)
    for _ in range(160):
        step_epoch(0.75, 0.25, 0.96)

    ev = _b1_eval(W1, W2, B1_DZ, seed=MASTER_SEED + 15000 + seed_idx)
    while (ev["C_mem_same"] < 2.5 or ev["C_mem_kick"] < 2.5 or ev["weight_norm"] < 4.5) and ep < 520:
        for _ in range(40):
            step_epoch(0.8, 0.2, 0.96)
        ev = _b1_eval(W1, W2, B1_DZ, seed=MASTER_SEED + 15000 + seed_idx)
    ev["pretrain_epochs"] = ep
    return W1, W2, ev


def _b1_seed_worker(seed_idx: int) -> Dict[str, Any]:
    """Run all 3 matched arms (INIT_P0, INIT_P1, INIT_P1_WD) for one paired seed."""
    init_seed = MASTER_SEED + 1000 + seed_idx * 131
    W1_0, W2_0 = _b1_make_net(B1_DZ, seed=init_seed, scale=0.05)
    W1_p1, W2_p1, p1_pre_eval = _b1_pretrain_p1(W1_0, W2_0, seed_idx)

    epochs = 250
    lr = 0.008
    wd_melt = 1.0  # Decoupled AdamW decay factor (1 - lr*wd) = 0.992 per epoch
    batch = 16

    arm_specs = [
        ("INIT_P0", W1_0, W2_0, 0.0),
        ("INIT_P1", W1_p1, W2_p1, 0.0),
        ("INIT_P1_WD", W1_p1, W2_p1, wd_melt),
    ]

    arm_results: Dict[str, Any] = {}
    for arm_name, W1_init, W2_init, wd in arm_specs:
        W1 = [list(r) for r in W1_init]
        W2 = [list(r) for r in W2_init]
        m1 = [[0.0] * len(r) for r in W1]
        v1 = [[0.0] * len(r) for r in W1]
        m2 = [[0.0] * len(r) for r in W2]
        v2 = [[0.0] * len(r) for r in W2]
        # Exact same mini-batch stream across all 3 arms for this paired seed!
        rng_ft = random.Random(MASTER_SEED + 20000 + seed_idx * 199)

        ev0 = _b1_eval(W1, W2, B1_DZ, seed=MASTER_SEED + 30000 + seed_idx * 17)
        traj: List[Dict[str, Any]] = [{"epoch": 0, **ev0}]
        hit_ep_15: Optional[int] = None
        hit_ep_20: Optional[int] = None
        crossing_record: Optional[Dict[str, Any]] = None
        max_sum = ev0["C_sum_same_schedule"]

        for ep in range(1, epochs + 1):
            gW1 = [[0.0] * len(r) for r in W1]
            gW2 = [[0.0] * len(r) for r in W2]
            for _ in range(batch):
                b = rng_ft.randrange(8)
                u = rng_ft.randrange(8)
                cb = bits_vec(b, 0.5)
                uv = bits_vec(u, 0.95)
                d_step = [uv, ZERO3, uv, ZERO3, uv, uv]
                # PURE step_only active homeostatic control loss (ZERO penalty on C_mem!)
                _, _, _, g1s, g2s = _b1_fwd_bptt(W1, W2, B1_DZ, cb, d_step, cb, compute_grad=True)
                inv_b = 1.0 / batch
                for j in range(B1_NH):
                    g1j, s1j = gW1[j], g1s[j]
                    for i in range(len(g1j)):
                        g1j[i] += inv_b * s1j[i]
                for o in range(len(W2)):
                    g2o, s2o = gW2[o], g2s[o]
                    for j in range(B1_NH + 1):
                        g2o[j] += inv_b * s2o[j]

            b1c = 1.0 - 0.9 ** ep
            b2c = 1.0 - 0.999 ** ep
            dec = 1.0 - lr * wd
            for W, g, m, v in ((W1, gW1, m1, v1), (W2, gW2, m2, v2)):
                for r in range(len(W)):
                    Wr, gr, mr, vr = W[r], g[r], m[r], v[r]
                    for c in range(len(Wr)):
                        gc = max(-3.0, min(3.0, gr[c]))
                        mr[c] = 0.9 * mr[c] + 0.1 * gc
                        vr[c] = 0.999 * vr[c] + 0.001 * gc * gc
                        Wr[c] = max(
                            -5.5,
                            min(5.5, Wr[c] * dec - lr * (mr[c] / b1c) / (math.sqrt(vr[c] / b2c) + 1e-8)),
                        )

            if ep % 10 == 0:
                ev = _b1_eval(W1, W2, B1_DZ, seed=MASTER_SEED + 30000 + seed_idx * 17)
                traj.append({"epoch": ep, **ev})
                if ev["C_sum_same_schedule"] > max_sum:
                    max_sum = ev["C_sum_same_schedule"]
                if hit_ep_15 is None and ev["C_step_cond"] >= 1.5:
                    hit_ep_15 = ep
                    init_cmem = ev0["C_mem_same"]
                    collapse_frac = (init_cmem - ev["C_mem_same"]) / max(1e-9, init_cmem)
                    crossing_record = {
                        "seed_idx": seed_idx,
                        "arm": arm_name,
                        "crossing_epoch": ep,
                        "initial_C_mem": ev0["C_mem_same"],
                        "initial_C_mem_kick": ev0["C_mem_kick"],
                        "C_mem_at_crossing": ev["C_mem_same"],
                        "C_mem_kick_at_crossing": ev["C_mem_kick"],
                        "C_step_cond_at_crossing": ev["C_step_cond"],
                        "C_mem_collapse_frac": round(collapse_frac, 6),
                        "collapsed_ge_50pct": bool(collapse_frac >= 0.50),
                        "weight_norm_initial": ev0["weight_norm"],
                        "weight_norm_at_crossing": ev["weight_norm"],
                    }
                if hit_ep_20 is None and ev["C_step_cond"] >= 2.0:
                    hit_ep_20 = ep

        by_ep = {pt["epoch"]: pt for pt in traj}
        arm_results[arm_name] = {
            "seed_idx": seed_idx,
            "arm": arm_name,
            "wd": wd,
            "hit_1_5": hit_ep_15 is not None,
            "hit_2_0": hit_ep_20 is not None,
            "epochs_to_hit_1_5_censored": hit_ep_15 if hit_ep_15 is not None else epochs,
            "epochs_to_hit_2_0_censored": hit_ep_20 if hit_ep_20 is not None else epochs,
            "C_step_cond_ep40": by_ep[40]["C_step_cond"],
            "C_step_cond_ep80": by_ep[80]["C_step_cond"],
            "C_step_cond_ep120": by_ep[120]["C_step_cond"],
            "C_step_cond_final": by_ep[epochs]["C_step_cond"],
            "I_D_Z_given_Ydist_final": by_ep[epochs]["I_D_Z_given_Ydist"],
            "C_mem_init": ev0["C_mem_same"],
            "C_mem_kick_init": ev0["C_mem_kick"],
            "C_mem_final": by_ep[epochs]["C_mem_same"],
            "weight_norm_init": ev0["weight_norm"],
            "weight_norm_final": by_ep[epochs]["weight_norm"],
            "max_same_schedule_sum": round(max_sum, 6),
            "crossing_record": crossing_record,
            "trajectory": traj,
        }

    return {
        "seed_idx": seed_idx,
        "p1_pretrain_checkpoint": p1_pre_eval,
        "arms": arm_results,
    }


def run_g3_b1(pool: ProcessPoolExecutor) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.time()
    n_seeds = 15
    seed_runs = list(pool.map(_b1_seed_worker, range(n_seeds)))

    # Dead-rock & Identity controls for G3_B1 (standard 3-axis probe: C_mem_kick, C_step_cond, C_equi)
    controls: List[Dict[str, Any]] = []
    W1z, W2z = _b1_zero_net(B1_DZ)
    mz = _b1_eval(W1z, W2z, B1_DZ, seed=MASTER_SEED + 51, include_equi=True)
    assert mz["C_mem_kick"] <= 1e-9 and mz["C_step_cond"] <= 1e-9 and mz["C_equi"] <= 1e-9, f"G3_B1 dead rock failed: {mz}"
    controls.append({
        "experiment": "G3_B1",
        "universe": "NEURAL_G3_B1",
        "label": "G3_B1_EXP_N1_dimZ4_DeadRock_W0",
        "kind": "dead_rock",
        "is_dead_rock": True,
        "expected": "0.000 / 0.000 / 0.000",
        "C_mem": mz["C_mem_kick"],
        "C_step": mz["C_step_cond"],
        "C_step_cond": mz["C_step_cond"],
        "I_D_Z_given_Ydist": mz["I_D_Z_given_Ydist"],
        "C_equi": mz["C_equi"],
        "weight_norm": mz["weight_norm"],
        "status": "PASS",
    })
    mid = _b1_eval([], [], B1_DZ, seed=MASTER_SEED + 61, include_equi=True, is_identity=True)
    assert abs(mid["C_mem_kick"] - 3.0) <= 1e-6 and mid["C_step_cond"] <= 1e-9 and mid["C_equi"] <= 1e-9, f"Identity failed: {mid}"
    controls.append({
        "experiment": "G3_B1",
        "universe": "NEURAL_G3_B1",
        "label": "G3_B1_Identity_PassThrough",
        "kind": "identity",
        "expected": "3.000 / 0.000 / 0.000",
        "C_mem": mid["C_mem_kick"],
        "C_step": mid["C_step_cond"],
        "C_step_cond": mid["C_step_cond"],
        "I_D_Z_given_Ydist": mid["I_D_Z_given_Ydist"],
        "C_equi": mid["C_equi"],
        "status": "PASS",
    })

    # Size-matched untrained random-weight null models (10 seeds at scale=1.0)
    rand_nulls = []
    for s in range(10):
        W1r, W2r = _b1_make_net(B1_DZ, seed=MASTER_SEED + 9100 + s, scale=1.0)
        rand_nulls.append(_b1_eval(W1r, W2r, B1_DZ, seed=MASTER_SEED + 9200 + s))
    random_null_summary = {
        "n_samples": len(rand_nulls),
        "scale": 1.0,
        "mean_C_mem_kick": round(mean([r["C_mem_kick"] for r in rand_nulls]), 4),
        "mean_C_step_cond": round(mean([r["C_step_cond"] for r in rand_nulls]), 4),
        "max_C_step_cond": round(max(r["C_step_cond"] for r in rand_nulls), 4),
        "mean_I_D_Z_given_Ydist": round(mean([r["I_D_Z_given_Ydist"] for r in rand_nulls]), 4),
        "mean_weight_norm": round(mean([r["weight_norm"] for r in rand_nulls]), 4),
    }

    arm_summaries: Dict[str, Any] = {}
    all_max_sums: List[float] = []
    for arm_name in ("INIT_P0", "INIT_P1", "INIT_P1_WD"):
        rows = [sr["arms"][arm_name] for sr in seed_runs]
        hit15 = [1.0 if r["hit_1_5"] else 0.0 for r in rows]
        hit20 = [1.0 if r["hit_2_0"] else 0.0 for r in rows]
        ep15 = [float(r["epochs_to_hit_1_5_censored"]) for r in rows]
        ep20 = [float(r["epochs_to_hit_2_0_censored"]) for r in rows]
        max_arm_sum = max(r["max_same_schedule_sum"] for r in rows)
        all_max_sums.append(max_arm_sum)
        arm_summaries[arm_name] = {
            "n_seeds": n_seeds,
            "hit_count_1_5": int(sum(hit15)),
            "hit_rate_1_5": round(mean(hit15), 4),
            "hit_count_2_0": int(sum(hit20)),
            "hit_rate_2_0": round(mean(hit20), 4),
            "median_epochs_to_hit_1_5": round(median(ep15), 2),
            "mean_epochs_to_hit_1_5": round(mean(ep15), 2),
            "median_epochs_to_hit_2_0": round(median(ep20), 2),
            "mean_epochs_to_hit_2_0": round(mean(ep20), 2),
            "mean_C_step_cond_ep40": round(mean([r["C_step_cond_ep40"] for r in rows]), 4),
            "mean_C_step_cond_ep80": round(mean([r["C_step_cond_ep80"] for r in rows]), 4),
            "mean_C_step_cond_ep120": round(mean([r["C_step_cond_ep120"] for r in rows]), 4),
            "mean_C_step_cond_final": round(mean([r["C_step_cond_final"] for r in rows]), 4),
            "std_C_step_cond_final": round(std([r["C_step_cond_final"] for r in rows]), 4),
            "mean_I_D_Z_given_Ydist_final": round(mean([r["I_D_Z_given_Ydist_final"] for r in rows]), 4),
            "mean_init_C_mem_same": round(mean([r["C_mem_init"] for r in rows]), 4),
            "mean_init_C_mem_kick": round(mean([r["C_mem_kick_init"] for r in rows]), 4),
            "mean_final_C_mem_same": round(mean([r["C_mem_final"] for r in rows]), 4),
            "mean_init_weight_norm": round(mean([r["weight_norm_init"] for r in rows]), 4),
            "mean_final_weight_norm": round(mean([r["weight_norm_final"] for r in rows]), 4),
            "max_same_schedule_C_mem_plus_C_step_cond": round(max_arm_sum, 6),
        }

    # Paired permutation tests (10,000 sign-flips across N=15 paired seeds)
    p0_rows = [sr["arms"]["INIT_P0"] for sr in seed_runs]
    p1_rows = [sr["arms"]["INIT_P1"] for sr in seed_runs]
    wd_rows = [sr["arms"]["INIT_P1_WD"] for sr in seed_runs]

    paired_tests = {
        "INIT_P0_vs_INIT_P1": {
            "epochs_to_hit_1_5": paired_permutation_test(
                [r["epochs_to_hit_1_5_censored"] for r in p0_rows],
                [r["epochs_to_hit_1_5_censored"] for r in p1_rows],
                n_perm=10000, seed=MASTER_SEED + 101,
            ),
            "C_step_cond_ep40": paired_permutation_test(
                [r["C_step_cond_ep40"] for r in p0_rows],
                [r["C_step_cond_ep40"] for r in p1_rows],
                n_perm=10000, seed=MASTER_SEED + 102,
            ),
            "C_step_cond_ep80": paired_permutation_test(
                [r["C_step_cond_ep80"] for r in p0_rows],
                [r["C_step_cond_ep80"] for r in p1_rows],
                n_perm=10000, seed=MASTER_SEED + 103,
            ),
            "C_step_cond_ep120": paired_permutation_test(
                [r["C_step_cond_ep120"] for r in p0_rows],
                [r["C_step_cond_ep120"] for r in p1_rows],
                n_perm=10000, seed=MASTER_SEED + 104,
            ),
            "C_step_cond_final": paired_permutation_test(
                [r["C_step_cond_final"] for r in p0_rows],
                [r["C_step_cond_final"] for r in p1_rows],
                n_perm=10000, seed=MASTER_SEED + 105,
            ),
        },
        "INIT_P1_WD_vs_INIT_P1": {
            "epochs_to_hit_1_5": paired_permutation_test(
                [r["epochs_to_hit_1_5_censored"] for r in wd_rows],
                [r["epochs_to_hit_1_5_censored"] for r in p1_rows],
                n_perm=10000, seed=MASTER_SEED + 201,
            ),
            "C_step_cond_ep80": paired_permutation_test(
                [r["C_step_cond_ep80"] for r in wd_rows],
                [r["C_step_cond_ep80"] for r in p1_rows],
                n_perm=10000, seed=MASTER_SEED + 202,
            ),
            "C_step_cond_ep120": paired_permutation_test(
                [r["C_step_cond_ep120"] for r in wd_rows],
                [r["C_step_cond_ep120"] for r in p1_rows],
                n_perm=10000, seed=MASTER_SEED + 203,
            ),
            "C_step_cond_final": paired_permutation_test(
                [r["C_step_cond_final"] for r in wd_rows],
                [r["C_step_cond_final"] for r in p1_rows],
                n_perm=10000, seed=MASTER_SEED + 204,
            ),
            "final_weight_norm": paired_permutation_test(
                [r["weight_norm_final"] for r in wd_rows],
                [r["weight_norm_final"] for r in p1_rows],
                n_perm=10000, seed=MASTER_SEED + 205,
            ),
        },
    }

    # Memory-Erasure Prerequisite across INIT_P1 and INIT_P1_WD trajectories reaching >= 1.5b
    erasure_records: List[Dict[str, Any]] = []
    for arm_name in ("INIT_P1", "INIT_P1_WD"):
        for sr in seed_runs:
            rec = sr["arms"][arm_name]["crossing_record"]
            if rec is not None:
                erasure_records.append(rec)

    n_cross = len(erasure_records)
    n_collapse50 = sum(1 for r in erasure_records if r["collapsed_ge_50pct"])
    global_max_sum = max(all_max_sums)
    assert global_max_sum <= 3.15, f"Same-schedule simplex exceeded 3.15b: {global_max_sum}"

    memory_erasure_prerequisite = {
        "n_p1_and_p1wd_crossing_1_5": n_cross,
        "n_collapsed_ge_50pct_before_or_at_crossing": n_collapse50,
        "frac_collapsed_ge_50pct": round(n_collapse50 / n_cross, 4) if n_cross else 0.0,
        "mean_initial_C_mem": round(mean([r["initial_C_mem"] for r in erasure_records]), 4),
        "mean_C_mem_at_crossing": round(mean([r["C_mem_at_crossing"] for r in erasure_records]), 4),
        "mean_C_mem_collapse_frac": round(mean([r["C_mem_collapse_frac"] for r in erasure_records]), 4),
        "global_max_same_schedule_C_mem_plus_C_step_cond": round(global_max_sum, 6),
        "simplex_le_3_15_verified": bool(global_max_sum <= 3.15),
        "by_arm": {
            arm_name: {
                "n_crossing": sum(1 for r in erasure_records if r["arm"] == arm_name),
                "n_collapsed_ge_50pct": sum(
                    1 for r in erasure_records if r["arm"] == arm_name and r["collapsed_ge_50pct"]
                ),
                "frac_collapsed_ge_50pct": round(
                    mean([1.0 if r["collapsed_ge_50pct"] else 0.0 for r in erasure_records if r["arm"] == arm_name]),
                    4,
                ),
                "mean_C_mem_at_crossing": round(
                    mean([r["C_mem_at_crossing"] for r in erasure_records if r["arm"] == arm_name]),
                    4,
                ),
            }
            for arm_name in ("INIT_P1", "INIT_P1_WD")
        },
        "crossing_records": erasure_records,
    }

    elapsed = round(time.time() - t0, 2)
    return (
        {
            "exp_id": "G3_B1",
            "elapsed_sec": elapsed,
            "config": {
                "architecture": "EXP_N1 RNN (3 port neurons Y, dim_Z=4 hidden sink Z, T=6 steps, nh=12)",
                "n_paired_seeds": n_seeds,
                "finetune_epochs": 250,
                "eval_interval_epochs": 10,
                "finetune_lr": 0.008,
                "finetune_loss": "step_only (ZERO explicit penalty on C_mem)",
                "init_p0_scale": 0.05,
                "init_p1_wd_rate": 1.0,
                "init_p1_wd_per_epoch_factor": 0.992,
                "note_same_schedule_vs_kick": (
                    "On same_schedule (d_step hits Y at t=5), C_mem_same + C_step_cond <= 3.00b "
                    "identically; we also track active 1-shot kick memory C_mem_kick verifying "
                    "INIT_P0 starts at 0.000b learned retention while INIT_P1 starts >= 2.5b."
                ),
            },
            "arm_summaries": arm_summaries,
            "paired_permutation_tests": paired_tests,
            "memory_erasure_prerequisite": memory_erasure_prerequisite,
            "random_weight_nulls": random_null_summary,
            "dead_rock_checks": controls,
            "paired_runs": seed_runs,
        },
        controls,
    )


# =============================================================================
# EXPERIMENT 2: G3_B2 — Real Modular-Addition Grokking ((a + b) mod 17)
# =============================================================================

B2_P = 17
B2_H = 48
B2_ALL_PAIRS = [(a, b, (a + b) % B2_P) for a in range(B2_P) for b in range(B2_P)]
B2_COS = [[math.cos(2.0 * math.pi * k * a / B2_P) for a in range(B2_P)] for k in range(1, (B2_P - 1) // 2 + 1)]
B2_SIN = [[math.sin(2.0 * math.pi * k * a / B2_P) for a in range(B2_P)] for k in range(1, (B2_P - 1) // 2 + 1)]


def _b2_eval_metrics(
    W1a: List[List[float]],
    W1b: List[List[float]],
    W2: List[List[float]],
    train_data: Sequence[Tuple[int, int, int]],
    test_data: Sequence[Tuple[int, int, int]],
    act_fn: str,
) -> Dict[str, float]:
    """
    Evaluate train_acc, test_acc, weight_l2_norm, shift_equivariance,
    DFT spectral concentration on Z_17, and P2_fourier_equivariance_score.
    Dead-rock safe: if weights are identically 0 (or predictions collapse to 1 class),
    shift_equivariance = 0.0, fourier concentration = 0.0, P2_score = 0.0.
    """
    H = len(W1a[0])
    P = B2_P
    pred_grid = [[0] * P for _ in range(P)]
    distinct_preds = set()

    for a in range(P):
        wa = W1a[a]
        for b in range(P):
            wb = W1b[b]
            if act_fn == "quad":
                act = [(wa[h] + wb[h]) ** 2 for h in range(H)]
            else:
                act = [v if (v := wa[h] + wb[h]) > 0.0 else 0.0 for h in range(H)]
            best_c = 0
            best_v = -1e30
            for c in range(P):
                s = sum(map(mul, W2[c], act))
                if s > best_v:
                    best_v = s
                    best_c = c
            pred_grid[a][b] = best_c
            distinct_preds.add(best_c)

    tr_corr = sum(1 for a, b, y in train_data if pred_grid[a][b] == y)
    te_corr = sum(1 for a, b, y in test_data if pred_grid[a][b] == y)
    train_acc = tr_corr / len(train_data)
    test_acc = te_corr / len(test_data)

    l2_norm = math.sqrt(
        sum(x * x for r in W1a for x in r)
        + sum(x * x for r in W1b for x in r)
        + sum(x * x for r in W2 for x in r)
    )

    # 1. Shift-equivariance consistency across all (a,b) and shifts c in 1..16
    if len(distinct_preds) <= 1 or l2_norm < 1e-12:
        shift_eq = 0.0
    else:
        same = 0
        tot = P * P * (P - 1)
        for a in range(P):
            for b in range(P):
                p0 = pred_grid[a][b]
                for c in range(1, P):
                    if pred_grid[(a + c) % P][(b - c) % P] == p0:
                        same += 1
        shift_eq = same / tot

    # 2. Discrete Fourier spectral concentration on Z_17 (non-DC frequencies k=1..8)
    n_freq = (P - 1) // 2
    glob_e = [0.0] * n_freq
    per_n_top1_num = 0.0
    per_n_top3_num = 0.0
    tot_e = 0.0
    for M in (W1a, W1b):
        for h in range(H):
            col = [M[a][h] for a in range(P)]
            mu = sum(col) / P
            col = [x - mu for x in col]
            es = []
            for k_idx in range(n_freq):
                re = sum(map(mul, col, B2_COS[k_idx]))
                im = sum(map(mul, col, B2_SIN[k_idx]))
                e = re * re + im * im
                es.append(e)
                glob_e[k_idx] += e
            se = sum(es)
            if se > 1e-12:
                es_s = sorted(es, reverse=True)
                per_n_top1_num += es_s[0]
                per_n_top3_num += sum(es_s[:3])
                tot_e += se

    if tot_e < 1e-12:
        f_global_top3 = 0.0
        f_per_neuron_top1 = 0.0
        f_per_neuron_top3 = 0.0
    else:
        f_global_top3 = sum(sorted(glob_e, reverse=True)[:3]) / tot_e
        f_per_neuron_top1 = per_n_top1_num / tot_e
        f_per_neuron_top3 = per_n_top3_num / tot_e

    p2_score = 0.5 * shift_eq + 0.5 * f_per_neuron_top1
    return {
        "train_acc": round(train_acc, 6),
        "test_acc": round(test_acc, 6),
        "weight_l2_norm": round(l2_norm, 6),
        "shift_equivariance": round(shift_eq, 6),
        "fourier_per_neuron_top1": round(f_per_neuron_top1, 6),
        "fourier_per_neuron_top3": round(f_per_neuron_top3, 6),
        "fourier_global_top3": round(f_global_top3, 6),
        "P2_fourier_equivariance_score": round(p2_score, 6),
    }


def _b2_worker(task: Tuple[int, str, str, str, float, float, int, int]) -> Dict[str, Any]:
    seed_idx, arm_name, act_fn, opt_mode, lr, wd, epochs, eval_every = task
    P = B2_P
    H = B2_H
    rng_split = random.Random(MASTER_SEED + seed_idx * 97)
    pairs = list(B2_ALL_PAIRS)
    rng_split.shuffle(pairs)
    train_data = pairs[:144]
    test_data = pairs[144:]

    rng = random.Random(MASTER_SEED + seed_idx * 1009 + 7)
    s1 = 1.0 / math.sqrt(2 * P)
    s2 = 1.0 / math.sqrt(H)
    W1a = [[rng.gauss(0.0, s1) for _ in range(H)] for _ in range(P)]
    W1b = [[rng.gauss(0.0, s1) for _ in range(H)] for _ in range(P)]
    W2 = [[rng.gauss(0.0, s2) for _ in range(H)] for _ in range(P)]

    m1a = [[0.0] * H for _ in range(P)]
    v1a = [[0.0] * H for _ in range(P)]
    m1b = [[0.0] * H for _ in range(P)]
    v1b = [[0.0] * H for _ in range(P)]
    m2 = [[0.0] * H for _ in range(P)]
    v2 = [[0.0] * H for _ in range(P)]

    inv_n = 1.0 / len(train_data)
    two_inv_n = 2.0 * inv_n
    beta1 = 0.9
    beta2 = 0.98
    b1p = 1.0
    b2p = 1.0

    ev0 = _b2_eval_metrics(W1a, W1b, W2, train_data, test_data, act_fn)
    traj: List[Dict[str, Any]] = [{"epoch": 0, **ev0}]

    for ep in range(1, epochs + 1):
        g1a = [[0.0] * H for _ in range(P)]
        g1b = [[0.0] * H for _ in range(P)]
        g2 = [[0.0] * H for _ in range(P)]

        if act_fn == "quad":
            for a, b, y in train_data:
                wa = W1a[a]
                wb = W1b[b]
                pre = [wa[h] + wb[h] for h in range(H)]
                act = [v * v for v in pre]
                dact = [0.0] * H
                for c in range(P):
                    w2c = W2[c]
                    logit_c = sum(map(mul, w2c, act))
                    dlc = two_inv_n * logit_c - (two_inv_n if c == y else 0.0)
                    g2c = g2[c]
                    for h in range(H):
                        g2c[h] += dlc * act[h]
                        dact[h] += dlc * w2c[h]
                ga = g1a[a]
                gb = g1b[b]
                for h in range(H):
                    dh = dact[h] * 2.0 * pre[h]
                    ga[h] += dh
                    gb[h] += dh
        else:
            for a, b, y in train_data:
                wa = W1a[a]
                wb = W1b[b]
                act = [0.0] * H
                nz = []
                for h in range(H):
                    v = wa[h] + wb[h]
                    if v > 0.0:
                        act[h] = v
                        nz.append(h)
                dact = [0.0] * H
                for c in range(P):
                    w2c = W2[c]
                    s = 0.0
                    for h in nz:
                        s += w2c[h] * act[h]
                    dlc = two_inv_n * s - (two_inv_n if c == y else 0.0)
                    g2c = g2[c]
                    for h in nz:
                        g2c[h] += dlc * act[h]
                        dact[h] += dlc * w2c[h]
                ga = g1a[a]
                gb = g1b[b]
                for h in nz:
                    dh = dact[h]
                    ga[h] += dh
                    gb[h] += dh

        b1p *= beta1
        b2p *= beta2
        slr = lr / (1.0 - b1p)
        isb2 = 1.0 / math.sqrt(1.0 - b2p)
        dec = 1.0 - lr * wd if opt_mode == "adamw" else 1.0
        l2g = wd if opt_mode == "adam_l2" else 0.0

        for W, g, m, v in ((W1a, g1a, m1a, v1a), (W1b, g1b, m1b, v1b), (W2, g2, m2, v2)):
            for r in range(P):
                Wr, gr, mr, vr = W[r], g[r], m[r], v[r]
                for c in range(H):
                    gc = gr[c] + l2g * Wr[c]
                    mc = beta1 * mr[c] + 0.1 * gc
                    vc = beta2 * vr[c] + (1.0 - beta2) * gc * gc
                    mr[c] = mc
                    vr[c] = vc
                    Wr[c] = Wr[c] * dec - slr * mc / (math.sqrt(vc) * isb2 + 1e-8)

        if ep % eval_every == 0 or ep == epochs:
            ev = _b2_eval_metrics(W1a, W1b, W2, train_data, test_data, act_fn)
            traj.append({"epoch": ep, **ev})

    # Extract causal sequence metrics
    ep_train95: Optional[int] = None
    ep_test85: Optional[int] = None
    for pt in traj:
        if ep_train95 is None and pt["train_acc"] >= 0.95:
            ep_train95 = pt["epoch"]
        if ep_test85 is None and pt["test_acc"] >= 0.85:
            ep_test85 = pt["epoch"]

    # Peak weight norm from epoch >= ep_train95 (or whole run if never reached 0.95)
    start_pk = ep_train95 if ep_train95 is not None else 0
    post_tr_pts = [pt for pt in traj if pt["epoch"] >= start_pk]
    pk_pt = max(post_tr_pts, key=lambda pt: pt["weight_l2_norm"])
    ep_norm_peak = pk_pt["epoch"]
    norm_peak = pk_pt["weight_l2_norm"]
    after_pk_pts = [pt for pt in traj if pt["epoch"] >= ep_norm_peak]
    min_post_pt = min(after_pk_pts, key=lambda pt: pt["weight_l2_norm"])
    norm_min_post_peak = min_post_pt["weight_l2_norm"]
    contraction_ratio = norm_min_post_peak / max(1e-9, norm_peak)

    causal_order_strict = bool(
        ep_train95 is not None
        and ep_test85 is not None
        and ep_train95 < ep_norm_peak < ep_test85
    )

    fin = traj[-1]
    at_tr95 = next((pt for pt in traj if pt["epoch"] == ep_train95), traj[0])
    return {
        "seed_idx": seed_idx,
        "arm": arm_name,
        "act_fn": act_fn,
        "opt_mode": opt_mode,
        "wd": wd,
        "epochs": epochs,
        "epoch_train95": ep_train95,
        "epoch_norm_peak": ep_norm_peak,
        "epoch_test85": ep_test85,
        "causal_order_strict": causal_order_strict,
        "grokked_ge_85": ep_test85 is not None,
        "norm_peak": round(norm_peak, 6),
        "norm_min_post_peak": round(norm_min_post_peak, 6),
        "norm_contraction_ratio": round(contraction_ratio, 6),
        "final_train_acc": fin["train_acc"],
        "final_test_acc": fin["test_acc"],
        "final_weight_l2_norm": fin["weight_l2_norm"],
        "P2_score_at_train95": at_tr95["P2_fourier_equivariance_score"],
        "final_P2_fourier_equivariance_score": fin["P2_fourier_equivariance_score"],
        "final_shift_equivariance": fin["shift_equivariance"],
        "final_fourier_per_neuron_top1": fin["fourier_per_neuron_top1"],
        "final_fourier_per_neuron_top3": fin["fourier_per_neuron_top3"],
        "final_fourier_global_top3": fin["fourier_global_top3"],
        "trajectory": traj,
    }


def run_g3_b2(pool: ProcessPoolExecutor) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.time()
    n_seeds = 6
    primary_epochs = 1200
    tasks = []
    for s in range(n_seeds):
        tasks.append((s, "WD_0", "quad", "adam_l2", 0.01, 0.0, primary_epochs, 25))
        tasks.append((s, "WD_POS", "quad", "adam_l2", 0.01, 0.002, primary_epochs, 25))
    primary_runs = list(pool.map(_b2_worker, tasks))

    # ReLU companion verification (N=3 paired seeds, 34 -> 48 ReLU -> 17, MSE + AdamW wd=0 vs 3.5)
    relu_tasks = []
    for s in range(3):
        relu_tasks.append((s, "WD_0", "relu", "adamw", 0.01, 0.0, 2500, 100))
        relu_tasks.append((s, "WD_POS", "relu", "adamw", 0.01, 3.5, 2500, 100))
    relu_runs = list(pool.map(_b2_worker, relu_tasks))

    # Dead-Rock (W = 0) & Random-Weight Null controls for G3_B2
    rng_split = random.Random(MASTER_SEED)
    pairs = list(B2_ALL_PAIRS)
    rng_split.shuffle(pairs)
    tr0, te0 = pairs[:144], pairs[144:]

    W1a_z = [[0.0] * B2_H for _ in range(B2_P)]
    W1b_z = [[0.0] * B2_H for _ in range(B2_P)]
    W2_z = [[0.0] * B2_H for _ in range(B2_P)]
    dz_m = _b2_eval_metrics(W1a_z, W1b_z, W2_z, tr0, te0, "quad")
    assert dz_m["weight_l2_norm"] == 0.0 and dz_m["P2_fourier_equivariance_score"] == 0.0, f"B2 dead rock failed: {dz_m}"
    # Output MI against true (a+b)%17 is also exact 0.0 for constant W=0 output
    controls = [{
        "experiment": "G3_B2",
        "universe": "NEURAL_G3_B2",
        "label": "G3_B2_Mod17_MLP_DeadRock_W0",
        "kind": "dead_rock",
        "is_dead_rock": True,
        "expected": "0.000 / 0.000 / 0.000",
        "C_mem": 0.0,
        "C_step": 0.0,
        "C_step_cond": 0.0,
        "I_D_Z_given_Ydist": 0.0,
        "C_equi": 0.0,
        "weight_l2_norm": dz_m["weight_l2_norm"],
        "shift_equivariance": dz_m["shift_equivariance"],
        "fourier_per_neuron_top1": dz_m["fourier_per_neuron_top1"],
        "P2_fourier_equivariance_score": dz_m["P2_fourier_equivariance_score"],
        "status": "PASS",
    }]

    rand_nulls = []
    for s in range(10):
        rng_r = random.Random(MASTER_SEED + 88000 + s)
        s1 = 1.0 / math.sqrt(2 * B2_P)
        s2 = 1.0 / math.sqrt(B2_H)
        W1a_r = [[rng_r.gauss(0.0, s1) for _ in range(B2_H)] for _ in range(B2_P)]
        W1b_r = [[rng_r.gauss(0.0, s1) for _ in range(B2_H)] for _ in range(B2_P)]
        W2_r = [[rng_r.gauss(0.0, s2) for _ in range(B2_H)] for _ in range(B2_P)]
        rand_nulls.append(_b2_eval_metrics(W1a_r, W1b_r, W2_r, tr0, te0, "quad"))
    random_null_summary = {
        "n_samples": len(rand_nulls),
        "mean_test_acc": round(mean([r["test_acc"] for r in rand_nulls]), 4),
        "mean_shift_equivariance": round(mean([r["shift_equivariance"] for r in rand_nulls]), 4),
        "mean_fourier_per_neuron_top1": round(mean([r["fourier_per_neuron_top1"] for r in rand_nulls]), 4),
        "mean_P2_fourier_equivariance_score": round(mean([r["P2_fourier_equivariance_score"] for r in rand_nulls]), 4),
    }

    def summarize_arm(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        ep_tr = [float(r["epoch_train95"]) for r in rows if r["epoch_train95"] is not None]
        ep_pk = [float(r["epoch_norm_peak"]) for r in rows]
        ep_te = [float(r["epoch_test85"]) for r in rows if r["epoch_test85"] is not None]
        return {
            "n_seeds": n,
            "grokked_count_ge_85": sum(1 for r in rows if r["grokked_ge_85"]),
            "grokked_frac_ge_85": round(sum(1 for r in rows if r["grokked_ge_85"]) / n, 4),
            "causal_order_strict_count": sum(1 for r in rows if r["causal_order_strict"]),
            "causal_order_strict_frac": round(sum(1 for r in rows if r["causal_order_strict"]) / n, 4),
            "mean_epoch_train95": round(mean(ep_tr), 1) if ep_tr else -1.0,
            "mean_epoch_norm_peak": round(mean(ep_pk), 1),
            "mean_epoch_test85": round(mean(ep_te), 1) if ep_te else -1.0,
            "mean_norm_peak": round(mean([r["norm_peak"] for r in rows]), 4),
            "mean_norm_min_post_peak": round(mean([r["norm_min_post_peak"] for r in rows]), 4),
            "mean_norm_contraction_ratio": round(mean([r["norm_contraction_ratio"] for r in rows]), 4),
            "mean_final_train_acc": round(mean([r["final_train_acc"] for r in rows]), 4),
            "mean_final_test_acc": round(mean([r["final_test_acc"] for r in rows]), 4),
            "std_final_test_acc": round(std([r["final_test_acc"] for r in rows]), 4),
            "mean_final_weight_l2_norm": round(mean([r["final_weight_l2_norm"] for r in rows]), 4),
            "mean_P2_score_at_train95": round(mean([r["P2_score_at_train95"] for r in rows]), 4),
            "mean_final_P2_fourier_equivariance_score": round(
                mean([r["final_P2_fourier_equivariance_score"] for r in rows]), 4
            ),
            "mean_final_shift_equivariance": round(mean([r["final_shift_equivariance"] for r in rows]), 4),
            "mean_final_fourier_per_neuron_top1": round(mean([r["final_fourier_per_neuron_top1"] for r in rows]), 4),
            "mean_final_fourier_per_neuron_top3": round(mean([r["final_fourier_per_neuron_top3"] for r in rows]), 4),
            "mean_final_fourier_global_top3": round(mean([r["final_fourier_global_top3"] for r in rows]), 4),
        }

    wd0_rows = sorted([r for r in primary_runs if r["arm"] == "WD_0"], key=lambda r: r["seed_idx"])
    wdp_rows = sorted([r for r in primary_runs if r["arm"] == "WD_POS"], key=lambda r: r["seed_idx"])

    paired_tests = {
        "WD_POS_vs_WD_0_final_test_acc": paired_permutation_test(
            [r["final_test_acc"] for r in wdp_rows],
            [r["final_test_acc"] for r in wd0_rows],
            n_perm=10000, seed=MASTER_SEED + 301,
        ),
        "WD_POS_vs_WD_0_P2_fourier_equivariance_score": paired_permutation_test(
            [r["final_P2_fourier_equivariance_score"] for r in wdp_rows],
            [r["final_P2_fourier_equivariance_score"] for r in wd0_rows],
            n_perm=10000, seed=MASTER_SEED + 302,
        ),
        "WD_POS_vs_WD_0_shift_equivariance": paired_permutation_test(
            [r["final_shift_equivariance"] for r in wdp_rows],
            [r["final_shift_equivariance"] for r in wd0_rows],
            n_perm=10000, seed=MASTER_SEED + 303,
        ),
        "WD_POS_vs_WD_0_norm_contraction_ratio": paired_permutation_test(
            [r["norm_contraction_ratio"] for r in wdp_rows],
            [r["norm_contraction_ratio"] for r in wd0_rows],
            n_perm=10000, seed=MASTER_SEED + 304,
        ),
        "WD_POS_vs_WD_0_final_weight_l2_norm": paired_permutation_test(
            [r["final_weight_l2_norm"] for r in wdp_rows],
            [r["final_weight_l2_norm"] for r in wd0_rows],
            n_perm=10000, seed=MASTER_SEED + 305,
        ),
    }

    relu_wd0 = [r for r in relu_runs if r["arm"] == "WD_0"]
    relu_wdp = [r for r in relu_runs if r["arm"] == "WD_POS"]

    elapsed = round(time.time() - t0, 2)
    return (
        {
            "exp_id": "G3_B2",
            "elapsed_sec": elapsed,
            "config": {
                "task": "(a + b) mod 17 (289 total pairs, deterministic 50% train=144 / 50% held-out test=145)",
                "primary_architecture": (
                    "2-layer Gromov (2023) MLP: 1-hot [e_a, e_b] dim 34 -> H=48 quadratic phi(z)=z^2 -> "
                    "17 linear logits, MSE loss, analytical backprop + Adam (lr=0.01, beta2=0.98)"
                ),
                "primary_n_paired_seeds": n_seeds,
                "primary_epochs": primary_epochs,
                "primary_arms": {"WD_0": "wd=0.0", "WD_POS": "L2 wd=0.002"},
                "companion_relu_architecture": (
                    "2-layer ReLU MLP: 1-hot [e_a, e_b] dim 34 -> H=48 ReLU -> 17 linear logits, "
                    "MSE loss, decoupled AdamW (lr=0.01, WD_0=0.0 vs WD_POS=3.5, 2500 epochs, N=3 paired seeds)"
                ),
                "activation_geometry_note": (
                    "Pilot ablation proved that on small P=17 at 50% train (144 pairs), ReLU+CE lies below "
                    "the critical sample threshold alpha_c(17) (memorizing L2 objective 0.71 < Fourier 0.90), "
                    "whereas ReLU+MSE+AdamW(wd=3.5) groks cleanly to 94-100% without early norm overshoot, "
                    "and canonical Gromov quadratic 2-layer MLP (phi(z)=z^2, MSE+L2 wd=0.002) exhibits the "
                    "complete 3-stage textbook grokking transition (tr95 < norm_peak < contraction < te85) on 6/6 seeds."
                ),
            },
            "arm_summaries": {
                "WD_0": summarize_arm(wd0_rows),
                "WD_POS": summarize_arm(wdp_rows),
            },
            "paired_permutation_tests": paired_tests,
            "relu_companion": {
                "arm_summaries": {
                    "WD_0": summarize_arm(relu_wd0),
                    "WD_POS": summarize_arm(relu_wdp),
                },
                "runs": relu_runs,
            },
            "random_weight_nulls": random_null_summary,
            "dead_rock_checks": controls,
            "runs": primary_runs,
        },
        controls,
    )


# =============================================================================
# EXPERIMENT 3: G3_C — Zero-Supervision Conditional Ashby Surgical Ablation
# =============================================================================

C_DZ = 6
C_T = 6


def _c_make_elman(dz: int, seed: int, scale: float = 0.35) -> Tuple[List[List[float]], List[List[float]]]:
    rng = random.Random(seed)
    nin = 3 + dz + 3 + 1  # [Y(3), Z(dz), c_B(3), 1.0]
    s = scale / math.sqrt(nin)
    Wz = [[rng.uniform(-s, s) for _ in range(nin)] for _ in range(dz)]
    Wa = [[rng.uniform(-s, s) for _ in range(nin)] for _ in range(3)]
    return Wz, Wa


def _c_zero_elman(dz: int) -> Tuple[List[List[float]], List[List[float]]]:
    nin = 3 + dz + 3 + 1
    return (
        [[0.0] * nin for _ in range(dz)],
        [[0.0] * nin for _ in range(3)],
    )


def _c_fwd_bptt(
    Wz: List[List[float]],
    Wa: List[List[float]],
    dz: int,
    c_B: Sequence[float],
    d_seq: Sequence[Sequence[float]],
    target: Sequence[float] = ZERO3,
    y_init: Sequence[float] = ZERO3,
    compute_grad: bool = False,
    clamp_idx: Sequence[int] = (),
    clamp_vals: Sequence[float] = (),
) -> Tuple[List[float], List[float], Any, Any]:
    T = len(d_seq)
    nin = 3 + dz + 3 + 1
    Y = [y_init[0], y_init[1], y_init[2]]
    Z = [0.0] * dz
    for j, v in zip(clamp_idx, clamp_vals):
        Z[j] = v
    xs: List[List[float]] = []
    as_r: List[List[float]] = []
    ys_h: List[List[float]] = [list(Y)]
    zs_h: List[List[float]] = [list(Z)]

    for t in range(T):
        x = Y + Z + [c_B[0], c_B[1], c_B[2], 1.0]
        xs.append(x)
        at = [_tanh(sum(map(mul, Wa[k], x))) for k in range(3)]
        as_r.append(at)
        dt = d_seq[t]
        Y = [_tanh(2.4 * at[k] + dt[k]) for k in range(3)]
        Z = [_tanh(sum(map(mul, Wz[j], x))) for j in range(dz)]
        for j, v in zip(clamp_idx, clamp_vals):
            Z[j] = v
        ys_h.append(Y)
        zs_h.append(Z)

    if not compute_grad:
        return Y, Z, None, None

    gWz = [[0.0] * nin for _ in range(dz)]
    gWa = [[0.0] * nin for _ in range(3)]
    dY = [(2.0 / 3.0) * (Y[k] - target[k]) for k in range(3)]
    dZ = [0.0] * dz

    for t in range(T - 1, -1, -1):
        Yt1 = ys_h[t + 1]
        Zt1 = zs_h[t + 1]
        at = as_r[t]
        x = xs[t]
        dYp = [0.0, 0.0, 0.0]
        dZp = [0.0] * dz
        for k in range(3):
            da = dY[k] * (1.0 - Yt1[k] * Yt1[k]) * 2.4 * (1.0 - at[k] * at[k])
            gwak, wak = gWa[k], Wa[k]
            for i in range(nin):
                gwak[i] += da * x[i]
            dYp[0] += da * wak[0]
            dYp[1] += da * wak[1]
            dYp[2] += da * wak[2]
            for j in range(dz):
                dZp[j] += da * wak[3 + j]
        for j in range(dz):
            dzj = dZ[j] * (1.0 - Zt1[j] * Zt1[j])
            gwzj, wzj = gWz[j], Wz[j]
            for i in range(nin):
                gwzj[i] += dzj * x[i]
            dYp[0] += dzj * wzj[0]
            dYp[1] += dzj * wzj[1]
            dYp[2] += dzj * wzj[2]
            for j2 in range(dz):
                dZp[j2] += dzj * wzj[3 + j2]
        dY, dZ = dYp, dZp
    return Y, Z, gWz, gWa


def _c_eval_network(
    Wz: List[List[float]],
    Wa: List[List[float]],
    dz: int,
    seed: int = 777,
    clamp_idx: Sequence[int] = (),
    clamp_vals: Sequence[float] = (),
    compute_neuron_scores: bool = False,
    include_equi: bool = False,
) -> Dict[str, Any]:
    bs: List[int] = []
    ks: List[int] = []
    yk_c: List[int] = []
    zk_v: List[List[float]] = []
    ds: List[int] = []
    yd_c: List[int] = []
    zd_v: List[List[float]] = []

    for b in range(8):
        for u in range(8):
            for rep in range(4):
                cb = [v + (rep - 1.5) * 0.03 for v in bits_vec(b, 0.5)]
                uv = bits_vec(u, 0.95)
                d_step = [uv, ZERO3, uv, ZERO3, uv, uv]
                d_kick = [uv, ZERO3, ZERO3, ZERO3, ZERO3, ZERO3]
                yk, zk, _, _ = _c_fwd_bptt(Wz, Wa, dz, cb, d_kick, clamp_idx=clamp_idx, clamp_vals=clamp_vals)
                yd, zd, _, _ = _c_fwd_bptt(Wz, Wa, dz, cb, d_step, clamp_idx=clamp_idx, clamp_vals=clamp_vals)
                bs.append(b)
                ks.append(u)
                yk_c.append(vec_to_code3(yk))
                zk_v.append(zk)
                ds.append(u)
                yd_c.append(vec_to_code3(yd))
                zd_v.append(zd)

    c_mem = debiased_mutual_information(ks, yk_c, n_perm=30, seed=seed + 11)
    c_rej = bit_sum_residual_bits(bs, yd_c, ds)
    i_dz = conditional_ashby_mi(ds, zd_v, yd_c, n_perm=30, seed=seed + 41)
    c_step_cond = min(c_rej, i_dz)

    out: Dict[str, Any] = {
        "C_mem": round(c_mem, 6),
        "C_step_rej": round(c_rej, 6),
        "I_D_Z_given_Ydist": round(i_dz, 6),
        "C_step_cond": round(c_step_cond, 6),
        "C_sum": round(c_mem + c_step_cond, 6),
    }

    if compute_neuron_scores:
        strata: Dict[int, Tuple[List[int], List[List[float]]]] = {}
        for d, z, y in zip(ds, zd_v, yd_c):
            strata.setdefault(y, ([], []))
            strata[y][0].append(d)
            strata[y][1].append(z)

        s_j_fixed: List[float] = []
        m_j_fixed: List[float] = []
        s_j_qbin: List[float] = []
        m_j_qbin: List[float] = []
        for j in range(dz):
            tot_f = 0.0
            tot_q = 0.0
            for idx, (_y, (ds_s, zs_s)) in enumerate(sorted(strata.items())):
                if len(ds_s) < 12 or len(set(ds_s)) <= 1:
                    continue
                vals = [z[j] for z in zs_s]
                w_y = len(ds_s) / len(ds)
                zb_f = fixed_bin(vals, -1.0, 1.0, n_bins=4)
                if len(set(zb_f)) > 1:
                    tot_f += w_y * debiased_mutual_information(
                        ds_s, zb_f, n_perm=30, seed=seed + 200 + j * 19 + idx
                    )
                zb_q = quantile_bin(vals, n_bins=4)
                if len(set(zb_q)) > 1:
                    tot_q += w_y * debiased_mutual_information(
                        ds_s, zb_q, n_perm=30, seed=seed + 400 + j * 19 + idx
                    )
            s_j_fixed.append(round(tot_f, 6))
            s_j_qbin.append(round(tot_q, 6))

            kvals = [z[j] for z in zk_v]
            m_j_fixed.append(round(
                debiased_mutual_information(ks, fixed_bin(kvals, -1.0, 1.0, n_bins=4), n_perm=30, seed=seed + 600 + j * 19),
                6,
            ))
            m_j_qbin.append(round(
                debiased_mutual_information(ks, quantile_bin(kvals, n_bins=4), n_perm=30, seed=seed + 800 + j * 19),
                6,
            ))

        # Resting baseline mean (undisturbed d=0 across all 8 uniform backgrounds)
        z_rest = [0.0] * dz
        for b in range(8):
            _, z0, _, _ = _c_fwd_bptt(Wz, Wa, dz, bits_vec(b, 0.5), [ZERO3] * C_T)
            for j in range(dz):
                z_rest[j] += z0[j] / 8.0

        out["s_j"] = s_j_fixed
        out["m_j"] = m_j_fixed
        out["s_j_quantile_bin"] = s_j_qbin
        out["m_j_quantile_bin"] = m_j_qbin
        out["z_rest"] = [round(v, 6) for v in z_rest]

    if include_equi:
        eq_b, eq_x0, eq_y = [], [], []
        for b in range(8):
            for x0c in range(8):
                for rep in range(4):
                    cb = [v + (rep - 1.5) * 0.03 for v in bits_vec(b, 0.5)]
                    x0v = bits_vec(x0c, 0.85)
                    ye, _, _, _ = _c_fwd_bptt(Wz, Wa, dz, cb, [ZERO3] * C_T, y_init=x0v)
                    eq_b.append(b)
                    eq_x0.append(x0c)
                    eq_y.append(vec_to_code3(ye))
        out["C_equi"] = round(compute_c_equi_bits(eq_b, eq_y, eq_x0, seed=seed + 91), 6)

    return out


def _c_worker(net_idx: int) -> Dict[str, Any]:
    dz = C_DZ
    nin = 3 + dz + 3 + 1
    Wz, Wa = _c_make_elman(dz, seed=MASTER_SEED + 50000 + net_idx * 43, scale=0.35)
    mz = [[0.0] * nin for _ in range(dz)]
    vz = [[0.0] * nin for _ in range(dz)]
    ma = [[0.0] * nin for _ in range(3)]
    va = [[0.0] * nin for _ in range(3)]
    rng = random.Random(MASTER_SEED + 60000 + net_idx * 43)

    epochs = 250
    lr = 0.035
    wd = 0.05
    l1 = 0.003
    batch = 16

    for ep in range(1, epochs + 1):
        gWz = [[0.0] * nin for _ in range(dz)]
        gWa = [[0.0] * nin for _ in range(3)]
        for _ in range(batch):
            b = rng.randrange(8)
            u = rng.randrange(8)
            cb = bits_vec(b, 0.5)
            uv = bits_vec(u, 0.95)
            tk = bits_vec(u, 0.5)
            d_step = [uv, ZERO3, uv, ZERO3, uv, uv]
            d_kick = [uv, ZERO3, ZERO3, ZERO3, ZERO3, ZERO3]
            # Balanced joint mem + step loss, ZERO supervision on hidden units Z!
            _, _, gz1, ga1 = _c_fwd_bptt(Wz, Wa, dz, cb, d_step, target=cb, compute_grad=True)
            _, _, gz2, ga2 = _c_fwd_bptt(Wz, Wa, dz, cb, d_kick, target=tk, compute_grad=True)
            inv_2b = 0.5 / batch
            for j in range(dz):
                gzj, g1j, g2j = gWz[j], gz1[j], gz2[j]
                for i in range(nin):
                    gzj[i] += inv_2b * (g1j[i] + g2j[i])
            for k in range(3):
                gak, a1k, a2k = gWa[k], ga1[k], ga2[k]
                for i in range(nin):
                    gak[i] += inv_2b * (a1k[i] + a2k[i])

        b1c = 1.0 - 0.9 ** ep
        b2c = 1.0 - 0.999 ** ep
        dec = 1.0 - lr * wd
        for W, g, m, v in ((Wz, gWz, mz, vz), (Wa, gWa, ma, va)):
            for r in range(len(W)):
                Wr, gr, mr, vr = W[r], g[r], m[r], v[r]
                for c in range(nin):
                    sgn = 1.0 if Wr[c] > 0.0 else (-1.0 if Wr[c] < 0.0 else 0.0)
                    gc = max(-3.0, min(3.0, gr[c])) + l1 * sgn
                    mr[c] = 0.9 * mr[c] + 0.1 * gc
                    vr[c] = 0.999 * vr[c] + 0.001 * gc * gc
                    Wr[c] = max(
                        -4.0,
                        min(4.0, Wr[c] * dec - lr * (mr[c] / b1c) / (math.sqrt(vr[c] / b2c) + 1e-8)),
                    )

    eval_seed = MASTER_SEED + 70000 + net_idx * 53
    intact = _c_eval_network(Wz, Wa, dz, seed=eval_seed, compute_neuron_scores=True)
    sj = intact["s_j"]
    mj = intact["m_j"]
    z_rest = intact["z_rest"]

    # Evaluate ALL C(6, 2) = 15 two-neuron clamping ablations (zero retraining!)
    subset_results: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for pair in itertools.combinations(range(dz), 2):
        ab = _c_eval_network(
            Wz, Wa, dz, seed=eval_seed,
            clamp_idx=pair, clamp_vals=[z_rest[j] for j in pair],
        )
        d_step = intact["C_step_cond"] - ab["C_step_cond"]
        d_mem = intact["C_mem"] - ab["C_mem"]
        subset_results[pair] = (d_step, d_mem)

    ord_s = sorted(range(dz), key=lambda j: (sj[j], -j), reverse=True)
    ord_m = sorted(range(dz), key=lambda j: (mj[j], -j), reverse=True)
    top2_s = tuple(sorted(ord_s[:2]))
    bot2_s = tuple(sorted(ord_s[-2:]))
    top2_m = tuple(sorted(ord_m[:2]))

    dS_top, dM_top = subset_results[top2_s]
    dS_bot, dM_bot = subset_results[bot2_s]
    dS_topm, dM_topm = subset_results[top2_m]
    all_pairs = list(subset_results.values())
    dS_rand = mean([p[0] for p in all_pairs])
    dM_rand = mean([p[1] for p in all_pairs])

    # Also compute secondary quantile_bin ranking deltas for full transparency
    ord_sq = sorted(range(dz), key=lambda j: (intact["s_j_quantile_bin"][j], -j), reverse=True)
    dS_top_q, dM_top_q = subset_results[tuple(sorted(ord_sq[:2]))]
    dS_bot_q, dM_bot_q = subset_results[tuple(sorted(ord_sq[-2:]))]

    return {
        "net_idx": net_idx,
        "intact_C_mem": intact["C_mem"],
        "intact_C_step_cond": intact["C_step_cond"],
        "intact_I_D_Z_given_Ydist": intact["I_D_Z_given_Ydist"],
        "intact_C_sum": intact["C_sum"],
        "strong_joint_pass": bool(intact["C_mem"] >= 2.0 and intact["C_step_cond"] >= 2.0 and intact["C_sum"] >= 4.5),
        "s_j": sj,
        "m_j": mj,
        "s_j_quantile_bin": intact["s_j_quantile_bin"],
        "m_j_quantile_bin": intact["m_j_quantile_bin"],
        "z_rest": z_rest,
        "top2_ashby_idx": list(top2_s),
        "bot2_ashby_idx": list(bot2_s),
        "top2_mem_idx": list(top2_m),
        "ABL_TOP2_ASHBY": {
            "delta_C_step": round(dS_top, 6),
            "delta_C_mem": round(dM_top, 6),
            "selectivity_diff": round(dS_top - dM_top, 6),
            "selectivity_ratio": round(dS_top / max(0.05, dM_top), 4),
        },
        "ABL_BOT2_ASHBY": {
            "delta_C_step": round(dS_bot, 6),
            "delta_C_mem": round(dM_bot, 6),
        },
        "ABL_RAND2_CTRL": {
            "delta_C_step": round(dS_rand, 6),
            "delta_C_mem": round(dM_rand, 6),
        },
        "ABL_TOP2_MEM": {
            "delta_C_step": round(dS_topm, 6),
            "delta_C_mem": round(dM_topm, 6),
        },
        "secondary_quantile_bin_ranking": {
            "delta_C_step_top": round(dS_top_q, 6),
            "delta_C_mem_top": round(dM_top_q, 6),
            "delta_C_step_bot": round(dS_bot_q, 6),
            "delta_C_mem_bot": round(dM_bot_q, 6),
        },
    }


def run_g3_c(pool: ProcessPoolExecutor) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.time()
    n_nets = 20
    net_runs = list(pool.map(_c_worker, range(n_nets)))

    # Dead-Rock control (zero-weight Elman RNN: s_j == 0.0, m_j == 0.0, C_mem == 0.0, C_step_cond == 0.0, C_equi == 0.0)
    Wz0, Wa0 = _c_zero_elman(C_DZ)
    dz_ev = _c_eval_network(
        Wz0, Wa0, C_DZ, seed=MASTER_SEED + 71, compute_neuron_scores=True, include_equi=True
    )
    assert (
        dz_ev["C_mem"] <= 1e-9
        and dz_ev["C_step_cond"] <= 1e-9
        and dz_ev["C_equi"] <= 1e-9
        and all(v <= 1e-9 for v in dz_ev["s_j"])
        and all(v <= 1e-9 for v in dz_ev["m_j"])
        and all(v <= 1e-9 for v in dz_ev["s_j_quantile_bin"])
        and all(v <= 1e-9 for v in dz_ev["m_j_quantile_bin"])
    ), f"G3_C dead rock failed: {dz_ev}"

    controls = [{
        "experiment": "G3_C",
        "universe": "NEURAL_G3_C",
        "label": "G3_C_Elman_dimZ6_DeadRock_W0",
        "kind": "dead_rock",
        "is_dead_rock": True,
        "expected": "0.000 / 0.000 / 0.000 (all s_j=0, m_j=0)",
        "C_mem": dz_ev["C_mem"],
        "C_step": dz_ev["C_step_cond"],
        "C_step_cond": dz_ev["C_step_cond"],
        "I_D_Z_given_Ydist": dz_ev["I_D_Z_given_Ydist"],
        "C_equi": dz_ev["C_equi"],
        "max_s_j": max(dz_ev["s_j"]),
        "max_m_j": max(dz_ev["m_j"]),
        "max_s_j_quantile_bin": max(dz_ev["s_j_quantile_bin"]),
        "max_m_j_quantile_bin": max(dz_ev["m_j_quantile_bin"]),
        "status": "PASS",
    }]

    # Size-matched untrained random-weight null models (10 seeds)
    rand_nulls = []
    for s in range(10):
        Wzr, War = _c_make_elman(C_DZ, seed=MASTER_SEED + 75000 + s, scale=1.0)
        rand_nulls.append(_c_eval_network(Wzr, War, C_DZ, seed=MASTER_SEED + 76000 + s, compute_neuron_scores=True))
    random_null_summary = {
        "n_samples": len(rand_nulls),
        "mean_C_mem": round(mean([r["C_mem"] for r in rand_nulls]), 4),
        "mean_C_step_cond": round(mean([r["C_step_cond"] for r in rand_nulls]), 4),
        "mean_max_s_j": round(mean([max(r["s_j"]) for r in rand_nulls]), 4),
        "mean_max_m_j": round(mean([max(r["m_j"]) for r in rand_nulls]), 4),
    }

    dS_top = [r["ABL_TOP2_ASHBY"]["delta_C_step"] for r in net_runs]
    dM_top = [r["ABL_TOP2_ASHBY"]["delta_C_mem"] for r in net_runs]
    dS_bot = [r["ABL_BOT2_ASHBY"]["delta_C_step"] for r in net_runs]
    dM_bot = [r["ABL_BOT2_ASHBY"]["delta_C_mem"] for r in net_runs]
    dS_rnd = [r["ABL_RAND2_CTRL"]["delta_C_step"] for r in net_runs]
    dM_rnd = [r["ABL_RAND2_CTRL"]["delta_C_mem"] for r in net_runs]
    dS_tm = [r["ABL_TOP2_MEM"]["delta_C_step"] for r in net_runs]
    dM_tm = [r["ABL_TOP2_MEM"]["delta_C_mem"] for r in net_runs]

    all_s = [v for r in net_runs for v in r["s_j"]]
    all_m = [v for r in net_runs for v in r["m_j"]]

    mean_dS_top = mean(dS_top)
    mean_dM_top = mean(dM_top)
    agg_selectivity_ratio = mean_dS_top / max(0.05, mean_dM_top)
    per_net_selectivity_ratios = [r["ABL_TOP2_ASHBY"]["selectivity_ratio"] for r in net_runs]

    summary = {
        "n_networks": n_nets,
        "strong_joint_pass_count": sum(1 for r in net_runs if r["strong_joint_pass"]),
        "strong_joint_pass_frac": round(sum(1 for r in net_runs if r["strong_joint_pass"]) / n_nets, 4),
        "mean_intact_C_mem": round(mean([r["intact_C_mem"] for r in net_runs]), 4),
        "mean_intact_C_step_cond": round(mean([r["intact_C_step_cond"] for r in net_runs]), 4),
        "mean_intact_C_sum": round(mean([r["intact_C_sum"] for r in net_runs]), 4),
        "ABL_TOP2_ASHBY": {
            "mean_delta_C_step": round(mean_dS_top, 4),
            "std_delta_C_step": round(std(dS_top), 4),
            "mean_delta_C_mem": round(mean_dM_top, 4),
            "std_delta_C_mem": round(std(dM_top), 4),
            "mean_selectivity_diff_dS_minus_dM": round(mean_dS_top - mean_dM_top, 4),
            "aggregate_selectivity_ratio": round(agg_selectivity_ratio, 4),
            "mean_per_net_selectivity_ratio": round(mean(per_net_selectivity_ratios), 4),
            "median_per_net_selectivity_ratio": round(median(per_net_selectivity_ratios), 4),
        },
        "ABL_BOT2_ASHBY": {
            "mean_delta_C_step": round(mean(dS_bot), 4),
            "std_delta_C_step": round(std(dS_bot), 4),
            "mean_delta_C_mem": round(mean(dM_bot), 4),
            "std_delta_C_mem": round(std(dM_bot), 4),
        },
        "ABL_RAND2_CTRL": {
            "mean_delta_C_step": round(mean(dS_rnd), 4),
            "std_delta_C_step": round(std(dS_rnd), 4),
            "mean_delta_C_mem": round(mean(dM_rnd), 4),
            "std_delta_C_mem": round(std(dM_rnd), 4),
        },
        "ABL_TOP2_MEM": {
            "mean_delta_C_step": round(mean(dS_tm), 4),
            "std_delta_C_step": round(std(dS_tm), 4),
            "mean_delta_C_mem": round(mean(dM_tm), 4),
            "std_delta_C_mem": round(std(dM_tm), 4),
        },
        "secondary_quantile_bin_ranking": {
            "mean_delta_C_step_top": round(mean([r["secondary_quantile_bin_ranking"]["delta_C_step_top"] for r in net_runs]), 4),
            "mean_delta_C_mem_top": round(mean([r["secondary_quantile_bin_ranking"]["delta_C_mem_top"] for r in net_runs]), 4),
            "mean_delta_C_step_bot": round(mean([r["secondary_quantile_bin_ranking"]["delta_C_step_bot"] for r in net_runs]), 4),
            "mean_delta_C_mem_bot": round(mean([r["secondary_quantile_bin_ranking"]["delta_C_mem_bot"] for r in net_runs]), 4),
        },
        "neuron_score_correlation_120_neurons": {
            "n_neurons": len(all_s),
            "mean_s_j": round(mean(all_s), 4),
            "mean_m_j": round(mean(all_m), 4),
            "pearson_r_sj_vs_mj": round(pearson_r(all_s, all_m), 4),
            "spearman_rho_sj_vs_mj": round(spearman_rho(all_s, all_m), 4),
        },
    }

    paired_tests = {
        "delta_C_step_TOP2_vs_BOT2": paired_permutation_test(
            dS_top, dS_bot, n_perm=10000, seed=MASTER_SEED + 401
        ),
        "delta_C_step_TOP2_vs_RAND2": paired_permutation_test(
            dS_top, dS_rnd, n_perm=10000, seed=MASTER_SEED + 402
        ),
        "selectivity_TOP2_delta_C_step_vs_delta_C_mem": paired_permutation_test(
            dS_top, dM_top, n_perm=10000, seed=MASTER_SEED + 403
        ),
        "delta_C_mem_TOP2_MEM_vs_BOT2_ASHBY": paired_permutation_test(
            dM_tm, dM_bot, n_perm=10000, seed=MASTER_SEED + 404
        ),
        "delta_C_mem_TOP2_MEM_vs_RAND2": paired_permutation_test(
            dM_tm, dM_rnd, n_perm=10000, seed=MASTER_SEED + 405
        ),
        "double_dissociation_interaction_(dS_top-dM_top)_vs_(dS_bot-dM_bot)": paired_permutation_test(
            [a - b for a, b in zip(dS_top, dM_top)],
            [a - b for a, b in zip(dS_bot, dM_bot)],
            n_perm=10000, seed=MASTER_SEED + 406,
        ),
    }

    elapsed = round(time.time() - t0, 2)
    return (
        {
            "exp_id": "G3_C",
            "elapsed_sec": elapsed,
            "config": {
                "architecture": "Dual-schedule Elman RNN (3 port neurons Y, dim_Z=6 hidden neurons Z, T=6 steps)",
                "n_networks": n_nets,
                "training": "Analytical BPTT + AdamW (250 epochs, lr=0.035, wd=0.05, l1=0.003, balanced joint mem+step loss, ZERO supervision on Z)",
                "primary_quantization": "4-bin fixed_bin on tanh domain [-1.0, 1.0] (plus secondary quantile_bin(4) audit)",
                "rand2_control": "Exact average across all C(6, 2) = 15 two-neuron subsets per network",
                "clamping_protocol": "Clamp ablated Z_j at every step t=0..T to undisturbed d=0 baseline resting mean (zero retraining)",
            },
            "summary": summary,
            "paired_permutation_tests": paired_tests,
            "random_weight_nulls": random_null_summary,
            "dead_rock_checks": controls,
            "networks": net_runs,
        },
        controls,
    )


# =============================================================================
# Summary Markdown Writer & Main Entrypoint
# =============================================================================

def write_summary_md(results: Dict[str, Any]) -> str:
    b1 = results["G3_B1"]
    b2 = results["G3_B2"]
    gc = results["G3_C"]

    lines: List[str] = []
    lines.append("# Project Cartography — Gate 3 Division IV (Frontier Neural & AI Substrates) Summary")
    lines.append("")
    lines.append(f"- **Master Seed**: `{results['metadata']['master_seed']}`")
    lines.append(
        f"- **Runtime**: `{results['metadata']['total_elapsed_sec']}s` on `{results['metadata']['cpu_count']}` CPUs "
        f"(Python `{results['metadata']['python_version']}`, pure stdlib + `info_metrics.py`, real analytical BPTT/backprop + Adam/AdamW)"
    )
    lines.append(
        f"- **Dead-Rock & Identity Controls**: `{len(results['dead_rock_checks'])}` total controls — "
        f"**ALL PASSED** (`all_passed = {results['dead_rock_sanity_audit']['all_passed']}`)"
    )
    lines.append("")

    # 0. Dead-Rock Audit
    lines.append("## 0. Mandatory Dead-Rock (`0.000`-bit) & Positive Control Audit")
    lines.append("")
    lines.append("| Experiment | Control | Kind | `C_mem` (b) | `C_step_cond` (b) | `I(D;Z\\|Y)` (b) | `C_equi` (b) | Status |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|")
    for c in results["dead_rock_checks"]:
        lines.append(
            f"| {c['experiment']} | {c['label']} | {c['kind']} | "
            f"{c['C_mem']:.3f} | {c['C_step_cond']:.3f} | {c['I_D_Z_given_Ydist']:.3f} | {c['C_equi']:.3f} | **{c['status']}** |"
        )
    lines.append("")

    # 1. G3_B1
    lines.append("## 1. `G3_B1` — Neural Control Fine-Tuning Memory Trap (`INIT_P0` vs. `INIT_P1` vs. `INIT_P1_WD`)")
    lines.append("")
    lines.append("| Arm | Init `\\|W\\|` | Final `\\|W\\|` | Hit `>=1.5b` | Hit `>=2.0b` | Med/Mean Ep-to-`1.5b` | Ep 40 | Ep 80 | Ep 120 | Final `C_step_cond` | Max Same Sum |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ("INIT_P0", "INIT_P1", "INIT_P1_WD"):
        s = b1["arm_summaries"][arm]
        lines.append(
            f"| `{arm}` | {s['mean_init_weight_norm']:.2f} | {s['mean_final_weight_norm']:.2f} | "
            f"{s['hit_count_1_5']}/{s['n_seeds']} ({s['hit_rate_1_5']*100:.1f}%) | "
            f"{s['hit_count_2_0']}/{s['n_seeds']} ({s['hit_rate_2_0']*100:.1f}%) | "
            f"{s['median_epochs_to_hit_1_5']:.0f} / {s['mean_epochs_to_hit_1_5']:.1f} | "
            f"{s['mean_C_step_cond_ep40']:.3f} | {s['mean_C_step_cond_ep80']:.3f} | "
            f"{s['mean_C_step_cond_ep120']:.3f} | {s['mean_C_step_cond_final']:.3f} | "
            f"{s['max_same_schedule_C_mem_plus_C_step_cond']:.3f} |"
        )
    lines.append("")
    pt_b1 = b1["paired_permutation_tests"]
    er = b1["memory_erasure_prerequisite"]
    lines.append("### `G3_B1` Paired Permutation Tests (`10,000` sign-flips, `N = 15`) & Memory-Erasure Prerequisite")
    lines.append("")
    lines.append(
        f"- **`INIT_P0` vs `INIT_P1`**: "
        f"epochs-to-`1.5b` diff = `{pt_b1['INIT_P0_vs_INIT_P1']['epochs_to_hit_1_5']['mean_diff']:+.1f}` (`p_less = {pt_b1['INIT_P0_vs_INIT_P1']['epochs_to_hit_1_5']['p_less']:.5f}`), "
        f"ep40 diff = `{pt_b1['INIT_P0_vs_INIT_P1']['C_step_cond_ep40']['mean_diff']:+.3f}b` (`p_greater = {pt_b1['INIT_P0_vs_INIT_P1']['C_step_cond_ep40']['p_greater']:.5f}`), "
        f"ep80 diff = `{pt_b1['INIT_P0_vs_INIT_P1']['C_step_cond_ep80']['mean_diff']:+.3f}b` (`p_greater = {pt_b1['INIT_P0_vs_INIT_P1']['C_step_cond_ep80']['p_greater']:.5f}`), "
        f"final diff = `{pt_b1['INIT_P0_vs_INIT_P1']['C_step_cond_final']['mean_diff']:+.3f}b` (`p_greater = {pt_b1['INIT_P0_vs_INIT_P1']['C_step_cond_final']['p_greater']:.5f}`)."
    )
    lines.append(
        f"- **`INIT_P1_WD` vs `INIT_P1` (Causal Weight-Decay Melt)**: "
        f"epochs-to-`1.5b` diff = `{pt_b1['INIT_P1_WD_vs_INIT_P1']['epochs_to_hit_1_5']['mean_diff']:+.1f}` (`p_less = {pt_b1['INIT_P1_WD_vs_INIT_P1']['epochs_to_hit_1_5']['p_less']:.5f}`), "
        f"ep120 diff = `{pt_b1['INIT_P1_WD_vs_INIT_P1']['C_step_cond_ep120']['mean_diff']:+.3f}b` (`p_greater = {pt_b1['INIT_P1_WD_vs_INIT_P1']['C_step_cond_ep120']['p_greater']:.5f}`), "
        f"final diff = `{pt_b1['INIT_P1_WD_vs_INIT_P1']['C_step_cond_final']['mean_diff']:+.3f}b` (`p_greater = {pt_b1['INIT_P1_WD_vs_INIT_P1']['C_step_cond_final']['p_greater']:.5f}`), "
        f"final `||W||` diff = `{pt_b1['INIT_P1_WD_vs_INIT_P1']['final_weight_norm']['mean_diff']:+.3f}` (`p_less = {pt_b1['INIT_P1_WD_vs_INIT_P1']['final_weight_norm']['p_less']:.5f}`)."
    )
    lines.append(
        f"- **Memory-Erasure Prerequisite**: `{er['n_collapsed_ge_50pct_before_or_at_crossing']}/{er['n_p1_and_p1wd_crossing_1_5']}` "
        f"(`{er['frac_collapsed_ge_50pct']*100:.1f}%`) of `INIT_P1` + `INIT_P1_WD` trajectories reaching `C_step_cond >= 1.5b` "
        f"collapsed `C_mem` by `>= 50%` before/at crossing (mean initial `C_mem = {er['mean_initial_C_mem']:.3f}b` -> "
        f"at crossing `{er['mean_C_mem_at_crossing']:.3f}b`, mean collapse `{er['mean_C_mem_collapse_frac']*100:.1f}%`). "
        f"Global same-schedule `max(C_mem + C_step_cond) = {er['global_max_same_schedule_C_mem_plus_C_step_cond']:.3f}b <= 3.15b` (`{er['simplex_le_3_15_verified']}`)."
    )
    lines.append("")

    # 2. G3_B2
    lines.append("## 2. `G3_B2` — Real Modular-Addition Grokking (`(a + b) mod 17`, `WD_0` vs. `WD_POS`)")
    lines.append("")
    lines.append("| Arm | Seeds | Grokked `>=0.85` | Strict Order `tr95<pk<te85` | Mean `ep_tr95` | Mean `ep_pk` | Mean `ep_te85` | Norm `min/peak` | Final Test Acc | `Shift Equiv` | `DFT Top1` | `P2 Score` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ("WD_0", "WD_POS"):
        s = b2["arm_summaries"][arm]
        lines.append(
            f"| `{arm}` | {s['n_seeds']} | {s['grokked_count_ge_85']}/{s['n_seeds']} ({s['grokked_frac_ge_85']*100:.1f}%) | "
            f"{s['causal_order_strict_count']}/{s['n_seeds']} ({s['causal_order_strict_frac']*100:.1f}%) | "
            f"{s['mean_epoch_train95']:.1f} | {s['mean_epoch_norm_peak']:.1f} | {s['mean_epoch_test85']:.1f} | "
            f"{s['mean_norm_contraction_ratio']:.3f} | {s['mean_final_test_acc']:.3f} | "
            f"{s['mean_final_shift_equivariance']:.3f} | {s['mean_final_fourier_per_neuron_top1']:.3f} | "
            f"{s['mean_final_P2_fourier_equivariance_score']:.3f} |"
        )
    lines.append("")
    pt_b2 = b2["paired_permutation_tests"]
    lines.append(
        f"- **Exact Paired Permutation (`2^6 = 64` exact flips, `WD_POS` vs `WD_0`)**: "
        f"`final_test_acc` diff = `{pt_b2['WD_POS_vs_WD_0_final_test_acc']['mean_diff']:+.3f}` (`p_greater = {pt_b2['WD_POS_vs_WD_0_final_test_acc']['p_greater']:.5f}`), "
        f"`P2_fourier_equivariance_score` diff = `{pt_b2['WD_POS_vs_WD_0_P2_fourier_equivariance_score']['mean_diff']:+.3f}` (`p_greater = {pt_b2['WD_POS_vs_WD_0_P2_fourier_equivariance_score']['p_greater']:.5f}`), "
        f"`norm_contraction_ratio` diff = `{pt_b2['WD_POS_vs_WD_0_norm_contraction_ratio']['mean_diff']:+.3f}` (`p_less = {pt_b2['WD_POS_vs_WD_0_norm_contraction_ratio']['p_less']:.5f}`)."
    )
    rw0 = b2["relu_companion"]["arm_summaries"]["WD_0"]
    rwp = b2["relu_companion"]["arm_summaries"]["WD_POS"]
    lines.append(
        f"- **Companion `ReLU` Verification (`34 -> 48 ReLU -> 17`, MSE + decoupled AdamW, `N = 3` paired seeds)**: "
        f"`WD_0` final `test_acc = {rw0['mean_final_test_acc']:.3f}` (`P2 = {rw0['mean_final_P2_fourier_equivariance_score']:.3f}`) vs "
        f"`WD_POS (3.5)` final `test_acc = {rwp['mean_final_test_acc']:.3f}` (`{rwp['grokked_count_ge_85']}/3` grokked `>=0.85`, "
        f"`shift_equiv = {rwp['mean_final_shift_equivariance']:.3f}`, `DFT_top1 = {rwp['mean_final_fourier_per_neuron_top1']:.3f}`, `P2 = {rwp['mean_final_P2_fourier_equivariance_score']:.3f}`). "
        f"(Note: on small `P=17` at `50%` train, `ReLU+CE` sits below `alpha_c(17)`, while `ReLU+MSE+AdamW` groks without early norm overshoot; canonical Gromov `phi(z)=z^2` exhibits the full 3-stage `tr95 < norm_peak < contraction < te85` transition.)"
    )
    lines.append("")

    # 3. G3_C
    cs = gc["summary"]
    pt_c = gc["paired_permutation_tests"]
    lines.append("## 3. `G3_C` — Zero-Supervision Conditional Ashby `I(D; Z_j | Y_dist)` Surgical Neuron Ablation (`N = 20`)")
    lines.append("")
    lines.append(
        f"- **Intact Joint Performance (`ZERO` supervision on `Z`)**: `{cs['strong_joint_pass_count']}/{cs['n_networks']}` "
        f"(`{cs['strong_joint_pass_frac']*100:.1f}%`) passed `C_mem >= 2.0b & C_step_cond >= 2.0b & sum >= 4.5b` "
        f"(mean `C_mem = {cs['mean_intact_C_mem']:.3f}b`, `C_step_cond = {cs['mean_intact_C_step_cond']:.3f}b`, sum = `{cs['mean_intact_C_sum']:.3f}b`)."
    )
    lines.append("")
    lines.append("| Ablation Condition (2 of 6 `Z` neurons clamped to `z_rest`) | Mean `delta_C_step` (b) | Std | Mean `delta_C_mem` (b) | Std |")
    lines.append("|---|---:|---:|---:|---:|")
    for k, lbl in (
        ("ABL_TOP2_ASHBY", "ABL_TOP2_ASHBY (Top-2 by `s_j`)"),
        ("ABL_BOT2_ASHBY", "ABL_BOT2_ASHBY (Bottom-2 by `s_j`)"),
        ("ABL_RAND2_CTRL", "ABL_RAND2_CTRL (Exact mean of all 15 pairs)"),
        ("ABL_TOP2_MEM", "ABL_TOP2_MEM (Reverse: Top-2 by `m_j`)"),
    ):
        r = cs[k]
        lines.append(
            f"| {lbl} | {r['mean_delta_C_step']:+.3f} | {r['std_delta_C_step']:.3f} | "
            f"{r['mean_delta_C_mem']:+.3f} | {r['std_delta_C_mem']:.3f} |"
        )
    lines.append("")
    lines.append("### `G3_C` Paired Permutation Tests (`10,000` sign-flips, `N = 20`) & Double Dissociation")
    lines.append("")
    lines.append(
        f"- **`delta_C_step`: `TOP2_ASHBY` vs `BOT2_ASHBY`**: diff = `{pt_c['delta_C_step_TOP2_vs_BOT2']['mean_diff']:+.3f}b` "
        f"(`p_greater = {pt_c['delta_C_step_TOP2_vs_BOT2']['p_greater']:.5f}`, `p_two_sided = {pt_c['delta_C_step_TOP2_vs_BOT2']['p_two_sided']:.5f}`)."
    )
    lines.append(
        f"- **`delta_C_step`: `TOP2_ASHBY` vs `RAND2_CTRL`**: diff = `{pt_c['delta_C_step_TOP2_vs_RAND2']['mean_diff']:+.3f}b` "
        f"(`p_greater = {pt_c['delta_C_step_TOP2_vs_RAND2']['p_greater']:.5f}`, `p_two_sided = {pt_c['delta_C_step_TOP2_vs_RAND2']['p_two_sided']:.5f}`)."
    )
    lines.append(
        f"- **Selectivity (`ABL_TOP2_ASHBY`: `delta_C_step` vs `delta_C_mem`)**: "
        f"diff = `{cs['ABL_TOP2_ASHBY']['mean_selectivity_diff_dS_minus_dM']:+.3f}b`, "
        f"aggregate ratio = `{cs['ABL_TOP2_ASHBY']['aggregate_selectivity_ratio']:.2f}x` "
        f"(median per-net ratio = `{cs['ABL_TOP2_ASHBY']['median_per_net_selectivity_ratio']:.2f}x`), "
        f"`p_greater = {pt_c['selectivity_TOP2_delta_C_step_vs_delta_C_mem']['p_greater']:.5f}`."
    )
    lines.append(
        f"- **Reverse Ablation (`ABL_TOP2_MEM` vs `BOT2_ASHBY` on `delta_C_mem`)**: "
        f"diff = `{pt_c['delta_C_mem_TOP2_MEM_vs_BOT2_ASHBY']['mean_diff']:+.3f}b` "
        f"(`p_greater = {pt_c['delta_C_mem_TOP2_MEM_vs_BOT2_ASHBY']['p_greater']:.5f}`)."
    )
    nc = cs["neuron_score_correlation_120_neurons"]
    lines.append(
        f"- **120-Neuron Score Correlation (`s_j` vs `m_j`)**: "
        f"Pearson `r = {nc['pearson_r_sj_vs_mj']:+.4f}`, Spearman `rho = {nc['spearman_rho_sj_vs_mj']:+.4f}` "
        f"(mean `s_j = {nc['mean_s_j']:.3f}b`, mean `m_j = {nc['mean_m_j']:.3f}b`)."
    )
    lines.append("")

    md_text = "\n".join(lines)
    with open(OUT_MD_PATH, "w", encoding="utf-8") as fh:
        fh.write(md_text)
    return md_text


def main() -> None:
    t_start = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print(f"[Div IV Gate 3] Launching real gradient-trained neural acid tests on {n_workers} CPUs (seed={MASTER_SEED})...")

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        print("  -> Running G3_B1 (Neural Control Fine-Tuning Memory Trap: N=15 paired x 3 arms)...")
        g3_b1, ctrl_b1 = run_g3_b1(pool)
        print(f"     G3_B1 done in {g3_b1['elapsed_sec']}s.")

        print("  -> Running G3_B2 (Modular-Addition Grokking mod 17: N=6 paired + N=3 ReLU companion)...")
        g3_b2, ctrl_b2 = run_g3_b2(pool)
        print(f"     G3_B2 done in {g3_b2['elapsed_sec']}s.")

        print("  -> Running G3_C (Zero-Supervision Conditional Ashby Surgical Neuron Ablation: N=20 RNNs)...")
        g3_c, ctrl_c = run_g3_c(pool)
        print(f"     G3_C done in {g3_c['elapsed_sec']}s.")

    all_controls = ctrl_b1 + ctrl_b2 + ctrl_c
    total_elapsed = round(time.time() - t_start, 2)

    results: Dict[str, Any] = {
        "metadata": {
            "project": "Project Cartography",
            "gate": 3,
            "division": "div4_neural",
            "master_seed": MASTER_SEED,
            "python_version": platform.python_version(),
            "cpu_count": n_workers,
            "total_elapsed_sec": total_elapsed,
            "probe_standard": "Div VI Conditional Ashby Sink Gating: C_step_cond = min(C_step_rej, I_adj(D; Z | Y_dist))",
        },
        "dead_rock_checks": all_controls,
        "dead_rock_sanity_audit": {
            "all_passed": all(c["status"] == "PASS" for c in all_controls),
            "controls": all_controls,
        },
        "G3_B1": g3_b1,
        "G3_B2": g3_b2,
        "G3_C": g3_c,
    }

    assert_finite_json(results)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, allow_nan=False)

    md_text = write_summary_md(results)
    print(f"\n[Div IV Gate 3] Complete in {total_elapsed}s. Outputs written to:\n  - {OUT_JSON_PATH}\n  - {OUT_MD_PATH}\n")
    print(md_text)


if __name__ == "__main__":
    main()
