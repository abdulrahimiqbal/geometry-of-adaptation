#!/usr/bin/env python3
"""
Project Cartography — Division I (Formal Ocean Cartography)
Gate 1: Exhaustive & Systematic Enumeration of 3 Alien Raw Formal Universes
  1. ECA: Exhaustive 256 1D Elementary Cellular Automata (L=32, T=64), 2,048 1-edit edges
  2. KBN: 256 Kauffman Boolean Networks (N=8, K_in=2, T=64), 2,048 1-bit truth-table edges
          + secondary 512 1-wire edit edges across 64 base networks
  3. TM:  256 3-state 2-symbol Deterministic Turing Machines (periodic L=32, T=128),
          2,048 1-field transition edges

Tests Target 1 (Universal 1-Edit Behavioral Adjacency), Target 2 (Behavioral Entanglement
& Exclusion Voids), and Target 3 (Logical Depth vs. Agency Critical Law) with exact
size-matched null models, 4 genuinely distinct depth/complexity/sensitivity estimators,
and strict Dead-Rock 0.000-bit sanity assertions.

Zero external dependencies (Python 3 stdlib + repo info_metrics.py). Deterministic seeds.
"""

from __future__ import annotations

import itertools
import json
import math
import operator
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

# Ensure workspace root is importable
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from info_metrics import (
    compressed_bits,
    debiased_mutual_information,
    fixed_bin,
    residual_information_bits,
    shannon_entropy,
)

# ---------------------------------------------------------------------------
# Constants & Shared Deterministic Test Suites
# ---------------------------------------------------------------------------

PHASES = [
    "P0_TRIVIAL",
    "P1_FIXED_MEM",
    "P2_PERIODIC",
    "P3_COMPLEX",
    "P4_CHAOTIC",
]
PHASE_TO_IDX = {p: i for i, p in enumerate(PHASES)}

MASK32 = (1 << 32) - 1
MASK8 = (1 << 8) - 1

MASTER_SEED = 20261202
N_NULL_PERM = 10_000


def _build_shared_suites() -> Dict[str, Any]:
    """Generate fixed, deterministic initial conditions, backgrounds, and obstacle specs."""
    rng = random.Random(MASTER_SEED)
    ics32 = [rng.randrange(1 << 32) for _ in range(16)]
    ics8 = [rng.randrange(1 << 8) for _ in range(16)]
    bgs32 = [rng.randrange(1 << 32) for _ in range(6)]
    bgs8 = [rng.randrange(1 << 8) for _ in range(6)]

    # Obstacles on 32-cell ring: disjoint from P_src=[0,1,2] and Y_dst=[16,17,18]
    # 3 clockwise arc defects + 3 counter-clockwise arc defects
    obs32_raw = [
        ((7, 8, 9), 0),
        ((8, 9, 10), 1),
        ((11, 12, 13), 0),
        ((22, 23, 24), 0),
        ((23, 24, 25), 1),
        ((26, 27, 28), 1),
    ]
    obs32 = []
    for cells, val in obs32_raw:
        m = sum(1 << c for c in cells)
        v = m if val else 0
        obs32.append((m, v))

    # Obstacles on 8-node KBN: disjoint from P_src=[0,1,2] and Y_dst=[5,6,7] -> nodes {3, 4}
    obs8_raw = [(3, 0), (3, 1), (4, 0), (4, 1), (3, 0), (4, 1)]
    obs8 = [(1 << node, (1 << node) if val else 0) for node, val in obs8_raw]

    # Exact size-matched 8,192-bit compression reference baselines (identical across all 3 universes)
    cb_const = compressed_bits("0" * 8192)
    rand_str = "".join("1" if rng.randrange(2) else "0" for _ in range(8192))
    cb_rand = compressed_bits(rand_str)

    return {
        "ics32": ics32,
        "ics8": ics8,
        "bgs32": bgs32,
        "bgs8": bgs8,
        "obs32": obs32,
        "obs8": obs8,
        "cb_const": cb_const,
        "cb_rand": cb_rand,
    }


SUITE = _build_shared_suites()


# ---------------------------------------------------------------------------
# Objective 5-Phase Classifier (Identical Rules Across All 3 Formalisms)
# ---------------------------------------------------------------------------

def classify_phase(h_ic: float, activity: float, d2_derrida: float, d4_lz_ratio: float) -> str:
    """
    Deterministic 5-phase dynamical classifier applied identically to ECA, KBN, and TM:
      - P0_TRIVIAL:   H_ic < 0.05 and activity < 0.01
      - P1_FIXED_MEM: H_ic >= 0.05 and activity < 0.01
      - P2_PERIODIC:  activity >= 0.01 and D2_derrida < 0.35 and D4_lz_ratio < 0.55
      - P4_CHAOTIC:   activity >= 0.01 and (D2_derrida >= 0.55 or D4_lz_ratio >= 0.72)
      - P3_COMPLEX:   remaining active rules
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


# ---------------------------------------------------------------------------
# Universe 1: ECA (1D Elementary Cellular Automata, L=32, T=64)
# ---------------------------------------------------------------------------

def _eca_symmetry_canonical(rule: int) -> int:
    """Minimum rule number under left-right reflection and 0-1 complement (88 equivalence classes)."""
    def reflect(r: int) -> int:
        out = 0
        for p in range(8):
            rp = ((p & 1) << 2) | (p & 2) | ((p >> 2) & 1)
            if (r >> p) & 1:
                out |= (1 << rp)
        return out

    def complement(r: int) -> int:
        out = 0
        for p in range(8):
            bit = 1 - ((r >> (7 - p)) & 1)
            if bit:
                out |= (1 << p)
        return out

    r_ref = reflect(rule)
    r_comp = complement(rule)
    r_both = complement(r_ref)
    return min(rule, r_ref, r_comp, r_both)


def _eca_step_compiled(s: int, active_terms: Tuple[int, ...]) -> int:
    left = ((s << 1) & MASK32) | (s >> 31)
    right = (s >> 1) | ((s & 1) << 31)
    nl = (~left) & MASK32
    nc = (~s) & MASK32
    nr = (~right) & MASK32
    out = 0
    for p in active_terms:
        out |= (left if (p & 4) else nl) & (s if (p & 2) else nc) & (right if (p & 1) else nr)
    return out


def eval_eca_rule(rule: int) -> Dict[str, Any]:
    T = 64
    t_mid = 32
    read_ts = (T - 6, T - 3, T)  # (58, 61, 64)
    active_terms = tuple(p for p in range(8) if (rule >> p) & 1)

    ics = SUITE["ics32"]
    bgs = SUITE["bgs32"]
    obs = SUITE["obs32"]
    cb_const = SUITE["cb_const"]
    cb_rand = SUITE["cb_rand"]

    # --- 1. Unbiased 16-IC trajectory suite (dynamics + 4 depth estimators) ---
    end_states: List[int] = []
    transients: List[float] = []
    d2_vals: List[float] = []
    act_sum = 0.0
    rows_lz: List[str] = []
    d3_x: List[int] = []
    d3_y: List[int] = []
    d3_times = (16, 28, 40, 52)
    d3_lag = 8

    for i, s0 in enumerate(ics):
        s = s0
        sp = s0 ^ (1 << (i % 32))
        seen = {s: 0}
        trans_found = None
        y_hist = [s & 7]
        for t in range(1, T + 1):
            if i < 4:
                rows_lz.append(f"{s:032b}")
            s_next = _eca_step_compiled(s, active_terms)
            if t > 48:
                act_sum += (s_next ^ s).bit_count() / 32.0
            s = s_next
            y_hist.append(s & 7)
            if trans_found is None:
                if s in seen:
                    trans_found = seen[s]
                else:
                    seen[s] = t
            if t <= t_mid:
                sp = _eca_step_compiled(sp, active_terms)
                if t == t_mid:
                    d2_vals.append(min(1.0, (s ^ sp).bit_count() / 16.0))
        end_states.append(s)
        transients.append(1.0 if trans_found is None else min(1.0, trans_found / T))
        for ts in d3_times:
            d3_x.append(y_hist[ts])
            d3_y.append(y_hist[ts + d3_lag])

    h_ic = shannon_entropy(end_states)
    activity = act_sum / (16 * 16)
    d1_transient = sum(transients) / len(transients)
    d2_derrida = sum(d2_vals) / len(d2_vals)
    d3_excess_mi = debiased_mutual_information(d3_x, d3_y, n_perm=30, seed=1000 + rule) / 3.0
    cb_st = compressed_bits("".join(rows_lz))
    d4_lz_ratio = max(0.0, min(1.0, (cb_st - cb_const) / (cb_rand - cb_const)))
    phase = classify_phase(h_ic, activity, d2_derrida, d4_lz_ratio)

    # --- 2. C_mem: Transient-kick memory on Y=[0,1,2] (min over late window to exclude ring echoes) ---
    k_lbls: List[int] = []
    y_mem = {t: [] for t in read_ts}
    for k in range(8):
        for bg in bgs:
            k_lbls.append(k)
            s = (bg & ~7) | k
            for t in range(1, T + 1):
                s = _eca_step_compiled(s, active_terms)
                if t in y_mem:
                    y_mem[t].append(s & 7)
    c_mem = min(
        debiased_mutual_information(k_lbls, y_mem[t], n_perm=30, seed=2000 + rule * 7 + idx)
        for idx, t in enumerate(read_ts)
    )

    # --- 3. C_step: Sustained disturbance erasure on Y=[0,1,2] with strict Ashby active gating ---
    base_s = {t: [] for t in read_ts}
    for bg in bgs:
        s = bg
        for t in range(1, T + 1):
            s = _eca_step_compiled(s, active_terms)
            if t in base_s:
                base_s[t].append(s)

    d_lbls: List[int] = []
    y_dist = {t: [] for t in read_ts}
    y_base = {t: [] for t in read_ts}
    za = {t: [] for t in read_ts}
    zb = {t: [] for t in read_ts}
    dza = {t: [] for t in read_ts}
    dzb = {t: [] for t in read_ts}
    for d in range(8):
        for bi, bg in enumerate(bgs):
            d_lbls.append(d)
            s = (bg & ~7) | d
            for t in range(1, T + 1):
                s = _eca_step_compiled(s, active_terms)
                if t in (16, 32):
                    s = (s & ~7) | d
                if t in y_dist:
                    sb = base_s[t][bi]
                    y_dist[t].append(s & 7)
                    y_base[t].append(sb & 7)
                    za[t].append((s >> 3) & 7)
                    zb[t].append((s >> 29) & 7)
                    dza[t].append(((s ^ sb) >> 3) & 7)
                    dzb[t].append(((s ^ sb) >> 29) & 7)

    c_step_vals = []
    rej_vals = []
    idz_vals = []
    for idx, t in enumerate(read_ts):
        err_d = [float((yd ^ yb).bit_count()) for yd, yb in zip(y_dist[t], y_base[t])]
        err_o = [float((d ^ yb).bit_count()) for d, yb in zip(d_lbls, y_base[t])]
        rej = residual_information_bits([0.0] * 48, err_d, err_o, n_bins=8)
        idz = max(
            debiased_mutual_information(d_lbls, za[t], n_perm=30, seed=3000 + rule * 13 + idx * 4 + 0),
            debiased_mutual_information(d_lbls, zb[t], n_perm=30, seed=3000 + rule * 13 + idx * 4 + 1),
            debiased_mutual_information(d_lbls, dza[t], n_perm=30, seed=3000 + rule * 13 + idx * 4 + 2),
            debiased_mutual_information(d_lbls, dzb[t], n_perm=30, seed=3000 + rule * 13 + idx * 4 + 3),
        )
        rej_vals.append(rej)
        idz_vals.append(idz)
        c_step_vals.append(min(rej, idz))
    c_step = sum(c_step_vals) / len(c_step_vals)

    # --- 4. C_equi: Obstacle-detour / lesion signal relay P_src=[0,1,2] -> Y_dst=[16,17,18] ---
    s_lbls: List[int] = []
    y_dst = {t: [] for t in read_ts}
    for cue in range(8):
        for oi, bg in enumerate(bgs):
            m, v = obs[oi]
            s_lbls.append(cue)
            s = ((bg & ~7) | cue)
            s = (s & ~m) | v
            for t in range(1, T + 1):
                s = _eca_step_compiled(s, active_terms)
                if t % 4 == 0:
                    s = (s & ~7) | cue
                s = (s & ~m) | v
                if t in y_dst:
                    y_dst[t].append((s >> 16) & 7)
    c_equi = sum(
        debiased_mutual_information(s_lbls, y_dst[t], n_perm=30, seed=4000 + rule * 7 + idx)
        for idx, t in enumerate(read_ts)
    ) / len(read_ts)

    return {
        "id": rule,
        "k_raw": 8.0,
        "k_eff_lz": compressed_bits(f"{rule:08b}" * 8),
        "sym_canonical": _eca_symmetry_canonical(rule),
        "h_ic": h_ic,
        "activity": activity,
        "D1_transient": d1_transient,
        "D2_derrida": d2_derrida,
        "D3_excess_mi": d3_excess_mi,
        "D4_lz_ratio": d4_lz_ratio,
        "phase": phase,
        "C_mem": c_mem,
        "C_step": c_step,
        "C_step_rej": sum(rej_vals) / len(rej_vals),
        "C_step_idz": sum(idz_vals) / len(idz_vals),
        "C_equi": c_equi,
        "C_agency": c_step + c_equi,
        "C_total": c_mem + c_step + c_equi,
    }


# ---------------------------------------------------------------------------
# Universe 2: KBN (Kauffman Boolean Networks, N=8, K_in=2, T=64)
# ---------------------------------------------------------------------------

def _kbn_build_lut(wiring: Tuple[Tuple[int, int], ...], tts: Tuple[int, ...]) -> Tuple[int, ...]:
    """Exact 256-state transition lookup table for an N=8 K=2 Boolean network."""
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


def eval_kbn_net(args: Tuple[int, Tuple[Tuple[int, int], ...], Tuple[int, ...]]) -> Dict[str, Any]:
    net_id, wiring, tts = args
    T = 64
    t_mid = 32
    read_ts = (T - 6, T - 3, T)  # (58, 61, 64)
    lut = _kbn_build_lut(wiring, tts)

    ics = SUITE["ics8"]
    bgs = SUITE["bgs8"]
    obs = SUITE["obs8"]
    cb_const = SUITE["cb_const"]
    cb_rand = SUITE["cb_rand"]

    # --- 1. Unbiased 16-IC trajectory suite ---
    end_states: List[int] = []
    transients: List[float] = []
    d2_vals: List[float] = []
    act_sum = 0.0
    rows_lz: List[str] = []
    d3_x: List[int] = []
    d3_y: List[int] = []
    d3_times = (16, 28, 40, 52)
    d3_lag = 8

    for i, s0 in enumerate(ics):
        s = s0
        sp = s0 ^ (1 << (i % 8))
        seen = {s: 0}
        trans_found = None
        y_hist = [s & 7]
        for t in range(1, T + 1):
            rows_lz.append(f"{s:08b}")
            s_next = lut[s]
            if t > 48:
                act_sum += (s_next ^ s).bit_count() / 8.0
            s = s_next
            y_hist.append(s & 7)
            if trans_found is None:
                if s in seen:
                    trans_found = seen[s]
                else:
                    seen[s] = t
            if t <= t_mid:
                sp = lut[sp]
                if t == t_mid:
                    d2_vals.append(min(1.0, (s ^ sp).bit_count() / 4.0))
        end_states.append(s)
        transients.append(1.0 if trans_found is None else min(1.0, trans_found / T))
        for ts in d3_times:
            d3_x.append(y_hist[ts])
            d3_y.append(y_hist[ts + d3_lag])

    h_ic = shannon_entropy(end_states)
    activity = act_sum / (16 * 16)
    d1_transient = sum(transients) / len(transients)
    d2_derrida = sum(d2_vals) / len(d2_vals)
    d3_excess_mi = debiased_mutual_information(d3_x, d3_y, n_perm=30, seed=10000 + net_id) / 3.0
    cb_st = compressed_bits("".join(rows_lz))
    d4_lz_ratio = max(0.0, min(1.0, (cb_st - cb_const) / (cb_rand - cb_const)))
    phase = classify_phase(h_ic, activity, d2_derrida, d4_lz_ratio)

    # --- 2. C_mem ---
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
    c_mem = min(
        debiased_mutual_information(k_lbls, y_mem[t], n_perm=30, seed=20000 + net_id * 7 + idx)
        for idx, t in enumerate(read_ts)
    )

    # --- 3. C_step ---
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
    dza = {t: [] for t in read_ts}
    dzb = {t: [] for t in read_ts}
    for d in range(8):
        for bi, bg in enumerate(bgs):
            d_lbls.append(d)
            s = (bg & ~7) | d
            for t in range(1, T + 1):
                s = lut[s]
                if t in (16, 32):
                    s = (s & ~7) | d
                if t in y_dist:
                    sb = base_s[t][bi]
                    y_dist[t].append(s & 7)
                    y_base[t].append(sb & 7)
                    za[t].append((s >> 3) & 7)
                    zb[t].append((s >> 5) & 7)
                    dza[t].append(((s ^ sb) >> 3) & 7)
                    dzb[t].append(((s ^ sb) >> 5) & 7)

    c_step_vals = []
    rej_vals = []
    idz_vals = []
    for idx, t in enumerate(read_ts):
        err_d = [float((yd ^ yb).bit_count()) for yd, yb in zip(y_dist[t], y_base[t])]
        err_o = [float((d ^ yb).bit_count()) for d, yb in zip(d_lbls, y_base[t])]
        rej = residual_information_bits([0.0] * 48, err_d, err_o, n_bins=8)
        idz = max(
            debiased_mutual_information(d_lbls, za[t], n_perm=30, seed=30000 + net_id * 13 + idx * 4 + 0),
            debiased_mutual_information(d_lbls, zb[t], n_perm=30, seed=30000 + net_id * 13 + idx * 4 + 1),
            debiased_mutual_information(d_lbls, dza[t], n_perm=30, seed=30000 + net_id * 13 + idx * 4 + 2),
            debiased_mutual_information(d_lbls, dzb[t], n_perm=30, seed=30000 + net_id * 13 + idx * 4 + 3),
        )
        rej_vals.append(rej)
        idz_vals.append(idz)
        c_step_vals.append(min(rej, idz))
    c_step = sum(c_step_vals) / len(c_step_vals)

    # --- 4. C_equi ---
    s_lbls: List[int] = []
    y_dst = {t: [] for t in read_ts}
    for cue in range(8):
        for oi, bg in enumerate(bgs):
            m, v = obs[oi]
            s_lbls.append(cue)
            s = ((bg & ~7) | cue)
            s = (s & ~m) | v
            for t in range(1, T + 1):
                s = lut[s]
                if t % 4 == 0:
                    s = (s & ~7) | cue
                s = (s & ~m) | v
                if t in y_dst:
                    y_dst[t].append((s >> 5) & 7)
    c_equi = sum(
        debiased_mutual_information(s_lbls, y_dst[t], n_perm=30, seed=40000 + net_id * 7 + idx)
        for idx, t in enumerate(read_ts)
    ) / len(read_ts)

    spec_str = "".join(f"{a}{b}{tt:04b}" for (a, b), tt in zip(wiring, tts))
    return {
        "id": net_id,
        "k_raw": 32.0 + 8.0 * math.log2(56.0),
        "k_raw_tt": 32.0,
        "k_eff_lz": compressed_bits(spec_str * 4),
        "h_ic": h_ic,
        "activity": activity,
        "D1_transient": d1_transient,
        "D2_derrida": d2_derrida,
        "D3_excess_mi": d3_excess_mi,
        "D4_lz_ratio": d4_lz_ratio,
        "phase": phase,
        "C_mem": c_mem,
        "C_step": c_step,
        "C_step_rej": sum(rej_vals) / len(rej_vals),
        "C_step_idz": sum(idz_vals) / len(idz_vals),
        "C_equi": c_equi,
        "C_agency": c_step + c_equi,
        "C_total": c_mem + c_step + c_equi,
    }


# ---------------------------------------------------------------------------
# Universe 3: TM (3-state, 2-symbol Deterministic Turing Machines, L=32, T=128)
# ---------------------------------------------------------------------------

def eval_tm_machine(args: Tuple[int, Tuple[Tuple[int, int, int], ...]]) -> Dict[str, Any]:
    """
    table is a 6-tuple indexed by (q << 1) | sym -> (write_bit in {0,1}, move in {-1,+1}, next_q in {0,1,2}).
    """
    tm_id, table = args
    T = 128
    t_mid = 64
    read_ts = (T - 6, T - 3, T)  # (122, 125, 128)
    w_lut = tuple(e[0] for e in table)
    mv_lut = tuple(e[1] for e in table)
    nq_lut = tuple(e[2] for e in table)

    ics = SUITE["ics32"]
    bgs = SUITE["bgs32"]
    obs = SUITE["obs32"]
    cb_const = SUITE["cb_const"]
    cb_rand = SUITE["cb_rand"]

    # --- 1. Unbiased 16-IC trajectory suite ---
    end_states: List[int] = []
    transients: List[float] = []
    d2_vals: List[float] = []
    act_sum = 0.0
    rows_lz: List[str] = []
    d3_x: List[int] = []
    d3_y: List[int] = []
    d3_times = (32, 56, 80, 104)
    d3_lag = 16

    for i, s0 in enumerate(ics):
        s = s0
        h = 0
        q = 0
        sp = s0 ^ 1  # flip cell 0 (the bit read by the head at t=0)
        hp = 0
        qp = 0
        seen = {(s, h, q): 0}
        trans_found = None
        y_hist = [s & 7]
        for t in range(1, T + 1):
            if i < 2:
                rows_lz.append(f"{s:032b}")
            idx = (q << 1) | ((s >> h) & 1)
            if w_lut[idx]:
                s_next = s | (1 << h)
            else:
                s_next = s & ~(1 << h)
            h = (h + mv_lut[idx]) & 31
            q = nq_lut[idx]
            if t > 96:
                act_sum += (s_next ^ s).bit_count() / 32.0
            s = s_next
            y_hist.append(s & 7)
            if trans_found is None:
                cfg = (s, h, q)
                if cfg in seen:
                    trans_found = seen[cfg]
                else:
                    seen[cfg] = t
            if t <= t_mid:
                idxp = (qp << 1) | ((sp >> hp) & 1)
                if w_lut[idxp]:
                    sp = sp | (1 << hp)
                else:
                    sp = sp & ~(1 << hp)
                hp = (hp + mv_lut[idxp]) & 31
                qp = nq_lut[idxp]
                if t == t_mid:
                    d2_vals.append(min(1.0, (s ^ sp).bit_count() / 16.0))
        end_states.append(s)
        transients.append(1.0 if trans_found is None else min(1.0, trans_found / T))
        for ts in d3_times:
            d3_x.append(y_hist[ts])
            d3_y.append(y_hist[ts + d3_lag])

    h_ic = shannon_entropy(end_states)
    activity = act_sum / (16 * 32)
    d1_transient = sum(transients) / len(transients)
    d2_derrida = sum(d2_vals) / len(d2_vals)
    d3_excess_mi = debiased_mutual_information(d3_x, d3_y, n_perm=30, seed=50000 + tm_id) / 3.0
    cb_st = compressed_bits("".join(rows_lz))
    d4_lz_ratio = max(0.0, min(1.0, (cb_st - cb_const) / (cb_rand - cb_const)))
    phase = classify_phase(h_ic, activity, d2_derrida, d4_lz_ratio)

    # --- 2. C_mem ---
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
                h = (h + mv_lut[idx]) & 31
                q = nq_lut[idx]
                if t in y_mem:
                    y_mem[t].append(s & 7)
    c_mem = min(
        debiased_mutual_information(k_lbls, y_mem[t], n_perm=30, seed=60000 + tm_id * 7 + idx)
        for idx, t in enumerate(read_ts)
    )

    # --- 3. C_step ---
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
            h = (h + mv_lut[idx]) & 31
            q = nq_lut[idx]
            if t in base_s:
                base_s[t].append(s)

    d_lbls: List[int] = []
    y_dist = {t: [] for t in read_ts}
    y_base = {t: [] for t in read_ts}
    za = {t: [] for t in read_ts}
    zb = {t: [] for t in read_ts}
    dza = {t: [] for t in read_ts}
    dzb = {t: [] for t in read_ts}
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
                h = (h + mv_lut[idx]) & 31
                q = nq_lut[idx]
                if t in (32, 64):
                    s = (s & ~7) | d
                if t in y_dist:
                    sb = base_s[t][bi]
                    y_dist[t].append(s & 7)
                    y_base[t].append(sb & 7)
                    za[t].append((s >> 3) & 7)
                    zb[t].append((s >> 29) & 7)
                    dza[t].append(((s ^ sb) >> 3) & 7)
                    dzb[t].append(((s ^ sb) >> 29) & 7)

    c_step_vals = []
    rej_vals = []
    idz_vals = []
    for idx, t in enumerate(read_ts):
        err_d = [float((yd ^ yb).bit_count()) for yd, yb in zip(y_dist[t], y_base[t])]
        err_o = [float((d ^ yb).bit_count()) for d, yb in zip(d_lbls, y_base[t])]
        rej = residual_information_bits([0.0] * 48, err_d, err_o, n_bins=8)
        idz = max(
            debiased_mutual_information(d_lbls, za[t], n_perm=30, seed=70000 + tm_id * 13 + idx * 4 + 0),
            debiased_mutual_information(d_lbls, zb[t], n_perm=30, seed=70000 + tm_id * 13 + idx * 4 + 1),
            debiased_mutual_information(d_lbls, dza[t], n_perm=30, seed=70000 + tm_id * 13 + idx * 4 + 2),
            debiased_mutual_information(d_lbls, dzb[t], n_perm=30, seed=70000 + tm_id * 13 + idx * 4 + 3),
        )
        rej_vals.append(rej)
        idz_vals.append(idz)
        c_step_vals.append(min(rej, idz))
    c_step = sum(c_step_vals) / len(c_step_vals)

    # --- 4. C_equi ---
    s_lbls: List[int] = []
    y_dst = {t: [] for t in read_ts}
    for cue in range(8):
        for oi, bg in enumerate(bgs):
            m, v = obs[oi]
            s_lbls.append(cue)
            s = ((bg & ~7) | cue)
            s = (s & ~m) | v
            h = 0
            q = 0
            for t in range(1, T + 1):
                idx = (q << 1) | ((s >> h) & 1)
                if w_lut[idx]:
                    s |= (1 << h)
                else:
                    s &= ~(1 << h)
                h = (h + mv_lut[idx]) & 31
                q = nq_lut[idx]
                if t % 4 == 0:
                    s = (s & ~7) | cue
                s = (s & ~m) | v
                if t in y_dst:
                    y_dst[t].append((s >> 16) & 7)
    c_equi = sum(
        debiased_mutual_information(s_lbls, y_dst[t], n_perm=30, seed=80000 + tm_id * 7 + idx)
        for idx, t in enumerate(read_ts)
    ) / len(read_ts)

    spec_str = "".join(f"{w}{1 if mv > 0 else 0}{nq}" for w, mv, nq in table)
    return {
        "id": tm_id,
        "k_raw": 6.0 * math.log2(12.0),
        "k_eff_lz": compressed_bits(spec_str * 4),
        "h_ic": h_ic,
        "activity": activity,
        "D1_transient": d1_transient,
        "D2_derrida": d2_derrida,
        "D3_excess_mi": d3_excess_mi,
        "D4_lz_ratio": d4_lz_ratio,
        "phase": phase,
        "C_mem": c_mem,
        "C_step": c_step,
        "C_step_rej": sum(rej_vals) / len(rej_vals),
        "C_step_idz": sum(idz_vals) / len(idz_vals),
        "C_equi": c_equi,
        "C_agency": c_step + c_equi,
        "C_total": c_mem + c_step + c_equi,
    }


# ---------------------------------------------------------------------------
# Pure-Python Statistical Utilities (Pearson, Spearman, Null Models)
# ---------------------------------------------------------------------------

def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def _avg_ranks(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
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


def _unit_center(vals: Sequence[float]) -> Tuple[List[float], bool]:
    n = len(vals)
    if n < 2:
        return [0.0] * n, False
    m = sum(vals) / n
    centered = [v - m for v in vals]
    norm = math.sqrt(sum(c * c for c in centered))
    if norm < 1e-12:
        return [0.0] * n, False
    return [c / norm for c in centered], True


def perm_corr_pvalues(
    xs: Sequence[float],
    ys: Sequence[float],
    n_perm: int = N_NULL_PERM,
    seed: int = 123,
) -> Dict[str, float]:
    """Two-sided and one-sided (greater) permutation p-values for Pearson r and Spearman rho."""
    obs_r = pearson_r(xs, ys)
    obs_rho = spearman_rho(xs, ys)
    xc, ok_x = _unit_center(xs)
    yc, ok_y = _unit_center(ys)
    rxc, ok_rx = _unit_center(_avg_ranks(xs))
    ryc, ok_ry = _unit_center(_avg_ranks(ys))
    rng = random.Random(seed)
    mul = operator.mul
    ge_r = 0
    abs_r = 0
    ge_rho = 0
    abs_rho = 0
    if ok_x and ok_y:
        yc_shuf = list(yc)
        for _ in range(n_perm):
            rng.shuffle(yc_shuf)
            pr = sum(map(mul, xc, yc_shuf))
            if pr >= obs_r - 1e-12:
                ge_r += 1
            if abs(pr) >= abs(obs_r) - 1e-12:
                abs_r += 1
    else:
        ge_r = n_perm
        abs_r = n_perm
    if ok_rx and ok_ry:
        ryc_shuf = list(ryc)
        for _ in range(n_perm):
            rng.shuffle(ryc_shuf)
            prho = sum(map(mul, rxc, ryc_shuf))
            if prho >= obs_rho - 1e-12:
                ge_rho += 1
            if abs(prho) >= abs(obs_rho) - 1e-12:
                abs_rho += 1
    else:
        ge_rho = n_perm
        abs_rho = n_perm
    return {
        "pearson_r": obs_r,
        "spearman_rho": obs_rho,
        "p_pearson_greater": (ge_r + 1) / (n_perm + 1),
        "p_pearson_twosided": (abs_r + 1) / (n_perm + 1),
        "p_spearman_greater": (ge_rho + 1) / (n_perm + 1),
        "p_spearman_twosided": (abs_rho + 1) / (n_perm + 1),
    }


def exact_mantel_5x5(
    mat_a: List[List[float]],
    mat_b: List[List[float]],
    off_diag_only: bool = True,
) -> Dict[str, float]:
    """
    Exact Mantel permutation test over all 5! = 120 simultaneous row+column relabelings
    of mat_b against mat_a. Tests whether phase-aligned structure exceeds arbitrary phase matching.
    """
    def flatten(m: List[List[float]], perm: Tuple[int, ...]) -> List[float]:
        out = []
        for i in range(5):
            for j in range(5):
                if off_diag_only and i == j:
                    continue
                out.append(m[perm[i]][perm[j]])
        return out

    ident = (0, 1, 2, 3, 4)
    va = flatten(mat_a, ident)
    vb_obs = flatten(mat_b, ident)
    obs_r = pearson_r(va, vb_obs)
    obs_rho = spearman_rho(va, vb_obs)
    ge_r = 0
    ge_rho = 0
    for perm in itertools.permutations(range(5)):
        vb = flatten(mat_b, perm)
        if pearson_r(va, vb) >= obs_r - 1e-12:
            ge_r += 1
        if spearman_rho(va, vb) >= obs_rho - 1e-12:
            ge_rho += 1
    return {
        "mantel_r": obs_r,
        "mantel_rho": obs_rho,
        "p_mantel_exact_r": ge_r / 120.0,
        "p_mantel_exact_rho": ge_rho / 120.0,
    }


# ---------------------------------------------------------------------------
# Universe Construction & Mutation Graph Builders
# ---------------------------------------------------------------------------

def build_kbn_universe() -> Dict[str, Any]:
    """
    256 base KBNs (3 explicit controls + 253 unbiased uniform random)
    + 2,048 1-bit truth-table edits (8 per base: 1 bit flip per node i=0..7)
    + 512 1-wire edits (8 per base across 64 evenly spaced base networks).
    """
    rng = random.Random(MASTER_SEED + 101)
    ctrl_wiring = tuple((i, (i + 1) % 8) for i in range(8))
    base_specs: List[Tuple[Tuple[Tuple[int, int], ...], Tuple[int, ...]]] = [
        (ctrl_wiring, (0,) * 8),    # idx 0: dead rock all-0
        (ctrl_wiring, (15,) * 8),   # idx 1: dead rock all-1
        (ctrl_wiring, (12,) * 8),   # idx 2: identity (outputs input a = i; idx=(a<<1)|b -> bits 2,3 = 0b1100 = 12)
    ]
    for _ in range(253):
        wiring = tuple(tuple(rng.sample(range(8), 2)) for _ in range(8))
        tts = tuple(rng.randrange(16) for _ in range(8))
        base_specs.append((wiring, tts))

    spec_to_id: Dict[Any, int] = {}
    unique_specs: List[Tuple[int, Tuple[Tuple[int, int], ...], Tuple[int, ...]]] = []

    def get_id(spec: Tuple[Tuple[Tuple[int, int], ...], Tuple[int, ...]]) -> int:
        if spec not in spec_to_id:
            uid = len(unique_specs)
            spec_to_id[spec] = uid
            unique_specs.append((uid, spec[0], spec[1]))
        return spec_to_id[spec]

    base_ids = [get_id(sp) for sp in base_specs]

    # Exact 2,048 1-bit truth-table edges
    tt_edges: List[Tuple[int, int]] = []
    for b_idx, (wiring, tts) in enumerate(base_specs):
        src_id = base_ids[b_idx]
        for node_i in range(8):
            bit_pos = rng.randrange(4)
            new_tts = list(tts)
            new_tts[node_i] ^= (1 << bit_pos)
            dst_id = get_id((wiring, tuple(new_tts)))
            tt_edges.append((src_id, dst_id))

    # Secondary 1-wire edit check on 64 evenly spaced base networks (512 directed edges)
    wire_base_indices = [i * 4 for i in range(64)]
    wire_edges: List[Tuple[int, int]] = []
    for b_idx in wire_base_indices:
        wiring, tts = base_specs[b_idx]
        src_id = base_ids[b_idx]
        for node_i in range(8):
            a, b = wiring[node_i]
            slot = rng.randrange(2)
            choices = [c for c in range(8) if c != a and c != b]
            new_c = rng.choice(choices)
            new_w = list(wiring)
            new_w[node_i] = (new_c, b) if slot == 0 else (a, new_c)
            dst_id = get_id((tuple(new_w), tts))
            wire_edges.append((src_id, dst_id))

    return {
        "unique_specs": unique_specs,
        "base_ids": base_ids,
        "tt_edges": tt_edges,
        "wire_edges": wire_edges,
        "control_ids": {"all_0": base_ids[0], "all_1": base_ids[1], "identity": base_ids[2]},
    }


def build_tm_universe() -> Dict[str, Any]:
    """
    256 base 3-state 2-symbol TMs (3 explicit controls + 253 unbiased uniform random)
    + 2,048 single-field transition edits (8 distinct single-field edits per base TM).
    """
    rng = random.Random(MASTER_SEED + 202)
    # table indexed by (q << 1) | sym for q in 0..2, sym in 0..1 -> 6 entries
    ctrl_write0 = tuple((0, 1, 0) for _ in range(6))
    ctrl_write1 = tuple((1, 1, 0) for _ in range(6))
    ctrl_ident = tuple((idx & 1, 1, 0) for idx in range(6))

    base_specs: List[Tuple[Tuple[int, int, int], ...]] = [ctrl_write0, ctrl_write1, ctrl_ident]
    for _ in range(253):
        tbl = tuple(
            (rng.randrange(2), rng.choice((-1, 1)), rng.randrange(3))
            for _ in range(6)
        )
        base_specs.append(tbl)

    spec_to_id: Dict[Any, int] = {}
    unique_specs: List[Tuple[int, Tuple[Tuple[int, int, int], ...]]] = []

    def get_id(tbl: Tuple[Tuple[int, int, int], ...]) -> int:
        if tbl not in spec_to_id:
            uid = len(unique_specs)
            spec_to_id[tbl] = uid
            unique_specs.append((uid, tbl))
        return spec_to_id[tbl]

    base_ids = [get_id(sp) for sp in base_specs]

    # Exact 2,048 single-field transition edges (sample 8 of the 24 exact 1-field neighbors per base TM)
    edges: List[Tuple[int, int]] = []
    for b_idx, tbl in enumerate(base_specs):
        src_id = base_ids[b_idx]
        all_1field: List[Tuple[Tuple[int, int, int], ...]] = []
        for entry_i in range(6):
            w, mv, nq = tbl[entry_i]
            # 1. flip write_bit
            t_w = list(tbl)
            t_w[entry_i] = (1 - w, mv, nq)
            all_1field.append(tuple(t_w))
            # 2. flip move direction
            t_m = list(tbl)
            t_m[entry_i] = (w, -mv, nq)
            all_1field.append(tuple(t_m))
            # 3. change next_state to each of the 2 other states
            for alt_q in range(3):
                if alt_q != nq:
                    t_q = list(tbl)
                    t_q[entry_i] = (w, mv, alt_q)
                    all_1field.append(tuple(t_q))
        chosen = rng.sample(all_1field, 8)
        for nb in chosen:
            edges.append((src_id, get_id(nb)))

    return {
        "unique_specs": unique_specs,
        "base_ids": base_ids,
        "edges": edges,
        "control_ids": {"write_0": base_ids[0], "write_1": base_ids[1], "identity": base_ids[2]},
    }


# ---------------------------------------------------------------------------
# Target 1, Target 2, Target 3 Analysis Engines
# ---------------------------------------------------------------------------

def analyze_transition_graph(
    name: str,
    records_by_id: Dict[int, Dict[str, Any]],
    base_ids: List[int],
    edges: List[Tuple[int, int]],
) -> Dict[str, Any]:
    counts = [[0] * 5 for _ in range(5)]
    for src, dst in edges:
        a = PHASE_TO_IDX[records_by_id[src]["phase"]]
        b = PHASE_TO_IDX[records_by_id[dst]["phase"]]
        counts[a][b] += 1

    total_edges = len(edges)
    row_sums = [sum(counts[a]) for a in range(5)]
    col_sums = [sum(counts[a][b] for a in range(5)) for b in range(5)]
    pi_target = [col_sums[b] / total_edges if total_edges > 0 else 0.0 for b in range(5)]

    base_phase_counts = Counter(records_by_id[bid]["phase"] for bid in base_ids)
    pi_base = [base_phase_counts[p] / len(base_ids) for p in PHASES]

    T_mat = [
        [counts[a][b] / row_sums[a] if row_sums[a] > 0 else 0.0 for b in range(5)]
        for a in range(5)
    ]
    # Exact size-matched null lift matrix: L_ab = log2((T_ab + 0.01) / (pi_b + 0.01))
    L_mat = [
        [math.log2((T_mat[a][b] + 0.01) / (pi_target[b] + 0.01)) for b in range(5)]
        for a in range(5)
    ]

    diag_lifts = [L_mat[i][i] for i in range(5)]
    off_diag_lifts = [L_mat[i][j] for i in range(5) for j in range(5) if i != j]
    mean_self_loop = sum(T_mat[i][i] for i in range(5) if row_sums[i] > 0) / max(1, sum(r > 0 for r in row_sums))

    return {
        "name": name,
        "n_edges": total_edges,
        "phase_counts_base": {p: base_phase_counts[p] for p in PHASES},
        "pi_base": pi_base,
        "pi_target": pi_target,
        "row_sums": row_sums,
        "counts": counts,
        "T_matrix": T_mat,
        "L_matrix": L_mat,
        "diag_lifts": diag_lifts,
        "off_diag_lifts": off_diag_lifts,
        "mean_diag_lift": sum(diag_lifts) / 5.0,
        "mean_off_diag_lift": sum(off_diag_lifts) / 20.0,
        "mean_self_loop_prob": mean_self_loop,
    }


def analyze_target1(graphs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    pairs = [("ECA", "KBN"), ("ECA", "TM"), ("KBN", "TM"), ("KBN", "KBN_1WIRE")]
    pairwise: Dict[str, Any] = {}
    for p_idx, (u1, u2) in enumerate(pairs):
        L1 = graphs[u1]["L_matrix"]
        L2 = graphs[u2]["L_matrix"]
        full1 = [L1[i][j] for i in range(5) for j in range(5)]
        full2 = [L2[i][j] for i in range(5) for j in range(5)]
        off1 = graphs[u1]["off_diag_lifts"]
        off2 = graphs[u2]["off_diag_lifts"]

        pairwise[f"{u1}_vs_{u2}"] = {
            "full_5x5": perm_corr_pvalues(full1, full2, n_perm=N_NULL_PERM, seed=9100 + p_idx * 10),
            "off_diag_20": perm_corr_pvalues(off1, off2, n_perm=N_NULL_PERM, seed=9100 + p_idx * 10 + 1),
            "mantel_full_5x5": exact_mantel_5x5(L1, L2, off_diag_only=False),
            "mantel_off_diag_20": exact_mantel_5x5(L1, L2, off_diag_only=True),
        }

    # Universally suppressed (L < -0.5 across all 3 core formalisms) vs enriched (L > +0.5)
    core = ("ECA", "KBN", "TM")
    univ_suppressed_off = []
    univ_enriched_off = []
    univ_enriched_diag = []
    for i in range(5):
        for j in range(5):
            vals = {u: graphs[u]["L_matrix"][i][j] for u in core}
            entry = {"from": PHASES[i], "to": PHASES[j], "lifts": vals}
            if i == j:
                if all(v > 0.5 for v in vals.values()):
                    univ_enriched_diag.append(entry)
            else:
                if all(v < -0.5 for v in vals.values()):
                    univ_suppressed_off.append(entry)
                if all(v > 0.5 for v in vals.values()):
                    univ_enriched_off.append(entry)

    # Null expectation for universal suppression/enrichment under independent off-diagonal shuffles
    rng = random.Random(MASTER_SEED + 999)
    off_vecs = {u: list(graphs[u]["off_diag_lifts"]) for u in core}
    null_supp = []
    null_enr = []
    for _ in range(N_NULL_PERM):
        s_eca = off_vecs["ECA"]
        s_kbn = off_vecs["KBN"][:]
        s_tm = off_vecs["TM"][:]
        rng.shuffle(s_kbn)
        rng.shuffle(s_tm)
        supp_c = sum(1 for a, b, c in zip(s_eca, s_kbn, s_tm) if a < -0.5 and b < -0.5 and c < -0.5)
        enr_c = sum(1 for a, b, c in zip(s_eca, s_kbn, s_tm) if a > 0.5 and b > 0.5 and c > 0.5)
        null_supp.append(supp_c)
        null_enr.append(enr_c)

    obs_supp_n = len(univ_suppressed_off)
    obs_enr_n = len(univ_enriched_off)

    return {
        "graphs": graphs,
        "pairwise": pairwise,
        "universal_off_diag_suppressed_lt_neg05": univ_suppressed_off,
        "universal_off_diag_enriched_gt_pos05": univ_enriched_off,
        "universal_diag_enriched_gt_pos05": univ_enriched_diag,
        "universal_counts_vs_null": {
            "obs_suppressed_off": obs_supp_n,
            "null_mean_suppressed_off": sum(null_supp) / N_NULL_PERM,
            "p_suppressed_enriched_vs_null": (sum(1 for x in null_supp if x >= obs_supp_n) + 1) / (N_NULL_PERM + 1),
            "obs_enriched_off": obs_enr_n,
            "null_mean_enriched_off": sum(null_enr) / N_NULL_PERM,
            "p_enriched_vs_null": (sum(1 for x in null_enr if x >= obs_enr_n) + 1) / (N_NULL_PERM + 1),
        },
    }


def analyze_target2_universe(
    records: List[Dict[str, Any]],
    seed_offset: int,
    n_perm: int = N_NULL_PERM,
) -> Dict[str, Any]:
    pairs = [("C_step", "C_mem"), ("C_step", "C_equi"), ("C_mem", "C_equi")]
    out: Dict[str, Any] = {"n_systems": len(records), "n_perm": n_perm, "pairs": {}}
    add_op = operator.add

    for p_idx, (k1, k2) in enumerate(pairs):
        xs = [r[k1] for r in records]
        ys = [r[k2] for r in records]
        corr = perm_corr_pvalues(xs, ys, n_perm=n_perm, seed=MASTER_SEED + seed_offset + p_idx * 17)
        mi_fixed = debiased_mutual_information(
            fixed_bin(xs, 0.0, 3.0, n_bins=8),
            fixed_bin(ys, 0.0, 3.0, n_bins=8),
            n_perm=50,
            seed=MASTER_SEED + seed_offset + p_idx * 17 + 5,
        )

        # Joint-high thresholds and Pareto sum ceiling against marginal-preserving shuffles
        thresholds = [1.0, 0.5, 0.25]
        x_ge_idx = {str(th): [i for i, x in enumerate(xs) if x >= th] for th in thresholds}
        obs_joint = {
            str(th): sum(1 for i in x_ge_idx[str(th)] if ys[i] >= th)
            for th in thresholds
        }
        obs_max_sum = max(map(add_op, xs, ys))
        sorted_sums = sorted(map(add_op, xs, ys))
        p95_idx = int(0.95 * (len(sorted_sums) - 1))
        obs_p95_sum = sorted_sums[p95_idx]

        rng = random.Random(MASTER_SEED + seed_offset + p_idx * 17 + 9)
        y_shuf = list(ys)
        null_joint_counts = {str(th): [] for th in thresholds}
        null_max_sums = []
        null_p95_sums = []
        compute_p95 = len(xs) <= 512

        for _ in range(n_perm):
            rng.shuffle(y_shuf)
            for th in thresholds:
                key = str(th)
                idxs = x_ge_idx[key]
                if idxs:
                    null_joint_counts[key].append(sum(1 for i in idxs if y_shuf[i] >= th))
                else:
                    null_joint_counts[key].append(0)
            if compute_p95:
                sums = list(map(add_op, xs, y_shuf))
                null_max_sums.append(max(sums))
                sums.sort()
                null_p95_sums.append(sums[p95_idx])
            else:
                null_max_sums.append(max(map(add_op, xs, y_shuf)))

        quadrant_tests = {}
        for th in thresholds:
            key = str(th)
            obs_c = obs_joint[key]
            nc = null_joint_counts[key]
            quadrant_tests[f"ge_{key}"] = {
                "threshold": th,
                "n_x_ge_th": len(x_ge_idx[key]),
                "n_y_ge_th": sum(1 for y in ys if y >= th),
                "obs_joint": obs_c,
                "null_mean_joint": sum(nc) / n_perm,
                "p_exclusion_le": (sum(1 for v in nc if v <= obs_c) + 1) / (n_perm + 1),
                "p_enrichment_ge": (sum(1 for v in nc if v >= obs_c) + 1) / (n_perm + 1),
            }

        mean_null_max = sum(null_max_sums) / n_perm
        std_null_max = math.sqrt(sum((v - mean_null_max) ** 2 for v in null_max_sums) / n_perm)
        if compute_p95:
            mean_null_p95 = sum(null_p95_sums) / n_perm
            p_p95 = (sum(1 for v in null_p95_sums if v <= obs_p95_sum + 1e-12) + 1) / (n_perm + 1)
        else:
            mean_null_p95 = None
            p_p95 = None

        # Pareto frontier (non-dominated points on (k1, k2))
        pts = sorted([(r[k1], r[k2], r["id"], r["phase"]) for r in records], reverse=True)
        pareto = []
        best_y = -1.0
        for xv, yv, rid, ph in pts:
            if yv > best_y + 1e-9:
                pareto.append({"id": rid, "phase": ph, k1: xv, k2: yv, "sum": xv + yv})
                best_y = yv

        out["pairs"][f"{k1}_vs_{k2}"] = {
            "correlation": corr,
            "debiased_mi_bits": mi_fixed,
            "quadrant_tests": quadrant_tests,
            "pareto_sum_ceiling": {
                "obs_max_sum": obs_max_sum,
                "null_mean_max_sum": mean_null_max,
                "null_std_max_sum": std_null_max,
                "p_ceiling_exclusion_le": (sum(1 for v in null_max_sums if v <= obs_max_sum + 1e-12) + 1) / (n_perm + 1),
                "obs_p95_sum": obs_p95_sum,
                "null_mean_p95_sum": mean_null_p95,
                "p_p95_exclusion_le": p_p95,
            },
            "pareto_frontier_top": pareto[:10],
        }

    # Marginal summaries of the 3 competencies
    out["marginals"] = {}
    for k in ("C_mem", "C_step", "C_equi", "C_agency", "C_total"):
        vs = [r[k] for r in records]
        out["marginals"][k] = {
            "mean": sum(vs) / len(vs),
            "max": max(vs),
            "n_ge_025": sum(1 for v in vs if v >= 0.25),
            "n_ge_050": sum(1 for v in vs if v >= 0.50),
            "n_ge_100": sum(1 for v in vs if v >= 1.00),
        }
    return out


def analyze_target3_universe(
    records: List[Dict[str, Any]],
    seed_offset: int,
    n_perm: int = N_NULL_PERM,
) -> Dict[str, Any]:
    estimators = ["D1_transient", "D2_derrida", "D3_excess_mi", "D4_lz_ratio"]
    bin_edges = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.000001)]
    out: Dict[str, Any] = {}

    for e_idx, est in enumerate(estimators):
        ds = [r[est] for r in records]
        ag = [r["C_agency"] for r in records]
        n = len(records)

        # 1. Fixed 5-bin profile on [0, 1]
        fixed_bins = []
        for b_idx, (lo, hi) in enumerate(bin_edges):
            members = [r for r in records if lo <= r[est] < hi]
            cnt = len(members)
            if cnt > 0:
                fixed_bins.append({
                    "bin_idx": b_idx,
                    "range": [lo, min(1.0, hi)],
                    "midpoint": 0.1 + 0.2 * b_idx,
                    "count": cnt,
                    "mean_C_equi": sum(r["C_equi"] for r in members) / cnt,
                    "max_C_equi": max(r["C_equi"] for r in members),
                    "mean_C_step": sum(r["C_step"] for r in members) / cnt,
                    "max_C_step": max(r["C_step"] for r in members),
                    "mean_C_mem": sum(r["C_mem"] for r in members) / cnt,
                    "max_C_mem": max(r["C_mem"] for r in members),
                    "mean_C_agency": sum(r["C_agency"] for r in members) / cnt,
                    "max_C_agency": max(r["C_agency"] for r in members),
                    "mean_C_total": sum(r["C_total"] for r in members) / cnt,
                    "max_C_total": max(r["C_total"] for r in members),
                })
            else:
                fixed_bins.append({
                    "bin_idx": b_idx,
                    "range": [lo, min(1.0, hi)],
                    "midpoint": 0.1 + 0.2 * b_idx,
                    "count": 0,
                    "mean_C_equi": 0.0, "max_C_equi": 0.0,
                    "mean_C_step": 0.0, "max_C_step": 0.0,
                    "mean_C_mem": 0.0, "max_C_mem": 0.0,
                    "mean_C_agency": 0.0, "max_C_agency": 0.0,
                    "mean_C_total": 0.0, "max_C_total": 0.0,
                })

        # 2. Equal-count 5-quantile profile (handles compressed ranges like TM D4 fairly)
        order = sorted(range(n), key=lambda i: (records[i][est], records[i]["id"]))
        quantile_bins = []
        for q_idx in range(5):
            lo_i = (q_idx * n) // 5
            hi_i = ((q_idx + 1) * n) // 5
            members = [records[idx] for idx in order[lo_i:hi_i]]
            cnt = len(members)
            quantile_bins.append({
                "quantile_idx": q_idx,
                "count": cnt,
                "d_min": members[0][est],
                "d_max": members[-1][est],
                "d_mean": sum(r[est] for r in members) / cnt,
                "mean_C_agency": sum(r["C_agency"] for r in members) / cnt,
                "max_C_agency": max(r["C_agency"] for r in members),
                "mean_C_step": sum(r["C_step"] for r in members) / cnt,
                "mean_C_equi": sum(r["C_equi"] for r in members) / cnt,
                "mean_C_mem": sum(r["C_mem"] for r in members) / cnt,
                "mean_C_total": sum(r["C_total"] for r in members) / cnt,
            })

        # Peak bin (requiring count >= 3 so 1-rule outliers don't dominate; also unconstrained)
        valid_fixed = [b for b in fixed_bins if b["count"] >= 3]
        peak_fixed = max(valid_fixed, key=lambda b: b["mean_C_agency"]) if valid_fixed else fixed_bins[0]
        peak_fixed_any = max([b for b in fixed_bins if b["count"] > 0], key=lambda b: b["mean_C_agency"])
        peak_quantile = max(quantile_bins, key=lambda b: b["mean_C_agency"])

        # Continuous agency-weighted centroid & top-10% agency mean depth
        ag_sum = sum(ag)
        d_centroid = (sum(d * a for d, a in zip(ds, ag)) / ag_sum) if ag_sum > 1e-12 else 0.0
        top_k = max(1, n // 10)
        top_recs = sorted(records, key=lambda r: r["C_agency"], reverse=True)[:top_k]
        d_top10_mean = sum(r[est] for r in top_recs) / len(top_recs)

        # Inverted-U test 1 (Fixed bands): middle [0.2, 0.8) vs tails (<0.2 or >=0.8)
        idx_low = [i for i, d in enumerate(ds) if d < 0.2]
        idx_mid = [i for i, d in enumerate(ds) if 0.2 <= d < 0.8]
        idx_hi = [i for i, d in enumerate(ds) if d >= 0.8]
        idx_tails = idx_low + idx_hi

        def _mean_at(idxs: List[int], vals: Sequence[float]) -> float:
            return sum(vals[i] for i in idxs) / len(idxs) if idxs else 0.0

        mean_low = _mean_at(idx_low, ag)
        mean_mid = _mean_at(idx_mid, ag)
        mean_hi = _mean_at(idx_hi, ag)
        mean_tails = _mean_at(idx_tails, ag)
        delta_mid_tails = (mean_mid - mean_tails) if (idx_mid and idx_tails) else 0.0
        # Strict two-sided inverted-U statistic: middle must beat BOTH low and high tails!
        both_tails_present = bool(idx_low and idx_mid and idx_hi)
        u_stat_fixed = min(mean_mid - mean_low, mean_mid - mean_hi) if both_tails_present else None

        # Inverted-U test 2 (Quantile bands): middle quintiles Q2..Q4 (indices 1,2,3) vs Q1 & Q5 (0 and 4)
        q_low_idx = order[0 : n // 5]
        q_mid_idx = order[n // 5 : (4 * n) // 5]
        q_hi_idx = order[(4 * n) // 5 : n]
        q_tails_idx = q_low_idx + q_hi_idx
        q_mean_low = _mean_at(q_low_idx, ag)
        q_mean_mid = _mean_at(q_mid_idx, ag)
        q_mean_hi = _mean_at(q_hi_idx, ag)
        q_delta_mid_tails = q_mean_mid - _mean_at(q_tails_idx, ag)
        q_u_stat = min(q_mean_mid - q_mean_low, q_mean_mid - q_mean_hi)

        # Permutation p-values for inverted-U tests (exploit sum invariance: only sum slices!)
        rng = random.Random(MASTER_SEED + seed_offset + e_idx * 31)
        ag_shuf = list(ag)
        n_low = len(idx_low)
        n_mid = len(idx_mid)
        n_hi = len(idx_hi)
        n_tails = len(idx_tails)
        q_n1 = n // 5
        q_n2 = (4 * n) // 5
        q_len_low = q_n1
        q_len_mid = q_n2 - q_n1
        q_len_hi = n - q_n2
        q_len_tails = q_len_low + q_len_hi
        ag_total = sum(ag)
        ge_delta_fixed = 0
        ge_u_fixed = 0
        ge_delta_q = 0
        ge_u_q = 0
        for _ in range(n_perm):
            rng.shuffle(ag_shuf)
            if n_mid and n_tails:
                s_low = sum(ag_shuf[:n_low])
                s_mid = sum(ag_shuf[n_low : n_low + n_mid])
                s_hi = ag_total - s_low - s_mid
                m_mid = s_mid / n_mid
                m_tails = (s_low + s_hi) / n_tails
                if (m_mid - m_tails) >= delta_mid_tails - 1e-12:
                    ge_delta_fixed += 1
                if both_tails_present:
                    u_p = min(m_mid - s_low / n_low, m_mid - s_hi / n_hi)
                    if u_p >= u_stat_fixed - 1e-12:
                        ge_u_fixed += 1
            qs_low = sum(ag_shuf[:q_n1])
            qs_mid = sum(ag_shuf[q_n1:q_n2])
            qs_hi = ag_total - qs_low - qs_mid
            qm_mid = qs_mid / q_len_mid
            qm_tails = (qs_low + qs_hi) / q_len_tails
            if (qm_mid - qm_tails) >= q_delta_mid_tails - 1e-12:
                ge_delta_q += 1
            qu_p = min(qm_mid - qs_low / q_len_low, qm_mid - qs_hi / q_len_hi)
            if qu_p >= q_u_stat - 1e-12:
                ge_u_q += 1

        out[est] = {
            "d_min": min(ds),
            "d_max": max(ds),
            "d_mean": sum(ds) / n,
            "spearman_d_vs_agency": spearman_rho(ds, ag),
            "fixed_bins": fixed_bins,
            "quantile_bins": quantile_bins,
            "peak_fixed_bin_n_ge_3": {
                "bin_idx": peak_fixed["bin_idx"],
                "range": peak_fixed["range"],
                "midpoint": peak_fixed["midpoint"],
                "count": peak_fixed["count"],
                "mean_C_agency": peak_fixed["mean_C_agency"],
            },
            "peak_fixed_bin_any": {
                "bin_idx": peak_fixed_any["bin_idx"],
                "range": peak_fixed_any["range"],
                "midpoint": peak_fixed_any["midpoint"],
                "count": peak_fixed_any["count"],
                "mean_C_agency": peak_fixed_any["mean_C_agency"],
            },
            "peak_quantile_bin": {
                "quantile_idx": peak_quantile["quantile_idx"],
                "d_mean": peak_quantile["d_mean"],
                "mean_C_agency": peak_quantile["mean_C_agency"],
            },
            "d_centroid_agency_weighted": d_centroid,
            "d_top10pct_agency_mean": d_top10_mean,
            "inverted_u_fixed_02_08": {
                "n_low": len(idx_low),
                "n_mid": len(idx_mid),
                "n_high": len(idx_hi),
                "mean_low": mean_low,
                "mean_mid": mean_mid,
                "mean_high": mean_hi,
                "mean_tails": mean_tails,
                "delta_mid_vs_tails": delta_mid_tails,
                "p_delta_mid_vs_tails": ((ge_delta_fixed + 1) / (n_perm + 1)) if (idx_mid and idx_tails) else None,
                "strict_u_stat_min_both_tails": u_stat_fixed,
                "p_strict_u_stat": ((ge_u_fixed + 1) / (n_perm + 1)) if both_tails_present else None,
            },
            "inverted_u_quantiles_Q2Q4_vs_Q1Q5": {
                "mean_Q1": q_mean_low,
                "mean_Q2Q4": q_mean_mid,
                "mean_Q5": q_mean_hi,
                "delta_mid_vs_tails": q_delta_mid_tails,
                "p_delta_mid_vs_tails": (ge_delta_q + 1) / (n_perm + 1),
                "strict_u_stat_min_both_tails": q_u_stat,
                "p_strict_u_stat": (ge_u_q + 1) / (n_perm + 1),
            },
        }
    return out


# ---------------------------------------------------------------------------
# Summary Markdown Generator
# ---------------------------------------------------------------------------

def write_summary_markdown(results: Dict[str, Any], out_path: Path) -> None:
    lines: List[str] = []
    lines.append("# Project Cartography — Gate 1 Enumeration & Quantitative Audit")
    lines.append("")
    meta = results["metadata"]
    lines.append(
        f"- **Seed**: `{meta['master_seed']}` | **Null permutations**: `{meta['n_null_perm']}` "
        f"| **Runtime**: `{meta['elapsed_seconds']:.2f}s` on `{meta['workers']}` workers"
    )
    lines.append(
        f"- **Universes evaluated**: ECA (`256` exhaustive, `2,048` 1-bit edges), "
        f"KBN (`256` base, `{meta['kbn_unique_evaluated']}` unique evaluated, `2,048` 1-bit TT edges + `512` 1-wire edges), "
        f"TM (`256` base, `{meta['tm_unique_evaluated']}` unique evaluated, `2,048` 1-field edges)"
    )
    lines.append("")

    # 1. Dead-Rock & Identity Sanity Audit
    lines.append("## 1. Dead-Rock 0.000-Bit & Identity Control Sanity Audit")
    lines.append("")
    lines.append("| Universe | Control Rule | Expected | `C_mem` | `C_step` | `C_equi` | Phase | Status |")
    lines.append("|---|---|---|---:|---:|---:|---|---|")
    for row in results["dead_rock_sanity_audit"]["controls"]:
        lines.append(
            f"| {row['universe']} | {row['label']} (id `{row['id']}`) | {row['expected']} "
            f"| {row['C_mem']:.3f} | {row['C_step']:.3f} | {row['C_equi']:.3f} | `{row['phase']}` | **{row['status']}** |"
        )
    lines.append("")

    # 2. 5-Phase Population Distribution
    lines.append("## 2. Objective 5-Phase Dynamical Classification (256 Base Systems Each)")
    lines.append("")
    lines.append("| Universe | `P0_TRIVIAL` | `P1_FIXED_MEM` | `P2_PERIODIC` | `P3_COMPLEX` | `P4_CHAOTIC` |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for u in ("ECA", "KBN", "TM"):
        pc = results["target1"]["graphs"][u]["phase_counts_base"]
        lines.append(
            f"| {u} | {pc['P0_TRIVIAL']} | {pc['P1_FIXED_MEM']} | {pc['P2_PERIODIC']} "
            f"| {pc['P3_COMPLEX']} | {pc['P4_CHAOTIC']} |"
        )
    lines.append("")

    # 3. Target 1
    lines.append("## 3. Target 1: Universal 1-Edit Behavioral Adjacency")
    lines.append("")
    lines.append("| Pair | Full 5x5 $r$ ($p_{\\text{perm}}$) | Full 5x5 $\\rho$ ($p_{\\text{perm}}$) | **Off-Diag 20 $r$ ($p_{\\text{perm}}$)** | **Off-Diag 20 $\\rho$ ($p_{\\text{perm}}$)** | Exact Mantel Off-Diag $p_r$ / $p_\\rho$ |")
    lines.append("|---|---|---|---|---|---|")
    for pair_key, pdata in results["target1"]["pairwise"].items():
        f5 = pdata["full_5x5"]
        o20 = pdata["off_diag_20"]
        mo = pdata["mantel_off_diag_20"]
        lines.append(
            f"| `{pair_key}` | {f5['pearson_r']:+.3f} ({f5['p_pearson_greater']:.4f}) "
            f"| {f5['spearman_rho']:+.3f} ({f5['p_spearman_greater']:.4f}) "
            f"| **{o20['pearson_r']:+.3f}** ({o20['p_pearson_greater']:.4f}) "
            f"| **{o20['spearman_rho']:+.3f}** ({o20['p_spearman_greater']:.4f}) "
            f"| {mo['p_mantel_exact_r']:.4f} / {mo['p_mantel_exact_rho']:.4f} |"
        )
    lines.append("")
    uc = results["target1"]["universal_counts_vs_null"]
    lines.append(
        f"- **Universally suppressed off-diagonal transitions** ($L_{{ab}} < -0.5$ in ALL 3 core formalisms): "
        f"**{uc['obs_suppressed_off']}** (null expected: {uc['null_mean_suppressed_off']:.2f}, $p = {uc['p_suppressed_enriched_vs_null']:.4f}$)"
    )
    for e in results["target1"]["universal_off_diag_suppressed_lt_neg05"]:
        ls = e["lifts"]
        lines.append(f"  - `{e['from']} -> {e['to']}`: ECA={ls['ECA']:+.2f}, KBN={ls['KBN']:+.2f}, TM={ls['TM']:+.2f}")
    lines.append(
        f"- **Universally enriched off-diagonal transitions** ($L_{{ab}} > +0.5$ in ALL 3 core formalisms): "
        f"**{uc['obs_enriched_off']}** (null expected: {uc['null_mean_enriched_off']:.2f}, $p = {uc['p_enriched_vs_null']:.4f}$)"
    )
    for e in results["target1"]["universal_off_diag_enriched_gt_pos05"]:
        ls = e["lifts"]
        lines.append(f"  - `{e['from']} -> {e['to']}`: ECA={ls['ECA']:+.2f}, KBN={ls['KBN']:+.2f}, TM={ls['TM']:+.2f}")
    lines.append(
        f"- **Universally enriched diagonal self-loops** ($L_{{aa}} > +0.5$ in ALL 3 core formalisms): "
        f"**{len(results['target1']['universal_diag_enriched_gt_pos05'])} / 5**"
    )
    lines.append("")

    # 4. Target 2
    lines.append("## 4. Target 2: Behavioral Entanglement & Exclusion Voids (256 Base Systems Each)")
    lines.append("")
    lines.append("| Universe | Pair | Spearman $\\rho$ ($p$) | Debiased MI (bits) | Joint $\\ge 0.5$ obs / null ($p_{\\text{excl}}$) | Joint $\\ge 1.0$ obs / null ($p_{\\text{excl}}$) | Pareto $\\max(X+Y)$ obs / null ($p_{\\text{excl}}$) |")
    lines.append("|---|---|---|---:|---|---|---|")
    for u in ("ECA", "KBN", "TM"):
        t2 = results["target2"]["base_256"][u]["pairs"]
        for pkey in ("C_step_vs_C_mem", "C_step_vs_C_equi", "C_mem_vs_C_equi"):
            pd = t2[pkey]
            c = pd["correlation"]
            q05 = pd["quadrant_tests"]["ge_0.5"]
            q10 = pd["quadrant_tests"]["ge_1.0"]
            ps = pd["pareto_sum_ceiling"]
            lines.append(
                f"| {u} | `{pkey}` | {c['spearman_rho']:+.3f} ({c['p_spearman_twosided']:.4f}) "
                f"| {pd['debiased_mi_bits']:.3f} "
                f"| {q05['obs_joint']} / {q05['null_mean_joint']:.2f} ({q05['p_exclusion_le']:.4f}) "
                f"| {q10['obs_joint']} / {q10['null_mean_joint']:.2f} ({q10['p_exclusion_le']:.4f}) "
                f"| {ps['obs_max_sum']:.3f} / {ps['null_mean_max_sum']:.3f} ({ps['p_ceiling_exclusion_le']:.4f}) |"
            )
    lines.append("")

    # 5. Target 3
    lines.append("## 5. Target 3: Logical Depth vs. Agency Critical Law (4 Independent Estimators)")
    lines.append("")
    lines.append("| Estimator | Universe | Range `[min, max]` | Peak Fixed Bin (`n>=3`) | Centroid $d^*$ | Top-10% $d$ | Fixed `[0.2,0.8)` vs Tails $\\Delta$ ($p$) | Fixed Strict Inverted-U $U$ ($p$) | Quantile Q2-Q4 Strict $U$ ($p$) |")
    lines.append("|---|---|---|---|---:|---:|---|---|---|")
    for est in ("D1_transient", "D2_derrida", "D3_excess_mi", "D4_lz_ratio"):
        for u in ("ECA", "KBN", "TM"):
            ed = results["target3"]["base_256"][u][est]
            pf = ed["peak_fixed_bin_n_ge_3"]
            iuf = ed["inverted_u_fixed_02_08"]
            iuq = ed["inverted_u_quantiles_Q2Q4_vs_Q1Q5"]
            p_df = f"{iuf['p_delta_mid_vs_tails']:.4f}" if iuf["p_delta_mid_vs_tails"] is not None else "N/A"
            u_f = f"{iuf['strict_u_stat_min_both_tails']:+.3f} ({iuf['p_strict_u_stat']:.4f})" if iuf["strict_u_stat_min_both_tails"] is not None else "N/A (empty tail)"
            lines.append(
                f"| `{est}` | {u} | `[{ed['d_min']:.2f}, {ed['d_max']:.2f}]` "
                f"| `[{pf['range'][0]:.1f},{pf['range'][1]:.1f})` (n={pf['count']}, ag={pf['mean_C_agency']:.3f}) "
                f"| {ed['d_centroid_agency_weighted']:.3f} | {ed['d_top10pct_agency_mean']:.3f} "
                f"| {iuf['delta_mid_vs_tails']:+.3f} ({p_df}) | {u_f} "
                f"| {iuq['strict_u_stat_min_both_tails']:+.3f} ({iuq['p_strict_u_stat']:.4f}) |"
            )
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    workers = min(8, os.cpu_count() or 1)
    print(f"[Gate 1] Starting Formal Ocean Cartography on {workers} workers (seed={MASTER_SEED})...")

    # Build KBN & TM rule/edge specs deterministically
    kbn_data = build_kbn_universe()
    tm_data = build_tm_universe()
    print(
        f"[Gate 1] Built specs: ECA=256 (2,048 edges) | "
        f"KBN={len(kbn_data['unique_specs'])} unique (2,048 TT + 512 wire edges) | "
        f"TM={len(tm_data['unique_specs'])} unique (2,048 1-field edges)"
    )

    with ProcessPoolExecutor(max_workers=workers) as ex:
        t_eca = time.perf_counter()
        eca_list = list(ex.map(eval_eca_rule, range(256), chunksize=8))
        print(f"  -> ECA done in {time.perf_counter() - t_eca:.2f}s")

        t_kbn = time.perf_counter()
        kbn_list = list(ex.map(eval_kbn_net, kbn_data["unique_specs"], chunksize=32))
        print(f"  -> KBN done in {time.perf_counter() - t_kbn:.2f}s")

        t_tm = time.perf_counter()
        tm_list = list(ex.map(eval_tm_machine, tm_data["unique_specs"], chunksize=32))
        print(f"  -> TM  done in {time.perf_counter() - t_tm:.2f}s")

    eca_by_id = {r["id"]: r for r in eca_list}
    kbn_by_id = {r["id"]: r for r in kbn_list}
    tm_by_id = {r["id"]: r for r in tm_list}

    eca_base = [eca_by_id[i] for i in range(256)]
    kbn_base = [kbn_by_id[bid] for bid in kbn_data["base_ids"]]
    tm_base = [tm_by_id[bid] for bid in tm_data["base_ids"]]

    # --- Strict Dead-Rock 0.000-Bit & Identity Sanity Audit ---
    controls_check = [
        ("ECA", "Rule 0 (all-0)", 0, eca_by_id[0], "dead_rock"),
        ("ECA", "Rule 255 (all-1)", 255, eca_by_id[255], "dead_rock"),
        ("ECA", "Rule 204 (identity)", 204, eca_by_id[204], "identity"),
        ("KBN", "All-0 constant", kbn_data["control_ids"]["all_0"], kbn_by_id[kbn_data["control_ids"]["all_0"]], "dead_rock"),
        ("KBN", "All-1 constant", kbn_data["control_ids"]["all_1"], kbn_by_id[kbn_data["control_ids"]["all_1"]], "dead_rock"),
        ("KBN", "Identity copy", kbn_data["control_ids"]["identity"], kbn_by_id[kbn_data["control_ids"]["identity"]], "identity"),
        ("TM", "Write-0 right", tm_data["control_ids"]["write_0"], tm_by_id[tm_data["control_ids"]["write_0"]], "dead_rock"),
        ("TM", "Write-1 right", tm_data["control_ids"]["write_1"], tm_by_id[tm_data["control_ids"]["write_1"]], "dead_rock"),
        ("TM", "Identity no-write", tm_data["control_ids"]["identity"], tm_by_id[tm_data["control_ids"]["identity"]], "identity"),
    ]
    audit_rows = []
    for univ, label, cid, rec, kind in controls_check:
        if kind == "dead_rock":
            assert rec["C_mem"] == 0.0 and rec["C_step"] == 0.0 and rec["C_equi"] == 0.0, (
                f"DEAD ROCK SANITY FAILURE: {univ} {label} -> "
                f"C_mem={rec['C_mem']}, C_step={rec['C_step']}, C_equi={rec['C_equi']}"
            )
            expected = "0.000 / 0.000 / 0.000"
            status = "PASS"
        else:
            assert abs(rec["C_mem"] - 3.0) < 1e-6 and rec["C_step"] == 0.0 and rec["C_equi"] == 0.0, (
                f"IDENTITY CONTROL FAILURE: {univ} {label} -> "
                f"C_mem={rec['C_mem']}, C_step={rec['C_step']}, C_equi={rec['C_equi']}"
            )
            expected = "3.000 / 0.000 / 0.000"
            status = "PASS"
        audit_rows.append({
            "universe": univ,
            "label": label,
            "id": cid,
            "kind": kind,
            "expected": expected,
            "C_mem": rec["C_mem"],
            "C_step": rec["C_step"],
            "C_equi": rec["C_equi"],
            "phase": rec["phase"],
            "status": status,
        })
    print("[Gate 1] Dead-Rock 0.000-bit & Identity Control Assertions: ALL 9 PASSED!")

    # --- Target 1: Universal 1-Edit Behavioral Adjacency ---
    eca_edges = [(r, r ^ (1 << b)) for r in range(256) for b in range(8)]
    graphs = {
        "ECA": analyze_transition_graph("ECA", eca_by_id, list(range(256)), eca_edges),
        "KBN": analyze_transition_graph("KBN", kbn_by_id, kbn_data["base_ids"], kbn_data["tt_edges"]),
        "KBN_1WIRE": analyze_transition_graph("KBN_1WIRE", kbn_by_id, [kbn_data["base_ids"][i * 4] for i in range(64)], kbn_data["wire_edges"]),
        "TM": analyze_transition_graph("TM", tm_by_id, tm_data["base_ids"], tm_data["edges"]),
    }
    target1 = analyze_target1(graphs)
    print("[Gate 1] Target 1 (Adjacency & Null Lifts) computed.")

    # --- Target 2: Behavioral Entanglement & Exclusion Voids ---
    target2 = {
        "base_256": {
            "ECA": analyze_target2_universe(eca_base, seed_offset=1000, n_perm=N_NULL_PERM),
            "KBN": analyze_target2_universe(kbn_base, seed_offset=2000, n_perm=N_NULL_PERM),
            "TM": analyze_target2_universe(tm_base, seed_offset=3000, n_perm=N_NULL_PERM),
        },
        "all_evaluated_supplement": {
            "KBN_all": analyze_target2_universe(kbn_list, seed_offset=4000, n_perm=2000),
            "TM_all": analyze_target2_universe(tm_list, seed_offset=5000, n_perm=2000),
        },
    }
    print("[Gate 1] Target 2 (Entanglement & Exclusion Voids) computed.")

    # --- Target 3: Logical Depth vs. Agency Critical Law ---
    target3 = {
        "base_256": {
            "ECA": analyze_target3_universe(eca_base, seed_offset=6000, n_perm=N_NULL_PERM),
            "KBN": analyze_target3_universe(kbn_base, seed_offset=7000, n_perm=N_NULL_PERM),
            "TM": analyze_target3_universe(tm_base, seed_offset=8000, n_perm=N_NULL_PERM),
        },
        "all_evaluated_supplement": {
            "KBN_all": analyze_target3_universe(kbn_list, seed_offset=9000, n_perm=2000),
            "TM_all": analyze_target3_universe(tm_list, seed_offset=10000, n_perm=2000),
        },
    }
    # Cross-formalism collapse summary across the 4 depth estimators
    collapse_summary = {}
    for est in ("D1_transient", "D2_derrida", "D3_excess_mi", "D4_lz_ratio"):
        centroids = {u: target3["base_256"][u][est]["d_centroid_agency_weighted"] for u in ("ECA", "KBN", "TM")}
        top10s = {u: target3["base_256"][u][est]["d_top10pct_agency_mean"] for u in ("ECA", "KBN", "TM")}
        peak_mids = {u: target3["base_256"][u][est]["peak_fixed_bin_n_ge_3"]["midpoint"] for u in ("ECA", "KBN", "TM")}
        c_vals = list(centroids.values())
        collapse_summary[est] = {
            "peak_fixed_midpoints": peak_mids,
            "agency_centroids": centroids,
            "centroid_range": max(c_vals) - min(c_vals),
            "top10pct_means": top10s,
            "n_formalisms_strict_u_fixed_p_lt_005": sum(
                1 for u in ("ECA", "KBN", "TM")
                if target3["base_256"][u][est]["inverted_u_fixed_02_08"]["p_strict_u_stat"] is not None
                and target3["base_256"][u][est]["inverted_u_fixed_02_08"]["p_strict_u_stat"] < 0.05
            ),
            "n_formalisms_strict_u_quantile_p_lt_005": sum(
                1 for u in ("ECA", "KBN", "TM")
                if target3["base_256"][u][est]["inverted_u_quantiles_Q2Q4_vs_Q1Q5"]["p_strict_u_stat"] < 0.05
            ),
        }
    target3["cross_formalism_collapse"] = collapse_summary
    print("[Gate 1] Target 3 (Logical Depth vs. Agency Critical Law) computed.")

    elapsed = time.perf_counter() - t0
    results = {
        "metadata": {
            "master_seed": MASTER_SEED,
            "n_null_perm": N_NULL_PERM,
            "workers": workers,
            "elapsed_seconds": elapsed,
            "phases": PHASES,
            "eca_unique_evaluated": len(eca_list),
            "kbn_unique_evaluated": len(kbn_list),
            "tm_unique_evaluated": len(tm_list),
            "cb_const_8192": SUITE["cb_const"],
            "cb_rand_8192": SUITE["cb_rand"],
        },
        "dead_rock_sanity_audit": {
            "all_passed": True,
            "controls": audit_rows,
        },
        "target1": target1,
        "target2": target2,
        "target3": target3,
        "base_records": {
            "ECA": eca_base,
            "KBN": kbn_base,
            "TM": tm_base,
        },
    }

    json_path = THIS_DIR / "gate1_results.json"
    md_path = THIS_DIR / "gate1_summary.md"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    write_summary_markdown(results, md_path)

    print(f"\n[Gate 1] COMPLETE in {elapsed:.2f}s!")
    print(f"  JSON saved: {json_path}")
    print(f"  Summary MD: {md_path}")
    print("\n--- HEADLINE RESULTS ---")
    print("Phase Counts (256 base):")
    for u in ("ECA", "KBN", "TM"):
        print(f"  {u:3s}: {target1['graphs'][u]['phase_counts_base']}")
    print("\nTarget 1 (Off-Diag 20 Lift Correlations & Exact Mantel p):")
    for k, v in target1["pairwise"].items():
        o = v["off_diag_20"]
        m = v["mantel_off_diag_20"]
        print(
            f"  {k:16s}: r={o['pearson_r']:+.3f} (p={o['p_pearson_greater']:.4f}), "
            f"rho={o['spearman_rho']:+.3f} (p={o['p_spearman_greater']:.4f}), "
            f"Mantel p_r={m['p_mantel_exact_r']:.4f}, p_rho={m['p_mantel_exact_rho']:.4f}"
        )
    uc = target1["universal_counts_vs_null"]
    print(
        f"  Universal off-diag suppressed (<-0.5): {uc['obs_suppressed_off']} (null={uc['null_mean_suppressed_off']:.2f}, p={uc['p_suppressed_enriched_vs_null']:.4f}) | "
        f"enriched (>+0.5): {uc['obs_enriched_off']} (null={uc['null_mean_enriched_off']:.2f}, p={uc['p_enriched_vs_null']:.4f})"
    )
    print("\nTarget 2 (C_step vs C_mem Exclusion Void, 256 base):")
    for u in ("ECA", "KBN", "TM"):
        pd = target2["base_256"][u]["pairs"]["C_step_vs_C_mem"]
        q05 = pd["quadrant_tests"]["ge_0.5"]
        q10 = pd["quadrant_tests"]["ge_1.0"]
        ps = pd["pareto_sum_ceiling"]
        print(
            f"  {u:3s}: rho={pd['correlation']['spearman_rho']:+.3f} (p={pd['correlation']['p_spearman_twosided']:.4f}), "
            f"MI={pd['debiased_mi_bits']:.3f}b | "
            f"joint>=0.5: {q05['obs_joint']}/{q05['null_mean_joint']:.2f} (p={q05['p_exclusion_le']:.4f}) | "
            f"joint>=1.0: {q10['obs_joint']}/{q10['null_mean_joint']:.2f} (p={q10['p_exclusion_le']:.4f}) | "
            f"max_sum={ps['obs_max_sum']:.3f}/{ps['null_mean_max_sum']:.3f} (p={ps['p_ceiling_exclusion_le']:.4f})"
        )
    print("\nTarget 3 (Depth vs Agency Collapse across 4 Estimators, 256 base):")
    for est, cs in collapse_summary.items():
        print(
            f"  {est:13s}: peaks={cs['peak_fixed_midpoints']} | "
            f"centroids={{ECA:{cs['agency_centroids']['ECA']:.3f}, KBN:{cs['agency_centroids']['KBN']:.3f}, TM:{cs['agency_centroids']['TM']:.3f}}} | "
            f"strictU_fixed<0.05={cs['n_formalisms_strict_u_fixed_p_lt_005']}/3, strictU_quant<0.05={cs['n_formalisms_strict_u_quantile_p_lt_005']}/3"
        )


if __name__ == "__main__":
    main()
