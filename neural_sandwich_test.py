"""
Breakthrough Attack 2 (Refined): Real Gradient-Trained Neural Architectures on the
Exact Same Algorithmic Channel Sandwich.

Trains two real recurrent neural architectures via analytical BPTT + Adam (pure Python)
on a 6x6 (N=36 neurons, 2 channels) spatial morphogenesis task across rising K(M*):
  - M_pol  : Asymmetric Head-Tail polarity (low K ~ 8b)
  - M_ring : Concentric Core-Shell         (mid-low K ~ 12b)
  - M_rand : Incompressible 36-cell Mosaic (high K ~ 36b)

Two architectures (IDENTICAL 36-cell x 2-channel recurrent state, 20 steps, local radius-1):
  1. NCA_TILED    : Weight-shared Neural Cellular Automaton (14 shared weights, 4-bit -> K=56b).
  2. MLP_UNSHARED : Unshared per-cell recurrent network (36 x 14 = 504 weights -> K=2016b).

Four sharp tests (exposing lookup-table memorization vs genuine law-learning!):
  1. Kolmogorov Floor        : Intact learning accuracy on M_pol, M_ring, vs M_rand.
  2. Organizer-Graft Detour  : Move the 1-bit organizer cue from Left edge to Right edge
                               + punch an UNSEEN permanent 2x2 hole (ZERO training on either!).
                               Separates true local-law agency (NCA) from address lookup (MLP)!
  3. Zero-Shot Scale-Up      : Run the EXACT trained 6x6 weights on a 10x10 grid (100 cells!).
  4. Eigen Copy-Fidelity     : 5 noisy copy generations on 4-bit quantized weights across mu.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

G = 6
N = G * G
N_IN = 7   # [u_i, v_i, avg_nbr_u, avg_nbr_v, deg_norm, cue_i, 1.0]
N_OUT = 2  # [du_i, dv_i]
P_CELL = N_IN * N_OUT  # 14 weights/cell
BITS_PER_W = 4
STEPS = 20


def _tanh(x: float) -> float:
    if x > 18.0:
        return 1.0
    if x < -18.0:
        return -1.0
    return math.tanh(x)


def _grid_nbrs(side: int) -> List[List[int]]:
    n = side * side
    nbrs: List[List[int]] = [[] for _ in range(n)]
    for r in range(side):
        for c in range(side):
            idx = r * side + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < side and 0 <= nc < side:
                    nbrs[idx].append(nr * side + nc)
    return nbrs


NBRS_6 = _grid_nbrs(G)
NBRS_10 = _grid_nbrs(10)


def make_neural_targets() -> Dict[str, Dict[str, Any]]:
    rng = random.Random(20261205)
    # M_pol: Head (+0.9 left) -> Tail (0.0 right, natural morphogen decay from 1-edge organizer!)
    # Mapped to [-0.8, +0.8] cleanly via linear ramp from organizer col=0 to distal col=5
    m_pol = [0.85 * (1.0 - 2.0 * (i % G) / (G - 1)) for i in range(N)]
    m_pol_flip = [-v for v in m_pol]
    m_pol_10 = [0.85 * (1.0 - 2.0 * (i % 10) / 9.0) for i in range(100)]

    # M_ring: Concentric Core (+0.9 interior) / Shell (-0.9 outer rim)
    m_ring = [
        -0.9 if (i // G in (0, G - 1) or i % G in (0, G - 1)) else 0.9
        for i in range(N)
    ]
    m_ring_10 = [
        -0.9 if (i // 10 in (0, 9) or i % 10 in (0, 9)) else 0.9
        for i in range(100)
    ]

    # M_rand: Incompressible 36-bit random mosaic
    m_rand = [rng.choice([-0.9, 0.9]) for _ in range(N)]
    m_rand_flip = list(m_rand)  # arbitrary mosaic has no spatial symmetry!

    return {
        "M_pol": {
            "target": m_pol,
            "target_graft": m_pol_flip,
            "target_10": m_pol_10,
            "cue_train": [1.0 if (i % G == 0) else (-1.0 if (i % G == G - 1) else 0.0) for i in range(N)],
            "cue_graft": [-1.0 if (i % G == 0) else (1.0 if (i % G == G - 1) else 0.0) for i in range(N)],
            "cue_10": [1.0 if (i % 10 == 0) else (-1.0 if (i % 10 == 9) else 0.0) for i in range(100)],
            "k_theory": 8.0,
            "label": "Head-Tail",
        },
        "M_ring": {
            "target": m_ring,
            "target_graft": m_ring,
            "target_10": m_ring_10,
            "cue_train": [1.0 if (i // G in (0, G - 1) or i % G in (0, G - 1)) else 0.0 for i in range(N)],
            "cue_graft": [1.0 if (i // G in (0, G - 1) or i % G in (0, G - 1)) else 0.0 for i in range(N)],
            "cue_10": [1.0 if (i // 10 in (0, 9) or i % 10 in (0, 9)) else 0.0 for i in range(100)],
            "k_theory": 12.0,
            "label": "Core-Shell",
        },
        "M_rand": {
            "target": m_rand,
            "target_graft": m_rand_flip,
            "target_10": None,
            "cue_train": [1.0 if (i % G == 0) else 0.0 for i in range(N)],
            "cue_graft": [1.0 if (i % G == G - 1) else 0.0 for i in range(N)],
            "cue_10": None,
            "k_theory": 36.0,
            "label": "Random Mosaic",
        },
    }


def _forward_and_bptt(
    weights: List[List[float]],
    tiled: bool,
    alive: List[bool],
    cue_vec: List[float],
    target: List[float],
    nbrs: List[List[int]] = NBRS_6,
    steps: int = STEPS,
    compute_grad: bool = True,
) -> Tuple[float, List[float], List[List[float]]]:
    n = len(alive)
    anbrs = [[j for j in nbrs[i] if alive[j]] if alive[i] else [] for i in range(n)]
    inv_deg = [1.0 / len(anbrs[i]) if anbrs[i] else 0.0 for i in range(n)]
    deg_norm = [len(anbrs[i]) / 4.0 for i in range(n)]

    u_hist: List[List[float]] = [[0.0] * n]
    v_hist: List[List[float]] = [[0.0] * n]
    feat_hist: List[List[List[float]]] = []
    tu_hist: List[List[float]] = []
    tv_hist: List[List[float]] = []

    for _t in range(steps):
        u_cur = u_hist[-1]
        v_cur = v_hist[-1]
        u_next = [0.0] * n
        v_next = [0.0] * n
        f_step: List[List[float]] = [[0.0] * N_IN for _ in range(n)]
        tu_step = [0.0] * n
        tv_step = [0.0] * n

        for i in range(n):
            if not alive[i]:
                continue
            ns = anbrs[i]
            idg = inv_deg[i]
            au = sum(u_cur[j] for j in ns) * idg if ns else 0.0
            av = sum(v_cur[j] for j in ns) * idg if ns else 0.0
            fi = [u_cur[i], v_cur[i], au, av, deg_norm[i], cue_vec[i], 1.0]
            f_step[i] = fi
            w = weights[0] if tiled else weights[i]
            zu = (
                w[0] * fi[0] + w[1] * fi[1] + w[2] * fi[2] + w[3] * fi[3]
                + w[4] * fi[4] + w[5] * fi[5] + w[6] * fi[6]
            )
            zv = (
                w[7] * fi[0] + w[8] * fi[1] + w[9] * fi[2] + w[10] * fi[3]
                + w[11] * fi[4] + w[12] * fi[5] + w[13] * fi[6]
            )
            tu = _tanh(zu)
            tv = _tanh(zv)
            tu_step[i] = tu
            tv_step[i] = tv
            u_next[i] = 0.45 * u_cur[i] + 0.55 * tu
            v_next[i] = 0.45 * v_cur[i] + 0.55 * tv

        feat_hist.append(f_step)
        tu_hist.append(tu_step)
        tv_hist.append(tv_step)
        u_hist.append(u_next)
        v_hist.append(v_next)

    u_fin = u_hist[-1]
    alive_cnt = max(1, sum(1 for a in alive if a))
    loss = sum((u_fin[i] - target[i]) ** 2 for i in range(n) if alive[i]) / alive_cnt

    if not compute_grad:
        return loss, u_fin, []

    grads = [[0.0] * P_CELL for _ in range(1 if tiled else n)]
    du = [(2.0 / alive_cnt) * (u_fin[i] - target[i]) if alive[i] else 0.0 for i in range(n)]
    dv = [0.0] * n

    for t in range(steps - 1, -1, -1):
        f_step = feat_hist[t]
        tu_step = tu_hist[t]
        tv_step = tv_hist[t]
        du_prev = [0.0] * n
        dv_prev = [0.0] * n

        for i in range(n):
            if not alive[i]:
                continue
            fi = f_step[i]
            w = weights[0] if tiled else weights[i]
            g_arr = grads[0] if tiled else grads[i]

            d_zu = du[i] * 0.55 * (1.0 - tu_step[i] * tu_step[i])
            d_zv = dv[i] * 0.55 * (1.0 - tv_step[i] * tv_step[i])

            for k in range(N_IN):
                g_arr[k] += d_zu * fi[k]
                g_arr[7 + k] += d_zv * fi[k]

            du_prev[i] += 0.45 * du[i] + d_zu * w[0] + d_zv * w[7]
            dv_prev[i] += 0.45 * dv[i] + d_zu * w[1] + d_zv * w[8]

            ns = anbrs[i]
            if ns:
                idg = inv_deg[i]
                g_au = (d_zu * w[2] + d_zv * w[9]) * idg
                g_av = (d_zu * w[3] + d_zv * w[10]) * idg
                for j in ns:
                    du_prev[j] += g_au
                    dv_prev[j] += g_av

        du, dv = du_prev, dv_prev

    return loss, u_fin, grads


def _quantize_4bit(weights: List[List[float]]) -> List[List[int]]:
    """Symmetric 4-bit signed quantization (levels -7..+7 mapped into 0..14, exact 0 at q=7!)."""
    out = []
    for row in weights:
        qrow = []
        for w in row:
            wc = max(-2.45, min(2.45, w))
            q = int(round(wc / 0.35)) + 7
            qrow.append(max(0, min(14, q)))
        out.append(qrow)
    return out


def _dequantize_4bit(qweights: List[List[int]]) -> List[List[float]]:
    return [[(min(14, q) - 7) * 0.35 for q in row] for row in qweights]


def _corrupt_qweights(qweights: List[List[int]], mu: float, rng: random.Random) -> List[List[int]]:
    out = []
    for row in qweights:
        nrow = []
        for q in row:
            nq = q
            for b in range(BITS_PER_W):
                if rng.random() < mu:
                    nq ^= (1 << b)
            nrow.append(nq)
        out.append(nrow)
    return out


def pattern_r2(u_fin: List[float], target: List[float], alive: List[bool]) -> float:
    xs = [u_fin[i] for i in range(len(alive)) if alive[i]]
    ts = [target[i] for i in range(len(alive)) if alive[i]]
    if not xs:
        return 0.0
    mse = sum((x - t) ** 2 for x, t in zip(xs, ts)) / len(xs)
    tm = sum(ts) / len(ts)
    tvar = sum((t - tm) ** 2 for t in ts) / len(ts)
    if tvar < 1e-6:
        return max(0.0, 1.0 - mse)
    return max(0.0, 1.0 - mse / tvar)


def train_model(tiled: bool, cue_train: List[float], target: List[float], seed: int, epochs: int = 380) -> Tuple[List[List[float]], float]:
    rng = random.Random(seed)
    n_rows = 1 if tiled else N
    weights = [[rng.uniform(-0.4, 0.4) for _ in range(P_CELL)] for _ in range(n_rows)]
    m_adam = [[0.0] * P_CELL for _ in range(n_rows)]
    v_adam = [[0.0] * P_CELL for _ in range(n_rows)]
    lr = 0.08 if tiled else 0.11
    b1, b2, eps = 0.9, 0.999, 1e-8
    alive_full = [True] * N

    best_loss = 1e9
    best_w = [list(r) for r in weights]

    for ep in range(1, epochs + 1):
        loss, _, grads = _forward_and_bptt(weights, tiled, alive_full, cue_train, target, compute_grad=True)
        if loss < best_loss:
            best_loss = loss
            best_w = [list(r) for r in weights]
        b1_c = 1.0 - b1 ** ep
        b2_c = 1.0 - b2 ** ep
        for r_i in range(n_rows):
            wr, gr, mr, vr = weights[r_i], grads[r_i], m_adam[r_i], v_adam[r_i]
            for k in range(P_CELL):
                g = max(-5.0, min(5.0, gr[k])) + 0.0003 * wr[k]
                mr[k] = b1 * mr[k] + (1.0 - b1) * g
                vr[k] = b2 * vr[k] + (1.0 - b2) * g * g
                mh = mr[k] / b1_c
                vh = vr[k] / b2_c
                wr[k] = max(-3.0, min(3.0, wr[k] - lr * mh / (math.sqrt(vh) + eps)))
    return best_w, best_loss


def _run_one_condition(task: Tuple[str, str, Dict[str, Any], int]) -> Dict[str, Any]:
    arch_name, tkey, tinfo, seed = task
    tiled = arch_name == "NCA_TILED"
    target = tinfo["target"]
    cue_train = tinfo["cue_train"]
    k_eff = float((1 if tiled else N) * P_CELL * BITS_PER_W)  # 56b vs 2016b

    # Best of 3 random restarts (standard fair BPTT on intact 6x6 grid only!)
    best_w, best_loss = train_model(tiled, cue_train, target, seed=seed, epochs=380)
    for extra_s in (seed + 77, seed + 193):
        w2, l2 = train_model(tiled, cue_train, target, seed=extra_s, epochs=380)
        if l2 < best_loss:
            best_w, best_loss = w2, l2

    qw = _quantize_4bit(best_w)
    dq_w = _dequantize_4bit(qw)

    # 1) Intact 6x6 accuracy (quantized 4-bit genome)
    alive_full = [True] * N
    _, u_full, _ = _forward_and_bptt(dq_w, tiled, alive_full, cue_train, target, compute_grad=False)
    acc_intact = pattern_r2(u_full, target, alive_full)

    # 2) Zero-shot UNSEEN Organizer-Graft + Permanent 2x2 Hole (NEVER seen during training!)
    #    For M_pol: cue is moved from Left edge -> Right edge + 2x2 center hole!
    #    For M_ring: outer rim cue intact + 2x2 center hole!
    hole_mask = [True] * N
    for dr in (2, 3):
        for dc in (2, 3):
            hole_mask[dr * G + dc] = False
    _, u_graft, _ = _forward_and_bptt(
        dq_w, tiled, hole_mask, tinfo["cue_graft"], tinfo["target_graft"], compute_grad=False
    )
    acc_graft_hole = pattern_r2(u_graft, tinfo["target_graft"], hole_mask)

    # 3) Zero-shot 10x10 Scale-Up (100 cells! Possible ONLY for tiled law, impossible for fixed-address MLP!)
    if tiled and tinfo["target_10"] is not None:
        alive_10 = [True] * 100
        _, u_10, _ = _forward_and_bptt(
            dq_w, True, alive_10, tinfo["cue_10"], tinfo["target_10"], nbrs=NBRS_10, steps=30, compute_grad=False
        )
        acc_scale10 = pattern_r2(u_10, tinfo["target_10"], alive_10)
    else:
        acc_scale10 = 0.0

    # 4) Eigen Copy-Fidelity: 5 noisy generations across mu grid (on intact target!)
    rng = random.Random(seed + 500)
    mu_grid = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
    copy_rows = []
    if acc_intact >= 0.60:
        for mu in mu_grid:
            rets = []
            intact_85 = 0
            for _ in range(24):
                cur_q = qw
                for _g in range(5):
                    cur_q = _corrupt_qweights(cur_q, mu, rng)
                _, u_c, _ = _forward_and_bptt(
                    _dequantize_4bit(cur_q), tiled, alive_full, cue_train, target, compute_grad=False
                )
                sc = pattern_r2(u_c, target, alive_full)
                rets.append(min(1.0, sc / max(0.01, acc_intact)))
                if sc >= 0.85 * acc_intact:
                    intact_85 += 1
            copy_rows.append(
                {
                    "mu": mu,
                    "eta_dimless": round(5.0 * mu * k_eff, 4),
                    "mean_retain": round(sum(rets) / len(rets), 4),
                    "intact_85": round(intact_85 / len(rets), 4),
                }
            )

    return {
        "arch": arch_name,
        "target": tkey,
        "target_label": tinfo["label"],
        "k_target": tinfo["k_theory"],
        "k_eff_bits": k_eff,
        "acc_intact": round(acc_intact, 4),
        "acc_graft_hole": round(acc_graft_hole, 4),
        "acc_scale_10x10": round(acc_scale10, 4),
        "copy_5gen": copy_rows,
    }


def run_neural_sandwich() -> Dict[str, Any]:
    t0 = time.time()
    out_dir = "/Users/rahim/Downloads/control-leverage-probe/out_neural"
    os.makedirs(out_dir, exist_ok=True)
    targets = make_neural_targets()

    tasks = []
    idx = 0
    for tkey, tinfo in targets.items():
        for arch_name in ("NCA_TILED", "MLP_UNSHARED"):
            tasks.append((arch_name, tkey, tinfo, 700 + idx * 23))
            idx += 1

    print(f"Training & probing {len(tasks)} real neural architectures (NCA_TILED 56b vs MLP_UNSHARED 2016b) via BPTT...")
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as pool:
        rows = list(pool.map(_run_one_condition, tasks))

    elapsed = round(time.time() - t0, 2)
    summary = {"elapsed_sec": elapsed, "rows": rows}
    with open(os.path.join(out_dir, "neural_sandwich.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Completed in {elapsed}s.\n")
    print("=" * 90)
    print("REAL NEURAL NETWORKS ON THE SANDWICH BOUND (6x6 -> Unseen Organizer Graft + 2x2 Hole + 10x10)")
    print("=" * 90)
    print(f"  {'Target':<14} {'Arch':<13} {'K_eff':>6} | {'Intact':>7} {'Graft+Hole':>11} {'Scale10x10':>11} | {'5Gen μ=.01 Intact':>17}")
    print("  " + "-" * 86)
    for r in rows:
        c01 = [c["intact_85"] for c in r["copy_5gen"] if abs(c["mu"] - 0.01) < 1e-6]
        c01_s = f"{c01[0]*100:5.1f}%" if c01 else "   n/a"
        print(
            f"  {r['target_label']:<14} {r['arch']:<13} {r['k_eff_bits']:6.0f}b | "
            f"{r['acc_intact']*100:6.1f}% {r['acc_graft_hole']*100:10.1f}% "
            f"{r['acc_scale_10x10']*100:10.1f}% | {c01_s:>17}"
        )

    print("\n" + "=" * 90)
    print("EIGEN COPY-FIDELITY ON TRAINED NEURAL WEIGHTS (5 Noisy Gens: Retain% / Intact>=85%)")
    print("=" * 90)
    for tkey in ("M_pol", "M_ring", "M_rand"):
        sub = [r for r in rows if r["target"] == tkey and r["copy_5gen"]]
        if not sub:
            continue
        print(f"\n  Target: {tkey}")
        mus = [c["mu"] for c in sub[0]["copy_5gen"]]
        print(f"  {'Arch':<13} {'K_eff':>6} | " + " | ".join(f"μ={m:<6}" for m in mus))
        for r in sub:
            vals = " | ".join(f"{c['mean_retain']*100:3.0f}%/{c['intact_85']*100:3.0f}%" for c in r["copy_5gen"])
            print(f"  {r['arch']:<13} {r['k_eff_bits']:6.0f}b | {vals}")
    return summary


if __name__ == "__main__":
    run_neural_sandwich()
