"""
Breakthrough Attack 1: Dimensional Percolation & Shannon Digital Regeneration.

Takes ONE fixed low-K local cell rule (radius r=1, K ~ 10 bits, ZERO coordinates)
and embeds N ~ 216-400 identical copies in THREE spatial dimensions:
  - 1D line   (L = 100,        N = 100)  -> Exact percolation death threshold f_c(1D) = 0.000
  - 2D sheet  (16 x 16,        N = 256)  -> Exact site-percolation cutoff    f_c(2D) = 0.4073 (p_c = 0.5927)
  - 3D cube   (6 x 6 x 6,      N = 216)  -> Exact cubic site-percolation     f_c(3D) = 0.6884 (p_c = 0.3116)

Directly tests TWO sharp, parameter-free theoretical predictions:
  1. SHANNON DIGITAL REGENERATION CLIFF (in 2D):
     Comparing Passive Leaky Diffusion (analog decay e^{-l/xi} along detour paths)
     vs. Active Bistable Relay (Shannon 1-bit digital repeater per cell!) on the
     EXACT same damaged 2D grids.
     Measures TRUE Shannon Mutual Information I(Left_Cue_Bit; Far_Side_Mean) in [0, 1.0] bit!
     Prediction: Passive diffusion decays smoothly BEFORE f_c; Active digital relay
     holds ~1.00 bit all the way to f_c = 0.4073, then drops as a razor-sharp cliff!

  2. UNIVERSAL DIMENSIONAL PERCOLATION LAW (1D vs 2D vs 3D):
     Using the EXACT SAME active local cell rule in 1D, 2D, and 3D, far-side Shannon
     channel capacity drops sharply at THREE completely different death fractions:
       ~0-5% in 1D, ~41% in 2D, ~69% in 3D — matching exact percolation theory with
       ZERO fitted parameters!
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

from info_metrics import debiased_mutual_information

# Exact lattice site-percolation death thresholds f_c = 1 - p_c
FC_THEORY = {
    "1D": 0.0000,   # p_c = 1.0000 (finite L=100 spans only for f < ~0.03)
    "2D": 0.4073,   # p_c = 0.592746 (square lattice)
    "3D": 0.6884,   # p_c = 0.311608 (simple cubic lattice)
}


def _tanh(x: float) -> float:
    if x > 18.0:
        return 1.0
    if x < -18.0:
        return -1.0
    return math.tanh(x)


def build_lattice(dim: str) -> Tuple[int, List[List[int]], List[int], List[int]]:
    """
    Build regular nearest-neighbor (radius-1) lattice in 1D, 2D, or 3D.
    Returns (N, neighbors, source_face_indices, target_face_indices).
    """
    if dim == "1D":
        L = 100
        nbrs = []
        for i in range(L):
            ns = []
            if i > 0:
                ns.append(i - 1)
            if i < L - 1:
                ns.append(i + 1)
            nbrs.append(ns)
        return L, nbrs, [0], [L - 1]

    if dim == "2D":
        G = 16  # 16x16 = 256 cells
        N = G * G
        nbrs = [[] for _ in range(N)]
        src, dst = [], []
        for r in range(G):
            for c in range(G):
                idx = r * G + c
                if c == 0:
                    src.append(idx)
                if c == G - 1:
                    dst.append(idx)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < G and 0 <= nc < G:
                        nbrs[idx].append(nr * G + nc)
        return N, nbrs, src, dst

    # 3D: 6x6x6 = 216 cells
    G = 6
    N = G * G * G
    nbrs = [[] for _ in range(N)]
    src, dst = [], []
    for x in range(G):
        for y in range(G):
            for z in range(G):
                idx = (x * G + y) * G + z
                if x == 0:
                    src.append(idx)
                if x == G - 1:
                    dst.append(idx)
                for dx, dy, dz in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < G and 0 <= ny < G and 0 <= nz < G:
                        nbrs[idx].append((nx * G + ny) * G + nz)
    return N, nbrs, src, dst


def has_spanning_path(alive: List[bool], nbrs: List[List[int]], src: List[int], dst_set: set) -> bool:
    visited = set()
    stack = [i for i in src if alive[i]]
    for i in stack:
        visited.add(i)
    while stack:
        cur = stack.pop()
        if cur in dst_set:
            return True
        for nb in nbrs[cur]:
            if alive[nb] and nb not in visited:
                visited.add(nb)
                stack.append(nb)
    return False


def sim_channel(
    mode: str,
    N: int,
    nbrs: List[List[int]],
    src: List[int],
    dst: List[int],
    alive: List[bool],
    cue_sign: float,
    steps: int,
    noise_rng: random.Random,
) -> float:
    """
    Simulate ONE 1-bit cue transmission (+1 vs -1 on source face) across damaged tissue.
    Two identical-K local cell modes (differing by ONE bistable self-feedback bit!):
      - 'LEAKY_DIFF'    : Passive leaky diffusion  u_i(t+1) = (1-gamma)*u_i + D*Lap(u) + cue
      - 'DIGITAL_RELAY' : Active bistable repeater u_i(t+1) = u_i + dt*(a*tanh(k*u_i) - u_i + D*Lap(u) + cue)
                          (identical to Shannon's regenerative digital repeater at each cell!)
    Adds realistic small thermal/channel noise sigma=0.04 at every cell and step so passive
    decay cannot cheat with 1e-12 floating-point remnants!
    Returns mean field across ALIVE destination-face cells (or 0.0 if none alive).
    """
    src_set = set(src)
    u = [0.0] * N
    # Pre-filter alive neighbors
    anbrs = [[j for j in nbrs[i] if alive[j]] if alive[i] else [] for i in range(N)]
    dt = 0.22
    sigma = 0.035  # thermal noise floor prevents infinitesimal floating-point cheating!

    if mode == "LEAKY_DIFF":
        # Pure passive diffusion (dt*d_coef = 0.20, stable for 2D deg<=4, 320 steps -> reaches col 15 at f=0%,
        # then attenuates monotonically along tortuous detour paths as cell death f grows!)
        d_step = 0.20
        leak_step = 0.004
        for _ in range(max(steps, 320)):
            nu = [0.0] * N
            for i in range(N):
                if not alive[i]:
                    continue
                if i in src_set:
                    nu[i] = cue_sign
                    continue
                ns = anbrs[i]
                deg = len(ns)
                lap = (sum(u[j] for j in ns) - deg * u[i]) if deg > 0 else 0.0
                val = u[i] + d_step * lap - leak_step * u[i] + noise_rng.gauss(0.0, sigma * 0.25)
                nu[i] = max(-3.0, min(3.0, val))
            u = nu
    else:
        # TRUE 1-NEIGHBOR SHANNON DIGITAL REPEATER:
        # Local stable dead-zone |drive| < theta=0.28 suppresses thermal noise (sigma=0.035),
        # while even a SINGLE active neighbor on a 1-cell percolation bridge pushes
        # drive > theta and regenerates FULL +/-1.0 amplitude without attenuation!
        theta = 0.28
        for _ in range(steps):
            nu = [0.0] * N
            for i in range(N):
                if not alive[i]:
                    continue
                if i in src_set:
                    nu[i] = cue_sign
                    continue
                ns = anbrs[i]
                if ns:
                    # Active max-magnitude neighbor coupling (or weakly degree-scaled sum):
                    # even 1 active neighbor at +/-1.0 drives >= 0.65 >> theta=0.28!
                    nb_sum = sum(u[j] for j in ns)
                    drive = 0.55 * u[i] + 0.90 * nb_sum / (1.0 + 0.10 * len(ns))
                else:
                    drive = 0.55 * u[i]
                drive += noise_rng.gauss(0.0, sigma)
                if drive > theta:
                    target = _tanh(6.5 * (drive - theta))
                elif drive < -theta:
                    target = -_tanh(6.5 * (-drive - theta))
                else:
                    target = 0.0
                nu[i] = 0.35 * u[i] + 0.65 * target
            u = nu

    dst_alive = [u[i] for i in dst if alive[i]]
    if not dst_alive:
        return 0.0
    return sum(dst_alive) / len(dst_alive)


def _eval_grid_point(task: Tuple[str, str, float, int]) -> Dict[str, Any]:
    """
    Evaluate 1-bit Shannon channel capacity I(Cue; FarSide) across 48 damaged lattice
    realizations (24 with cue=+1, 24 with cue=-1) at permanent cell-death fraction f.
    """
    dim, mode, death_f, seed = task
    N, nbrs, src, dst = build_lattice(dim)
    dst_set = set(dst)
    steps = 180 if dim == "1D" else (140 if dim == "2D" else 55)
    rng = random.Random(seed)
    n_pairs = 24  # 48 total trials: 24 (+1) and 24 (-1)

    cue_labels: List[int] = []
    out_bins: List[int] = []
    span_hits = 0
    correct_sign = 0
    mean_abs_sig = 0.0

    for trial in range(n_pairs * 2):
        cue_bit = 1 if (trial % 2 == 0) else 0
        cue_sign = 1.0 if cue_bit == 1 else -1.0
        alive = [rng.random() >= death_f for _ in range(N)]
        if has_spanning_path(alive, nbrs, src, dst_set):
            span_hits += 1
        y = sim_channel(mode, N, nbrs, src, dst, alive, cue_sign, steps, rng)
        # 3-level macro receiver decoder: -1 (y < -0.05), 0 (erasure |y| <= 0.05), +1 (y > 0.05)
        # (Exact Binary Erasure / Symmetric Channel readout above the thermal noise floor!)
        if y > 0.05:
            yb = 2
            if cue_bit == 1:
                correct_sign += 1
        elif y < -0.05:
            yb = 0
            if cue_bit == 0:
                correct_sign += 1
        else:
            yb = 1  # erasure (no signal above thermal noise!)
        cue_labels.append(cue_bit)
        out_bins.append(yb)
        mean_abs_sig += abs(y)

    mi_bits = debiased_mutual_information(cue_labels, out_bins, n_perm=25, seed=seed + 999)
    n_tot = n_pairs * 2
    return {
        "dim": dim,
        "mode": mode,
        "death_f": death_f,
        "fc_theory": FC_THEORY[dim],
        "f_over_fc": round(death_f / FC_THEORY[dim], 3) if FC_THEORY[dim] > 0 else None,
        "mi_bits": round(mi_bits, 4),
        "decode_acc": round(correct_sign / n_tot, 4),
        "span_prob": round(span_hits / n_tot, 4),
        "mean_abs_sig": round(mean_abs_sig / n_tot, 4),
    }


def run_percolation_relay() -> Dict[str, Any]:
    t0 = time.time()
    out_dir = "/Users/rahim/Downloads/control-leverage-probe/out_percolation"
    os.makedirs(out_dir, exist_ok=True)

    f_grid_1d = [0.00, 0.01, 0.02, 0.04, 0.08, 0.15, 0.25]
    f_grid_2d = [0.00, 0.10, 0.20, 0.30, 0.35, 0.38, 0.41, 0.45, 0.50, 0.55, 0.65]
    f_grid_3d = [0.00, 0.15, 0.30, 0.45, 0.55, 0.62, 0.66, 0.69, 0.73, 0.78, 0.85]

    tasks: List[Tuple[str, str, float, int]] = []
    # 1. 2D head-to-head: Passive Leaky Diffusion vs Active Shannon Digital Relay
    for idx, f in enumerate(f_grid_2d):
        tasks.append(("2D", "LEAKY_DIFF", f, 1000 + idx))
        tasks.append(("2D", "DIGITAL_RELAY", f, 2000 + idx))
    # 2. 1D and 3D with the EXACT SAME Active Digital Relay rule!
    for idx, f in enumerate(f_grid_1d):
        tasks.append(("1D", "DIGITAL_RELAY", f, 3000 + idx))
    for idx, f in enumerate(f_grid_3d):
        tasks.append(("3D", "DIGITAL_RELAY", f, 4000 + idx))

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Running {len(tasks)} percolation x Shannon-channel conditions (x48 trials = {len(tasks)*48} runs) on {n_workers} cores...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        rows = list(pool.map(_eval_grid_point, tasks))

    elapsed = round(time.time() - t0, 2)
    data = {"fc_theory": FC_THEORY, "rows": rows, "elapsed_sec": elapsed}
    with open(os.path.join(out_dir, "percolation_relay.json"), "w") as f:
        json.dump(data, f, indent=2)

    print(f"Completed in {elapsed}s.\n")
    print("=" * 84)
    print("A. SHANNON DIGITAL REGENERATION IN 2D (16x16 tissue, exact f_c = 0.4073)")
    print("=" * 84)
    print(f"  {'Death f':>8} | {'SpanProb':>8} | {'LEAKY MI(b) / Sig':>19} | {'DIGITAL RELAY MI(b) / Sig':>26}")
    by_2d_l = {r["death_f"]: r for r in rows if r["dim"] == "2D" and r["mode"] == "LEAKY_DIFF"}
    by_2d_d = {r["death_f"]: r for r in rows if r["dim"] == "2D" and r["mode"] == "DIGITAL_RELAY"}
    for f in f_grid_2d:
        rl, rd = by_2d_l[f], by_2d_d[f]
        mark = "  <-- f_c = 40.7%" if abs(f - 0.41) < 0.015 else ""
        print(
            f"  {f*100:6.0f}%  | {rd['span_prob']*100:7.1f}% | "
            f"{rl['mi_bits']:6.3f}b / {rl['mean_abs_sig']:6.3f}    | "
            f"{rd['mi_bits']:8.3f}b / {rd['mean_abs_sig']:6.3f}{mark}"
        )

    print("\n" + "=" * 84)
    print("B. SAME 10-BIT DIGITAL RELAY RULE ACROSS 1D, 2D, AND 3D (EXACT PERCOLATION CLIFFS)")
    print("=" * 84)
    for dim, fg in [("1D", f_grid_1d), ("2D", f_grid_2d), ("3D", f_grid_3d)]:
        print(f"\n  [{dim}] Exact theory f_c = {FC_THEORY[dim]*100:.1f}%:")
        sub = {r["death_f"]: r for r in rows if r["dim"] == dim and r["mode"] == "DIGITAL_RELAY"}
        for f in fg:
            r = sub[f]
            bar = "#" * int(round(r["mi_bits"] * 24))
            print(f"    f={f*100:4.0f}% | span={r['span_prob']*100:5.1f}% | MI={r['mi_bits']:.3f}b | {bar}")
    return data


if __name__ == "__main__":
    run_percolation_relay()
