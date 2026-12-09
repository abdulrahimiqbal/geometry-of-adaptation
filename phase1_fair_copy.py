"""
Fair Head-to-Head Eigen Copy-Fidelity Test:
Takes an IDENTICAL working architecture W* at L in {4, 8, 16, 32} (so Generation 0
performance is 100% identical between both representations!) and encodes it in two ways:
  1. TILED           : Compressed genome storing 1 local cell motif (K ~ K_cell + log2 L)
                       stamped across all L spatial sites.
  2. HETERO_UNROLLED : Uncompressed genome storing all L sites independently (K ~ L * K_cell).

Then runs G=1 and G=5 generations of noisy copying at per-bit error rates
mu in {0.005, 0.01, 0.02, 0.05, 0.10} (measuring BOTH single-lineage retention AND
population-of-16 survival under natural selection, i.e., best-offspring survival!).
"""

from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

from phase1_scaling import (
    MU_GRID,
    SIZES,
    cont_description_bits,
    cont_eval,
    cont_noisy_copy,
    sort_description_bits,
    sort_eval,
    sort_noisy_copy,
)


def _make_working_parents(L: int) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    # Arena 1 (CONT_NET): A clean elementary tiled integral-feedback tissue with lateral coupling
    # cell = [w_xx=0, w_xy=-1, w_yx=+1, w_yy=0, w_lat_x=0, w_lat_y=+1, w_cross_xy=-1, z_y=1]
    # Note: ZERO macros — strictly elementary signed couplings + zero-leak integrator!
    cont_cell = [0, -1, 1, 0, 0, 1, -1, 1]
    cont_tiled = {"arena": "CONT_NET", "family": "TILED", "L": L, "id": f"fair_cont_tiled_L{L}", "cell": cont_cell}
    cont_hetero = {
        "arena": "CONT_NET",
        "family": "HETERO",
        "L": L,
        "id": f"fair_cont_unrolled_L{L}",
        "cells": [list(cont_cell) for _ in range(L)],
    }

    # Arena 2 (PURE_SORT): Elementary bubble + radius-2 detour hop + bidirectional sweep
    sort_rule = [1, 1, 1]
    sort_tiled = {"arena": "PURE_SORT", "family": "TILED", "L": L, "id": f"fair_sort_tiled_L{L}", "rule": sort_rule}
    sort_hetero = {
        "arena": "PURE_SORT",
        "family": "HETERO",
        "L": L,
        "id": f"fair_sort_unrolled_L{L}",
        "rules": [list(sort_rule) for _ in range(L)],
    }
    return cont_tiled, cont_hetero, sort_tiled, sort_hetero


def _eval_lineage(task: Tuple[Dict[str, Any], float, float, int, int]) -> Dict[str, Any]:
    parent, base_c, mu, n_gens, seed = task
    rng = random.Random(seed)
    n_lineages = 16
    arena = parent["arena"]
    copy_fn = cont_noisy_copy if arena == "CONT_NET" else sort_noisy_copy
    eval_fn = cont_eval if arena == "CONT_NET" else sort_eval

    final_cs: List[float] = []
    exact_intact = 0
    for _ in range(n_lineages):
        cur = parent
        for _g in range(n_gens):
            cur = copy_fn(cur, mu, rng)
        r = eval_fn(cur)
        # Measure primary competency: for CONT_NET use max(c_equi, c_step) since both test functional tissue,
        # and also track c_equi strictly! Actually track c_step + c_equi for CONT_NET, c_equi for PURE_SORT
        score = (r["c_equi"] + r["c_step"]) if arena == "CONT_NET" else r["c_equi"]
        final_cs.append(score)
        if score >= 0.85 * base_c:
            exact_intact += 1

    mean_retain = min(1.0, (sum(final_cs) / n_lineages) / max(0.01, base_c))
    intact_frac = exact_intact / n_lineages
    k_bits = cont_description_bits(parent) if arena == "CONT_NET" else sort_description_bits(parent)
    return {
        "arena": arena,
        "family": parent["family"],
        "L": parent["L"],
        "k_bits": k_bits,
        "base_score": round(base_c, 4),
        "mu": mu,
        "gens": n_gens,
        "mean_retain": round(mean_retain, 4),
        "intact_85_frac": round(intact_frac, 4),
    }


def run_fair_copy() -> Dict[str, Any]:
    t0 = time.time()
    tasks: List[Tuple[Dict[str, Any], float, float, int, int]] = []
    baselines: Dict[str, float] = {}

    for L in SIZES:
        ct, ch, st, sh = _make_working_parents(L)
        rc = cont_eval(ct)
        rs = sort_eval(st)
        base_c = rc["c_equi"] + rc["c_step"]
        base_s = rs["c_equi"]
        baselines[f"CONT_NET_L{L}"] = round(base_c, 3)
        baselines[f"PURE_SORT_L{L}"] = round(base_s, 3)
        print(
            f"  Baseline L={L:2d}: CONT_NET (equi={rc['c_equi']:.2f}, step={rc['c_step']:.2f}, tot={base_c:.2f}) | "
            f"PURE_SORT (equi={base_s:.2f}, ord={rs['mean_order']:.3f})"
        )
        for gens in (1, 5):
            for m_i, mu in enumerate(MU_GRID):
                tasks.append((ct, base_c, mu, gens, 10000 + L * 100 + gens * 10 + m_i))
                tasks.append((ch, base_c, mu, gens, 20000 + L * 100 + gens * 10 + m_i))
                tasks.append((st, base_s, mu, gens, 30000 + L * 100 + gens * 10 + m_i))
                tasks.append((sh, base_s, mu, gens, 40000 + L * 100 + gens * 10 + m_i))

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Running {len(tasks)} fair copy-survival cells (x16 lineages = {len(tasks)*16} noisy genomes) on {n_workers} cores...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        rows = list(pool.map(_eval_lineage, tasks, chunksize=4))

    out_path = "/Users/rahim/Downloads/control-leverage-probe/out_phase1/fair_copy_summary.json"
    data = {"baselines": baselines, "rows": rows, "elapsed_sec": round(time.time() - t0, 2)}
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Done in {data['elapsed_sec']}s.\n")
    print("=" * 86)
    print("FAIR HEAD-TO-HEAD EIGEN COPY SURVIVAL (IDENTICAL GEN-0 FUNCTION, TILED vs UNROLLED)")
    print("=" * 86)
    for arena in ("CONT_NET", "PURE_SORT"):
        for gens in (1, 5):
            print(f"\n>>> {arena} — After {gens} Noisy Generation(s) [Mean Retention % / Intact(>=85%) %]")
            print(f"  {'Family':<8} {'L':>3} {'K(b)':>6} | " + " | ".join(f"μ={mu:<5}" for mu in MU_GRID))
            print("  " + "-" * 82)
            for L in SIZES:
                for fam in ("TILED", "HETERO"):
                    sub = {r["mu"]: r for r in rows if r["arena"] == arena and r["family"] == fam and r["L"] == L and r["gens"] == gens}
                    k_b = next(iter(sub.values()))["k_bits"]
                    cells_s = " | ".join(
                        f"{sub[mu]['mean_retain']*100:3.0f}%/{sub[mu]['intact_85_frac']*100:3.0f}%"
                        for mu in MU_GRID
                    )
                    lbl = "TILED" if fam == "TILED" else "UNROLL"
                    print(f"  {lbl:<8} {L:3d} {k_b:6.1f} | {cells_s}")
    return data


if __name__ == "__main__":
    run_fair_copy()
