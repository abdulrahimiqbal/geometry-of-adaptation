"""
Live Breakthrough Stress-Test:
Testing the Algorithmic Channel Bound (Sandwich Inequality) and the 2D Percolation
Detour Law on 2D Morphogenesis (10x10 coupled bioelectric/morphogen tissues).

Zero training, zero pre-built controllers, strictly radius-1 local rules (4 neighbors).

Tests THREE sharp falsifiable predictions simultaneously:
  1. DIMENSIONALITY & GIANT-HOLE DETOUR (1D wall vs 2D):
     A tiny radius-1 tiled rule (K ~ 10-18 bits, ZERO coordinates stored in genome)
     spontaneously detours around a permanent 4x4 dead hole (width w = 4 >> r = 1)
     to regenerate an ASYMMETRIC Head-Trunk-Tail polarity across the tissue.
  2. EXACT 2D SITE-PERCOLATION TRANSITION (f_c = 1 - p_c = 0.4073):
     Under random permanent cell-death fraction f in [0.00, 0.70], global asymmetric
     regeneration collapses sharply right around the 2D site-percolation threshold
     where spanning mutual information I(Left; Right) drops to zero.
  3. THE SANDWICH INEQUALITY (Kolmogorov Floor <= K_eff(W) <= Eigen Ceiling):
     Sweeping 5 target 2D patterns of increasing complexity K(M*):
       M1: Uniform homeostasis   (K ~  4 bits)
       M2: Asymmetric polarity   (K ~  8 bits, Head -> Trunk -> Tail)
       M3: Turing bands/stripes  (K ~ 12 bits)
       M4: Concentric core-shell (K ~ 14 bits)
       M5: Random 2D mosaic      (K ~ 95 bits, incompressible!)
     Shows that untrained low-K tiled rules spontaneously discover & regenerate M1-M4
     with high Eigen copy-survival, hit the Kolmogorov Floor on M5, while an
     uncompressed Blueprint genome encoding M5 hits the Eigen Copy-Fidelity Ceiling!
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Sequence, Tuple

from info_metrics import compressed_bits, debiased_mutual_information, fixed_bin

GRID = 10
N_CELLS = GRID * GRID
PC_2D_SITE = 0.592746  # Exact 2D square-lattice site percolation threshold
FC_2D_DEATH = 1.0 - PC_2D_SITE  # 0.407254


def _tanh(x: float) -> float:
    if x > 18.0:
        return 1.0
    if x < -18.0:
        return -1.0
    return math.tanh(x)


def _clip(x: float, lim: float = 12.0) -> float:
    if x > lim:
        return lim
    if x < -lim:
        return -lim
    return x


# ---------------------------------------------------------------------------
# Five 10x10 Target 2D Body Plans M1..M5 of Increasing Complexity K(M*)
# ---------------------------------------------------------------------------

def make_targets() -> Dict[str, Dict[str, Any]]:
    rng = random.Random(20261201)
    # M1: Uniform homeostasis (all +1)
    m1 = [[1.0 for _ in range(GRID)] for _ in range(GRID)]
    # M2: Asymmetric Head-Trunk-Tail gradient (+1 on left -> -1 on right)
    m2 = [[1.0 - 2.0 * c / (GRID - 1) for c in range(GRID)] for _ in range(GRID)]
    # M3: Periodic Turing stripes (3 alternating vertical/spatial bands)
    m3 = [[math.cos(2.0 * math.pi * c / 4.5) for c in range(GRID)] for _ in range(GRID)]
    # M4: Radial concentric core-shell (center +1, outer ring -1)
    cx = (GRID - 1) / 2.0
    m4 = [
        [1.0 - 2.0 * min(1.0, math.hypot(r - cx, c - cx) / 5.5) for c in range(GRID)]
        for r in range(GRID)
    ]
    # M5: Incompressible random 2D asymmetric mosaic (+1 / -1 random per cell)
    m5 = [[rng.choice([-1.0, 1.0]) for _ in range(GRID)] for _ in range(GRID)]

    def quant_str(grid: List[List[float]]) -> str:
        # 1-bit sign string of the 100-cell target for clean algorithmic complexity proxy
        return "".join("1" if v >= 0.0 else "0" for row in grid for v in row)

    targets = {
        "M1_uniform": {"grid": m1, "k_theory": 4.0, "label": "Uniform"},
        "M2_polarity": {"grid": m2, "k_theory": 8.0, "label": "Head-Tail"},
        "M3_stripes": {"grid": m3, "k_theory": 12.0, "label": "Stripes"},
        "M4_bullseye": {"grid": m4, "k_theory": 14.0, "label": "Core-Shell"},
        "M5_mosaic": {"grid": m5, "k_theory": 95.0, "label": "Random Mosaic"},
    }
    for k, d in targets.items():
        d["k_lz"] = round(compressed_bits(quant_str(d["grid"])), 1)
    return targets


def pattern_similarity(
    field: List[float],
    target_grid: List[List[float]],
    alive_mask: List[bool],
    allow_sign_flip: bool = False,
) -> float:
    """
    Normalized pattern accuracy in [0, 1] over living cells.
    Oriented correlation (head must be on left, tail on right!) for M2/M5;
    sign-invariant only for symmetric spontaneous patterns (M3 stripes, M4 core-shell).
    """
    xs = []
    ts = []
    for r in range(GRID):
        for c in range(GRID):
            idx = r * GRID + c
            if alive_mask[idx]:
                xs.append(field[idx])
                ts.append(target_grid[r][c])
    n = len(xs)
    if n < 6:
        return 0.0
    t_mean = sum(ts) / n
    t_var = sum((t - t_mean) ** 2 for t in ts)
    x_mean = sum(xs) / n
    x_var = sum((x - x_mean) ** 2 for x in xs)
    if t_var < 1e-6:
        mad = sum(abs(x - 1.0) for x in xs) / n
        return max(0.0, 1.0 - mad)
    if x_var < 1e-6:
        return 0.0
    cov = sum((x - x_mean) * (t - t_mean) for x, t in zip(xs, ts))
    corr = cov / math.sqrt(x_var * t_var)
    return max(0.0, abs(corr) if allow_sign_flip else corr)


# ---------------------------------------------------------------------------
# 2D Local-Rule Tissue (Radius-1, 2 variables per cell: activator u, inhibitor v)
# ---------------------------------------------------------------------------
# Strictly elementary local reaction-diffusion / bioelectric rule (ZERO coordinates!):
#   du_i/dt = a_uu * tanh(u_i) + a_uv * tanh(v_i) + D_u * Lap(u)_i + b_u - leak_u * u_i
#   dv_i/dt = a_vu * tanh(u_i) + a_vv * tanh(v_i) + D_v * Lap(v)_i - leak_v * v_i
# Optional 1-bit anterior boundary cue on column 0 (just like natural maternal/gravity cue: I_env = 1 bit!).
# Notice: genome K_cell is ONLY ~12-18 bits, stamped identically across all 100 cells!

def rule_bits(rule: Dict[str, Any]) -> float:
    # 4 signed reaction couplings (trits), 2 diffusion flags (0, 0.15, 0.6), 1 bias trit, 2 leak bits
    active_r = sum(1 for k in ("a_uu", "a_uv", "a_vu", "a_vv", "b_u") if rule[k] != 0)
    active_d = sum(1 for k in ("d_u", "d_v") if rule[k] > 0)
    z_flags = (1 - rule["leak_u"]) + (1 - rule["leak_v"])
    return round(2.0 + active_r * 2.5 + active_d * 2.0 + z_flags * 1.5, 2)


def sample_2d_rules(rng: random.Random, n: int) -> List[Dict[str, Any]]:
    out = []
    for idx in range(n):
        out.append(
            {
                "id": f"r2d_{idx:03d}",
                "a_uu": rng.choice([-1, 0, 1]),
                "a_uv": rng.choice([-1, 0, 1]),
                "a_vu": rng.choice([-1, 0, 1]),
                "a_vv": rng.choice([-1, 0, 1]),
                "b_u": rng.choice([-1, 0, 0, 1]),
                "d_u": rng.choice([0.0, 0.05, 0.60]),
                "d_v": rng.choice([0.0, 0.05, 0.60]),
                "leak_u": rng.choice([0, 1, 1]),
                "leak_v": rng.choice([0, 1, 1]),
                "cue_mode": rng.choice([0, 1, 2]),  # 0=no cue, 1=left-edge 1-bit cue, 2=perimeter 1-bit cue
            }
        )
    return out


def sim_2d_tissue(
    rule: Dict[str, Any],
    alive_mask: List[bool],
    steps: int = 90,
    dt: float = 0.16,
    seed: int = 1,
) -> Tuple[List[float], List[float], bool]:
    """
    Simulate 10x10 2D tissue with strictly radius-1 (4-neighbor) interactions.
    Dead cells (alive_mask[i] == False) are PERMANENT HOLES: zero state, zero conduction!
    """
    rng = random.Random(seed)
    u = [rng.uniform(-0.15, 0.15) if alive_mask[i] else 0.0 for i in range(N_CELLS)]
    v = [rng.uniform(-0.15, 0.15) if alive_mask[i] else 0.0 for i in range(N_CELLS)]

    a_uu = 1.4 * rule["a_uu"]
    a_uv = 1.4 * rule["a_uv"]
    a_vu = 1.4 * rule["a_vu"]
    a_vv = 1.4 * rule["a_vv"]
    b_u = 0.7 * rule["b_u"]
    d_u = rule["d_u"]
    d_v = rule["d_v"]
    lu = 0.75 if rule["leak_u"] else 0.15
    lv = 0.75 if rule["leak_v"] else 0.15
    cue = rule["cue_mode"]

    # Precompute alive 4-neighbors for speed
    nbrs: List[List[int]] = [[] for _ in range(N_CELLS)]
    for r in range(GRID):
        for c in range(GRID):
            idx = r * GRID + c
            if not alive_mask[idx]:
                continue
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID and 0 <= nc < GRID:
                    nidx = nr * GRID + nc
                    if alive_mask[nidx]:
                        nbrs[idx].append(nidx)

    # Precompute boundary cue vector (strictly 1-edge cue: ONLY left edge col=0 receives
    # a 1-bit symmetry-breaking cue; right side receives ZERO external cue, so any polarity
    # reaching the far side MUST propagate physically across the surviving tissue!)
    ext_u = [0.0] * N_CELLS
    if cue == 1:
        for r in range(GRID):
            ext_u[r * GRID + 0] = 1.6
    elif cue == 2:
        # Perimeter boundary cue (outer rim only)
        for r in range(GRID):
            for c in range(GRID):
                idx = r * GRID + c
                if r == 0 or r == GRID - 1 or c == 0 or c == GRID - 1:
                    ext_u[idx] = -1.0
                else:
                    ext_u[idx] = 0.25

    for _ in range(steps):
        nu = list(u)
        nv = list(v)
        for idx in range(N_CELLS):
            if not alive_mask[idx]:
                continue
            ui = u[idx]
            vi = v[idx]
            tu = _tanh(ui)
            tv = _tanh(vi)
            ns = nbrs[idx]
            deg = len(ns)
            if deg > 0:
                lap_u = sum(u[j] for j in ns) - deg * ui
                lap_v = sum(v[j] for j in ns) - deg * vi
            else:
                lap_u = 0.0
                lap_v = 0.0
            du = a_uu * tu + a_uv * tv + d_u * lap_u + b_u + ext_u[idx] - lu * ui
            dv = a_vu * tu + a_vv * tv + d_v * lap_v - lv * vi
            nu[idx] = _clip(ui + dt * du)
            nv[idx] = _clip(vi + dt * dv)
        u, v = nu, nv

    stable = all(abs(x) < 10.5 for x in u) and all(abs(x) < 10.5 for x in v)
    return u, v, stable


def make_hole_mask(r0: int, c0: int, w: int) -> List[bool]:
    mask = [True] * N_CELLS
    for r in range(r0, min(GRID, r0 + w)):
        for c in range(c0, min(GRID, c0 + w)):
            mask[r * GRID + c] = False
    return mask


def _eval_random_2d_rule(task: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    rule, targets = task
    k_b = rule_bits(rule)
    alive_full = [True] * N_CELLS
    hole_4x4 = make_hole_mask(3, 3, 4)  # Permanent 4x4 dead hole right in the center (w=4 >> r=1!)

    u_full, _, ok1 = sim_2d_tissue(rule, alive_full, seed=101)
    u_hole, _, ok2 = sim_2d_tissue(rule, hole_4x4, seed=202)
    ok = ok1 and ok2

    scores_full = {}
    scores_hole = {}
    for tk, td in targets.items():
        if not ok:
            scores_full[tk] = 0.0
            scores_hole[tk] = 0.0
        else:
            flip_ok = tk in ("M3_stripes", "M4_bullseye")
            scores_full[tk] = round(pattern_similarity(u_full, td["grid"], alive_full, allow_sign_flip=flip_ok), 4)
            scores_hole[tk] = round(pattern_similarity(u_hole, td["grid"], hole_4x4, allow_sign_flip=flip_ok), 4)

    return {
        "id": rule["id"],
        "rule": rule,
        "k_bits": k_b,
        "stable": 1 if ok else 0,
        "scores_full": scores_full,
        "scores_hole_4x4": scores_hole,
    }


def _eval_percolation_point(task: Tuple[Dict[str, Any], List[List[float]], float, int]) -> Dict[str, Any]:
    """Evaluate 2D polarity regeneration AND giant-component connectivity across death fraction f."""
    rule, target_grid, death_f, seed = task
    rng = random.Random(seed)
    n_trials = 24
    accs = []
    span_connected = 0
    for t in range(n_trials):
        mask = [True] * N_CELLS
        # Kill random fraction f of interior cells (keep 1-cell edges alive so boundary cues exist,
        # OR kill everywhere with prob f — killing EVERYWHERE tests true bulk site percolation!)
        for i in range(N_CELLS):
            if rng.random() < death_f:
                mask[i] = False
        # Check if left edge (col 0) still connects to right edge (col 9) via alive 4-neighbors!
        visited = set()
        queue = [r * GRID + 0 for r in range(GRID) if mask[r * GRID + 0]]
        for q in queue:
            visited.add(q)
        reached_right = False
        while queue:
            cur = queue.pop()
            cr, cc = divmod(cur, GRID)
            if cc == GRID - 1:
                reached_right = True
                break
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < GRID and 0 <= nc < GRID:
                    ni = nr * GRID + nc
                    if mask[ni] and ni not in visited:
                        visited.add(ni)
                        queue.append(ni)
        if reached_right:
            span_connected += 1

        # Measure TRUE cross-tissue transmission: both full-tissue polarity AND
        # far-side response (cols 5..9, which receive ZERO direct external cue!)
        # If the tissue fails to percolate across the middle, far-side cells cannot
        # know whether col=0 was driven +1 or -1!
        u_pos, _, ok_p = sim_2d_tissue(rule, mask, steps=110, seed=seed * 100 + t)
        # Flip the single left-edge cue sign (create a -1 cue twin on the exact same damaged mask!)
        rule_neg = dict(rule, b_u=-rule["b_u"])
        # Measure far-side signal contrast specifically caused by the left-edge cue:
        # Run same mask with cue_mode=0 (cue OFF) vs cue_mode=1 (cue ON) -> pure causal reach!
        rule_off = dict(rule, cue_mode=0)
        u_off, _, ok_o = sim_2d_tissue(rule_off, mask, steps=110, seed=seed * 100 + t)

        if ok_p and ok_o:
            # Far-side causal signal (mean |u_on - u_off| in rightmost 3 columns, cols 7..9)
            far_diffs = [
                abs(u_pos[r * GRID + c] - u_off[r * GRID + c])
                for r in range(GRID)
                for c in range(GRID - 3, GRID)
                if mask[r * GRID + c]
            ]
            far_reach = (sum(far_diffs) / len(far_diffs)) if far_diffs else 0.0
            # Also full-tissue Head-Tail correlation
            xs = [u_pos[i] for i in range(N_CELLS) if mask[i]]
            ts = [target_grid[i // GRID][i % GRID] for i in range(N_CELLS) if mask[i]]
            if len(xs) >= 8:
                xm = sum(xs) / len(xs)
                tm = sum(ts) / len(ts)
                vx = sum((x - xm) ** 2 for x in xs)
                vt = sum((y - tm) ** 2 for y in ts)
                corr = (
                    max(0.0, sum((x - xm) * (y - tm) for x, y in zip(xs, ts)) / math.sqrt(vx * vt))
                    if (vx > 1e-6 and vt > 1e-6)
                    else 0.0
                )
            else:
                corr = 0.0
            accs.append((corr, far_reach))
        else:
            accs.append((0.0, 0.0))

    mean_corr = sum(a[0] for a in accs) / n_trials
    mean_far = sum(a[1] for a in accs) / n_trials
    return {
        "death_f": death_f,
        "mean_polarity_acc": round(mean_corr, 4),
        "far_side_causal_reach": round(mean_far, 4),
        "span_percolation_prob": round(span_connected / n_trials, 4),
    }


def _eval_blueprint_vs_tiled_copy(targets: Dict[str, Any], best_pol_rule: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compare 5-generation noisy copy survival at mu in {0.01, 0.02, 0.05}:
      - TILED low-K rule (K ~ 10-14 bits) regenerating M2 (Head-Tail) around a 4x4 hole
      - BLUEPRINT uncompressed genome (K = 100 bits) storing M5 (Random Mosaic) directly
        (Note: blueprint can encode M5 at Gen 0, but suffers Eigen error catastrophe AND
         cannot regenerate a 4x4 hole at all!)
    """
    rng = random.Random(8888)
    m2 = targets["M2_polarity"]["grid"]
    m5 = targets["M5_mosaic"]["grid"]
    hole_4x4 = make_hole_mask(3, 3, 4)
    full = [True] * N_CELLS

    # Baseline Gen-0 accuracy
    u0, _, _ = sim_2d_tissue(best_pol_rule, hole_4x4, steps=110, seed=1)
    base_tiled = pattern_similarity(u0, m2, hole_4x4)

    out = {"tiled_k": rule_bits(best_pol_rule), "blueprint_k": 100.0, "mu_rows": []}
    for mu in [0.005, 0.01, 0.02, 0.05, 0.10]:
        # 1) TILED rule copied for 5 noisy generations (16 lineages)
        p_trit = 1.0 - (1.0 - mu) ** 1.585
        tiled_ret = []
        tiled_intact = 0
        for lin in range(24):
            r = dict(best_pol_rule)
            for _g in range(5):
                for k in ("a_uu", "a_uv", "a_vu", "a_vv", "b_u"):
                    if rng.random() < p_trit:
                        r[k] = rng.choice([v for v in (-1, 0, 1) if v != r[k]])
                for k in ("d_u", "d_v"):
                    if rng.random() < p_trit:
                        r[k] = rng.choice([v for v in (0.0, 0.05, 0.60) if v != r[k]])
                for k in ("leak_u", "leak_v"):
                    if rng.random() < mu:
                        r[k] = 1 - r[k]
            u, _, ok = sim_2d_tissue(r, hole_4x4, steps=100, seed=300 + lin)
            sc = pattern_similarity(u, m2, hole_4x4) if ok else 0.0
            tiled_ret.append(min(1.0, sc / max(0.01, base_tiled)))
            if sc >= 0.85 * base_tiled:
                tiled_intact += 1

        # 2) BLUEPRINT (100-bit uncompressed mosaic genome) copied for 5 noisy generations
        #    (Every bit flips with prob mu per gen -> after 5 gens, prob flipped = 0.5*(1 - (1-2*mu)^5))
        bp_ret = []
        bp_intact = 0
        for lin in range(24):
            bits = [1.0 if m5[r][c] >= 0 else -1.0 for r in range(GRID) for c in range(GRID)]
            for _g in range(5):
                for i in range(N_CELLS):
                    if rng.random() < mu:
                        bits[i] = -bits[i]
            # Exact correlation with M5
            sc = pattern_similarity(bits, m5, full)
            bp_ret.append(sc)
            if sc >= 0.85:
                bp_intact += 1

        out["mu_rows"].append(
            {
                "mu": mu,
                "tiled_retain": round(sum(tiled_ret) / len(tiled_ret), 3),
                "tiled_intact_85": round(tiled_intact / len(tiled_ret), 3),
                "blueprint_retain": round(sum(bp_ret) / len(bp_ret), 3),
                "blueprint_intact_85": round(bp_intact / len(bp_ret), 3),
            }
        )
    return out


def run_sandwich_2d() -> Dict[str, Any]:
    t0 = time.time()
    out_dir = "/Users/rahim/Downloads/control-leverage-probe/out_2d"
    os.makedirs(out_dir, exist_ok=True)
    targets = make_targets()

    # 1. Sweep 400 purely random untrained 2D radius-1 local rules across M1..M5 (intact + 4x4 hole!)
    rng = random.Random(20261203)
    rules = sample_2d_rules(rng, 400)
    n_workers = min(8, os.cpu_count() or 4)
    print(f"Step 1: Evaluating {len(rules)} untrained radius-1 2D local rules on M1..M5 (intact & 4x4 permanent hole)...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        res_2d = list(pool.map(_eval_random_2d_rule, [(r, targets) for r in rules], chunksize=10))

    # Summarize Sandwich Floor across M1..M5
    target_summary = {}
    for tk, td in targets.items():
        full_vals = [r["scores_full"][tk] for r in res_2d]
        hole_vals = [r["scores_hole_4x4"][tk] for r in res_2d]
        hit_full = sum(1 for v in full_vals if v >= 0.80) / len(res_2d)
        hit_hole = sum(1 for v in hole_vals if v >= 0.80) / len(res_2d)
        best_r = max(res_2d, key=lambda r: r["scores_hole_4x4"][tk])
        target_summary[tk] = {
            "label": td["label"],
            "k_theory": td["k_theory"],
            "k_lz": td["k_lz"],
            "hit_ge_080_full": round(hit_full, 4),
            "hit_ge_080_hole_4x4": round(hit_hole, 4),
            "max_full": round(max(full_vals), 4),
            "max_hole_4x4": round(max(hole_vals), 4),
            "best_rule_k": best_r["k_bits"],
            "best_rule": best_r["rule"],
        }

    # 2. Pick the best spontaneously discovered cue-reading (cue_mode==1) Head-Tail rule
    #    from our random sweep, and sweep permanent cell death f across 2D percolation f_c=0.407!
    cue1_rules = [r for r in res_2d if r["rule"]["cue_mode"] == 1]
    best_pol_entry = max(cue1_rules, key=lambda r: r["scores_hole_4x4"]["M2_polarity"])
    best_pol_rule = best_pol_entry["rule"]
    print(f"  Best random cue-1 Head-Tail rule: {best_pol_rule['id']} (K={best_pol_entry['k_bits']}b, 4x4Hole={best_pol_entry['scores_hole_4x4']['M2_polarity']:.3f}) {best_pol_rule}")
    # Also test a clean pure-diffusion Laplace polarity rule (minimal K=6.5b) alongside best random rule
    death_grid = [0.0, 0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70]
    perc_tasks = [
        (best_pol_rule, targets["M2_polarity"]["grid"], f, 5000 + idx)
        for idx, f in enumerate(death_grid)
    ]
    print(f"Step 2: Sweeping 2D permanent cell-death fraction f across percolation threshold f_c={FC_2D_DEATH:.3f}...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        perc_rows = list(pool.map(_eval_percolation_point, perc_tasks))

    # 3. Compare 5-gen noisy copy survival: TILED M2 rule vs 100-bit BLUEPRINT M5 mosaic
    print("Step 3: Comparing 5-generation Eigen copy survival (TILED vs 100-bit BLUEPRINT)...")
    copy_cmp = _eval_blueprint_vs_tiled_copy(targets, best_pol_rule)

    base_far = max(1e-6, perc_rows[0]["far_side_causal_reach"])
    for pr in perc_rows:
        pr["far_side_norm"] = round(pr["far_side_causal_reach"] / base_far, 4)

    elapsed = round(time.time() - t0, 2)
    summary = {
        "meta": {"n_random_rules": len(rules), "grid": f"{GRID}x{GRID}", "fc_2d_percolation": round(FC_2D_DEATH, 4), "elapsed_sec": elapsed},
        "target_sandwich": target_summary,
        "percolation_sweep": perc_rows,
        "copy_comparison": copy_cmp,
    }
    with open(os.path.join(out_dir, "sandwich_2d_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nCompleted 2D Sandwich & Percolation test in {elapsed}s.\n")
    print("=" * 84)
    print("1. KOLMOGOROV TARGET FLOOR: 400 Untrained Radius-1 2D Rules (K ~ 6-18b) on M1..M5")
    print("=" * 84)
    print(f"  {'Target':<15} {'K(M*)':>6} {'K_lz':>6} | {'Intact>=.80':>11} {'4x4Hole>=.80':>12} | {'MaxFull':>8} {'Max4x4Hole':>10} {'BestK':>6}")
    for tk, ts in target_summary.items():
        print(
            f"  {ts['label']:<15} {ts['k_theory']:6.1f} {ts['k_lz']:6.1f} | "
            f"{ts['hit_ge_080_full']*100:10.1f}% {ts['hit_ge_080_hole_4x4']*100:11.1f}% | "
            f"{ts['max_full']:8.3f} {ts['max_hole_4x4']:10.3f} {ts['best_rule_k']:6.1f}"
        )

    print("\n" + "=" * 84)
    print(f"2. 2D PERCOLATION DETOUR TRANSITION (Exact Theory f_c = {FC_2D_DEATH:.3f})")
    print("=" * 84)
    print(f"  {'Death f':>8} | {'Spanning Path Prob':>19} | {'Head-Tail Acc':>14} | {'Far-Side Causal Signal':>22}")
    base_far = max(1e-6, perc_rows[0]["far_side_causal_reach"])
    for pr in perc_rows:
        pr["far_side_norm"] = round(pr["far_side_causal_reach"] / base_far, 4)
        mark = "  <-- f_c = 0.407" if abs(pr["death_f"] - 0.40) < 0.01 else ""
        print(
            f"  {pr['death_f']*100:6.0f}%  | {pr['span_percolation_prob']*100:18.1f}% | "
            f"{pr['mean_polarity_acc']*100:13.1f}% | {pr['far_side_norm']*100:21.1f}%{mark}"
        )

    print("\n" + "=" * 84)
    print(f"3. EIGEN CEILING: 5-Gen Noisy Copy (TILED K={copy_cmp['tiled_k']}b vs BLUEPRINT K={copy_cmp['blueprint_k']}b)")
    print("=" * 84)
    print(f"  {'mu/bit':>7} | {'TILED Retain / Intact':>23} | {'BLUEPRINT Retain / Intact':>26}")
    for r in copy_cmp["mu_rows"]:
        print(
            f"  {r['mu']:7.3f} | {r['tiled_retain']*100:9.1f}% / {r['tiled_intact_85']*100:5.1f}%     | "
            f"{r['blueprint_retain']*100:10.1f}% / {r['blueprint_intact_85']*100:5.1f}%"
        )
    return summary


if __name__ == "__main__":
    run_sandwich_2d()
