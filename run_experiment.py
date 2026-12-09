"""
Phase-0 Exploratory Information-Theoretic Experiment:
  Testing Control Leverage, Simplicity Bias for Agency, One-Edit Phase Jumps,
  and Unsupervised Cross-Substrate Behavioral Islands — BEFORE naming categories.

Runs purely unbiased random untrained architectures across three alien substrates:
  1. ODE         (continuous biochemical/control circuits)
  2. CELL_AGENT  (Levin-style 1D autonomous local-rule cell arrays)
  3. PLASTIC_NET (discrete recurrent networks with local synaptic plasticity)

Zero external dependencies (Python standard library only). Reproducible fixed seeds.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Sequence, Tuple

from info_metrics import (
    kmeans,
    kurtosis_excess,
    pca_2d,
    shannon_entropy,
    silhouette_score,
)
from substrates import (
    ALL_SUBSTRATES,
    CellAgentSubstrate,
    ODESubstrate,
    PlasticNetSubstrate,
)

SUBSTRATE_MAP = {s.name: s for s in ALL_SUBSTRATES}


def _eval_task(task: Tuple[str, Dict[str, Any]]) -> Dict[str, Any]:
    sub_name, arch = task
    sub = SUBSTRATE_MAP[sub_name]
    res = sub.run_probes(arch)
    return {
        "substrate": sub_name,
        "id": arch["id"],
        "source": arch.get("source", "random"),
        "arch": arch,
        "k_struct": res.k_struct,
        "k_lz": res.k_lz,
        "c_step": res.c_step,
        "c_mem": res.c_mem,
        "c_equi": res.c_equi,
        "c_scale": res.c_scale,
        "c_total": round(res.c_total, 4),
        "leverage": round(res.leverage, 4),
        "diagnostics": res.diagnostics,
    }


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact Spearman rank correlation coefficient."""
    n = len(x)
    if n < 3:
        return 0.0

    def rank_data(vals: Sequence[float]) -> List[float]:
        indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_r
            i = j + 1
        return ranks

    rx = rank_data(x)
    ry = rank_data(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return num / (dx * dy)


def run_all(
    n_random_per_sub: int = 200,
    n_mut_parents: int = 60,
    n_mut_per_parent: int = 3,
    out_dir: str = "/Users/rahim/Downloads/control-leverage-probe/out",
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    rng = random.Random(20261201)

    # 1. Sample random untrained architectures + collect canonical reference benchmarks
    random_tasks: List[Tuple[str, Dict[str, Any]]] = []
    canonical_tasks: List[Tuple[str, Dict[str, Any]]] = []
    by_sub_random_archs: Dict[str, List[Dict[str, Any]]] = {}

    for sub in ALL_SUBSTRATES:
        r_archs = sub.sample_random(rng, n_random_per_sub)
        by_sub_random_archs[sub.name] = r_archs
        for a in r_archs:
            random_tasks.append((sub.name, a))
        for c in sub.canonical_motifs():
            canonical_tasks.append((sub.name, c))

    # 2. Generate 1-edit single-mutation neighborhood tasks from first n_mut_parents random archs
    mutation_meta: List[Tuple[str, str, str, Dict[str, Any]]] = []  # (sub, parent_id, edit_desc, mut_arch)
    mutation_tasks: List[Tuple[str, Dict[str, Any]]] = []
    for sub in ALL_SUBSTRATES:
        parents = by_sub_random_archs[sub.name][:n_mut_parents]
        for p in parents:
            for m_idx in range(n_mut_per_parent):
                mut_arch, edit_desc = sub.mutate_one(p, rng)
                mut_arch["id"] = f"{p['id']}_m{m_idx}"
                mutation_meta.append((sub.name, p["id"], edit_desc, mut_arch))
                mutation_tasks.append((sub.name, mut_arch))

    all_tasks = random_tasks + canonical_tasks + mutation_tasks
    n_workers = min(8, os.cpu_count() or 4)
    print(
        f"Evaluating {len(random_tasks)} random + {len(canonical_tasks)} canonical + "
        f"{len(mutation_tasks)} 1-edit mutated = {len(all_tasks)} architectures on {n_workers} cores..."
    )

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        all_results = list(pool.map(_eval_task, all_tasks, chunksize=8))

    n_rand = len(random_tasks)
    n_can = len(canonical_tasks)
    random_res = all_results[:n_rand]
    canonical_res = all_results[n_rand : n_rand + n_can]
    mut_res = all_results[n_rand + n_can :]

    elapsed = time.time() - t0
    print(f"Simulation sweep completed in {elapsed:.1f}s.\n")

    # Index parent results for 1-edit jump computation
    parent_by_id = {r["id"]: r for r in random_res}
    jump_records: List[Dict[str, Any]] = []
    for (sub_name, p_id, edit_desc, _), m_r in zip(mutation_meta, mut_res):
        p_r = parent_by_id[p_id]
        d_step = m_r["c_step"] - p_r["c_step"]
        d_mem = m_r["c_mem"] - p_r["c_mem"]
        d_equi = m_r["c_equi"] - p_r["c_equi"]
        d_scale = m_r["c_scale"] - p_r["c_scale"]
        d_tot = m_r["c_total"] - p_r["c_total"]
        max_axis_jump = max(abs(d_step), abs(d_mem), abs(d_equi), abs(d_scale))
        jump_records.append(
            {
                "substrate": sub_name,
                "parent_id": p_id,
                "edit": edit_desc,
                "d_step": round(d_step, 4),
                "d_mem": round(d_mem, 4),
                "d_equi": round(d_equi, 4),
                "d_scale": round(d_scale, 4),
                "d_total": round(d_tot, 4),
                "max_axis_jump": round(max_axis_jump, 4),
                "parent_vec": [p_r["c_step"], p_r["c_mem"], p_r["c_equi"], p_r["c_scale"]],
                "child_vec": [m_r["c_step"], m_r["c_mem"], m_r["c_equi"], m_r["c_scale"]],
            }
        )

    # =========================================================================
    # ANALYSIS 1: Per-Substrate Random Rates, Leverage, & Simplicity Bias
    # =========================================================================
    probes = ["c_step", "c_mem", "c_equi", "c_scale"]
    sub_stats: Dict[str, Any] = {}

    for sub in ALL_SUBSTRATES:
        sname = sub.name
        rows = [r for r in random_res if r["substrate"] == sname]
        ks = [r["k_struct"] for r in rows]
        sorted_rows = sorted(rows, key=lambda r: r["k_struct"])
        n = len(sorted_rows)
        t1 = n // 3
        t2 = (2 * n) // 3
        tertiles = {
            "low_K": sorted_rows[:t1],
            "mid_K": sorted_rows[t1:t2],
            "high_K": sorted_rows[t2:],
        }

        probe_summary: Dict[str, Any] = {}
        for p in probes:
            vals = [r[p] for r in rows]
            rate_1 = sum(1 for v in vals if v >= 1.0) / n
            rate_2 = sum(1 for v in vals if v >= 2.0) / n
            rho_k = spearman_corr(ks, vals)
            tert_rates = {
                tk: round(sum(1 for r in grp if r[p] >= 1.0) / len(grp), 3)
                for tk, grp in tertiles.items()
            }
            tert_means = {
                tk: round(sum(r[p] for r in grp) / len(grp), 3)
                for tk, grp in tertiles.items()
            }
            probe_summary[p] = {
                "mean_bits": round(sum(vals) / n, 3),
                "max_bits": round(max(vals), 3),
                "frac_ge_1bit": round(rate_1, 3),
                "frac_ge_2bit": round(rate_2, 3),
                "spearman_with_K": round(rho_k, 3),
                "tertile_frac_ge_1bit": tert_rates,
                "tertile_mean_bits": tert_means,
            }

        leverages = [r["leverage"] for r in rows]
        c_totals = [r["c_total"] for r in rows]
        sub_stats[sname] = {
            "n_random": n,
            "k_range": [round(min(ks), 2), round(max(ks), 2)],
            "tertile_k_bounds": {
                tk: [round(grp[0]["k_struct"], 1), round(grp[-1]["k_struct"], 1)]
                for tk, grp in tertiles.items()
            },
            "mean_c_total": round(sum(c_totals) / n, 3),
            "max_c_total": round(max(c_totals), 3),
            "frac_active_ge_1bit": round(sum(1 for v in c_totals if v >= 1.0) / n, 3),
            "mean_leverage": round(sum(leverages) / n, 3),
            "max_leverage": round(max(leverages), 3),
            "spearman_total_with_K": round(spearman_corr(ks, c_totals), 3),
            "spearman_leverage_with_K": round(spearman_corr(ks, leverages), 3),
            "probes": probe_summary,
        }

    # =========================================================================
    # ANALYSIS 2: One-Edit Jump Distribution (Lumpy vs. Smooth)
    # =========================================================================
    jump_stats: Dict[str, Any] = {}
    for sub in ALL_SUBSTRATES:
        sname = sub.name
        js = [j for j in jump_records if j["substrate"] == sname]
        abs_max = [j["max_axis_jump"] for j in js]
        abs_tot = [abs(j["d_total"]) for j in js]
        signed_tot = [j["d_total"] for j in js]
        n_j = len(js)
        frac_silent = sum(1 for v in abs_max if v < 0.15) / n_j
        frac_mid = sum(1 for v in abs_max if 0.15 <= v < 1.0) / n_j
        frac_leap_1 = sum(1 for v in abs_max if v >= 1.0) / n_j
        frac_leap_15 = sum(1 for v in abs_max if v >= 1.5) / n_j
        top_leaps = sorted(js, key=lambda j: j["max_axis_jump"], reverse=True)[:6]
        jump_stats[sname] = {
            "n_edits": n_j,
            "mean_abs_max_axis_jump": round(sum(abs_max) / n_j, 3),
            "frac_silent_lt_015": round(frac_silent, 3),
            "frac_gradual_015_to_1": round(frac_mid, 3),
            "frac_leap_ge_1bit": round(frac_leap_1, 3),
            "frac_leap_ge_15bit": round(frac_leap_15, 3),
            "kurtosis_signed_d_total": round(kurtosis_excess(signed_tot), 2),
            "kurtosis_abs_max_jump": round(kurtosis_excess(abs_max), 2),
            "top_leaps": top_leaps,
        }

    # =========================================================================
    # ANALYSIS 3: Unsupervised Cross-Substrate Clustering (Reality Draws Map)
    # =========================================================================
    # Use ONLY active random architectures (c_total >= 0.75 bits) so inert zeros
    # don't dominate the clustering; report inert fraction separately!
    active_rand = [r for r in random_res if r["c_total"] >= 0.75]
    active_vecs = [[r["c_step"], r["c_mem"], r["c_equi"], r["c_scale"]] for r in active_rand]
    inert_by_sub = {
        sub.name: sum(1 for r in random_res if r["substrate"] == sub.name and r["c_total"] < 0.75)
        for sub in ALL_SUBSTRATES
    }

    sil_by_k: Dict[int, float] = {}
    best_k = 4
    best_sil = -1.0
    best_labels: List[int] = []
    best_centroids: List[List[float]] = []

    for k in range(2, 9):
        lbls, cents, _ = kmeans(active_vecs, k, n_init=16, seed=100 + k)
        sil = silhouette_score(active_vecs, lbls)
        sil_by_k[k] = round(sil, 4)
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = lbls
            best_centroids = cents

    # Permutation null for silhouette score: shuffle each probe column independently
    perm_rng = random.Random(777)
    perm_sils: List[float] = []
    for _ in range(20):
        cols = [[v[d] for v in active_vecs] for d in range(4)]
        for c in cols:
            perm_rng.shuffle(c)
        shuf_vecs = [[cols[d][i] for d in range(4)] for i in range(len(active_vecs))]
        p_lbls, _, _ = kmeans(shuf_vecs, best_k, n_init=6, seed=perm_rng.randrange(10000))
        perm_sils.append(silhouette_score(shuf_vecs, p_lbls))
    null_sil_mean = sum(perm_sils) / len(perm_sils)

    # Describe each discovered unsupervised cluster (ZERO pre-imposed names!)
    max_sub_h = math.log2(len(ALL_SUBSTRATES))
    clusters_info: List[Dict[str, Any]] = []
    mixed_clusters_2plus = 0
    mixed_clusters_all3 = 0
    for c_idx in range(best_k):
        members = [active_rand[i] for i, lbl in enumerate(best_labels) if lbl == c_idx]
        sub_counts = Counter(m["substrate"] for m in members)
        sub_labels = [0 if m["substrate"] == "ODE" else (1 if m["substrate"] == "CELL_AGENT" else 2) for m in members]
        norm_mix_h = shannon_entropy(sub_labels) / max_sub_h if members else 0.0
        n_subs_present = sum(1 for v in sub_counts.values() if v >= 3)  # at least 3 members from a substrate
        if n_subs_present >= 2:
            mixed_clusters_2plus += 1
        if n_subs_present >= 3:
            mixed_clusters_all3 += 1
        mean_k = sum(m["k_struct"] for m in members) / max(1, len(members))
        mean_lev = sum(m["leverage"] for m in members) / max(1, len(members))
        clusters_info.append(
            {
                "cluster_id": c_idx,
                "size": len(members),
                "centroid": [round(x, 3) for x in best_centroids[c_idx]],
                "substrate_counts": {s.name: sub_counts.get(s.name, 0) for s in ALL_SUBSTRATES},
                "norm_substrate_mixing_entropy": round(norm_mix_h, 3),
                "mean_k_struct": round(mean_k, 2),
                "mean_leverage": round(mean_lev, 3),
            }
        )

    # Assign canonical motifs to nearest discovered cluster purely as a post-hoc readout
    canonical_assignments: List[Dict[str, Any]] = []
    for cr in canonical_res:
        if cr["c_total"] < 0.75:
            cid = -1
        else:
            v = [cr["c_step"], cr["c_mem"], cr["c_equi"], cr["c_scale"]]
            cid = min(
                range(best_k),
                key=lambda idx: sum((a - b) ** 2 for a, b in zip(v, best_centroids[idx])),
            )
        canonical_assignments.append(
            {
                "id": cr["id"],
                "substrate": cr["substrate"],
                "cluster_id": cid,
                "vec": [cr["c_step"], cr["c_mem"], cr["c_equi"], cr["c_scale"]],
                "k_struct": cr["k_struct"],
            }
        )

    # PCA 2D projection of active random points for plotting
    pca_coords, pca_var, pca_comps = pca_2d(active_vecs)
    active_plot_points = [
        {
            "id": r["id"],
            "substrate": r["substrate"],
            "cluster": best_labels[i],
            "pc1": round(pca_coords[i][0], 4),
            "pc2": round(pca_coords[i][1], 4),
            "k_struct": r["k_struct"],
            "c_total": r["c_total"],
            "leverage": r["leverage"],
            "vec": [r["c_step"], r["c_mem"], r["c_equi"], r["c_scale"]],
        }
        for i, r in enumerate(active_rand)
    ]

    summary = {
        "meta": {
            "n_random_per_substrate": n_random_per_sub,
            "total_random": len(random_res),
            "total_mutations": len(jump_records),
            "elapsed_sec": round(elapsed, 2),
        },
        "substrate_stats": sub_stats,
        "jump_stats": jump_stats,
        "unsupervised_clustering": {
            "n_active_random": len(active_rand),
            "inert_by_substrate": inert_by_sub,
            "silhouette_by_k": sil_by_k,
            "best_k": best_k,
            "best_silhouette": round(best_sil, 4),
            "permuted_null_silhouette": round(null_sil_mean, 4),
            "clusters_with_2plus_substrates": mixed_clusters_2plus,
            "clusters_with_all3_substrates": mixed_clusters_all3,
            "clusters": clusters_info,
            "pca_explained_var": [round(x, 3) for x in pca_var],
            "pca_components": [[round(x, 3) for x in comp] for comp in pca_comps],
            "canonical_posthoc_clusters": canonical_assignments,
        },
    }

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "all_random_results.json"), "w") as f:
        json.dump(random_res, f, indent=2)
    with open(os.path.join(out_dir, "active_plot_points.json"), "w") as f:
        json.dump(active_plot_points, f, indent=2)
    with open(os.path.join(out_dir, "jump_records.json"), "w") as f:
        json.dump(jump_records, f, indent=2)

    _print_report(summary)
    return summary


def _print_report(s: Dict[str, Any]) -> None:
    print("=" * 78)
    print("PHASE-0 EXPLORATORY REPORT — ZERO TRAINING, ZERO PRE-LABELED BOXES")
    print("=" * 78)

    print("\n1. UNTRAINED FREE-LUNCH RATES & SIMPLICITY BIAS BY PROBE (Pure Random Sampling)")
    for sname, st in s["substrate_stats"].items():
        print(
            f"\n[{sname}] n={st['n_random']} | K range={st['k_range']}b | "
            f"active(>=1b)={st['frac_active_ge_1bit']*100:.1f}% | "
            f"max C_tot={st['max_c_total']:.2f}b | max Λ={st['max_leverage']:.2f} | "
            f"ρ(K,C_tot)={st['spearman_total_with_K']:+.2f} | ρ(K,Λ)={st['spearman_leverage_with_K']:+.2f}"
        )
        tb = st["tertile_k_bounds"]
        print(f"   K tertiles: Low {tb['low_K']}b | Mid {tb['mid_K']}b | High {tb['high_K']}b")
        print(f"   {'Probe':<10} {'Mean(b)':>7} {'Max(b)':>7} {'>=1b':>7} {'>=2b':>7} {'ρ(K,C)':>8} | LowK -> MidK -> HighK (>=1b)")
        for p, ps in st["probes"].items():
            tr = ps["tertile_frac_ge_1bit"]
            print(
                f"   {p:<10} {ps['mean_bits']:7.2f} {ps['max_bits']:7.2f} "
                f"{ps['frac_ge_1bit']*100:6.1f}% {ps['frac_ge_2bit']*100:6.1f}% "
                f"{ps['spearman_with_K']:+8.2f} | "
                f"{tr['low_K']*100:4.0f}% -> {tr['mid_K']*100:4.0f}% -> {tr['high_K']*100:4.0f}%"
            )

    print("\n" + "=" * 78)
    print("2. ONE-EDIT JUMP DISTRIBUTION (Smooth Bricolage vs. Quantized Phase Leaps)")
    print("=" * 78)
    for sname, js in s["jump_stats"].items():
        print(
            f"\n[{sname}] n_edits={js['n_edits']} | silent(<0.15b)={js['frac_silent_lt_015']*100:.1f}% | "
            f"gradual(0.15-1b)={js['frac_gradual_015_to_1']*100:.1f}% | "
            f"LEAP(>=1.0b)={js['frac_leap_ge_1bit']*100:.1f}% | "
            f"BIG LEAP(>=1.5b)={js['frac_leap_ge_15bit']*100:.1f}% | "
            f"kurtosis(ΔC)={js['kurtosis_signed_d_total']:+.1f}"
        )
        print("   Top 4 single-edit leaps discovered:")
        for lp in js["top_leaps"][:4]:
            print(
                f"     {lp['edit']:<28} max|Δ|={lp['max_axis_jump']:.2f}b | "
                f"{[round(x,2) for x in lp['parent_vec']]} -> {[round(x,2) for x in lp['child_vec']]}"
            )

    print("\n" + "=" * 78)
    print("3. UNSUPERVISED CROSS-SUBSTRATE CLUSTERS (Letting Reality Draw the Map)")
    print("=" * 78)
    uc = s["unsupervised_clustering"]
    print(
        f"Active random systems (>=0.75b): {uc['n_active_random']} / {s['meta']['total_random']} "
        f"(inert: {uc['inert_by_substrate']})"
    )
    print(
        f"Best k={uc['best_k']} | Silhouette={uc['best_silhouette']:.3f} "
        f"(vs permuted-probe null={uc['permuted_null_silhouette']:.3f}) | "
        f"Sil by k: {uc['silhouette_by_k']}"
    )
    print(
        f"Clusters with >=2 substrates (>=3 items each): {uc['clusters_with_2plus_substrates']}/{uc['best_k']} | "
        f"All 3 substrates: {uc['clusters_with_all3_substrates']}/{uc['best_k']}"
    )
    print(f"PCA 2D explained variance: {uc['pca_explained_var']} (loadings: {uc['pca_components']})")
    print(f"\n   {'Clust':<6} {'N':>4} | {'step':>5} {'mem':>5} {'equi':>5} {'scale':>5} | {'ODE':>4} {'CELL':>5} {'PNET':>5} | {'MixH':>5} {'MeanK':>6} {'MeanΛ':>6}")
    for c in uc["clusters"]:
        sc = c["substrate_counts"]
        ct = c["centroid"]
        print(
            f"   C{c['cluster_id']:<5} {c['size']:4d} | "
            f"{ct[0]:5.2f} {ct[1]:5.2f} {ct[2]:5.2f} {ct[3]:5.2f} | "
            f"{sc['ODE']:4d} {sc['CELL_AGENT']:5d} {sc['PLASTIC_NET']:5d} | "
            f"{c['norm_substrate_mixing_entropy']:5.2f} {c['mean_k_struct']:6.1f} {c['mean_leverage']:6.2f}"
        )

    print("\n   Post-hoc readout — where canonical reference motifs landed:")
    for ca in uc["canonical_posthoc_clusters"]:
        cl_str = "INERT" if ca["cluster_id"] == -1 else f"C{ca['cluster_id']}"
        print(f"     {cl_str:<6} {ca['id']:<34} vec={[round(x,2) for x in ca['vec']]}")


if __name__ == "__main__":
    run_all()
