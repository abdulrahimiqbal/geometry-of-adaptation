"""
Dependency-free publication-grade SVG figure generator for Phase-0 results.
Reads JSON outputs from /Users/rahim/Downloads/control-leverage-probe/out
and writes 4 clean SVG figures into .../figures/.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Tuple

SUB_COLORS = {
    "ODE": "#2563EB",          # crisp blue
    "CELL_AGENT": "#D97706",   # warm amber
    "PLASTIC_NET": "#059669",  # emerald
}

SUB_LABELS = {
    "ODE": "ODE Circuits",
    "CELL_AGENT": "Local Cell Agents",
    "PLASTIC_NET": "Plasticity Nets",
}

CLUSTER_COLORS = [
    "#2563EB", "#DC2626", "#059669", "#D97706",
    "#7C3AED", "#DB2777", "#0891B2", "#4B5563",
]


def _svg_header(w: int, h: int, bg: str = "#FFFFFF") -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; fill: #1F2937; }',
        '  .title { font-size: 16px; font-weight: 700; }',
        '  .subtitle { font-size: 11.5px; fill: #4B5563; }',
        '  .axis-label { font-size: 12px; font-weight: 600; fill: #374151; }',
        '  .tick { font-size: 10px; fill: #6B7280; }',
        '  .legend { font-size: 11px; fill: #374151; }',
        '  .annot { font-size: 10.5px; font-weight: 600; }',
        '</style>',
        f'<rect width="{w}" height="{h}" fill="{bg}" rx="6"/>',
    ]


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_fig1_leverage_frontier(random_res: List[Dict[str, Any]], out_path: str) -> None:
    """Scatter of K(W) vs C_zero(W) + Pareto frontier by substrate."""
    W, H = 820, 480
    ml, mr, mt, mb = 72, 36, 68, 62
    pw, ph = W - ml - mr, H - mt - mb

    max_k = max(r["k_struct"] for r in random_res) * 1.05
    max_c = max(6.5, max(r["c_total"] for r in random_res) * 1.1)

    def sx(k: float) -> float:
        return ml + (k / max_k) * pw

    def sy(c: float) -> float:
        return mt + ph - (c / max_c) * ph

    lines = _svg_header(W, H)
    lines.append(f'<text x="{ml}" y="28" class="title">Fig 1. Input Wiring Bits K(W) vs. Zero-Shot Control Output C_zero(W)</text>')
    lines.append(f'<text x="{ml}" y="46" class="subtitle">600 purely random untrained systems across 3 alien substrates (I_train = 0). Solid curves = empirical Pareto frontiers.</text>')

    # Grid + ticks
    for tick_c in range(0, int(max_c) + 1):
        y = sy(tick_c)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
        lines.append(f'<text x="{ml-10}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{tick_c}</text>')
    step_k = 10
    for tick_k in range(0, int(max_k) + 1, step_k):
        x = sx(tick_k)
        lines.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#F3F4F6" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{tick_k}</text>')

    # Constant-leverage reference rays Λ = C/K
    for lam, lbl in [(0.5, "Λ = 0.50"), (0.25, "Λ = 0.25"), (0.10, "Λ = 0.10")]:
        k_end = min(max_k, max_c / lam)
        c_end = lam * k_end
        lines.append(
            f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(k_end):.1f}" y2="{sy(c_end):.1f}" '
            f'stroke="#9CA3AF" stroke-dasharray="4,4" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{sx(k_end)-4:.1f}" y="{sy(c_end)-5:.1f}" text-anchor="end" class="tick" fill="#6B7280">{lbl}</text>'
        )

    # Axes
    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#374151" stroke-width="1.5"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.5"/>')
    lines.append(f'<text x="{ml + pw/2:.1f}" y="{H-18}" text-anchor="middle" class="axis-label">Structural Specification Complexity K(W) [bits put in]</text>')
    lines.append(f'<text x="22" y="{mt + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {mt + ph/2:.1f})" class="axis-label">Zero-Shot Control Capacity C_zero(W) [bits out]</text>')

    # Points (jitter tiny deterministic x offset by index to show density)
    for idx, r in enumerate(random_res):
        jx = ((idx * 17) % 11 - 5) * 0.08
        x = sx(max(0.0, r["k_struct"] + jx))
        y = sy(r["c_total"])
        col = SUB_COLORS[r["substrate"]]
        op = "0.58" if r["c_total"] >= 0.75 else "0.22"
        rad = "3.4" if r["c_total"] >= 0.75 else "2.2"
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{col}" fill-opacity="{op}"/>')

    # Pareto frontier curves per substrate
    for sname in ["ODE", "CELL_AGENT", "PLASTIC_NET"]:
        rows = sorted([r for r in random_res if r["substrate"] == sname], key=lambda r: (r["k_struct"], -r["c_total"]))
        frontier: List[Tuple[float, float]] = []
        best_c = -1.0
        for r in rows:
            if r["c_total"] > best_c + 0.05:
                best_c = r["c_total"]
                frontier.append((r["k_struct"], r["c_total"]))
        if len(frontier) >= 2:
            pts = " ".join(f"{sx(k):.1f},{sy(c):.1f}" for k, c in frontier)
            col = SUB_COLORS[sname]
            lines.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5"/>')
            for k, c in frontier:
                lines.append(f'<circle cx="{sx(k):.1f}" cy="{sy(c):.1f}" r="4.3" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')

    # Legend
    lx = ml + pw - 190
    ly = mt + 14
    lines.append(f'<rect x="{lx-10}" y="{ly-12}" width="192" height="72" fill="#FFFFFF" fill-opacity="0.9" stroke="#E5E7EB" rx="4"/>')
    for i, sname in enumerate(["ODE", "CELL_AGENT", "PLASTIC_NET"]):
        y = ly + i * 20
        lines.append(f'<circle cx="{lx+4}" cy="{y+2}" r="4.5" fill="{SUB_COLORS[sname]}"/>')
        lines.append(f'<line x1="{lx+12}" y1="{y+2}" x2="{lx+28}" y2="{y+2}" stroke="{SUB_COLORS[sname]}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx+34}" y="{y+6}" class="legend">{SUB_LABELS[sname]}</text>')

    lines.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def make_fig2_simplicity_bias(summary: Dict[str, Any], out_path: str) -> None:
    """3-panel grouped bar chart: P(C_probe >= 1 bit) across Low-K, Mid-K, High-K tertiles."""
    W, H = 900, 400
    lines = _svg_header(W, H)
    lines.append('<text x="36" y="28" class="title">Fig 2. Simplicity Bias Test by Probe: Low-K vs. Mid-K vs. High-K Random Untrained Systems</text>')
    lines.append('<text x="36" y="46" class="subtitle">Share of untrained systems reaching >= 1.0 bit per probe. Falling bars (Low-K > High-K) = Simplicity Bias; rising bars = Complexity Wall.</text>')

    probes = [("c_step", "Step Reject"), ("c_mem", "Memory"), ("c_equi", "Obstacle Equi"), ("c_scale", "Scale Inv")]
    tert_cols = {"low_K": "#1D4ED8", "mid_K": "#60A5FA", "high_K": "#CBD5E1"}
    tert_names = [("low_K", "Low K"), ("mid_K", "Mid K"), ("high_K", "High K")]

    # Legend top-right
    for idx, (tk, tname) in enumerate(tert_names):
        lx = 620 + idx * 85
        lines.append(f'<rect x="{lx}" y="16" width="12" height="12" fill="{tert_cols[tk]}" rx="2"/>')
        lines.append(f'<text x="{lx+16}" y="26" class="legend">{tname}</text>')

    subs = ["ODE", "CELL_AGENT", "PLASTIC_NET"]
    panel_w = 260
    gap = 28
    ml = 48
    mt = 82
    ph = 240

    for p_idx, sname in enumerate(subs):
        px = ml + p_idx * (panel_w + gap)
        st = summary["substrate_stats"][sname]
        tb = st["tertile_k_bounds"]
        lines.append(f'<text x="{px + panel_w/2:.1f}" y="{mt-18}" text-anchor="middle" class="axis-label" fill="{SUB_COLORS[sname]}">{SUB_LABELS[sname]}</text>')
        lines.append(
            f'<text x="{px + panel_w/2:.1f}" y="{mt-4}" text-anchor="middle" class="tick">'
            f'K: {tb["low_K"][0]:.0f}-{tb["low_K"][1]:.0f} | {tb["mid_K"][0]:.0f}-{tb["mid_K"][1]:.0f} | {tb["high_K"][0]:.0f}-{tb["high_K"][1]:.0f}b</text>'
        )

        # Y grid 0..100%
        for pct in [0, 25, 50, 75, 100]:
            y = mt + ph - (pct / 100.0) * ph
            lines.append(f'<line x1="{px}" y1="{y:.1f}" x2="{px+panel_w}" y2="{y:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
            if p_idx == 0:
                lines.append(f'<text x="{px-8}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')

        lines.append(f'<line x1="{px}" y1="{mt}" x2="{px}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
        lines.append(f'<line x1="{px}" y1="{mt+ph}" x2="{px+panel_w}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

        grp_w = panel_w / len(probes)
        bar_w = 14
        for g_idx, (pkey, plabel) in enumerate(probes):
            gx = px + g_idx * grp_w + 8
            ps = st["probes"][pkey]
            tr = ps["tertile_frac_ge_1bit"]
            rho = ps["spearman_with_K"]
            for t_idx, (tk, _) in enumerate(tert_names):
                val = tr[tk]
                bh = val * ph
                bx = gx + t_idx * (bar_w + 2)
                by = mt + ph - bh
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{tert_cols[tk]}" rx="1.5"/>')
            cx = gx + 1.5 * (bar_w + 2) - 1
            lines.append(f'<text x="{cx:.1f}" y="{mt+ph+16}" text-anchor="middle" class="tick">{plabel}</text>')
            rho_col = "#059669" if rho <= -0.10 else ("#DC2626" if rho >= 0.15 else "#6B7280")
            lines.append(f'<text x="{cx:.1f}" y="{mt+ph+30}" text-anchor="middle" class="tick" fill="{rho_col}">ρ={rho:+.2f}</text>')

    lines.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def make_fig3_one_edit_jumps(jump_records: List[Dict[str, Any]], summary: Dict[str, Any], out_path: str) -> None:
    """Histogram of single-edit max-axis behavioral jumps |ΔC| across 3 substrates."""
    W, H = 880, 390
    lines = _svg_header(W, H)
    lines.append('<text x="36" y="28" class="title">Fig 3. One-Edit Behavioral Jumps: Silent Drift vs. Quantized Phase Transitions</text>')
    lines.append('<text x="36" y="46" class="subtitle">Distribution of max single-axis change |ΔC_max| [bits] from ONE minimal wiring/rule mutation (180 edits per substrate).</text>')

    subs = ["ODE", "CELL_AGENT", "PLASTIC_NET"]
    bins = [(0.0, 0.15, "<0.15"), (0.15, 0.5, "0.15-.5"), (0.5, 1.0, "0.5-1"), (1.0, 1.5, "1-1.5"), (1.5, 2.2, "1.5-2.2"), (2.2, 3.5, ">=2.2")]
    panel_w = 250
    gap = 34
    ml = 50
    mt = 84
    ph = 225

    for p_idx, sname in enumerate(subs):
        px = ml + p_idx * (panel_w + gap)
        js = [j["max_axis_jump"] for j in jump_records if j["substrate"] == sname]
        jst = summary["jump_stats"][sname]
        counts = [sum(1 for v in js if lo <= v < hi) / len(js) for lo, hi, _ in bins]
        ymax = 0.85

        lines.append(f'<text x="{px + panel_w/2:.1f}" y="{mt-20}" text-anchor="middle" class="axis-label" fill="{SUB_COLORS[sname]}">{SUB_LABELS[sname]}</text>')
        lines.append(
            f'<text x="{px + panel_w/2:.1f}" y="{mt-5}" text-anchor="middle" class="tick">'
            f'Leaps &gt;=1b: {jst["frac_leap_ge_1bit"]*100:.1f}% | Kurtosis={jst["kurtosis_signed_d_total"]:+.1f}</text>'
        )

        for pct in [0, 20, 40, 60, 80]:
            y = mt + ph - (pct / (ymax * 100.0)) * ph
            lines.append(f'<line x1="{px}" y1="{y:.1f}" x2="{px+panel_w}" y2="{y:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
            if p_idx == 0:
                lines.append(f'<text x="{px-8}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')

        lines.append(f'<line x1="{px}" y1="{mt}" x2="{px}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
        lines.append(f'<line x1="{px}" y1="{mt+ph}" x2="{px+panel_w}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

        bw = (panel_w - 20) / len(bins)
        for b_idx, (frac, (lo, hi, lbl)) in enumerate(zip(counts, bins)):
            bh = min(ph, (frac / ymax) * ph)
            bx = px + 10 + b_idx * bw + 3
            by = mt + ph - bh
            col = "#DC2626" if lo >= 1.0 else ("#9CA3AF" if lo < 0.15 else SUB_COLORS[sname])
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw-6:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            if frac >= 0.03:
                lines.append(f'<text x="{bx + (bw-6)/2:.1f}" y="{by-4:.1f}" text-anchor="middle" class="tick">{frac*100:.0f}%</text>')
            lines.append(f'<text x="{bx + (bw-6)/2:.1f}" y="{mt+ph+15}" text-anchor="middle" class="tick">{_esc(lbl)}</text>')
        lines.append(f'<text x="{px + panel_w/2:.1f}" y="{mt+ph+34}" text-anchor="middle" class="tick">Max single-axis jump |ΔC| [bits]</text>')

    lines.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def make_fig4_unsupervised_islands(
    active_pts: List[Dict[str, Any]], summary: Dict[str, Any], out_path: str
) -> None:
    """Left: 2D PCA of all active untrained systems colored by substrate with cluster centroids.
       Right: Discovered cluster centroids & substrate mixing bars."""
    W, H = 940, 480
    lines = _svg_header(W, H)
    uc = summary["unsupervised_clustering"]
    lines.append(
        f'<text x="32" y="28" class="title">Fig 4. Unsupervised Behavioral Islands Across Alien Substrates '
        f'(k={uc["best_k"]}, Silhouette={uc["best_silhouette"]:.2f} vs null {uc["permuted_null_silhouette"]:.2f})</text>'
    )
    lines.append(
        f'<text x="32" y="46" class="subtitle">Active untrained systems (n={uc["n_active_random"]}) projected from 4D bit-space (C_step, C_mem, C_equi, C_scale). '
        f'Left: colored by substrate. Right: discovered cluster profiles &amp; substrate mix.</text>'
    )

    # Left panel: PCA scatter
    ml, mt, pw, ph = 56, 76, 400, 340
    xs = [p["pc1"] for p in active_pts]
    ys = [p["pc2"] for p in active_pts]
    xmin, xmax = min(xs) - 0.3, max(xs) + 0.3
    ymin, ymax = min(ys) - 0.3, max(ys) + 0.3

    def sx(v: float) -> float:
        return ml + (v - xmin) / max(1e-6, xmax - xmin) * pw

    def sy(v: float) -> float:
        return mt + ph - (v - ymin) / max(1e-6, ymax - ymin) * ph

    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#FAFAFA" stroke="#D1D5DB" stroke-width="1"/>')
    # Zero lines
    if xmin < 0 < xmax:
        lines.append(f'<line x1="{sx(0):.1f}" y1="{mt}" x2="{sx(0):.1f}" y2="{mt+ph}" stroke="#E5E7EB" stroke-dasharray="3,3"/>')
    if ymin < 0 < ymax:
        lines.append(f'<line x1="{ml}" y1="{sy(0):.1f}" x2="{ml+pw}" y2="{sy(0):.1f}" stroke="#E5E7EB" stroke-dasharray="3,3"/>')

    # Points colored by substrate
    for idx, p in enumerate(active_pts):
        jx = ((idx * 13) % 7 - 3) * 0.015
        jy = ((idx * 29) % 7 - 3) * 0.015
        x = sx(p["pc1"] + jx)
        y = sy(p["pc2"] + jy)
        col = SUB_COLORS[p["substrate"]]
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}" fill-opacity="0.65"/>')

    # Cluster centroid markers in PCA space
    for c in uc["clusters"]:
        cid = c["cluster_id"]
        c_pts = [p for p in active_pts if p["cluster"] == cid]
        if not c_pts:
            continue
        mx = sum(p["pc1"] for p in c_pts) / len(c_pts)
        my = sum(p["pc2"] for p in c_pts) / len(c_pts)
        cx, cy = sx(mx), sy(my)
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="#FFFFFF" fill-opacity="0.88" stroke="#111827" stroke-width="1.6"/>')
        lines.append(f'<text x="{cx:.1f}" y="{cy+4:.1f}" text-anchor="middle" class="annot">C{cid}</text>')

    ev = uc["pca_explained_var"]
    lines.append(f'<text x="{ml + pw/2:.1f}" y="{mt+ph+24}" text-anchor="middle" class="axis-label">PC1 ({ev[0]*100:.0f}% variance)</text>')
    lines.append(f'<text x="18" y="{mt + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 18 {mt + ph/2:.1f})" class="axis-label">PC2 ({ev[1]*100:.0f}% variance)</text>')

    # Substrate legend under scatter
    for idx, sname in enumerate(["ODE", "CELL_AGENT", "PLASTIC_NET"]):
        lx = ml + idx * 136
        ly = mt + ph + 46
        lines.append(f'<circle cx="{lx+6}" cy="{ly-4}" r="4.5" fill="{SUB_COLORS[sname]}"/>')
        lines.append(f'<text x="{lx+15}" y="{ly}" class="legend">{SUB_LABELS[sname]}</text>')

    # Right panel: Cluster centroid bars + substrate mixing bar
    rx = 492
    rw = 420
    clusters = sorted(uc["clusters"], key=lambda c: -c["size"])
    row_h = min(52, int(350 / max(1, len(clusters))))
    lines.append(f'<text x="{rx}" y="{mt+6}" class="axis-label">Discovered Clusters (Unlabeled 4D Bit Centroids &amp; Substrate Mix)</text>')
    lines.append(f'<text x="{rx+52}" y="{mt+24}" class="tick">step / mem / equi / scale [0-3b]</text>')
    lines.append(f'<text x="{rx+275}" y="{mt+24}" class="tick">Substrate share (Mix H)</text>')

    probe_cols = ["#2563EB", "#7C3AED", "#DC2626", "#059669"]
    for idx, c in enumerate(clusters):
        y = mt + 36 + idx * row_h
        cid = c["cluster_id"]
        ct = c["centroid"]
        sc = c["substrate_counts"]
        tot = max(1, c["size"])
        lines.append(f'<text x="{rx}" y="{y+16}" class="annot">C{cid} (n={tot})</text>')

        # 4 mini centroid bars
        for d in range(4):
            bx = rx + 58 + d * 48
            bw_max = 42
            bw = min(bw_max, (ct[d] / 3.0) * bw_max)
            lines.append(f'<rect x="{bx}" y="{y+4}" width="{bw_max}" height="14" fill="#F3F4F6" rx="2"/>')
            lines.append(f'<rect x="{bx}" y="{y+4}" width="{bw:.1f}" height="14" fill="{probe_cols[d]}" rx="2"/>')
            lines.append(f'<text x="{bx+bw_max/2:.1f}" y="{y+30}" text-anchor="middle" class="tick">{ct[d]:.1f}</text>')

        # Stacked substrate composition bar
        sx0 = rx + 266
        sw_tot = 110
        cur_x = sx0
        for sname in ["ODE", "CELL_AGENT", "PLASTIC_NET"]:
            w_seg = (sc[sname] / tot) * sw_tot
            if w_seg > 0.5:
                lines.append(f'<rect x="{cur_x:.1f}" y="{y+4}" width="{w_seg:.1f}" height="14" fill="{SUB_COLORS[sname]}"/>')
                cur_x += w_seg
        lines.append(f'<rect x="{sx0}" y="{y+4}" width="{sw_tot}" height="14" fill="none" stroke="#9CA3AF" stroke-width="0.7"/>')
        lines.append(f'<text x="{sx0+sw_tot+6}" y="{y+15}" class="tick">H={c["norm_substrate_mixing_entropy"]:.2f}</text>')
        lines.append(f'<text x="{sx0}" y="{y+30}" class="tick">K={c["mean_k_struct"]:.0f}b  Λ={c["mean_leverage"]:.2f}</text>')

    # Mini probe color key at bottom right
    ky = mt + 36 + len(clusters) * row_h + 16
    for d, pname in enumerate(["step", "mem", "equi", "scale"]):
        kx = rx + 58 + d * 58
        lines.append(f'<rect x="{kx}" y="{ky-9}" width="10" height="10" fill="{probe_cols[d]}" rx="1.5"/>')
        lines.append(f'<text x="{kx+14}" y="{ky}" class="tick">{pname}</text>')

    lines.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def build_all_figures(base_dir: str = "/Users/rahim/Downloads/control-leverage-probe") -> List[str]:
    out_dir = os.path.join(base_dir, "out")
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    with open(os.path.join(out_dir, "summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(out_dir, "all_random_results.json")) as f:
        random_res = json.load(f)
    with open(os.path.join(out_dir, "active_plot_points.json")) as f:
        active_pts = json.load(f)
    with open(os.path.join(out_dir, "jump_records.json")) as f:
        jump_records = json.load(f)

    paths = [
        os.path.join(fig_dir, "fig1_leverage_frontier.svg"),
        os.path.join(fig_dir, "fig2_simplicity_bias.svg"),
        os.path.join(fig_dir, "fig3_one_edit_jumps.svg"),
        os.path.join(fig_dir, "fig4_unsupervised_islands.svg"),
    ]
    make_fig1_leverage_frontier(random_res, paths[0])
    make_fig2_simplicity_bias(summary, paths[1])
    make_fig3_one_edit_jumps(jump_records, summary, paths[2])
    make_fig4_unsupervised_islands(active_pts, summary, paths[3])
    print("Generated figures:")
    for p in paths:
        print(" ", p)
    return paths


if __name__ == "__main__":
    build_all_figures()
