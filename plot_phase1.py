"""
SVG figure generator for Phase-1 Macro-Free Scaling & Fair Eigen Copy-Fidelity results.
Generates:
  - fig5_scaling_leverage.svg : 3-panel scaling law (May's Stability Wall, Random Detour Hit Rate, Control Leverage Λ)
  - fig6_eigen_copy_wall.svg  : Fair head-to-head Eigen Copy-Fidelity Survival (TILED vs UNROLLED from identical Gen-0)
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

FAM_COLORS = {
    "TILED": "#2563EB",
    "HETERO": "#DC2626",
}


def _svg_header(w: int, h: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; fill: #1F2937; }',
        "  .title { font-size: 16px; font-weight: 700; }",
        "  .subtitle { font-size: 11.5px; fill: #4B5563; }",
        "  .axis-label { font-size: 11.5px; font-weight: 600; fill: #374151; }",
        "  .tick { font-size: 10px; fill: #6B7280; }",
        "  .legend { font-size: 11px; font-weight: 600; }",
        "  .val { font-size: 9.5px; font-weight: 600; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#FFFFFF" rx="6"/>',
    ]


def make_fig5_scaling_leverage(summary: Dict[str, Any], raw_res: List[Dict[str, Any]], out_path: str) -> None:
    """3-panel scaling chart: (1) CONT_NET Stability (May's Wall), (2) PURE_SORT Detour >=1b, (3) PURE_SORT Leverage Λ."""
    W, H = 960, 410
    lines = _svg_header(W, H)
    sizes = summary["meta"]["sizes"]
    lines.append(
        '<text x="32" y="28" class="title">Fig 5. Macro-Free Scaling Laws (L = 4 to 32): Copy-Pasted (TILED) vs. Custom-Wired (HETERO)</text>'
    )
    lines.append(
        '<text x="32" y="46" class="subtitle">Zero pre-built thermostats, zero training (960 random designs). Spatial tiling simultaneously defeats May\'s stability wall and unlocks detouring leverage.</text>'
    )

    # Legend
    for i, (fam, lbl) in enumerate([("TILED", "TILED (1 local rule copy-pasted x L)"), ("HETERO", "HETERO (custom wiring per site)")]):
        lx = 470 + i * 240
        lines.append(f'<line x1="{lx}" y1="68" x2="{lx+20}" y2="68" stroke="{FAM_COLORS[fam]}" stroke-width="3"/>')
        lines.append(f'<circle cx="{lx+10}" cy="68" r="4" fill="{FAM_COLORS[fam]}"/>')
        lines.append(f'<text x="{lx+26}" y="72" class="legend" fill="{FAM_COLORS[fam]}">{lbl}</text>')

    # Compute CONT_NET stability rates per (fam, L)
    stab_data: Dict[str, List[float]] = {"TILED": [], "HETERO": []}
    for fam in ("TILED", "HETERO"):
        for L in sizes:
            grp = [r for r in raw_res if r["arena"] == "CONT_NET" and r["family"] == fam and r["L"] == L]
            stab_data[fam].append(sum(r["stable"] for r in grp) / len(grp))

    hit_data = {
        fam: [summary["scaling"]["PURE_SORT"][fam][str(L)]["hit_ge_1bit"] for L in sizes]
        for fam in ("TILED", "HETERO")
    }
    lev_data = {
        fam: [summary["scaling"]["PURE_SORT"][fam][str(L)]["mean_lev_equi"] for L in sizes]
        for fam in ("TILED", "HETERO")
    }

    panels = [
        ("A. Continuous Tissue Stability (May's Wall)", stab_data, 1.0, "%", "Stable random tissues (%)"),
        ("B. Pure-Swap Obstacle Detour (&gt;=1 bit)", hit_data, 0.80, "%", "Random hit rate (%)"),
        ("C. Pure-Swap Control Leverage Λ = C_equi/K", lev_data, 0.11, "f", "Mean Leverage Λ"),
    ]

    ml, mt = 56, 108
    pw, ph = 262, 225
    gap = 56

    for p_idx, (ptitle, pdata, ymax, fmt, ylabel) in enumerate(panels):
        x0 = ml + p_idx * (pw + gap)
        lines.append(f'<text x="{x0 + pw/2:.1f}" y="{mt-12}" text-anchor="middle" class="axis-label">{ptitle}</text>')
        for step_i in range(5):
            tv = ymax * step_i / 4.0
            y = mt + ph - (step_i / 4.0) * ph
            lines.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#E5E7EB"/>')
            t_lbl = f"{tv*100:.0f}%" if fmt == "%" else f"{tv:.2f}"
            lines.append(f'<text x="{x0-7}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{t_lbl}</text>')
        lines.append(f'<line x1="{x0}" y1="{mt}" x2="{x0}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
        lines.append(f'<line x1="{x0}" y1="{mt+ph}" x2="{x0+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

        def sx(i: int) -> float:
            return x0 + 22 + i * ((pw - 44) / (len(sizes) - 1))

        for fam in ("TILED", "HETERO"):
            pts = []
            for i, val in enumerate(pdata[fam]):
                px = sx(i)
                py = mt + ph - min(1.0, val / ymax) * ph
                pts.append((px, py, val))
            poly = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts)
            col = FAM_COLORS[fam]
            lines.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.6"/>')
            for px, py, val in pts:
                lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.3" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
                v_lbl = f"{val*100:.0f}%" if fmt == "%" else f"{val:.3f}"
                dy = -9 if fam == "TILED" else 14
                lines.append(f'<text x="{px:.1f}" y="{py+dy:.1f}" text-anchor="middle" class="val" fill="{col}">{v_lbl}</text>')

        for i, L in enumerate(sizes):
            lines.append(f'<text x="{sx(i):.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">L={L}</text>')
        lines.append(f'<text x="{x0 + pw/2:.1f}" y="{mt+ph+36}" text-anchor="middle" class="tick">System Size L</text>')

    lines.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def make_fig6_eigen_copy_wall(fair_data: Dict[str, Any], out_path: str) -> None:
    """2x2 fair head-to-head Eigen Copy-Fidelity Survival (Mean Retention % & Intact >=85% Rate after 5 noisy gens)."""
    W, H = 920, 440
    lines = _svg_header(W, H)
    rows = fair_data["rows"]
    sizes = [4, 8, 16, 32]
    lines.append(
        '<text x="34" y="28" class="title">Fig 6. Fair Eigen Error-Threshold Test (Identical Gen-0 Function, TILED vs. UNROLLED Genome)</text>'
    )
    lines.append(
        '<text x="34" y="46" class="subtitle">Solid = Mean competency retained after 5 noisy copy generations (μ = 0.02/bit). Dashed = Exact-clone intact fraction (&gt;=85% of Gen-0).</text>'
    )

    for i, (fam, lbl) in enumerate([("TILED", "TILED Genome (K ~ K_cell + log L)"), ("HETERO", "UNROLLED Genome (K ~ L * K_cell)")]):
        lx = 420 + i * 245
        lines.append(f'<line x1="{lx}" y1="68" x2="{lx+22}" y2="68" stroke="{FAM_COLORS[fam]}" stroke-width="3"/>')
        lines.append(f'<text x="{lx+28}" y="72" class="legend" fill="{FAM_COLORS[fam]}">{lbl}</text>')

    arenas = [("CONT_NET", "Arena 1: Continuous 2L-Node Physics Tissue (μ=0.02, 5 gens)"), ("PURE_SORT", "Arena 2: Pure Local-Swap Cell Array (μ=0.02, 5 gens)")]
    ml, mt = 68, 108
    pw, ph = 365, 250
    gx = 72

    for col_i, (akey, atitle) in enumerate(arenas):
        x0 = ml + col_i * (pw + gx)
        lines.append(f'<text x="{x0 + pw/2:.1f}" y="{mt-12}" text-anchor="middle" class="axis-label">{atitle}</text>')
        for pct in [0, 25, 50, 75, 100]:
            y = mt + ph - (pct / 100.0) * ph
            lines.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#E5E7EB"/>')
            lines.append(f'<text x="{x0-8}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')
        lines.append(f'<line x1="{x0}" y1="{mt}" x2="{x0}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
        lines.append(f'<line x1="{x0}" y1="{mt+ph}" x2="{x0+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
        if col_i == 0:
            lines.append(
                f'<text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {mt+ph/2:.1f})" class="axis-label">Survival After 5 Noisy Copies (%)</text>'
            )

        def sx(i: int) -> float:
            return x0 + 26 + i * ((pw - 52) / (len(sizes) - 1))

        for fam in ("TILED", "HETERO"):
            col = FAM_COLORS[fam]
            sub = {r["L"]: r for r in rows if r["arena"] == akey and r["family"] == fam and r["gens"] == 5 and abs(r["mu"] - 0.02) < 1e-6}
            for metric, dash, sw in [("mean_retain", "", "2.7"), ("intact_85_frac", 'stroke-dasharray="6,4"', "1.9")]:
                pts = []
                for i, L in enumerate(sizes):
                    if L not in sub:
                        continue
                    val = sub[L][metric]
                    pts.append((sx(i), mt + ph - val * ph, val))
                if len(pts) >= 2:
                    poly = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts)
                    lines.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="{sw}" {dash}/>')
                for px, py, val in pts:
                    lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')
                    if metric == "mean_retain":
                        dy = -10 if fam == "TILED" else 14
                        lines.append(f'<text x="{px:.1f}" y="{py+dy:.1f}" text-anchor="middle" class="val" fill="{col}">{val*100:.0f}%</text>')

        for i, L in enumerate(sizes):
            lines.append(f'<text x="{sx(i):.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">L={L}</text>')
        lines.append(f'<text x="{x0 + pw/2:.1f}" y="{mt+ph+38}" text-anchor="middle" class="axis-label">System Size L (identical Gen-0 function at every L)</text>')

    lines.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def build_phase1_figures(base_dir: str = "/Users/rahim/Downloads/control-leverage-probe") -> List[str]:
    out1 = os.path.join(base_dir, "out_phase1")
    with open(os.path.join(out1, "phase1_summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(out1, "phase1_results.json")) as f:
        raw_res = json.load(f)
    with open(os.path.join(out1, "fair_copy_summary.json")) as f:
        fair_data = json.load(f)

    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    p5 = os.path.join(fig_dir, "fig5_scaling_leverage.svg")
    p6 = os.path.join(fig_dir, "fig6_eigen_copy_wall.svg")
    make_fig5_scaling_leverage(summary, raw_res, p5)
    make_fig6_eigen_copy_wall(fair_data, p6)
    print("Generated Phase-1 figures:\n ", p5, "\n ", p6)
    return [p5, p6]


if __name__ == "__main__":
    build_phase1_figures()
