"""
Generates fig7_sandwich_percolation.svg:
  Panel A: Kolmogorov Target Floor — 400 random radius-1 2D rules on M1..M5 around a permanent 4x4 hole
  Panel B: 2D Site-Percolation Detour Cutoff (exact theory f_c = 0.407 vs spanning path & far-side causal reach)
  Panel C: Eigen Copy-Fidelity Ceiling — 5-gen intact survival (TILED K=13.5b vs BLUEPRINT K=100b)
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List


def make_fig7(summary: Dict[str, Any], out_path: str) -> None:
    W, H = 980, 415
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; fill: #1F2937; }',
        "  .title { font-size: 15.5px; font-weight: 700; }",
        "  .subtitle { font-size: 11px; fill: #4B5563; }",
        "  .panel-t { font-size: 11.5px; font-weight: 700; fill: #111827; }",
        "  .tick { font-size: 9.5px; fill: #6B7280; }",
        "  .val { font-size: 9.5px; font-weight: 600; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF" rx="6"/>',
        '<text x="28" y="26" class="title">Fig 7. The Algorithmic Channel Sandwich in 2D Morphogenesis (Radius-1 Local Rules, Zero Training)</text>',
        '<text x="28" y="44" class="subtitle">Left: Kolmogorov Floor blocks high-K mosaic (M5) while low-K asymmetric polarity &amp; core-shell detour around a 4x4 hole. Middle: 2D percolation cutoff. Right: Eigen Ceiling.</text>',
    ]

    mt, ph = 92, 235
    pw = 270
    gap = 52
    ml = 48

    # ---- Panel A: Kolmogorov Target Floor (Max accuracy around permanent 4x4 hole) ----
    x0 = ml
    lines.append(f'<text x="{x0+pw/2:.1f}" y="{mt-14}" text-anchor="middle" class="panel-t">A. Kolmogorov Floor (4x4 Hole Regen)</text>')
    for pct in [0, 25, 50, 75, 100]:
        y = mt + ph - (pct / 100.0) * ph
        lines.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#E5E7EB"/>')
        lines.append(f'<text x="{x0-6}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')
    lines.append(f'<line x1="{x0}" y1="{mt}" x2="{x0}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<line x1="{x0}" y1="{mt+ph}" x2="{x0+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

    torder = ["M1_uniform", "M2_polarity", "M3_stripes", "M4_bullseye", "M5_mosaic"]
    short_lbl = ["Uniform", "Head-Tail", "Stripes", "Core-Shell", "Mosaic"]
    bw = (pw - 20) / len(torder)
    for i, (tk, sl) in enumerate(zip(torder, short_lbl)):
        td = summary["target_sandwich"][tk]
        v = td["max_hole_4x4"]
        bh = v * ph
        bx = x0 + 10 + i * bw + 5
        by = mt + ph - bh
        col = "#DC2626" if tk == "M5_mosaic" else ("#9CA3AF" if tk == "M3_stripes" else "#2563EB")
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw-10:.1f}" height="{bh:.1f}" fill="{col}" rx="2.5"/>')
        lines.append(f'<text x="{bx+(bw-10)/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val" fill="{col}">{v*100:.0f}%</text>')
        lines.append(f'<text x="{bx+(bw-10)/2:.1f}" y="{mt+ph+15}" text-anchor="middle" class="tick">{sl}</text>')
        lines.append(f'<text x="{bx+(bw-10)/2:.1f}" y="{mt+ph+28}" text-anchor="middle" class="tick">K={td["k_theory"]:.0f}b</text>')
    lines.append(f'<text x="{x0+pw/2:.1f}" y="{mt+ph+48}" text-anchor="middle" class="tick">Target complexity K(M*) [400 random rules]</text>')

    # ---- Panel B: 2D Site-Percolation Cutoff ----
    x1 = ml + pw + gap
    lines.append(f'<text x="{x1+pw/2:.1f}" y="{mt-14}" text-anchor="middle" class="panel-t">B. 2D Percolation Cutoff (f_c = 0.407)</text>')
    for pct in [0, 25, 50, 75, 100]:
        y = mt + ph - (pct / 100.0) * ph
        lines.append(f'<line x1="{x1}" y1="{y:.1f}" x2="{x1+pw}" y2="{y:.1f}" stroke="#E5E7EB"/>')
        lines.append(f'<text x="{x1-6}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')
    lines.append(f'<line x1="{x1}" y1="{mt}" x2="{x1}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<line x1="{x1}" y1="{mt+ph}" x2="{x1+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

    def sx_f(fval: float) -> float:
        return x1 + (fval / 0.70) * pw

    # Vertical exact percolation threshold line f_c = 0.4073
    xfc = sx_f(0.4073)
    lines.append(f'<line x1="{xfc:.1f}" y1="{mt}" x2="{xfc:.1f}" y2="{mt+ph}" stroke="#DC2626" stroke-dasharray="5,4" stroke-width="1.5"/>')
    lines.append(f'<text x="{xfc+4:.1f}" y="{mt+14}" class="val" fill="#DC2626">f_c = 40.7%</text>')

    prows = summary["percolation_sweep"]
    # Spanning path prob (gray dashed) + Far-side causal signal (blue solid)
    pts_span = " ".join(f"{sx_f(r['death_f']):.1f},{mt + ph - r['span_percolation_prob']*ph:.1f}" for r in prows)
    pts_far = " ".join(f"{sx_f(r['death_f']):.1f},{mt + ph - r['far_side_norm']*ph:.1f}" for r in prows)
    lines.append(f'<polyline points="{pts_span}" fill="none" stroke="#6B7280" stroke-dasharray="4,3" stroke-width="2.0"/>')
    lines.append(f'<polyline points="{pts_far}" fill="none" stroke="#2563EB" stroke-width="2.7"/>')
    for r in prows:
        px = sx_f(r["death_f"])
        py = mt + ph - r["far_side_norm"] * ph
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="#2563EB" stroke="#FFFFFF" stroke-width="1"/>')

    for f_tick in [0, 20, 40, 60]:
        tx = sx_f(f_tick / 100.0)
        lines.append(f'<text x="{tx:.1f}" y="{mt+ph+15}" text-anchor="middle" class="tick">{f_tick}%</text>')
    lines.append(f'<text x="{x1+pw/2:.1f}" y="{mt+ph+34}" text-anchor="middle" class="tick">Permanent cell-death fraction f</text>')
    # Mini legend
    lines.append(f'<line x1="{x1+10}" y1="{mt+ph+48}" x2="{x1+26}" y2="{mt+ph+48}" stroke="#2563EB" stroke-width="2.5"/>')
    lines.append(f'<text x="{x1+30}" y="{mt+ph+52}" class="tick">Far-side causal signal</text>')
    lines.append(f'<line x1="{x1+145}" y1="{mt+ph+48}" x2="{x1+161}" y2="{mt+ph+48}" stroke="#6B7280" stroke-dasharray="4,3" stroke-width="2"/>')
    lines.append(f'<text x="{x1+165}" y="{mt+ph+52}" class="tick">Spanning path</text>')

    # ---- Panel C: Eigen Copy-Fidelity Ceiling (5-gen intact survival >=85%) ----
    x2 = ml + 2 * (pw + gap)
    lines.append(f'<text x="{x2+pw/2:.1f}" y="{mt-14}" text-anchor="middle" class="panel-t">C. Eigen Ceiling (5-Gen Intact &gt;=85%)</text>')
    for pct in [0, 25, 50, 75, 100]:
        y = mt + ph - (pct / 100.0) * ph
        lines.append(f'<line x1="{x2}" y1="{y:.1f}" x2="{x2+pw}" y2="{y:.1f}" stroke="#E5E7EB"/>')
        lines.append(f'<text x="{x2-6}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')
    lines.append(f'<line x1="{x2}" y1="{mt}" x2="{x2}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<line x1="{x2}" y1="{mt+ph}" x2="{x2+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

    mrows = summary["copy_comparison"]["mu_rows"]

    def sx_m(i: int) -> float:
        return x2 + 18 + i * ((pw - 36) / (len(mrows) - 1))

    pts_t = [(sx_m(i), mt + ph - r["tiled_intact_85"] * ph, r["tiled_intact_85"]) for i, r in enumerate(mrows)]
    pts_b = [(sx_m(i), mt + ph - r["blueprint_intact_85"] * ph, r["blueprint_intact_85"]) for i, r in enumerate(mrows)]
    lines.append(f'<polyline points="{" ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts_t)}" fill="none" stroke="#2563EB" stroke-width="2.7"/>')
    lines.append(f'<polyline points="{" ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts_b)}" fill="none" stroke="#DC2626" stroke-width="2.7"/>')
    for px, py, val in pts_t:
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="#2563EB" stroke="#FFFFFF" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{py-9:.1f}" text-anchor="middle" class="val" fill="#2563EB">{val*100:.0f}%</text>')
    for px, py, val in pts_b:
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="#DC2626" stroke="#FFFFFF" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{py+14:.1f}" text-anchor="middle" class="val" fill="#DC2626">{val*100:.0f}%</text>')

    for i, r in enumerate(mrows):
        lines.append(f'<text x="{sx_m(i):.1f}" y="{mt+ph+15}" text-anchor="middle" class="tick">{r["mu"]}</text>')
    lines.append(f'<text x="{x2+pw/2:.1f}" y="{mt+ph+34}" text-anchor="middle" class="tick">Copy error rate μ (per bit per gen)</text>')
    lines.append(f'<line x1="{x2+6}" y1="{mt+ph+48}" x2="{x2+22}" y2="{mt+ph+48}" stroke="#2563EB" stroke-width="2.5"/>')
    lines.append(f'<text x="{x2+26}" y="{mt+ph+52}" class="tick">TILED (K=13.5b)</text>')
    lines.append(f'<line x1="{x2+125}" y1="{mt+ph+48}" x2="{x2+141}" y2="{mt+ph+48}" stroke="#DC2626" stroke-width="2.5"/>')
    lines.append(f'<text x="{x2+145}" y="{mt+ph+52}" class="tick">BLUEPRINT (K=100b)</text>')

    lines.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    ET.parse(out_path)  # validate XML


def main() -> None:
    base = "/Users/rahim/Downloads/control-leverage-probe"
    with open(os.path.join(base, "out_2d", "sandwich_2d_summary.json")) as f:
        summary = json.load(f)
    out_svg = os.path.join(base, "figures", "fig7_sandwich_percolation.svg")
    make_fig7(summary, out_svg)
    print("Valid SVG generated:", out_svg)


if __name__ == "__main__":
    main()
