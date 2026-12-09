"""
Generates the two landmark breakthrough SVG figures:
  - fig8_universal_collapse.svg : 3-panel Universal Data Collapse across 1D/2D/3D percolation,
                                  4 alien substrates on Eigen copy-fidelity, and real NCA vs MLP.
  - fig9_blind_prospective.svg  : 60-System Blind Prospective Prediction & Minimal-Edit Rescue
                                  + Habitable Algorithmic Sandwich Phase Map.
"""

from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List


def _svg_header(w: int, h: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; fill: #1F2937; }',
        "  .title { font-size: 15.5px; font-weight: 700; }",
        "  .subtitle { font-size: 11px; fill: #4B5563; }",
        "  .panel-t { font-size: 11.5px; font-weight: 700; fill: #111827; }",
        "  .tick { font-size: 9.5px; fill: #6B7280; }",
        "  .val { font-size: 9.5px; font-weight: 600; }",
        "  .leg { font-size: 9.5px; fill: #374151; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#FFFFFF" rx="6"/>',
    ]


def make_fig8_universal_collapse(base: str, out_path: str) -> None:
    with open(os.path.join(base, "out_percolation", "percolation_relay.json")) as f:
        perc = json.load(f)
    with open(os.path.join(base, "out_neural", "neural_sandwich.json")) as f:
        neur = json.load(f)
    with open(os.path.join(base, "out_universal", "universal_prospective.json")) as f:
        univ = json.load(f)

    W, H = 990, 440
    lines = _svg_header(W, H)
    pf = univ["universal_collapse"]["percolation_zero_param_fit"]
    ec = univ["universal_collapse"]["eigen_collapse"]

    lines.append(
        '<text x="28" y="26" class="title">Fig 8. Universal Data Collapse Across Physics, Biology, Sorting Agents, and Real Neural Networks</text>'
    )
    lines.append(
        f'<text x="28" y="44" class="subtitle">A: Exact zero-parameter percolation law I = P_span(f,d) across 1D/2D/3D (R²={pf["r2"]:.4f}, MAE={pf["mae_bits"]:.3f}b). '
        f'B: Eigen collapse across 4 substrates. C: Real BPTT-trained NCA vs MLP.</text>'
    )

    ml, mt = 52, 92
    pw, ph = 272, 240
    gap = 52

    # ---- Panel A: 1D / 2D / 3D Percolation & Shannon Digital Regeneration ----
    x0 = ml
    lines.append(f'<text x="{x0+pw/2:.1f}" y="{mt-14}" text-anchor="middle" class="panel-t">A. 1D/2D/3D Channel Capacity vs Death f</text>')
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = mt + ph - tick * ph
        lines.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#E5E7EB"/>')
        lines.append(f'<text x="{x0-6}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{tick:.2f}</text>')
    lines.append(f'<line x1="{x0}" y1="{mt}" x2="{x0}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<line x1="{x0}" y1="{mt+ph}" x2="{x0+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

    def sx_f(fval: float) -> float:
        return x0 + (fval / 0.85) * pw

    # Exact percolation thresholds vertical dashed markers
    for dim_lbl, fc_v, col in [("2D", 0.4073, "#2563EB"), ("3D", 0.6884, "#059669")]:
        xf = sx_f(fc_v)
        lines.append(f'<line x1="{xf:.1f}" y1="{mt}" x2="{xf:.1f}" y2="{mt+ph}" stroke="{col}" stroke-dasharray="4,3" stroke-opacity="0.65" stroke-width="1.2"/>')
        lines.append(f'<text x="{xf-3:.1f}" y="{mt+12}" text-anchor="end" class="tick" fill="{col}">f_c({dim_lbl})</text>')

    # Plot 2D Leaky (dashed gray) + 1D/2D/3D Digital Relay (solid) + exact spanning curves (faint)
    series = [
        ("1D", "DIGITAL_RELAY", "#DC2626", "", "1D Relay"),
        ("2D", "LEAKY_DIFF", "#9CA3AF", 'stroke-dasharray="4,3"', "2D Leaky"),
        ("2D", "DIGITAL_RELAY", "#2563EB", "", "2D Relay"),
        ("3D", "DIGITAL_RELAY", "#059669", "", "3D Relay"),
    ]
    for dim_s, mode_s, col, dash, _ in series:
        sub = sorted([r for r in perc["rows"] if r["dim"] == dim_s and r["mode"] == mode_s], key=lambda r: r["death_f"])
        pts = " ".join(f"{sx_f(r['death_f']):.1f},{mt + ph - r['mi_bits']*ph:.1f}" for r in sub)
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4" {dash}/>')
        for r in sub:
            lines.append(f'<circle cx="{sx_f(r["death_f"]):.1f}" cy="{mt + ph - r["mi_bits"]*ph:.1f}" r="3.0" fill="{col}"/>')

    for ft in [0, 20, 40, 60, 80]:
        lines.append(f'<text x="{sx_f(ft/100):.1f}" y="{mt+ph+15}" text-anchor="middle" class="tick">{ft}%</text>')
    lines.append(f'<text x="{x0+pw/2:.1f}" y="{mt+ph+32}" text-anchor="middle" class="tick">Permanent cell-death fraction f</text>')
    lines.append(f'<text x="15" y="{mt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 15 {mt+ph/2:.1f})" class="tick">Shannon Mutual Info I(Cue; Far) [bits]</text>')
    # Legend row below Panel A
    for idx, (_, _, col, dash, lbl) in enumerate(series):
        lx = x0 + (idx % 2) * 135
        ly = mt + ph + 48 + (idx // 2) * 16
        lines.append(f'<line x1="{lx}" y1="{ly-3}" x2="{lx+16}" y2="{ly-3}" stroke="{col}" stroke-width="2.3" {dash}/>')
        lines.append(f'<text x="{lx+20}" y="{ly}" class="leg">{lbl}</text>')

    # ---- Panel B: Universal Eigen Copy-Fidelity Collapse (4 Alien Substrates) ----
    x1 = ml + pw + gap
    lines.append(f'<text x="{x1+pw/2:.1f}" y="{mt-14}" text-anchor="middle" class="panel-t">B. Universal Eigen Collapse (4 Substrates)</text>')
    for pct in [0, 25, 50, 75, 100]:
        y = mt + ph - (pct / 100.0) * ph
        lines.append(f'<line x1="{x1}" y1="{y:.1f}" x2="{x1+pw}" y2="{y:.1f}" stroke="#E5E7EB"/>')
        lines.append(f'<text x="{x1-6}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')
    lines.append(f'<line x1="{x1}" y1="{mt}" x2="{x1}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<line x1="{x1}" y1="{mt+ph}" x2="{x1+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

    # X axis: log10(eta_scaled) where eta_scaled = alpha_group * G * mu * K_eff on [-1.6, +1.4]
    a_t = ec["tiled_alpha_r2"][0]
    a_u = ec["uncompressed_alpha_r2"][0]
    xmin, xmax = -1.6, 1.4

    def sx_eta(lv: float) -> float:
        lv_c = max(xmin, min(xmax, lv))
        return x1 + (lv_c - xmin) / (xmax - xmin) * pw

    # Exact theoretical universal curve y = exp(-10^lv)
    t_pts = []
    for i in range(61):
        lv = xmin + (xmax - xmin) * i / 60.0
        yv = math.exp(-(10.0 ** lv))
        t_pts.append(f"{sx_eta(lv):.1f},{mt + ph - yv*ph:.1f}")
    lines.append(f'<polyline points="{" ".join(t_pts)}" fill="none" stroke="#111827" stroke-width="2.2" stroke-dasharray="5,3"/>')

    grp_cols = {"CONT_NET": "#2563EB", "PURE_SORT": "#D97706", "2D_RD": "#7C3AED", "NEURAL": "#059669"}
    for p in ec["points"]:
        a = a_t if p["tiled"] else a_u
        eta_s = max(1e-4, a * p["eta_raw"])
        lv = math.log10(eta_s)
        px = sx_eta(lv)
        py = mt + ph - p["intact"] * ph
        col = grp_cols.get(p["group"], "#4B5563")
        if p["tiled"]:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{col}" fill-opacity="0.78"/>')
        else:
            lines.append(f'<rect x="{px-3.0:.1f}" y="{py-3.0:.1f}" width="6.0" height="6.0" fill="{col}" fill-opacity="0.72"/>')

    for lv_tick, lbl in [(-1.0, "0.1"), (0.0, "1.0"), (1.0, "10")]:
        lines.append(f'<text x="{sx_eta(lv_tick):.1f}" y="{mt+ph+15}" text-anchor="middle" class="tick">{lbl}</text>')
    lines.append(f'<text x="{x1+pw/2:.1f}" y="{mt+ph+32}" text-anchor="middle" class="tick">Effective noise load α·G·μ·K_eff (log)</text>')
    lines.append(f'<text x="{x1+pw-4:.1f}" y="{mt+14}" text-anchor="end" class="val" fill="#111827">R²(tiled)={ec["tiled_alpha_r2"][1]:.2f}, R²(uncomp)={ec["uncompressed_alpha_r2"][1]:.2f}</text>')
    for idx, (gk, glbl) in enumerate([("CONT_NET", "ODE Tissue"), ("PURE_SORT", "Sort Cells"), ("2D_RD", "2D Morph"), ("NEURAL", "NCA / MLP")]):
        lx = x1 + (idx % 2) * 135
        ly = mt + ph + 48 + (idx // 2) * 16
        lines.append(f'<circle cx="{lx+5}" cy="{ly-3}" r="3.5" fill="{grp_cols[gk]}"/>')
        lines.append(f'<text x="{lx+13}" y="{ly}" class="leg">{glbl}</text>')

    # ---- Panel C: Real BPTT-Trained Neural Nets (NCA 56b vs MLP 2016b) ----
    x2 = ml + 2 * (pw + gap)
    lines.append(f'<text x="{x2+pw/2:.1f}" y="{mt-14}" text-anchor="middle" class="panel-t">C. Trained Neural Nets: NCA(56b) vs MLP(2016b)</text>')
    for pct in [0, 25, 50, 75, 100]:
        y = mt + ph - (pct / 100.0) * ph
        lines.append(f'<line x1="{x2}" y1="{y:.1f}" x2="{x2+pw}" y2="{y:.1f}" stroke="#E5E7EB"/>')
        lines.append(f'<text x="{x2-6}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')
    lines.append(f'<line x1="{x2}" y1="{mt}" x2="{x2}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<line x1="{x2}" y1="{mt+ph}" x2="{x2+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

    by_nt = {(r["arch"], r["target"]): r for r in neur["rows"]}
    def _c01(r):
        m = [c["intact_85"] for c in r["copy_5gen"] if abs(c["mu"] - 0.01) < 1e-6]
        return m[0] if m else 0.0

    bars = [
        ("Graft+Hole", by_nt[("NCA_TILED", "M_pol")]["acc_graft_hole"], by_nt[("MLP_UNSHARED", "M_pol")]["acc_graft_hole"]),
        ("10x10 Scale", by_nt[("NCA_TILED", "M_ring")]["acc_scale_10x10"], by_nt[("MLP_UNSHARED", "M_ring")]["acc_scale_10x10"]),
        ("Copy μ=.01", _c01(by_nt[("NCA_TILED", "M_ring")]), _c01(by_nt[("MLP_UNSHARED", "M_ring")])),
        ("Mosaic(K↑)", by_nt[("NCA_TILED", "M_rand")]["acc_intact"], by_nt[("MLP_UNSHARED", "M_rand")]["acc_intact"]),
    ]
    gw = (pw - 12) / len(bars)
    bw = 21
    for i, (blbl, v_nca, v_mlp) in enumerate(bars):
        gx = x2 + 6 + i * gw + 6
        h1, h2 = v_nca * ph, v_mlp * ph
        lines.append(f'<rect x="{gx:.1f}" y="{mt+ph-h1:.1f}" width="{bw}" height="{h1:.1f}" fill="#2563EB" rx="2"/>')
        lines.append(f'<rect x="{gx+bw+3:.1f}" y="{mt+ph-h2:.1f}" width="{bw}" height="{h2:.1f}" fill="#DC2626" rx="2"/>')
        lines.append(f'<text x="{gx+bw/2:.1f}" y="{mt+ph-h1-4:.1f}" text-anchor="middle" class="val" fill="#2563EB">{v_nca*100:.0f}%</text>')
        lines.append(f'<text x="{gx+bw+3+bw/2:.1f}" y="{mt+ph-h2-4:.1f}" text-anchor="middle" class="val" fill="#DC2626">{v_mlp*100:.0f}%</text>')
        lines.append(f'<text x="{gx+bw+1.5:.1f}" y="{mt+ph+15}" text-anchor="middle" class="tick">{blbl}</text>')

    lines.append(f'<text x="{x2+pw/2:.1f}" y="{mt+ph+32}" text-anchor="middle" class="tick">Zero-shot tests &amp; Kolmogorov floor (Mosaic)</text>')
    lines.append(f'<rect x="{x2+12}" y="{mt+ph+42}" width="11" height="11" fill="#2563EB" rx="2"/>')
    lines.append(f'<text x="{x2+27}" y="{mt+ph+51}" class="leg">NCA_TILED (56b)</text>')
    lines.append(f'<rect x="{x2+135}" y="{mt+ph+42}" width="11" height="11" fill="#DC2626" rx="2"/>')
    lines.append(f'<text x="{x2+150}" y="{mt+ph+51}" class="leg">MLP_UNSHARED (2016b)</text>')

    lines.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    ET.parse(out_path)


def make_fig9_blind_prospective(base: str, out_path: str) -> None:
    with open(os.path.join(base, "out_universal", "universal_prospective.json")) as f:
        univ = json.load(f)
    p60 = univ["prospective_60"]

    W, H = 940, 410
    lines = _svg_header(W, H)
    lines.append(
        '<text x="30" y="26" class="title">Fig 9. 60-System Blind Prospective Prediction &amp; Single-Edit Rescue (Zero Simulation Access)</text>'
    )
    lines.append(
        f'<text x="30" y="44" class="subtitle">Pure analytical bounds predicted PASS/FAIL ({p60["verdict_acc"]*100:.1f}%), exact failing wall ({p60["wall_diagnosis_acc"]*100:.1f}%), '
        f'and single minimal rescue edit ({p60["minimal_edit_rescue_rate"]*100:.1f}% vs {p60["wrong_edit_control_rate"]*100:.1f}% wrong-edit control).</text>'
    )

    # Left panel: Overall 4 headline bars
    ml, mt = 58, 92
    pw, ph = 350, 235
    lines.append(f'<text x="{ml+pw/2:.1f}" y="{mt-14}" text-anchor="middle" class="panel-t">A. Blind Prospective Headlines (n = 60 Unseen Systems)</text>')
    for pct in [0, 25, 50, 75, 100]:
        y = mt + ph - (pct / 100.0) * ph
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#E5E7EB"/>')
        lines.append(f'<text x="{ml-7}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')
    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

    headlines = [
        ("PASS/FAIL", p60["verdict_acc"], "#2563EB"),
        ("5-Way Wall", p60["wall_diagnosis_acc"], "#7C3AED"),
        ("Theory Rescue", p60["minimal_edit_rescue_rate"], "#059669"),
        ("Control Edit", p60["wrong_edit_control_rate"], "#DC2626"),
    ]
    bw = 56
    step = (pw - 24) / len(headlines)
    for i, (lbl, val, col) in enumerate(headlines):
        bx = ml + 12 + i * step + (step - bw) / 2
        bh = val * ph
        lines.append(f'<rect x="{bx:.1f}" y="{mt+ph-bh:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        lines.append(f'<text x="{bx+bw/2:.1f}" y="{mt+ph-bh-6:.1f}" text-anchor="middle" class="val" fill="{col}">{val*100:.1f}%</text>')
        lines.append(f'<text x="{bx+bw/2:.1f}" y="{mt+ph+17}" text-anchor="middle" class="tick">{lbl}</text>')

    # Right panel: Per-wall diagnosis & rescue breakdown
    rx = 472
    rpw = 430
    lines.append(f'<text x="{rx+rpw/2:.1f}" y="{mt-14}" text-anchor="middle" class="panel-t">B. Single-Edit Rescue vs. Control by Diagnosed Wall</text>')
    for pct in [0, 25, 50, 75, 100]:
        y = mt + ph - (pct / 100.0) * ph
        lines.append(f'<line x1="{rx}" y1="{y:.1f}" x2="{rx+rpw}" y2="{y:.1f}" stroke="#E5E7EB"/>')
        lines.append(f'<text x="{rx-7}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')
    lines.append(f'<line x1="{rx}" y1="{mt}" x2="{rx}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<line x1="{rx}" y1="{mt+ph}" x2="{rx+rpw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')

    wall_order = [
        ("KOLMOGOROV_FLOOR", "Kolmogorov\nFloor"),
        ("EIGEN_CEILING", "Eigen\nCeiling"),
        ("PERCOLATION_CUTOFF", "Percolation\nCutoff"),
        ("LEAKY_ATTENUATION", "Leaky\nAtten."),
    ]
    bw2 = 28
    gw2 = (rpw - 20) / len(wall_order)
    by_w = p60["by_predicted_wall"]
    for i, (wk, wlbl) in enumerate(wall_order):
        d = by_w.get(wk, {"n": 0, "rescue_ok": 0, "ctrl_ok": 0})
        nn = max(1, d["n"])
        vr = d["rescue_ok"] / nn
        vc = d["ctrl_ok"] / nn
        gx = rx + 10 + i * gw2 + 16
        hr, hc = vr * ph, vc * ph
        lines.append(f'<rect x="{gx:.1f}" y="{mt+ph-hr:.1f}" width="{bw2}" height="{hr:.1f}" fill="#059669" rx="2.5"/>')
        lines.append(f'<rect x="{gx+bw2+4:.1f}" y="{mt+ph-hc:.1f}" width="{bw2}" height="{hc:.1f}" fill="#DC2626" rx="2.5"/>')
        lines.append(f'<text x="{gx+bw2/2:.1f}" y="{mt+ph-hr-5:.1f}" text-anchor="middle" class="val" fill="#059669">{vr*100:.0f}%</text>')
        lines.append(f'<text x="{gx+bw2+4+bw2/2:.1f}" y="{mt+ph-hc-5:.1f}" text-anchor="middle" class="val" fill="#DC2626">{vc*100:.0f}%</text>')
        parts = wlbl.split("\n")
        lines.append(f'<text x="{gx+bw2+2:.1f}" y="{mt+ph+15}" text-anchor="middle" class="tick">{parts[0]}</text>')
        lines.append(f'<text x="{gx+bw2+2:.1f}" y="{mt+ph+27}" text-anchor="middle" class="tick">{parts[1]} (n={d["n"]})</text>')

    lines.append(f'<rect x="{rx+75}" y="{mt+ph+44}" width="11" height="11" fill="#059669" rx="2"/>')
    lines.append(f'<text x="{rx+90}" y="{mt+ph+53}" class="leg">Theory minimal edit</text>')
    lines.append(f'<rect x="{rx+230}" y="{mt+ph+44}" width="11" height="11" fill="#DC2626" rx="2"/>')
    lines.append(f'<text x="{rx+245}" y="{mt+ph+53}" class="leg">Wrong-wall control edit</text>')

    lines.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    ET.parse(out_path)


def main() -> None:
    base = "/Users/rahim/Downloads/control-leverage-probe"
    fig_dir = os.path.join(base, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    p8 = os.path.join(fig_dir, "fig8_universal_collapse.svg")
    p9 = os.path.join(fig_dir, "fig9_blind_prospective.svg")
    make_fig8_universal_collapse(base, p8)
    make_fig9_blind_prospective(base, p9)
    print("Valid landmark SVGs generated:\n ", p8, "\n ", p9)


if __name__ == "__main__":
    main()
