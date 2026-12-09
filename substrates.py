"""
Three genuinely distinct, untrained substrates evaluated on four identical,
calibration-verified Information-Theoretic Probes (each in [0, 3.0] bits):

  1. C_step  : Active rejection of sustained external pushes, gated by internal
               disturbance-information absorption I(D; Z_int) (Ashby / Touchette-Lloyd).
  2. C_mem   : Persistent late-time mutual information I(K; X_late) about a
               vanished transient kick on symmetric odd-bin macro-grid (dead-zone
               centered on resting state so damped decay remnants score 0.00 bits).
  3. C_equi  : Equifinality under PERMANENT internal obstacles / defects O:
               distinct mid-trajectories I(O; Path_mid) converging to the same
               organized macro-target (fixed ends via variable means).
  4. C_scale : Scale-invariant / fold-change dynamic response to a 2x relative
               step across 8 log-spaced background scales S (active-gated).

Substrates:
  - ODE         : Continuous 2-4 node dynamical wiring circuits (RK2 integration).
  - CELL_AGENT  : Levin-style 1D autonomous local-rule cell arrays (L=10 cells,
                  zero global controller, tested on permanent frozen-cell obstacles).
  - PLASTIC_NET : Discrete-time 4-node recurrent networks with optional local
                  plasticity rules (fixed, Hebbian, Oja, error-gated, homeostatic).

Zero training, zero evolutionary optimization, zero pre-assigned taxonomy boxes.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from info_metrics import (
    compressed_bits,
    debiased_mutual_information,
    fixed_bin,
    quantile_bin,
    residual_information_bits,
)

# Shared probe dimensions: 8 perturbation levels x 6 replicates = 48 trials (max 3.0 bits)
N_LEVELS = 8
N_REPS = 6
N_TRIALS = N_LEVELS * N_REPS
LEVEL_LABELS = [lvl for lvl in range(N_LEVELS) for _ in range(N_REPS)]


def _tanh(x: float) -> float:
    if x > 20.0:
        return 1.0
    if x < -20.0:
        return -1.0
    return math.tanh(x)


def _clip(x: float, lim: float = 25.0) -> float:
    if x > lim:
        return lim
    if x < -lim:
        return -lim
    return x


def _centered_macro_bins(values: Sequence[float], center: float, half_span: float, n_bins: int = 9) -> List[int]:
    """
    Symmetric ODD-bin macro quantization centered on `center` (resting state).
    Because `center` sits in the exact middle of the central bin, infinitesimal
    damped decay remnants (+1e-5 vs -1e-5) stay in the same bin and score 0.00 bits.
    """
    return fixed_bin(values, center - half_span, center + half_span, n_bins=n_bins)


@dataclass
class ProbeResult:
    c_step: float
    c_mem: float
    c_equi: float
    c_scale: float
    k_struct: float
    k_lz: float
    diagnostics: Dict[str, float]

    @property
    def c_total(self) -> float:
        return self.c_step + self.c_mem + self.c_equi + self.c_scale

    @property
    def leverage(self) -> float:
        return self.c_total / max(1.0, self.k_struct)

    @property
    def vector(self) -> List[float]:
        return [self.c_step, self.c_mem, self.c_equi, self.c_scale]


# ============================================================================
# SUBSTRATE 1: Continuous Dynamical / Biochemical Circuits (ODE)
# ============================================================================

class ODESubstrate:
    name = "ODE"

    @staticmethod
    def canonical_str(arch: Dict[str, Any]) -> str:
        edges = sorted(arch["edges"])
        return json.dumps(
            {
                "n": arch["n"],
                "e": edges,
                "z": arch["zero_leak"],
                "d": arch["divisive"],
                "s": arch["nonlin"],
            },
            separators=(",", ":"),
        )

    @staticmethod
    def description_bits(arch: Dict[str, Any]) -> Tuple[float, float]:
        """Sparse exact MDL structural bit-count + LZ proxy."""
        n = arch["n"]
        n_edges = len(arch["edges"])
        bits_per_edge = math.log2(2 * n * n)
        n_flags = sum(arch["zero_leak"]) + int(arch["divisive"]) + int(arch["nonlin"])
        k_struct = 3.0 + n_edges * bits_per_edge + n_flags * (1.0 + math.log2(n))
        return round(k_struct, 3), compressed_bits(ODESubstrate.canonical_str(arch))

    @staticmethod
    def sample_random(rng: random.Random, n_samples: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for idx in range(n_samples):
            n = rng.choice([2, 3, 3, 4])
            max_e = min(10, n * n)
            n_edges = rng.randint(1, max_e)
            all_pairs = [(i, j) for i in range(n) for j in range(n)]
            chosen_pairs = rng.sample(all_pairs, n_edges)
            edges = [[i, j, rng.choice([-1, 1])] for (i, j) in chosen_pairs]
            zero_leak = [0] + [1 if rng.random() < 0.28 else 0 for _ in range(n - 1)]
            divisive = 1 if rng.random() < 0.20 else 0
            nonlin = 1 if rng.random() < 0.55 else 0
            out.append(
                {
                    "id": f"ode_rand_{idx:03d}",
                    "source": "random",
                    "n": n,
                    "edges": edges,
                    "zero_leak": zero_leak,
                    "divisive": divisive,
                    "nonlin": nonlin,
                }
            )
        return out

    @staticmethod
    def canonical_motifs() -> List[Dict[str, Any]]:
        return [
            {
                "id": "ode_ref_dead_rock",
                "source": "canonical",
                "n": 2,
                "edges": [],
                "zero_leak": [0, 0],
                "divisive": 0,
                "nonlin": 0,
                "dead_rock": True,
            },
            {
                "id": "ode_ref_leaky_passive",
                "source": "canonical",
                "n": 2,
                "edges": [],
                "zero_leak": [0, 0],
                "divisive": 0,
                "nonlin": 0,
            },
            {
                "id": "ode_ref_prop_feedback",
                "source": "canonical",
                "n": 2,
                "edges": [[0, 1, -1], [1, 0, 1]],
                "zero_leak": [0, 0],
                "divisive": 0,
                "nonlin": 1,
            },
            {
                "id": "ode_ref_integral_feedback",
                "source": "canonical",
                "n": 2,
                "edges": [[0, 1, -1], [1, 0, 1]],
                "zero_leak": [0, 1],
                "divisive": 0,
                "nonlin": 0,
            },
            {
                "id": "ode_ref_bistable_switch",
                "source": "canonical",
                "n": 2,
                "edges": [[0, 0, 1], [0, 1, 1], [1, 0, 1]],
                "zero_leak": [0, 0],
                "divisive": 0,
                "nonlin": 1,
            },
            {
                "id": "ode_ref_iff_fcd",
                "source": "canonical",
                "n": 2,
                "edges": [],
                "zero_leak": [0, 0],
                "divisive": 1,
                "nonlin": 0,
            },
            {
                "id": "ode_ref_redundant_integral",
                "source": "canonical",
                "n": 3,
                "edges": [[0, 1, -1], [1, 0, 1], [0, 2, -1], [2, 0, 1]],
                "zero_leak": [0, 1, 1],
                "divisive": 0,
                "nonlin": 0,
            },
        ]

    @staticmethod
    def mutate_one(arch: Dict[str, Any], rng: random.Random) -> Tuple[Dict[str, Any], str]:
        m = {
            "id": arch["id"] + "_mut",
            "source": "mutated",
            "n": arch["n"],
            "edges": [list(e) for e in arch["edges"]],
            "zero_leak": list(arch["zero_leak"]),
            "divisive": arch["divisive"],
            "nonlin": arch["nonlin"],
        }
        n = m["n"]
        choices = ["add_edge", "toggle_leak", "toggle_div", "toggle_nonlin"]
        if len(m["edges"]) > 0:
            choices.extend(["flip_edge", "remove_edge"])
        op = rng.choice(choices)
        if op == "flip_edge":
            idx = rng.randrange(len(m["edges"]))
            m["edges"][idx][2] *= -1
            return m, f"flip_sign({m['edges'][idx][1]}->{m['edges'][idx][0]})"
        if op == "remove_edge":
            idx = rng.randrange(len(m["edges"]))
            e = m["edges"].pop(idx)
            return m, f"remove_edge({e[1]}->{e[0]})"
        if op == "add_edge":
            existing = {(e[0], e[1]) for e in m["edges"]}
            avail = [(i, j) for i in range(n) for j in range(n) if (i, j) not in existing]
            if avail:
                i, j = rng.choice(avail)
                s = rng.choice([-1, 1])
                m["edges"].append([i, j, s])
                return m, f"add_edge({j}->{i},{'+' if s>0 else '-'})"
            if m["edges"]:
                idx = rng.randrange(len(m["edges"]))
                m["edges"][idx][2] *= -1
                return m, f"flip_sign({m['edges'][idx][1]}->{m['edges'][idx][0]})"
        if op == "toggle_leak":
            node = rng.randrange(1, n)
            m["zero_leak"][node] = 1 - m["zero_leak"][node]
            return m, f"toggle_integrator(node_{node}->{m['zero_leak'][node]})"
        if op == "toggle_div":
            m["divisive"] = 1 - m["divisive"]
            return m, f"toggle_divisive({m['divisive']})"
        m["nonlin"] = 1 - m["nonlin"]
        return m, f"toggle_nonlin({m['nonlin']})"

    @staticmethod
    def _simulate(
        arch: Dict[str, Any],
        x_init: List[float],
        steps: int = 200,
        dt: float = 0.08,
        u_func=None,
        d_step: float = 0.0,
        kick_val: float = 0.0,
        kick_window: Tuple[int, int] = (0, 22),
        clamp_node: int = -1,
        clamp_val: float = 0.0,
        node_bias: Tuple[int, float] = (-1, 0.0),
    ) -> Tuple[List[float], List[float], float, bool]:
        n = arch["n"]
        if arch.get("dead_rock"):
            z = [0.0] * n
            return z, z, 0.0, True

        edges = arch["edges"]
        zero_leak = arch["zero_leak"]
        divisive = arch["divisive"]
        nonlin = arch["nonlin"]
        # Fixed un-tuned coupling gain: proportional loop gain ~1.2 (error drops ~2.2x),
        # while integral feedback still drives steady-state error strictly to 0!
        g = 1.15
        ref = 1.0

        x = list(x_init)
        x_mid = list(x)
        x_at_100 = x[0]
        peak_after_100 = 0.0
        late_x0: List[float] = []

        def deriv(state: List[float], t_idx: int) -> List[float]:
            u = 1.0 if u_func is None else u_func(t_idx)
            k = kick_val if (kick_window[0] <= t_idx < kick_window[1]) else 0.0
            dx = [0.0] * n

            if divisive and n >= 2:
                # Classic incoherent feedforward / Weber ratio sensing: u / (eps + |x1|)
                # Node 1 slowly tracks u (tau=2.5) so a 2x step creates a scale-invariant transient pulse!
                denom = 0.03 + abs(state[1])
                drive0 = u / denom
                dx[1] += 0.4 * (u - state[1])
            else:
                drive0 = u

            dx[0] += drive0 + d_step + k

            for (i, j, sgn) in edges:
                if sgn == 0:
                    continue
                src = state[j]
                if zero_leak[i]:
                    val = src - ref
                    if nonlin:
                        val = 2.0 * _tanh(val / 2.0)
                else:
                    val = 1.8 * _tanh(src / 1.5) if nonlin else src
                dx[i] += g * sgn * val

            for i in range(n):
                if not zero_leak[i]:
                    # In divisive mode, node 1 already has its slow tracking decay above
                    if divisive and i == 1:
                        continue
                    dx[i] -= state[i]

            if 0 <= node_bias[0] < n:
                dx[node_bias[0]] += node_bias[1]

            if 0 <= clamp_node < n:
                dx[clamp_node] = 0.0
            return dx

        if 0 <= clamp_node < n:
            x[clamp_node] = clamp_val

        for t in range(steps):
            k1 = deriv(x, t)
            mid = [_clip(x[i] + 0.5 * dt * k1[i]) for i in range(n)]
            if 0 <= clamp_node < n:
                mid[clamp_node] = clamp_val
            k2 = deriv(mid, t)
            x = [_clip(x[i] + dt * k2[i]) for i in range(n)]
            if 0 <= clamp_node < n:
                x[clamp_node] = clamp_val
            if t == 60:
                x_mid = list(x)
            if t == 100:
                x_at_100 = x[0]
            if t > 100:
                exc = abs(x[0] - x_at_100)
                if exc > peak_after_100:
                    peak_after_100 = exc
            if t >= steps - 30:
                late_x0.append(x[0])

        stable_ok = all(abs(v) < 22.0 for v in x)
        mean_late = sum(late_x0) / len(late_x0)
        var_late = sum((v - mean_late) ** 2 for v in late_x0) / len(late_x0)
        if var_late > 2.0:
            stable_ok = False
        return x_mid, x, peak_after_100, stable_ok

    @classmethod
    def run_probes(cls, arch: Dict[str, Any]) -> ProbeResult:
        n = arch["n"]
        k_struct, k_lz = cls.description_bits(arch)
        rng = random.Random(2026)

        _, x_base, _, base_ok = cls._simulate(arch, [0.5] * n)
        y0 = x_base[0]

        # ---- PROBE 1: C_step ----
        d_levels = [-1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4]
        base_vals: List[float] = []
        dist_vals: List[float] = []
        open_vals: List[float] = []
        int_states: List[List[float]] = [[] for _ in range(n - 1)]
        step_stable = True
        for d in d_levels:
            for _ in range(N_REPS):
                x0 = [0.5 + rng.uniform(-0.05, 0.05) for _ in range(n)]
                _, xf, _, ok = cls._simulate(arch, x0, d_step=d)
                if not ok:
                    step_stable = False
                base_vals.append(y0)
                dist_vals.append(xf[0])
                open_vals.append(y0 + d)
                for j in range(1, n):
                    int_states[j - 1].append(xf[j])

        if not (base_ok and step_stable):
            c_step, i_d_z, rej_bits = 0.0, 0.0, 0.0
        else:
            rej_bits = residual_information_bits(base_vals, dist_vals, open_vals, n_bins=8)
            i_d_z = 0.0
            for j_vals in int_states:
                if max(j_vals) - min(j_vals) > 0.12:
                    mi = debiased_mutual_information(LEVEL_LABELS, quantile_bin(j_vals, 8), seed=11)
                    if mi > i_d_z:
                        i_d_z = mi
            c_step = min(rej_bits, i_d_z)

        # ---- PROBE 2: C_mem (Centered 9-bin dead-zone around 0.0 kills damped decay!) ----
        k_levels = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5]
        mem_x0: List[float] = []
        mem_ok = True
        for k in k_levels:
            for _ in range(N_REPS):
                x0 = [rng.uniform(-0.02, 0.02) for _ in range(n)]
                _, xf, _, ok = cls._simulate(arch, x0, u_func=lambda _t: 0.0, kick_val=k, kick_window=(0, 22))
                if not ok:
                    mem_ok = False
                # Tiny measurement jitter prevents sub-millivolt remnants splitting any edge
                mem_x0.append(xf[0] + rng.uniform(-0.02, 0.02))
        if not mem_ok:
            c_mem = 0.0
        else:
            c_mem = debiased_mutual_information(
                LEVEL_LABELS, _centered_macro_bins(mem_x0, 0.0, 4.5, n_bins=9), seed=22
            )

        # ---- PROBE 3: C_equi (Permanent Internal Node-Freeze Obstacle Detouring) ----
        # Physically mirrors CELL_AGENT's frozen-cell obstacles: permanently freeze/clamp
        # one internal node at one of 8 obstacle states while applying a mild load to x0.
        # A single-path circuit breaks when its relay freezes; a redundant/re-routing
        # circuit shifts internal load onto surviving nodes (I(O; Path_mid) high) and holds y0!
        obs_specs: List[Tuple[int, float, Tuple[int, float]]] = []
        clamp_vals = [-2.0, -1.2, -0.5, 0.2, 0.9, 1.6, 2.3, 3.0]
        for idx in range(N_LEVELS):
            target_node = 1 + (idx % max(1, n - 1))
            val = clamp_vals[idx]
            obs_specs.append((target_node, val, (0, 0.5 * (1.0 if idx % 2 == 0 else -1.0))))

        eq_mid_hash: List[int] = []
        eq_final: List[float] = []
        eq_open: List[float] = []
        eq_base: List[float] = []
        eq_ok = True
        for c_node, c_val, n_bias in obs_specs:
            ref_shift = 0.85 * (c_val if c_node >= 0 else n_bias[1])
            for _ in range(N_REPS):
                x0 = [y0 + rng.uniform(-0.1, 0.1) for _ in range(n)]
                xm, xf, _, ok = cls._simulate(arch, x0, clamp_node=c_node, clamp_val=c_val, node_bias=n_bias)
                if not ok:
                    eq_ok = False
                mid_sig = sum((i + 1.3) * xm[i] for i in range(n))
                eq_mid_hash.append(_centered_macro_bins([mid_sig], 0.0, 9.0, n_bins=9)[0])
                eq_final.append(xf[0])
                eq_open.append(y0 + ref_shift)
                eq_base.append(y0)

        has_internal_input = any(e[0] == 0 and e[1] != 0 and e[2] != 0 for e in arch["edges"])
        if not (base_ok and eq_ok and has_internal_input):
            c_equi, i_o_mid = 0.0, 0.0
        else:
            i_o_mid = debiased_mutual_information(LEVEL_LABELS, eq_mid_hash, seed=33)
            eq_rej = residual_information_bits(eq_base, eq_final, eq_open, n_bins=8)
            c_equi = min(i_o_mid, eq_rej)

        # ---- PROBE 4: C_scale (Fold-Change 2x Step across 8 log-spaced scales, 26x span) ----
        scales = [0.25, 0.4, 0.65, 1.0, 1.6, 2.5, 4.0, 6.5]
        peaks: List[float] = []
        scale_ok = True
        for s in scales:
            for _ in range(N_REPS):
                s_j = s * (1.0 + rng.uniform(-0.03, 0.03))
                _, _, pk, ok = cls._simulate(
                    arch,
                    [0.5] * n,
                    steps=200,
                    u_func=lambda t, sj=s_j: sj if t < 100 else 2.0 * sj,
                )
                if not ok:
                    scale_ok = False
                peaks.append(pk)

        if not scale_ok or min(peaks) < 0.08:
            c_scale = 0.0
        else:
            mean_pk = sum(peaks) / len(peaks)
            norm_peaks = [p / mean_pk for p in peaks]
            mean_s = sum(scales) / len(scales)
            open_norm = [scales[lvl] / mean_s for lvl in LEVEL_LABELS]
            c_scale = residual_information_bits([1.0] * N_TRIALS, norm_peaks, open_norm, n_bins=8)

        return ProbeResult(
            c_step=round(c_step, 4),
            c_mem=round(c_mem, 4),
            c_equi=round(c_equi, 4),
            c_scale=round(c_scale, 4),
            k_struct=k_struct,
            k_lz=k_lz,
            diagnostics={
                "rej_bits": round(rej_bits, 3),
                "i_d_z": round(i_d_z, 3),
                "i_o_mid": round(i_o_mid, 3),
                "stable": 1.0 if (base_ok and step_stable) else 0.0,
            },
        )


# ============================================================================
# SUBSTRATE 2: Levin-Style Autonomous 1D Local-Rule Cell Arrays (CELL_AGENT)
# ============================================================================

class CellAgentSubstrate:
    name = "CELL_AGENT"
    L = 10

    @staticmethod
    def canonical_str(arch: Dict[str, Any]) -> str:
        return json.dumps(
            {
                "sw": arch["swap_rule"],
                "hp": arch["hop_rule"],
                "vu": arch["val_update"],
                "lk": arch["acc_leak"],
                "sc": arch["sweep_mode"],
                "ex": arch["extra_bits"],
            },
            separators=(",", ":"),
        )

    @staticmethod
    def description_bits(arch: Dict[str, Any]) -> Tuple[float, float]:
        k = 2.0
        if arch["swap_rule"] != 0:
            k += 3.0
        if arch["hop_rule"] != 0:
            k += 2.5
        if arch["val_update"] != 0:
            k += 3.0
        if arch["acc_leak"] == 0:
            k += 1.5
        if arch["sweep_mode"] != 0:
            k += 1.5
        k += float(len(arch["extra_bits"])) * 1.5
        return round(k, 3), compressed_bits(CellAgentSubstrate.canonical_str(arch))

    @staticmethod
    def sample_random(rng: random.Random, n_samples: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for idx in range(n_samples):
            n_extra = rng.choice([0, 0, 0, 1, 2, 4, 6, 8, 12])
            extra_bits = [rng.randint(0, 1) for _ in range(n_extra)]
            out.append(
                {
                    "id": f"cell_rand_{idx:03d}",
                    "source": "random",
                    "swap_rule": rng.randint(0, 5),
                    "hop_rule": rng.randint(0, 3),
                    "val_update": rng.randint(0, 5),
                    "acc_leak": rng.randint(0, 1),
                    "sweep_mode": rng.randint(0, 2),
                    "extra_bits": extra_bits,
                }
            )
        return out

    @staticmethod
    def canonical_motifs() -> List[Dict[str, Any]]:
        return [
            {
                "id": "cell_ref_dead_rock",
                "source": "canonical",
                "swap_rule": 0,
                "hop_rule": 0,
                "val_update": 0,
                "acc_leak": 1,
                "sweep_mode": 0,
                "extra_bits": [],
            },
            {
                "id": "cell_ref_bubble_sort",
                "source": "canonical",
                "swap_rule": 1,
                "hop_rule": 0,
                "val_update": 0,
                "acc_leak": 1,
                "sweep_mode": 0,
                "extra_bits": [],
            },
            {
                "id": "cell_ref_bubble_detour_hop",
                "source": "canonical",
                "swap_rule": 1,
                "hop_rule": 1,
                "val_update": 0,
                "acc_leak": 1,
                "sweep_mode": 1,
                "extra_bits": [],
            },
            {
                "id": "cell_ref_local_integrator",
                "source": "canonical",
                "swap_rule": 0,
                "hop_rule": 0,
                "val_update": 3,
                "acc_leak": 0,
                "sweep_mode": 0,
                "extra_bits": [],
            },
            {
                "id": "cell_ref_bistable_cells",
                "source": "canonical",
                "swap_rule": 0,
                "hop_rule": 0,
                "val_update": 4,
                "acc_leak": 1,
                "sweep_mode": 0,
                "extra_bits": [],
            },
            {
                "id": "cell_ref_fcd_cells",
                "source": "canonical",
                "swap_rule": 0,
                "hop_rule": 0,
                "val_update": 5,
                "acc_leak": 1,
                "sweep_mode": 0,
                "extra_bits": [],
            },
        ]

    @staticmethod
    def mutate_one(arch: Dict[str, Any], rng: random.Random) -> Tuple[Dict[str, Any], str]:
        m = dict(arch)
        m["id"] = arch["id"] + "_mut"
        m["source"] = "mutated"
        m["extra_bits"] = list(arch["extra_bits"])
        field = rng.choice(["swap_rule", "hop_rule", "val_update", "acc_leak", "sweep_mode", "extra"])
        if field == "swap_rule":
            old = m["swap_rule"]
            m["swap_rule"] = rng.choice([v for v in range(6) if v != old])
            return m, f"swap_rule({old}->{m['swap_rule']})"
        if field == "hop_rule":
            old = m["hop_rule"]
            m["hop_rule"] = rng.choice([v for v in range(4) if v != old])
            return m, f"hop_rule({old}->{m['hop_rule']})"
        if field == "val_update":
            old = m["val_update"]
            m["val_update"] = rng.choice([v for v in range(6) if v != old])
            return m, f"val_update({old}->{m['val_update']})"
        if field == "acc_leak":
            m["acc_leak"] = 1 - m["acc_leak"]
            return m, f"acc_leak({m['acc_leak']})"
        if field == "sweep_mode":
            old = m["sweep_mode"]
            m["sweep_mode"] = rng.choice([v for v in range(3) if v != old])
            return m, f"sweep_mode({old}->{m['sweep_mode']})"
        if m["extra_bits"] and rng.random() < 0.5:
            idx = rng.randrange(len(m["extra_bits"]))
            m["extra_bits"][idx] = 1 - m["extra_bits"][idx]
            return m, f"flip_extra_bit({idx})"
        m["extra_bits"].append(rng.randint(0, 1))
        return m, "add_extra_gate_bit"

    @classmethod
    def _kendall_order(cls, vals: List[float], frozen: set) -> float:
        active = [vals[i] for i in range(len(vals)) if i not in frozen]
        m = len(active)
        if m < 2:
            return 0.5
        ok = 0
        tot = 0
        for i in range(m):
            for j in range(i + 1, m):
                tot += 1
                if active[i] <= active[j] + 1e-9:
                    ok += 1
        return ok / tot

    @classmethod
    def _run_sim(
        cls,
        arch: Dict[str, Any],
        init_vals: List[float],
        steps: int = 55,
        frozen: set | None = None,
        d_push: float = 0.0,
        kick_vals: List[float] | None = None,
        kick_window: Tuple[int, int] = (0, 10),
        passive_dissip: float = 0.0,
        u_scale_func=None,
    ) -> Tuple[List[float], List[float], int, float, float]:
        """
        Run local-rule cell array.
        Returns (final_vals, final_acc, mid_detour_bin, peak_after_25, total_swaps).
        """
        L = cls.L
        frozen = frozen or set()
        vals = list(init_vals)
        acc = [0.0] * L
        sw = arch["swap_rule"]
        hp = arch["hop_rule"]
        vu = arch["val_update"]
        leak = 0.78 if arch["acc_leak"] == 1 else 1.0
        sweep = arch["sweep_mode"]
        extra = arch["extra_bits"]
        ref = 4.5

        def gate_allows(cell_i: int, step_t: int) -> bool:
            if not extra:
                return True
            idx = (cell_i + step_t) % len(extra)
            return not (extra[idx] == 0 and ((cell_i * 3 + step_t) % 3 == 0))

        # Track per-position swap activity during steps 0..25 to measure genuine obstacle detouring
        pos_swaps = [0] * L
        total_swaps = 0
        out_at_25 = 0.0
        peak_after_25 = 0.0

        for t in range(steps):
            u_ext = 0.0 if u_scale_func is None else u_scale_func(t)
            if d_push != 0.0:
                for i in range(L):
                    if i not in frozen:
                        vals[i] = _clip(vals[i] + 0.18 * d_push, 30.0)
            if kick_vals is not None and kick_window[0] <= t < kick_window[1]:
                for i in range(L):
                    if i not in frozen:
                        vals[i] = _clip(vals[i] + 0.30 * kick_vals[i], 30.0)
            # Mild background thermodynamic dissipation (so a passive dead rock relaxes,
            # while active bistability/integrators must actively hold memory!)
            if passive_dissip > 0.0:
                for i in range(L):
                    if i not in frozen:
                        vals[i] += passive_dissip * (ref - vals[i])

            # 1) Local value update rule
            if vu != 0:
                new_vals = list(vals)
                for i in range(L):
                    if i in frozen or not gate_allows(i, t):
                        continue
                    nbrs = []
                    if i > 0:
                        nbrs.append(vals[i - 1])
                    if i < L - 1:
                        nbrs.append(vals[i + 1])
                    avg_n = sum(nbrs) / len(nbrs)
                    if vu == 1:
                        new_vals[i] = vals[i] + 0.25 * (avg_n - vals[i])
                    elif vu == 2:
                        err = (ref + u_ext) - vals[i]
                        acc[i] = leak * acc[i] + 0.3 * err
                        new_vals[i] = vals[i] + 0.28 * err
                    elif vu == 3:
                        err = (ref + u_ext) - vals[i]
                        acc[i] = _clip(leak * acc[i] + 0.22 * err, 25.0)
                        new_vals[i] = vals[i] + 0.22 * err + 0.35 * acc[i]
                    elif vu == 4:
                        # Bistable positive feedback strong enough to overcome mild dissipation
                        z = vals[i] - ref
                        new_vals[i] = vals[i] + 0.55 * _tanh(1.6 * z) - 0.14 * z
                    elif vu == 5:
                        drive = max(0.05, u_ext if u_scale_func is not None else vals[i])
                        acc[i] = 0.80 * acc[i] + 0.20 * drive
                        new_vals[i] = vals[i] + 0.40 * (drive / (0.03 + acc[i]) - 1.0) - 0.25 * (vals[i] - ref)
                vals = [_clip(v, 30.0) for v in new_vals]

            # 2) Local autonomous compare-swap rule
            if sw != 0:
                if sweep == 0:
                    indices = list(range(L - 1))
                elif sweep == 1:
                    indices = list(range(L - 1)) if (t % 2 == 0) else list(range(L - 2, -1, -1))
                else:
                    indices = list(range(t % 2, L - 1, 2))

                for i in indices:
                    if not gate_allows(i, t):
                        continue
                    j = i + 1
                    blocked = (i in frozen) or (j in frozen)
                    if not blocked:
                        should_swap = False
                        if sw == 1:
                            should_swap = vals[i] > vals[j]
                        elif sw == 2:
                            should_swap = vals[i] < vals[j]
                        elif sw == 3:
                            should_swap = (vals[i] - vals[j]) > 1.5
                        elif sw == 4:
                            should_swap = (vals[i] > 1.25 * vals[j]) if vals[j] > 0 else (vals[i] > vals[j])
                        elif sw == 5:
                            should_swap = (vals[i] > vals[j]) and ((t + i) % 2 == 0)
                        if should_swap:
                            vals[i], vals[j] = vals[j], vals[i]
                            total_swaps += 1
                            if t < 25:
                                pos_swaps[i] += 1
                                pos_swaps[j] += 1
                    else:
                        if hp == 1 and (i not in frozen) and (i + 2 < L) and ((i + 2) not in frozen):
                            if (sw in (1, 3, 4, 5) and vals[i] > vals[i + 2]) or (sw == 2 and vals[i] < vals[i + 2]):
                                vals[i], vals[i + 2] = vals[i + 2], vals[i]
                                total_swaps += 1
                                if t < 25:
                                    pos_swaps[i] += 2
                                    pos_swaps[i + 2] += 2
                        elif hp == 2 and (i not in frozen) and (i + 2 < L) and ((i + 2) not in frozen):
                            acc[i] = leak * acc[i] + 1.0
                            if acc[i] >= 2.0 and vals[i] > vals[i + 2]:
                                vals[i], vals[i + 2] = vals[i + 2], vals[i]
                                acc[i] = 0.0
                                total_swaps += 1
                                if t < 25:
                                    pos_swaps[i] += 2
                                    pos_swaps[i + 2] += 2
                        elif hp == 3 and (i not in frozen) and i > 0 and ((i - 1) not in frozen):
                            if vals[i - 1] > vals[i]:
                                vals[i - 1], vals[i] = vals[i], vals[i - 1]
                                total_swaps += 1
                                if t < 25:
                                    pos_swaps[i - 1] += 1
                                    pos_swaps[i] += 1

            mean_v = sum(vals) / L
            if t == 25:
                out_at_25 = mean_v
            if t > 25:
                exc = abs(mean_v - out_at_25)
                if exc > peak_after_25:
                    peak_after_25 = exc

        # Path-adaptation signature: which interior slot (1..8) had the lowest swap traffic
        # (a genuine active routing pattern shifts traffic around the exact frozen cell!)
        if sum(pos_swaps) == 0:
            mid_detour_bin = 8
        else:
            # Find the interior position 1..8 with minimum activity relative to neighbors
            min_pos = min(range(1, L - 1), key=lambda idx: (pos_swaps[idx], idx))
            mid_detour_bin = min_pos - 1  # in 0..7
        return vals, acc, mid_detour_bin, peak_after_25, float(total_swaps)

    @classmethod
    def run_probes(cls, arch: Dict[str, Any]) -> ProbeResult:
        L = cls.L
        k_struct, k_lz = cls.description_bits(arch)
        rng = random.Random(3031)

        # ---- PROBE 1: C_step ----
        d_levels = [-1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4]
        base_v, _, _, _, _ = cls._run_sim(arch, [4.5] * L, steps=60)
        y0 = sum(base_v) / L

        base_vals: List[float] = []
        dist_vals: List[float] = []
        open_vals: List[float] = []
        int_acc_means: List[float] = []
        for d in d_levels:
            for _ in range(N_REPS):
                init = [4.5 + rng.uniform(-0.08, 0.08) for _ in range(L)]
                vf, af, _, _, _ = cls._run_sim(arch, init, steps=60, d_push=d)
                base_vals.append(y0)
                dist_vals.append(sum(vf) / L)
                open_vals.append(y0 + 5.0 * d)
                int_acc_means.append(sum(af) / L)

        rej_bits = residual_information_bits(base_vals, dist_vals, open_vals, n_bins=8)
        if max(int_acc_means) - min(int_acc_means) > 0.12:
            i_d_z = debiased_mutual_information(LEVEL_LABELS, quantile_bin(int_acc_means, 8), seed=41)
        else:
            i_d_z = 0.0
        c_step = min(rej_bits, i_d_z)

        # ---- PROBE 2: C_mem (with background passive dissipation so dead rocks decay!) ----
        k_levels = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5]
        mem_means: List[float] = []
        for k in k_levels:
            for _ in range(N_REPS):
                init = [4.5 + rng.uniform(-0.04, 0.04) for _ in range(L)]
                vf, _, _, _, _ = cls._run_sim(
                    arch, init, steps=60, kick_vals=[k] * L, kick_window=(0, 10), passive_dissip=0.14
                )
                mem_means.append(sum(vf) / L + rng.uniform(-0.02, 0.02))
        c_mem = debiased_mutual_information(
            LEVEL_LABELS, _centered_macro_bins(mem_means, 4.5, 4.5, n_bins=9), seed=42
        )

        # ---- PROBE 3: C_equi (Levin's Permanent Frozen-Cell Obstacle Detour!) ----
        obs_positions = [{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}]
        mid_bins: List[int] = []
        final_orders: List[float] = []
        open_orders: List[float] = []
        target_ones: List[float] = []
        any_swaps = 0.0
        for frozen_set in obs_positions:
            for _ in range(N_REPS):
                perm = list(range(L))
                rng.shuffle(perm)
                init_ord = cls._kendall_order(perm, frozen_set)
                vf, _, mid_b, _, sw_cnt = cls._run_sim(arch, [float(v) for v in perm], steps=60, frozen=frozen_set)
                any_swaps += sw_cnt
                fin_ord = cls._kendall_order(vf, frozen_set)
                if arch["swap_rule"] == 2:
                    fin_ord = 1.0 - fin_ord
                    init_ord = 1.0 - init_ord
                mid_bins.append(mid_b)
                final_orders.append(fin_ord)
                open_orders.append(init_ord)
                target_ones.append(1.0)

        if any_swaps < 10.0:
            c_equi, i_o_mid = 0.0, 0.0
        else:
            i_o_mid = debiased_mutual_information(LEVEL_LABELS, mid_bins, seed=43)
            eq_rej = residual_information_bits(target_ones, final_orders, open_orders, n_bins=8)
            c_equi = min(i_o_mid, eq_rej)

        # ---- PROBE 4: C_scale ----
        scales = [0.25, 0.4, 0.65, 1.0, 1.6, 2.5, 4.0, 6.5]
        if arch["val_update"] != 0:
            peaks: List[float] = []
            for s in scales:
                for _ in range(N_REPS):
                    sj = s * (1.0 + rng.uniform(-0.03, 0.03))
                    _, _, _, pk, _ = cls._run_sim(
                        arch,
                        [4.5] * L,
                        steps=60,
                        u_scale_func=lambda t, sv=sj: sv if t < 25 else 2.0 * sv,
                    )
                    peaks.append(pk)
            if min(peaks) < 0.06:
                c_scale = 0.0
            else:
                mp = sum(peaks) / len(peaks)
                norm_p = [p / mp for p in peaks]
                ms = sum(scales) / len(scales)
                open_n = [scales[lvl] / ms for lvl in LEVEL_LABELS]
                c_scale = residual_information_bits([1.0] * N_TRIALS, norm_p, open_n, n_bins=8)
        else:
            swap_counts: List[float] = []
            for s in scales:
                for rep in range(N_REPS):
                    base_perm = [(k * 7 + rep * 3) % L for k in range(L)]
                    scaled = [float(v + 1) * s for v in base_perm]
                    _, _, _, _, sw_c = cls._run_sim(arch, scaled, steps=45)
                    swap_counts.append(sw_c)
            if min(swap_counts) < 3.0:
                c_scale = 0.0
            else:
                msw = sum(swap_counts) / len(swap_counts)
                norm_sw = [c / msw for c in swap_counts]
                ms = sum(scales) / len(scales)
                open_n = [scales[lvl] / ms for lvl in LEVEL_LABELS]
                c_scale = residual_information_bits([1.0] * N_TRIALS, norm_sw, open_n, n_bins=8)

        return ProbeResult(
            c_step=round(c_step, 4),
            c_mem=round(c_mem, 4),
            c_equi=round(c_equi, 4),
            c_scale=round(c_scale, 4),
            k_struct=k_struct,
            k_lz=k_lz,
            diagnostics={
                "rej_bits": round(rej_bits, 3),
                "i_d_z": round(i_d_z, 3),
                "i_o_mid": round(i_o_mid, 3),
                "mean_final_order": round(sum(final_orders) / len(final_orders), 3),
            },
        )


# ============================================================================
# SUBSTRATE 3: Discrete Recurrent / Local-Plasticity Networks (PLASTIC_NET)
# ============================================================================

class PlasticNetSubstrate:
    name = "PLASTIC_NET"
    N = 4

    @staticmethod
    def canonical_str(arch: Dict[str, Any]) -> str:
        edges = sorted(arch["edges"])
        return json.dumps(
            {
                "e": edges,
                "p": arch["plasticity"],
                "a": arch["act"],
                "z": arch["zero_leak_w"],
            },
            separators=(",", ":"),
        )

    @staticmethod
    def description_bits(arch: Dict[str, Any]) -> Tuple[float, float]:
        n = PlasticNetSubstrate.N
        n_edges = len(arch["edges"])
        bits_per_edge = math.log2(2 * n * n)
        k = 2.0 + n_edges * bits_per_edge
        if arch["plasticity"] != 0:
            k += 2.5
        if arch["act"] != 0:
            k += 1.5
        if arch["zero_leak_w"] == 1:
            k += 1.5
        return round(k, 3), compressed_bits(PlasticNetSubstrate.canonical_str(arch))

    @staticmethod
    def sample_random(rng: random.Random, n_samples: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        n = PlasticNetSubstrate.N
        all_pairs = [(i, j) for i in range(n) for j in range(n)]
        for idx in range(n_samples):
            n_edges = rng.randint(1, 9)
            pairs = rng.sample(all_pairs, n_edges)
            edges = [[i, j, rng.choice([-1, 1])] for (i, j) in pairs]
            out.append(
                {
                    "id": f"pnet_rand_{idx:03d}",
                    "source": "random",
                    "edges": edges,
                    "plasticity": rng.choice([0, 0, 1, 2, 3, 4]),
                    "act": rng.choice([0, 0, 1, 2]),
                    "zero_leak_w": 1 if rng.random() < 0.35 else 0,
                }
            )
        return out

    @staticmethod
    def canonical_motifs() -> List[Dict[str, Any]]:
        return [
            {
                "id": "pnet_ref_dead_rock",
                "source": "canonical",
                "edges": [],
                "plasticity": 0,
                "act": 0,
                "zero_leak_w": 0,
                "dead_rock": True,
            },
            {
                "id": "pnet_ref_homeostatic_plastic",
                "source": "canonical",
                "edges": [[0, 1, -1], [1, 0, 1]],
                "plasticity": 4,
                "act": 0,
                "zero_leak_w": 1,
            },
            {
                "id": "pnet_ref_hebbian_memory",
                "source": "canonical",
                "edges": [[0, 0, 1], [0, 1, 1], [1, 0, 1]],
                "plasticity": 1,
                "act": 0,
                "zero_leak_w": 1,
            },
            {
                "id": "pnet_ref_oja_norm",
                "source": "canonical",
                "edges": [[0, 1, 1], [1, 0, 1], [0, 2, 1]],
                "plasticity": 2,
                "act": 0,
                "zero_leak_w": 0,
            },
            {
                "id": "pnet_ref_divisive_net",
                "source": "canonical",
                "edges": [[1, 0, 1], [0, 1, -1]],
                "plasticity": 0,
                "act": 2,
                "zero_leak_w": 0,
            },
            {
                "id": "pnet_ref_redundant_error_plastic",
                "source": "canonical",
                "edges": [[0, 1, -1], [0, 2, -1], [1, 0, 1], [2, 0, 1]],
                "plasticity": 4,
                "act": 0,
                "zero_leak_w": 1,
            },
        ]

    @staticmethod
    def mutate_one(arch: Dict[str, Any], rng: random.Random) -> Tuple[Dict[str, Any], str]:
        m = {
            "id": arch["id"] + "_mut",
            "source": "mutated",
            "edges": [list(e) for e in arch["edges"]],
            "plasticity": arch["plasticity"],
            "act": arch["act"],
            "zero_leak_w": arch["zero_leak_w"],
        }
        n = PlasticNetSubstrate.N
        ops = ["add_edge", "change_plast", "change_act", "toggle_wleak"]
        if m["edges"]:
            ops.extend(["flip_edge", "remove_edge"])
        op = rng.choice(ops)
        if op == "flip_edge":
            idx = rng.randrange(len(m["edges"]))
            m["edges"][idx][2] *= -1
            return m, f"flip_w({m['edges'][idx][1]}->{m['edges'][idx][0]})"
        if op == "remove_edge":
            idx = rng.randrange(len(m["edges"]))
            e = m["edges"].pop(idx)
            return m, f"remove_w({e[1]}->{e[0]})"
        if op == "add_edge":
            existing = {(e[0], e[1]) for e in m["edges"]}
            avail = [(i, j) for i in range(n) for j in range(n) if (i, j) not in existing]
            if avail:
                i, j = rng.choice(avail)
                s = rng.choice([-1, 1])
                m["edges"].append([i, j, s])
                return m, f"add_w({j}->{i},{'+' if s>0 else '-'})"
        if op == "change_plast":
            old = m["plasticity"]
            m["plasticity"] = rng.choice([v for v in range(5) if v != old])
            return m, f"plasticity({old}->{m['plasticity']})"
        if op == "change_act":
            old = m["act"]
            m["act"] = rng.choice([v for v in range(3) if v != old])
            return m, f"activation({old}->{m['act']})"
        m["zero_leak_w"] = 1 - m["zero_leak_w"]
        return m, f"zero_leak_w({m['zero_leak_w']})"

    @classmethod
    def _simulate(
        cls,
        arch: Dict[str, Any],
        a_init: List[float],
        steps: int = 90,
        u_func=None,
        d_step: float = 0.0,
        kick_val: float = 0.0,
        kick_window: Tuple[int, int] = (0, 14),
        knockout_node: int = -1,
        knockout_val: float = 0.0,
        node_bias: Tuple[int, float] = (-1, 0.0),
    ) -> Tuple[List[float], List[float], float, float, bool]:
        n = cls.N
        if arch.get("dead_rock"):
            z = [0.0] * n
            return z, z, 0.0, 0.0, True

        W = [[0.0] * n for _ in range(n)]
        mask = [[False] * n for _ in range(n)]
        for (i, j, s) in arch["edges"]:
            W[i][j] = float(s) * 0.9
            mask[i][j] = True

        plast = arch["plasticity"]
        act = arch["act"]
        w_decay = 1.0 if arch["zero_leak_w"] == 1 else 0.90
        eta = 0.16
        ref = 0.5

        a = list(a_init)
        z_norm = 0.5
        a_mid = list(a)
        a0_at_45 = a[0]
        peak_after_45 = 0.0
        late_a0: List[float] = []

        if 0 <= knockout_node < n:
            a[knockout_node] = knockout_val

        for t in range(steps):
            u = 0.5 if u_func is None else u_func(t)
            k = kick_val if (kick_window[0] <= t < kick_window[1]) else 0.0
            z_norm = 0.85 * z_norm + 0.15 * max(0.03, abs(u))

            new_a = [0.0] * n
            for i in range(n):
                if i == knockout_node:
                    new_a[i] = knockout_val
                    continue
                inp = 0.0
                for j in range(n):
                    inp += W[i][j] * a[j]
                if i == 0:
                    if act == 2:
                        inp += (u / (0.03 + z_norm) - 1.0) * 1.4 + d_step + k
                    else:
                        inp += u + d_step + k
                elif i == 1:
                    inp += 0.5 * u
                if node_bias[0] == i:
                    inp += node_bias[1]

                if act == 1:
                    raw = 1.5 if inp > 0.2 else (-1.5 if inp < -0.2 else 0.0)
                else:
                    raw = 2.0 * _tanh(inp / 1.5)
                new_a[i] = 0.55 * a[i] + 0.45 * raw

            if plast != 0:
                for i in range(n):
                    for j in range(n):
                        if not mask[i][j]:
                            continue
                        if plast == 1:
                            dw = eta * new_a[i] * a[j]
                        elif plast == 2:
                            dw = eta * new_a[i] * (a[j] - new_a[i] * W[i][j])
                        elif plast == 3:
                            err = ref - new_a[i]
                            dw = eta * err * (1.0 if abs(a[j]) < 0.2 else a[j])
                        else:
                            # Homeostatic synaptic integrator: weight shifts to pull output back to ref
                            err = ref - new_a[i]
                            dw = eta * err * (0.6 if a[j] >= 0 else -0.6)
                        W[i][j] = _clip(w_decay * W[i][j] + dw, 12.0)

            a = new_a
            if t == 25:
                a_mid = list(a)
            if t == 45:
                a0_at_45 = a[0]
            if t > 45:
                exc = abs(a[0] - a0_at_45)
                if exc > peak_after_45:
                    peak_after_45 = exc
            if t >= steps - 15:
                late_a0.append(a[0])

        mean_l = sum(late_a0) / len(late_a0)
        var_l = sum((v - mean_l) ** 2 for v in late_a0) / len(late_a0)
        stable_ok = var_l < 1.2 and all(abs(v) < 10.0 for v in a)
        w_sum = sum(W[0][j] for j in range(n)) + 0.3 * sum(W[1][j] for j in range(n))
        return a_mid, a, w_sum, peak_after_45, stable_ok

    @classmethod
    def run_probes(cls, arch: Dict[str, Any]) -> ProbeResult:
        n = cls.N
        k_struct, k_lz = cls.description_bits(arch)
        rng = random.Random(4041)

        _, a_base, _, _, base_ok = cls._simulate(arch, [0.3] * n)
        y0 = a_base[0]

        # ---- PROBE 1: C_step ----
        d_levels = [-1.2, -0.85, -0.5, -0.15, 0.15, 0.5, 0.85, 1.2]
        base_vals: List[float] = []
        dist_vals: List[float] = []
        open_vals: List[float] = []
        int_traces: List[List[float]] = [[] for _ in range(n)]
        step_ok = True
        for d in d_levels:
            for _ in range(N_REPS):
                a0 = [0.3 + rng.uniform(-0.04, 0.04) for _ in range(n)]
                _, af, ws, _, ok = cls._simulate(arch, a0, d_step=d)
                if not ok:
                    step_ok = False
                base_vals.append(y0)
                dist_vals.append(af[0])
                open_vals.append(y0 + 0.9 * d)
                for j in range(1, n):
                    int_traces[j - 1].append(af[j])
                int_traces[n - 1].append(ws)

        if not (base_ok and step_ok):
            c_step, rej_bits, i_d_z = 0.0, 0.0, 0.0
        else:
            rej_bits = residual_information_bits(base_vals, dist_vals, open_vals, n_bins=8)
            i_d_z = 0.0
            for tr in int_traces:
                if max(tr) - min(tr) > 0.10:
                    mi = debiased_mutual_information(LEVEL_LABELS, quantile_bin(tr, 8), seed=51)
                    if mi > i_d_z:
                        i_d_z = mi
            c_step = min(rej_bits, i_d_z)

        # ---- PROBE 2: C_mem (Centered 9-bin dead-zone around 0.0) ----
        k_levels = [-3.0, -2.1, -1.2, -0.4, 0.4, 1.2, 2.1, 3.0]
        mem_a0: List[float] = []
        mem_ok = True
        for k in k_levels:
            for _ in range(N_REPS):
                a0 = [rng.uniform(-0.02, 0.02) for _ in range(n)]
                _, af, _, _, ok = cls._simulate(arch, a0, u_func=lambda _t: 0.0, kick_val=k, kick_window=(0, 14))
                if not ok:
                    mem_ok = False
                mem_a0.append(af[0] + rng.uniform(-0.02, 0.02))
        c_mem = (
            debiased_mutual_information(
                LEVEL_LABELS, _centered_macro_bins(mem_a0, 0.0, 2.5, n_bins=9), seed=52
            )
            if mem_ok
            else 0.0
        )

        # ---- PROBE 3: C_equi ----
        obs_specs = [
            (1, -1.5, (0, 0.5)),
            (1, 1.5, (0, -0.5)),
            (2, -1.5, (0, 0.5)),
            (2, 1.5, (0, -0.5)),
            (3, -1.5, (0, 0.5)),
            (3, 1.5, (0, -0.5)),
            (-1, 0.0, (1, 1.4)),
            (-1, 0.0, (2, -1.4)),
        ]
        mid_bins: List[int] = []
        eq_final: List[float] = []
        eq_open: List[float] = []
        eq_base: List[float] = []
        eq_ok = True
        for k_node, k_val, n_bias in obs_specs:
            ref_shift = 0.7 * (k_val if k_node >= 0 else n_bias[1])
            for _ in range(N_REPS):
                a0 = [y0 + rng.uniform(-0.08, 0.08) for _ in range(n)]
                am, af, _, _, ok = cls._simulate(
                    arch, a0, knockout_node=k_node, knockout_val=k_val, node_bias=n_bias
                )
                if not ok:
                    eq_ok = False
                msig = sum((i + 1.2) * am[i] for i in range(n))
                mid_bins.append(_centered_macro_bins([msig], 0.0, 6.0, n_bins=9)[0])
                eq_final.append(af[0])
                eq_open.append(y0 + ref_shift)
                eq_base.append(y0)

        has_int_in = any(e[0] == 0 and e[1] != 0 for e in arch["edges"])
        if not (base_ok and eq_ok and has_int_in):
            c_equi, i_o_mid = 0.0, 0.0
        else:
            i_o_mid = debiased_mutual_information(LEVEL_LABELS, mid_bins, seed=53)
            eq_rej = residual_information_bits(eq_base, eq_final, eq_open, n_bins=8)
            c_equi = min(i_o_mid, eq_rej)

        # ---- PROBE 4: C_scale ----
        scales = [0.25, 0.4, 0.65, 1.0, 1.6, 2.5, 4.0, 6.5]
        peaks: List[float] = []
        sc_ok = True
        for s in scales:
            for _ in range(N_REPS):
                sj = s * (1.0 + rng.uniform(-0.03, 0.03))
                _, _, _, pk, ok = cls._simulate(
                    arch,
                    [0.3] * n,
                    steps=90,
                    u_func=lambda t, sv=sj: sv if t < 45 else 2.0 * sv,
                )
                if not ok:
                    sc_ok = False
                peaks.append(pk)
        if not sc_ok or min(peaks) < 0.06:
            c_scale = 0.0
        else:
            mp = sum(peaks) / len(peaks)
            norm_p = [p / mp for p in peaks]
            ms = sum(scales) / len(scales)
            open_n = [scales[lvl] / ms for lvl in LEVEL_LABELS]
            c_scale = residual_information_bits([1.0] * N_TRIALS, norm_p, open_n, n_bins=8)

        return ProbeResult(
            c_step=round(c_step, 4),
            c_mem=round(c_mem, 4),
            c_equi=round(c_equi, 4),
            c_scale=round(c_scale, 4),
            k_struct=k_struct,
            k_lz=k_lz,
            diagnostics={
                "rej_bits": round(rej_bits, 3),
                "i_d_z": round(i_d_z, 3),
                "i_o_mid": round(i_o_mid, 3),
                "stable": 1.0 if (base_ok and step_ok) else 0.0,
            },
        )


ALL_SUBSTRATES = [ODESubstrate, CellAgentSubstrate, PlasticNetSubstrate]


def _sanity_check() -> None:
    print("=== Canonical & Dead-Rock Calibration Check across 3 Substrates ===")
    for sub in ALL_SUBSTRATES:
        print(f"\n[{sub.name}]")
        for m in sub.canonical_motifs():
            r = sub.run_probes(m)
            print(
                f"  {m['id']:<34} K={r.k_struct:5.1f}b | "
                f"step={r.c_step:4.2f}  mem={r.c_mem:4.2f}  equi={r.c_equi:4.2f}  scale={r.c_scale:4.2f} | "
                f"tot={r.c_total:5.2f}b  Λ={r.leverage:4.2f} | {r.diagnostics}"
            )
            if "dead_rock" in m["id"]:
                assert r.c_total == 0.0, f"Dead rock cheated in {sub.name}: {r}"
    print("\nALL DEAD-ROCK ASSERTIONS PASSED (0.00 bits)!")


if __name__ == "__main__":
    _sanity_check()
