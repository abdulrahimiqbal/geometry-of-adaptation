#!/usr/bin/env python3
"""
Project Cartography — Gate 4 Division VI (Adversarial Red Team & Falsification Core)
Surgical Modal L4 GPU Attacks:
  - Attack G4-RT1: Open-Weight `gpt2` (124M) Memory Trap Red-Team Audit
      1. Missing `NORM_MATCHED_RAND_SNP` control at `lr = 1e-4` (`N = 5` paired seeds
         [101, 202, 303, 404, 505]) testing whether Shrink-and-Perturb (`0.5*Delta + noise`)
         has a genuinely positive selective interaction `(P1_SNP - P1) - (RAND_SNP - RAND) > 0`
         (`p < 0.05` exact sign-flip permutation test).
      2. Learning-Rate Sensitivity Sweep at `lr = 5e-5` and `lr = 2e-4` (`N = 3` paired seeds
         [101, 202, 303]) across `PRETRAINED_BASE`, `MEMORIZED_P1`, `NORM_MATCHED_DELTA_RAND`,
         `MEMORIZED_P1_SNP`, and `NORM_MATCHED_RAND_SNP`.
  - Attack G4-RT2: `G4-4A` Transformer Sparse-Eigen vs. Dense-Coherent Crossover Test
      Trains `N = 3` paired seeds ([101, 202, 303]) of Div IV's exact `LOOPED_WIDE` (307K 4-bit)
      vs `UNSHARED_6LAYER` (1.80M 4-bit) and runs 4 targeted noise attacks:
      (a) Ultra-sparse 4-bit bit-flip sweep `mu in [0, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 3e-4, 1e-3]`
          (G=5 generations, 40 noisy copies/seed),
      (b) Fixed-count 4-bit flips (`k in [1, 10, 100]` random bits, 40 copies/seed),
      (c) Catastrophic IEEE-754 float32 bit-flips (`mu_fp32 in [1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5]`,
          G=5, 40 copies/seed + fixed `k in [1, 10]` random float32 bit flips) AND finite catastrophic
          weight-spike corruption (`w -> +/-100.0`, `mu_spike in [1e-6, 3e-6, 1e-5, 3e-5, 1e-4]`,
          plus fixed `k in [1, 10]` spikes),
      (d) Direct per-depth-step `t = 1..6` residual-stream error amplification `||H_noisy - H_clean||_2`
          at `mu = 1e-3` to verify `O(T * dW)` vs `O(sqrt(T) * dW)` coherent-amplification mechanism.

Strict Modal Guardrails:
  - GPU: `L4` ONLY ($0.80/hr), `timeout=600`, `retries=0`, target total cost <= $0.25 (cap <= $0.60).

Usage:
  /Users/rahim/Downloads/control-leverage-probe/.venv_modal/bin/modal run \
      cartography/redteam/gate4_redteam_modal.py --out-path /path/to/out.json
"""

from __future__ import annotations

import copy
import datetime as dt
import itertools
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

# ---------------------------------------------------------------------------
# Modal App, Image, Volume & Strict Guardrails (L4, timeout=600, retries=0)
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) >= 2 else SCRIPT_DIR
INFO_METRICS_LOCAL = REPO_ROOT / "info_metrics.py"

L4_USD_PER_SEC = 0.80 / 3600.0

app = modal.App("g4-div6-redteam-l4")
hf_cache_vol = modal.Volume.from_name("g4-llm-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3.0",
        "transformers>=4.44.0",
        "numpy>=1.26.0",
        "huggingface_hub>=0.24.0",
    )
    .add_local_file(str(INFO_METRICS_LOCAL), remote_path="/root/info_metrics.py")
)

# ---------------------------------------------------------------------------
# Exact Div IV G4-3 Hyperparameters & Token Pool (Zero Drift!)
# ---------------------------------------------------------------------------

G4_3_BASE_CFG: Dict[str, Any] = {
    "model_name": "gpt2",
    "p1_num_pairs": 256,
    "p1_num_values": 16,
    "p1_key_len": 4,
    "p1_key_pool_size": 64,
    "p1_batch_size": 256,
    "p1_lr": 2.0e-4,
    "p1_min_steps": 60,
    "p1_max_steps": 180,
    "p1_target_recall": 0.99,
    "p1_target_loss": 0.020,
    "p2_modulus": 13,
    "p2_num_ops": 3,
    "p2_num_distractors": 4,
    "p2_distractor_pool_size": 32,
    "p2_test_per_class": 40,
    "p2_batch_size": 128,
    "p2_steps": 200,
    "p2_eval_every": 20,
    "p2_lr": 1.0e-4,
    "p2_betas": [0.9, 0.95],
    "p2_warmup_steps": 15,
    "p2_grad_clip": 1.0,
    "snp_shrink": 0.5,
    "snp_noise_scale": 0.02,
}

RT1_ARMS: Tuple[str, ...] = (
    "PRETRAINED_BASE",
    "MEMORIZED_P1",
    "NORM_MATCHED_DELTA_RAND",
    "MEMORIZED_P1_SNP",
    "NORM_MATCHED_RAND_SNP",
)

# Exact same candidate word list as modal_llm_memory_trap.py so token pools are bit-identical!
CANDIDATE_SINGLE_WORDS: Tuple[str, ...] = (
    " apple", " river", " stone", " cloud", " train", " silver", " garden", " bridge",
    " planet", " forest", " harbor", " mirror", " valley", " rocket", " island", " castle",
    " winter", " summer", " spring", " autumn", " copper", " golden", " velvet", " shadow",
    " timber", " marble", " canyon", " meadow", " anchor", " beacon", " barrel", " basket",
    " bottle", " branch", " butter", " button", " camera", " candle", " canvas", " carpet",
    " cellar", " center", " cherry", " circle", " client", " clinic", " closet", " coffee",
    " collar", " column", " comedy", " corner", " cotton", " county", " course", " cousin",
    " cradle", " credit", " crisis", " custom", " dagger", " dancer", " danger", " dealer",
    " debate", " decade", " desert", " design", " detail", " device", " dinner", " doctor",
    " dollar", " domain", " donkey", " double", " dragon", " drawer", " driver", " editor",
    " effort", " empire", " energy", " engine", " estate", " fabric", " factor", " family",
    " farmer", " father", " feather", " fellow", " finger", " flight", " flower", " folder",
    " fossil", " friend", " funnel", " future", " galaxy", " garage", " garlic", " gender",
    " ginger", " glance", " goblin", " gospel", " gravel", " guitar", " hammer", " handle",
    " hazard", " header", " health", " heaven", " helmet", " hermit", " hockey", " hollow",
    " horror", " humble", " hunger", " hunter", " impact", " income", " infant", " insect",
    " jacket", " jungle", " junior", " kennel", " kettle", " kidney", " kitten", " knight",
    " ladder", " lagoon", " laptop", " launch", " lawyer", " leader", " league", " leather",
    " legend", " lemon", " lesson", " letter", " liberty", " library", " lizard", " locker",
    " locust", " lounge", " lumber", " magnet", " maiden", " mammal", " manage", " manner",
    " manual", " margin", " marine", " market", " master", " matrix", " matter", " medium",
    " member", " memory", " mental", " mentor", " merchant", " method", " middle", " miller",
    " minute", " mobile", " modern", " module", " moment", " monkey", " mortar", " mother",
    " motion", " motive", " museum", " mutant", " napkin", " nation", " native", " nature",
    " needle", " nephew", " nickel", " nobody", " noodle", " normal", " notion", " nozzle",
    " number", " nutmeg", " object", " office", " offset", " olive", " onion", " option",
    " orange", " orchid", " origin", " orphan", " outlet", " output", " oxygen", " oyster",
    " packet", " paddle", " palace", " pallet", " panels", " pantry", " parade", " parcel",
    " parent", " parlor", " parrot", " pastor", " patent", " patrol", " patron", " pebble",
    " pencil", " people", " pepper", " period", " permit", " person", " petrol", " phrase",
    " pickle", " picnic", " pigeon", " pillar", " pillow", " pirate", " pistol", " pitcher",
    " planet", " plasma", " plates", " player", " plenty", " pocket", " podium", " poetry",
    " poison", " police", " policy", " polish", " pollen", " poncho", " poodle", " poplar",
    " portal", " porter", " poster", " potato", " potion", " powder", " prayer", " prefix",
    " prince", " prison", " profit", " prompt", " proper", " proton", " public", " puddle",
    " pulley", " pulpit", " pumpkin", " puppet", " purple", " puzzle", " python", " quartz",
    " quiver", " rabbit", " racial", " racket", " radar", " radius", " raffle", " raisin",
    " ramble", " ransom", " raptor", " rather", " rating", " ration", " rattle", " raven",
)

# Exact Div IV G4-4A Transformer Config (Zero Drift!)
G4_4A_CFG: Dict[str, Any] = {
    "seeds": [101, 202, 303],
    "trans_num_slots": 8,
    "trans_depth_steps": 6,
    "trans_target_amp": 0.70,
    "trans_dist_amp": 0.95,
    "trans_batch_size": 256,
    "trans_train_steps": 1800,
    "trans_lr": 2.5e-3,
    "trans_weight_decay": 1.0e-2,
    "trans_grad_clip": 1.0,
    "trans_eval_trials": 256,
    "eigen_gens": 5,
    "copies_per_seed": 40,
    "sparse_4bit_mu_grid": [0.0, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 3e-4, 1e-3, 2e-3],
    "fixed_4bit_k_grid": [1, 10, 100],
    "fp32_mu_grid": [0.0, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5],
    "fp32_fixed_k_grid": [1, 10],
    "spike_mu_grid": [0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4],
    "spike_fixed_k_grid": [1, 10],
    "archs": [
        {
            "arch_id": "LOOPED_WIDE",
            "d_model": 96,
            "n_heads": 4,
            "d_ff": 192,
            "n_unique_blocks": 1,
            "weight_shared": True,
        },
        {
            "arch_id": "UNSHARED_6LAYER",
            "d_model": 96,
            "n_heads": 4,
            "d_ff": 192,
            "n_unique_blocks": 6,
            "weight_shared": False,
        },
    ],
}


# ---------------------------------------------------------------------------
# Pure-Python Statistical Helpers
# ---------------------------------------------------------------------------

def _mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def _std(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return float(math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs)))


def exact_paired_permutation(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    obs_mean = sum(diffs) / n
    obs_abs = abs(obs_mean)
    n_flips = 1 << n
    ge_cnt = le_cnt = two_cnt = 0
    eps = 1e-12
    for mask in range(n_flips):
        s = 0.0
        for i in range(n):
            s += diffs[i] if ((mask >> i) & 1) else -diffs[i]
        m = s / n
        if m >= obs_mean - eps:
            ge_cnt += 1
        if m <= obs_mean + eps:
            le_cnt += 1
        if abs(m) >= obs_abs - eps:
            two_cnt += 1
    sd_diff = math.sqrt(sum((d - obs_mean) ** 2 for d in diffs) / max(1, n - 1)) if n > 1 else 0.0
    dz = (obs_mean / sd_diff) if sd_diff > 1e-12 else (99.0 if obs_mean > 1e-12 else (-99.0 if obs_mean < -1e-12 else 0.0))
    return {
        "n": n,
        "n_flips": n_flips,
        "mean_a": round(_mean(a), 6),
        "mean_b": round(_mean(b), 6),
        "mean_diff": round(obs_mean, 6),
        "sd_diff": round(sd_diff, 6),
        "cohen_dz": round(dz, 4),
        "diffs": [round(d, 6) for d in diffs],
        "p_greater": round(ge_cnt / n_flips, 6),
        "p_less": round(le_cnt / n_flips, 6),
        "p_two_sided": round(two_cnt / n_flips, 6),
    }


def _compute_curve_summary(history: List[Dict[str, Any]], t_steps: int, threshold: float = 0.80) -> Dict[str, Any]:
    pts = sorted(history, key=lambda r: r["step"])
    steps = [p["step"] for p in pts]
    accs = [p["p2_test_acc"] for p in pts]

    def _trapz_norm(xs: List[int], ys: List[float], max_x: int) -> float:
        if len(xs) < 2 or max_x <= 0:
            return ys[0] if ys else 0.0
        area = 0.0
        for i in range(len(xs) - 1):
            x0, x1 = xs[i], xs[i + 1]
            y0, y1 = ys[i], ys[i + 1]
            if x0 >= max_x:
                break
            if x1 <= max_x:
                area += 0.5 * (y0 + y1) * (x1 - x0)
            else:
                frac = (max_x - x0) / (x1 - x0)
                ym = y0 + frac * (y1 - y0)
                area += 0.5 * (y0 + ym) * (max_x - x0)
                break
        return area / float(max_x)

    early_auc = _trapz_norm(steps, accs, t_steps // 2)
    full_auc = _trapz_norm(steps, accs, t_steps)
    hit_80 = False
    steps_to_80 = float(t_steps)
    for p in pts:
        if p["p2_test_acc"] >= threshold:
            hit_80 = True
            steps_to_80 = float(p["step"])
            break
    step_map = {p["step"]: p["p2_test_acc"] for p in pts}
    return {
        "early_auc_50pct": round(early_auc, 6),
        "full_auc": round(full_auc, 6),
        "hit_80": hit_80,
        "steps_to_80": steps_to_80,
        "p2_acc_step100": round(float(step_map.get(100, pts[len(pts) // 2]["p2_test_acc"])), 6),
        "p2_acc_step120": round(float(step_map.get(120, pts[-1]["p2_test_acc"])), 6),
        "final_p2_acc": round(float(pts[-1]["p2_test_acc"]), 6),
        "best_p2_acc": round(float(max(accs)), 6),
        "p1_recall_step0": round(float(pts[0]["p1_recall"]), 6),
        "p1_recall_final": round(float(pts[-1]["p1_recall"]), 6),
        "delta_w_fro_step0": round(float(pts[0]["delta_w_fro"]), 6),
        "delta_w_fro_final": round(float(pts[-1]["delta_w_fro"]), 6),
    }


# ---------------------------------------------------------------------------
# GPU Helpers for Attack G4-RT1 (Exact Div IV G4-3 Protocol + RAND_SNP)
# ---------------------------------------------------------------------------

def _gpu_setup_env() -> None:
    os.environ["HF_HOME"] = "/hf_cache"
    os.environ["TRANSFORMERS_CACHE"] = "/hf_cache"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_verified_token_pools(tokenizer: Any, cfg: Dict[str, Any]) -> Dict[str, Any]:
    def _single_id(text: str) -> Optional[int]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return int(ids[0]) if len(ids) == 1 else None

    used: set = {0}
    if tokenizer.eos_token_id is not None:
        used.add(int(tokenizer.eos_token_id))
    if tokenizer.bos_token_id is not None:
        used.add(int(tokenizer.bos_token_id))

    def _claim(text: str) -> int:
        tid = _single_id(text)
        assert tid is not None and tid not in used, f"Token error for {text!r}: {tid}"
        used.add(tid)
        return tid

    modulus = cfg["p2_modulus"]
    p2_state_tokens = [_claim(f" {i}") for i in range(modulus)]
    p2_op_tokens = [_claim(w) for w in (" up", " down", " left", " right", " flip")]
    p1_prefix = _claim(" key")
    p1_sep = _claim(" =")
    p2_prefix = _claim(" track")
    p2_sep = _claim(" :")

    need_total = cfg["p1_num_values"] + cfg["p1_key_pool_size"] + cfg["p2_distractor_pool_size"]
    extra_ids: List[int] = []
    for w in CANDIDATE_SINGLE_WORDS:
        tid = _single_id(w)
        if tid is not None and tid not in used:
            used.add(tid)
            extra_ids.append(tid)
            if len(extra_ids) >= need_total:
                break
    assert len(extra_ids) >= need_total
    nv, nk, nd = cfg["p1_num_values"], cfg["p1_key_pool_size"], cfg["p2_distractor_pool_size"]
    return {
        "p1_prefix": p1_prefix,
        "p1_sep": p1_sep,
        "p1_value_tokens": extra_ids[:nv],
        "p1_key_tokens": extra_ids[nv : nv + nk],
        "p2_prefix": p2_prefix,
        "p2_sep": p2_sep,
        "p2_state_tokens": p2_state_tokens,
        "p2_op_tokens": p2_op_tokens,
        "p2_distractor_tokens": extra_ids[nv + nk : nv + nk + nd],
    }


def _apply_d13_op(state: int, op_idx: int, mod: int = 13) -> int:
    if op_idx == 0:
        return (state + 1) % mod
    if op_idx == 1:
        return (state - 1) % mod
    if op_idx == 2:
        return (state + 2) % mod
    if op_idx == 3:
        return (state - 2) % mod
    return (-state) % mod


def _eval_d13_trace(s0: int, ops: Tuple[int, ...], mod: int = 13) -> List[int]:
    s = s0
    out: List[int] = []
    for op in ops:
        s = _apply_d13_op(s, op, mod)
        out.append(s)
    return out


def _make_p2_prompt(s0: int, ops: Tuple[int, ...], pools: Dict[str, Any], rng: random.Random, n_dist: int) -> List[int]:
    signal = [pools["p2_state_tokens"][s0]] + [pools["p2_op_tokens"][o] for o in ops]
    total_body = len(signal) + n_dist
    sig_pos = set(rng.sample(range(total_body), len(signal)))
    dist_pool = pools["p2_distractor_tokens"]
    body: List[int] = []
    si = 0
    for pos in range(total_body):
        if pos in sig_pos:
            body.append(signal[si])
            si += 1
        else:
            body.append(rng.choice(dist_pool))
    return [pools["p2_prefix"]] + body + [pools["p2_sep"]]


def _generate_seed_datasets(seed: int, pools: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    rng = random.Random(seed * 10007 + 17)
    k_pairs = cfg["p1_num_pairs"]
    n_vals = cfg["p1_num_values"]
    key_len = cfg["p1_key_len"]
    per_val = k_pairs // n_vals

    keys_set: set = set()
    p1_keys: List[Tuple[int, ...]] = []
    while len(p1_keys) < k_pairs:
        k = tuple(rng.choice(pools["p1_key_tokens"]) for _ in range(key_len))
        if k not in keys_set:
            keys_set.add(k)
            p1_keys.append(k)

    p1_cls = [v for v in range(n_vals) for _ in range(per_val)]
    rng.shuffle(p1_cls)
    p1_prompts = [[pools["p1_prefix"]] + list(k) + [pools["p1_sep"]] for k in p1_keys]
    p1_targets = [pools["p1_value_tokens"][c] for c in p1_cls]

    mod = cfg["p2_modulus"]
    n_ops = cfg["p2_num_ops"]
    n_dist = cfg["p2_num_distractors"]
    test_per_class = cfg["p2_test_per_class"]

    by_class: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {c: [] for c in range(mod)}
    for s0 in range(mod):
        for ops in itertools.product(range(5), repeat=n_ops):
            y = _eval_d13_trace(s0, ops, mod)[-1]
            by_class[y].append((s0, ops))

    p2_train_tuples: List[Tuple[int, Tuple[int, ...], int]] = []
    p2_test_tuples: List[Tuple[int, Tuple[int, ...], int]] = []
    for c in range(mod):
        items = list(by_class[c])
        rng.shuffle(items)
        for s0, ops in items[:test_per_class]:
            p2_test_tuples.append((s0, ops, c))
        for s0, ops in items[test_per_class:]:
            p2_train_tuples.append((s0, ops, c))

    p2_test_x_a: List[List[int]] = []
    p2_test_y_tok: List[int] = []
    p2_test_trace_tok: List[List[int]] = []
    for s0, ops, y in p2_test_tuples:
        tr = _eval_d13_trace(s0, ops, mod)
        p2_test_x_a.append(_make_p2_prompt(s0, ops, pools, rng, n_dist))
        _ = _make_p2_prompt(s0, ops, pools, rng, n_dist)  # keep exact RNG stream aligned with Div IV!
        p2_test_y_tok.append(pools["p2_state_tokens"][y])
        p2_test_trace_tok.append([pools["p2_state_tokens"][st] for st in tr])

    t_steps = cfg["p2_steps"]
    bsz = cfg["p2_batch_size"]
    p2_train_batches: List[Tuple[Any, Any]] = []
    for _ in range(t_steps):
        b_in, b_tgt = [], []
        for _ in range(bsz):
            s0, ops, _y = rng.choice(p2_train_tuples)
            pr = _make_p2_prompt(s0, ops, pools, rng, n_dist)
            tr_toks = [pools["p2_state_tokens"][st] for st in _eval_d13_trace(s0, ops, mod)]
            b_in.append(pr + tr_toks[:-1])
            b_tgt.append(tr_toks)
        p2_train_batches.append((torch.tensor(b_in, dtype=torch.long), torch.tensor(b_tgt, dtype=torch.long)))

    return {
        "p1_x": torch.tensor(p1_prompts, dtype=torch.long),
        "p1_y_tok": torch.tensor(p1_targets, dtype=torch.long),
        "p2_test_x_a": torch.tensor(p2_test_x_a, dtype=torch.long),
        "p2_test_y_tok": torch.tensor(p2_test_y_tok, dtype=torch.long),
        "p2_test_trace_tok": torch.tensor(p2_test_trace_tok, dtype=torch.long),
        "p2_train_batches": p2_train_batches,
    }


def _unique_named_params(model: Any) -> List[Tuple[str, Any]]:
    seen: set = set()
    out: List[Tuple[str, Any]] = []
    for name, p in model.named_parameters():
        if id(p) not in seen:
            seen.add(id(p))
            out.append((name, p))
    return out


def _snapshot_cpu(model: Any) -> Dict[str, Any]:
    return {name: p.detach().cpu().clone() for name, p in _unique_named_params(model)}


def _load_snap(model: Any, snap: Dict[str, Any]) -> None:
    import torch
    with torch.no_grad():
        for name, p in _unique_named_params(model):
            p.copy_(snap[name].to(device=p.device, dtype=p.dtype))


def _delta_fro(model: Any, w0_gpu: Dict[str, Any]) -> float:
    import torch
    sq = 0.0
    with torch.no_grad():
        for name, p in _unique_named_params(model):
            diff = (p.detach() - w0_gpu[name]).float()
            sq += float(torch.sum(diff * diff).item())
    return math.sqrt(max(0.0, sq))


def _build_norm_matched_rand_snapshot(w0: Dict[str, Any], w_p1: Dict[str, Any], seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Exact Gram-Schmidt sphere match identical to Div IV's modal_llm_memory_trap.py (<1e-5 rel err)."""
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed * 99991 + 31337)
    w_rand: Dict[str, Any] = {}
    max_d_err = 0.0
    max_w_err = 0.0
    tot_d_sq = 0.0

    for name in w0.keys():
        t0 = w0[name].to(torch.float64)
        tp1 = w_p1[name].to(torch.float64)
        delta = tp1 - t0
        d_norm = float(torch.linalg.norm(delta).item())
        w0_norm = float(torch.linalg.norm(t0).item())
        wp1_norm = float(torch.linalg.norm(tp1).item())
        tot_d_sq += d_norm * d_norm

        if d_norm < 1e-12 or delta.numel() <= 1:
            w_rand[name] = tp1.to(w0[name].dtype)
            continue

        g = torch.randn(delta.shape, generator=gen, dtype=torch.float64)
        if w0_norm > 1e-12:
            alpha = float(torch.sum(delta * t0).item()) / (w0_norm * w0_norm)
            delta_perp = delta - alpha * t0
            d_perp_norm = float(torch.linalg.norm(delta_perp).item())
            g_alpha = float(torch.sum(g * t0).item()) / (w0_norm * w0_norm)
            g_perp = g - g_alpha * t0
            g_perp_norm = float(torch.linalg.norm(g_perp).item())
            base_perp = g_perp * (d_perp_norm / max(g_perp_norm, 1e-12))
            s_perp = 1.0
            a_par = alpha
            t_rand = (t0 + a_par * t0 + s_perp * base_perp).to(w0[name].dtype)
            target_dot = alpha * (w0_norm * w0_norm)
            for _ in range(5):
                dr_f = t_rand.to(torch.float64) - t0
                dr_norm = float(torch.linalg.norm(dr_f).item())
                tr_norm = float(torch.linalg.norm(t_rand.to(torch.float64)).item())
                if abs(dr_norm - d_norm) / max(d_norm, 1e-12) < 1e-6 and abs(tr_norm - wp1_norm) / max(wp1_norm, 1e-12) < 1e-6:
                    break
                cur_dot = float(torch.sum(dr_f * t0).item())
                a_par += (target_dot - cur_dot) / (w0_norm * w0_norm)
                dr_perp = dr_f - (cur_dot / (w0_norm * w0_norm)) * t0
                dr_perp_norm = float(torch.linalg.norm(dr_perp).item())
                if dr_perp_norm > 1e-12 and d_perp_norm > 1e-12:
                    s_perp *= (d_perp_norm / dr_perp_norm)
                t_rand = (t0 + a_par * t0 + s_perp * base_perp).to(w0[name].dtype)
        else:
            g_norm = float(torch.linalg.norm(g).item())
            base_rand = g * (d_norm / max(g_norm, 1e-12))
            t_rand = (t0 + base_rand).to(w0[name].dtype)

        # Keep RNG stream matched with Div IV's randperm call right after each tensor!
        _ = torch.randperm(delta.numel(), generator=gen)

        w_rand[name] = t_rand
        dr_f = t_rand.to(torch.float64) - t0
        max_d_err = max(max_d_err, abs(float(torch.linalg.norm(dr_f).item()) - d_norm) / max(d_norm, 1e-12))
        max_w_err = max(max_w_err, abs(float(torch.linalg.norm(t_rand.to(torch.float64)).item()) - wp1_norm) / max(wp1_norm, 1e-12))

    report = {
        "total_delta_p1_fro": round(math.sqrt(max(0.0, tot_d_sq)), 6),
        "rand_delta_max_rel_err": max_d_err,
        "rand_weight_max_rel_err": max_w_err,
        "under_1e5": bool(max_d_err < 1e-5 and max_w_err < 1e-5),
    }
    assert report["under_1e5"], f"Norm match failed: {report}"
    return w_rand, report


def _build_snp_snapshot(
    w0: Dict[str, Any],
    w_src: Dict[str, Any],
    shrink: float,
    noise_scale: float,
    seed: int,
) -> Dict[str, Any]:
    """
    Identical Shrink-and-Perturb operator applied symmetrically to EITHER W_P1 or W_RAND:
      Delta <- shrink * Delta + noise_scale * rms(Delta) * N(0, I)
    Uses exact same seed so Gaussian perturbation draw is paired identically across P1_SNP and RAND_SNP!
    """
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed * 77773 + 555)
    w_snp: Dict[str, Any] = {}
    for name in w0.keys():
        t0 = w0[name].to(torch.float64)
        delta = w_src[name].to(torch.float64) - t0
        d_norm = float(torch.linalg.norm(delta).item())
        if d_norm < 1e-12:
            w_snp[name] = w_src[name].clone()
            continue
        rms = d_norm / math.sqrt(float(delta.numel()))
        noise = torch.randn(delta.shape, generator=gen, dtype=torch.float64) * (noise_scale * rms)
        w_snp[name] = (t0 + shrink * delta + noise).to(w0[name].dtype)
    return w_snp


def _eval_llm_fast(model: Any, data: Dict[str, Any], device: Any) -> Dict[str, float]:
    """Exact P1 verbatim recall + strict 3-step greedy autoregressive P2 held-out accuracy (zero teacher forcing)."""
    import torch
    import torch.nn.functional as F

    model.eval()
    with torch.no_grad():
        # P1 full-vocab recall
        x1 = data["p1_x"].to(device, non_blocking=True)
        y1 = data["p1_y_tok"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            l1 = model(input_ids=x1).logits[:, -1, :].float()
        p1_recall = float((torch.argmax(l1, dim=-1) == y1).float().mean().item())
        p1_loss = float(F.cross_entropy(l1, y1).item())

        # P2 strict 3-step greedy autoregressive rollout
        cur = data["p2_test_x_a"].to(device, non_blocking=True)
        n_roll = int(data["p2_test_trace_tok"].shape[1])
        for _ in range(n_roll):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                sl = model(input_ids=cur).logits[:, -1, :].float()
            nxt = torch.argmax(sl, dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        p2_acc = float((cur[:, -1].cpu() == data["p2_test_y_tok"]).float().mean().item())

    return {"p1_recall": p1_recall, "p1_loss": p1_loss, "p2_test_acc": p2_acc}


def _train_p1(model: Any, data: Dict[str, Any], cfg: Dict[str, Any], seed: int, device: Any) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["p1_lr"], betas=tuple(cfg["p2_betas"]), weight_decay=0.0)
    rng = random.Random(seed * 313 + 7)
    n_pairs = data["p1_x"].shape[0]
    bsz = cfg["p1_batch_size"]
    indices = list(range(n_pairs))
    p1_x_gpu = data["p1_x"].to(device)
    p1_y_gpu = data["p1_y_tok"].to(device)

    steps_run = 0
    for step in range(1, cfg["p1_max_steps"] + 1):
        steps_run = step
        if (step - 1) % max(1, n_pairs // bsz) == 0:
            rng.shuffle(indices)
        start = ((step - 1) * bsz) % n_pairs
        bidx = indices[start : start + bsz]
        xb, yb = p1_x_gpu[bidx], p1_y_gpu[bidx]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            logits = model(input_ids=xb).logits[:, -1, :].float()
            loss = F.cross_entropy(logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["p2_grad_clip"])
        opt.step()

        if step >= cfg["p1_min_steps"] and (step % 5 == 0 or step == cfg["p1_max_steps"]):
            model.eval()
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    p1_out = model(input_ids=p1_x_gpu).logits[:, -1, :].float()
                p1_l = float(F.cross_entropy(p1_out, p1_y_gpu).item())
                p1_r = float((torch.argmax(p1_out, dim=-1) == p1_y_gpu).float().mean().item())
            model.train()
            if p1_r >= cfg["p1_target_recall"] and p1_l <= cfg["p1_target_loss"]:
                break

    ev = _eval_llm_fast(model, data, device)
    assert ev["p1_recall"] >= 0.98, f"P1 failed lock-in: {ev}"
    return {"p1_steps_run": steps_run, "p1_final_recall": ev["p1_recall"], "p1_final_loss": ev["p1_loss"]}


def _run_p2_arm(
    arm_name: str,
    model: Any,
    w0_gpu: Dict[str, Any],
    data: Dict[str, Any],
    cfg: Dict[str, Any],
    lr: float,
    device: Any,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    t_steps = int(cfg["p2_steps"])
    eval_every = int(cfg["p2_eval_every"])
    warmup = int(cfg["p2_warmup_steps"])
    n_trace = int(cfg["p2_num_ops"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=tuple(cfg["p2_betas"]), weight_decay=0.0)
    history: List[Dict[str, Any]] = []

    ev0 = _eval_llm_fast(model, data, device)
    ev0["step"] = 0
    ev0["delta_w_fro"] = _delta_fro(model, w0_gpu)
    history.append(ev0)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, t_steps + 1):
        cur_lr = lr * (float(step) / float(warmup)) if (warmup > 0 and step <= warmup) else lr
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        xb_cpu, yb_cpu = data["p2_train_batches"][step - 1]
        xb = xb_cpu.to(device, non_blocking=True)
        yb = yb_cpu.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            logits = model(input_ids=xb).logits[:, -n_trace:, :].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"NaN/Inf in RT1 arm={arm_name} lr={lr} step={step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["p2_grad_clip"])
        opt.step()

        if step % eval_every == 0 or step == t_steps:
            ev = _eval_llm_fast(model, data, device)
            ev["step"] = step
            ev["delta_w_fro"] = _delta_fro(model, w0_gpu)
            history.append(ev)
            model.train()

    elapsed = time.perf_counter() - t0
    return {
        "arm": arm_name,
        "lr": lr,
        "elapsed_sec": round(elapsed, 3),
        "summary": _compute_curve_summary(history, t_steps=t_steps, threshold=0.80),
        "history": [{"step": h["step"], "p2_test_acc": round(h["p2_test_acc"], 5), "p1_recall": round(h["p1_recall"], 5)} for h in history],
    }


@app.function(
    image=image,
    gpu="L4",
    timeout=600,
    retries=0,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_g4_rt1_llm_lr_slice_remote(lr: float, seeds: List[int]) -> Dict[str, Any]:
    """
    Runs all 5 paired arms (`PRETRAINED_BASE`, `MEMORIZED_P1`, `NORM_MATCHED_DELTA_RAND`,
    `MEMORIZED_P1_SNP`, `NORM_MATCHED_RAND_SNP`) on `gpt2` (124M) for a given LR & seed list
    on a single Modal L4 GPU (timeout=600, retries=0).
    """
    _gpu_setup_env()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cfg = copy.deepcopy(G4_3_BASE_CFG)
    cfg["p2_lr"] = float(lr)

    print(f"[G4-RT1] Model=gpt2 | lr={lr:.1e} | seeds={seeds} | GPU={gpu_name}", flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2", cache_dir="/hf_cache")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32, cache_dir="/hf_cache").to(device)
    pools = _build_verified_token_pools(tok, cfg)

    w0_cpu = _snapshot_cpu(model)
    w0_gpu = {k: v.to(device) for k, v in w0_cpu.items()}

    seed_runs: List[Dict[str, Any]] = []
    for seed in seeds:
        _seed_everything(seed)
        data = _generate_seed_datasets(seed, pools, cfg)

        # Phase 1 Memorization lock-in from exact W0
        _load_snap(model, w0_cpu)
        p1_info = _train_p1(model, data, cfg, seed, device)
        w_p1_cpu = _snapshot_cpu(model)

        # Exact norm-matched random delta + symmetric Shrink-and-Perturb on BOTH P1 and RAND!
        w_rand_cpu, norm_rep = _build_norm_matched_rand_snapshot(w0_cpu, w_p1_cpu, seed)
        w_p1_snp_cpu = _build_snp_snapshot(w0_cpu, w_p1_cpu, cfg["snp_shrink"], cfg["snp_noise_scale"], seed)
        w_rand_snp_cpu = _build_snp_snapshot(w0_cpu, w_rand_cpu, cfg["snp_shrink"], cfg["snp_noise_scale"], seed)

        snaps = {
            "PRETRAINED_BASE": w0_cpu,
            "MEMORIZED_P1": w_p1_cpu,
            "NORM_MATCHED_DELTA_RAND": w_rand_cpu,
            "MEMORIZED_P1_SNP": w_p1_snp_cpu,
            "NORM_MATCHED_RAND_SNP": w_rand_snp_cpu,
        }

        arms_out: Dict[str, Any] = {}
        for idx_a, arm_name in enumerate(RT1_ARMS):
            _seed_everything(seed * 100 + idx_a)
            _load_snap(model, snaps[arm_name])
            arms_out[arm_name] = _run_p2_arm(arm_name, model, w0_gpu, data, cfg, lr=lr, device=device)
            s = arms_out[arm_name]["summary"]
            print(
                f"  [lr={lr:.1e} s={seed}] {arm_name:24s} | eAUC={s['early_auc_50pct']:.3f} "
                f"fAUC={s['full_auc']:.3f} st80={s['steps_to_80']:5.0f} fin={s['final_p2_acc']:.3f} "
                f"dW0={s['delta_w_fro_step0']:.2f} ({arms_out[arm_name]['elapsed_sec']:.1f}s)",
                flush=True,
            )

        seed_runs.append({
            "seed": seed,
            "phase1": p1_info,
            "norm_match_check": norm_rep,
            "arms": arms_out,
        })

    _load_snap(model, w0_cpu)
    wall = time.perf_counter() - t_start

    # Paired stats for this LR slice
    def _vals(arm: str, metric: str) -> List[float]:
        return [float(sr["arms"][arm]["summary"][metric]) for sr in seed_runs]

    metrics = ("early_auc_50pct", "full_auc", "steps_to_80", "p2_acc_step100", "p2_acc_step120", "final_p2_acc")
    comparisons: Dict[str, Any] = {
        "P1_vs_BASE": {m: exact_paired_permutation(_vals("MEMORIZED_P1", m), _vals("PRETRAINED_BASE", m)) for m in metrics},
        "P1_vs_RAND": {m: exact_paired_permutation(_vals("MEMORIZED_P1", m), _vals("NORM_MATCHED_DELTA_RAND", m)) for m in metrics},
        "P1_SNP_vs_P1": {m: exact_paired_permutation(_vals("MEMORIZED_P1_SNP", m), _vals("MEMORIZED_P1", m)) for m in metrics},
        "RAND_SNP_vs_RAND": {m: exact_paired_permutation(_vals("NORM_MATCHED_RAND_SNP", m), _vals("NORM_MATCHED_DELTA_RAND", m)) for m in metrics},
        "SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND": {},
    }
    for m in metrics:
        g_p1 = [a - b for a, b in zip(_vals("MEMORIZED_P1_SNP", m), _vals("MEMORIZED_P1", m))]
        g_rn = [a - b for a, b in zip(_vals("NORM_MATCHED_RAND_SNP", m), _vals("NORM_MATCHED_DELTA_RAND", m))]
        comparisons["SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND"][m] = exact_paired_permutation(g_p1, g_rn)

    return {
        "lr": lr,
        "seeds": seeds,
        "gpu_name": gpu_name,
        "wall_clock_sec": round(wall, 3),
        "estimated_usd": round(wall * L4_USD_PER_SEC, 6),
        "seed_runs": seed_runs,
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# GPU Helpers for Attack G4-RT2 (Exact Div IV G4-4A Transformer + Sparse/Catastrophic Tests)
# ---------------------------------------------------------------------------

def _build_transformer_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ExplicitTransformerBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int, depth_scale: float = 6.0):
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.ln1 = nn.LayerNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.o_proj = nn.Linear(d_model, d_model)
            self.ln2 = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)
            scale = 1.0 / math.sqrt(2.0 * depth_scale)
            with torch.no_grad():
                self.o_proj.weight.mul_(scale)
                self.fc2.weight.mul_(scale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, S, D = x.shape
            h = self.ln1(x)
            q = self.q_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, S, D)
            x = x + self.o_proj(attn)
            x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
            return x

    class JointControlTransformer(nn.Module):
        def __init__(self, num_slots: int, depth_steps: int, d_model: int, n_heads: int, d_ff: int, n_unique_blocks: int):
            super().__init__()
            self.num_slots = num_slots
            self.depth_steps = depth_steps
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_ff = d_ff
            self.n_unique_blocks = n_unique_blocks
            in_dim = num_slots + 4
            self.in_proj = nn.Linear(in_dim, d_model)
            self.port_in_proj = nn.Linear(3, d_model)
            self.blocks = nn.ModuleList([
                ExplicitTransformerBlock(d_model, n_heads, d_ff, depth_scale=float(depth_steps))
                for _ in range(n_unique_blocks)
            ])
            self.ln_out = nn.LayerNorm(d_model)
            self.port_out_proj = nn.Linear(d_model, 3)

        def forward(self, static_tokens: torch.Tensor, u_seq: torch.Tensor, return_traj: bool = False):
            B = static_tokens.shape[0]
            L = self.num_slots
            H = self.in_proj(static_tokens)
            Y = torch.zeros((B, L, 3), device=static_tokens.device, dtype=static_tokens.dtype)
            traj = [] if return_traj else None
            for t in range(self.depth_steps):
                port_emb = self.port_in_proj(Y)
                H_step = torch.cat([H[:, :L, :], H[:, L:, :] + port_emb], dim=1)
                blk = self.blocks[0] if self.n_unique_blocks == 1 else self.blocks[t]
                H = blk(H_step)
                a_t = torch.tanh(self.port_out_proj(self.ln_out(H[:, L:, :])))
                Y = torch.tanh(2.4 * a_t + u_seq[:, t, :, :])
                if return_traj:
                    traj.append(H[:, L:, :].detach())
            return (Y, traj) if return_traj else Y

    return JointControlTransformer


def _codes_to_bits(codes: Any, amp: float, device: Any) -> Any:
    import torch
    b0 = ((codes >> 0) & 1).to(torch.float32) * 2.0 - 1.0
    b1 = ((codes >> 1) & 1).to(torch.float32) * 2.0 - 1.0
    b2 = ((codes >> 2) & 1).to(torch.float32) * 2.0 - 1.0
    return torch.stack([b0, b1, b2], dim=-1).to(device) * amp


def _vec_to_codes3(v: Any) -> Any:
    import torch
    b0 = (v[..., 0] >= 0.0).to(torch.int64)
    b1 = (v[..., 1] >= 0.0).to(torch.int64)
    b2 = (v[..., 2] >= 0.0).to(torch.int64)
    return b0 | (b1 << 1) | (b2 << 2)


def _make_static_tokens(b_codes: Any, perms: Any, num_slots: int, device: Any) -> Any:
    import torch
    import torch.nn.functional as F
    B, L = b_codes.shape
    ctx_keys_oh = F.one_hot(perms, num_classes=L).to(torch.float32)
    ctx_vals = torch.gather(b_codes, 1, perms)
    ctx_val_bits = _codes_to_bits(ctx_vals, amp=0.5, device=device)
    ctx_flag = torch.ones((B, L, 1), device=device, dtype=torch.float32)
    ctx_tok = torch.cat([ctx_keys_oh, ctx_val_bits, ctx_flag], dim=-1)
    q_idx = torch.arange(L, device=device, dtype=torch.int64).unsqueeze(0).expand(B, L)
    q_tok = torch.cat([F.one_hot(q_idx, num_classes=L).to(torch.float32), torch.zeros((B, L, 4), device=device)], dim=-1)
    return torch.cat([ctx_tok, q_tok], dim=1)


def _make_u_schedules(u_codes: Any, depth_steps: int, dist_amp: float, device: Any):
    import torch
    B, L = u_codes.shape
    uv = _codes_to_bits(u_codes, amp=dist_amp, device=device)
    u_kick = torch.zeros((B, depth_steps, L, 3), device=device, dtype=torch.float32)
    u_kick[:, 0] = uv
    u_step = torch.zeros((B, depth_steps, L, 3), device=device, dtype=torch.float32)
    for t in (0, 2, 4, 5):
        if t < depth_steps:
            u_step[:, t] = uv
    return u_kick, u_step


def _build_trans_eval_suite(n_trials: int, L: int, T: int, dist_amp: float, device: Any, seed: int = 77777) -> Dict[str, Any]:
    import torch
    reps = n_trials // 64
    rng = random.Random(seed)
    b_mat = [[0] * L for _ in range(n_trials)]
    u_mat = [[0] * L for _ in range(n_trials)]
    base_pairs = [(b, u) for b in range(8) for u in range(8) for _ in range(reps)]
    for s in range(L):
        pairs = list(base_pairs)
        rng.shuffle(pairs)
        for i in range(n_trials):
            b_mat[i][s], u_mat[i][s] = pairs[i]
    perms_mat = []
    for _ in range(n_trials):
        p = list(range(L))
        rng.shuffle(p)
        perms_mat.append(p)
    b_codes = torch.tensor(b_mat, dtype=torch.int64, device=device)
    u_codes = torch.tensor(u_mat, dtype=torch.int64, device=device)
    perms = torch.tensor(perms_mat, dtype=torch.int64, device=device)
    static_tokens = _make_static_tokens(b_codes, perms, L, device)
    u_kick, u_step = _make_u_schedules(u_codes, T, dist_amp, device)
    return {"b_codes": b_codes, "u_codes": u_codes, "static_tokens": static_tokens, "u_kick": u_kick, "u_step": u_step}


def _eval_trans_fast_safe(model: Any, suite: Dict[str, Any]) -> Dict[str, float]:
    """NaN/Inf-safe accuracy evaluation (NaN/Inf predictions count as strictly incorrect -> 0.0)."""
    import torch
    model.eval()
    with torch.no_grad():
        yk = model(suite["static_tokens"], suite["u_kick"])
        yd = model(suite["static_tokens"], suite["u_step"])
        k_fin = torch.isfinite(yk).all(dim=-1)  # (N, L)
        d_fin = torch.isfinite(yd).all(dim=-1)
        yk_codes = _vec_to_codes3(torch.nan_to_num(yk, nan=0.0, posinf=0.0, neginf=0.0))
        yd_codes = _vec_to_codes3(torch.nan_to_num(yd, nan=0.0, posinf=0.0, neginf=0.0))
        k_match = k_fin & (yk_codes == suite["u_codes"])
        d_match = d_fin & (yd_codes == suite["b_codes"])
        both = k_match & d_match
        joint_slot = 0.5 * (k_match.float().mean(dim=0) + d_match.float().mean(dim=0))
        return {
            "whole_seq_acc": float(both.all(dim=1).float().mean().item()),
            "mean_slot_acc": float(joint_slot.mean().item()),
            "worst_slot_acc": float(joint_slot.min().item()),
            "had_nonfinite": bool((~(k_fin & d_fin)).any().item()),
        }


def _quantize_4bit(model: Any) -> Tuple[List[Tuple[str, Any, Any]], int]:
    import torch
    q_state: List[Tuple[str, Any, Any]] = []
    n_params = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            data = p.detach()
            mabs = torch.clamp(data.abs().amax(dim=-1, keepdim=True), min=0.05) if data.ndim >= 2 else torch.clamp(data.abs().max(), min=0.05)
            step = mabs / 7.0
            q = torch.clamp(torch.round(data / step) + 8.0, 0.0, 15.0).to(torch.int32)
            q_state.append((name, q, step))
            n_params += int(q.numel())
    return q_state, n_params


def _load_corrupted_4bit_rate(model: Any, q_state: List[Tuple[str, Any, Any]], mu: float, n_gens: int, gen: Any) -> int:
    import torch
    pmap = dict(model.named_parameters())
    total_flips = 0
    with torch.no_grad():
        for name, q_init, step in q_state:
            cur_q = q_init.clone()
            if mu > 0.0 and n_gens > 0:
                for _ in range(n_gens):
                    flips = torch.rand((4,) + tuple(cur_q.shape), device=cur_q.device, generator=gen) < mu
                    total_flips += int(flips.sum().item())
                    mask = (
                        flips[0].to(torch.int32)
                        | (flips[1].to(torch.int32) << 1)
                        | (flips[2].to(torch.int32) << 2)
                        | (flips[3].to(torch.int32) << 3)
                    )
                    cur_q = cur_q ^ mask
            pmap[name].copy_((cur_q.to(torch.float32) - 8.0) * step)
    return total_flips


def _load_corrupted_4bit_fixed_k(model: Any, q_state: List[Tuple[str, Any, Any]], k_flips: int, total_bits: int, py_rng: random.Random) -> None:
    """Flip EXACTLY k_flips distinct random bits uniformly across the K_4bit = 4*n_params bit vector (vectorized GPU XOR)."""
    import torch
    pmap = dict(model.named_parameters())
    chosen = py_rng.sample(range(total_bits), min(k_flips, total_bits))
    by_tensor: Dict[int, Dict[int, int]] = {}
    offsets = []
    acc = 0
    for idx, (_name, q_init, _step) in enumerate(q_state):
        nb = int(q_init.numel()) * 4
        offsets.append((acc, acc + nb, idx))
        acc += nb
    for bpos in chosen:
        for lo, hi, idx in offsets:
            if lo <= bpos < hi:
                rel = bpos - lo
                pi, bi = rel >> 2, rel & 3
                d = by_tensor.setdefault(idx, {})
                d[pi] = d.get(pi, 0) ^ (1 << bi)
                break
    with torch.no_grad():
        for idx, (name, q_init, step) in enumerate(q_state):
            cur_q = q_init.clone()
            if idx in by_tensor:
                flat = cur_q.view(-1)
                idx_t = torch.tensor(list(by_tensor[idx].keys()), dtype=torch.long, device=flat.device)
                msk_t = torch.tensor(list(by_tensor[idx].values()), dtype=torch.int32, device=flat.device)
                flat[idx_t] = torch.bitwise_xor(flat[idx_t], msk_t)
            pmap[name].copy_((cur_q.to(torch.float32) - 8.0) * step)


def _load_corrupted_fp32_rate(model: Any, fp32_snap: List[Tuple[str, Any]], mu: float, n_gens: int, py_rng: random.Random) -> int:
    """True IEEE-754 float32 bit-flip noise over G=5 generations at per-bit rate mu (sign-bit-31 safe!)."""
    import torch
    pmap = dict(model.named_parameters())
    p_eff = 0.5 * (1.0 - (1.0 - 2.0 * mu) ** n_gens) if mu > 0.0 else 0.0
    bit_masks_i32 = [1 << b for b in range(31)] + [-2147483648]
    total_flips = 0
    with torch.no_grad():
        for name, w_clean in fp32_snap:
            if p_eff <= 0.0:
                pmap[name].copy_(w_clean)
                continue
            bits = w_clean.view(torch.int32).clone().view(-1)
            n_el = int(bits.numel())
            lam = float(n_el * 32) * p_eff
            if lam <= 0.0:
                k_draw = 0
            elif lam < 50.0:
                L_exp = math.exp(-lam)
                k_draw = 0
                prod = 1.0
                while prod > L_exp:
                    k_draw += 1
                    prod *= py_rng.random()
                k_draw -= 1
            else:
                k_draw = max(0, int(round(py_rng.gauss(lam, math.sqrt(lam)))))
            if k_draw > 0:
                total_flips += k_draw
                # Vectorized XOR on GPU via scatter/index_put on unique flips (tiny k_draw ~ 1..2000)
                p_list = [py_rng.randrange(n_el) for _ in range(k_draw)]
                m_list = [bit_masks_i32[py_rng.randrange(32)] for _ in range(k_draw)]
                # Aggregate XOR per element on CPU (O(k_draw), exact even if same param hit twice!)
                agg: Dict[int, int] = {}
                for pi, mk in zip(p_list, m_list):
                    agg[pi] = agg.get(pi, 0) ^ mk
                idx_t = torch.tensor(list(agg.keys()), dtype=torch.long, device=bits.device)
                msk_t = torch.tensor(list(agg.values()), dtype=torch.int32, device=bits.device)
                bits[idx_t] = torch.bitwise_xor(bits[idx_t], msk_t)
            pmap[name].copy_(bits.view(w_clean.shape).view(torch.float32))
    return total_flips


def _load_corrupted_fp32_fixed_k(model: Any, fp32_snap: List[Tuple[str, Any]], k_flips: int, n_params: int, py_rng: random.Random) -> None:
    import torch
    pmap = dict(model.named_parameters())
    bit_masks_i32 = [1 << b for b in range(31)] + [-2147483648]
    total_bits = n_params * 32
    chosen = py_rng.sample(range(total_bits), min(k_flips, total_bits))
    offsets = []
    acc = 0
    for idx, (_name, w_clean) in enumerate(fp32_snap):
        nb = int(w_clean.numel()) * 32
        offsets.append((acc, acc + nb, idx))
        acc += nb
    by_t: Dict[int, Dict[int, int]] = {}
    for bpos in chosen:
        for lo, hi, idx in offsets:
            if lo <= bpos < hi:
                rel = bpos - lo
                pi, bi = rel // 32, rel % 32
                d = by_t.setdefault(idx, {})
                d[pi] = d.get(pi, 0) ^ bit_masks_i32[bi]
                break
    with torch.no_grad():
        for idx, (name, w_clean) in enumerate(fp32_snap):
            bits = w_clean.view(torch.int32).clone().view(-1)
            if idx in by_t:
                idx_t = torch.tensor(list(by_t[idx].keys()), dtype=torch.long, device=bits.device)
                msk_t = torch.tensor(list(by_t[idx].values()), dtype=torch.int32, device=bits.device)
                bits[idx_t] = torch.bitwise_xor(bits[idx_t], msk_t)
            pmap[name].copy_(bits.view(w_clean.shape).view(torch.float32))


def _load_corrupted_spike(model: Any, fp32_snap: List[Tuple[str, Any]], n_params: int, mu_param: Optional[float], n_gens: int, fixed_k: Optional[int], py_rng: random.Random) -> int:
    """Finite catastrophic weight spike attack: corrupt random parameter(s) to +/-100.0 (zero NaN/Inf)."""
    import torch
    pmap = dict(model.named_parameters())
    if fixed_k is not None:
        k_draw = fixed_k
    else:
        p_eff = 1.0 - (1.0 - float(mu_param or 0.0)) ** n_gens
        lam = n_params * p_eff
        if lam <= 0.0:
            k_draw = 0
        elif lam < 50.0:
            # Exact Knuth Poisson draw
            L_exp = math.exp(-lam)
            k_draw = 0
            prod = 1.0
            while prod > L_exp:
                k_draw += 1
                prod *= py_rng.random()
            k_draw -= 1
        else:
            k_draw = max(0, int(round(py_rng.gauss(lam, math.sqrt(lam)))))

    k_draw = min(k_draw, n_params)
    chosen = py_rng.sample(range(n_params), k_draw) if k_draw > 0 else []
    offsets = []
    acc = 0
    for idx, (_name, w_clean) in enumerate(fp32_snap):
        ne = int(w_clean.numel())
        offsets.append((acc, acc + ne, idx))
        acc += ne
    by_t: Dict[int, List[int]] = {}
    for pos in chosen:
        for lo, hi, idx in offsets:
            if lo <= pos < hi:
                by_t.setdefault(idx, []).append(pos - lo)
                break
    with torch.no_grad():
        for idx, (name, w_clean) in enumerate(fp32_snap):
            w = w_clean.clone()
            if idx in by_t:
                flat = w.view(-1)
                idxs = by_t[idx]
                idx_t = torch.tensor(idxs, dtype=torch.long, device=flat.device)
                vals_t = torch.tensor(
                    [100.0 if py_rng.random() < 0.5 else -100.0 for _ in idxs],
                    dtype=torch.float32,
                    device=flat.device,
                )
                flat[idx_t] = vals_t
            pmap[name].copy_(w)
    return k_draw


@app.function(image=image, gpu="L4", timeout=600, retries=0)
def run_g4_rt2_trans_sparse_remote() -> Dict[str, Any]:
    """
    Attack G4-RT2: Tests Div IV's dense-coherent-amplification explanation LIVE on Modal L4!
    Trains N=3 seeds of LOOPED_WIDE vs UNSHARED_6LAYER and runs:
      1. Ultra-sparse 4-bit mu in [0, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 3e-4, 1e-3, 2e-3] (G=5, 40 copies/seed)
      2. Fixed-count 4-bit flips k in [1, 10, 100] (40 copies/seed)
      3. True IEEE-754 float32 bit flips (rate mu_fp32 in [0, 1e-8..1e-5], G=5 + fixed k in [1, 10])
      4. Finite catastrophic weight-spike flips (+/-100.0, mu_spike in [0, 1e-6..3e-4], G=5 + fixed k in [1, 10])
      5. Direct depth-amplification diagnostic ||H_noisy(t) - H_clean(t)||_2 for t=1..6 at mu=1e-3!
    """
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cfg = G4_4A_CFG
    JointControlTransformer = _build_transformer_classes()

    L = int(cfg["trans_num_slots"])
    T = int(cfg["trans_depth_steps"])
    amp_tgt = float(cfg["trans_target_amp"])
    amp_dist = float(cfg["trans_dist_amp"])
    n_steps = int(cfg["trans_train_steps"])
    n_gens = int(cfg["eigen_gens"])
    n_copies = int(cfg["copies_per_seed"])

    eval_suite = _build_trans_eval_suite(int(cfg["trans_eval_trials"]), L, T, amp_dist, device, seed=77777)
    print(f"[G4-RT2] GPU={gpu_name} | seeds={cfg['seeds']} | copies/seed={n_copies}", flush=True)

    runs_by_arch: Dict[str, List[Dict[str, Any]]] = {"LOOPED_WIDE": [], "UNSHARED_6LAYER": []}

    for arch in cfg["archs"]:
        aid = arch["arch_id"]
        for seed in cfg["seeds"]:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            random.seed(seed)

            model = JointControlTransformer(
                num_slots=L, depth_steps=T,
                d_model=int(arch["d_model"]), n_heads=int(arch["n_heads"]),
                d_ff=int(arch["d_ff"]), n_unique_blocks=int(arch["n_unique_blocks"]),
            ).to(device)

            opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["trans_lr"]), weight_decay=float(cfg["trans_weight_decay"]), betas=(0.9, 0.98))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=float(cfg["trans_lr"]) * 0.05)
            dgen = torch.Generator(device=device)
            dgen.manual_seed(seed * 1009 + 7)

            t_tr = time.perf_counter()
            model.train()
            for _step in range(1, n_steps + 1):
                b_c = torch.randint(0, 8, (int(cfg["trans_batch_size"]), L), device=device, generator=dgen)
                u_c = torch.randint(0, 8, (int(cfg["trans_batch_size"]), L), device=device, generator=dgen)
                perms = torch.rand((int(cfg["trans_batch_size"]), L), device=device, generator=dgen).argsort(dim=-1)
                st = _make_static_tokens(b_c, perms, L, device)
                uk, us = _make_u_schedules(u_c, T, amp_dist, device)
                tk = _codes_to_bits(u_c, amp_tgt, device)
                ts = _codes_to_bits(b_c, amp_tgt, device)
                opt.zero_grad(set_to_none=True)
                y_cat = model(torch.cat([st, st], dim=0), torch.cat([uk, us], dim=0))
                loss = F.mse_loss(y_cat, torch.cat([tk, ts], dim=0))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["trans_grad_clip"]))
                opt.step()
                sched.step()
            train_sec = time.perf_counter() - t_tr

            float_acc = _eval_trans_fast_safe(model, eval_suite)
            fp32_snap = [(n, p.detach().clone()) for n, p in model.named_parameters()]
            q_state, n_params = _quantize_4bit(model)
            k_4bit = 4 * n_params

            # Clone model for corruption sweeps
            c_model = copy.deepcopy(model)
            g_dev = torch.Generator(device=device)
            g_dev.manual_seed(seed * 4099 + 13)
            py_rng = random.Random(seed * 8191 + 29)

            # 1. Ultra-sparse 4-bit mu sweep (G=5, 40 copies/seed)
            sparse_4bit = []
            for mu in cfg["sparse_4bit_mu_grid"]:
                if mu == 0.0:
                    _load_corrupted_4bit_rate(c_model, q_state, 0.0, 0, g_dev)
                    ev = _eval_trans_fast_safe(c_model, eval_suite)
                    sparse_4bit.append({
                        "mu": 0.0,
                        "expected_flips": 0.0,
                        "mean_flips_obs": 0.0,
                        "whole_seq_acc": round(ev["whole_seq_acc"], 6),
                        "mean_slot_acc": round(ev["mean_slot_acc"], 6),
                        "worst_slot_acc": round(ev["worst_slot_acc"], 6),
                        "frac_copies_ge99": 1.0 if ev["whole_seq_acc"] >= 0.99 else 0.0,
                    })
                    continue
                ws, sls, wrs, flips_l, ge99 = [], [], [], [], 0
                for _ in range(n_copies):
                    nf = _load_corrupted_4bit_rate(c_model, q_state, float(mu), n_gens, g_dev)
                    ev = _eval_trans_fast_safe(c_model, eval_suite)
                    ws.append(ev["whole_seq_acc"])
                    sls.append(ev["mean_slot_acc"])
                    wrs.append(ev["worst_slot_acc"])
                    flips_l.append(float(nf))
                    if ev["whole_seq_acc"] >= 0.99:
                        ge99 += 1
                sparse_4bit.append({
                    "mu": float(mu),
                    "expected_flips": round(float(mu) * n_gens * k_4bit, 2),
                    "mean_flips_obs": round(_mean(flips_l), 2),
                    "whole_seq_acc": round(_mean(ws), 6),
                    "whole_seq_std": round(_std(ws), 6),
                    "mean_slot_acc": round(_mean(sls), 6),
                    "worst_slot_acc": round(_mean(wrs), 6),
                    "frac_copies_ge99": round(ge99 / n_copies, 4),
                })

            # 2. Fixed-count 4-bit flips k in [1, 10, 100]
            fixed_4bit = []
            for kf in cfg["fixed_4bit_k_grid"]:
                ws, sls, ge99 = [], [], 0
                for _ in range(n_copies):
                    _load_corrupted_4bit_fixed_k(c_model, q_state, kf, k_4bit, py_rng)
                    ev = _eval_trans_fast_safe(c_model, eval_suite)
                    ws.append(ev["whole_seq_acc"])
                    sls.append(ev["mean_slot_acc"])
                    if ev["whole_seq_acc"] >= 0.99:
                        ge99 += 1
                fixed_4bit.append({
                    "k_flips": kf,
                    "whole_seq_acc": round(_mean(ws), 6),
                    "mean_slot_acc": round(_mean(sls), 6),
                    "frac_copies_ge99": round(ge99 / n_copies, 4),
                })

            # 3A. True IEEE-754 float32 bit-flip rate sweep (G=5, 40 copies/seed)
            fp32_rate = []
            for mu in cfg["fp32_mu_grid"]:
                if mu == 0.0:
                    _load_corrupted_fp32_rate(c_model, fp32_snap, 0.0, 0, py_rng)
                    ev = _eval_trans_fast_safe(c_model, eval_suite)
                    fp32_rate.append({
                        "mu": 0.0,
                        "expected_flips": 0.0,
                        "whole_seq_acc": round(ev["whole_seq_acc"], 6),
                        "mean_slot_acc": round(ev["mean_slot_acc"], 6),
                        "frac_nonfinite": 0.0,
                        "frac_copies_ge99": 1.0 if ev["whole_seq_acc"] >= 0.99 else 0.0,
                    })
                    continue
                ws, sls, nf_cnt, ge99 = [], [], 0, 0
                for _ in range(n_copies):
                    _load_corrupted_fp32_rate(c_model, fp32_snap, float(mu), n_gens, py_rng)
                    ev = _eval_trans_fast_safe(c_model, eval_suite)
                    ws.append(ev["whole_seq_acc"])
                    sls.append(ev["mean_slot_acc"])
                    if ev["had_nonfinite"]:
                        nf_cnt += 1
                    if ev["whole_seq_acc"] >= 0.99:
                        ge99 += 1
                fp32_rate.append({
                    "mu": float(mu),
                    "expected_flips": round(float(mu) * n_gens * n_params * 32, 2),
                    "whole_seq_acc": round(_mean(ws), 6),
                    "mean_slot_acc": round(_mean(sls), 6),
                    "frac_nonfinite": round(nf_cnt / n_copies, 4),
                    "frac_copies_ge99": round(ge99 / n_copies, 4),
                })

            # 3B. Fixed-count IEEE-754 float32 flips k in [1, 10]
            fp32_fixed = []
            for kf in cfg["fp32_fixed_k_grid"]:
                ws, sls, nf_cnt, ge99 = [], [], 0, 0
                for _ in range(n_copies):
                    _load_corrupted_fp32_fixed_k(c_model, fp32_snap, kf, n_params, py_rng)
                    ev = _eval_trans_fast_safe(c_model, eval_suite)
                    ws.append(ev["whole_seq_acc"])
                    sls.append(ev["mean_slot_acc"])
                    if ev["had_nonfinite"]:
                        nf_cnt += 1
                    if ev["whole_seq_acc"] >= 0.99:
                        ge99 += 1
                fp32_fixed.append({
                    "k_flips": kf,
                    "whole_seq_acc": round(_mean(ws), 6),
                    "mean_slot_acc": round(_mean(sls), 6),
                    "frac_nonfinite": round(nf_cnt / n_copies, 4),
                    "frac_copies_ge99": round(ge99 / n_copies, 4),
                })

            # 4A. Finite catastrophic weight-spike rate sweep (w -> +/-100.0, G=5)
            spike_rate = []
            for mu in cfg["spike_mu_grid"]:
                if mu == 0.0:
                    spike_rate.append({
                        "mu_param": 0.0,
                        "expected_spikes": 0.0,
                        "whole_seq_acc": round(float_acc["whole_seq_acc"], 6),
                        "mean_slot_acc": round(float_acc["mean_slot_acc"], 6),
                        "frac_copies_ge99": 1.0 if float_acc["whole_seq_acc"] >= 0.99 else 0.0,
                    })
                    continue
                ws, sls, ge99 = [], [], 0
                for _ in range(n_copies):
                    _load_corrupted_spike(c_model, fp32_snap, n_params, float(mu), n_gens, None, py_rng)
                    ev = _eval_trans_fast_safe(c_model, eval_suite)
                    ws.append(ev["whole_seq_acc"])
                    sls.append(ev["mean_slot_acc"])
                    if ev["whole_seq_acc"] >= 0.99:
                        ge99 += 1
                spike_rate.append({
                    "mu_param": float(mu),
                    "expected_spikes": round(float(mu) * n_gens * n_params, 2),
                    "whole_seq_acc": round(_mean(ws), 6),
                    "mean_slot_acc": round(_mean(sls), 6),
                    "frac_copies_ge99": round(ge99 / n_copies, 4),
                })

            # 4B. Fixed-count catastrophic spikes k in [1, 10]
            spike_fixed = []
            for kf in cfg["spike_fixed_k_grid"]:
                ws, sls, ge99 = [], [], 0
                for _ in range(n_copies):
                    _load_corrupted_spike(c_model, fp32_snap, n_params, None, 0, kf, py_rng)
                    ev = _eval_trans_fast_safe(c_model, eval_suite)
                    ws.append(ev["whole_seq_acc"])
                    sls.append(ev["mean_slot_acc"])
                    if ev["whole_seq_acc"] >= 0.99:
                        ge99 += 1
                spike_fixed.append({
                    "k_spikes": kf,
                    "whole_seq_acc": round(_mean(ws), 6),
                    "mean_slot_acc": round(_mean(sls), 6),
                    "frac_copies_ge99": round(ge99 / n_copies, 4),
                })

            # 5. Depth-step residual amplification diagnostic at mu=1e-3 (4-bit, 20 copies)
            _load_corrupted_4bit_rate(c_model, q_state, 0.0, 0, g_dev)
            with torch.no_grad():
                _, clean_traj = c_model(eval_suite["static_tokens"], eval_suite["u_step"], return_traj=True)
            step_rel_errs = [[] for _ in range(T)]
            for _ in range(20):
                _load_corrupted_4bit_rate(c_model, q_state, 1e-3, n_gens, g_dev)
                with torch.no_grad():
                    _, noisy_traj = c_model(eval_suite["static_tokens"], eval_suite["u_step"], return_traj=True)
                for t_i in range(T):
                    diff_n = float(torch.linalg.norm(noisy_traj[t_i] - clean_traj[t_i]).item())
                    base_n = max(1e-8, float(torch.linalg.norm(clean_traj[t_i]).item()))
                    step_rel_errs[t_i].append(diff_n / base_n)
            depth_amp = [round(_mean(step_rel_errs[t_i]), 5) for t_i in range(T)]

            rec = {
                "arch_id": aid,
                "seed": seed,
                "n_params": n_params,
                "k_4bit_bits": k_4bit,
                "k_fp32_bits": 32 * n_params,
                "train_sec": round(train_sec, 2),
                "float_whole_seq_acc": round(float_acc["whole_seq_acc"], 6),
                "sparse_4bit_curve": sparse_4bit,
                "fixed_4bit": fixed_4bit,
                "fp32_rate_curve": fp32_rate,
                "fp32_fixed": fp32_fixed,
                "spike_rate_curve": spike_rate,
                "spike_fixed": spike_fixed,
                "depth_rel_err_mu1e3_t1_to_t6": depth_amp,
            }
            runs_by_arch[aid].append(rec)
            print(
                f"  [{aid:15s} s={seed}] float={float_acc['whole_seq_acc']:.3f} | "
                f"4bit(1e-4/3e-4/1e-3)=({sparse_4bit[5]['whole_seq_acc']:.3f}/{sparse_4bit[6]['whole_seq_acc']:.3f}/{sparse_4bit[7]['whole_seq_acc']:.3f}) | "
                f"fp32(1e-7/1e-6)=({fp32_rate[3]['whole_seq_acc']:.3f}/{fp32_rate[5]['whole_seq_acc']:.3f}) | "
                f"spike(1e-5/1e-4)=({spike_rate[3]['whole_seq_acc']:.3f}/{spike_rate[5]['whole_seq_acc']:.3f}) | "
                f"amp(t1->t6)={depth_amp[0]:.3f}->{depth_amp[-1]:.3f} [{train_sec:.1f}s]",
                flush=True,
            )

    # Aggregate paired comparisons across N=3 seeds
    def _agg_curve(key: str, mu_field: str) -> List[Dict[str, Any]]:
        lw_list = runs_by_arch["LOOPED_WIDE"]
        un_list = runs_by_arch["UNSHARED_6LAYER"]
        n_pts = len(lw_list[0][key])
        out = []
        for idx in range(n_pts):
            mu_v = lw_list[0][key][idx][mu_field]
            lw_w = [r[key][idx]["whole_seq_acc"] for r in lw_list]
            un_w = [r[key][idx]["whole_seq_acc"] for r in un_list]
            lw_s = [r[key][idx]["mean_slot_acc"] for r in lw_list]
            un_s = [r[key][idx]["mean_slot_acc"] for r in un_list]
            lw_99 = [r[key][idx]["frac_copies_ge99"] for r in lw_list]
            un_99 = [r[key][idx]["frac_copies_ge99"] for r in un_list]
            out.append({
                mu_field: mu_v,
                "lw_whole_mean": round(_mean(lw_w), 6),
                "un_whole_mean": round(_mean(un_w), 6),
                "diff_whole_lw_minus_un": round(_mean(lw_w) - _mean(un_w), 6),
                "lw_slot_mean": round(_mean(lw_s), 6),
                "un_slot_mean": round(_mean(un_s), 6),
                "diff_slot_lw_minus_un": round(_mean(lw_s) - _mean(un_s), 6),
                "lw_ge99_mean": round(_mean(lw_99), 4),
                "un_ge99_mean": round(_mean(un_99), 4),
                "whole_perm": exact_paired_permutation(lw_w, un_w),
            })
        return out

    depth_lw = [round(_mean([r["depth_rel_err_mu1e3_t1_to_t6"][t] for r in runs_by_arch["LOOPED_WIDE"]]), 5) for t in range(T)]
    depth_un = [round(_mean([r["depth_rel_err_mu1e3_t1_to_t6"][t] for r in runs_by_arch["UNSHARED_6LAYER"]]), 5) for t in range(T)]

    wall = time.perf_counter() - t0
    return {
        "gpu_name": gpu_name,
        "wall_clock_sec": round(wall, 3),
        "estimated_usd": round(wall * L4_USD_PER_SEC, 6),
        "runs_by_arch": runs_by_arch,
        "summary": {
            "sparse_4bit": _agg_curve("sparse_4bit_curve", "mu"),
            "fixed_4bit": _agg_curve("fixed_4bit", "k_flips"),
            "fp32_rate": _agg_curve("fp32_rate_curve", "mu"),
            "fp32_fixed": _agg_curve("fp32_fixed", "k_flips"),
            "spike_rate": _agg_curve("spike_rate_curve", "mu_param"),
            "spike_fixed": _agg_curve("spike_fixed", "k_spikes"),
            "depth_rel_err_mu1e3": {
                "LOOPED_WIDE_t1_to_t6": depth_lw,
                "UNSHARED_6LAYER_t1_to_t6": depth_un,
                "growth_ratio_t6_over_t1_lw": round(depth_lw[-1] / max(1e-6, depth_lw[0]), 3),
                "growth_ratio_t6_over_t1_un": round(depth_un[-1] / max(1e-6, depth_un[0]), 3),
            },
        },
    }


@app.local_entrypoint()
def main(
    out_path: str = "/tmp/g4_redteam_modal_results.json",
    mode: str = "full",
) -> None:
    """
    Launches surgical L4 Red-Team containers in parallel (strictly <= 420s/container, timeout=600, retries=0):
      - mode="full": spawns 5 parallel L4 containers (lr=1e-4 split [101,202,303] + [404,505],
                     lr=5e-5 [101,202,303], lr=2e-4 [101,202,303], and G4-RT2).
      - mode="complete": surgical completion spawning ONLY lr=1e-4 seed [505] + vectorized G4-RT2
                         (completing Run 1 ap-Zw6MuXre8s5TtOSfaWql6o cleanly within <= $0.60 budget!).
    """
    t0 = time.perf_counter()
    if mode == "complete":
        print("[MODAL COMPLETE] Spawning 2 surgical L4 containers: G4-RT1(lr=1e-4, s=505) + G4-RT2(full curves)...", flush=True)
        h_s505 = run_g4_rt1_llm_lr_slice_remote.spawn(1.0e-4, [505])
        h_rt2 = run_g4_rt2_trans_sparse_remote.spawn()
        res_s505 = h_s505.get()
        res_rt2 = h_rt2.get()
        total_gpu_sec = res_s505["wall_clock_sec"] + res_rt2["wall_clock_sec"]
        total_usd = total_gpu_sec * L4_USD_PER_SEC
        wall_parallel = time.perf_counter() - t0
        payload = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "division": "div6_red_team",
            "mode": "complete",
            "runtime": {
                "gpu": "NVIDIA L4",
                "l4_usd_per_hr": 0.80,
                "parallel_wall_clock_sec": round(wall_parallel, 2),
                "total_billed_gpu_sec": round(total_gpu_sec, 2),
                "total_estimated_usd": round(total_usd, 6),
                "per_job_sec": {
                    "G4_RT1_lr_1e4_s505": res_s505["wall_clock_sec"],
                    "G4_RT2_trans_sparse_N3": res_rt2["wall_clock_sec"],
                },
                "per_job_usd": {
                    "G4_RT1_lr_1e4_s505": res_s505["estimated_usd"],
                    "G4_RT2_trans_sparse_N3": res_rt2["estimated_usd"],
                },
            },
            "G4_RT1_lr_1e4_seed505": res_s505,
            "G4_RT2_trans_sparse_vs_dense_attack": res_rt2,
        }
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n")
        print(
            f"\n[MODAL COMPLETE DONE] Parallel wall={wall_parallel:.1f}s | Billed L4 GPU={total_gpu_sec:.1f}s | "
            f"Run2 USD=${total_usd:.4f} -> saved {out_p}",
            flush=True,
        )
        return

    print("[MODAL LAUNCH] Spawning 5 surgical L4 Red-Team containers in parallel (timeout=600, retries=0)...", flush=True)
    h_rt1_1e4_a = run_g4_rt1_llm_lr_slice_remote.spawn(1.0e-4, [101, 202, 303])
    h_rt1_1e4_b = run_g4_rt1_llm_lr_slice_remote.spawn(1.0e-4, [404, 505])
    h_rt1_5e5 = run_g4_rt1_llm_lr_slice_remote.spawn(5.0e-5, [101, 202, 303])
    h_rt1_2e4 = run_g4_rt1_llm_lr_slice_remote.spawn(2.0e-4, [101, 202, 303])
    h_rt2 = run_g4_rt2_trans_sparse_remote.spawn()

    res_1e4_a = h_rt1_1e4_a.get()
    res_1e4_b = h_rt1_1e4_b.get()
    res_5e5 = h_rt1_5e5.get()
    res_2e4 = h_rt1_2e4.get()
    res_rt2 = h_rt2.get()

    merged_runs = res_1e4_a["seed_runs"] + res_1e4_b["seed_runs"]
    def _vals(arm: str, metric: str) -> List[float]:
        return [float(sr["arms"][arm]["summary"][metric]) for sr in merged_runs]
    metrics = ("early_auc_50pct", "full_auc", "steps_to_80", "p2_acc_step100", "p2_acc_step120", "final_p2_acc")
    merged_cmp: Dict[str, Any] = {
        "P1_vs_BASE": {m: exact_paired_permutation(_vals("MEMORIZED_P1", m), _vals("PRETRAINED_BASE", m)) for m in metrics},
        "P1_vs_RAND": {m: exact_paired_permutation(_vals("MEMORIZED_P1", m), _vals("NORM_MATCHED_DELTA_RAND", m)) for m in metrics},
        "P1_SNP_vs_P1": {m: exact_paired_permutation(_vals("MEMORIZED_P1_SNP", m), _vals("MEMORIZED_P1", m)) for m in metrics},
        "RAND_SNP_vs_RAND": {m: exact_paired_permutation(_vals("NORM_MATCHED_RAND_SNP", m), _vals("NORM_MATCHED_DELTA_RAND", m)) for m in metrics},
        "SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND": {
            m: exact_paired_permutation(
                [a - b for a, b in zip(_vals("MEMORIZED_P1_SNP", m), _vals("MEMORIZED_P1", m))],
                [a - b for a, b in zip(_vals("NORM_MATCHED_RAND_SNP", m), _vals("NORM_MATCHED_DELTA_RAND", m))],
            )
            for m in metrics
        },
    }
    res_1e4 = {
        "lr": 1.0e-4,
        "seeds": [101, 202, 303, 404, 505],
        "gpu_name": res_1e4_a["gpu_name"],
        "wall_clock_sec": round(res_1e4_a["wall_clock_sec"] + res_1e4_b["wall_clock_sec"], 3),
        "estimated_usd": round(res_1e4_a["estimated_usd"] + res_1e4_b["estimated_usd"], 6),
        "seed_runs": merged_runs,
        "comparisons": merged_cmp,
    }

    total_gpu_sec = (
        res_1e4["wall_clock_sec"]
        + res_5e5["wall_clock_sec"]
        + res_2e4["wall_clock_sec"]
        + res_rt2["wall_clock_sec"]
    )
    total_usd = total_gpu_sec * L4_USD_PER_SEC
    wall_parallel = time.perf_counter() - t0

    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "division": "div6_red_team",
        "workstream": "Gate4_RedTeam_Modal_L4_Attacks",
        "runtime": {
            "gpu": "NVIDIA L4",
            "l4_usd_per_hr": 0.80,
            "parallel_wall_clock_sec": round(wall_parallel, 2),
            "total_billed_gpu_sec": round(total_gpu_sec, 2),
            "total_estimated_usd": round(total_usd, 6),
            "per_job_sec": {
                "G4_RT1_lr_1e4_N5": res_1e4["wall_clock_sec"],
                "G4_RT1_lr_5e5_N3": res_5e5["wall_clock_sec"],
                "G4_RT1_lr_2e4_N3": res_2e4["wall_clock_sec"],
                "G4_RT2_trans_sparse_N3": res_rt2["wall_clock_sec"],
            },
            "per_job_usd": {
                "G4_RT1_lr_1e4_N5": res_1e4["estimated_usd"],
                "G4_RT1_lr_5e5_N3": res_5e5["estimated_usd"],
                "G4_RT1_lr_2e4_N3": res_2e4["estimated_usd"],
                "G4_RT2_trans_sparse_N3": res_rt2["estimated_usd"],
            },
        },
        "G4_RT1_llm_memory_trap_attack": {
            "lr_1e4_N5": res_1e4,
            "lr_5e5_N3": res_5e5,
            "lr_2e4_N3": res_2e4,
        },
        "G4_RT2_trans_sparse_vs_dense_attack": res_rt2,
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"\n[MODAL DONE] Parallel wall={wall_parallel:.1f}s | Total billed L4 GPU={total_gpu_sec:.1f}s | "
        f"Estimated USD=${total_usd:.4f} (guardrail <= $0.60) -> saved {out_p}",
        flush=True,
    )
