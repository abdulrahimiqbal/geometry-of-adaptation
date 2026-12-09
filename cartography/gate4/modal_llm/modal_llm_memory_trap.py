#!/usr/bin/env python3
"""
Project Cartography — Gate 4 Workstream G4-3 (Division IV: Frontier Neural & AI Substrates)
Real Open-Weight LLM Memory Trap on Modal GPU (A100-40GB).

Primary Model:     EleutherAI/pythia-160m (GPTNeoXForCausalLM, ~162M params, N=5 paired seeds)
Replication Model: gpt2                   (GPT2LMHeadModel,    ~124M params, N=5 paired seeds)

Experimental Design:
  - Phase 1 (P1): Static incompressible key-value memorization lock-in (K=256 random 4-token keys
    mapped to 16 balanced 1-token values; zero algorithmic structure; fine-tune to P1_recall >= 0.98).
  - Phase 2 (P2): Dynamic noise-rejecting non-abelian modular state tracking in D_13 (mod 13)
    with 3 sequential group actions (+1, -1, +2, -2, neg) + 4 interleaved random distractor tokens
    at random positions; strictly disjoint held-out signal tuples (N_test = 520, exact 40/class).
  - Head-to-Head 8-Arm Paired Comparison (identical P2 mini-batches, lr, T_steps per seed):
      1. PRETRAINED_BASE         (untouched pretrained W^(0), wd_anchor=0)
      2. MEMORIZED_P1            (locked P1 checkpoint W^(P1), wd_anchor=0)
      3. NORM_MATCHED_DELTA_RAND (W^(0) + Delta_rand via exact Gram-Schmidt sphere match:
                                  ||Delta_rand||_F == ||Delta||_F AND ||W||_F == ||W^(P1)||_F < 1e-5)
      4. PERM_DELTA_P1           (W^(0) + permute(Delta_P1): exact histogram & delta Frobenius norm)
      5. MEMORIZED_P1_WD         (W^(P1) + decoupled anchored weight decay pulling Delta W -> 0)
      6. NORM_MATCHED_RAND_WD    (exact same anchored WD on NORM_MATCHED_DELTA_RAND -> interaction)
      7. MEMORIZED_P1_SNP        (W^(0) + 0.5*Delta_P1 + tiny noise Shrink-and-Perturb at step 0)
      8. MEMORIZED_P1_LORA       (frozen W^(P1) + rank-16 LoRA on all attn & MLP projections;
                                  P1 recall evaluated WITH LoRA active, zero adapter switching)

Usage:
  Smoke test (mandatory first, < $0.05):
    /Users/rahim/Downloads/control-leverage-probe/.venv_modal/bin/modal run \
        cartography/gate4/modal_llm/modal_llm_memory_trap.py --mode smoke

  Full N=5 paired sweep on both LLMs:
    /Users/rahim/Downloads/control-leverage-probe/.venv_modal/bin/modal run \
        cartography/gate4/modal_llm/modal_llm_memory_trap.py --mode full
"""

from __future__ import annotations

import copy
import datetime as dt
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

# ---------------------------------------------------------------------------
# Paths & Modal Infrastructure (Strict Budget Guardrails: A100-40GB, 900s, retries=0)
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2] if len(SCRIPT_DIR.parents) >= 3 else SCRIPT_DIR
INFO_METRICS_LOCAL = REPO_ROOT / "info_metrics.py"

RESULTS_JSON_PATH = SCRIPT_DIR / "llm_memory_trap_results.json"
SUMMARY_MD_PATH = SCRIPT_DIR / "llm_memory_trap_summary.md"
SMOKE_JSON_PATH = SCRIPT_DIR / "smoke_test_results.json"

# Modal A100-40GB list price ($2.10/hr = $0.00058333/sec)
A100_40GB_USD_PER_SEC = 2.10 / 3600.0

app = modal.App("g4-3-llm-memory-trap")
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
# Default Locked Experimental Hyperparameters
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: Dict[str, Any] = {
    "master_seed": 20261205,
    "seeds": [101, 202, 303, 404, 505],
    "models": ["EleutherAI/pythia-160m", "gpt2"],
    # Phase 1: Static Memorization Lock-In
    "p1_num_pairs": 256,
    "p1_num_values": 16,
    "p1_key_len": 4,
    "p1_key_pool_size": 64,
    "p1_batch_size": 256,     # full-batch over all K=256 pairs (1,536 tokens/step on A100)
    "p1_lr": 2.0e-4,
    "p1_min_steps": 60,
    "p1_max_steps": 180,
    "p1_target_recall": 0.99,
    "p1_target_loss": 0.020,
    # Phase 2: Dynamic Noise-Rejecting Non-Abelian D_13 Autoregressive State Tracking
    "p2_modulus": 13,
    "p2_num_ops": 3,
    "p2_num_distractors": 4,
    "p2_distractor_pool_size": 32,
    "p2_test_per_class": 40,  # 40 * 13 = 520 strictly held-out test tuples
    "p2_batch_size": 128,
    "p2_steps": 200,
    "p2_eval_every": 20,
    "p2_lr": 1.0e-4,
    "p2_betas": [0.9, 0.95],  # Standard Pythia/GPT-NeoX AdamW betas (avoid beta2=0.999 spike lock)
    "p2_warmup_steps": 15,
    "p2_grad_clip": 1.0,
    # Interventions
    "wd_anchor": 50.0,        # decoupled shrinkage at peak lr: lr * wd_anchor = 0.005 (~0.5%/step)
    "snp_shrink": 0.5,        # Delta_W <- 0.5 * Delta_W + noise
    "snp_noise_scale": 0.02,  # relative RMS noise vs Delta_W
    "lora_rank": 16,
    "lora_alpha": 128.0,      # scaling = alpha/r = 8.0 at identical optimizer lr=1e-4
}

ARM_NAMES: Tuple[str, ...] = (
    "PRETRAINED_BASE",
    "MEMORIZED_P1",
    "NORM_MATCHED_DELTA_RAND",
    "PERM_DELTA_P1",
    "MEMORIZED_P1_WD",
    "NORM_MATCHED_RAND_WD",
    "MEMORIZED_P1_SNP",
    "MEMORIZED_P1_LORA",
)

# Curated pool of common short English words (filtered strictly for exact 1-token encoding)
CANDIDATE_SINGLE_WORDS: Tuple[str, ...] = (
    # Pool for P1 values (16), P1 keys (64), P2 distractors (32) -> need 112 verified 1-token words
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

# ---------------------------------------------------------------------------
# Pure-Python Exact Statistical Utilities (Used Locally & Remotely)
# ---------------------------------------------------------------------------

def exact_paired_permutation(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    """
    Exact sign-flip paired permutation test over all 2^N flips (N <= 16).
    Computes diffs d_i = a_i - b_i.
    """
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    obs_mean = sum(diffs) / n
    obs_abs = abs(obs_mean)
    n_flips = 1 << n
    ge_count = 0
    le_count = 0
    two_count = 0
    eps = 1e-12
    for mask in range(n_flips):
        s = 0.0
        for i in range(n):
            s += diffs[i] if ((mask >> i) & 1) else -diffs[i]
        m = s / n
        if m >= obs_mean - eps:
            ge_count += 1
        if m <= obs_mean + eps:
            le_count += 1
        if abs(m) >= obs_abs - eps:
            two_count += 1
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    sd_diff = math.sqrt(sum((d - obs_mean) ** 2 for d in diffs) / max(1, n - 1)) if n > 1 else 0.0
    cohen_dz = (obs_mean / sd_diff) if sd_diff > 1e-12 else (float("inf") if abs(obs_mean) > 1e-12 else 0.0)
    if math.isinf(cohen_dz):
        cohen_dz = 99.0 if obs_mean > 0 else -99.0
    return {
        "n": n,
        "n_flips": n_flips,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": obs_mean,
        "sd_diff": sd_diff,
        "cohen_dz": cohen_dz,
        "diffs": diffs,
        "p_greater": ge_count / n_flips,
        "p_less": le_count / n_flips,
        "p_two_sided": two_count / n_flips,
    }


def compute_curve_summary(
    history: List[Dict[str, Any]],
    t_steps: int,
    threshold: float = 0.80,
) -> Dict[str, Any]:
    """Compute early-50% AUC, full AUC, steps-to-0.80 (censored at T_steps), and P1 retention."""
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

    half_steps = t_steps // 2
    early_auc = _trapz_norm(steps, accs, half_steps)
    full_auc = _trapz_norm(steps, accs, t_steps)

    hit_80 = False
    steps_to_80 = float(t_steps)
    p1_recall_at_p2_80: Optional[float] = None
    for p in pts:
        if p["p2_test_acc"] >= threshold:
            hit_80 = True
            steps_to_80 = float(p["step"])
            p1_recall_at_p2_80 = float(p["p1_recall"])
            break

    best_pt = max(pts, key=lambda r: r["p2_test_acc"])
    first_pt = pts[0]
    last_pt = pts[-1]

    return {
        "early_auc_50pct": early_auc,
        "full_auc": full_auc,
        "hit_80": hit_80,
        "steps_to_80": steps_to_80,
        "final_p2_acc": float(last_pt["p2_test_acc"]),
        "final_p2_acc_clean": float(last_pt["p2_test_acc_alt"]),
        "final_p2_acc_13way": float(last_pt["p2_test_acc_13way"]),
        "best_p2_acc": float(best_pt["p2_test_acc"]),
        "p2_acc_step0": float(first_pt["p2_test_acc"]),
        "p2_acc_13way_step0": float(first_pt["p2_test_acc_13way"]),
        "p1_recall_step0": float(first_pt["p1_recall"]),
        "p1_recall_16way_step0": float(first_pt["p1_recall_16way"]),
        "p1_recall_at_p2_80": p1_recall_at_p2_80,
        "p1_recall_final": float(last_pt["p1_recall"]),
        "p1_recall_16way_final": float(last_pt["p1_recall_16way"]),
        "joint_p1_plus_p2_final": float(last_pt["p1_recall"]) + float(last_pt["p2_test_acc"]),
        "c_mem_step0": float(first_pt["c_mem_bits"]),
        "c_mem_final": float(last_pt["c_mem_bits"]),
        "c_step_cond_final": float(last_pt["c_step_cond_bits"]),
        "c_equi_final": float(last_pt["c_equi_bits"]),
        "delta_w_fro_step0": float(first_pt["delta_w_fro"]),
        "delta_w_fro_final": float(last_pt["delta_w_fro"]),
    }


def compute_pairwise_comparisons(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute exact paired permutation tests across all required comparisons on a list
    of per-seed run records (either N=5 single-model or N=10 pooled across both LLMs).
    """
    def _vals(arm: str, metric: str) -> List[float]:
        return [float(sr["arms"][arm]["summary"][metric]) for sr in seed_runs]

    out: Dict[str, Any] = {}

    primary_pairs = [
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "MEMORIZED_P1", "PRETRAINED_BASE"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "MEMORIZED_P1", "NORM_MATCHED_DELTA_RAND"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "MEMORIZED_P1", "PERM_DELTA_P1"),
        ("MEMORIZED_P1_WD_vs_MEMORIZED_P1", "MEMORIZED_P1_WD", "MEMORIZED_P1"),
        ("NORM_MATCHED_RAND_WD_vs_NORM_MATCHED_DELTA_RAND", "NORM_MATCHED_RAND_WD", "NORM_MATCHED_DELTA_RAND"),
        ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "MEMORIZED_P1_SNP", "MEMORIZED_P1"),
        ("MEMORIZED_P1_LORA_vs_MEMORIZED_P1", "MEMORIZED_P1_LORA", "MEMORIZED_P1"),
    ]
    metrics = [
        "early_auc_50pct",
        "full_auc",
        "steps_to_80",
        "final_p2_acc",
        "c_step_cond_final",
        "c_equi_final",
        "p1_recall_final",
        "joint_p1_plus_p2_final",
    ]

    for label, arm_a, arm_b in primary_pairs:
        out[label] = {}
        for m in metrics:
            out[label][m] = exact_paired_permutation(_vals(arm_a, m), _vals(arm_b, m))

    # Selective WD Interaction: (MEMORIZED_P1_WD - MEMORIZED_P1) - (NORM_MATCHED_RAND_WD - NORM_MATCHED_DELTA_RAND)
    out["WD_SELECTIVE_INTERACTION_P1_MINUS_RAND"] = {}
    for m in ("early_auc_50pct", "full_auc", "steps_to_80", "final_p2_acc", "c_step_cond_final"):
        gain_p1 = [
            a - b
            for a, b in zip(_vals("MEMORIZED_P1_WD", m), _vals("MEMORIZED_P1", m))
        ]
        gain_rand = [
            a - b
            for a, b in zip(_vals("NORM_MATCHED_RAND_WD", m), _vals("NORM_MATCHED_DELTA_RAND", m))
        ]
        out["WD_SELECTIVE_INTERACTION_P1_MINUS_RAND"][m] = exact_paired_permutation(gain_p1, gain_rand)

    return out


# ---------------------------------------------------------------------------
# GPU-Side Implementation (Imported Inside Modal Container)
# ---------------------------------------------------------------------------

def _gpu_setup_environment() -> None:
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
    """
    Deterministically select strictly verified single-token IDs from the model's exact tokenizer.
    All prompts are assembled directly from verified token IDs so BPE never merges or splits.
    """
    def _single_id(text: str) -> Optional[int]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
        return None

    used: set = set()

    def _claim(text: str) -> int:
        tid = _single_id(text)
        if tid is None:
            raise ValueError(f"Expected single token for {text!r}, got {tokenizer.encode(text, add_special_tokens=False)}")
        if tid in used:
            raise ValueError(f"Duplicate token id {tid} for {text!r}")
        used.add(tid)
        return tid

    # Reserve token 0 so dead-rock argmax (token 0) is strictly outside all value/answer classes
    used.add(0)
    if tokenizer.eos_token_id is not None:
        used.add(int(tokenizer.eos_token_id))
    if tokenizer.bos_token_id is not None:
        used.add(int(tokenizer.bos_token_id))

    modulus = cfg["p2_modulus"]
    p2_state_tokens = [_claim(f" {i}") for i in range(modulus)]

    # 5 non-abelian D_13 group actions: +1, -1, +2, -2, neg (s -> -s mod 13)
    op_words = [" up", " down", " left", " right", " flip"]
    p2_op_tokens = [_claim(w) for w in op_words]

    # Framing tokens (distinct for P1 vs P2)
    p1_prefix = _claim(" key")
    p1_sep = _claim(" =")
    p2_prefix = _claim(" track")
    p2_sep = _claim(" :")

    # Collect remaining single-token English words for P1 values, P1 keys, and P2 distractors
    need_total = cfg["p1_num_values"] + cfg["p1_key_pool_size"] + cfg["p2_distractor_pool_size"]
    extra_ids: List[int] = []
    extra_words: List[str] = []
    for w in CANDIDATE_SINGLE_WORDS:
        tid = _single_id(w)
        if tid is not None and tid not in used:
            used.add(tid)
            extra_ids.append(tid)
            extra_words.append(w)
            if len(extra_ids) >= need_total:
                break

    if len(extra_ids) < need_total:
        # Fallback: scan safe alphabetic single tokens from vocab if ever needed
        for tid in range(100, min(20000, tokenizer.vocab_size)):
            if tid in used:
                continue
            s = tokenizer.decode([tid])
            if s.startswith(" ") and s[1:].isalpha() and 3 <= len(s[1:]) <= 7:
                re_ids = tokenizer.encode(s, add_special_tokens=False)
                if len(re_ids) == 1 and re_ids[0] == tid:
                    used.add(tid)
                    extra_ids.append(tid)
                    extra_words.append(s)
                    if len(extra_ids) >= need_total:
                        break

    assert len(extra_ids) >= need_total, f"Only found {len(extra_ids)} < {need_total} single tokens"

    n_val = cfg["p1_num_values"]
    n_key = cfg["p1_key_pool_size"]
    n_dist = cfg["p2_distractor_pool_size"]

    p1_value_tokens = extra_ids[:n_val]
    p1_key_tokens = extra_ids[n_val : n_val + n_key]
    p2_distractor_tokens = extra_ids[n_val + n_key : n_val + n_key + n_dist]

    return {
        "p1_prefix": p1_prefix,
        "p1_sep": p1_sep,
        "p1_value_tokens": p1_value_tokens,
        "p1_key_tokens": p1_key_tokens,
        "p2_prefix": p2_prefix,
        "p2_sep": p2_sep,
        "p2_state_tokens": p2_state_tokens,
        "p2_op_tokens": p2_op_tokens,
        "p2_distractor_tokens": p2_distractor_tokens,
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
    if op_idx == 4:
        return (-state) % mod
    raise ValueError(f"Unknown op_idx {op_idx}")


def _eval_d13_trace(s0: int, ops: Tuple[int, ...], mod: int = 13) -> List[int]:
    s = s0
    trace: List[int] = []
    for op in ops:
        s = _apply_d13_op(s, op, mod)
        trace.append(s)
    return trace


def _eval_d13_tuple(s0: int, ops: Tuple[int, ...], mod: int = 13) -> int:
    return _eval_d13_trace(s0, ops, mod)[-1]


def _make_p2_prompt(
    s0: int,
    ops: Tuple[int, ...],
    pools: Dict[str, Any],
    rng: random.Random,
    n_distractors: int,
) -> List[int]:
    """
    Build a fixed-length P2 prompt with 4 signal tokens (s0, op1, op2, op3) placed in order
    at 4 randomly chosen slots out of (4 + n_distractors), and remaining slots filled with
    random distractor tokens that MUST be ignored/erased.
    """
    signal = [pools["p2_state_tokens"][s0]] + [pools["p2_op_tokens"][o] for o in ops]
    total_body = len(signal) + n_distractors
    sig_positions = set(rng.sample(range(total_body), len(signal)))
    dist_pool = pools["p2_distractor_tokens"]

    body: List[int] = []
    sig_i = 0
    for pos in range(total_body):
        if pos in sig_positions:
            body.append(signal[sig_i])
            sig_i += 1
        else:
            body.append(rng.choice(dist_pool))

    return [pools["p2_prefix"]] + body + [pools["p2_sep"]]


def _generate_seed_datasets(
    seed: int,
    pools: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generate strictly deterministic, seed-specific P1 and P2 datasets plus exact pre-baked
    P2 training mini-batches shared identically across all 8 arms.
    """
    import torch

    rng = random.Random(seed * 10007 + 17)

    # --- Phase 1: K=256 unique random 4-token keys -> balanced 16 value classes ---
    k_pairs = cfg["p1_num_pairs"]
    n_vals = cfg["p1_num_values"]
    key_len = cfg["p1_key_len"]
    assert k_pairs % n_vals == 0
    per_val = k_pairs // n_vals

    keys_set: set = set()
    p1_keys: List[Tuple[int, ...]] = []
    while len(p1_keys) < k_pairs:
        k = tuple(rng.choice(pools["p1_key_tokens"]) for _ in range(key_len))
        if k not in keys_set:
            keys_set.add(k)
            p1_keys.append(k)

    p1_class_labels = [v for v in range(n_vals) for _ in range(per_val)]
    rng.shuffle(p1_class_labels)

    p1_prompts: List[List[int]] = []
    p1_target_ids: List[int] = []
    for k, cls in zip(p1_keys, p1_class_labels):
        prompt = [pools["p1_prefix"]] + list(k) + [pools["p1_sep"]]
        p1_prompts.append(prompt)
        p1_target_ids.append(pools["p1_value_tokens"][cls])

    # --- Phase 2: All 13 * 5^3 = 1,625 unique non-abelian D_13 signal tuples ---
    mod = cfg["p2_modulus"]
    n_ops = cfg["p2_num_ops"]
    n_dist = cfg["p2_num_distractors"]
    test_per_class = cfg["p2_test_per_class"]

    by_class: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {c: [] for c in range(mod)}
    for s0 in range(mod):
        for ops in itertools.product(range(5), repeat=n_ops):
            y = _eval_d13_tuple(s0, ops, mod)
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

    # Verify strict train/test disjointness on underlying signal tuples
    train_sig_set = {(s0, ops) for s0, ops, _ in p2_train_tuples}
    test_sig_set = {(s0, ops) for s0, ops, _ in p2_test_tuples}
    assert len(train_sig_set & test_sig_set) == 0, "Train/test signal tuple leakage!"
    assert len(p2_test_tuples) == mod * test_per_class

    # Build TWO independent random distractor+position views for every held-out test tuple
    # (View A = primary P2 test set; View B = independent distractor/position perturbation for C_equi)
    p2_test_prompts_a: List[List[int]] = []
    p2_test_prompts_b: List[List[int]] = []
    p2_test_target_ids: List[int] = []
    p2_test_trace_ids: List[List[int]] = []
    p2_test_class_labels: List[int] = []
    for s0, ops, y in p2_test_tuples:
        trace = _eval_d13_trace(s0, ops, mod)
        assert trace[-1] == y
        p2_test_prompts_a.append(_make_p2_prompt(s0, ops, pools, rng, n_dist))
        p2_test_prompts_b.append(_make_p2_prompt(s0, ops, pools, rng, n_dist))
        p2_test_target_ids.append(pools["p2_state_tokens"][y])
        p2_test_trace_ids.append([pools["p2_state_tokens"][st] for st in trace])
        p2_test_class_labels.append(y)

    # Pre-bake EXACT P2 training batches for T_steps so all 8 arms see identical batches!
    # Each training sequence is [prompt (10 tok), s1, s2] predicting [s1, s2, s3] causally.
    t_steps = cfg["p2_steps"]
    bsz = cfg["p2_batch_size"]
    p2_train_batches: List[Tuple[Any, Any]] = []
    for _ in range(t_steps):
        b_inputs: List[List[int]] = []
        b_targets: List[List[int]] = []
        for _ in range(bsz):
            s0, ops, y = rng.choice(p2_train_tuples)
            prompt = _make_p2_prompt(s0, ops, pools, rng, n_dist)
            trace_toks = [pools["p2_state_tokens"][st] for st in _eval_d13_trace(s0, ops, mod)]
            b_inputs.append(prompt + trace_toks[:-1])
            b_targets.append(trace_toks)
        p2_train_batches.append(
            (
                torch.tensor(b_inputs, dtype=torch.long),
                torch.tensor(b_targets, dtype=torch.long),
            )
        )

    return {
        "p1_x": torch.tensor(p1_prompts, dtype=torch.long),
        "p1_y_tok": torch.tensor(p1_target_ids, dtype=torch.long),
        "p1_y_cls": p1_class_labels,
        "p2_test_x_a": torch.tensor(p2_test_prompts_a, dtype=torch.long),
        "p2_test_x_b": torch.tensor(p2_test_prompts_b, dtype=torch.long),
        "p2_test_y_tok": torch.tensor(p2_test_target_ids, dtype=torch.long),
        "p2_test_trace_tok": torch.tensor(p2_test_trace_ids, dtype=torch.long),
        "p2_test_y_cls": p2_test_class_labels,
        "p2_train_batches": p2_train_batches,
        "n_p2_train_tuples": len(p2_train_tuples),
        "n_p2_test_tuples": len(p2_test_tuples),
    }


def _get_unique_named_params(model: Any) -> List[Tuple[str, Any]]:
    """Return deduplicated (name, Parameter) list preserving tied weights safely."""
    seen: set = set()
    out: List[Tuple[str, Any]] = []
    for name, p in model.named_parameters():
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            out.append((name, p))
    return out


def _snapshot_params_cpu(model: Any) -> Dict[str, Any]:
    return {name: p.detach().cpu().clone() for name, p in _get_unique_named_params(model)}


def _load_params_from_snapshot(model: Any, snap: Dict[str, Any]) -> None:
    import torch

    with torch.no_grad():
        for name, p in _get_unique_named_params(model):
            p.copy_(snap[name].to(device=p.device, dtype=p.dtype))


def _compute_delta_norm_fro(model: Any, w0_gpu: Dict[str, Any]) -> float:
    import torch

    sq = 0.0
    with torch.no_grad():
        for name, p in _get_unique_named_params(model):
            if name in w0_gpu:
                diff = (p.detach() - w0_gpu[name]).float()
                sq += float(torch.sum(diff * diff).item())
    return math.sqrt(max(0.0, sq))


def _build_norm_matched_and_perm_snapshots(
    w0: Dict[str, Any],
    w_p1: Dict[str, Any],
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Construct:
      - w_rand (NORM_MATCHED_DELTA_RAND): exact Gram-Schmidt orthogonal projection onto the sphere
        so BOTH ||Delta_rand_l||_F == ||Delta_l||_F AND ||W0_l + Delta_rand_l||_F == ||W_P1_l||_F
        to < 1e-5 relative error for EVERY parameter tensor l.
      - w_perm (PERM_DELTA_P1): W0_l + permute(Delta_l), preserving the EXACT parameter histogram
        and exact delta Frobenius norm ||Delta_perm_l||_F == ||Delta_l||_F to < 1e-5 per tensor.
    """
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed * 99991 + 31337)

    w_rand: Dict[str, Any] = {}
    w_perm: Dict[str, Any] = {}

    rand_delta_max_rel_err = 0.0
    rand_weight_max_rel_err = 0.0
    perm_delta_max_rel_err = 0.0
    perm_f32_delta_max_rel_err = 0.0
    perm_weight_max_rel_err = 0.0
    total_delta_sq = 0.0
    n_tensors_checked = 0

    for name in w0.keys():
        t0 = w0[name].to(torch.float64)
        tp1 = w_p1[name].to(torch.float64)
        delta = tp1 - t0
        d_norm = float(torch.linalg.norm(delta).item())
        w0_norm = float(torch.linalg.norm(t0).item())
        wp1_norm = float(torch.linalg.norm(tp1).item())
        total_delta_sq += d_norm * d_norm
        n_tensors_checked += 1

        if d_norm < 1e-12 or delta.numel() <= 1:
            w_rand[name] = tp1.to(w0[name].dtype)
            w_perm[name] = tp1.to(w0[name].dtype)
            continue

        # --- Arm 3: Exact Gram-Schmidt sphere-intersection random delta ---
        g = torch.randn(delta.shape, generator=gen, dtype=torch.float64)
        if w0_norm > 1e-12:
            # Decompose delta = delta_par + delta_perp relative to W0
            alpha = float(torch.sum(delta * t0).item()) / (w0_norm * w0_norm)
            delta_par = alpha * t0
            delta_perp = delta - delta_par
            d_perp_norm = float(torch.linalg.norm(delta_perp).item())

            # Project Gaussian g orthogonal to W0
            g_alpha = float(torch.sum(g * t0).item()) / (w0_norm * w0_norm)
            g_perp = g - g_alpha * t0
            g_perp_norm = float(torch.linalg.norm(g_perp).item())
            if g_perp_norm < 1e-12:
                # Virtually impossible in dim >= 2, fallback orthogonal draw
                g = torch.randn(delta.shape, generator=gen, dtype=torch.float64)
                g_alpha = float(torch.sum(g * t0).item()) / (w0_norm * w0_norm)
                g_perp = g - g_alpha * t0
                g_perp_norm = float(torch.linalg.norm(g_perp).item())
            base_perp = g_perp * (d_perp_norm / g_perp_norm)
            s_perp = 1.0
            a_par = alpha
            t_rand = (t0 + a_par * t0 + s_perp * base_perp).to(w0[name].dtype)
            # Up to 5 float32-quantization refinement steps so post-cast ||t_rand - t0||_F
            # and ||t_rand||_F BOTH match < 1e-6 even on 38M-element embedding matrices!
            target_dot = alpha * (w0_norm * w0_norm)
            for _ in range(5):
                dr_f = t_rand.to(torch.float64) - t0
                dr_norm = float(torch.linalg.norm(dr_f).item())
                tr_norm = float(torch.linalg.norm(t_rand.to(torch.float64)).item())
                err_d = abs(dr_norm - d_norm) / max(d_norm, 1e-12)
                err_w = abs(tr_norm - wp1_norm) / max(wp1_norm, 1e-12)
                if err_d < 1e-6 and err_w < 1e-6:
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
            s_scale = 1.0
            t_rand = (t0 + s_scale * base_rand).to(w0[name].dtype)
            for _ in range(5):
                dr_f = t_rand.to(torch.float64) - t0
                dr_norm = float(torch.linalg.norm(dr_f).item())
                if abs(dr_norm - d_norm) / max(d_norm, 1e-12) < 1e-6:
                    break
                if dr_norm > 1e-12:
                    s_scale *= (d_norm / dr_norm)
                t_rand = (t0 + s_scale * base_rand).to(w0[name].dtype)

        w_rand[name] = t_rand

        # Measure exact float32 relative errors after casting to parameter dtype
        dr_f = (t_rand.to(torch.float64) - t0)
        dr_norm = float(torch.linalg.norm(dr_f).item())
        tr_norm = float(torch.linalg.norm(t_rand.to(torch.float64)).item())
        rand_delta_max_rel_err = max(rand_delta_max_rel_err, abs(dr_norm - d_norm) / max(d_norm, 1e-12))
        rand_weight_max_rel_err = max(rand_weight_max_rel_err, abs(tr_norm - wp1_norm) / max(wp1_norm, 1e-12))

        # --- Arm 4: Exact element-wise random permutation of Delta_P1 ---
        perm_idx = torch.randperm(delta.numel(), generator=gen)
        delta_perm = delta.reshape(-1)[perm_idx].reshape(delta.shape)
        t_perm = (t0 + delta_perm).to(w0[name].dtype)
        w_perm[name] = t_perm

        # Exact permutation delta norm is bit-for-bit identical; also track post-f32-addition norm
        dp_exact_norm = float(torch.linalg.norm(delta_perm).item())
        dp_f = (t_perm.to(torch.float64) - t0)
        dp_norm = float(torch.linalg.norm(dp_f).item())
        tp_norm = float(torch.linalg.norm(t_perm.to(torch.float64)).item())
        perm_delta_max_rel_err = max(perm_delta_max_rel_err, abs(dp_exact_norm - d_norm) / max(d_norm, 1e-12))
        perm_f32_delta_max_rel_err = max(perm_f32_delta_max_rel_err, abs(dp_norm - d_norm) / max(d_norm, 1e-12))
        perm_weight_max_rel_err = max(perm_weight_max_rel_err, abs(tp_norm - wp1_norm) / max(wp1_norm, 1e-12))

    # Verify strict < 1e-5 matching on BOTH delta & weight for NORM_MATCHED_DELTA_RAND
    # and on delta Frobenius norm for PERM_DELTA_P1
    norm_report = {
        "n_tensors_checked": n_tensors_checked,
        "total_delta_p1_fro": math.sqrt(max(0.0, total_delta_sq)),
        "rand_delta_max_rel_err": rand_delta_max_rel_err,
        "rand_weight_max_rel_err": rand_weight_max_rel_err,
        "perm_delta_max_rel_err": perm_delta_max_rel_err,
        "perm_f32_delta_max_rel_err": perm_f32_delta_max_rel_err,
        "perm_weight_max_rel_err": perm_weight_max_rel_err,
        "rand_both_under_1e5": (rand_delta_max_rel_err < 1e-5 and rand_weight_max_rel_err < 1e-5),
        "perm_delta_under_1e5": (perm_delta_max_rel_err < 1e-5),
    }
    assert norm_report["rand_both_under_1e5"], f"NORM_MATCHED_DELTA_RAND norm error too large: {norm_report}"
    assert norm_report["perm_delta_under_1e5"], f"PERM_DELTA_P1 delta norm error too large: {norm_report}"
    return w_rand, w_perm, norm_report


def _build_snp_snapshot(
    w0: Dict[str, Any],
    w_p1: Dict[str, Any],
    shrink: float,
    noise_scale: float,
    seed: int,
) -> Dict[str, Any]:
    """Arm 7 (Shrink-and-Perturb): Delta_W <- shrink * Delta_W + noise_scale * rms(Delta_W) * N(0, I)."""
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed * 77773 + 555)
    w_snp: Dict[str, Any] = {}
    for name in w0.keys():
        t0 = w0[name].to(torch.float64)
        delta = w_p1[name].to(torch.float64) - t0
        d_norm = float(torch.linalg.norm(delta).item())
        if d_norm < 1e-12:
            w_snp[name] = w_p1[name].clone()
            continue
        rms = d_norm / math.sqrt(float(delta.numel()))
        noise = torch.randn(delta.shape, generator=gen, dtype=torch.float64) * (noise_scale * rms)
        w_snp[name] = (t0 + shrink * delta + noise).to(w0[name].dtype)
    return w_snp


def _attach_lora_adapters(
    model: Any,
    rank: int,
    alpha: float,
    seed: int,
) -> Tuple[List[Any], Dict[str, Any]]:
    """
    Freeze ALL base weights of model and attach fresh low-rank orthogonal LoRA adapters
    (rank=r, scaling=alpha/r, A ~ N(0, 1/sqrt(d_in)), B = 0) on ALL attention & MLP
    projection layers (supports BOTH nn.Linear for Pythia-160M and Conv1D for GPT-2).
    """
    import torch
    import torch.nn as nn

    class LoRAProjection(nn.Module):
        def __init__(self, base_mod: nn.Module, r: int, lora_alpha: float, init_gen: torch.Generator):
            super().__init__()
            self.base = base_mod
            self.is_conv1d = (type(base_mod).__name__ == "Conv1D")
            if self.is_conv1d:
                in_f, out_f = int(base_mod.weight.shape[0]), int(base_mod.weight.shape[1])
            else:
                out_f, in_f = int(base_mod.weight.shape[0]), int(base_mod.weight.shape[1])
            self.in_features = in_f
            self.out_features = out_f
            self.rank = r
            self.scaling = float(lora_alpha) / float(r)

            a_init = torch.randn((r, in_f), generator=init_gen, dtype=torch.float32) * (1.0 / math.sqrt(in_f))
            self.lora_A = nn.Parameter(a_init.to(device=base_mod.weight.device, dtype=base_mod.weight.dtype))
            self.lora_B = nn.Parameter(
                torch.zeros((out_f, r), device=base_mod.weight.device, dtype=base_mod.weight.dtype)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            lora_out = torch.nn.functional.linear(
                torch.nn.functional.linear(x, self.lora_A),
                self.lora_B,
            )
            return base_out + self.scaling * lora_out

        def delta_fro_sq(self) -> float:
            with torch.no_grad():
                ba = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
                return float(torch.sum(ba * ba).item())

    # Freeze all existing parameters first
    for p in model.parameters():
        p.requires_grad = False

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed * 54321 + 99)

    target_suffixes = (
        # Pythia / GPTNeoX attention & MLP
        "query_key_value",
        "dense",
        "dense_h_to_4h",
        "dense_4h_to_h",
        # GPT-2 attention & MLP
        "c_attn",
        "c_proj",
        "c_fc",
    )

    lora_modules: List[Any] = []
    wrapped_names: List[str] = []

    def _replace_recursive(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            is_target_type = isinstance(child, nn.Linear) or (type(child).__name__ == "Conv1D")
            if is_target_type and child_name in target_suffixes:
                wrapped = LoRAProjection(child, rank, alpha, gen)
                setattr(parent, child_name, wrapped)
                lora_modules.append(wrapped)
                wrapped_names.append(full_name)
            else:
                _replace_recursive(child, full_name)

    _replace_recursive(model)
    assert len(lora_modules) > 0, "Failed to attach any LoRA modules!"

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    meta = {
        "n_lora_modules": len(lora_modules),
        "rank": rank,
        "alpha": alpha,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_fraction": trainable_params / max(1, total_params),
        "wrapped_sample": wrapped_names[:6],
    }
    return lora_modules, meta


def _evaluate_model(
    model: Any,
    data: Dict[str, Any],
    pools: Dict[str, Any],
    device: Any,
    use_bf16: bool = True,
    mi_seed: int = 12345,
) -> Dict[str, Any]:
    """
    Evaluate model on:
      - P1 all K=256 memorized key-value pairs -> full-vocab verbatim recall, 16-way recall, C_mem (bits)
      - P2 all N_test=520 held-out test tuples under View A (primary) & View B (independent distractors)
        -> full-vocab top-1 acc, 13-way restricted acc, test CE loss, C_step_cond (bits), C_equi (bits).
    """
    import torch
    import torch.nn.functional as F
    from info_metrics import debiased_mutual_information

    model.eval()
    p1_val_ids = torch.tensor(pools["p1_value_tokens"], dtype=torch.long, device=device)
    p2_state_ids = torch.tensor(pools["p2_state_tokens"], dtype=torch.long, device=device)

    def _run_eval_logits(x_cpu: Any, y_tok_cpu: Any, batch_size: int = 520) -> Tuple[Any, float]:
        logits_chunks = []
        total_loss = 0.0
        n_total = x_cpu.shape[0]
        with torch.no_grad():
            for i in range(0, n_total, batch_size):
                xb = x_cpu[i : i + batch_size].to(device, non_blocking=True)
                yb = y_tok_cpu[i : i + batch_size].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(input_ids=xb)
                    last_logits = out.logits[:, -1, :].float()
                loss = F.cross_entropy(last_logits, yb, reduction="sum")
                total_loss += float(loss.item())
                logits_chunks.append(last_logits.cpu())
        return torch.cat(logits_chunks, dim=0), total_loss / float(n_total)

    # --- P1 Evaluation ---
    p1_logits, p1_loss = _run_eval_logits(data["p1_x"], data["p1_y_tok"])
    p1_pred_full = torch.argmax(p1_logits, dim=-1)
    p1_recall = float((p1_pred_full == data["p1_y_tok"]).float().mean().item())
    p1_pred_16 = torch.argmax(p1_logits[:, p1_val_ids.cpu()], dim=-1).tolist()
    p1_recall_16 = sum(int(a == b) for a, b in zip(p1_pred_16, data["p1_y_cls"])) / float(len(data["p1_y_cls"]))
    c_mem_bits = debiased_mutual_information(data["p1_y_cls"], p1_pred_full.tolist(), n_perm=30, seed=mi_seed)

    # --- P2 Evaluation: STRICT 3-step greedy autoregressive rollout (ZERO teacher forcing!) ---
    n_rollout = int(data["p2_test_trace_tok"].shape[1])

    def _run_p2_autoregressive_eval(
        x_prompt_cpu: Any, trace_tok_cpu: Any, batch_size: int = 520
    ) -> Tuple[Any, Any, float]:
        final_logits_chunks = []
        final_pred_chunks = []
        total_loss = 0.0
        n_total = x_prompt_cpu.shape[0]
        with torch.no_grad():
            for i in range(0, n_total, batch_size):
                xb = x_prompt_cpu[i : i + batch_size].to(device, non_blocking=True)
                tb = trace_tok_cpu[i : i + batch_size].to(device, non_blocking=True)

                # Teacher-forced CE loss on the 3 trace targets for clean loss tracking
                tf_in = torch.cat([xb, tb[:, :-1]], dim=1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    tf_logits = model(input_ids=tf_in).logits[:, -n_rollout:, :].float()
                loss = F.cross_entropy(tf_logits.reshape(-1, tf_logits.size(-1)), tb.reshape(-1), reduction="sum")
                total_loss += float(loss.item()) / float(n_rollout)

                # STRICT greedy autoregressive rollout (zero teacher forcing!)
                cur = xb
                last_step_logits = None
                for _ in range(n_rollout):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        step_logits = model(input_ids=cur).logits[:, -1, :].float()
                    next_tok = torch.argmax(step_logits, dim=-1, keepdim=True)
                    cur = torch.cat([cur, next_tok], dim=1)
                    last_step_logits = step_logits
                final_logits_chunks.append(last_step_logits.cpu())
                final_pred_chunks.append(cur[:, -1].cpu())

        return (
            torch.cat(final_logits_chunks, dim=0),
            torch.cat(final_pred_chunks, dim=0),
            total_loss / float(n_total),
        )

    p2_logits_a, p2_pred_a_full, p2_loss_a = _run_p2_autoregressive_eval(
        data["p2_test_x_a"], data["p2_test_trace_tok"]
    )
    _, p2_pred_b_full, _ = _run_p2_autoregressive_eval(
        data["p2_test_x_b"], data["p2_test_trace_tok"]
    )

    p2_acc_a = float((p2_pred_a_full == data["p2_test_y_tok"]).float().mean().item())
    p2_acc_b = float((p2_pred_b_full == data["p2_test_y_tok"]).float().mean().item())

    p2_pred_a_13 = torch.argmax(p2_logits_a[:, p2_state_ids.cpu()], dim=-1).tolist()
    p2_acc_13 = sum(int(a == b) for a, b in zip(p2_pred_a_13, data["p2_test_y_cls"])) / float(len(data["p2_test_y_cls"]))

    pred_a_list = p2_pred_a_full.tolist()
    pred_b_list = p2_pred_b_full.tolist()
    y_true_p2 = data["p2_test_y_cls"]

    c_step_cond_bits = debiased_mutual_information(y_true_p2, pred_a_list, n_perm=30, seed=mi_seed + 1)

    # Equivariance / distractor-invariance bits:
    # Keep prediction only where View A and View B agree identically (else -1).
    # For a dead-rock model, pred_a == pred_b == 0 everywhere -> constant list -> EXACT 0.000 bits!
    consistent_preds = [pa if pa == pb else -1 for pa, pb in zip(pred_a_list, pred_b_list)]
    c_equi_bits = debiased_mutual_information(y_true_p2, consistent_preds, n_perm=30, seed=mi_seed + 2)

    p2_agreement = sum(int(pa == pb) for pa, pb in zip(pred_a_list, pred_b_list)) / float(len(pred_a_list))

    # Strict NaN/Inf check
    for val_name, v in (("p1_loss", p1_loss), ("p2_loss_a", p2_loss_a)):
        if math.isnan(v) or math.isinf(v):
            raise RuntimeError(f"NaN/Inf detected during evaluation in {val_name}: {v}")

    return {
        "p1_recall": p1_recall,
        "p1_recall_16way": p1_recall_16,
        "p1_loss": p1_loss,
        "p2_test_acc": p2_acc_a,
        "p2_test_acc_alt": p2_acc_b,
        "p2_test_acc_13way": p2_acc_13,
        "p2_test_loss": p2_loss_a,
        "p2_distractor_agreement": p2_agreement,
        "c_mem_bits": float(c_mem_bits),
        "c_step_cond_bits": float(c_step_cond_bits),
        "c_equi_bits": float(c_equi_bits),
    }


def _run_dead_rock_check(
    model_name: str,
    base_model: Any,
    data: Dict[str, Any],
    pools: Dict[str, Any],
    device: Any,
) -> Dict[str, Any]:
    """
    Mandatory Dead-Rock 0.000-bit & exact-chance sanity check:
    Clone output head (untying if tied, e.g. GPT-2), zero out lm_head weight & bias ->
    constant 0.0 logits on EVERY input -> verify C_mem = C_step_cond = C_equi = 0.000 bits
    AND exact 1/16 (P1) & 1/13 (P2) restricted chance accuracy!
    """
    import torch
    import torch.nn as nn

    dr_model = copy.deepcopy(base_model).to(device)
    head = dr_model.get_output_embeddings()
    assert head is not None, f"Could not locate output head on {model_name}"
    # Untie and zero output head cleanly
    head.weight = nn.Parameter(torch.zeros_like(head.weight))
    if getattr(head, "bias", None) is not None:
        head.bias = nn.Parameter(torch.zeros_like(head.bias))

    res = _evaluate_model(dr_model, data, pools, device, use_bf16=True, mi_seed=999)
    del dr_model
    torch.cuda.empty_cache()

    expected_p1_chance = 1.0 / len(pools["p1_value_tokens"])
    expected_p2_chance = 1.0 / len(pools["p2_state_tokens"])

    passed = (
        abs(res["c_mem_bits"]) <= 1e-9
        and abs(res["c_step_cond_bits"]) <= 1e-9
        and abs(res["c_equi_bits"]) <= 1e-9
        and abs(res["p1_recall_16way"] - expected_p1_chance) <= 1e-9
        and abs(res["p2_test_acc_13way"] - expected_p2_chance) <= 1e-9
        and res["p1_recall"] == 0.0
        and res["p2_test_acc"] == 0.0
    )
    assert passed, f"DEAD ROCK CHECK FAILED for {model_name}: {res}"

    return {
        "label": f"G4_3_{model_name.replace('/', '_')}_DeadRock_ZeroHead",
        "model": model_name,
        "kind": "dead_rock",
        "is_dead_rock": True,
        "c_mem": float(res["c_mem_bits"]),
        "c_step_cond": float(res["c_step_cond_bits"]),
        "c_equi": float(res["c_equi_bits"]),
        "p1_full_vocab_acc": float(res["p1_recall"]),
        "p1_restricted_16way_acc": float(res["p1_recall_16way"]),
        "expected_p1_chance": expected_p1_chance,
        "p2_full_vocab_acc": float(res["p2_test_acc"]),
        "p2_restricted_13way_acc": float(res["p2_test_acc_13way"]),
        "expected_p2_chance": expected_p2_chance,
        "passed": passed,
    }


def _train_phase1_memorization(
    model: Any,
    data: Dict[str, Any],
    pools: Dict[str, Any],
    cfg: Dict[str, Any],
    seed: int,
    device: Any,
) -> Dict[str, Any]:
    """
    Fine-tune pretrained LLM on K=256 static incompressible key-value pairs (Adam, wd=0.0)
    until P1_recall >= target_recall AND P1_loss <= target_loss (at least p1_min_steps).
    """
    import torch
    import torch.nn.functional as F

    model.train()
    betas = tuple(cfg.get("p2_betas", [0.9, 0.95]))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["p1_lr"], betas=betas, weight_decay=0.0)
    rng = random.Random(seed * 313 + 7)
    n_pairs = data["p1_x"].shape[0]
    bsz = cfg["p1_batch_size"]
    indices = list(range(n_pairs))

    p1_x_gpu = data["p1_x"].to(device)
    p1_y_gpu = data["p1_y_tok"].to(device)

    final_eval: Dict[str, Any] = {}
    steps_run = 0
    for step in range(1, cfg["p1_max_steps"] + 1):
        steps_run = step
        if (step - 1) % max(1, n_pairs // bsz) == 0:
            rng.shuffle(indices)
        start = ((step - 1) * bsz) % n_pairs
        batch_idx = indices[start : start + bsz]
        if len(batch_idx) < bsz:
            batch_idx = batch_idx + indices[: bsz - len(batch_idx)]

        xb = p1_x_gpu[batch_idx]
        yb = p1_y_gpu[batch_idx]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            out = model(input_ids=xb)
            logits = out.logits[:, -1, :].float()
            loss = F.cross_entropy(logits, yb)
        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"NaN/Inf in Phase 1 training at step {step}")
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

    final_eval = _evaluate_model(model, data, pools, device, use_bf16=True, mi_seed=seed * 100 + steps_run)

    return {
        "p1_steps_run": steps_run,
        "p1_final_recall": final_eval["p1_recall"],
        "p1_final_loss": final_eval["p1_loss"],
        "p1_final_c_mem_bits": final_eval["c_mem_bits"],
        "p1_init_p2_acc": final_eval["p2_test_acc"],
    }


def _run_phase2_arm(
    arm_name: str,
    model: Any,
    w0_gpu: Dict[str, Any],
    data: Dict[str, Any],
    pools: Dict[str, Any],
    cfg: Dict[str, Any],
    seed: int,
    device: Any,
    steps_override: Optional[int] = None,
    eval_every_override: Optional[int] = None,
    use_anchored_wd: bool = False,
    lora_modules: Optional[List[Any]] = None,
    base_p1_delta_fro_sq: float = 0.0,
) -> Dict[str, Any]:
    """
    Fine-tune a single Phase 2 arm on the EXACT shared P2 training batches and evaluate every eval_every steps.
    """
    import torch
    import torch.nn.functional as F

    t_steps = steps_override if steps_override is not None else cfg["p2_steps"]
    eval_every = eval_every_override if eval_every_override is not None else cfg["p2_eval_every"]
    lr = cfg["p2_lr"]
    wd_anchor = cfg["wd_anchor"]

    trainable = [p for p in model.parameters() if p.requires_grad]
    betas = tuple(cfg.get("p2_betas", [0.9, 0.95]))
    opt = torch.optim.AdamW(trainable, lr=lr, betas=betas, weight_decay=0.0)

    def _measure_delta_fro() -> Tuple[float, float]:
        if lora_modules is not None:
            lora_sq = sum(m.delta_fro_sq() for m in lora_modules)
            # Base weights frozen at W^(P1); report both LoRA adapter Fro norm and combined magnitude
            return math.sqrt(max(0.0, base_p1_delta_fro_sq + lora_sq)), math.sqrt(max(0.0, lora_sq))
        return _compute_delta_norm_fro(model, w0_gpu), 0.0

    history: List[Dict[str, Any]] = []

    # Step 0 evaluation
    ev0 = _evaluate_model(model, data, pools, device, use_bf16=True, mi_seed=seed * 1000)
    dfro0, lfro0 = _measure_delta_fro()
    ev0["step"] = 0
    ev0["train_loss"] = None
    ev0["delta_w_fro"] = dfro0
    ev0["lora_delta_fro"] = lfro0
    history.append(ev0)

    t0 = time.perf_counter()
    model.train()
    last_train_loss = 0.0
    warmup_steps = int(cfg.get("p2_warmup_steps", 0))
    n_trace = int(cfg["p2_num_ops"])
    for step in range(1, t_steps + 1):
        # Clean linear warmup shared identically across all 8 arms
        if warmup_steps > 0 and step <= warmup_steps:
            cur_lr = lr * (float(step) / float(warmup_steps))
        else:
            cur_lr = lr
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        xb_cpu, yb_cpu = data["p2_train_batches"][step - 1]
        xb = xb_cpu.to(device, non_blocking=True)
        yb = yb_cpu.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            out = model(input_ids=xb)
            logits = out.logits[:, -n_trace:, :].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))

        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"NaN/Inf in Phase 2 arm={arm_name} seed={seed} step={step}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, cfg["p2_grad_clip"])
        opt.step()

        # Decoupled anchored weight decay pulling Delta_W = (W - W^(0)) -> 0
        if use_anchored_wd:
            decay_alpha = cur_lr * wd_anchor
            with torch.no_grad():
                for name, p in _get_unique_named_params(model):
                    if p.requires_grad and name in w0_gpu:
                        p.data.add_(w0_gpu[name] - p.data, alpha=decay_alpha)

        last_train_loss = float(loss.item())

        if step % eval_every == 0 or step == t_steps:
            ev = _evaluate_model(model, data, pools, device, use_bf16=True, mi_seed=seed * 1000 + step)
            dfro, lfro = _measure_delta_fro()
            ev["step"] = step
            ev["train_loss"] = last_train_loss
            ev["delta_w_fro"] = dfro
            ev["lora_delta_fro"] = lfro
            history.append(ev)
            model.train()

    elapsed_s = time.perf_counter() - t0
    summary = compute_curve_summary(history, t_steps=t_steps, threshold=0.80)
    return {
        "arm": arm_name,
        "elapsed_sec": elapsed_s,
        "history": history,
        "summary": summary,
    }


def _execute_single_seed(
    model_name: str,
    base_model: Any,
    w0_cpu: Dict[str, Any],
    w0_gpu: Dict[str, Any],
    pools: Dict[str, Any],
    seed: int,
    cfg: Dict[str, Any],
    device: Any,
    arms_to_run: Sequence[str] = ARM_NAMES,
    steps_override: Optional[int] = None,
    eval_every_override: Optional[int] = None,
) -> Dict[str, Any]:
    import torch

    t_seed_start = time.perf_counter()
    _seed_everything(seed)
    data = _generate_seed_datasets(seed, pools, cfg)

    # Phase 1: Train MEMORIZED_P1 starting from exact W^(0)
    _load_params_from_snapshot(base_model, w0_cpu)
    t_p1 = time.perf_counter()
    p1_info = _train_phase1_memorization(base_model, data, pools, cfg, seed, device)
    p1_info["elapsed_sec"] = time.perf_counter() - t_p1
    assert p1_info["p1_final_recall"] >= 0.98, (
        f"Phase 1 failed to lock >=0.98 recall on {model_name} seed={seed}: {p1_info}"
    )

    w_p1_cpu = _snapshot_params_cpu(base_model)
    w_rand_cpu, w_perm_cpu, norm_report = _build_norm_matched_and_perm_snapshots(w0_cpu, w_p1_cpu, seed)
    w_snp_cpu = _build_snp_snapshot(w0_cpu, w_p1_cpu, cfg["snp_shrink"], cfg["snp_noise_scale"], seed)
    base_p1_delta_fro_sq = norm_report["total_delta_p1_fro"] ** 2

    arm_results: Dict[str, Any] = {}
    lora_meta: Optional[Dict[str, Any]] = None

    for arm_name in arms_to_run:
        _seed_everything(seed * 100 + ARM_NAMES.index(arm_name))
        if arm_name == "PRETRAINED_BASE":
            _load_params_from_snapshot(base_model, w0_cpu)
            arm_results[arm_name] = _run_phase2_arm(
                arm_name, base_model, w0_gpu, data, pools, cfg, seed, device,
                steps_override=steps_override, eval_every_override=eval_every_override,
                use_anchored_wd=False,
            )
        elif arm_name == "MEMORIZED_P1":
            _load_params_from_snapshot(base_model, w_p1_cpu)
            arm_results[arm_name] = _run_phase2_arm(
                arm_name, base_model, w0_gpu, data, pools, cfg, seed, device,
                steps_override=steps_override, eval_every_override=eval_every_override,
                use_anchored_wd=False,
            )
        elif arm_name == "NORM_MATCHED_DELTA_RAND":
            _load_params_from_snapshot(base_model, w_rand_cpu)
            arm_results[arm_name] = _run_phase2_arm(
                arm_name, base_model, w0_gpu, data, pools, cfg, seed, device,
                steps_override=steps_override, eval_every_override=eval_every_override,
                use_anchored_wd=False,
            )
        elif arm_name == "PERM_DELTA_P1":
            _load_params_from_snapshot(base_model, w_perm_cpu)
            arm_results[arm_name] = _run_phase2_arm(
                arm_name, base_model, w0_gpu, data, pools, cfg, seed, device,
                steps_override=steps_override, eval_every_override=eval_every_override,
                use_anchored_wd=False,
            )
        elif arm_name == "MEMORIZED_P1_WD":
            _load_params_from_snapshot(base_model, w_p1_cpu)
            arm_results[arm_name] = _run_phase2_arm(
                arm_name, base_model, w0_gpu, data, pools, cfg, seed, device,
                steps_override=steps_override, eval_every_override=eval_every_override,
                use_anchored_wd=True,
            )
        elif arm_name == "NORM_MATCHED_RAND_WD":
            _load_params_from_snapshot(base_model, w_rand_cpu)
            arm_results[arm_name] = _run_phase2_arm(
                arm_name, base_model, w0_gpu, data, pools, cfg, seed, device,
                steps_override=steps_override, eval_every_override=eval_every_override,
                use_anchored_wd=True,
            )
        elif arm_name == "MEMORIZED_P1_SNP":
            _load_params_from_snapshot(base_model, w_snp_cpu)
            arm_results[arm_name] = _run_phase2_arm(
                arm_name, base_model, w0_gpu, data, pools, cfg, seed, device,
                steps_override=steps_override, eval_every_override=eval_every_override,
                use_anchored_wd=False,
            )
        elif arm_name == "MEMORIZED_P1_LORA":
            # Deepcopy clean W^(P1) so attaching LoRA never mutates base_model structure
            _load_params_from_snapshot(base_model, w_p1_cpu)
            lora_model = copy.deepcopy(base_model).to(device)
            lora_mods, lora_meta = _attach_lora_adapters(
                lora_model, rank=cfg["lora_rank"], alpha=cfg["lora_alpha"], seed=seed
            )
            arm_results[arm_name] = _run_phase2_arm(
                arm_name, lora_model, w0_gpu, data, pools, cfg, seed, device,
                steps_override=steps_override, eval_every_override=eval_every_override,
                use_anchored_wd=False,
                lora_modules=lora_mods,
                base_p1_delta_fro_sq=base_p1_delta_fro_sq,
            )
            # Supplementary check: verify frozen base weights retain 100% P1 recall if adapter is detached
            saved_scales = [m.scaling for m in lora_mods]
            for m in lora_mods:
                m.scaling = 0.0
            ev_detached = _evaluate_model(lora_model, data, pools, device, use_bf16=True, mi_seed=seed * 999)
            for m, sc in zip(lora_mods, saved_scales):
                m.scaling = sc
            arm_results[arm_name]["summary"]["p1_recall_adapter_detached"] = float(ev_detached["p1_recall"])
            del lora_model, lora_mods
            torch.cuda.empty_cache()
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        s = arm_results[arm_name]["summary"]
        print(
            f"  [{model_name} seed={seed}] {arm_name:24s} | "
            f"P2: init={s['p2_acc_step0']:.3f} final={s['final_p2_acc']:.3f} "
            f"eAUC={s['early_auc_50pct']:.3f} fAUC={s['full_auc']:.3f} st80={s['steps_to_80']:5.0f} | "
            f"P1: init={s['p1_recall_step0']:.3f} final={s['p1_recall_final']:.3f} | "
            f"||dW||: {s['delta_w_fro_step0']:.2f}->{s['delta_w_fro_final']:.2f} "
            f"({arm_results[arm_name]['elapsed_sec']:.1f}s)",
            flush=True,
        )

    # Restore clean W^(0)
    _load_params_from_snapshot(base_model, w0_cpu)
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "seed": seed,
        "n_p2_train_tuples": data["n_p2_train_tuples"],
        "n_p2_test_tuples": data["n_p2_test_tuples"],
        "phase1": p1_info,
        "norm_match_check": norm_report,
        "lora_meta": lora_meta,
        "arms": arm_results,
        "seed_elapsed_sec": time.perf_counter() - t_seed_start,
    }


# ---------------------------------------------------------------------------
# Modal Remote GPU Functions (MANDATORY GUARDS: A100-40GB, timeout=900, retries=0)
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=900,
    retries=0,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_smoke_test_remote(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Mandatory low-cost smoke test (< $0.05):
      1. Download & cache EleutherAI/pythia-160m and gpt2.
      2. Run Dead-Rock 0.000-bit + exact-chance checks on BOTH LLMs.
      3. Run 1 seed of P1 lock-in + Frobenius norm matching (< 1e-5) + 15-step all-8-arm stability check
         on BOTH models, PLUS 1-seed full-horizon (200-step) diagnostic on PRETRAINED_BASE, MEMORIZED_P1,
         NORM_MATCHED_DELTA_RAND, MEMORIZED_P1_WD, MEMORIZED_P1_LORA for EleutherAI/pythia-160m to verify
         P2 learnability (>= 0.85) and intervention scales before launching the N=5 sweep.
    """
    _gpu_setup_environment()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[SMOKE] GPU={gpu_name} | PyTorch={torch.__version__}", flush=True)

    dead_rock_checks: List[Dict[str, Any]] = []
    smoke_15step: Dict[str, Any] = {}
    calib_200step: Dict[str, Any] = {}

    for model_name in cfg["models"]:
        print(f"\n[SMOKE] Loading {model_name}...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_name, cache_dir="/hf_cache")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32, cache_dir="/hf_cache"
        ).to(device)
        pools = _build_verified_token_pools(tok, cfg)

        # Dead-Rock check on seed 101 dataset
        _seed_everything(101)
        data0 = _generate_seed_datasets(101, pools, cfg)
        dr = _run_dead_rock_check(model_name, model, data0, pools, device)
        dead_rock_checks.append(dr)
        print(
            f"[SMOKE] Dead-Rock {model_name}: PASS={dr['passed']} "
            f"C_mem={dr['c_mem']:.4f} C_step={dr['c_step_cond']:.4f} C_equi={dr['c_equi']:.4f} "
            f"P1_16way={dr['p1_restricted_16way_acc']:.4f} P2_13way={dr['p2_restricted_13way_acc']:.4f}",
            flush=True,
        )

        w0_cpu = _snapshot_params_cpu(model)
        w0_gpu = {k: v.to(device) for k, v in w0_cpu.items()}

        # Single-seed full 8-arm diagnostic (also verifies zero NaNs, Frobenius norm matching < 1e-5,
        # P1 lock-in >= 0.98, and P2 learnability >= 0.85 within T_steps!)
        print(f"[SMOKE] Running seed 101 8-arm diagnostic ({cfg['p2_steps']} steps) on {model_name}...", flush=True)
        res_full = _execute_single_seed(
            model_name, model, w0_cpu, w0_gpu, pools, seed=101, cfg=cfg, device=device,
            arms_to_run=ARM_NAMES,
        )
        smoke_15step[model_name] = {
            "phase1": res_full["phase1"],
            "norm_match_check": res_full["norm_match_check"],
            "lora_meta": res_full["lora_meta"],
            "elapsed_sec": res_full["seed_elapsed_sec"],
        }
        calib_200step[model_name] = res_full

        del model, w0_cpu, w0_gpu
        torch.cuda.empty_cache()

    hf_cache_vol.commit()
    total_sec = time.perf_counter() - t_start
    return {
        "mode": "smoke",
        "gpu_name": gpu_name,
        "wall_clock_sec": total_sec,
        "estimated_usd": total_sec * A100_40GB_USD_PER_SEC,
        "config": cfg,
        "dead_rock_checks": dead_rock_checks,
        "smoke_15step": smoke_15step,
        "diag_seed101": calib_200step,
    }


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=900,
    retries=0,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_model_sweep_remote(model_name: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute the complete N=5 paired-seed 8-arm experiment for a single open-weight LLM
    on a single A100-40GB GPU (timeout=900s, retries=0).
    """
    _gpu_setup_environment()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"\n[FULL SWEEP] Model={model_name} | GPU={gpu_name} | Seeds={cfg['seeds']}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_name, cache_dir="/hf_cache")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, cache_dir="/hf_cache"
    ).to(device)
    n_total_params = sum(p.numel() for p in model.parameters())
    pools = _build_verified_token_pools(tok, cfg)

    # Mandatory Dead-Rock check for this model
    _seed_everything(cfg["seeds"][0])
    dr_data = _generate_seed_datasets(cfg["seeds"][0], pools, cfg)
    dead_rock = _run_dead_rock_check(model_name, model, dr_data, pools, device)
    print(
        f"[DEAD-ROCK] {model_name}: PASS={dead_rock['passed']} | "
        f"C_mem={dead_rock['c_mem']:.4f} C_step={dead_rock['c_step_cond']:.4f} C_equi={dead_rock['c_equi']:.4f} | "
        f"P1_16way={dead_rock['p1_restricted_16way_acc']:.4f} P2_13way={dead_rock['p2_restricted_13way_acc']:.4f}",
        flush=True,
    )

    w0_cpu = _snapshot_params_cpu(model)
    w0_gpu = {k: v.to(device) for k, v in w0_cpu.items()}

    seed_runs: List[Dict[str, Any]] = []
    for seed in cfg["seeds"]:
        print(f"\n--- [{model_name}] Paired Seed {seed} ---", flush=True)
        sr = _execute_single_seed(
            model_name, model, w0_cpu, w0_gpu, pools, seed=seed, cfg=cfg, device=device,
            arms_to_run=ARM_NAMES,
        )
        seed_runs.append(sr)

    hf_cache_vol.commit()
    wall_sec = time.perf_counter() - t_start

    # Compute per-arm aggregate stats and exact 2^N paired permutation tests for this model
    arm_agg: Dict[str, Any] = {}
    for arm in ARM_NAMES:
        summaries = [sr["arms"][arm]["summary"] for sr in seed_runs]
        n = len(summaries)
        agg_entry: Dict[str, Any] = {"n_seeds": n}
        for key in (
            "early_auc_50pct",
            "full_auc",
            "steps_to_80",
            "final_p2_acc",
            "final_p2_acc_clean",
            "final_p2_acc_13way",
            "best_p2_acc",
            "p2_acc_step0",
            "p2_acc_13way_step0",
            "p1_recall_step0",
            "p1_recall_16way_step0",
            "p1_recall_final",
            "joint_p1_plus_p2_final",
            "c_mem_step0",
            "c_mem_final",
            "c_step_cond_final",
            "c_equi_final",
            "delta_w_fro_step0",
            "delta_w_fro_final",
        ):
            vals = [float(s[key]) for s in summaries]
            mean_v = sum(vals) / n
            sd_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / max(1, n - 1)) if n > 1 else 0.0
            agg_entry[key] = {"mean": mean_v, "std": sd_v, "values": vals}
        agg_entry["hit_80_count"] = sum(1 for s in summaries if s["hit_80"])
        agg_entry["hit_80_rate"] = agg_entry["hit_80_count"] / n
        at80_vals = [s["p1_recall_at_p2_80"] for s in summaries if s["p1_recall_at_p2_80"] is not None]
        agg_entry["p1_recall_at_p2_80"] = {
            "count": len(at80_vals),
            "mean": (sum(at80_vals) / len(at80_vals)) if at80_vals else None,
            "values": at80_vals,
        }
        arm_agg[arm] = agg_entry

    comparisons = compute_pairwise_comparisons(seed_runs)

    return {
        "model": model_name,
        "n_params": n_total_params,
        "gpu_name": gpu_name,
        "wall_clock_sec": wall_sec,
        "estimated_usd": wall_sec * A100_40GB_USD_PER_SEC,
        "dead_rock_check": dead_rock,
        "arm_aggregates": arm_agg,
        "paired_comparisons": comparisons,
        "seed_runs": seed_runs,
    }


# ---------------------------------------------------------------------------
# Summary Markdown Renderer
# ---------------------------------------------------------------------------

def _render_summary_markdown(results: Dict[str, Any]) -> str:
    lines: List[str] = []
    cfg = results["config"]
    rt = results["runtime"]
    lines.append("# Project Cartography — Gate 4 Workstream `G4-3`: Real Open-Weight LLM Memory Trap")
    lines.append("")
    lines.append(f"- **Timestamp (UTC)**: `{results['timestamp_utc']}`")
    lines.append(f"- **Hardware**: Modal Single GPU `{rt['gpu_name']}` (PyTorch bf16 autocast + fp32 parameters/Adam, `timeout=900`, `retries=0`)")
    lines.append(f"- **Models**: `EleutherAI/pythia-160m` (`N = {len(cfg['seeds'])}` paired seeds) + `gpt2` 124M (`N = {len(cfg['seeds'])}` paired seeds), Pooled `N = {2 * len(cfg['seeds'])}`")
    lines.append(f"- **Total Modal GPU Wall-Clock**: `{rt['total_gpu_wall_clock_sec']:.2f}s` (`{rt['total_gpu_wall_clock_sec']/60.0:.2f} min`) | **Estimated USD Cost**: `${rt['total_estimated_usd']:.3f}` (at `$2.10/hr` A100-40GB)")
    lines.append(f"- **Phase 1 (`P1`)**: `K = {cfg['p1_num_pairs']}` incompressible 4-token key -> 1-token value pairs (`{cfg['p1_num_values']}` balanced classes, Adam `lr = {cfg['p1_lr']}`, `wd = 0.0`, locked to `P1_recall >= 0.98`)")
    lines.append(f"- **Phase 2 (`P2`)**: Non-abelian `D_{cfg['p2_modulus']}` (`mod {cfg['p2_modulus']}`) `{cfg['p2_num_ops']}`-step modular state tracking + `{cfg['p2_num_distractors']}` random-position interleaved distractors, strictly disjoint held-out test set (`N_test = {cfg['p2_modulus'] * cfg['p2_test_per_class']}`, exact `{cfg['p2_test_per_class']}`/class), `T_steps = {cfg['p2_steps']}`, `lr = {cfg['p2_lr']}`, `wd_anchor = {cfg['wd_anchor']}`, `LoRA r = {cfg['lora_rank']}, alpha = {cfg['lora_alpha']}`")
    lines.append("")

    # 0. Dead-Rock & Norm-Match Sanity Audit
    lines.append("## 0. Mandatory Dead-Rock (`0.000`-bit) & Exact Frobenius Norm-Matching Audit")
    lines.append("")
    lines.append("| Model | Kind | `C_mem` (b) | `C_step_cond` (b) | `C_equi` (b) | `P1` 16-way | `P2` 13-way | Full-Vocab Acc | Status |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for dr in results["dead_rock_checks"]:
        lines.append(
            f"| `{dr['model']}` | `{dr['kind']}` | `{dr['c_mem']:.4f}` | `{dr['c_step_cond']:.4f}` | "
            f"`{dr['c_equi']:.4f}` | `{dr['p1_restricted_16way_acc']:.4f}` (exp `{dr['expected_p1_chance']:.4f}`) | "
            f"`{dr['p2_restricted_13way_acc']:.4f}` (exp `{dr['expected_p2_chance']:.4f}`) | "
            f"`{dr['p1_full_vocab_acc']:.4f}` / `{dr['p2_full_vocab_acc']:.4f}` | **{'PASS' if dr['passed'] else 'FAIL'}** |"
        )
    lines.append("")

    lines.append("| Model | Max `RAND` `||Delta||_F` Rel Err | Max `RAND` `||W||_F` Rel Err | Max `PERM` `||Delta||_F` Rel Err | Max `PERM` `||W||_F` Rel Err | Mean `||Delta_P1||_F` | Status |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for mname in cfg["models"]:
        nm = results["norm_match_summary"][mname]
        ok = nm["all_rand_under_1e5"] and nm["all_perm_delta_under_1e5"]
        lines.append(
            f"| `{mname}` | `{nm['max_rand_delta_rel_err']:.2e}` | `{nm['max_rand_weight_rel_err']:.2e}` | "
            f"`{nm['max_perm_delta_rel_err']:.2e}` | `{nm['max_perm_weight_rel_err']:.2e}` | "
            f"`{nm['mean_delta_p1_fro']:.2f}` | **{'PASS' if ok else 'FAIL'}** |"
        )
    lines.append("")

    # Per-model 8-Arm Summary Tables
    for idx, mname in enumerate(cfg["models"], start=1):
        mres = results["models"][mname]
        lines.append(f"## {idx}. `{mname}` (`N = {len(cfg['seeds'])}` Paired Seeds, `{mres['wall_clock_sec']:.1f}s` GPU)")
        lines.append("")
        lines.append("| Arm | Early AUC (50%) | Full AUC | Steps-to-0.80 | Hit `>=0.80` | Final `P2` Acc | `C_step` (b) | `C_equi` (b) | `P1` Step 0 | `P1` @`P2>=0.8` | `P1` Final | Joint `P1+P2` | `||dW||_F` `0->T` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ARM_NAMES:
            ag = mres["arm_aggregates"][arm]
            at80 = ag["p1_recall_at_p2_80"]["mean"]
            at80_str = f"{at80:.3f}" if at80 is not None else "N/A"
            lines.append(
                f"| `{arm}` | {ag['early_auc_50pct']['mean']:.3f} ± {ag['early_auc_50pct']['std']:.3f} | "
                f"{ag['full_auc']['mean']:.3f} ± {ag['full_auc']['std']:.3f} | "
                f"{ag['steps_to_80']['mean']:.1f} ± {ag['steps_to_80']['std']:.1f} | "
                f"{ag['hit_80_count']}/{ag['n_seeds']} | "
                f"{ag['final_p2_acc']['mean']:.3f} ± {ag['final_p2_acc']['std']:.3f} | "
                f"{ag['c_step_cond_final']['mean']:.2f} | {ag['c_equi_final']['mean']:.2f} | "
                f"{ag['p1_recall_step0']['mean']:.3f} | {at80_str} | "
                f"{ag['p1_recall_final']['mean']:.3f} | "
                f"{ag['joint_p1_plus_p2_final']['mean']:.3f} | "
                f"{ag['delta_w_fro_step0']['mean']:.2f}->{ag['delta_w_fro_final']['mean']:.2f} |"
            )
        lines.append("")

        # Per-model exact paired permutation table (2^5 = 32 flips)
        pc = mres["paired_comparisons"]
        lines.append(f"### `{mname}` Exact Paired Permutation Tests (`2^5 = 32` Exact Sign-Flips)")
        lines.append("")
        lines.append("| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | `p_less` | `p_greater` | `p_two_sided` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        key_rows = [
            ("MEMORIZED_P1_vs_PRETRAINED_BASE", "early_auc_50pct"),
            ("MEMORIZED_P1_vs_PRETRAINED_BASE", "full_auc"),
            ("MEMORIZED_P1_vs_PRETRAINED_BASE", "steps_to_80"),
            ("MEMORIZED_P1_vs_PRETRAINED_BASE", "final_p2_acc"),
            ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "early_auc_50pct"),
            ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "full_auc"),
            ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "steps_to_80"),
            ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "final_p2_acc"),
            ("MEMORIZED_P1_vs_PERM_DELTA_P1", "early_auc_50pct"),
            ("MEMORIZED_P1_vs_PERM_DELTA_P1", "full_auc"),
            ("MEMORIZED_P1_vs_PERM_DELTA_P1", "steps_to_80"),
            ("MEMORIZED_P1_vs_PERM_DELTA_P1", "final_p2_acc"),
            ("MEMORIZED_P1_WD_vs_MEMORIZED_P1", "early_auc_50pct"),
            ("MEMORIZED_P1_WD_vs_MEMORIZED_P1", "full_auc"),
            ("MEMORIZED_P1_WD_vs_MEMORIZED_P1", "steps_to_80"),
            ("MEMORIZED_P1_WD_vs_MEMORIZED_P1", "final_p2_acc"),
            ("WD_SELECTIVE_INTERACTION_P1_MINUS_RAND", "early_auc_50pct"),
            ("WD_SELECTIVE_INTERACTION_P1_MINUS_RAND", "full_auc"),
            ("WD_SELECTIVE_INTERACTION_P1_MINUS_RAND", "steps_to_80"),
            ("WD_SELECTIVE_INTERACTION_P1_MINUS_RAND", "final_p2_acc"),
            ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "early_auc_50pct"),
            ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "full_auc"),
            ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "steps_to_80"),
            ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "final_p2_acc"),
            ("MEMORIZED_P1_LORA_vs_MEMORIZED_P1", "joint_p1_plus_p2_final"),
            ("MEMORIZED_P1_LORA_vs_MEMORIZED_P1", "p1_recall_final"),
            ("MEMORIZED_P1_LORA_vs_MEMORIZED_P1", "final_p2_acc"),
            ("MEMORIZED_P1_LORA_vs_MEMORIZED_P1", "full_auc"),
        ]
        for comp_key, metric in key_rows:
            st = pc[comp_key][metric]
            lines.append(
                f"| `{comp_key}` | `{metric}` | {st['mean_a']:.4f} | {st['mean_b']:.4f} | "
                f"{st['mean_diff']:+.4f} | {st['p_less']:.5f} | {st['p_greater']:.5f} | {st['p_two_sided']:.5f} |"
            )
        lines.append("")

    # Pooled N=10 Exact Paired Permutation Table (2^10 = 1024 flips)
    pooled = results["pooled_paired_comparisons"]
    lines.append(f"## 3. Pooled Cross-Architecture Exact Paired Permutation Tests (`N = 10`, `2^10 = 1024` Exact Sign-Flips)")
    lines.append("")
    lines.append("| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    pooled_rows = [
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "early_auc_50pct"),
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "full_auc"),
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "steps_to_80"),
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "final_p2_acc"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "early_auc_50pct"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "full_auc"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "steps_to_80"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "final_p2_acc"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "early_auc_50pct"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "full_auc"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "steps_to_80"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "final_p2_acc"),
        ("MEMORIZED_P1_WD_vs_MEMORIZED_P1", "early_auc_50pct"),
        ("MEMORIZED_P1_WD_vs_MEMORIZED_P1", "full_auc"),
        ("MEMORIZED_P1_WD_vs_MEMORIZED_P1", "steps_to_80"),
        ("MEMORIZED_P1_WD_vs_MEMORIZED_P1", "final_p2_acc"),
        ("WD_SELECTIVE_INTERACTION_P1_MINUS_RAND", "early_auc_50pct"),
        ("WD_SELECTIVE_INTERACTION_P1_MINUS_RAND", "full_auc"),
        ("WD_SELECTIVE_INTERACTION_P1_MINUS_RAND", "steps_to_80"),
        ("WD_SELECTIVE_INTERACTION_P1_MINUS_RAND", "final_p2_acc"),
        ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "early_auc_50pct"),
        ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "full_auc"),
        ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "steps_to_80"),
        ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "final_p2_acc"),
        ("MEMORIZED_P1_LORA_vs_MEMORIZED_P1", "joint_p1_plus_p2_final"),
        ("MEMORIZED_P1_LORA_vs_MEMORIZED_P1", "p1_recall_final"),
        ("MEMORIZED_P1_LORA_vs_MEMORIZED_P1", "final_p2_acc"),
        ("MEMORIZED_P1_LORA_vs_MEMORIZED_P1", "full_auc"),
    ]
    for comp_key, metric in pooled_rows:
        st = pooled[comp_key][metric]
        lines.append(
            f"| `{comp_key}` | `{metric}` | {st['mean_a']:.4f} | {st['mean_b']:.4f} | "
            f"{st['mean_diff']:+.4f} | {st['cohen_dz']:+.2f} | "
            f"{st['p_less']:.5f} | {st['p_greater']:.5f} | {st['p_two_sided']:.5f} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Local CLI Entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    mode: str = "smoke",
    p2_steps: int = DEFAULT_CONFIG["p2_steps"],
    p2_lr: float = DEFAULT_CONFIG["p2_lr"],
    p1_lr: float = DEFAULT_CONFIG["p1_lr"],
    p1_min_steps: int = DEFAULT_CONFIG["p1_min_steps"],
    wd_anchor: float = DEFAULT_CONFIG["wd_anchor"],
    lora_alpha: float = DEFAULT_CONFIG["lora_alpha"],
) -> None:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["p2_steps"] = int(p2_steps)
    cfg["p2_lr"] = float(p2_lr)
    cfg["p1_lr"] = float(p1_lr)
    cfg["p1_min_steps"] = int(p1_min_steps)
    cfg["wd_anchor"] = float(wd_anchor)
    cfg["lora_alpha"] = float(lora_alpha)

    if mode == "smoke":
        print("=== Running MANDATORY Modal GPU Smoke Test (A100-40GB, timeout=900, retries=0) ===", flush=True)
        smoke = run_smoke_test_remote.remote(cfg)
        SMOKE_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(SMOKE_JSON_PATH, "w", encoding="utf-8") as fh:
            json.dump(smoke, fh, indent=2, sort_keys=True)
        print(
            f"\n=== SMOKE TEST COMPLETE: {smoke['wall_clock_sec']:.2f}s "
            f"(est ${smoke['estimated_usd']:.4f}) -> {SMOKE_JSON_PATH} ===",
            flush=True,
        )
        for dr in smoke["dead_rock_checks"]:
            print(
                f"  DEAD-ROCK {dr['model']}: PASS={dr['passed']} "
                f"C_mem={dr['c_mem']:.4f} C_step={dr['c_step_cond']:.4f} C_equi={dr['c_equi']:.4f}",
                flush=True,
            )
        for mname, d in smoke["diag_seed101"].items():
            nm = d["norm_match_check"]
            print(
                f"\n  DIAG {mname} (seed 101) | P1 steps={d['phase1']['p1_steps_run']} "
                f"recall={d['phase1']['p1_final_recall']:.4f} loss={d['phase1']['p1_final_loss']:.4f} | "
                f"||dW_P1||={nm['total_delta_p1_fro']:.2f} "
                f"rand_err=({nm['rand_delta_max_rel_err']:.2e},{nm['rand_weight_max_rel_err']:.2e}) "
                f"perm_err=({nm['perm_delta_max_rel_err']:.2e},{nm['perm_weight_max_rel_err']:.2e})",
                flush=True,
            )
            for arm, ares in d["arms"].items():
                s = ares["summary"]
                print(
                    f"    {arm:24s}: P2 init={s['p2_acc_step0']:.3f}({s['p2_acc_13way_step0']:.3f}) "
                    f"final={s['final_p2_acc']:.3f} eAUC={s['early_auc_50pct']:.3f} fAUC={s['full_auc']:.3f} "
                    f"st80={s['steps_to_80']:5.0f} | P1 init={s['p1_recall_step0']:.3f} "
                    f"final={s['p1_recall_final']:.3f} | C_step={s['c_step_cond_final']:.2f} "
                    f"C_equi={s['c_equi_final']:.2f}",
                    flush=True,
                )
        return

    if mode != "full":
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'smoke' or 'full')")

    print("=== Running FULL G4-3 Sweep on Modal A100-40GB (N=5 Paired Seeds x 2 LLMs) ===", flush=True)
    model_results: Dict[str, Any] = {}
    dead_rock_checks: List[Dict[str, Any]] = []
    all_seed_runs: List[Dict[str, Any]] = []
    norm_match_summary: Dict[str, Any] = {}
    total_gpu_sec = 0.0
    gpu_name = ""

    for model_name in cfg["models"]:
        mres = run_model_sweep_remote.remote(model_name, cfg)
        model_results[model_name] = mres
        dead_rock_checks.append(mres["dead_rock_check"])
        all_seed_runs.extend(mres["seed_runs"])
        total_gpu_sec += float(mres["wall_clock_sec"])
        gpu_name = mres["gpu_name"]

        nms = [sr["norm_match_check"] for sr in mres["seed_runs"]]
        norm_match_summary[model_name] = {
            "max_rand_delta_rel_err": max(x["rand_delta_max_rel_err"] for x in nms),
            "max_rand_weight_rel_err": max(x["rand_weight_max_rel_err"] for x in nms),
            "max_perm_delta_rel_err": max(x["perm_delta_max_rel_err"] for x in nms),
            "max_perm_weight_rel_err": max(x["perm_weight_max_rel_err"] for x in nms),
            "mean_delta_p1_fro": sum(x["total_delta_p1_fro"] for x in nms) / len(nms),
            "all_rand_under_1e5": all(x["rand_both_under_1e5"] for x in nms),
            "all_perm_delta_under_1e5": all(x["perm_delta_under_1e5"] for x in nms),
        }

    pooled_comparisons = compute_pairwise_comparisons(all_seed_runs)

    full_payload: Dict[str, Any] = {
        "workstream": "G4-3_MODAL_LLM_MEMORY_TRAP",
        "division": "div4_neural",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": cfg,
        "runtime": {
            "gpu_name": gpu_name,
            "per_model_gpu_wall_clock_sec": {
                m: model_results[m]["wall_clock_sec"] for m in cfg["models"]
            },
            "total_gpu_wall_clock_sec": total_gpu_sec,
            "a100_40gb_usd_per_sec": A100_40GB_USD_PER_SEC,
            "total_estimated_usd": total_gpu_sec * A100_40GB_USD_PER_SEC,
        },
        "dead_rock_checks": dead_rock_checks,
        "norm_match_summary": norm_match_summary,
        "models": model_results,
        "pooled_paired_comparisons": pooled_comparisons,
    }

    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(full_payload, fh, indent=2, sort_keys=True, allow_nan=False)

    summary_md = _render_summary_markdown(full_payload)
    with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as fh:
        fh.write(summary_md)

    print(
        f"\n=== FULL G4-3 SWEEP COMPLETE: {total_gpu_sec:.2f}s GPU "
        f"(est ${total_gpu_sec * A100_40GB_USD_PER_SEC:.4f}) ===\n"
        f"  JSON: {RESULTS_JSON_PATH}\n"
        f"  MD:   {SUMMARY_MD_PATH}",
        flush=True,
    )
