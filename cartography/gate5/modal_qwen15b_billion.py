#!/usr/bin/env python3
"""
Project Cartography — Gate 5 Workstream G5-2 (Division IV: Frontier Neural & AI Substrates)
True Billion-Parameter Open-Weight LLM Memory Trap on Modal GPU (A100-80GB).

Model: Qwen/Qwen2.5-1.5B (Qwen2ForCausalLM, ~1.54B unique params, tied embed_tokens/lm_head)
Design: N = 3 Paired Seeds [101, 202, 303] (parallel A100-80GB containers, timeout=1200, retries=0)

Experimental Protocol:
  0. Mandatory Dead-Rock (ZeroHead) 0.000-bit & exact-chance sanity check:
       Untie lm_head -> zero weight & bias -> exact C_mem = C_step_cond = C_equi = 0.0000b,
       P1 16-way = 0.0625, P2 13-way = 1/13 = 0.076923, full-vocab = 0.0000.
  1. Phase 1 (P1 Static Memorization Lock-In):
       K = 256 incompressible 4-token key -> 1-token value pairs (16 balanced single-token classes),
       fine-tuned cleanly to P1_recall >= 0.98 (wd = 0.0, bf16 autocast + fp32 master weights/AdamW).
       Tied embed_tokens / lm_head handled via deduplicated unique parameter tensors.
       Exact layer-by-layer Frobenius norm matching (max_rel_err <= 1e-4) verified on BOTH
       ||Delta_l||_F and ||W_l||_F for NORM_MATCHED_DELTA_RAND, and ||Delta_l||_F for PERM_DELTA_P1.
  2. Phase 2 (D13_STATE — Dynamic Noise-Rejecting Non-Abelian D_13 State Tracking):
       Exact Gate 4 D13_STATE benchmark: 3 sequential non-abelian D_13 ops (+1, -1, +2, -2, neg)
       + 4 interleaved random-position distractors, strictly disjoint held-out test set
       (N_test = 520, exact 40/class), strict 3-step greedy autoregressive rollout (zero teacher forcing),
       two independent distractor/position views (View A & View B) for C_step_cond & C_equi.
  3. Head-to-Head 6-Arm Paired Comparison per seed (identical P2 mini-batches, lr, T_steps):
       1. PRETRAINED_BASE         (untouched pretrained W^(0))
       2. MEMORIZED_P1            (locked P1 checkpoint W^(P1), wd = 0.0)
       3. NORM_MATCHED_DELTA_RAND (W^(0) + Delta_rand: exact Gram-Schmidt sphere match on every tensor)
       4. PERM_DELTA_P1           (W^(0) + permute(Delta_P1): exact histogram & delta Frobenius norm)
       5. MEMORIZED_P1_SNP        (W^(0) + 0.5 * Delta_P1 + tiny noise Shrink-and-Perturb at step 0)
       6. NORM_MATCHED_RAND_SNP   (W^(0) + 0.5 * Delta_RAND + tiny noise -> causal interaction control)

Usage:
  Mandatory smoke & BASE-only LR calibration test on disjoint seed=999:
    /Users/rahim/Downloads/control-leverage-probe/.venv_modal/bin/modal run \
        cartography/gate5/modal_qwen15b_billion.py --mode smoke

  Full N=3 paired-seed production sweep (parallel A100-80GB containers):
    /Users/rahim/Downloads/control-leverage-probe/.venv_modal/bin/modal run \
        cartography/gate5/modal_qwen15b_billion.py --mode full --p2-lr 3e-5 --p2-steps 160
"""

from __future__ import annotations

import copy
import datetime as dt
import gc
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
# Paths & Modal Infrastructure (MANDATORY: A100-80GB, timeout=1200, retries=0)
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) >= 2 else SCRIPT_DIR
INFO_METRICS_LOCAL = REPO_ROOT / "info_metrics.py"

RESULTS_JSON_PATH = SCRIPT_DIR / "g5_qwen15b_results.json"
SUMMARY_MD_PATH = SCRIPT_DIR / "g5_qwen15b_summary.md"
SMOKE_JSON_PATH = SCRIPT_DIR / "g5_qwen15b_smoke_results.json"

# Modal A100-80GB list price (~$2.50/hr)
A100_80GB_USD_PER_HOUR = 2.50
A100_80GB_USD_PER_SEC = A100_80GB_USD_PER_HOUR / 3600.0

MODEL_ID = "Qwen/Qwen2.5-1.5B"

app = modal.App("g5-2-qwen15b-memory-trap")
hf_cache_vol = modal.Volume.from_name("g5-qwen15b-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.46.0",
        "safetensors>=0.4.0",
        "accelerate>=0.34.0",
        "numpy>=1.26.0",
        "huggingface_hub>=0.25.0",
    )
    .add_local_file(str(INFO_METRICS_LOCAL), remote_path="/root/info_metrics.py")
)

# ---------------------------------------------------------------------------
# Experimental Configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_id": MODEL_ID,
    "master_seed": 20261208,
    "smoke_seed": 999,
    "seeds": [101, 202, 303],
    # Phase 1: Static Memorization Lock-In
    "p1_num_pairs": 256,
    "p1_num_values": 16,
    "p1_key_len": 4,
    "p1_key_pool_size": 64,
    "p1_batch_size": 256,      # full-batch over all K=256 pairs (1,536 tokens/step)
    "p1_lr": 8.0e-5,
    "p1_warmup_steps": 5,
    "p1_min_steps": 45,
    "p1_max_steps": 160,
    "p1_target_recall": 0.99,
    "p1_target_loss": 0.020,
    # Phase 2: Dynamic Noise-Rejecting Non-Abelian D_13 Autoregressive State Tracking
    "p2_modulus": 13,
    "p2_num_ops": 3,
    "p2_num_distractors": 4,
    "p2_distractor_pool_size": 32,
    "p2_test_per_class": 40,   # 40 * 13 = 520 strictly held-out test tuples
    "p2_batch_size": 128,
    "p2_steps": 160,
    "p2_eval_every": 20,
    "p2_lr": 6.0e-6,
    "p2_betas": [0.9, 0.95],
    "p2_warmup_steps": 15,
    "p2_grad_clip": 1.0,
    "eval_batch_size": 130,    # evenly divides 520 (4 chunks) and cleanly chunks 256
    # Shrink-and-Perturb (identical operator on P1 and NORM_MATCHED_DELTA_RAND)
    "snp_shrink": 0.5,
    "snp_noise_scale": 0.02,
    # Frobenius matching strict tolerance
    "fro_max_rel_err_tol": 1.0e-4,
}

ARM_NAMES: Tuple[str, ...] = (
    "PRETRAINED_BASE",
    "MEMORIZED_P1",
    "NORM_MATCHED_DELTA_RAND",
    "PERM_DELTA_P1",
    "MEMORIZED_P1_SNP",
    "NORM_MATCHED_RAND_SNP",
)

# Curated pool of common short English words (filtered strictly for exact 1-token encoding)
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
    " plasma", " plates", " player", " plenty", " pocket", " podium", " poetry", " poison",
    " police", " policy", " polish", " pollen", " poncho", " poodle", " poplar", " portal",
    " porter", " poster", " potato", " potion", " powder", " prayer", " prefix", " prince",
    " prison", " profit", " prompt", " proper", " proton", " public", " puddle", " pulley",
    " pulpit", " pumpkin", " puppet", " purple", " puzzle", " python", " quartz", " quiver",
    " rabbit", " racket", " radar", " radius", " raffle", " raisin", " ramble", " ransom",
    " raptor", " rather", " rating", " ration", " rattle", " raven",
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
    mean_a = sum(float(x) for x in a) / n
    mean_b = sum(float(y) for y in b) / n
    sd_diff = math.sqrt(sum((d - obs_mean) ** 2 for d in diffs) / max(1, n - 1)) if n > 1 else 0.0
    if sd_diff > 1e-12:
        cohen_dz = obs_mean / sd_diff
    elif abs(obs_mean) > 1e-12:
        cohen_dz = 99.0 if obs_mean > 0 else -99.0
    else:
        cohen_dz = 0.0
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
        "all_negative": all(d < -eps for d in diffs),
        "all_positive": all(d > eps for d in diffs),
    }


def compute_curve_summary(
    history: List[Dict[str, Any]],
    t_steps: int,
    threshold: float = 0.80,
) -> Dict[str, Any]:
    """Compute early-50% AUC, full AUC, steps-to-0.80 (censored at T_steps), and P1 retention."""
    pts = sorted(history, key=lambda r: r["step"])
    steps = [int(p["step"]) for p in pts]
    accs = [float(p["p2_test_acc"]) for p in pts]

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
                frac = (max_x - x0) / float(x1 - x0)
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
        if float(p["p2_test_acc"]) >= threshold:
            hit_80 = True
            steps_to_80 = float(p["step"])
            p1_recall_at_p2_80 = float(p["p1_recall"])
            break

    best_pt = max(pts, key=lambda r: float(r["p2_test_acc"]))
    first_pt = pts[0]
    last_pt = pts[-1]

    return {
        "early_auc_50pct": early_auc,
        "full_auc": full_auc,
        "hit_80": hit_80,
        "steps_to_80": steps_to_80,
        "final_p2_acc": float(last_pt["p2_test_acc"]),
        "final_P2": float(last_pt["p2_test_acc"]),
        "final_p2_acc_clean": float(last_pt["p2_test_acc_alt"]),
        "final_p2_acc_13way": float(last_pt["p2_test_acc_13way"]),
        "best_p2_acc": float(best_pt["p2_test_acc"]),
        "p2_acc_step0": float(first_pt["p2_test_acc"]),
        "p2_acc_13way_step0": float(first_pt["p2_test_acc_13way"]),
        "p1_recall_init": float(first_pt["p1_recall"]),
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
    Compute exact 2^N sign-flip paired permutation tests across all required Gate 5 contrasts.
    """
    def _vals(arm: str, metric: str) -> List[float]:
        return [float(sr["arms"][arm]["summary"][metric]) for sr in seed_runs]

    out: Dict[str, Any] = {}

    primary_pairs = [
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "MEMORIZED_P1", "PRETRAINED_BASE"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "MEMORIZED_P1", "NORM_MATCHED_DELTA_RAND"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "MEMORIZED_P1", "PERM_DELTA_P1"),
        ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "MEMORIZED_P1_SNP", "MEMORIZED_P1"),
        ("NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND", "NORM_MATCHED_RAND_SNP", "NORM_MATCHED_DELTA_RAND"),
        ("MEMORIZED_P1_SNP_vs_PRETRAINED_BASE", "MEMORIZED_P1_SNP", "PRETRAINED_BASE"),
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

    # Selective SNP Interaction: (P1_SNP - P1) - (RAND_SNP - RAND)
    out["SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND"] = {}
    for m in (
        "early_auc_50pct",
        "full_auc",
        "steps_to_80",
        "final_p2_acc",
        "c_step_cond_final",
        "c_equi_final",
    ):
        gain_p1 = [
            a - b
            for a, b in zip(_vals("MEMORIZED_P1_SNP", m), _vals("MEMORIZED_P1", m))
        ]
        gain_rand = [
            a - b
            for a, b in zip(_vals("NORM_MATCHED_RAND_SNP", m), _vals("NORM_MATCHED_DELTA_RAND", m))
        ]
        out["SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND"][m] = exact_paired_permutation(gain_p1, gain_rand)

    return out


# ---------------------------------------------------------------------------
# GPU-Side Implementation (Executed Inside Modal A100-80GB Container)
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
    Deterministically select strictly verified single-token IDs from Qwen2.5 tokenizer.
    All prompts are assembled directly from verified token IDs so BPE never merges or splits.

    Note on Qwen2 BPE: digits are split individually (" 10" is multi-token), so if
    [" 0", ..., " 12"] are not all single-token, we cleanly fall back to the exact 13
    English number words [" zero", " one", ..., " twelve"] (or single letters if needed),
    preserving exact 1-token-per-state D_13 semantics and exact 13 balanced classes.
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
            raise ValueError(
                f"Expected single token for {text!r}, got {tokenizer.encode(text, add_special_tokens=False)}"
            )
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
    if tokenizer.pad_token_id is not None:
        used.add(int(tokenizer.pad_token_id))

    modulus = cfg["p2_modulus"]

    # Choose verified 1-token representation for the 13 D_13 states
    state_candidates = [
        ("numeric_space_digits", [f" {i}" for i in range(modulus)]),
        (
            "english_number_words",
            [
                " zero", " one", " two", " three", " four", " five", " six",
                " seven", " eight", " nine", " ten", " eleven", " twelve",
            ][:modulus],
        ),
        ("uppercase_letters", [f" {chr(ord('A') + i)}" for i in range(modulus)]),
    ]
    chosen_scheme = ""
    chosen_state_words: List[str] = []
    for scheme_name, words in state_candidates:
        ids = [_single_id(w) for w in words]
        if all(tid is not None and tid not in used for tid in ids) and len(set(ids)) == modulus:
            chosen_scheme = scheme_name
            chosen_state_words = words
            break
    if not chosen_state_words:
        raise RuntimeError("Could not find a verified 1-token scheme for 13 D_13 state tokens!")
    p2_state_tokens = [_claim(w) for w in chosen_state_words]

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
        for tid in range(100, min(50000, int(tokenizer.vocab_size))):
            if tid in used:
                continue
            s = tokenizer.decode([tid])
            if s.startswith(" ") and s[1:].isalpha() and s[1:].isascii() and 3 <= len(s[1:]) <= 7:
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
        "state_token_scheme": chosen_scheme,
        "p2_state_words": chosen_state_words,
        "p2_op_words": op_words,
        "p1_value_words": extra_words[:n_val],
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
    P2 training mini-batches shared identically across all 6 arms.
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

    train_sig_set = {(s0, ops) for s0, ops, _ in p2_train_tuples}
    test_sig_set = {(s0, ops) for s0, ops, _ in p2_test_tuples}
    assert len(train_sig_set & test_sig_set) == 0, "Train/test signal tuple leakage!"
    assert len(p2_test_tuples) == mod * test_per_class

    # Build TWO independent random distractor+position views for every held-out test tuple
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

    # Pre-bake EXACT P2 training batches for T_steps so all 6 arms see identical batches!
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
    """
    Return strictly deduplicated (name, Parameter) list preserving tied weights
    (embed_tokens / lm_head) safely without double-counting.
    """
    seen_ids: set = set()
    seen_ptrs: set = set()
    out: List[Tuple[str, Any]] = []
    for name, p in model.named_parameters():
        pid = id(p)
        ptr = int(p.data_ptr())
        if pid not in seen_ids and ptr not in seen_ptrs:
            seen_ids.add(pid)
            seen_ptrs.add(ptr)
            out.append((name, p))
    return out


def _check_tied_embeddings(model: Any) -> Dict[str, Any]:
    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings()
    is_tied = (
        in_emb is not None
        and out_emb is not None
        and in_emb.weight.data_ptr() == out_emb.weight.data_ptr()
    )
    uniq = _get_unique_named_params(model)
    n_unique_params = sum(int(p.numel()) for _, p in uniq)
    return {
        "tied_embeddings": bool(is_tied),
        "n_unique_tensors": len(uniq),
        "n_unique_params": n_unique_params,
        "embed_shape": list(in_emb.weight.shape) if in_emb is not None else None,
        "lm_head_shape": list(out_emb.weight.shape) if out_emb is not None else None,
    }


def _snapshot_params_cpu(model: Any) -> Dict[str, Any]:
    return {name: p.detach().cpu().clone() for name, p in _get_unique_named_params(model)}


def _load_params_from_snapshot(model: Any, snap: Dict[str, Any]) -> None:
    import torch

    with torch.no_grad():
        for name, p in _get_unique_named_params(model):
            p.copy_(snap[name].to(device=p.device, dtype=p.dtype, non_blocking=False))


def _compute_delta_norm_fro(model: Any, w0_cpu: Dict[str, Any]) -> float:
    """Compute exact global ||W - W^(0)||_F without holding a duplicate 6.2GB W^(0) copy on GPU."""
    import torch

    sq = 0.0
    with torch.no_grad():
        for name, p in _get_unique_named_params(model):
            if name in w0_cpu:
                w0_t = w0_cpu[name].to(device=p.device, dtype=torch.float32, non_blocking=True)
                diff = p.detach().float() - w0_t
                sq += float(torch.sum(diff * diff).item())
                del w0_t, diff
    return math.sqrt(max(0.0, sq))


def _forward_last_k_logits(model: Any, input_ids: Any, k: int) -> Any:
    """
    Compute logits strictly for the last k token positions via backbone + lm_head.
    Mathematically identical to model(input_ids=input_ids, use_cache=False).logits[:, -k:, :],
    while avoiding materializing [B, L, 151936] unused prefix logits on 151k-vocab Qwen2.5.
    """
    base_out = model.model(input_ids=input_ids, use_cache=False)
    h = base_out.last_hidden_state[:, -k:, :]
    return model.lm_head(h).float()


def _verify_fast_logits_equivalence(model: Any, sample_x: Any, device: Any) -> Dict[str, Any]:
    """Verify exact fp32 equivalence and bf16 1-ULP equivalence between sliced lm_head and full forward."""
    import torch

    model.eval()
    xb = sample_x[:4].to(device)
    with torch.no_grad():
        full_fp32 = model(input_ids=xb, use_cache=False).logits[:, -3:, :].float()
        fast_fp32 = _forward_last_k_logits(model, xb, k=3)
        max_diff_fp32 = float(torch.max(torch.abs(full_fp32 - fast_fp32)).item())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            full_bf16 = model(input_ids=xb, use_cache=False).logits[:, -3:, :].float()
            fast_bf16 = _forward_last_k_logits(model, xb, k=3)
        max_diff_bf16 = float(torch.max(torch.abs(full_bf16 - fast_bf16)).item())
        argmax_agree = float((torch.argmax(full_bf16, dim=-1) == torch.argmax(fast_bf16, dim=-1)).float().mean().item())

    assert max_diff_fp32 <= 1e-4, f"FP32 fast logits mismatch: max_diff_fp32={max_diff_fp32}"
    assert max_diff_bf16 <= 0.25 and argmax_agree == 1.0, (
        f"BF16 fast logits mismatch: max_diff_bf16={max_diff_bf16}, argmax_agree={argmax_agree}"
    )
    return {
        "max_diff_fp32": max_diff_fp32,
        "max_diff_bf16": max_diff_bf16,
        "bf16_argmax_agree": argmax_agree,
    }


def _build_norm_matched_rand_snapshot(
    w0_cpu: Dict[str, Any],
    w_p1_cpu: Dict[str, Any],
    seed: int,
    device: Any,
    tol: float = 1.0e-4,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Construct NORM_MATCHED_DELTA_RAND on A100 GPU in FP64 (tensor-by-tensor to minimize VRAM):
    Exact Gram-Schmidt orthogonal projection onto the sphere intersection so BOTH
      ||Delta_rand_l||_F == ||Delta_l||_F  AND  ||W0_l + Delta_rand_l||_F == ||W_P1_l||_F
    to <= tol (target < 1e-6) for EVERY unique parameter tensor l.
    """
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 99991 + 31337)

    w_rand_cpu: Dict[str, Any] = {}
    rand_delta_max_rel_err = 0.0
    rand_delta_worst_tensor = ""
    rand_weight_max_rel_err = 0.0
    rand_weight_worst_tensor = ""
    total_w0_sq = 0.0
    total_delta_sq = 0.0
    n_tensors_checked = 0
    n_params_checked = 0
    layer_errors: List[Dict[str, Any]] = []

    with torch.no_grad():
        for name in w0_cpu.keys():
            orig_dtype = w0_cpu[name].dtype
            t0 = w0_cpu[name].to(device=device, dtype=torch.float64)
            tp1 = w_p1_cpu[name].to(device=device, dtype=torch.float64)
            delta = tp1 - t0
            d_norm = float(torch.linalg.norm(delta).item())
            w0_norm = float(torch.linalg.norm(t0).item())
            wp1_norm = float(torch.linalg.norm(tp1).item())
            total_w0_sq += w0_norm * w0_norm
            total_delta_sq += d_norm * d_norm
            n_tensors_checked += 1
            n_params_checked += int(delta.numel())

            if d_norm < 1e-12 or delta.numel() <= 1:
                w_rand_cpu[name] = w_p1_cpu[name].clone()
                del t0, tp1, delta
                continue

            g = torch.randn(delta.shape, generator=gen, device=device, dtype=torch.float64)
            if w0_norm > 1e-12:
                w0_sq = w0_norm * w0_norm
                alpha = float(torch.sum(delta * t0).item()) / w0_sq
                delta_perp = delta - alpha * t0
                d_perp_norm = float(torch.linalg.norm(delta_perp).item())

                g_alpha = float(torch.sum(g * t0).item()) / w0_sq
                g_perp = g - g_alpha * t0
                g_perp_norm = float(torch.linalg.norm(g_perp).item())
                if g_perp_norm < 1e-12:
                    g = torch.randn(delta.shape, generator=gen, device=device, dtype=torch.float64)
                    g_alpha = float(torch.sum(g * t0).item()) / w0_sq
                    g_perp = g - g_alpha * t0
                    g_perp_norm = float(torch.linalg.norm(g_perp).item())

                base_perp = g_perp * (d_perp_norm / g_perp_norm)
                del delta_perp, g, g_perp
                a_par = alpha
                s_perp = 1.0
                target_dot = alpha * w0_sq

                best_err = float("inf")
                best_t_rand = None
                t_rand = (t0 + a_par * t0 + s_perp * base_perp).to(orig_dtype)
                for _ in range(8):
                    dr_f = t_rand.to(torch.float64) - t0
                    dr_norm = float(torch.linalg.norm(dr_f).item())
                    tr_norm = float(torch.linalg.norm(t_rand.to(torch.float64)).item())
                    err_d = abs(dr_norm - d_norm) / max(d_norm, 1e-12)
                    err_w = abs(tr_norm - wp1_norm) / max(wp1_norm, 1e-12)
                    cur_max = max(err_d, err_w)
                    if cur_max < best_err:
                        best_err = cur_max
                        best_t_rand = t_rand.clone()
                    if err_d < 1e-6 and err_w < 1e-6:
                        break
                    cur_dot = float(torch.sum(dr_f * t0).item())
                    a_par += (target_dot - cur_dot) / w0_sq
                    dr_perp = dr_f - (cur_dot / w0_sq) * t0
                    dr_perp_norm = float(torch.linalg.norm(dr_perp).item())
                    if dr_perp_norm > 1e-12 and d_perp_norm > 1e-12:
                        s_perp *= (d_perp_norm / dr_perp_norm)
                    del dr_f, dr_perp
                    t_rand = (t0 + a_par * t0 + s_perp * base_perp).to(orig_dtype)
                t_rand = best_t_rand if best_t_rand is not None else t_rand
                del base_perp
            else:
                g_norm = float(torch.linalg.norm(g).item())
                base_rand = g * (d_norm / max(g_norm, 1e-12))
                del g
                s_scale = 1.0
                best_err = float("inf")
                best_t_rand = None
                t_rand = (t0 + s_scale * base_rand).to(orig_dtype)
                for _ in range(8):
                    dr_f = t_rand.to(torch.float64) - t0
                    dr_norm = float(torch.linalg.norm(dr_f).item())
                    err_d = abs(dr_norm - d_norm) / max(d_norm, 1e-12)
                    if err_d < best_err:
                        best_err = err_d
                        best_t_rand = t_rand.clone()
                    if err_d < 1e-6:
                        break
                    if dr_norm > 1e-12:
                        s_scale *= (d_norm / dr_norm)
                    del dr_f
                    t_rand = (t0 + s_scale * base_rand).to(orig_dtype)
                t_rand = best_t_rand if best_t_rand is not None else t_rand
                del base_rand

            dr_f = t_rand.to(torch.float64) - t0
            dr_norm = float(torch.linalg.norm(dr_f).item())
            tr_norm = float(torch.linalg.norm(t_rand.to(torch.float64)).item())
            err_d = abs(dr_norm - d_norm) / max(d_norm, 1e-12)
            err_w = abs(tr_norm - wp1_norm) / max(wp1_norm, 1e-12)

            if err_d > rand_delta_max_rel_err:
                rand_delta_max_rel_err = err_d
                rand_delta_worst_tensor = name
            if err_w > rand_weight_max_rel_err:
                rand_weight_max_rel_err = err_w
                rand_weight_worst_tensor = name

            layer_errors.append(
                {
                    "tensor": name,
                    "numel": int(delta.numel()),
                    "d_norm": d_norm,
                    "rand_delta_rel_err": err_d,
                    "rand_weight_rel_err": err_w,
                }
            )
            w_rand_cpu[name] = t_rand.cpu()
            del t0, tp1, delta, t_rand, dr_f

    torch.cuda.empty_cache()
    total_w0_fro = math.sqrt(max(0.0, total_w0_sq))
    total_delta_fro = math.sqrt(max(0.0, total_delta_sq))
    top5_delta = sorted(layer_errors, key=lambda r: r["rand_delta_rel_err"], reverse=True)[:5]

    report = {
        "n_unique_tensors_checked": n_tensors_checked,
        "n_unique_params_checked": n_params_checked,
        "total_w0_fro": total_w0_fro,
        "total_delta_p1_fro": total_delta_fro,
        "relative_delta_p1_fro": total_delta_fro / max(total_w0_fro, 1e-12),
        "rand_delta_max_rel_err": rand_delta_max_rel_err,
        "rand_delta_worst_tensor": rand_delta_worst_tensor,
        "rand_weight_max_rel_err": rand_weight_max_rel_err,
        "rand_weight_worst_tensor": rand_weight_worst_tensor,
        "rand_both_under_tol": (rand_delta_max_rel_err <= tol and rand_weight_max_rel_err <= tol),
        "rand_top5_worst_tensors": top5_delta,
    }
    assert report["rand_both_under_tol"], f"NORM_MATCHED_DELTA_RAND exceeded tol={tol}: {report}"
    return w_rand_cpu, report


def _build_perm_snapshot(
    w0_cpu: Dict[str, Any],
    w_p1_cpu: Dict[str, Any],
    seed: int,
    device: Any,
    tol: float = 1.0e-4,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Construct PERM_DELTA_P1 on A100 GPU tensor-by-tensor:
      W_perm_l = W0_l + permute(Delta_P1_l)
    Preserves exact element histogram and exact ||Delta_perm_l||_F == ||Delta_P1_l||_F <= tol.
    """
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 88883 + 42424)

    w_perm_cpu: Dict[str, Any] = {}
    perm_delta_max_rel_err = 0.0
    perm_f32_delta_max_rel_err = 0.0
    perm_f32_worst_tensor = ""
    perm_weight_max_rel_err = 0.0

    with torch.no_grad():
        for name in w0_cpu.keys():
            orig_dtype = w0_cpu[name].dtype
            t0 = w0_cpu[name].to(device=device, dtype=torch.float64)
            tp1 = w_p1_cpu[name].to(device=device, dtype=torch.float64)
            delta = tp1 - t0
            d_norm = float(torch.linalg.norm(delta).item())
            wp1_norm = float(torch.linalg.norm(tp1).item())

            if d_norm < 1e-12 or delta.numel() <= 1:
                w_perm_cpu[name] = w_p1_cpu[name].clone()
                del t0, tp1, delta
                continue

            perm_idx = torch.randperm(delta.numel(), generator=gen, device=device)
            delta_perm = delta.reshape(-1)[perm_idx].reshape(delta.shape)
            t_perm = (t0 + delta_perm).to(orig_dtype)

            dp_exact_norm = float(torch.linalg.norm(delta_perm).item())
            dp_f = t_perm.to(torch.float64) - t0
            dp_norm = float(torch.linalg.norm(dp_f).item())
            tp_norm = float(torch.linalg.norm(t_perm.to(torch.float64)).item())

            err_exact = abs(dp_exact_norm - d_norm) / max(d_norm, 1e-12)
            err_f32 = abs(dp_norm - d_norm) / max(d_norm, 1e-12)
            err_w = abs(tp_norm - wp1_norm) / max(wp1_norm, 1e-12)

            perm_delta_max_rel_err = max(perm_delta_max_rel_err, err_exact)
            if err_f32 > perm_f32_delta_max_rel_err:
                perm_f32_delta_max_rel_err = err_f32
                perm_f32_worst_tensor = name
            perm_weight_max_rel_err = max(perm_weight_max_rel_err, err_w)

            w_perm_cpu[name] = t_perm.cpu()
            del t0, tp1, delta, perm_idx, delta_perm, t_perm, dp_f

    torch.cuda.empty_cache()
    report = {
        "perm_delta_max_rel_err": perm_delta_max_rel_err,
        "perm_f32_delta_max_rel_err": perm_f32_delta_max_rel_err,
        "perm_f32_worst_tensor": perm_f32_worst_tensor,
        "perm_weight_max_rel_err": perm_weight_max_rel_err,
        "perm_delta_under_tol": (perm_delta_max_rel_err <= tol),
        "perm_f32_under_1e3": (perm_f32_delta_max_rel_err <= 1e-3),
    }
    assert report["perm_delta_under_tol"] and report["perm_f32_under_1e3"], (
        f"PERM_DELTA_P1 exceeded tol={tol}: {report}"
    )
    return w_perm_cpu, report


def _build_snp_snapshot(
    w0_cpu: Dict[str, Any],
    w_src_cpu: Dict[str, Any],
    shrink: float,
    noise_scale: float,
    rng_seed: int,
    device: Any,
) -> Dict[str, Any]:
    """
    Symmetric Shrink-and-Perturb operator on A100 GPU (tensor-by-tensor):
      Delta_W <- shrink * Delta_W + noise_scale * rms(Delta_W) * N(0, I)
    Applied identically to MEMORIZED_P1 -> MEMORIZED_P1_SNP and
    NORM_MATCHED_DELTA_RAND -> NORM_MATCHED_RAND_SNP.
    """
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(rng_seed)
    w_snp_cpu: Dict[str, Any] = {}

    with torch.no_grad():
        for name in w0_cpu.keys():
            orig_dtype = w0_cpu[name].dtype
            t0 = w0_cpu[name].to(device=device, dtype=torch.float64)
            delta = w_src_cpu[name].to(device=device, dtype=torch.float64) - t0
            d_norm = float(torch.linalg.norm(delta).item())
            if d_norm < 1e-12:
                w_snp_cpu[name] = w_src_cpu[name].clone()
                del t0, delta
                continue
            rms = d_norm / math.sqrt(float(delta.numel()))
            noise = torch.randn(delta.shape, generator=gen, device=device, dtype=torch.float64) * (noise_scale * rms)
            w_snp_cpu[name] = (t0 + shrink * delta + noise).to(orig_dtype).cpu()
            del t0, delta, noise

    torch.cuda.empty_cache()
    return w_snp_cpu


def _evaluate_model(
    model: Any,
    data: Dict[str, Any],
    pools: Dict[str, Any],
    device: Any,
    eval_batch_size: int = 130,
    use_bf16: bool = True,
    mi_seed: int = 12345,
) -> Dict[str, Any]:
    """
    Evaluate model on:
      - P1 all K=256 memorized key-value pairs -> full-vocab verbatim recall, 16-way recall, C_mem (bits)
      - P2 all N_test=520 held-out test tuples under View A (primary) & View B (independent distractors)
        via STRICT 3-step greedy autoregressive rollout (ZERO teacher forcing!) ->
        full-vocab top-1 acc, 13-way restricted acc, test CE loss, C_step_cond (bits), C_equi (bits).
    """
    import torch
    import torch.nn.functional as F
    from info_metrics import debiased_mutual_information

    model.eval()
    p1_val_ids = torch.tensor(pools["p1_value_tokens"], dtype=torch.long)
    p2_state_ids = torch.tensor(pools["p2_state_tokens"], dtype=torch.long)

    def _run_p1_eval(x_cpu: Any, y_tok_cpu: Any) -> Tuple[Any, float]:
        logits_chunks = []
        total_loss = 0.0
        n_total = int(x_cpu.shape[0])
        with torch.no_grad():
            for i in range(0, n_total, eval_batch_size):
                xb = x_cpu[i : i + eval_batch_size].to(device, non_blocking=True)
                yb = y_tok_cpu[i : i + eval_batch_size].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    last_logits = _forward_last_k_logits(model, xb, k=1)[:, 0, :]
                loss = F.cross_entropy(last_logits, yb, reduction="sum")
                total_loss += float(loss.item())
                logits_chunks.append(last_logits.cpu())
        return torch.cat(logits_chunks, dim=0), total_loss / float(n_total)

    p1_logits, p1_loss = _run_p1_eval(data["p1_x"], data["p1_y_tok"])
    p1_pred_full = torch.argmax(p1_logits, dim=-1)
    p1_recall = float((p1_pred_full == data["p1_y_tok"]).float().mean().item())
    p1_pred_16 = torch.argmax(p1_logits[:, p1_val_ids], dim=-1).tolist()
    p1_recall_16 = sum(int(a == b) for a, b in zip(p1_pred_16, data["p1_y_cls"])) / float(len(data["p1_y_cls"]))
    c_mem_bits = debiased_mutual_information(data["p1_y_cls"], p1_pred_full.tolist(), n_perm=30, seed=mi_seed)

    # --- P2 Evaluation: STRICT 3-step greedy autoregressive rollout ---
    n_rollout = int(data["p2_test_trace_tok"].shape[1])

    def _run_p2_autoregressive_eval(
        x_prompt_cpu: Any, trace_tok_cpu: Any, compute_tf_loss: bool = True
    ) -> Tuple[Any, Any, float]:
        final_logits_chunks = []
        final_pred_chunks = []
        total_loss = 0.0
        n_total = int(x_prompt_cpu.shape[0])
        with torch.no_grad():
            for i in range(0, n_total, eval_batch_size):
                xb = x_prompt_cpu[i : i + eval_batch_size].to(device, non_blocking=True)
                tb = trace_tok_cpu[i : i + eval_batch_size].to(device, non_blocking=True)

                if compute_tf_loss:
                    tf_in = torch.cat([xb, tb[:, :-1]], dim=1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        tf_logits = _forward_last_k_logits(model, tf_in, k=n_rollout)
                    loss = F.cross_entropy(tf_logits.reshape(-1, tf_logits.size(-1)), tb.reshape(-1), reduction="sum")
                    total_loss += float(loss.item()) / float(n_rollout)

                # STRICT greedy autoregressive rollout (zero teacher forcing!)
                cur = xb
                last_step_logits = None
                for _ in range(n_rollout):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        step_logits = _forward_last_k_logits(model, cur, k=1)[:, 0, :]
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
        data["p2_test_x_a"], data["p2_test_trace_tok"], compute_tf_loss=True
    )
    _, p2_pred_b_full, _ = _run_p2_autoregressive_eval(
        data["p2_test_x_b"], data["p2_test_trace_tok"], compute_tf_loss=False
    )

    p2_acc_a = float((p2_pred_a_full == data["p2_test_y_tok"]).float().mean().item())
    p2_acc_b = float((p2_pred_b_full == data["p2_test_y_tok"]).float().mean().item())

    p2_pred_a_13 = torch.argmax(p2_logits_a[:, p2_state_ids], dim=-1).tolist()
    p2_acc_13 = sum(int(a == b) for a, b in zip(p2_pred_a_13, data["p2_test_y_cls"])) / float(len(data["p2_test_y_cls"]))

    pred_a_list = p2_pred_a_full.tolist()
    pred_b_list = p2_pred_b_full.tolist()
    y_true_p2 = data["p2_test_y_cls"]

    c_step_cond_bits = debiased_mutual_information(y_true_p2, pred_a_list, n_perm=30, seed=mi_seed + 1)

    consistent_preds = [pa if pa == pb else -1 for pa, pb in zip(pred_a_list, pred_b_list)]
    c_equi_bits = debiased_mutual_information(y_true_p2, consistent_preds, n_perm=30, seed=mi_seed + 2)
    p2_agreement = sum(int(pa == pb) for pa, pb in zip(pred_a_list, pred_b_list)) / float(len(pred_a_list))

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
    model: Any,
    data: Dict[str, Any],
    pools: Dict[str, Any],
    device: Any,
    eval_batch_size: int = 130,
) -> Dict[str, Any]:
    """
    Mandatory Dead-Rock (ZeroHead) 0.000-bit & exact-chance sanity check WITHOUT deepcopying 1.54B weights:
    Temporarily swap lm_head.weight (and bias if present) with a fresh zero nn.Parameter (leaving tied
    embed_tokens untouched), evaluate, then restore exact original Parameter object & verify re-tying.
    """
    import torch
    import torch.nn as nn

    head = model.get_output_embeddings()
    in_emb = model.get_input_embeddings()
    assert head is not None, f"Could not locate output head on {model_name}"
    was_tied = (in_emb is not None and head.weight.data_ptr() == in_emb.weight.data_ptr())

    orig_weight = head.weight
    orig_bias = getattr(head, "bias", None)

    try:
        head.weight = nn.Parameter(torch.zeros_like(orig_weight), requires_grad=False)
        if orig_bias is not None:
            head.bias = nn.Parameter(torch.zeros_like(orig_bias), requires_grad=False)
        res = _evaluate_model(
            model, data, pools, device, eval_batch_size=eval_batch_size, use_bf16=True, mi_seed=999
        )
    finally:
        head.weight = orig_weight
        if orig_bias is not None:
            head.bias = orig_bias
        if was_tied:
            assert head.weight.data_ptr() == in_emb.weight.data_ptr(), "Failed to restore tied lm_head!"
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
        "label": f"G5_2_{model_name.replace('/', '_')}_DeadRock_ZeroHead",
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
    Fine-tune Qwen2.5-1.5B on K=256 static incompressible key-value pairs (AdamW, wd=0.0,
    bf16 compute + fp32 master weights/AdamW states) until P1_recall >= target_recall AND
    P1_loss <= target_loss (at least p1_min_steps).
    """
    import torch
    import torch.nn.functional as F

    model.train()
    trainable = [p for _, p in _get_unique_named_params(model) if p.requires_grad]
    betas = tuple(cfg.get("p2_betas", [0.9, 0.95]))
    base_lr = float(cfg["p1_lr"])
    warmup = int(cfg.get("p1_warmup_steps", 0))
    opt = torch.optim.AdamW(trainable, lr=base_lr, betas=betas, weight_decay=0.0)

    rng = random.Random(seed * 313 + 7)
    n_pairs = int(data["p1_x"].shape[0])
    bsz = int(cfg["p1_batch_size"])
    indices = list(range(n_pairs))

    p1_x_gpu = data["p1_x"].to(device)
    p1_y_gpu = data["p1_y_tok"].to(device)

    steps_run = 0
    for step in range(1, int(cfg["p1_max_steps"]) + 1):
        steps_run = step
        cur_lr = base_lr * (float(step) / float(warmup)) if (warmup > 0 and step <= warmup) else base_lr
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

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
            logits = _forward_last_k_logits(model, xb, k=1)[:, 0, :]
            loss = F.cross_entropy(logits, yb)
        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"NaN/Inf in Phase 1 training at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, float(cfg["p2_grad_clip"]))
        opt.step()

        if step >= int(cfg["p1_min_steps"]) and (step % 5 == 0 or step == int(cfg["p1_max_steps"])):
            model.eval()
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    p1_out = _forward_last_k_logits(model, p1_x_gpu, k=1)[:, 0, :]
                p1_l = float(F.cross_entropy(p1_out, p1_y_gpu).item())
                p1_r = float((torch.argmax(p1_out, dim=-1) == p1_y_gpu).float().mean().item())
            model.train()
            if p1_r >= float(cfg["p1_target_recall"]) and p1_l <= float(cfg["p1_target_loss"]):
                break

    del opt
    torch.cuda.empty_cache()

    final_eval = _evaluate_model(
        model,
        data,
        pools,
        device,
        eval_batch_size=int(cfg["eval_batch_size"]),
        use_bf16=True,
        mi_seed=seed * 100 + steps_run,
    )

    return {
        "p1_steps_run": steps_run,
        "p1_final_recall": final_eval["p1_recall"],
        "p1_final_recall_16way": final_eval["p1_recall_16way"],
        "p1_final_loss": final_eval["p1_loss"],
        "p1_final_c_mem_bits": final_eval["c_mem_bits"],
        "p1_init_p2_acc": final_eval["p2_test_acc"],
        "p1_init_p2_acc_13way": final_eval["p2_test_acc_13way"],
    }


def _run_phase2_arm(
    arm_name: str,
    model: Any,
    w0_cpu: Dict[str, Any],
    data: Dict[str, Any],
    pools: Dict[str, Any],
    cfg: Dict[str, Any],
    seed: int,
    device: Any,
    lr_override: Optional[float] = None,
    steps_override: Optional[int] = None,
    eval_every_override: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Fine-tune a single Phase 2 arm on the EXACT shared P2 training batches and evaluate every eval_every steps.
    """
    import torch
    import torch.nn.functional as F

    t_steps = int(steps_override) if steps_override is not None else int(cfg["p2_steps"])
    eval_every = int(eval_every_override) if eval_every_override is not None else int(cfg["p2_eval_every"])
    lr = float(lr_override) if lr_override is not None else float(cfg["p2_lr"])
    eval_bsz = int(cfg["eval_batch_size"])

    trainable = [p for _, p in _get_unique_named_params(model) if p.requires_grad]
    betas = tuple(cfg.get("p2_betas", [0.9, 0.95]))
    opt = torch.optim.AdamW(trainable, lr=lr, betas=betas, weight_decay=0.0)

    history: List[Dict[str, Any]] = []

    # Step 0 evaluation
    ev0 = _evaluate_model(model, data, pools, device, eval_batch_size=eval_bsz, use_bf16=True, mi_seed=seed * 1000)
    ev0["step"] = 0
    ev0["train_loss"] = None
    ev0["delta_w_fro"] = _compute_delta_norm_fro(model, w0_cpu)
    history.append(ev0)

    t0 = time.perf_counter()
    model.train()
    last_train_loss = 0.0
    warmup_steps = int(cfg.get("p2_warmup_steps", 0))
    n_trace = int(cfg["p2_num_ops"])

    for step in range(1, t_steps + 1):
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
            logits = _forward_last_k_logits(model, xb, k=n_trace)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))

        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"NaN/Inf in Phase 2 arm={arm_name} seed={seed} step={step}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, float(cfg["p2_grad_clip"]))
        opt.step()

        last_train_loss = float(loss.item())

        if step % eval_every == 0 or step == t_steps:
            ev = _evaluate_model(
                model, data, pools, device, eval_batch_size=eval_bsz, use_bf16=True, mi_seed=seed * 1000 + step
            )
            ev["step"] = step
            ev["train_loss"] = last_train_loss
            ev["delta_w_fro"] = _compute_delta_norm_fro(model, w0_cpu)
            history.append(ev)
            model.train()

    elapsed_s = time.perf_counter() - t0
    del opt
    torch.cuda.empty_cache()

    summary = compute_curve_summary(history, t_steps=t_steps, threshold=0.80)
    return {
        "arm": arm_name,
        "lr": lr,
        "t_steps": t_steps,
        "elapsed_sec": elapsed_s,
        "history": history,
        "summary": summary,
    }


def _load_qwen_model_and_tokenizer(model_id: str, device: Any) -> Tuple[Any, Any, Dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, cache_dir="/hf_cache")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        cache_dir="/hf_cache",
    ).to(device)
    model.config.use_cache = False
    tie_info = _check_tied_embeddings(model)
    return model, tok, tie_info


# ---------------------------------------------------------------------------
# Modal Remote GPU Functions (MANDATORY: A100-80GB, timeout=1200, retries=0)
# ---------------------------------------------------------------------------


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=1200,
    retries=0,
    memory=32768,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_smoke_test_remote(
    cfg: Dict[str, Any],
    smoke_lrs: Sequence[float] = (3.0e-5, 5.0e-5),
    base_only: bool = False,
) -> Dict[str, Any]:
    """
    Mandatory low-cost smoke & BASE-only LR calibration test on disjoint seed=999:
      1. Download & cache Qwen/Qwen2.5-1.5B into Modal volume.
      2. Verify tokenizer single-token pools, tied embeddings, and fast lm_head forward equivalence.
      3. Run mandatory Dead-Rock (ZeroHead) 0.0000-bit & exact-chance check.
      4. Run Phase 1 memorization lock-in (seed=999) and verify P1_recall >= 0.98.
      5. Verify exact Frobenius norm matching <= 1e-4 on BOTH RAND and PERM.
      6. Calibrate Phase 2 LR strictly on PRETRAINED_BASE (disjoint seed=999, full T_steps)
         to verify clean convergence (>= 0.85 in middle third of T_steps).
      7. Run 5-step zero-NaN stability check on all 5 remaining arms (no tuning on treatment curves).
    """
    _gpu_setup_environment()
    import torch

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats(device)
    model_id = cfg["model_id"]
    smoke_seed = int(cfg["smoke_seed"])

    print(f"[SMOKE] Model={model_id} | GPU={gpu_name} | PyTorch={torch.__version__} | seed={smoke_seed}", flush=True)
    t_load = time.perf_counter()
    model, tok, tie_info = _load_qwen_model_and_tokenizer(model_id, device)
    hf_cache_vol.commit()
    load_sec = time.perf_counter() - t_load
    print(
        f"[SMOKE] Loaded in {load_sec:.1f}s | tied_embeddings={tie_info['tied_embeddings']} "
        f"| unique_params={tie_info['n_unique_params']:,} | unique_tensors={tie_info['n_unique_tensors']}",
        flush=True,
    )

    pools = _build_verified_token_pools(tok, cfg)
    print(
        f"[SMOKE] State token scheme={pools['state_token_scheme']} | states={pools['p2_state_words']} "
        f"| ops={pools['p2_op_words']}",
        flush=True,
    )

    _seed_everything(smoke_seed)
    data = _generate_seed_datasets(smoke_seed, pools, cfg)

    # Verify fast lm_head forward equivalence
    fast_eq = _verify_fast_logits_equivalence(model, data["p2_train_batches"][0][0], device)
    print(
        f"[SMOKE] Fast sliced lm_head equivalence: fp32_max_diff={fast_eq['max_diff_fp32']:.2e} "
        f"bf16_max_diff={fast_eq['max_diff_bf16']:.4f} bf16_argmax_agree={fast_eq['bf16_argmax_agree']:.3f} (PASS)",
        flush=True,
    )

    # Mandatory Dead-Rock (ZeroHead) check
    dr = _run_dead_rock_check(model_id, model, data, pools, device, eval_batch_size=int(cfg["eval_batch_size"]))
    print(
        f"[SMOKE] Dead-Rock PASS={dr['passed']} | C_mem={dr['c_mem']:.4f} "
        f"C_step={dr['c_step_cond']:.4f} C_equi={dr['c_equi']:.4f} | "
        f"P1_16way={dr['p1_restricted_16way_acc']:.4f} P2_13way={dr['p2_restricted_13way_acc']:.6f}",
        flush=True,
    )

    # Snapshot W^(0)
    w0_cpu = _snapshot_params_cpu(model)

    p1_info: Dict[str, Any] = {}
    norm_report: Dict[str, Any] = {}
    stability_checks: Dict[str, Any] = {}

    if not base_only:
        # Phase 1 memorization lock-in on disjoint seed=999
        t_p1 = time.perf_counter()
        p1_info = _train_phase1_memorization(model, data, pools, cfg, smoke_seed, device)
        p1_info["elapsed_sec"] = time.perf_counter() - t_p1
        print(
            f"[SMOKE] Phase 1 complete in {p1_info['elapsed_sec']:.1f}s | steps={p1_info['p1_steps_run']} "
            f"| P1_recall={p1_info['p1_final_recall']:.4f} | loss={p1_info['p1_final_loss']:.4f} "
            f"| C_mem={p1_info['p1_final_c_mem_bits']:.2f}b",
            flush=True,
        )
        assert p1_info["p1_final_recall"] >= 0.98, f"Phase 1 smoke failed recall >= 0.98: {p1_info}"

        w_p1_cpu = _snapshot_params_cpu(model)

        # Norm-matching verification (RAND + PERM)
        t_nm = time.perf_counter()
        tol = float(cfg["fro_max_rel_err_tol"])
        w_rand_cpu, rand_rep = _build_norm_matched_rand_snapshot(w0_cpu, w_p1_cpu, smoke_seed, device, tol=tol)
        w_perm_cpu, perm_rep = _build_perm_snapshot(w0_cpu, w_p1_cpu, smoke_seed, device, tol=tol)
        nm_sec = time.perf_counter() - t_nm
        norm_report = {**rand_rep, **perm_rep, "tied_embeddings": tie_info["tied_embeddings"], "elapsed_sec": nm_sec}
        print(
            f"[SMOKE] Norm-match verified in {nm_sec:.2f}s | ||W0||={norm_report['total_w0_fro']:.2f} "
            f"||dW_P1||={norm_report['total_delta_p1_fro']:.2f} (rel={norm_report['relative_delta_p1_fro']:.4f}) | "
            f"RAND err=({norm_report['rand_delta_max_rel_err']:.2e}, {norm_report['rand_weight_max_rel_err']:.2e}) | "
            f"PERM err=({norm_report['perm_delta_max_rel_err']:.2e}, f32={norm_report['perm_f32_delta_max_rel_err']:.2e})",
            flush=True,
        )

        # 5-step stability checks on the 5 non-BASE arms (zero NaNs, finite loss, exact step-0 check)
        smoke_lr_stab = float(smoke_lrs[0])

        # 1) MEMORIZED_P1
        _load_params_from_snapshot(model, w_p1_cpu)
        st_p1 = _run_phase2_arm("MEMORIZED_P1", model, w0_cpu, data, pools, cfg, smoke_seed, device, lr_override=smoke_lr_stab, steps_override=5, eval_every_override=5)
        stability_checks["MEMORIZED_P1"] = {"step0": st_p1["history"][0], "step5": st_p1["history"][-1], "elapsed_sec": st_p1["elapsed_sec"]}

        # 2) PERM_DELTA_P1
        _load_params_from_snapshot(model, w_perm_cpu)
        st_perm = _run_phase2_arm("PERM_DELTA_P1", model, w0_cpu, data, pools, cfg, smoke_seed, device, lr_override=smoke_lr_stab, steps_override=5, eval_every_override=5)
        stability_checks["PERM_DELTA_P1"] = {"step0": st_perm["history"][0], "step5": st_perm["history"][-1], "elapsed_sec": st_perm["elapsed_sec"]}
        del w_perm_cpu
        gc.collect()

        # 3) NORM_MATCHED_DELTA_RAND
        _load_params_from_snapshot(model, w_rand_cpu)
        st_rand = _run_phase2_arm("NORM_MATCHED_DELTA_RAND", model, w0_cpu, data, pools, cfg, smoke_seed, device, lr_override=smoke_lr_stab, steps_override=5, eval_every_override=5)
        stability_checks["NORM_MATCHED_DELTA_RAND"] = {"step0": st_rand["history"][0], "step5": st_rand["history"][-1], "elapsed_sec": st_rand["elapsed_sec"]}

        # 4) NORM_MATCHED_RAND_SNP
        w_rand_snp_cpu = _build_snp_snapshot(w0_cpu, w_rand_cpu, float(cfg["snp_shrink"]), float(cfg["snp_noise_scale"]), smoke_seed * 77773 + 666, device)
        del w_rand_cpu
        gc.collect()
        _load_params_from_snapshot(model, w_rand_snp_cpu)
        st_rsnp = _run_phase2_arm("NORM_MATCHED_RAND_SNP", model, w0_cpu, data, pools, cfg, smoke_seed, device, lr_override=smoke_lr_stab, steps_override=5, eval_every_override=5)
        stability_checks["NORM_MATCHED_RAND_SNP"] = {"step0": st_rsnp["history"][0], "step5": st_rsnp["history"][-1], "elapsed_sec": st_rsnp["elapsed_sec"]}
        del w_rand_snp_cpu
        gc.collect()

        # 5) MEMORIZED_P1_SNP
        w_p1_snp_cpu = _build_snp_snapshot(w0_cpu, w_p1_cpu, float(cfg["snp_shrink"]), float(cfg["snp_noise_scale"]), smoke_seed * 77773 + 555, device)
        del w_p1_cpu
        gc.collect()
        _load_params_from_snapshot(model, w_p1_snp_cpu)
        st_psnp = _run_phase2_arm("MEMORIZED_P1_SNP", model, w0_cpu, data, pools, cfg, smoke_seed, device, lr_override=smoke_lr_stab, steps_override=5, eval_every_override=5)
        stability_checks["MEMORIZED_P1_SNP"] = {"step0": st_psnp["history"][0], "step5": st_psnp["history"][-1], "elapsed_sec": st_psnp["elapsed_sec"]}
        del w_p1_snp_cpu
        gc.collect()

        print("[SMOKE] All 5 non-BASE arms passed 5-step zero-NaN stability checks!", flush=True)
        for k_arm, st_info in stability_checks.items():
            s0 = st_info["step0"]
            s5 = st_info["step5"]
            print(
                f"  [STAB] {k_arm:24s} | step0 P1={s0['p1_recall']:.3f}({s0['p1_recall_16way']:.3f}) "
                f"||dW||={s0['delta_w_fro']:.2f} | step5 train_loss={s5['train_loss']:.4f}",
                flush=True,
            )

    # BASE-ONLY LR calibration on disjoint seed=999
    base_lr_calibrations: Dict[str, Any] = {}
    for cand_lr in smoke_lrs:
        _seed_everything(smoke_seed * 100)
        _load_params_from_snapshot(model, w0_cpu)
        res_base = _run_phase2_arm(
            "PRETRAINED_BASE",
            model,
            w0_cpu,
            data,
            pools,
            cfg,
            smoke_seed,
            device,
            lr_override=float(cand_lr),
            steps_override=int(cfg["p2_steps"]),
            eval_every_override=int(cfg["p2_eval_every"]),
        )
        lr_key = f"{float(cand_lr):.1e}"
        base_lr_calibrations[lr_key] = res_base
        curve_str = " ".join(f"{pt['step']}:{pt['p2_test_acc']:.2f}" for pt in res_base["history"])
        print(
            f"[SMOKE] PRETRAINED_BASE lr={lr_key} ({res_base['elapsed_sec']:.1f}s) | "
            f"st80={res_base['summary']['steps_to_80']:.0f} final={res_base['summary']['final_p2_acc']:.3f} "
            f"| curve: {curve_str}",
            flush=True,
        )

    peak_vram_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
    wall_sec = time.perf_counter() - t_start
    print(
        f"[SMOKE] DONE in {wall_sec:.1f}s | peak_vram={peak_vram_gb:.2f} GB "
        f"| est_usd=${wall_sec * A100_80GB_USD_PER_SEC:.4f}",
        flush=True,
    )

    return {
        "mode": "smoke",
        "model_id": model_id,
        "smoke_seed": smoke_seed,
        "gpu_name": gpu_name,
        "peak_vram_gb": peak_vram_gb,
        "load_sec": load_sec,
        "wall_clock_sec": wall_sec,
        "estimated_usd": wall_sec * A100_80GB_USD_PER_SEC,
        "tie_info": tie_info,
        "token_pool_summary": {
            "state_token_scheme": pools["state_token_scheme"],
            "p2_state_words": pools["p2_state_words"],
            "p2_state_tokens": pools["p2_state_tokens"],
            "p2_op_words": pools["p2_op_words"],
            "p2_op_tokens": pools["p2_op_tokens"],
            "p1_value_words": pools["p1_value_words"],
        },
        "fast_logits_equivalence": fast_eq,
        "config": cfg,
        "dead_rock_checks": [dr],
        "phase1_smoke": p1_info,
        "norm_match_check": norm_report,
        "stability_checks": stability_checks,
        "base_lr_calibrations": base_lr_calibrations,
    }


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=1200,
    retries=0,
    memory=32768,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_single_seed_remote(
    seed: int,
    cfg: Dict[str, Any],
    run_dead_rock: bool = False,
) -> Dict[str, Any]:
    """
    Execute ALL 6 matched arms for a single paired seed on a dedicated A100-80GB container.
    Memory-disciplined snapshot lifecycle keeps peak CPU RAM <= ~20 GB and GPU VRAM <= ~35 GB.
    """
    _gpu_setup_environment()
    import torch

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats(device)
    model_id = cfg["model_id"]

    print(
        f"\n[SEED {seed}] Starting on {gpu_name} | Model={model_id} "
        f"| p1_lr={cfg['p1_lr']} p2_lr={cfg['p2_lr']} T_steps={cfg['p2_steps']}",
        flush=True,
    )

    model, tok, tie_info = _load_qwen_model_and_tokenizer(model_id, device)
    pools = _build_verified_token_pools(tok, cfg)

    _seed_everything(seed)
    data = _generate_seed_datasets(seed, pools, cfg)

    dead_rock: Optional[Dict[str, Any]] = None
    if run_dead_rock:
        dead_rock = _run_dead_rock_check(
            model_id, model, data, pools, device, eval_batch_size=int(cfg["eval_batch_size"])
        )
        print(
            f"[SEED {seed}] Dead-Rock PASS={dead_rock['passed']} | "
            f"C_mem={dead_rock['c_mem']:.4f} C_step={dead_rock['c_step_cond']:.4f} "
            f"C_equi={dead_rock['c_equi']:.4f} | P1_16way={dead_rock['p1_restricted_16way_acc']:.4f} "
            f"P2_13way={dead_rock['p2_restricted_13way_acc']:.6f}",
            flush=True,
        )

    # Snapshot untouched pretrained W^(0)
    w0_cpu = _snapshot_params_cpu(model)

    # Phase 1: Train MEMORIZED_P1 starting from exact W^(0)
    _seed_everything(seed * 1000 + 1)
    t_p1 = time.perf_counter()
    p1_info = _train_phase1_memorization(model, data, pools, cfg, seed, device)
    p1_info["elapsed_sec"] = time.perf_counter() - t_p1
    assert p1_info["p1_final_recall"] >= 0.98, (
        f"Phase 1 failed to lock >= 0.98 recall on {model_id} seed={seed}: {p1_info}"
    )
    print(
        f"[SEED {seed}] Phase 1 locked in {p1_info['elapsed_sec']:.1f}s | steps={p1_info['p1_steps_run']} "
        f"| recall={p1_info['p1_final_recall']:.4f} | loss={p1_info['p1_final_loss']:.4f} "
        f"| C_mem={p1_info['p1_final_c_mem_bits']:.2f}b",
        flush=True,
    )

    w_p1_cpu = _snapshot_params_cpu(model)

    arm_results: Dict[str, Any] = {}
    tol = float(cfg["fro_max_rel_err_tol"])

    def _log_arm(name: str) -> None:
        s = arm_results[name]["summary"]
        print(
            f"  [SEED {seed}] {name:24s} | "
            f"P2: init={s['p2_acc_step0']:.3f} final={s['final_p2_acc']:.3f} "
            f"eAUC={s['early_auc_50pct']:.3f} fAUC={s['full_auc']:.3f} st80={s['steps_to_80']:5.0f} | "
            f"P1: init={s['p1_recall_init']:.3f} final={s['p1_recall_final']:.3f} | "
            f"C_step={s['c_step_cond_final']:.2f} C_equi={s['c_equi_final']:.2f} | "
            f"||dW||: {s['delta_w_fro_step0']:.2f}->{s['delta_w_fro_final']:.2f} "
            f"({arm_results[name]['elapsed_sec']:.1f}s)",
            flush=True,
        )

    # --- Arm 1: PRETRAINED_BASE ---
    _seed_everything(seed * 100 + ARM_NAMES.index("PRETRAINED_BASE"))
    _load_params_from_snapshot(model, w0_cpu)
    arm_results["PRETRAINED_BASE"] = _run_phase2_arm(
        "PRETRAINED_BASE", model, w0_cpu, data, pools, cfg, seed, device
    )
    _log_arm("PRETRAINED_BASE")

    # --- Arm 2: MEMORIZED_P1 ---
    _seed_everything(seed * 100 + ARM_NAMES.index("MEMORIZED_P1"))
    _load_params_from_snapshot(model, w_p1_cpu)
    arm_results["MEMORIZED_P1"] = _run_phase2_arm(
        "MEMORIZED_P1", model, w0_cpu, data, pools, cfg, seed, device
    )
    _log_arm("MEMORIZED_P1")

    # --- Arm 3 & Arm 6: NORM_MATCHED_DELTA_RAND + NORM_MATCHED_RAND_SNP (shared exact Delta_RAND!) ---
    w_rand_cpu, rand_rep = _build_norm_matched_rand_snapshot(w0_cpu, w_p1_cpu, seed, device, tol=tol)
    _seed_everything(seed * 100 + ARM_NAMES.index("NORM_MATCHED_DELTA_RAND"))
    _load_params_from_snapshot(model, w_rand_cpu)
    arm_results["NORM_MATCHED_DELTA_RAND"] = _run_phase2_arm(
        "NORM_MATCHED_DELTA_RAND", model, w0_cpu, data, pools, cfg, seed, device
    )
    _log_arm("NORM_MATCHED_DELTA_RAND")

    w_rand_snp_cpu = _build_snp_snapshot(
        w0_cpu, w_rand_cpu, float(cfg["snp_shrink"]), float(cfg["snp_noise_scale"]), seed * 77773 + 666, device
    )
    del w_rand_cpu
    gc.collect()

    _seed_everything(seed * 100 + ARM_NAMES.index("NORM_MATCHED_RAND_SNP"))
    _load_params_from_snapshot(model, w_rand_snp_cpu)
    arm_results["NORM_MATCHED_RAND_SNP"] = _run_phase2_arm(
        "NORM_MATCHED_RAND_SNP", model, w0_cpu, data, pools, cfg, seed, device
    )
    _log_arm("NORM_MATCHED_RAND_SNP")
    del w_rand_snp_cpu
    gc.collect()

    # --- Arm 4: PERM_DELTA_P1 ---
    w_perm_cpu, perm_rep = _build_perm_snapshot(w0_cpu, w_p1_cpu, seed, device, tol=tol)
    _seed_everything(seed * 100 + ARM_NAMES.index("PERM_DELTA_P1"))
    _load_params_from_snapshot(model, w_perm_cpu)
    arm_results["PERM_DELTA_P1"] = _run_phase2_arm(
        "PERM_DELTA_P1", model, w0_cpu, data, pools, cfg, seed, device
    )
    _log_arm("PERM_DELTA_P1")
    del w_perm_cpu
    gc.collect()

    # --- Arm 5: MEMORIZED_P1_SNP ---
    w_p1_snp_cpu = _build_snp_snapshot(
        w0_cpu, w_p1_cpu, float(cfg["snp_shrink"]), float(cfg["snp_noise_scale"]), seed * 77773 + 555, device
    )
    del w_p1_cpu
    gc.collect()

    _seed_everything(seed * 100 + ARM_NAMES.index("MEMORIZED_P1_SNP"))
    _load_params_from_snapshot(model, w_p1_snp_cpu)
    arm_results["MEMORIZED_P1_SNP"] = _run_phase2_arm(
        "MEMORIZED_P1_SNP", model, w0_cpu, data, pools, cfg, seed, device
    )
    _log_arm("MEMORIZED_P1_SNP")
    del w_p1_snp_cpu
    gc.collect()

    # Restore ordered dict of arms matching ARM_NAMES
    ordered_arms = {arm: arm_results[arm] for arm in ARM_NAMES}
    norm_report = {**rand_rep, **perm_rep, "tied_embeddings": tie_info["tied_embeddings"]}
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
    wall_sec = time.perf_counter() - t_start

    print(
        f"[SEED {seed}] COMPLETE in {wall_sec:.1f}s ({wall_sec/60.0:.2f}m) | "
        f"peak_vram={peak_vram_gb:.2f} GB | est_usd=${wall_sec * A100_80GB_USD_PER_SEC:.4f}",
        flush=True,
    )

    return {
        "model_id": model_id,
        "seed": seed,
        "gpu_name": gpu_name,
        "peak_vram_gb": peak_vram_gb,
        "tie_info": tie_info,
        "token_pool_summary": {
            "state_token_scheme": pools["state_token_scheme"],
            "p2_state_words": pools["p2_state_words"],
            "p2_op_words": pools["p2_op_words"],
        },
        "n_p2_train_tuples": data["n_p2_train_tuples"],
        "n_p2_test_tuples": data["n_p2_test_tuples"],
        "dead_rock_check": dead_rock,
        "phase1": p1_info,
        "norm_match_check": norm_report,
        "arms": ordered_arms,
        "gpu_wall_clock_sec": wall_sec,
        "estimated_usd": wall_sec * A100_80GB_USD_PER_SEC,
    }


# ---------------------------------------------------------------------------
# Summary Markdown Renderer
# ---------------------------------------------------------------------------


def _render_summary_markdown(results: Dict[str, Any]) -> str:
    lines: List[str] = []
    cfg = results["config"]
    rt = results["runtime"]
    tie = results["model_architecture"]
    nm = results["norm_match_summary"]
    n_seeds = len(cfg["seeds"])

    lines.append("# Project Cartography — Gate 5 Workstream `G5-2`: True Billion-Parameter Open-Weight LLM Memory Trap (`Qwen/Qwen2.5-1.5B`)")
    lines.append("")
    lines.append(f"- **Timestamp (UTC)**: `{results['timestamp_utc']}`")
    lines.append(f"- **Model**: `{cfg['model_id']}` (`{tie['n_unique_params']:,}` unique parameters across `{tie['n_unique_tensors']}` unique tensors; tied `embed_tokens`/`lm_head`: `{tie['tied_embeddings']}`)")
    lines.append(f"- **Hardware**: Modal `{rt['gpu_name']}` (bf16 autocast compute + fp32 master weights/AdamW states, `timeout=1200`, `retries=0`, parallel `N = {n_seeds}` seed containers)")
    lines.append(f"- **Seeds**: `{cfg['seeds']}` (LR calibrated strictly on `PRETRAINED_BASE` on disjoint `seed={cfg['smoke_seed']}`)")
    lines.append(f"- **Compute & Cost**: Total Production GPU Time = `{rt['total_production_gpu_sec']:.2f}s` (`{rt['total_production_gpu_sec']/60.0:.2f} GPU-min`, wall-clock `{rt['wall_clock_parallel_sec']:.1f}s`) | Production Est. USD = `${rt['production_estimated_usd']:.4f}` | Peak VRAM = `{rt['max_peak_vram_gb']:.2f} GB` (at `$2.50/hr` A100-80GB)")
    if rt.get("smoke_gpu_sec") is not None:
        lines.append(f"- **Disjoint Smoke Test Cost**: `{rt['smoke_gpu_sec']:.2f}s` (`${rt['smoke_estimated_usd']:.4f}`) | **Combined Total Est. USD**: `${rt['combined_estimated_usd']:.4f}`")
    lines.append(f"- **Phase 1 (`P1`)**: `K = {cfg['p1_num_pairs']}` incompressible 4-token key -> 1-token value pairs (`{cfg['p1_num_values']}` balanced classes, AdamW `lr = {cfg['p1_lr']}`, `wd = 0.0`, locked to `P1_recall >= 0.98`)")
    lines.append(f"- **Phase 2 (`D13_STATE`)**: Non-abelian `D_{cfg['p2_modulus']}` (`mod {cfg['p2_modulus']}`) `{cfg['p2_num_ops']}`-step greedy autoregressive state tracking + `{cfg['p2_num_distractors']}` random-position distractors, strictly disjoint held-out test set (`N_test = {cfg['p2_modulus'] * cfg['p2_test_per_class']}`, exact `{cfg['p2_test_per_class']}`/class), `T_steps = {cfg['p2_steps']}`, `lr = {cfg['p2_lr']}`, `betas = {cfg['p2_betas']}`, `SNP = {cfg['snp_shrink']} * Delta + {cfg['snp_noise_scale']} * rms(Delta) * N(0, I)`")
    lines.append("")

    # 0. Dead-Rock & Exact Frobenius Norm-Matching Audit
    lines.append("## 0. Mandatory Dead-Rock (`0.0000`-bit) & Layerwise Frobenius Norm-Matching Audit")
    lines.append("")
    lines.append("| Model | Kind | `C_mem` (b) | `C_step_cond` (b) | `C_equi` (b) | `P1` 16-way | `P2` 13-way | Full-Vocab Acc | Status |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for dr in results["dead_rock_checks"]:
        lines.append(
            f"| `{dr['model']}` | `{dr['kind']}` | `{dr['c_mem']:.4f}` | `{dr['c_step_cond']:.4f}` | "
            f"`{dr['c_equi']:.4f}` | `{dr['p1_restricted_16way_acc']:.4f}` (exp `{dr['expected_p1_chance']:.4f}`) | "
            f"`{dr['p2_restricted_13way_acc']:.6f}` (exp `{dr['expected_p2_chance']:.6f}`) | "
            f"`{dr['p1_full_vocab_acc']:.4f}` / `{dr['p2_full_vocab_acc']:.4f}` | **{'PASS' if dr['passed'] else 'FAIL'}** |"
        )
    lines.append("")

    ok_nm = nm["all_rand_under_tol"] and nm["all_perm_delta_under_tol"]
    lines.append("| Metric | Value | Requirement | Status |")
    lines.append("|---|---:|---|---|")
    lines.append(f"| Unique Tensors Checked (tied `embed_tokens`/`lm_head` deduplicated) | `{nm['n_unique_tensors_checked']}` (`{nm['n_unique_params_checked']:,}` params) | Exact unique set | **PASS** |")
    lines.append(f"| Mean `||Delta_P1||_F` (vs `||W0||_F = {nm['mean_w0_fro']:.2f}`) | `{nm['mean_delta_p1_fro']:.4f}` (`{100.0 * nm['mean_relative_delta_p1_fro']:.3f}%`) | Real P1 lock-in | **PASS** |")
    lines.append(f"| Max `NORM_MATCHED_DELTA_RAND` `||Delta_l||_F` Rel Err | `{nm['max_rand_delta_rel_err']:.2e}` | `<= 1.00e-04` | **{'PASS' if nm['max_rand_delta_rel_err'] <= cfg['fro_max_rel_err_tol'] else 'FAIL'}** |")
    lines.append(f"| Max `NORM_MATCHED_DELTA_RAND` `||W_l||_F` Rel Err | `{nm['max_rand_weight_rel_err']:.2e}` | `<= 1.00e-04` | **{'PASS' if nm['max_rand_weight_rel_err'] <= cfg['fro_max_rel_err_tol'] else 'FAIL'}** |")
    lines.append(f"| Max `PERM_DELTA_P1` Exact `||Delta_l||_F` Rel Err | `{nm['max_perm_delta_rel_err']:.2e}` (post-f32 `{nm['max_perm_f32_delta_rel_err']:.2e}`) | `<= 1.00e-04` | **{'PASS' if nm['all_perm_delta_under_tol'] else 'FAIL'}** |")
    lines.append(f"| Overall Norm-Match Audit | — | All `{n_seeds}` seeds pass | **{'PASS' if ok_nm else 'FAIL'}** |")
    lines.append("")

    # 1. 6-Arm Aggregate Performance Table
    lines.append(f"## 1. Six-Arm Paired Performance on `Qwen/Qwen2.5-1.5B` (`N = {n_seeds}` Paired Seeds: `{cfg['seeds']}`)")
    lines.append("")
    lines.append("| Arm | Early AUC (50%) | Full AUC | Steps-to-0.80 | Hit `>=0.80` | Final `P2` Acc | `C_step_cond` (b) | `C_equi` (b) | `P1` Init | `P1` @`P2>=0.8` | `P1` Final | `||dW||_F` `0->T` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARM_NAMES:
        ag = results["arm_aggregates"][arm]
        at80 = ag["p1_recall_at_p2_80"]["mean"]
        at80_str = f"{at80:.3f}" if at80 is not None else "N/A"
        lines.append(
            f"| `{arm}` | {ag['early_auc_50pct']['mean']:.3f} ± {ag['early_auc_50pct']['std']:.3f} | "
            f"{ag['full_auc']['mean']:.3f} ± {ag['full_auc']['std']:.3f} | "
            f"{ag['steps_to_80']['mean']:.1f} ± {ag['steps_to_80']['std']:.1f} | "
            f"{ag['hit_80_count']}/{ag['n_seeds']} | "
            f"{ag['final_p2_acc']['mean']:.3f} ± {ag['final_p2_acc']['std']:.3f} | "
            f"{ag['c_step_cond_final']['mean']:.2f} | {ag['c_equi_final']['mean']:.2f} | "
            f"{ag['p1_recall_init']['mean']:.3f} | {at80_str} | "
            f"{ag['p1_recall_final']['mean']:.3f} | "
            f"{ag['delta_w_fro_step0']['mean']:.2f}->{ag['delta_w_fro_final']['mean']:.2f} |"
        )
    lines.append("")

    # 2. Per-Seed Raw Results Table
    lines.append("## 2. Per-Seed Unvarnished Breakdown")
    lines.append("")
    lines.append("| Seed | Arm | Early AUC | Full AUC | Steps-to-80 | Final `P2` | `C_step` (b) | `C_equi` (b) | `P1` Init | `P1` @80 | `P1` Final |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sr in results["seed_runs"]:
        for arm in ARM_NAMES:
            s = sr["arms"][arm]["summary"]
            at80 = f"{s['p1_recall_at_p2_80']:.3f}" if s["p1_recall_at_p2_80"] is not None else "N/A"
            lines.append(
                f"| `{sr['seed']}` | `{arm}` | {s['early_auc_50pct']:.4f} | {s['full_auc']:.4f} | "
                f"{s['steps_to_80']:.0f} | {s['final_p2_acc']:.4f} | {s['c_step_cond_final']:.2f} | "
                f"{s['c_equi_final']:.2f} | {s['p1_recall_init']:.3f} | {at80} | {s['p1_recall_final']:.3f} |"
            )
    lines.append("")

    # 3. Exact 2^3 = 8 Sign-Flip Paired Permutation Table
    pc = results["paired_comparisons"]
    n_flips = 1 << n_seeds
    lines.append(f"## 3. Exact Paired Sign-Flip Permutation Tests (`N = {n_seeds}`, `2^{n_seeds} = {n_flips}` Exact Flips)")
    lines.append("")
    lines.append(f"> Note: For `N = {n_seeds}`, the smallest possible one-sided exact permutation p-value (unanimous `3/3` seeds) is `1/{n_flips} = {1.0/n_flips:.3f}` (`two-sided = 2/{n_flips} = {2.0/n_flips:.3f}`).")
    lines.append("")
    lines.append("| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Per-Seed Diffs | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|---:|---:|")
    comp_rows = [
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "early_auc_50pct"),
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "full_auc"),
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "steps_to_80"),
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "final_p2_acc"),
        ("MEMORIZED_P1_vs_PRETRAINED_BASE", "c_step_cond_final"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "early_auc_50pct"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "full_auc"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "steps_to_80"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "final_p2_acc"),
        ("MEMORIZED_P1_vs_NORM_MATCHED_DELTA_RAND", "c_step_cond_final"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "early_auc_50pct"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "full_auc"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "steps_to_80"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "final_p2_acc"),
        ("MEMORIZED_P1_vs_PERM_DELTA_P1", "c_step_cond_final"),
        ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "early_auc_50pct"),
        ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "full_auc"),
        ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "steps_to_80"),
        ("MEMORIZED_P1_SNP_vs_MEMORIZED_P1", "final_p2_acc"),
        ("NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND", "early_auc_50pct"),
        ("NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND", "full_auc"),
        ("NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND", "steps_to_80"),
        ("NORM_MATCHED_RAND_SNP_vs_NORM_MATCHED_DELTA_RAND", "final_p2_acc"),
        ("SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND", "early_auc_50pct"),
        ("SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND", "full_auc"),
        ("SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND", "steps_to_80"),
        ("SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND", "final_p2_acc"),
        ("SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND", "c_step_cond_final"),
        ("MEMORIZED_P1_SNP_vs_PRETRAINED_BASE", "early_auc_50pct"),
        ("MEMORIZED_P1_SNP_vs_PRETRAINED_BASE", "full_auc"),
    ]
    for comp_key, metric in comp_rows:
        st = pc[comp_key][metric]
        diffs_str = "[" + ", ".join(f"{d:+.3f}" for d in st["diffs"]) + "]"
        lines.append(
            f"| `{comp_key}` | `{metric}` | {st['mean_a']:.4f} | {st['mean_b']:.4f} | "
            f"{st['mean_diff']:+.4f} | `{diffs_str}` | {st['cohen_dz']:+.2f} | "
            f"{st['p_less']:.4f} | {st['p_greater']:.4f} | {st['p_two_sided']:.4f} |"
        )
    lines.append("")

    # 4. Mean Learning Curves Table
    lines.append("## 4. Mean Learning Curves (`P2` Acc / `P1` Recall Every 20 Steps)")
    lines.append("")
    eval_steps = [pt["step"] for pt in results["seed_runs"][0]["arms"]["PRETRAINED_BASE"]["history"]]
    header = "| Arm | " + " | ".join(f"Step {s}" for s in eval_steps) + " |"
    sep = "|---|" + "|".join("---:" for _ in eval_steps) + "|"
    lines.append(header)
    lines.append(sep)
    for arm in ARM_NAMES:
        cells: List[str] = []
        for idx in range(len(eval_steps)):
            p2s = [sr["arms"][arm]["history"][idx]["p2_test_acc"] for sr in results["seed_runs"]]
            p1s = [sr["arms"][arm]["history"][idx]["p1_recall"] for sr in results["seed_runs"]]
            cells.append(f"{sum(p2s)/len(p2s):.2f} / {sum(p1s)/len(p1s):.2f}")
        lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")
    lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Local CLI Entrypoint
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    p1_lr: float = DEFAULT_CONFIG["p1_lr"],
    p1_min_steps: int = DEFAULT_CONFIG["p1_min_steps"],
    p2_lr: float = DEFAULT_CONFIG["p2_lr"],
    p2_steps: int = DEFAULT_CONFIG["p2_steps"],
    smoke_lrs: str = "3e-5,5e-5",
    base_only: bool = False,
) -> None:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["p1_lr"] = float(p1_lr)
    cfg["p1_min_steps"] = int(p1_min_steps)
    cfg["p2_lr"] = float(p2_lr)
    cfg["p2_steps"] = int(p2_steps)

    if mode == "smoke":
        lrs = [float(x.strip()) for x in smoke_lrs.split(",") if x.strip()]
        print(
            f"=== Running MANDATORY G5-2 Smoke Test on Modal A100-80GB "
            f"(seed={cfg['smoke_seed']}, timeout=1200, retries=0, base_only={base_only}, BASE LRs={lrs}) ===",
            flush=True,
        )
        smoke = run_smoke_test_remote.remote(cfg, lrs, base_only)
        out_path = (
            SCRIPT_DIR / "g5_qwen15b_base_lr_calib.json"
            if base_only
            else SMOKE_JSON_PATH
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(smoke, fh, indent=2, sort_keys=True, allow_nan=False)

        dr = smoke["dead_rock_checks"][0]
        print(
            f"\n=== SMOKE TEST COMPLETE: {smoke['wall_clock_sec']:.2f}s "
            f"(est ${smoke['estimated_usd']:.4f}, peak VRAM {smoke['peak_vram_gb']:.2f} GB) ===\n"
            f"  Model: {smoke['model_id']} | unique_params={smoke['tie_info']['n_unique_params']:,} "
            f"| tied={smoke['tie_info']['tied_embeddings']}\n"
            f"  Dead-Rock: PASS={dr['passed']} C_mem={dr['c_mem']:.4f} C_step={dr['c_step_cond']:.4f} "
            f"C_equi={dr['c_equi']:.4f} P1_16={dr['p1_restricted_16way_acc']:.4f} P2_13={dr['p2_restricted_13way_acc']:.6f}",
            flush=True,
        )
        if not base_only:
            nm = smoke["norm_match_check"]
            p1 = smoke["phase1_smoke"]
            print(
                f"  Phase 1: steps={p1['p1_steps_run']} recall={p1['p1_final_recall']:.4f} "
                f"loss={p1['p1_final_loss']:.4f} ||dW_P1||={nm['total_delta_p1_fro']:.2f}\n"
                f"  Norm-Match: RAND=({nm['rand_delta_max_rel_err']:.2e}, {nm['rand_weight_max_rel_err']:.2e}) "
                f"PERM=({nm['perm_delta_max_rel_err']:.2e}, f32={nm['perm_f32_delta_max_rel_err']:.2e})",
                flush=True,
            )
        print("\n  BASE-ONLY LR Calibrations (disjoint seed=999):", flush=True)
        for lr_key, bres in smoke["base_lr_calibrations"].items():
            s = bres["summary"]
            pts = " ".join(f"{p['step']}:{p['p2_test_acc']:.2f}" for p in bres["history"])
            print(
                f"    lr={lr_key} | st80={s['steps_to_80']:3.0f} final={s['final_p2_acc']:.3f} "
                f"eAUC={s['early_auc_50pct']:.3f} fAUC={s['full_auc']:.3f} ({bres['elapsed_sec']:.1f}s)\n"
                f"      curve: {pts}",
                flush=True,
            )
        print(f"\n  Saved output -> {out_path}", flush=True)
        return

    if mode != "full":
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'smoke' or 'full')")

    print(
        f"=== Running FULL G5-2 Production Sweep on Modal A100-80GB (parallel N={len(cfg['seeds'])} seeds: "
        f"{cfg['seeds']}, p1_lr={cfg['p1_lr']}, p2_lr={cfg['p2_lr']}, T_steps={cfg['p2_steps']}) ===",
        flush=True,
    )
    t_par_start = time.perf_counter()
    job_args = [(int(seed), cfg, idx == 0) for idx, seed in enumerate(cfg["seeds"])]
    seed_runs: List[Dict[str, Any]] = list(run_single_seed_remote.starmap(job_args))
    seed_runs.sort(key=lambda r: int(r["seed"]))
    wall_clock_parallel_sec = time.perf_counter() - t_par_start

    # Extract dead rock checks (from seed 101)
    dead_rock_checks = [sr["dead_rock_check"] for sr in seed_runs if sr.get("dead_rock_check") is not None]
    assert len(dead_rock_checks) >= 1, "Missing dead_rock_checks!"
    # Remove nested duplicate dead_rock_check from seed_runs so oracle_bus.audit_dead_rocks audits top-level cleanly
    for sr in seed_runs:
        sr.pop("dead_rock_check", None)

    # Aggregate per-arm statistics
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
            "p1_recall_init",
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
        at80_vals = [float(s["p1_recall_at_p2_80"]) for s in summaries if s["p1_recall_at_p2_80"] is not None]
        agg_entry["p1_recall_at_p2_80"] = {
            "count": len(at80_vals),
            "mean": (sum(at80_vals) / len(at80_vals)) if at80_vals else None,
            "values": at80_vals,
        }
        arm_agg[arm] = agg_entry

    # Aggregate norm matching summary
    nms = [sr["norm_match_check"] for sr in seed_runs]
    norm_match_summary = {
        "n_unique_tensors_checked": nms[0]["n_unique_tensors_checked"],
        "n_unique_params_checked": nms[0]["n_unique_params_checked"],
        "tied_embeddings": nms[0]["tied_embeddings"],
        "mean_w0_fro": sum(x["total_w0_fro"] for x in nms) / len(nms),
        "mean_delta_p1_fro": sum(x["total_delta_p1_fro"] for x in nms) / len(nms),
        "mean_relative_delta_p1_fro": sum(x["relative_delta_p1_fro"] for x in nms) / len(nms),
        "max_rand_delta_rel_err": max(x["rand_delta_max_rel_err"] for x in nms),
        "max_rand_weight_rel_err": max(x["rand_weight_max_rel_err"] for x in nms),
        "max_perm_delta_rel_err": max(x["perm_delta_max_rel_err"] for x in nms),
        "max_perm_f32_delta_rel_err": max(x["perm_f32_delta_max_rel_err"] for x in nms),
        "max_perm_weight_rel_err": max(x["perm_weight_max_rel_err"] for x in nms),
        "all_rand_under_tol": all(x["rand_both_under_tol"] for x in nms),
        "all_perm_delta_under_tol": all(x["perm_delta_under_tol"] for x in nms),
    }

    paired_comparisons = compute_pairwise_comparisons(seed_runs)

    total_prod_gpu_sec = sum(float(sr["gpu_wall_clock_sec"]) for sr in seed_runs)
    prod_est_usd = total_prod_gpu_sec * A100_80GB_USD_PER_SEC

    # Include smoke & BASE-only LR calibration GPU time transparently
    smoke_gpu_sec_total = 0.0
    smoke_runs_audit: List[Dict[str, Any]] = []
    for spath in (SMOKE_JSON_PATH, SCRIPT_DIR / "g5_qwen15b_base_lr_calib.json"):
        if spath.exists():
            try:
                with open(spath, "r", encoding="utf-8") as sfh:
                    sm = json.load(sfh)
                s_sec = float(sm.get("wall_clock_sec", 0.0))
                smoke_gpu_sec_total += s_sec
                smoke_runs_audit.append(
                    {
                        "file": spath.name,
                        "smoke_seed": sm.get("smoke_seed"),
                        "wall_clock_sec": s_sec,
                        "estimated_usd": s_sec * A100_80GB_USD_PER_SEC,
                        "base_lr_summaries": {
                            k: {
                                "steps_to_80": v["summary"]["steps_to_80"],
                                "early_auc_50pct": v["summary"]["early_auc_50pct"],
                                "full_auc": v["summary"]["full_auc"],
                                "final_p2_acc": v["summary"]["final_p2_acc"],
                                "t_steps": v["t_steps"],
                            }
                            for k, v in sm.get("base_lr_calibrations", {}).items()
                        },
                    }
                )
            except Exception:
                pass

    smoke_gpu_sec: Optional[float] = smoke_gpu_sec_total if smoke_runs_audit else None
    smoke_est_usd: Optional[float] = (smoke_gpu_sec * A100_80GB_USD_PER_SEC) if smoke_gpu_sec is not None else None
    combined_gpu_sec = total_prod_gpu_sec + (smoke_gpu_sec or 0.0)
    combined_est_usd = prod_est_usd + (smoke_est_usd or 0.0)

    full_payload: Dict[str, Any] = {
        "workstream": "G5-2_QWEN15B_BILLION_MEMORY_TRAP",
        "division": "div4_neural",
        "model_id": cfg["model_id"],
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": cfg,
        "model_architecture": seed_runs[0]["tie_info"],
        "token_pool_summary": seed_runs[0]["token_pool_summary"],
        "runtime": {
            "gpu_name": seed_runs[0]["gpu_name"],
            "per_seed_gpu_wall_clock_sec": {str(sr["seed"]): float(sr["gpu_wall_clock_sec"]) for sr in seed_runs},
            "per_seed_peak_vram_gb": {str(sr["seed"]): float(sr["peak_vram_gb"]) for sr in seed_runs},
            "max_peak_vram_gb": max(float(sr["peak_vram_gb"]) for sr in seed_runs),
            "wall_clock_parallel_sec": wall_clock_parallel_sec,
            "total_production_gpu_sec": total_prod_gpu_sec,
            "a100_80gb_usd_per_hour": A100_80GB_USD_PER_HOUR,
            "a100_80gb_usd_per_sec": A100_80GB_USD_PER_SEC,
            "production_estimated_usd": prod_est_usd,
            "smoke_gpu_sec": smoke_gpu_sec,
            "smoke_estimated_usd": smoke_est_usd,
            "smoke_runs_audit": smoke_runs_audit,
            "combined_total_gpu_sec": combined_gpu_sec,
            "combined_estimated_usd": combined_est_usd,
        },
        "dead_rock_checks": dead_rock_checks,
        "norm_match_summary": norm_match_summary,
        "arm_aggregates": arm_agg,
        "paired_comparisons": paired_comparisons,
        "seed_runs": seed_runs,
    }

    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(full_payload, fh, indent=2, sort_keys=True, allow_nan=False)

    summary_md = _render_summary_markdown(full_payload)
    with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as fh:
        fh.write(summary_md)

    print(
        f"\n=== FULL G5-2 SWEEP COMPLETE ===\n"
        f"  Production GPU Time: {total_prod_gpu_sec:.2f}s ({total_prod_gpu_sec/60.0:.2f}m) | Est USD: ${prod_est_usd:.4f}\n"
        f"  Parallel Wall-Clock: {wall_clock_parallel_sec:.1f}s | Combined Est USD (incl smoke): ${combined_est_usd:.4f}\n"
        f"  JSON: {RESULTS_JSON_PATH}\n"
        f"  MD:   {SUMMARY_MD_PATH}",
        flush=True,
    )
