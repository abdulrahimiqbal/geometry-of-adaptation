#!/usr/bin/env python3
"""
Project Cartography — Gate 5 Workstreams G5-1 (Qwen/Qwen2.5-0.5B Multi-Task)
AND G5-3 (EleutherAI/pythia-160m Converged T=320) on Modal GPU (A100-40GB).

Division IV (Frontier Neural & AI Substrates).

Suites:
  1. G5_1A_QWEN05B_D13_STATE:
       Qwen/Qwen2.5-0.5B (494M params, RoPE + RMSNorm + SwiGLU + GQA, tied embeddings)
       Shared P1 static memorization (K=256 incompressible 4-token key -> 16-class value, recall >= 0.98)
       -> P2 dynamic non-abelian D_13 (mod 13) 3-step autoregressive state tracking + 4 distractors
       (strictly disjoint held-out N_test = 520, exact 40/class; strict 3-step greedy rollout).
  2. G5_1B_QWEN05B_INCONTEXT_VARBIND:
       EXACT SAME P1 checkpoint & matched controls per seed on Qwen/Qwen2.5-0.5B
       -> Brand-new non-modular dynamic In-Context Variable Binding & Conditional Overwrite under
       4 random-position interleaved distractor assignments (4 active registers A,B,C,D in {0..15},
       2 sequential conditional rules, strictly disjoint held-out states N_test = 512, exact 32/class,
       strict 2-step greedy rollout, dual distractor/order views for C_step_cond & C_equi).
  3. G5_3_PYTHIA160M_D13_T320:
       EleutherAI/pythia-160m (162M params, untied embeddings)
       Exact Gate 4 P1 memorization (>= 0.98) & D_13 dynamic state tracking extended to T_steps = 320.

Matched 6 Arms Per Suite (identical pre-baked P2 training mini-batches across all 6 arms per seed):
  1. PRETRAINED_BASE          (W^(0))
  2. MEMORIZED_P1             (W^(P1) = W^(0) + Delta_P1)
  3. NORM_MATCHED_DELTA_RAND  (W^(0) + Delta_rand: exact layerwise Gram-Schmidt sphere match on BOTH
                               ||Delta_rand_l||_F and ||W_rand_l||_F <= 1e-4)
  4. PERM_DELTA_P1            (W^(0) + permute(Delta_P1): exact delta histogram & ||Delta_l||_F)
  5. MEMORIZED_P1_SNP         (W^(0) + 0.5 * Delta_P1 + sigma * eps, sigma = 1e-4)
  6. NORM_MATCHED_RAND_SNP    (W^(0) + 0.5 * Delta_rand + sigma * eps, exact matched eps)

Mandatory Dead-Rock (ZeroHead) 0.0000-bit & exact chance (1/16, 1/13) audit on ALL 3 suites.

Usage:
  Mandatory smoke test first (disjoint seed=999 ONLY):
    /Users/rahim/Downloads/control-leverage-probe/.venv_modal/bin/modal run \
        cartography/gate5/modal_qwen05b_pythia.py --smoke

  Full N=5 paired sweep (parallelized across Modal A100-40GB containers):
    /Users/rahim/Downloads/control-leverage-probe/.venv_modal/bin/modal run \
        cartography/gate5/modal_qwen05b_pythia.py --mode full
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
# Paths & Modal Infrastructure (Strict Guards: A100-40GB, timeout=1200, retries=0)
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) >= 2 else SCRIPT_DIR
INFO_METRICS_LOCAL = REPO_ROOT / "info_metrics.py"

RESULTS_JSON_PATH = SCRIPT_DIR / "g5_qwen05b_pythia_results.json"
SUMMARY_MD_PATH = SCRIPT_DIR / "g5_qwen05b_pythia_summary.md"
SMOKE_JSON_PATH = SCRIPT_DIR / "g5_smoke_test_results.json"

# Modal A100-40GB list price ($2.10/hr = $0.0005833333/sec)
A100_40GB_USD_PER_SEC = 2.10 / 3600.0

app = modal.App("g5-qwen05b-pythia-memory-trap")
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
# Canonical Arm & Suite Definitions + Default Hyperparameters
# ---------------------------------------------------------------------------

ARM_NAMES: Tuple[str, ...] = (
    "PRETRAINED_BASE",
    "MEMORIZED_P1",
    "NORM_MATCHED_DELTA_RAND",
    "PERM_DELTA_P1",
    "MEMORIZED_P1_SNP",
    "NORM_MATCHED_RAND_SNP",
)

SUITE_G5_1A = "G5_1A_QWEN05B_D13_STATE"
SUITE_G5_1B = "G5_1B_QWEN05B_INCONTEXT_VARBIND"
SUITE_G5_3 = "G5_3_PYTHIA160M_D13_T320"

SUITE_KEYS: Tuple[str, ...] = (SUITE_G5_1A, SUITE_G5_1B, SUITE_G5_3)

DEFAULT_CONFIG: Dict[str, Any] = {
    "master_seed": 20261208,
    "seeds": [101, 202, 303, 404, 505],
    "smoke_seed": 999,  # Strictly disjoint tuning/sanity seed!
    "qwen_model": "Qwen/Qwen2.5-0.5B",
    "pythia_model": "EleutherAI/pythia-160m",
    # Shared P1 Static Memorization Spec
    "p1_num_pairs": 256,
    "p1_num_values": 16,
    "p1_key_len": 4,
    "p1_key_pool_size": 64,
    "p1_batch_size": 256,
    "p1_target_recall": 0.99,
    "p1_target_loss": 0.020,
    "qwen_p1_lr": 1.0e-4,
    "qwen_p1_min_steps": 45,
    "qwen_p1_max_steps": 160,
    "pythia_p1_lr": 2.0e-4,
    "pythia_p1_min_steps": 60,
    "pythia_p1_max_steps": 180,
    # D13_STATE Task Spec (exact Gate 4 geometry)
    "d13_modulus": 13,
    "d13_num_ops": 3,
    "d13_num_distractors": 4,
    "d13_distractor_pool_size": 32,
    "d13_test_per_class": 40,  # 40 * 13 = 520 strictly held-out test tuples
    # INCONTEXT_VARBIND Task Spec (non-modular dynamic task)
    "vb_num_values": 16,
    "vb_num_distractors": 4,
    "vb_test_per_class": 32,  # 32 * 16 = 512 strictly held-out test items
    "vb_test_state_reserve": 4096,
    # Phase 2 Optimization Hyperparameters (verified/locked via --smoke on seed=999 ONLY)
    "p2_batch_size": 128,
    "p2_eval_every": 20,
    "p2_betas": [0.9, 0.95],
    "p2_warmup_steps": 15,
    "p2_grad_clip": 1.0,
    "qwen_d13_steps": 180,
    "qwen_d13_lr": 5.0e-6,
    "qwen_vb_steps": 240,
    "qwen_vb_lr": 1.5e-5,
    "pythia_d13_steps": 320,
    "pythia_d13_lr": 1.0e-4,
    # Shrink-and-Perturb (matched across MEMORIZED_P1_SNP & NORM_MATCHED_RAND_SNP)
    "snp_alpha": 0.5,
    "snp_sigma": 1.0e-4,
}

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
)


# ---------------------------------------------------------------------------
# Pure-Python Exact Statistical Utilities (Local & Remote)
# ---------------------------------------------------------------------------

def exact_paired_permutation(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    """
    Exact sign-flip paired permutation test over all 2^N sign flips (N <= 16).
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
        "final_p2_acc_alt": float(last_pt["p2_test_acc_alt"]),
        "final_p2_acc_restricted": float(last_pt["p2_test_acc_restricted"]),
        "best_p2_acc": float(best_pt["p2_test_acc"]),
        "p2_acc_step0": float(first_pt["p2_test_acc"]),
        "p2_acc_restricted_step0": float(first_pt["p2_test_acc_restricted"]),
        "p1_recall_init": float(first_pt["p1_recall"]),
        "p1_recall_step0": float(first_pt["p1_recall"]),
        "p1_recall_16way_init": float(first_pt["p1_recall_16way"]),
        "p1_recall_at_p2_80": p1_recall_at_p2_80,
        "p1_recall_final": float(last_pt["p1_recall"]),
        "p1_recall_16way_final": float(last_pt["p1_recall_16way"]),
        "joint_p1_plus_p2_final": float(last_pt["p1_recall"]) + float(last_pt["p2_test_acc"]),
        "c_mem_init": float(first_pt["c_mem_bits"]),
        "c_mem_final": float(last_pt["c_mem_bits"]),
        "c_step_cond_final": float(last_pt["c_step_cond_bits"]),
        "c_equi_final": float(last_pt["c_equi_bits"]),
        "delta_w_fro_step0": float(first_pt["delta_w_fro"]),
        "delta_w_fro_final": float(last_pt["delta_w_fro"]),
    }


def compute_arm_aggregates(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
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
            "final_p2_acc_alt",
            "final_p2_acc_restricted",
            "best_p2_acc",
            "p2_acc_step0",
            "p2_acc_restricted_step0",
            "p1_recall_init",
            "p1_recall_16way_init",
            "p1_recall_final",
            "p1_recall_16way_final",
            "joint_p1_plus_p2_final",
            "c_mem_init",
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
    return arm_agg


def compute_pairwise_comparisons(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute exact 2^N sign-flip paired permutation tests across all 6-arm contrasts
    plus the exact 2x2 SNP Selective Interaction:
      (MEMORIZED_P1_SNP - MEMORIZED_P1) - (NORM_MATCHED_RAND_SNP - NORM_MATCHED_DELTA_RAND)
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
        ("MEMORIZED_P1_SNP_vs_NORM_MATCHED_RAND_SNP", "MEMORIZED_P1_SNP", "NORM_MATCHED_RAND_SNP"),
        ("NORM_MATCHED_DELTA_RAND_vs_PRETRAINED_BASE", "NORM_MATCHED_DELTA_RAND", "PRETRAINED_BASE"),
        ("PERM_DELTA_P1_vs_PRETRAINED_BASE", "PERM_DELTA_P1", "PRETRAINED_BASE"),
    ]
    metrics = [
        "early_auc_50pct",
        "full_auc",
        "steps_to_80",
        "final_p2_acc",
        "c_step_cond_final",
        "c_equi_final",
        "p1_recall_final",
    ]
    for label, arm_a, arm_b in primary_pairs:
        out[label] = {}
        for m in metrics:
            out[label][m] = exact_paired_permutation(_vals(arm_a, m), _vals(arm_b, m))

    # 2x2 SNP Selective Interaction: (P1_SNP - P1) - (RAND_SNP - RAND)
    out["SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND"] = {}
    for m in ("early_auc_50pct", "full_auc", "steps_to_80", "final_p2_acc", "c_step_cond_final", "c_equi_final"):
        gain_p1 = [a - b for a, b in zip(_vals("MEMORIZED_P1_SNP", m), _vals("MEMORIZED_P1", m))]
        gain_rand = [
            a - b for a, b in zip(_vals("NORM_MATCHED_RAND_SNP", m), _vals("NORM_MATCHED_DELTA_RAND", m))
        ]
        out["SNP_SELECTIVE_INTERACTION_P1_MINUS_RAND"][m] = exact_paired_permutation(gain_p1, gain_rand)

    return out


# ---------------------------------------------------------------------------
# GPU-Side Environment, Token Pools, and Dataset Builders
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


def _build_verified_token_pools(
    tokenizer: Any,
    cfg: Dict[str, Any],
    include_varbind: bool = False,
    prefer_digit_d13: bool = False,
) -> Dict[str, Any]:
    """
    Deterministically build strictly verified single-token ID pools from the exact tokenizer.
    All prompts are assembled directly from verified token IDs so BPE never splits or merges.
    P1 tokens are strictly disjoint from all P2 tokens (both D13_STATE and INCONTEXT_VARBIND).
    Token 0 is strictly reserved outside all target classes for dead-rock verification.
    """
    def _single_id(text: str) -> Optional[int]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
        return None

    reserved: set = {0}
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            reserved.add(int(val))

    def _claim(text: str, used: set) -> int:
        tid = _single_id(text)
        if tid is None:
            raise ValueError(
                f"Expected single token for {text!r}, got {tokenizer.encode(text, add_special_tokens=False)}"
            )
        if tid in used:
            raise ValueError(f"Duplicate/reserved token id {tid} for {text!r}")
        used.add(tid)
        return tid

    def _claim_first(candidates: Sequence[str], used: set) -> Tuple[int, str]:
        for text in candidates:
            tid = _single_id(text)
            if tid is not None and tid not in used:
                used.add(tid)
                return tid, text
        raise ValueError(f"None of {candidates!r} encoded as a fresh single token")

    def _try_claim_all(texts: Sequence[str], used: set) -> Optional[List[int]]:
        temp_used = set(used)
        out_ids: List[int] = []
        for t in texts:
            tid = _single_id(t)
            if tid is None or tid in temp_used:
                return None
            temp_used.add(tid)
            out_ids.append(tid)
        used.update(temp_used)
        return out_ids

    used_p1_and_d13 = set(reserved)

    # --- D13_STATE tokens ---
    mod = cfg["d13_modulus"]
    d13_state_words_digits = [f" {i}" for i in range(mod)]
    d13_state_words_english = [
        " zero", " one", " two", " three", " four", " five", " six",
        " seven", " eight", " nine", " ten", " eleven", " twelve",
    ]
    d13_state_words_letters = [f" {chr(ord('A') + i)}" for i in range(mod)]

    d13_state_tokens: Optional[List[int]] = None
    d13_state_mode = ""
    candidates_d13 = (
        [("digits", d13_state_words_digits), ("english", d13_state_words_english), ("letters", d13_state_words_letters)]
        if prefer_digit_d13
        else [("english", d13_state_words_english), ("digits", d13_state_words_digits), ("letters", d13_state_words_letters)]
    )
    for mode_label, wlist in candidates_d13:
        got = _try_claim_all(wlist, used_p1_and_d13)
        if got is not None:
            d13_state_tokens = got
            d13_state_mode = mode_label
            break
    assert d13_state_tokens is not None and len(d13_state_tokens) == mod

    d13_op_tokens = [_claim(w, used_p1_and_d13) for w in (" up", " down", " left", " right", " flip")]
    p1_prefix = _claim(" key", used_p1_and_d13)
    p1_sep = _claim(" =", used_p1_and_d13)
    d13_prefix = _claim(" track", used_p1_and_d13)
    d13_sep = _claim(" :", used_p1_and_d13)

    # Collect verified single-token English words for P1 values (16), P1 keys (64), D13 distractors (32)
    n_val = cfg["p1_num_values"]
    n_key = cfg["p1_key_pool_size"]
    n_dist = cfg["d13_distractor_pool_size"]
    need_words = n_val + n_key + n_dist

    word_ids: List[int] = []
    for w in CANDIDATE_SINGLE_WORDS:
        tid = _single_id(w)
        if tid is not None and tid not in used_p1_and_d13:
            used_p1_and_d13.add(tid)
            word_ids.append(tid)
            if len(word_ids) >= need_words:
                break

    if len(word_ids) < need_words:
        for tid in range(100, min(50000, tokenizer.vocab_size)):
            if tid in used_p1_and_d13:
                continue
            s = tokenizer.decode([tid])
            if s.startswith(" ") and s[1:].isalpha() and 3 <= len(s[1:]) <= 7:
                re_ids = tokenizer.encode(s, add_special_tokens=False)
                if len(re_ids) == 1 and re_ids[0] == tid:
                    used_p1_and_d13.add(tid)
                    word_ids.append(tid)
                    if len(word_ids) >= need_words:
                        break
    assert len(word_ids) >= need_words, f"Only found {len(word_ids)} < {need_words} single-token words"

    p1_value_tokens = word_ids[:n_val]
    p1_key_tokens = word_ids[n_val : n_val + n_key]
    d13_distractor_tokens = word_ids[n_val + n_key : n_val + n_key + n_dist]

    pools: Dict[str, Any] = {
        "p1_prefix": p1_prefix,
        "p1_sep": p1_sep,
        "p1_value_tokens": p1_value_tokens,
        "p1_key_tokens": p1_key_tokens,
        "d13_prefix": d13_prefix,
        "d13_sep": d13_sep,
        "d13_state_tokens": d13_state_tokens,
        "d13_state_mode": d13_state_mode,
        "d13_op_tokens": d13_op_tokens,
        "d13_distractor_tokens": d13_distractor_tokens,
    }

    if include_varbind:
        # Strictly disjoint from reserved + ALL P1 tokens!
        used_vb = set(reserved) | {p1_prefix, p1_sep} | set(p1_value_tokens) | set(p1_key_tokens)

        vb_prefix, _ = _claim_first((" env", " state", " vars"), used_vb)
        vb_assign, _ = _claim_first((" is", " set", " to"), used_vb)
        vb_if, _ = _claim_first((" if", " when", " cond"), used_vb)
        vb_then, _ = _claim_first((" then", " do", " set"), used_vb)
        vb_else, _ = _claim_first((" else", " otherwise", " or"), used_vb)
        vb_query, _ = _claim_first((" query", " get", " ask"), used_vb)
        vb_sep, _ = _claim_first((" :", " ->", " gives"), used_vb)

        vb_cmp_tokens = [
            _claim_first((" greater", " above", " over"), used_vb)[0],
            _claim_first((" less", " below", " under"), used_vb)[0],
        ]
        vb_par_tokens = [
            _claim_first((" even", " pair"), used_vb)[0],
            _claim_first((" odd", " single"), used_vb)[0],
        ]
        vb_active_regs = [_claim(w, used_vb) for w in (" A", " B", " C", " D")]
        vb_dist_regs = [
            _claim(w, used_vb)
            for w in (" E", " F", " G", " H", " J", " K", " L", " M", " N", " P", " Q", " R", " S", " T", " U", " V")
        ]

        # 16 ordered value classes 0..15: try English number words first, else lowercase a..p
        vb_val_english = [
            " zero", " one", " two", " three", " four", " five", " six", " seven",
            " eight", " nine", " ten", " eleven", " twelve", " thirteen", " fourteen", " fifteen",
        ]
        vb_val_letters = [f" {chr(ord('a') + i)}" for i in range(16)]
        vb_value_tokens = _try_claim_all(vb_val_english, used_vb)
        vb_value_mode = "english_0_15"
        if vb_value_tokens is None:
            vb_value_tokens = _try_claim_all(vb_val_letters, used_vb)
            vb_value_mode = "letters_a_p"
        assert vb_value_tokens is not None and len(vb_value_tokens) == cfg["vb_num_values"]

        # Verify strict disjointness from P1
        p1_all = {p1_prefix, p1_sep} | set(p1_value_tokens) | set(p1_key_tokens)
        vb_all = (
            {vb_prefix, vb_assign, vb_if, vb_then, vb_else, vb_query, vb_sep}
            | set(vb_cmp_tokens)
            | set(vb_par_tokens)
            | set(vb_active_regs)
            | set(vb_dist_regs)
            | set(vb_value_tokens)
        )
        assert len(p1_all & vb_all) == 0, "P1 and INCONTEXT_VARBIND token overlap!"

        pools.update(
            {
                "vb_prefix": vb_prefix,
                "vb_assign": vb_assign,
                "vb_if": vb_if,
                "vb_then": vb_then,
                "vb_else": vb_else,
                "vb_query": vb_query,
                "vb_sep": vb_sep,
                "vb_cmp_tokens": vb_cmp_tokens,
                "vb_par_tokens": vb_par_tokens,
                "vb_active_regs": vb_active_regs,
                "vb_dist_regs": vb_dist_regs,
                "vb_value_tokens": vb_value_tokens,
                "vb_value_mode": vb_value_mode,
            }
        )

    return pools


# --- Phase 1 Static Memorization Dataset ---

def _generate_p1_dataset(seed: int, pools: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    rng = random.Random(seed * 10007 + 17)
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
        p1_prompts.append([pools["p1_prefix"]] + list(k) + [pools["p1_sep"]])
        p1_target_ids.append(pools["p1_value_tokens"][cls])

    return {
        "p1_x": torch.tensor(p1_prompts, dtype=torch.long),
        "p1_y_tok": torch.tensor(p1_target_ids, dtype=torch.long),
        "p1_y_cls": p1_class_labels,
    }


# --- Task A: Non-Abelian D_13 Modular State Tracking + Distractors ---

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


def _make_d13_prompt(
    s0: int,
    ops: Tuple[int, ...],
    pools: Dict[str, Any],
    rng: random.Random,
    n_distractors: int,
) -> List[int]:
    signal = [pools["d13_state_tokens"][s0]] + [pools["d13_op_tokens"][o] for o in ops]
    total_body = len(signal) + n_distractors
    sig_positions = set(rng.sample(range(total_body), len(signal)))
    dist_pool = pools["d13_distractor_tokens"]

    body: List[int] = []
    sig_i = 0
    for pos in range(total_body):
        if pos in sig_positions:
            body.append(signal[sig_i])
            sig_i += 1
        else:
            body.append(rng.choice(dist_pool))
    return [pools["d13_prefix"]] + body + [pools["d13_sep"]]


def _generate_d13_task_data(
    seed: int,
    p1_data: Dict[str, Any],
    pools: Dict[str, Any],
    cfg: Dict[str, Any],
    t_steps: int,
) -> Dict[str, Any]:
    import torch

    # Deterministic seed matching Gate 4 separation
    rng = random.Random(seed * 10007 + 2029)
    mod = cfg["d13_modulus"]
    n_ops = cfg["d13_num_ops"]
    n_dist = cfg["d13_num_distractors"]
    test_per_class = cfg["d13_test_per_class"]

    by_class: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {c: [] for c in range(mod)}
    for s0 in range(mod):
        for ops in itertools.product(range(5), repeat=n_ops):
            y = _eval_d13_trace(s0, ops, mod)[-1]
            by_class[y].append((s0, ops))

    train_tuples: List[Tuple[int, Tuple[int, ...], int]] = []
    test_tuples: List[Tuple[int, Tuple[int, ...], int]] = []
    for c in range(mod):
        items = list(by_class[c])
        rng.shuffle(items)
        for s0, ops in items[:test_per_class]:
            test_tuples.append((s0, ops, c))
        for s0, ops in items[test_per_class:]:
            train_tuples.append((s0, ops, c))

    train_sig = {(s0, ops) for s0, ops, _ in train_tuples}
    test_sig = {(s0, ops) for s0, ops, _ in test_tuples}
    assert len(train_sig & test_sig) == 0, "D13 train/test signal tuple leakage!"
    assert len(test_tuples) == mod * test_per_class

    test_prompts_a: List[List[int]] = []
    test_prompts_b: List[List[int]] = []
    test_target_ids: List[int] = []
    test_trace_ids: List[List[int]] = []
    test_class_labels: List[int] = []
    for s0, ops, y in test_tuples:
        trace = _eval_d13_trace(s0, ops, mod)
        assert trace[-1] == y
        test_prompts_a.append(_make_d13_prompt(s0, ops, pools, rng, n_dist))
        test_prompts_b.append(_make_d13_prompt(s0, ops, pools, rng, n_dist))
        test_target_ids.append(pools["d13_state_tokens"][y])
        test_trace_ids.append([pools["d13_state_tokens"][st] for st in trace])
        test_class_labels.append(y)

    bsz = cfg["p2_batch_size"]
    train_batches: List[Tuple[Any, Any]] = []
    for _ in range(t_steps):
        b_in: List[List[int]] = []
        b_tgt: List[List[int]] = []
        for _ in range(bsz):
            s0, ops, _ = rng.choice(train_tuples)
            prompt = _make_d13_prompt(s0, ops, pools, rng, n_dist)
            trace_toks = [pools["d13_state_tokens"][st] for st in _eval_d13_trace(s0, ops, mod)]
            b_in.append(prompt + trace_toks[:-1])
            b_tgt.append(trace_toks)
        train_batches.append((torch.tensor(b_in, dtype=torch.long), torch.tensor(b_tgt, dtype=torch.long)))

    return {
        **p1_data,
        "task_name": "D13_STATE",
        "p2_class_tokens": pools["d13_state_tokens"],
        "p2_n_classes": mod,
        "p2_n_trace": n_ops,
        "p2_test_x_a": torch.tensor(test_prompts_a, dtype=torch.long),
        "p2_test_x_b": torch.tensor(test_prompts_b, dtype=torch.long),
        "p2_test_y_tok": torch.tensor(test_target_ids, dtype=torch.long),
        "p2_test_trace_tok": torch.tensor(test_trace_ids, dtype=torch.long),
        "p2_test_y_cls": test_class_labels,
        "p2_train_batches": train_batches,
        "n_p2_train_units": len(train_tuples),
        "n_p2_test_units": len(test_tuples),
    }


# --- Task B: Brand-New Non-Modular INCONTEXT_VARBIND ---

def _sample_varbind_instance(
    state: Tuple[int, int, int, int],
    rng: random.Random,
) -> Dict[str, Any]:
    """
    Build a 2-rule sequential conditional variable binding program on 4 active registers (A=0, B=1, C=2, D=3)
    with strictly distinct initial values in {0..15}:
      Rule 1 (comparison overwrite, no zero-correlation XOR saddle):
        if dst1 == C: if A greater B then C is C else D
        if dst1 == D: if A greater B then D is C else D
        -> s1 = vC if (vA > vB) else vD  (uses all 4 registers A, B, C, D; vC != vD always!)
      Rule 2 (parity overwrite of queried target register dst2 in {A, B}):
        if dst2 == B: if dst1 even then B is dst1 else A   -> s2 = s1 if (s1 % 2 == 0) else vA
        if dst2 == A: if dst1 even then A is dst1 else B   -> s2 = s1 if (s1 % 2 == 0) else vB
        -> s1 in {vC, vD} is ALWAYS strictly distinct from both vA and vB!
      Query:  query dst2 : -> [s1, s2] (strict 2-step autoregressive trace)
    Zero modular arithmetic; all 4 registers causally required; dynamic target register query;
    exact uniform marginal over {0..15}.
    """
    vA, vB, vC, vD = state
    cmp1 = 0  # greater (>)
    cond1 = (vA > vB)
    s1 = vC if cond1 else vD

    dst1 = 2 if rng.randrange(2) == 0 else 3  # overwrite C or D
    t1, f1 = 2, 3

    par2 = 0  # even (% 2 == 0)
    cond2 = (s1 % 2 == 0)

    if rng.randrange(2) == 0:
        dst2, t2, f2 = 1, dst1, 0  # B is dst1 else A
        s2 = s1 if cond2 else vA
    else:
        dst2, t2, f2 = 0, dst1, 1  # A is dst1 else B
        s2 = s1 if cond2 else vB

    assert vC != vD and s1 != vA and s1 != vB

    return {
        "state": state,
        "r_a": 0,
        "r_b": 1,
        "cmp1": cmp1,
        "dst1": dst1,
        "t1": t1,
        "f1": f1,
        "par2": par2,
        "dst2": dst2,
        "t2": t2,
        "f2": f2,
        "s1": s1,
        "s2": s2,
    }


def _make_varbind_prompt(
    inst: Dict[str, Any],
    pools: Dict[str, Any],
    rng: random.Random,
    n_distractors: int,
) -> List[int]:
    """
    Assemble fixed-length (47-token) INCONTEXT_VARBIND prompt with explicit readable syntax:
      - 4 active register bindings (A..D) in random order:  [reg, is, val]
      - 2 sequential conditional overwrite rules:
          Rule 1 (10 tok): [if, r_a, cmp1, r_b, then, dst1, is, t1, else, f1]
          Rule 2  (9 tok): [if, dst1, par2, then, dst2, is, t2, else, f2]
      - 4 irrelevant distractor register assignments (from E..V) inserted at 4 random slots out of 10!
    """
    regs = pools["vb_active_regs"]
    vals_tok = pools["vb_value_tokens"]
    is_tok = pools["vb_assign"]
    if_tok = pools["vb_if"]
    then_tok = pools["vb_then"]
    else_tok = pools["vb_else"]

    # 4 real register binding statements in random order
    bind_order = [0, 1, 2, 3]
    rng.shuffle(bind_order)
    real_items: List[List[int]] = [
        [regs[r], is_tok, vals_tok[inst["state"][r]]] for r in bind_order
    ]

    # Rule 1 (10 tokens) and Rule 2 (9 tokens) in strict causal order after the 4 initial bindings
    rule1_item = [
        if_tok,
        regs[inst["r_a"]],
        pools["vb_cmp_tokens"][inst["cmp1"]],
        regs[inst["r_b"]],
        then_tok,
        regs[inst["dst1"]],
        is_tok,
        regs[inst["t1"]],
        else_tok,
        regs[inst["f1"]],
    ]
    rule2_item = [
        if_tok,
        regs[inst["dst1"]],
        pools["vb_par_tokens"][inst["par2"]],
        then_tok,
        regs[inst["dst2"]],
        is_tok,
        regs[inst["t2"]],
        else_tok,
        regs[inst["f2"]],
    ]
    real_items.append(rule1_item)
    real_items.append(rule2_item)

    # 4 distractor register assignments at 4 random positions among the 10 item slots
    dist_regs = rng.sample(pools["vb_dist_regs"], n_distractors)
    n_vals = len(vals_tok)
    dist_items: List[List[int]] = [
        [dr, is_tok, vals_tok[rng.randrange(n_vals)]] for dr in dist_regs
    ]

    total_slots = len(real_items) + n_distractors
    dist_positions = set(rng.sample(range(total_slots), n_distractors))

    body: List[int] = []
    r_i = 0
    d_i = 0
    for slot in range(total_slots):
        if slot in dist_positions:
            body.extend(dist_items[d_i])
            d_i += 1
        else:
            body.extend(real_items[r_i])
            r_i += 1

    prompt = [pools["vb_prefix"]] + body + [pools["vb_query"], regs[inst["dst2"]], pools["vb_sep"]]
    assert len(prompt) == 47, f"Unexpected varbind prompt length {len(prompt)}"
    return prompt


def _generate_varbind_task_data(
    seed: int,
    p1_data: Dict[str, Any],
    pools: Dict[str, Any],
    cfg: Dict[str, Any],
    t_steps: int,
) -> Dict[str, Any]:
    import torch

    rng = random.Random(seed * 20011 + 8191)
    n_vals = cfg["vb_num_values"]
    n_dist = cfg["vb_num_distractors"]
    test_per_class = cfg["vb_test_per_class"]
    test_reserve = cfg["vb_test_state_reserve"]

    # Enumerate all 16*15*14*13 = 43,680 distinct 4-register initial states and split strictly!
    all_states = list(itertools.permutations(range(n_vals), 4))
    rng.shuffle(all_states)
    test_state_pool = all_states[:test_reserve]
    train_state_pool = all_states[test_reserve:]
    assert len(set(test_state_pool) & set(train_state_pool)) == 0, "VarBind state leakage!"

    # Build strictly balanced held-out test set (N_test = 512, exact 32/class), unique state per test item
    by_class: Dict[int, List[Dict[str, Any]]] = {c: [] for c in range(n_vals)}
    for st in test_state_pool:
        inst = _sample_varbind_instance(st, rng)
        y = inst["s2"]
        if len(by_class[y]) < test_per_class:
            by_class[y].append(inst)
        if all(len(v) == test_per_class for v in by_class.values()):
            break
    assert all(len(v) == test_per_class for v in by_class.values()), "Could not fill balanced VarBind test set!"

    test_instances: List[Dict[str, Any]] = []
    for c in range(n_vals):
        test_instances.extend(by_class[c])
    assert len(test_instances) == n_vals * test_per_class

    # Verify strict state-level disjointness between train pool and final test set
    test_used_states = {inst["state"] for inst in test_instances}
    assert len(test_used_states & set(train_state_pool)) == 0

    vals_tok = pools["vb_value_tokens"]
    test_prompts_a: List[List[int]] = []
    test_prompts_b: List[List[int]] = []
    test_target_ids: List[int] = []
    test_trace_ids: List[List[int]] = []
    test_class_labels: List[int] = []
    for inst in test_instances:
        test_prompts_a.append(_make_varbind_prompt(inst, pools, rng, n_dist))
        test_prompts_b.append(_make_varbind_prompt(inst, pools, rng, n_dist))
        test_target_ids.append(vals_tok[inst["s2"]])
        test_trace_ids.append([vals_tok[inst["s1"]], vals_tok[inst["s2"]]])
        test_class_labels.append(inst["s2"])

    bsz = cfg["p2_batch_size"]
    train_batches: List[Tuple[Any, Any]] = []
    n_train_states = len(train_state_pool)
    for _ in range(t_steps):
        b_in: List[List[int]] = []
        b_tgt: List[List[int]] = []
        for _ in range(bsz):
            st = train_state_pool[rng.randrange(n_train_states)]
            inst = _sample_varbind_instance(st, rng)
            prompt = _make_varbind_prompt(inst, pools, rng, n_dist)
            trace_toks = [vals_tok[inst["s1"]], vals_tok[inst["s2"]]]
            b_in.append(prompt + trace_toks[:-1])
            b_tgt.append(trace_toks)
        train_batches.append((torch.tensor(b_in, dtype=torch.long), torch.tensor(b_tgt, dtype=torch.long)))

    return {
        **p1_data,
        "task_name": "INCONTEXT_VARBIND",
        "p2_class_tokens": vals_tok,
        "p2_n_classes": n_vals,
        "p2_n_trace": 2,
        "p2_test_x_a": torch.tensor(test_prompts_a, dtype=torch.long),
        "p2_test_x_b": torch.tensor(test_prompts_b, dtype=torch.long),
        "p2_test_y_tok": torch.tensor(test_target_ids, dtype=torch.long),
        "p2_test_trace_tok": torch.tensor(test_trace_ids, dtype=torch.long),
        "p2_test_y_cls": test_class_labels,
        "p2_train_batches": train_batches,
        "n_p2_train_units": n_train_states,
        "n_p2_test_units": len(test_instances),
    }


# ---------------------------------------------------------------------------
# Weight Utilities, Tied-Weight Safety, Frobenius Matching, & SNP Construction
# ---------------------------------------------------------------------------

def _get_unique_named_params(model: Any) -> List[Tuple[str, Any]]:
    """Deduplicate named parameters by object id so tied weights (Qwen2.5) are never double-counted."""
    seen: set = set()
    out: List[Tuple[str, Any]] = []
    for name, p in model.named_parameters():
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            out.append((name, p))
    return out


def _check_tied_embeddings(model: Any) -> bool:
    inp = model.get_input_embeddings()
    out = model.get_output_embeddings()
    if inp is None or out is None:
        return False
    return id(inp.weight) == id(out.weight)


def _snapshot_params_cpu(model: Any) -> Dict[str, Any]:
    return {name: p.detach().cpu().clone() for name, p in _get_unique_named_params(model)}


def _load_params_from_snapshot(model: Any, snap: Dict[str, Any]) -> None:
    import torch

    with torch.no_grad():
        for name, p in _get_unique_named_params(model):
            p.copy_(snap[name].to(device=p.device, dtype=p.dtype))


def _compute_delta_norm_fro_from_cpu(model: Any, w0_cpu: Dict[str, Any]) -> float:
    """Compute exact global ||W - W^(0)||_F over all unique parameters without holding extra GPU copy."""
    import torch

    sq = 0.0
    with torch.no_grad():
        for name, p in _get_unique_named_params(model):
            if name in w0_cpu:
                w0_t = w0_cpu[name].to(device=p.device, dtype=torch.float32)
                diff = p.detach().float() - w0_t
                sq += float(torch.sum(diff * diff).item())
                del w0_t, diff
    return math.sqrt(max(0.0, sq))


def _build_norm_matched_rand_snapshot(
    w0_cpu: Dict[str, Any],
    w_p1_cpu: Dict[str, Any],
    seed: int,
    device: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Construct NORM_MATCHED_DELTA_RAND on GPU (one unique tensor at a time in float64):
    Exact Gram-Schmidt sphere-intersection projection + up to 5 post-cast fp32 refinement steps
    so BOTH ||Delta_rand_l||_F == ||Delta_l||_F AND ||W0_l + Delta_rand_l||_F == ||W_P1_l||_F
    to <= 1e-4 (targeting < 1e-5) for EVERY unique parameter tensor l (handles tied Qwen weights cleanly).
    """
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 99991 + 31337)

    w_rand_cpu: Dict[str, Any] = {}
    rand_delta_max_rel_err = 0.0
    rand_weight_max_rel_err = 0.0
    total_delta_sq = 0.0
    n_tensors_checked = 0

    with torch.no_grad():
        for name in w0_cpu.keys():
            orig_dtype = w0_cpu[name].dtype
            t0 = w0_cpu[name].to(device=device, dtype=torch.float64)
            tp1 = w_p1_cpu[name].to(device=device, dtype=torch.float64)
            delta = tp1 - t0
            d_norm = float(torch.linalg.norm(delta).item())
            w0_norm = float(torch.linalg.norm(t0).item())
            wp1_norm = float(torch.linalg.norm(tp1).item())
            total_delta_sq += d_norm * d_norm
            n_tensors_checked += 1

            if d_norm < 1e-12 or delta.numel() <= 1:
                w_rand_cpu[name] = tp1.to(orig_dtype).cpu()
                del t0, tp1, delta
                continue

            if w0_norm > 1e-12:
                w0_sq = w0_norm * w0_norm
                alpha = float(torch.sum(delta * t0).item()) / w0_sq
                delta_perp = delta - alpha * t0
                d_perp_norm = float(torch.linalg.norm(delta_perp).item())
                del delta_perp
                target_dot = alpha * w0_sq

                best_t_rand = None
                best_max_err = float("inf")

                # Try dense Gaussian first; if fp32 ULP quantization on tiny-delta/large-W0 tensors
                # (e.g. RMSNorm) stalls > 1e-5, fall back to progressively sparser random supports
                # so active entries are >> ulp(t0) while remaining isotropic & orthogonal to t0.
                n_el = delta.numel()
                support_fracs = (1.0, 0.25, 0.08, 0.02)
                for frac in support_fracs:
                    g = torch.randn(delta.shape, generator=gen, device=device, dtype=torch.float64)
                    if frac < 1.0 and n_el >= 16:
                        k_active = max(4, int(n_el * frac))
                        flat_idx = torch.randperm(n_el, generator=gen, device=device)[:k_active]
                        mask = torch.zeros(n_el, device=device, dtype=torch.float64)
                        mask[flat_idx] = 1.0
                        mask = mask.reshape(delta.shape)
                        g = g * mask
                        t0_m = t0 * mask
                        t0_m_sq = float(torch.sum(t0_m * t0_m).item())
                        if t0_m_sq > 1e-12:
                            g_alpha = float(torch.sum(g * t0_m).item()) / t0_m_sq
                            g_perp = g - g_alpha * t0_m
                        else:
                            g_perp = g
                        del mask, t0_m, flat_idx
                    else:
                        g_alpha = float(torch.sum(g * t0).item()) / w0_sq
                        g_perp = g - g_alpha * t0
                    del g

                    g_perp_norm = float(torch.linalg.norm(g_perp).item())
                    if g_perp_norm < 1e-12:
                        del g_perp
                        continue
                    base_perp = g_perp * (d_perp_norm / g_perp_norm)
                    del g_perp

                    s_perp = 1.0
                    a_par = alpha
                    t_cand = (t0 + a_par * t0 + s_perp * base_perp).to(orig_dtype)
                    for it in range(15):
                        dr_f = t_cand.to(torch.float64) - t0
                        dr_norm = float(torch.linalg.norm(dr_f).item())
                        tr_norm = float(torch.linalg.norm(t_cand.to(torch.float64)).item())
                        err_d = abs(dr_norm - d_norm) / max(d_norm, 1e-12)
                        err_w = abs(tr_norm - wp1_norm) / max(wp1_norm, 1e-12)
                        cur_max = max(err_d, err_w)
                        if cur_max < best_max_err:
                            best_max_err = cur_max
                            best_t_rand = t_cand.clone()
                        if cur_max < 1e-6:
                            del dr_f
                            break
                        cur_dot = float(torch.sum(dr_f * t0).item())
                        damp = 1.0 if it < 6 else 0.5
                        a_par += damp * (target_dot - cur_dot) / w0_sq
                        dr_perp = dr_f - (cur_dot / w0_sq) * t0
                        dr_perp_norm = float(torch.linalg.norm(dr_perp).item())
                        del dr_f, dr_perp
                        if dr_perp_norm > 1e-12 and d_perp_norm > 1e-12:
                            ratio = d_perp_norm / dr_perp_norm
                            s_perp *= (1.0 + damp * (ratio - 1.0))
                        t_cand = (t0 + a_par * t0 + s_perp * base_perp).to(orig_dtype)
                    del base_perp, t_cand
                    if best_max_err < 1e-5:
                        break
                assert best_t_rand is not None
                t_rand = best_t_rand
            else:
                g = torch.randn(delta.shape, generator=gen, device=device, dtype=torch.float64)
                g_norm = float(torch.linalg.norm(g).item())
                base_rand = g * (d_norm / max(g_norm, 1e-12))
                del g
                s_scale = 1.0
                t_rand = (t0 + s_scale * base_rand).to(orig_dtype)
                for _ in range(10):
                    dr_f = t_rand.to(torch.float64) - t0
                    dr_norm = float(torch.linalg.norm(dr_f).item())
                    del dr_f
                    if abs(dr_norm - d_norm) / max(d_norm, 1e-12) < 1e-6:
                        break
                    if dr_norm > 1e-12:
                        s_scale *= d_norm / dr_norm
                    t_rand = (t0 + s_scale * base_rand).to(orig_dtype)
                del base_rand

            dr_f = t_rand.to(torch.float64) - t0
            dr_norm = float(torch.linalg.norm(dr_f).item())
            tr_norm = float(torch.linalg.norm(t_rand.to(torch.float64)).item())
            rand_delta_max_rel_err = max(rand_delta_max_rel_err, abs(dr_norm - d_norm) / max(d_norm, 1e-12))
            rand_weight_max_rel_err = max(rand_weight_max_rel_err, abs(tr_norm - wp1_norm) / max(wp1_norm, 1e-12))

            w_rand_cpu[name] = t_rand.cpu()
            del t0, tp1, delta, t_rand, dr_f

    torch.cuda.empty_cache()
    report = {
        "n_tensors_checked": n_tensors_checked,
        "total_delta_p1_fro": math.sqrt(max(0.0, total_delta_sq)),
        "rand_delta_max_rel_err": rand_delta_max_rel_err,
        "rand_weight_max_rel_err": rand_weight_max_rel_err,
        "rand_both_under_1e4": (rand_delta_max_rel_err <= 1e-4 and rand_weight_max_rel_err <= 1e-4),
        "rand_both_under_1e5": (rand_delta_max_rel_err < 1e-5 and rand_weight_max_rel_err < 1e-5),
    }
    assert report["rand_both_under_1e4"], f"NORM_MATCHED_DELTA_RAND Frobenius error > 1e-4: {report}"
    return w_rand_cpu, report


def _build_perm_delta_snapshot(
    w0_cpu: Dict[str, Any],
    w_p1_cpu: Dict[str, Any],
    seed: int,
    device: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Construct PERM_DELTA_P1 on GPU: W0_l + permute(Delta_P1_l), preserving the EXACT elementwise
    histogram and exact delta Frobenius norm ||Delta_perm_l||_F == ||Delta_l||_F.
    """
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 88883 + 42424)

    w_perm_cpu: Dict[str, Any] = {}
    perm_delta_exact_max_rel_err = 0.0
    perm_delta_f32_max_rel_err = 0.0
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
                w_perm_cpu[name] = tp1.to(orig_dtype).cpu()
                del t0, tp1, delta
                continue

            perm_idx = torch.randperm(delta.numel(), generator=gen, device=device)
            delta_perm = delta.reshape(-1)[perm_idx].reshape(delta.shape)
            del perm_idx
            t_perm = (t0 + delta_perm).to(orig_dtype)

            dp_exact_norm = float(torch.linalg.norm(delta_perm).item())
            dp_f = t_perm.to(torch.float64) - t0
            dp_f32_norm = float(torch.linalg.norm(dp_f).item())
            tp_norm = float(torch.linalg.norm(t_perm.to(torch.float64)).item())

            perm_delta_exact_max_rel_err = max(
                perm_delta_exact_max_rel_err, abs(dp_exact_norm - d_norm) / max(d_norm, 1e-12)
            )
            perm_delta_f32_max_rel_err = max(
                perm_delta_f32_max_rel_err, abs(dp_f32_norm - d_norm) / max(d_norm, 1e-12)
            )
            perm_weight_max_rel_err = max(
                perm_weight_max_rel_err, abs(tp_norm - wp1_norm) / max(wp1_norm, 1e-12)
            )

            w_perm_cpu[name] = t_perm.cpu()
            del t0, tp1, delta, delta_perm, t_perm, dp_f

    torch.cuda.empty_cache()
    report = {
        "perm_delta_exact_max_rel_err": perm_delta_exact_max_rel_err,
        "perm_delta_f32_max_rel_err": perm_delta_f32_max_rel_err,
        "perm_weight_max_rel_err": perm_weight_max_rel_err,
        "perm_delta_under_1e4": (perm_delta_exact_max_rel_err <= 1e-4),
    }
    assert report["perm_delta_under_1e4"], f"PERM_DELTA_P1 exact delta norm error > 1e-4: {report}"
    return w_perm_cpu, report


def _build_snp_snapshot(
    w0_cpu: Dict[str, Any],
    w_src_cpu: Dict[str, Any],
    alpha: float,
    sigma: float,
    seed: int,
    device: Any,
) -> Tuple[Dict[str, Any], float]:
    """
    Construct Shrink-and-Perturb checkpoint:
      W_snp_l = W0_l + alpha * (W_src_l - W0_l) + sigma * eps_l,  eps_l ~ N(0, I).
    Uses IDENTICAL seed for MEMORIZED_P1_SNP and NORM_MATCHED_RAND_SNP so eps_l is matched
    bit-for-bit across both SNP arms!
    """
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 77773 + 555)

    w_snp_cpu: Dict[str, Any] = {}
    delta_sq = 0.0
    with torch.no_grad():
        for name in w0_cpu.keys():
            orig_dtype = w0_cpu[name].dtype
            t0 = w0_cpu[name].to(device=device, dtype=torch.float64)
            tsrc = w_src_cpu[name].to(device=device, dtype=torch.float64)
            delta = tsrc - t0
            d_norm = float(torch.linalg.norm(delta).item())
            if d_norm < 1e-12:
                w_snp_cpu[name] = tsrc.to(orig_dtype).cpu()
                del t0, tsrc, delta
                continue
            eps = torch.randn(delta.shape, generator=gen, device=device, dtype=torch.float64) * sigma
            t_snp = (t0 + alpha * delta + eps).to(orig_dtype)
            d_snp = t_snp.to(torch.float64) - t0
            delta_sq += float(torch.sum(d_snp * d_snp).item())
            w_snp_cpu[name] = t_snp.cpu()
            del t0, tsrc, delta, eps, t_snp, d_snp

    torch.cuda.empty_cache()
    return w_snp_cpu, math.sqrt(max(0.0, delta_sq))


# ---------------------------------------------------------------------------
# Evaluation, Dead-Rock Audit, Phase 1 Training, & Phase 2 Arm Runner
# ---------------------------------------------------------------------------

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
      - P1 all K=256 pairs -> full-vocab verbatim recall, 16-way recall, C_mem (bits)
      - P2 all held-out test items under View A (primary) & View B (independent distractor/order view)
        via STRICT multi-step greedy autoregressive rollout (ZERO teacher forcing!)
        -> full-vocab final acc, restricted-class acc, test CE loss, C_step_cond (bits), C_equi (bits).
    """
    import torch
    import torch.nn.functional as F
    from info_metrics import debiased_mutual_information

    model.eval()
    p1_val_ids = torch.tensor(pools["p1_value_tokens"], dtype=torch.long)
    p2_cls_ids = torch.tensor(data["p2_class_tokens"], dtype=torch.long)

    def _run_p1_eval(x_cpu: Any, y_tok_cpu: Any, batch_size: int = 256) -> Tuple[Any, float]:
        logits_chunks = []
        total_loss = 0.0
        n_total = x_cpu.shape[0]
        with torch.no_grad():
            for i in range(0, n_total, batch_size):
                xb = x_cpu[i : i + batch_size].to(device, non_blocking=True)
                yb = y_tok_cpu[i : i + batch_size].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    last_logits = model(input_ids=xb).logits[:, -1, :].float()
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

    # Strict multi-step greedy autoregressive rollout (ZERO teacher forcing!)
    n_rollout = int(data["p2_n_trace"])
    eval_bsz = 256 if data["p2_test_x_a"].shape[1] > 20 else 520

    def _run_p2_autoregressive_eval(x_prompt_cpu: Any, trace_tok_cpu: Any) -> Tuple[Any, Any, float]:
        final_logits_chunks = []
        final_pred_chunks = []
        total_loss = 0.0
        n_total = x_prompt_cpu.shape[0]
        with torch.no_grad():
            for i in range(0, n_total, eval_bsz):
                xb = x_prompt_cpu[i : i + eval_bsz].to(device, non_blocking=True)
                tb = trace_tok_cpu[i : i + eval_bsz].to(device, non_blocking=True)

                tf_in = torch.cat([xb, tb[:, :-1]], dim=1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    tf_logits = model(input_ids=tf_in).logits[:, -n_rollout:, :].float()
                loss = F.cross_entropy(tf_logits.reshape(-1, tf_logits.size(-1)), tb.reshape(-1), reduction="sum")
                total_loss += float(loss.item()) / float(n_rollout)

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

    p2_pred_a_cls = torch.argmax(p2_logits_a[:, p2_cls_ids], dim=-1).tolist()
    p2_acc_restricted = sum(int(a == b) for a, b in zip(p2_pred_a_cls, data["p2_test_y_cls"])) / float(
        len(data["p2_test_y_cls"])
    )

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
        "p2_test_acc_restricted": p2_acc_restricted,
        "p2_test_loss": p2_loss_a,
        "p2_distractor_agreement": p2_agreement,
        "c_mem_bits": float(c_mem_bits),
        "c_step_cond_bits": float(c_step_cond_bits),
        "c_equi_bits": float(c_equi_bits),
    }


def _run_dead_rock_check(
    suite_name: str,
    model_name: str,
    model: Any,
    data: Dict[str, Any],
    pools: Dict[str, Any],
    device: Any,
) -> Dict[str, Any]:
    """
    Mandatory Dead-Rock (ZeroHead) 0.0000-bit & exact-chance sanity check.
    Temporarily swaps lm_head.weight (and bias if present) with an untied all-zero parameter
    so logits == 0.0 everywhere, verifies exact 0.0000b and exact 1/16 & 1/K chance, then atomically
    restores the exact original Parameter reference (preserving tied weights bit-for-bit).
    """
    import torch
    import torch.nn as nn

    head = model.get_output_embeddings()
    assert head is not None, f"Could not locate output head on {model_name}"
    orig_w = head.weight
    orig_w_id = id(orig_w)
    orig_b = getattr(head, "bias", None)

    try:
        head.weight = nn.Parameter(torch.zeros_like(orig_w), requires_grad=False)
        if orig_b is not None:
            head.bias = nn.Parameter(torch.zeros_like(orig_b), requires_grad=False)
        res = _evaluate_model(model, data, pools, device, use_bf16=True, mi_seed=999)
    finally:
        head.weight = orig_w
        if orig_b is not None:
            head.bias = orig_b
    assert id(model.get_output_embeddings().weight) == orig_w_id, "Failed to restore original tied head weight!"

    expected_p1_chance = 1.0 / len(pools["p1_value_tokens"])
    expected_p2_chance = 1.0 / int(data["p2_n_classes"])

    passed = (
        abs(res["c_mem_bits"]) <= 1e-9
        and abs(res["c_step_cond_bits"]) <= 1e-9
        and abs(res["c_equi_bits"]) <= 1e-9
        and abs(res["p1_recall_16way"] - expected_p1_chance) <= 1e-9
        and abs(res["p2_test_acc_restricted"] - expected_p2_chance) <= 1e-9
        and res["p1_recall"] == 0.0
        and res["p2_test_acc"] == 0.0
    )
    assert passed, f"DEAD ROCK CHECK FAILED for {suite_name}: {res}"

    return {
        "label": f"{suite_name}_DeadRock_ZeroHead",
        "suite": suite_name,
        "model": model_name,
        "task": data["task_name"],
        "kind": "dead_rock",
        "is_dead_rock": True,
        "c_mem": float(res["c_mem_bits"]),
        "c_step_cond": float(res["c_step_cond_bits"]),
        "c_equi": float(res["c_equi_bits"]),
        "p1_full_vocab_acc": float(res["p1_recall"]),
        "p1_restricted_16way_acc": float(res["p1_recall_16way"]),
        "expected_p1_chance": expected_p1_chance,
        "p2_full_vocab_acc": float(res["p2_test_acc"]),
        "p2_restricted_acc": float(res["p2_test_acc_restricted"]),
        "expected_p2_chance": expected_p2_chance,
        "passed": passed,
    }


def _train_phase1_memorization(
    model: Any,
    p1_data: Dict[str, Any],
    pools: Dict[str, Any],
    p1_lr: float,
    p1_min_steps: int,
    p1_max_steps: int,
    cfg: Dict[str, Any],
    seed: int,
    device: Any,
) -> Dict[str, Any]:
    """
    Fine-tune pretrained LLM on K=256 incompressible 4-token key -> 1-token value pairs
    (AdamW, wd=0.0, bf16 autocast + fp32 master weights) until P1_recall >= 0.99 & P1_loss <= 0.02.
    """
    import torch
    import torch.nn.functional as F
    from info_metrics import debiased_mutual_information

    model.train()
    betas = tuple(cfg["p2_betas"])
    unique_params = [p for _, p in _get_unique_named_params(model)]
    opt = torch.optim.AdamW(unique_params, lr=p1_lr, betas=betas, weight_decay=0.0)
    rng = random.Random(seed * 313 + 7)
    n_pairs = p1_data["p1_x"].shape[0]
    bsz = cfg["p1_batch_size"]
    indices = list(range(n_pairs))

    p1_x_gpu = p1_data["p1_x"].to(device)
    p1_y_gpu = p1_data["p1_y_tok"].to(device)
    p1_val_ids = torch.tensor(pools["p1_value_tokens"], dtype=torch.long)

    steps_run = 0
    for step in range(1, p1_max_steps + 1):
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
            logits = model(input_ids=xb).logits[:, -1, :].float()
            loss = F.cross_entropy(logits, yb)
        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"NaN/Inf in Phase 1 training at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unique_params, cfg["p2_grad_clip"])
        opt.step()

        if step >= p1_min_steps and (step % 5 == 0 or step == p1_max_steps):
            model.eval()
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    p1_out = model(input_ids=p1_x_gpu).logits[:, -1, :].float()
                p1_l = float(F.cross_entropy(p1_out, p1_y_gpu).item())
                p1_r = float((torch.argmax(p1_out, dim=-1) == p1_y_gpu).float().mean().item())
            model.train()
            if p1_r >= cfg["p1_target_recall"] and p1_l <= cfg["p1_target_loss"]:
                break

    # Final P1 verification
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            p1_logits = model(input_ids=p1_x_gpu).logits[:, -1, :].float()
        final_loss = float(F.cross_entropy(p1_logits, p1_y_gpu).item())
        pred_full = torch.argmax(p1_logits, dim=-1).cpu()
        final_recall = float((pred_full == p1_data["p1_y_tok"]).float().mean().item())
        pred_16 = torch.argmax(p1_logits.cpu()[:, p1_val_ids], dim=-1).tolist()
        final_recall_16 = sum(int(a == b) for a, b in zip(pred_16, p1_data["p1_y_cls"])) / float(len(p1_data["p1_y_cls"]))
        c_mem = debiased_mutual_information(p1_data["p1_y_cls"], pred_full.tolist(), n_perm=30, seed=seed * 100 + steps_run)

    del opt
    torch.cuda.empty_cache()

    assert final_recall >= 0.98, f"Phase 1 failed to lock >= 0.98 recall (got {final_recall:.4f}, loss={final_loss:.4f})"
    return {
        "p1_lr": p1_lr,
        "p1_steps_run": steps_run,
        "p1_final_recall": final_recall,
        "p1_final_recall_16way": final_recall_16,
        "p1_final_loss": final_loss,
        "p1_final_c_mem_bits": float(c_mem),
    }


def _run_phase2_arm(
    arm_name: str,
    model: Any,
    w0_cpu: Dict[str, Any],
    data: Dict[str, Any],
    pools: Dict[str, Any],
    cfg: Dict[str, Any],
    p2_lr: float,
    t_steps: int,
    seed: int,
    device: Any,
    eval_every: Optional[int] = None,
) -> Dict[str, Any]:
    """Fine-tune a single arm on the EXACT shared pre-baked P2 training batches."""
    import torch
    import torch.nn.functional as F

    ev_every = eval_every if eval_every is not None else cfg["p2_eval_every"]
    unique_params = [p for _, p in _get_unique_named_params(model) if p.requires_grad]
    betas = tuple(cfg["p2_betas"])
    opt = torch.optim.AdamW(unique_params, lr=p2_lr, betas=betas, weight_decay=0.0)

    history: List[Dict[str, Any]] = []
    ev0 = _evaluate_model(model, data, pools, device, use_bf16=True, mi_seed=seed * 1000)
    ev0["step"] = 0
    ev0["train_loss"] = None
    ev0["delta_w_fro"] = _compute_delta_norm_fro_from_cpu(model, w0_cpu)
    history.append(ev0)

    t0 = time.perf_counter()
    model.train()
    warmup_steps = int(cfg["p2_warmup_steps"])
    n_trace = int(data["p2_n_trace"])
    last_train_loss = 0.0

    for step in range(1, t_steps + 1):
        cur_lr = p2_lr * (float(step) / float(warmup_steps)) if (warmup_steps > 0 and step <= warmup_steps) else p2_lr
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
            raise RuntimeError(f"NaN/Inf in Phase 2 task={data['task_name']} arm={arm_name} seed={seed} step={step}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(unique_params, cfg["p2_grad_clip"])
        opt.step()
        last_train_loss = float(loss.item())

        if step % ev_every == 0 or step == t_steps:
            ev = _evaluate_model(model, data, pools, device, use_bf16=True, mi_seed=seed * 1000 + step)
            ev["step"] = step
            ev["train_loss"] = last_train_loss
            ev["delta_w_fro"] = _compute_delta_norm_fro_from_cpu(model, w0_cpu)
            history.append(ev)
            model.train()

    elapsed_s = time.perf_counter() - t0
    del opt
    torch.cuda.empty_cache()

    summary = compute_curve_summary(history, t_steps=t_steps, threshold=0.80)
    return {
        "arm": arm_name,
        "p2_lr": p2_lr,
        "t_steps": t_steps,
        "elapsed_sec": elapsed_s,
        "history": history,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Modal Remote GPU Functions (MANDATORY GUARDS: A100-40GB, timeout=1200, retries=0)
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=1200,
    retries=0,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_smoke_test_remote(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Mandatory Smoke Test on DISJOINT seed=999 ONLY:
      1. Cache Qwen/Qwen2.5-0.5B & EleutherAI/pythia-160m.
      2. Run Dead-Rock (ZeroHead) 0.0000-bit & exact-chance checks on ALL 3 suites.
      3. Verify P1 memorization (>= 0.98) & exact Frobenius norm matching (<= 1e-4) on BOTH models.
      4. Tune/verify PRETRAINED_BASE LR convergence (>= 0.85, middle third of T_steps) on disjoint
         seed=999 ONLY for:
           - Qwen2.5-0.5B D13_STATE (lr in [5e-5, 1e-4], T=200)
           - Qwen2.5-0.5B INCONTEXT_VARBIND (lr in [5e-5, 1e-4], T=200)
           - Pythia-160m D13_STATE (lr in [1e-4, 1.5e-4], T=320)
      5. Verify zero NaNs and exact step-0 P1 recalls across all 6 arms (20-step stability check).
    """
    _gpu_setup_environment()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    smoke_seed = int(cfg["smoke_seed"])
    print(f"[SMOKE] GPU={gpu_name} | PyTorch={torch.__version__} | Disjoint seed={smoke_seed}", flush=True)

    dead_rock_checks: List[Dict[str, Any]] = []
    lr_curves: Dict[str, Any] = {}
    p1_and_norm_checks: Dict[str, Any] = {}
    arm6_sanity: Dict[str, Any] = {}

    # ================= PART 1: Qwen/Qwen2.5-0.5B (G5_1A + G5_1B) =================
    qwen_name = cfg["qwen_model"]
    print(f"\n[SMOKE] Loading {qwen_name}...", flush=True)
    q_tok = AutoTokenizer.from_pretrained(qwen_name, cache_dir="/hf_cache")
    if q_tok.pad_token is None:
        q_tok.pad_token = q_tok.eos_token
    q_model = AutoModelForCausalLM.from_pretrained(
        qwen_name, dtype=torch.float32, cache_dir="/hf_cache"
    ).to(device)
    q_tied = _check_tied_embeddings(q_model)
    q_n_params = sum(p.numel() for _, p in _get_unique_named_params(q_model))
    q_pools = _build_verified_token_pools(q_tok, cfg, include_varbind=True, prefer_digit_d13=False)
    print(
        f"[SMOKE] Qwen loaded: unique_params={q_n_params:,} tied={q_tied} "
        f"d13_mode={q_pools['d13_state_mode']} vb_mode={q_pools['vb_value_mode']}",
        flush=True,
    )

    _seed_everything(smoke_seed)
    q_p1 = _generate_p1_dataset(smoke_seed, q_pools, cfg)
    q_d13 = _generate_d13_task_data(smoke_seed, q_p1, q_pools, cfg, t_steps=cfg["qwen_d13_steps"])
    q_vb = _generate_varbind_task_data(smoke_seed, q_p1, q_pools, cfg, t_steps=cfg["qwen_vb_steps"])

    # Dead-Rock checks for G5_1A and G5_1B
    dr_1a = _run_dead_rock_check(SUITE_G5_1A, qwen_name, q_model, q_d13, q_pools, device)
    dr_1b = _run_dead_rock_check(SUITE_G5_1B, qwen_name, q_model, q_vb, q_pools, device)
    dead_rock_checks.extend([dr_1a, dr_1b])
    print(f"[SMOKE] Dead-Rock G5_1A PASS={dr_1a['passed']} | G5_1B PASS={dr_1b['passed']}", flush=True)

    q_w0_cpu = _snapshot_params_cpu(q_model)

    # LR convergence sweep on PRETRAINED_BASE ONLY (disjoint seed=999!)
    lr_curves[SUITE_G5_1A] = {}
    for cand_lr in (5.0e-5, 1.0e-4):
        _seed_everything(smoke_seed * 10 + 1)
        _load_params_from_snapshot(q_model, q_w0_cpu)
        res = _run_phase2_arm(
            "PRETRAINED_BASE", q_model, q_w0_cpu, q_d13, q_pools, cfg,
            p2_lr=cand_lr, t_steps=cfg["qwen_d13_steps"], seed=smoke_seed, device=device, eval_every=20,
        )
        curve = [(h["step"], round(h["p2_test_acc"], 4)) for h in res["history"]]
        lr_curves[SUITE_G5_1A][str(cand_lr)] = {"summary": res["summary"], "curve": curve, "elapsed_sec": res["elapsed_sec"]}
        print(
            f"[SMOKE] Qwen D13 BASE lr={cand_lr:.1e}: final={res['summary']['final_p2_acc']:.3f} "
            f"st80={res['summary']['steps_to_80']:.0f} eAUC={res['summary']['early_auc_50pct']:.3f} "
            f"fAUC={res['summary']['full_auc']:.3f} ({res['elapsed_sec']:.1f}s) curve={curve}",
            flush=True,
        )

    lr_curves[SUITE_G5_1B] = {}
    for cand_lr in (5.0e-5, 1.0e-4):
        _seed_everything(smoke_seed * 10 + 2)
        _load_params_from_snapshot(q_model, q_w0_cpu)
        res = _run_phase2_arm(
            "PRETRAINED_BASE", q_model, q_w0_cpu, q_vb, q_pools, cfg,
            p2_lr=cand_lr, t_steps=cfg["qwen_vb_steps"], seed=smoke_seed, device=device, eval_every=20,
        )
        curve = [(h["step"], round(h["p2_test_acc"], 4)) for h in res["history"]]
        lr_curves[SUITE_G5_1B][str(cand_lr)] = {"summary": res["summary"], "curve": curve, "elapsed_sec": res["elapsed_sec"]}
        print(
            f"[SMOKE] Qwen VARBIND BASE lr={cand_lr:.1e}: final={res['summary']['final_p2_acc']:.3f} "
            f"st80={res['summary']['steps_to_80']:.0f} eAUC={res['summary']['early_auc_50pct']:.3f} "
            f"fAUC={res['summary']['full_auc']:.3f} ({res['elapsed_sec']:.1f}s) curve={curve}",
            flush=True,
        )

    # P1 memorization + Frobenius norm matching + 20-step all-6-arm NaN check on Qwen
    _seed_everything(smoke_seed)
    _load_params_from_snapshot(q_model, q_w0_cpu)
    t_p1 = time.perf_counter()
    q_p1_info = _train_phase1_memorization(
        q_model, q_p1, q_pools,
        p1_lr=cfg["qwen_p1_lr"],
        p1_min_steps=cfg["qwen_p1_min_steps"],
        p1_max_steps=cfg["qwen_p1_max_steps"],
        cfg=cfg, seed=smoke_seed, device=device,
    )
    q_p1_info["elapsed_sec"] = time.perf_counter() - t_p1
    q_wp1_cpu = _snapshot_params_cpu(q_model)
    q_wrand_cpu, q_rand_rep = _build_norm_matched_rand_snapshot(q_w0_cpu, q_wp1_cpu, smoke_seed, device)
    q_wperm_cpu, q_perm_rep = _build_perm_delta_snapshot(q_w0_cpu, q_wp1_cpu, smoke_seed, device)
    q_wsnp_p1_cpu, q_snp_p1_fro = _build_snp_snapshot(
        q_w0_cpu, q_wp1_cpu, cfg["snp_alpha"], cfg["snp_sigma"], smoke_seed, device
    )
    q_wsnp_rand_cpu, q_snp_rand_fro = _build_snp_snapshot(
        q_w0_cpu, q_wrand_cpu, cfg["snp_alpha"], cfg["snp_sigma"], smoke_seed, device
    )
    q_norm_rep = {
        **q_rand_rep,
        **q_perm_rep,
        "tied_embeddings": q_tied,
        "unique_params": q_n_params,
        "snp_p1_delta_fro": q_snp_p1_fro,
        "snp_rand_delta_fro": q_snp_rand_fro,
    }
    p1_and_norm_checks[qwen_name] = {"phase1": q_p1_info, "norm_report": q_norm_rep}
    print(
        f"[SMOKE] Qwen P1 recall={q_p1_info['p1_final_recall']:.4f} steps={q_p1_info['p1_steps_run']} "
        f"||dW||={q_norm_rep['total_delta_p1_fro']:.2f} "
        f"rand_err=({q_norm_rep['rand_delta_max_rel_err']:.2e}, {q_norm_rep['rand_weight_max_rel_err']:.2e}) "
        f"perm_err=({q_norm_rep['perm_delta_exact_max_rel_err']:.2e}, {q_norm_rep['perm_delta_f32_max_rel_err']:.2e}) "
        f"snp_fro=({q_snp_p1_fro:.2f}, {q_snp_rand_fro:.2f})",
        flush=True,
    )

    q_snaps = {
        "PRETRAINED_BASE": q_w0_cpu,
        "MEMORIZED_P1": q_wp1_cpu,
        "NORM_MATCHED_DELTA_RAND": q_wrand_cpu,
        "PERM_DELTA_P1": q_wperm_cpu,
        "MEMORIZED_P1_SNP": q_wsnp_p1_cpu,
        "NORM_MATCHED_RAND_SNP": q_wsnp_rand_cpu,
    }
    arm6_sanity[qwen_name] = {}
    for arm_name, snap in q_snaps.items():
        _load_params_from_snapshot(q_model, snap)
        r_a = _run_phase2_arm(
            arm_name, q_model, q_w0_cpu, q_d13, q_pools, cfg,
            p2_lr=5.0e-5, t_steps=20, seed=smoke_seed, device=device, eval_every=20,
        )
        _load_params_from_snapshot(q_model, snap)
        r_b = _run_phase2_arm(
            arm_name, q_model, q_w0_cpu, q_vb, q_pools, cfg,
            p2_lr=5.0e-5, t_steps=20, seed=smoke_seed, device=device, eval_every=20,
        )
        arm6_sanity[qwen_name][arm_name] = {
            "p1_init": r_a["summary"]["p1_recall_init"],
            "p1_16way_init": r_a["summary"]["p1_recall_16way_init"],
            "delta_fro_step0": r_a["summary"]["delta_w_fro_step0"],
            "d13_step0": r_a["summary"]["p2_acc_step0"],
            "d13_step20": r_a["summary"]["final_p2_acc"],
            "vb_step0": r_b["summary"]["p2_acc_step0"],
            "vb_step20": r_b["summary"]["final_p2_acc"],
        }
        print(
            f"[SMOKE] Qwen 20-step {arm_name:24s} | P1_init={r_a['summary']['p1_recall_init']:.3f} "
            f"(16w={r_a['summary']['p1_recall_16way_init']:.3f}) ||dW||={r_a['summary']['delta_w_fro_step0']:.2f} | "
            f"D13: {r_a['summary']['p2_acc_step0']:.3f}->{r_a['summary']['final_p2_acc']:.3f} | "
            f"VB: {r_b['summary']['p2_acc_step0']:.3f}->{r_b['summary']['final_p2_acc']:.3f}",
            flush=True,
        )

    del q_model, q_w0_cpu, q_wp1_cpu, q_wrand_cpu, q_wperm_cpu, q_wsnp_p1_cpu, q_wsnp_rand_cpu, q_snaps
    gc.collect()
    torch.cuda.empty_cache()

    # ================= PART 2: EleutherAI/pythia-160m (G5_3, T=320) =================
    pythia_name = cfg["pythia_model"]
    print(f"\n[SMOKE] Loading {pythia_name}...", flush=True)
    p_tok = AutoTokenizer.from_pretrained(pythia_name, cache_dir="/hf_cache")
    if p_tok.pad_token is None:
        p_tok.pad_token = p_tok.eos_token
    p_model = AutoModelForCausalLM.from_pretrained(
        pythia_name, dtype=torch.float32, cache_dir="/hf_cache"
    ).to(device)
    p_tied = _check_tied_embeddings(p_model)
    p_n_params = sum(p.numel() for _, p in _get_unique_named_params(p_model))
    p_pools = _build_verified_token_pools(p_tok, cfg, include_varbind=False, prefer_digit_d13=True)

    _seed_everything(smoke_seed)
    p_p1 = _generate_p1_dataset(smoke_seed, p_pools, cfg)
    p_d13 = _generate_d13_task_data(smoke_seed, p_p1, p_pools, cfg, t_steps=cfg["pythia_d13_steps"])

    dr_3 = _run_dead_rock_check(SUITE_G5_3, pythia_name, p_model, p_d13, p_pools, device)
    dead_rock_checks.append(dr_3)
    print(f"[SMOKE] Dead-Rock G5_3 PASS={dr_3['passed']}", flush=True)

    p_w0_cpu = _snapshot_params_cpu(p_model)

    lr_curves[SUITE_G5_3] = {}
    for cand_lr in (1.0e-4, 1.5e-4):
        _seed_everything(smoke_seed * 10 + 3)
        _load_params_from_snapshot(p_model, p_w0_cpu)
        res = _run_phase2_arm(
            "PRETRAINED_BASE", p_model, p_w0_cpu, p_d13, p_pools, cfg,
            p2_lr=cand_lr, t_steps=cfg["pythia_d13_steps"], seed=smoke_seed, device=device, eval_every=20,
        )
        curve = [(h["step"], round(h["p2_test_acc"], 4)) for h in res["history"]]
        lr_curves[SUITE_G5_3][str(cand_lr)] = {"summary": res["summary"], "curve": curve, "elapsed_sec": res["elapsed_sec"]}
        print(
            f"[SMOKE] Pythia-160M D13 BASE T={cfg['pythia_d13_steps']} lr={cand_lr:.1e}: "
            f"final={res['summary']['final_p2_acc']:.3f} st80={res['summary']['steps_to_80']:.0f} "
            f"eAUC={res['summary']['early_auc_50pct']:.3f} fAUC={res['summary']['full_auc']:.3f} "
            f"({res['elapsed_sec']:.1f}s) curve={curve}",
            flush=True,
        )

    _seed_everything(smoke_seed)
    _load_params_from_snapshot(p_model, p_w0_cpu)
    t_p1 = time.perf_counter()
    p_p1_info = _train_phase1_memorization(
        p_model, p_p1, p_pools,
        p1_lr=cfg["pythia_p1_lr"],
        p1_min_steps=cfg["pythia_p1_min_steps"],
        p1_max_steps=cfg["pythia_p1_max_steps"],
        cfg=cfg, seed=smoke_seed, device=device,
    )
    p_p1_info["elapsed_sec"] = time.perf_counter() - t_p1
    p_wp1_cpu = _snapshot_params_cpu(p_model)
    p_wrand_cpu, p_rand_rep = _build_norm_matched_rand_snapshot(p_w0_cpu, p_wp1_cpu, smoke_seed, device)
    p_wperm_cpu, p_perm_rep = _build_perm_delta_snapshot(p_w0_cpu, p_wp1_cpu, smoke_seed, device)
    p_wsnp_p1_cpu, p_snp_p1_fro = _build_snp_snapshot(
        p_w0_cpu, p_wp1_cpu, cfg["snp_alpha"], cfg["snp_sigma"], smoke_seed, device
    )
    p_wsnp_rand_cpu, p_snp_rand_fro = _build_snp_snapshot(
        p_w0_cpu, p_wrand_cpu, cfg["snp_alpha"], cfg["snp_sigma"], smoke_seed, device
    )
    p_norm_rep = {
        **p_rand_rep,
        **p_perm_rep,
        "tied_embeddings": p_tied,
        "unique_params": p_n_params,
        "snp_p1_delta_fro": p_snp_p1_fro,
        "snp_rand_delta_fro": p_snp_rand_fro,
    }
    p1_and_norm_checks[pythia_name] = {"phase1": p_p1_info, "norm_report": p_norm_rep}
    print(
        f"[SMOKE] Pythia P1 recall={p_p1_info['p1_final_recall']:.4f} steps={p_p1_info['p1_steps_run']} "
        f"||dW||={p_norm_rep['total_delta_p1_fro']:.2f} "
        f"rand_err=({p_norm_rep['rand_delta_max_rel_err']:.2e}, {p_norm_rep['rand_weight_max_rel_err']:.2e}) "
        f"perm_err=({p_norm_rep['perm_delta_exact_max_rel_err']:.2e}, {p_norm_rep['perm_delta_f32_max_rel_err']:.2e}) "
        f"snp_fro=({p_snp_p1_fro:.2f}, {p_snp_rand_fro:.2f})",
        flush=True,
    )

    p_snaps = {
        "PRETRAINED_BASE": p_w0_cpu,
        "MEMORIZED_P1": p_wp1_cpu,
        "NORM_MATCHED_DELTA_RAND": p_wrand_cpu,
        "PERM_DELTA_P1": p_wperm_cpu,
        "MEMORIZED_P1_SNP": p_wsnp_p1_cpu,
        "NORM_MATCHED_RAND_SNP": p_wsnp_rand_cpu,
    }
    arm6_sanity[pythia_name] = {}
    for arm_name, snap in p_snaps.items():
        _load_params_from_snapshot(p_model, snap)
        r_p = _run_phase2_arm(
            arm_name, p_model, p_w0_cpu, p_d13, p_pools, cfg,
            p2_lr=1.0e-4, t_steps=20, seed=smoke_seed, device=device, eval_every=20,
        )
        arm6_sanity[pythia_name][arm_name] = {
            "p1_init": r_p["summary"]["p1_recall_init"],
            "p1_16way_init": r_p["summary"]["p1_recall_16way_init"],
            "delta_fro_step0": r_p["summary"]["delta_w_fro_step0"],
            "d13_step0": r_p["summary"]["p2_acc_step0"],
            "d13_step20": r_p["summary"]["final_p2_acc"],
        }

    hf_cache_vol.commit()
    total_sec = time.perf_counter() - t_start
    return {
        "mode": "smoke",
        "smoke_seed": smoke_seed,
        "gpu_name": gpu_name,
        "wall_clock_sec": total_sec,
        "estimated_usd": total_sec * A100_40GB_USD_PER_SEC,
        "config": cfg,
        "token_pool_modes": {
            "qwen_d13_state_mode": q_pools["d13_state_mode"],
            "qwen_vb_value_mode": q_pools["vb_value_mode"],
            "pythia_d13_state_mode": p_pools["d13_state_mode"],
        },
        "dead_rock_checks": dead_rock_checks,
        "lr_curves_base_seed999": lr_curves,
        "p1_and_norm_checks": p1_and_norm_checks,
        "arm6_20step_sanity": arm6_sanity,
    }


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=1200,
    retries=0,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_smoke_qwen_calib_remote(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fast Qwen2.5-0.5B calibration smoke on DISJOINT seed=999 ONLY:
      - Verifies Dead-Rock (ZeroHead) on updated explicit-syntax INCONTEXT_VARBIND
      - Checks PRETRAINED_BASE convergence curves across gentle LLM LRs on D13_STATE & INCONTEXT_VARBIND.
    """
    _gpu_setup_environment()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda")
    smoke_seed = int(cfg["smoke_seed"])
    qwen_name = cfg["qwen_model"]

    q_tok = AutoTokenizer.from_pretrained(qwen_name, cache_dir="/hf_cache")
    if q_tok.pad_token is None:
        q_tok.pad_token = q_tok.eos_token
    q_model = AutoModelForCausalLM.from_pretrained(
        qwen_name, dtype=torch.float32, cache_dir="/hf_cache"
    ).to(device)
    q_pools = _build_verified_token_pools(q_tok, cfg, include_varbind=True, prefer_digit_d13=False)

    _seed_everything(smoke_seed)
    q_p1 = _generate_p1_dataset(smoke_seed, q_pools, cfg)
    q_d13 = _generate_d13_task_data(smoke_seed, q_p1, q_pools, cfg, t_steps=200)
    q_vb = _generate_varbind_task_data(smoke_seed, q_p1, q_pools, cfg, t_steps=200)

    dr_1b = _run_dead_rock_check(SUITE_G5_1B, qwen_name, q_model, q_vb, q_pools, device)
    print(f"[CALIB] Dead-Rock G5_1B (explicit syntax) PASS={dr_1b['passed']}", flush=True)

    q_w0_cpu = _snapshot_params_cpu(q_model)

    curves: Dict[str, Any] = {SUITE_G5_1B: {}}
    for cand_lr in (1.5e-5, 3.0e-5, 5.0e-5):
        _seed_everything(smoke_seed * 10 + 2)
        _load_params_from_snapshot(q_model, q_w0_cpu)
        res = _run_phase2_arm(
            "PRETRAINED_BASE", q_model, q_w0_cpu, q_vb, q_pools, cfg,
            p2_lr=cand_lr, t_steps=200, seed=smoke_seed, device=device, eval_every=20,
        )
        curve = [(h["step"], round(h["p2_test_acc"], 4)) for h in res["history"]]
        curves[SUITE_G5_1B][str(cand_lr)] = {"summary": res["summary"], "curve": curve, "elapsed_sec": res["elapsed_sec"]}
        print(
            f"[CALIB] Qwen VARBIND BASE T=200 lr={cand_lr:.1e}: final={res['summary']['final_p2_acc']:.3f} "
            f"st80={res['summary']['steps_to_80']:.0f} eAUC={res['summary']['early_auc_50pct']:.3f} "
            f"fAUC={res['summary']['full_auc']:.3f} ({res['elapsed_sec']:.1f}s) curve={curve}",
            flush=True,
        )

    total_sec = time.perf_counter() - t_start
    return {
        "mode": "smoke_qwen",
        "smoke_seed": smoke_seed,
        "wall_clock_sec": total_sec,
        "estimated_usd": total_sec * A100_40GB_USD_PER_SEC,
        "dead_rock_1b": dr_1b,
        "lr_curves": curves,
    }


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=1200,
    retries=0,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_g5_1_qwen_seed_remote(seed: int, cfg: Dict[str, Any], run_dead_rock: bool = False) -> Dict[str, Any]:
    """
    Execute 1 complete paired seed for G5_1 (Qwen/Qwen2.5-0.5B):
      - Shared Phase 1 static memorization (>= 0.98 recall)
      - Exact matched 6 arms (BASE, P1, RAND, PERM, P1_SNP, RAND_SNP)
      - Evaluated independently on BOTH G5_1A (D13_STATE) and G5_1B (INCONTEXT_VARBIND)
        from the EXACT SAME starting checkpoint per arm!
    Memory-efficient snapshot scheduling keeps <= 3 CPU weight snapshots resident at once.
    """
    _gpu_setup_environment()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    model_name = cfg["qwen_model"]
    print(f"[G5_1 seed={seed}] GPU={gpu_name} | Loading {model_name}...", flush=True)

    tok = AutoTokenizer.from_pretrained(model_name, cache_dir="/hf_cache")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, cache_dir="/hf_cache"
    ).to(device)
    tied = _check_tied_embeddings(model)
    n_params = sum(p.numel() for _, p in _get_unique_named_params(model))
    pools = _build_verified_token_pools(tok, cfg, include_varbind=True, prefer_digit_d13=False)

    _seed_everything(seed)
    p1_data = _generate_p1_dataset(seed, pools, cfg)
    data_1a = _generate_d13_task_data(seed, p1_data, pools, cfg, t_steps=cfg["qwen_d13_steps"])
    data_1b = _generate_varbind_task_data(seed, p1_data, pools, cfg, t_steps=cfg["qwen_vb_steps"])

    dead_rocks: List[Dict[str, Any]] = []
    if run_dead_rock:
        dr_1a = _run_dead_rock_check(SUITE_G5_1A, model_name, model, data_1a, pools, device)
        dr_1b = _run_dead_rock_check(SUITE_G5_1B, model_name, model, data_1b, pools, device)
        dead_rocks.extend([dr_1a, dr_1b])
        print(
            f"[G5_1 seed={seed}] DEAD-ROCK 1A PASS={dr_1a['passed']} | 1B PASS={dr_1b['passed']}",
            flush=True,
        )

    w0_cpu = _snapshot_params_cpu(model)

    # Shared Phase 1 Memorization Lock-In
    _seed_everything(seed)
    t_p1 = time.perf_counter()
    p1_info = _train_phase1_memorization(
        model, p1_data, pools,
        p1_lr=cfg["qwen_p1_lr"],
        p1_min_steps=cfg["qwen_p1_min_steps"],
        p1_max_steps=cfg["qwen_p1_max_steps"],
        cfg=cfg, seed=seed, device=device,
    )
    p1_info["elapsed_sec"] = time.perf_counter() - t_p1
    w_p1_cpu = _snapshot_params_cpu(model)
    print(
        f"[G5_1 seed={seed}] P1 locked: recall={p1_info['p1_final_recall']:.4f} "
        f"loss={p1_info['p1_final_loss']:.4f} steps={p1_info['p1_steps_run']} ({p1_info['elapsed_sec']:.1f}s)",
        flush=True,
    )

    arms_1a: Dict[str, Any] = {}
    arms_1b: Dict[str, Any] = {}

    def _run_both_tasks(arm_name: str, snap_cpu: Dict[str, Any]) -> None:
        arm_idx = ARM_NAMES.index(arm_name)
        _seed_everything(seed * 100 + arm_idx)
        _load_params_from_snapshot(model, snap_cpu)
        res_a = _run_phase2_arm(
            arm_name, model, w0_cpu, data_1a, pools, cfg,
            p2_lr=cfg["qwen_d13_lr"], t_steps=cfg["qwen_d13_steps"], seed=seed, device=device,
        )
        arms_1a[arm_name] = res_a

        _seed_everything(seed * 100 + arm_idx + 50)
        _load_params_from_snapshot(model, snap_cpu)
        res_b = _run_phase2_arm(
            arm_name, model, w0_cpu, data_1b, pools, cfg,
            p2_lr=cfg["qwen_vb_lr"], t_steps=cfg["qwen_vb_steps"], seed=seed, device=device,
        )
        arms_1b[arm_name] = res_b

        sa, sb = res_a["summary"], res_b["summary"]
        print(
            f"  [Qwen s={seed}] {arm_name:24s} | "
            f"D13: {sa['p2_acc_step0']:.2f}->{sa['final_p2_acc']:.3f} eAUC={sa['early_auc_50pct']:.3f} "
            f"fAUC={sa['full_auc']:.3f} st80={sa['steps_to_80']:3.0f} | "
            f"VB: {sb['p2_acc_step0']:.2f}->{sb['final_p2_acc']:.3f} eAUC={sb['early_auc_50pct']:.3f} "
            f"fAUC={sb['full_auc']:.3f} st80={sb['steps_to_80']:3.0f} | "
            f"P1_init={sa['p1_recall_init']:.3f}",
            flush=True,
        )

    # 1. PRETRAINED_BASE
    _run_both_tasks("PRETRAINED_BASE", w0_cpu)

    # 2. MEMORIZED_P1
    _run_both_tasks("MEMORIZED_P1", w_p1_cpu)

    # 3. NORM_MATCHED_DELTA_RAND + 6. NORM_MATCHED_RAND_SNP (then free w_rand_cpu!)
    w_rand_cpu, rand_rep = _build_norm_matched_rand_snapshot(w0_cpu, w_p1_cpu, seed, device)
    _run_both_tasks("NORM_MATCHED_DELTA_RAND", w_rand_cpu)

    w_snp_rand_cpu, snp_rand_fro = _build_snp_snapshot(
        w0_cpu, w_rand_cpu, cfg["snp_alpha"], cfg["snp_sigma"], seed, device
    )
    del w_rand_cpu
    gc.collect()
    _run_both_tasks("NORM_MATCHED_RAND_SNP", w_snp_rand_cpu)
    del w_snp_rand_cpu
    gc.collect()

    # 4. PERM_DELTA_P1
    w_perm_cpu, perm_rep = _build_perm_delta_snapshot(w0_cpu, w_p1_cpu, seed, device)
    _run_both_tasks("PERM_DELTA_P1", w_perm_cpu)
    del w_perm_cpu
    gc.collect()

    # 5. MEMORIZED_P1_SNP
    w_snp_p1_cpu, snp_p1_fro = _build_snp_snapshot(
        w0_cpu, w_p1_cpu, cfg["snp_alpha"], cfg["snp_sigma"], seed, device
    )
    del w_p1_cpu
    gc.collect()
    _run_both_tasks("MEMORIZED_P1_SNP", w_snp_p1_cpu)
    del w_snp_p1_cpu
    gc.collect()

    norm_report = {
        **rand_rep,
        **perm_rep,
        "tied_embeddings": tied,
        "unique_params": n_params,
        "snp_p1_delta_fro": snp_p1_fro,
        "snp_rand_delta_fro": snp_rand_fro,
    }

    wall_sec = time.perf_counter() - t_start
    print(f"[G5_1 seed={seed}] DONE in {wall_sec:.1f}s (est ${wall_sec * A100_40GB_USD_PER_SEC:.4f})", flush=True)
    return {
        "seed": seed,
        "model": model_name,
        "n_params": n_params,
        "tied_embeddings": tied,
        "token_pool_modes": {
            "d13_state_mode": pools["d13_state_mode"],
            "vb_value_mode": pools["vb_value_mode"],
        },
        "gpu_name": gpu_name,
        "wall_clock_sec": wall_sec,
        "estimated_usd": wall_sec * A100_40GB_USD_PER_SEC,
        "dead_rock_checks": dead_rocks,
        "phase1": p1_info,
        "norm_match_check": norm_report,
        "suite_1a": {
            "model": model_name,
            "task": "D13_STATE",
            "seed": seed,
            "n_p2_train_units": data_1a["n_p2_train_units"],
            "n_p2_test_units": data_1a["n_p2_test_units"],
            "phase1": p1_info,
            "norm_match_check": norm_report,
            "arms": arms_1a,
        },
        "suite_1b": {
            "model": model_name,
            "task": "INCONTEXT_VARBIND",
            "seed": seed,
            "n_p2_train_units": data_1b["n_p2_train_units"],
            "n_p2_test_units": data_1b["n_p2_test_units"],
            "phase1": p1_info,
            "norm_match_check": norm_report,
            "arms": arms_1b,
        },
    }


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=1200,
    retries=0,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_g5_3_pythia_seed_remote(seed: int, cfg: Dict[str, Any], run_dead_rock: bool = False) -> Dict[str, Any]:
    """
    Execute 1 complete paired seed for G5_3 (EleutherAI/pythia-160m, Converged T_steps = 320):
      - Exact Gate 4 P1 static memorization (>= 0.98 recall)
      - Exact matched 6 arms (BASE, P1, RAND, PERM, P1_SNP, RAND_SNP)
      - D13_STATE extended to T_steps = 320.
    """
    _gpu_setup_environment()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    model_name = cfg["pythia_model"]
    print(f"[G5_3 seed={seed}] GPU={gpu_name} | Loading {model_name}...", flush=True)

    tok = AutoTokenizer.from_pretrained(model_name, cache_dir="/hf_cache")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, cache_dir="/hf_cache"
    ).to(device)
    tied = _check_tied_embeddings(model)
    n_params = sum(p.numel() for _, p in _get_unique_named_params(model))
    pools = _build_verified_token_pools(tok, cfg, include_varbind=False, prefer_digit_d13=True)

    _seed_everything(seed)
    p1_data = _generate_p1_dataset(seed, pools, cfg)
    data_d13 = _generate_d13_task_data(seed, p1_data, pools, cfg, t_steps=cfg["pythia_d13_steps"])

    dead_rocks: List[Dict[str, Any]] = []
    if run_dead_rock:
        dr = _run_dead_rock_check(SUITE_G5_3, model_name, model, data_d13, pools, device)
        dead_rocks.append(dr)
        print(f"[G5_3 seed={seed}] DEAD-ROCK PASS={dr['passed']}", flush=True)

    w0_cpu = _snapshot_params_cpu(model)

    _seed_everything(seed)
    t_p1 = time.perf_counter()
    p1_info = _train_phase1_memorization(
        model, p1_data, pools,
        p1_lr=cfg["pythia_p1_lr"],
        p1_min_steps=cfg["pythia_p1_min_steps"],
        p1_max_steps=cfg["pythia_p1_max_steps"],
        cfg=cfg, seed=seed, device=device,
    )
    p1_info["elapsed_sec"] = time.perf_counter() - t_p1
    w_p1_cpu = _snapshot_params_cpu(model)
    print(
        f"[G5_3 seed={seed}] P1 locked: recall={p1_info['p1_final_recall']:.4f} "
        f"loss={p1_info['p1_final_loss']:.4f} steps={p1_info['p1_steps_run']} ({p1_info['elapsed_sec']:.1f}s)",
        flush=True,
    )

    arms_res: Dict[str, Any] = {}

    def _run_arm(arm_name: str, snap_cpu: Dict[str, Any]) -> None:
        arm_idx = ARM_NAMES.index(arm_name)
        _seed_everything(seed * 100 + arm_idx)
        _load_params_from_snapshot(model, snap_cpu)
        res = _run_phase2_arm(
            arm_name, model, w0_cpu, data_d13, pools, cfg,
            p2_lr=cfg["pythia_d13_lr"], t_steps=cfg["pythia_d13_steps"], seed=seed, device=device,
        )
        arms_res[arm_name] = res
        s = res["summary"]
        print(
            f"  [Pythia s={seed}] {arm_name:24s} | "
            f"P2: {s['p2_acc_step0']:.2f}->{s['final_p2_acc']:.3f} eAUC={s['early_auc_50pct']:.3f} "
            f"fAUC={s['full_auc']:.3f} st80={s['steps_to_80']:3.0f} | "
            f"P1: {s['p1_recall_init']:.3f}->{s['p1_recall_final']:.3f} | "
            f"C_step={s['c_step_cond_final']:.2f} C_equi={s['c_equi_final']:.2f} ({res['elapsed_sec']:.1f}s)",
            flush=True,
        )

    _run_arm("PRETRAINED_BASE", w0_cpu)
    _run_arm("MEMORIZED_P1", w_p1_cpu)

    w_rand_cpu, rand_rep = _build_norm_matched_rand_snapshot(w0_cpu, w_p1_cpu, seed, device)
    _run_arm("NORM_MATCHED_DELTA_RAND", w_rand_cpu)

    w_snp_rand_cpu, snp_rand_fro = _build_snp_snapshot(
        w0_cpu, w_rand_cpu, cfg["snp_alpha"], cfg["snp_sigma"], seed, device
    )
    del w_rand_cpu
    gc.collect()
    _run_arm("NORM_MATCHED_RAND_SNP", w_snp_rand_cpu)
    del w_snp_rand_cpu
    gc.collect()

    w_perm_cpu, perm_rep = _build_perm_delta_snapshot(w0_cpu, w_p1_cpu, seed, device)
    _run_arm("PERM_DELTA_P1", w_perm_cpu)
    del w_perm_cpu
    gc.collect()

    w_snp_p1_cpu, snp_p1_fro = _build_snp_snapshot(
        w0_cpu, w_p1_cpu, cfg["snp_alpha"], cfg["snp_sigma"], seed, device
    )
    del w_p1_cpu
    gc.collect()
    _run_arm("MEMORIZED_P1_SNP", w_snp_p1_cpu)
    del w_snp_p1_cpu
    gc.collect()

    norm_report = {
        **rand_rep,
        **perm_rep,
        "tied_embeddings": tied,
        "unique_params": n_params,
        "snp_p1_delta_fro": snp_p1_fro,
        "snp_rand_delta_fro": snp_rand_fro,
    }

    wall_sec = time.perf_counter() - t_start
    print(f"[G5_3 seed={seed}] DONE in {wall_sec:.1f}s (est ${wall_sec * A100_40GB_USD_PER_SEC:.4f})", flush=True)
    return {
        "seed": seed,
        "model": model_name,
        "n_params": n_params,
        "tied_embeddings": tied,
        "token_pool_modes": {"d13_state_mode": pools["d13_state_mode"]},
        "gpu_name": gpu_name,
        "wall_clock_sec": wall_sec,
        "estimated_usd": wall_sec * A100_40GB_USD_PER_SEC,
        "dead_rock_checks": dead_rocks,
        "suite_3": {
            "model": model_name,
            "task": "D13_STATE",
            "seed": seed,
            "n_p2_train_units": data_d13["n_p2_train_units"],
            "n_p2_test_units": data_d13["n_p2_test_units"],
            "phase1": p1_info,
            "norm_match_check": norm_report,
            "arms": arms_res,
        },
    }


# ---------------------------------------------------------------------------
# Summary Markdown Renderer
# ---------------------------------------------------------------------------

def _render_summary_markdown(results: Dict[str, Any]) -> str:
    lines: List[str] = []
    cfg = results["config"]
    rt = results["runtime"]

    lines.append("# Project Cartography — Gate 5 Workstreams `G5-1` (`Qwen/Qwen2.5-0.5B` Multi-Task) & `G5-3` (`EleutherAI/pythia-160m` Converged `T=320`)")
    lines.append("")
    lines.append(f"- **Timestamp (UTC)**: `{results['timestamp_utc']}`")
    lines.append(f"- **Division**: `div4_neural` (Frontier Neural & AI Substrates)")
    lines.append(f"- **Hardware**: Modal `A100-40GB` (`{rt['gpu_name']}`, PyTorch bf16 autocast + fp32 master weights/AdamW `wd=0.0`, `timeout=1200`, `retries=0`)")
    lines.append(f"- **Total Modal GPU-Seconds**: `{rt['total_gpu_wall_clock_sec']:.2f}s` (`{rt['total_gpu_wall_clock_sec']/60.0:.2f} GPU-min`) | **Estimated USD Cost**: `${rt['total_estimated_usd']:.3f}` (at `$2.10/hr` A100-40GB)")
    lines.append(f"- **Paired Seeds**: `{cfg['seeds']}` (`N = {len(cfg['seeds'])}` per suite; tuning performed exclusively on disjoint `seed = {cfg['smoke_seed']}`)")
    lines.append(f"- **Matched 6 Arms**: `PRETRAINED_BASE`, `MEMORIZED_P1`, `NORM_MATCHED_DELTA_RAND`, `PERM_DELTA_P1`, `MEMORIZED_P1_SNP` (`alpha={cfg['snp_alpha']}, sigma={cfg['snp_sigma']}`), `NORM_MATCHED_RAND_SNP` (`alpha={cfg['snp_alpha']}, sigma={cfg['snp_sigma']}`, bit-matched `eps`)")
    lines.append("")

    # Section 0: Dead-Rock & Frobenius Norm Audit
    lines.append("## 0. Mandatory Dead-Rock (`ZeroHead`) & Exact Layerwise Frobenius Norm-Matching Audit")
    lines.append("")
    lines.append("| Suite | Model | Task | `C_mem` (b) | `C_step_cond` (b) | `C_equi` (b) | `P1` 16-way | `P2` Restricted | Full-Vocab | Status |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for dr in results["dead_rock_checks"]:
        lines.append(
            f"| `{dr['suite']}` | `{dr['model']}` | `{dr['task']}` | `{dr['c_mem']:.4f}` | `{dr['c_step_cond']:.4f}` | "
            f"`{dr['c_equi']:.4f}` | `{dr['p1_restricted_16way_acc']:.4f}` (exp `{dr['expected_p1_chance']:.4f}`) | "
            f"`{dr['p2_restricted_acc']:.4f}` (exp `{dr['expected_p2_chance']:.4f}`) | "
            f"`{dr['p1_full_vocab_acc']:.4f}` / `{dr['p2_full_vocab_acc']:.4f}` | **{'PASS' if dr['passed'] else 'FAIL'}** |"
        )
    lines.append("")

    lines.append("| Model | Tied Emb | Unique Params | Max `RAND` `||Delta||_F` Err | Max `RAND` `||W||_F` Err | Max `PERM` Exact `||Delta||_F` Err | Max `PERM` f32 `||Delta||_F` Err | Mean `||Delta_P1||_F` | Mean `||Delta_SNP||_F` (P1 / Rand) | Status |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for mlabel, nm in results["norm_match_summary"].items():
        ok = nm["all_rand_under_1e4"] and nm["all_perm_delta_under_1e4"]
        lines.append(
            f"| `{mlabel}` | `{nm['tied_embeddings']}` | `{nm['unique_params']:,}` | "
            f"`{nm['max_rand_delta_rel_err']:.2e}` | `{nm['max_rand_weight_rel_err']:.2e}` | "
            f"`{nm['max_perm_delta_exact_rel_err']:.2e}` | `{nm['max_perm_delta_f32_rel_err']:.2e}` | "
            f"`{nm['mean_delta_p1_fro']:.2f}` | `{nm['mean_snp_p1_fro']:.2f}` / `{nm['mean_snp_rand_fro']:.2f}` | "
            f"**{'PASS' if ok else 'FAIL'}** |"
        )
    lines.append("")

    # Per-Suite Sections
    comp_rows = [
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
    ]

    for idx, skey in enumerate(SUITE_KEYS, start=1):
        sdata = results["suites"][skey]
        lines.append(
            f"## {idx}. `{skey}` (`{sdata['model']}` | `{sdata['task']}` | `T_steps = {sdata['t_steps']}` | `lr = {sdata['p2_lr']}` | `N = {len(sdata['seed_runs'])}`)"
        )
        lines.append("")
        lines.append("| Arm | Early AUC (50%) | Full AUC | Steps-to-0.80 | Hit `>=0.80` | Final `P2` Acc | `C_step` (b) | `C_equi` (b) | `P1` Init | `P1` @`P2>=0.8` | `P1` Final | `||dW||_F` `0->T` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ARM_NAMES:
            ag = sdata["arm_aggregates"][arm]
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

        pc = sdata["paired_comparisons"]
        lines.append(f"### `{skey}` Exact Paired Permutation Tests (`2^5 = 32` Exact Sign-Flips)")
        lines.append("")
        lines.append("| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for ckey, m in comp_rows:
            st = pc[ckey][m]
            lines.append(
                f"| `{ckey}` | `{m}` | {st['mean_a']:.4f} | {st['mean_b']:.4f} | "
                f"{st['mean_diff']:+.4f} | {st['cohen_dz']:+.2f} | "
                f"{st['p_less']:.5f} | {st['p_greater']:.5f} | {st['p_two_sided']:.5f} |"
            )
        lines.append("")

    # Pooled Cross-Suite Summaries
    lines.append("## 4. Pooled Exact Paired Permutation Tests")
    lines.append("")
    for pool_name, pcomp in results["pooled_comparisons"].items():
        n_samp = pcomp["MEMORIZED_P1_vs_PRETRAINED_BASE"]["full_auc"]["n"]
        n_flips = pcomp["MEMORIZED_P1_vs_PRETRAINED_BASE"]["full_auc"]["n_flips"]
        lines.append(f"### `{pool_name}` (`N = {n_samp}`, `2^{n_samp} = {n_flips}` Exact Sign-Flips)")
        lines.append("")
        lines.append("| Comparison | Metric | Mean A | Mean B | Mean Diff (A-B) | Cohen `d_z` | `p_less` | `p_greater` | `p_two_sided` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for ckey, m in comp_rows:
            st = pcomp[ckey][m]
            lines.append(
                f"| `{ckey}` | `{m}` | {st['mean_a']:.4f} | {st['mean_b']:.4f} | "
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
    smoke: bool = False,
    mode: str = "full",
    qwen_d13_lr: float = DEFAULT_CONFIG["qwen_d13_lr"],
    qwen_d13_steps: int = DEFAULT_CONFIG["qwen_d13_steps"],
    qwen_vb_lr: float = DEFAULT_CONFIG["qwen_vb_lr"],
    qwen_vb_steps: int = DEFAULT_CONFIG["qwen_vb_steps"],
    pythia_d13_lr: float = DEFAULT_CONFIG["pythia_d13_lr"],
    pythia_d13_steps: int = DEFAULT_CONFIG["pythia_d13_steps"],
    qwen_p1_lr: float = DEFAULT_CONFIG["qwen_p1_lr"],
    pythia_p1_lr: float = DEFAULT_CONFIG["pythia_p1_lr"],
) -> None:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["qwen_d13_lr"] = float(qwen_d13_lr)
    cfg["qwen_d13_steps"] = int(qwen_d13_steps)
    cfg["qwen_vb_lr"] = float(qwen_vb_lr)
    cfg["qwen_vb_steps"] = int(qwen_vb_steps)
    cfg["pythia_d13_lr"] = float(pythia_d13_lr)
    cfg["pythia_d13_steps"] = int(pythia_d13_steps)
    cfg["qwen_p1_lr"] = float(qwen_p1_lr)
    cfg["pythia_p1_lr"] = float(pythia_p1_lr)

    run_mode = "smoke" if smoke else mode
    if run_mode == "smoke":
        print("=== Running MANDATORY Gate 5 Modal GPU Smoke Test (Disjoint seed=999, A100-40GB, timeout=1200, retries=0) ===", flush=True)
        res = run_smoke_test_remote.remote(cfg)
        SMOKE_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(SMOKE_JSON_PATH, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, sort_keys=True, allow_nan=False)
        print(
            f"\n=== SMOKE TEST COMPLETE: {res['wall_clock_sec']:.2f}s GPU "
            f"(est ${res['estimated_usd']:.4f}) -> {SMOKE_JSON_PATH} ===",
            flush=True,
        )
        for dr in res["dead_rock_checks"]:
            print(
                f"  DEAD-ROCK {dr['suite']}: PASS={dr['passed']} "
                f"C_mem={dr['c_mem']:.4f} C_step={dr['c_step_cond']:.4f} C_equi={dr['c_equi']:.4f} "
                f"P1_16w={dr['p1_restricted_16way_acc']:.4f} P2_res={dr['p2_restricted_acc']:.4f}",
                flush=True,
            )
        for skey, lrmap in res["lr_curves_base_seed999"].items():
            print(f"\n  LR CHECK {skey} (PRETRAINED_BASE, seed=999):", flush=True)
            for lrs, info in lrmap.items():
                s = info["summary"]
                print(
                    f"    lr={lrs}: final={s['final_p2_acc']:.3f} best={s['best_p2_acc']:.3f} "
                    f"st80={s['steps_to_80']:.0f} eAUC={s['early_auc_50pct']:.3f} fAUC={s['full_auc']:.3f} "
                    f"({info['elapsed_sec']:.1f}s) | curve={info['curve']}",
                    flush=True,
                )
        for mname, info in res["p1_and_norm_checks"].items():
            nm = info["norm_report"]
            p1 = info["phase1"]
            print(
                f"\n  P1 & NORM {mname}: recall={p1['p1_final_recall']:.4f} loss={p1['p1_final_loss']:.4f} "
                f"steps={p1['p1_steps_run']} | ||dW||={nm['total_delta_p1_fro']:.2f} "
                f"rand_err=({nm['rand_delta_max_rel_err']:.2e}, {nm['rand_weight_max_rel_err']:.2e}) "
                f"perm_err=({nm['perm_delta_exact_max_rel_err']:.2e}, {nm['perm_delta_f32_max_rel_err']:.2e})",
                flush=True,
            )
        return

    if run_mode == "smoke_qwen":
        print("=== Running Fast Qwen2.5-0.5B Calibration Smoke (Disjoint seed=999, A100-40GB, timeout=1200, retries=0) ===", flush=True)
        res = run_smoke_qwen_calib_remote.remote(cfg)
        calib_path = SCRIPT_DIR / "g5_smoke_qwen_calib.json"
        with open(calib_path, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, sort_keys=True, allow_nan=False)
        print(
            f"\n=== QWEN CALIB COMPLETE: {res['wall_clock_sec']:.2f}s GPU "
            f"(est ${res['estimated_usd']:.4f}) -> {calib_path} ===",
            flush=True,
        )
        for skey, lrmap in res["lr_curves"].items():
            print(f"\n  LR CALIB {skey} (PRETRAINED_BASE, seed=999):", flush=True)
            for lrs, info in lrmap.items():
                s = info["summary"]
                print(
                    f"    lr={lrs}: final={s['final_p2_acc']:.3f} best={s['best_p2_acc']:.3f} "
                    f"st80={s['steps_to_80']:.0f} eAUC={s['early_auc_50pct']:.3f} fAUC={s['full_auc']:.3f} "
                    f"({info['elapsed_sec']:.1f}s) | curve={info['curve']}",
                    flush=True,
                )
        return

    if run_mode != "full":
        raise ValueError(f"Unsupported mode: {run_mode!r} (expected 'smoke', 'smoke_qwen', or 'full')")

    print(
        "=== Running FULL Gate 5 Sweep in Parallel across Modal A100-40GB Containers ===\n"
        f"  G5_1 (Qwen2.5-0.5B): D13 lr={cfg['qwen_d13_lr']} T={cfg['qwen_d13_steps']} | "
        f"VARBIND lr={cfg['qwen_vb_lr']} T={cfg['qwen_vb_steps']} | P1 lr={cfg['qwen_p1_lr']}\n"
        f"  G5_3 (Pythia-160M):  D13 lr={cfg['pythia_d13_lr']} T={cfg['pythia_d13_steps']} | P1 lr={cfg['pythia_p1_lr']}\n"
        f"  Paired seeds: {cfg['seeds']}",
        flush=True,
    )

    t_wall0 = time.perf_counter()
    qwen_handles = [
        run_g5_1_qwen_seed_remote.spawn(seed, cfg, run_dead_rock=(idx == 0))
        for idx, seed in enumerate(cfg["seeds"])
    ]
    pythia_handles = [
        run_g5_3_pythia_seed_remote.spawn(seed, cfg, run_dead_rock=(idx == 0))
        for idx, seed in enumerate(cfg["seeds"])
    ]

    qwen_outputs = [h.get() for h in qwen_handles]
    pythia_outputs = [h.get() for h in pythia_handles]
    client_wall_sec = time.perf_counter() - t_wall0

    dead_rock_checks: List[Dict[str, Any]] = []
    for qo in qwen_outputs:
        dead_rock_checks.extend(qo["dead_rock_checks"])
    for po in pythia_outputs:
        dead_rock_checks.extend(po["dead_rock_checks"])

    runs_1a = [qo["suite_1a"] for qo in qwen_outputs]
    runs_1b = [qo["suite_1b"] for qo in qwen_outputs]
    runs_3 = [po["suite_3"] for po in pythia_outputs]

    qwen_gpu_sec = sum(float(qo["wall_clock_sec"]) for qo in qwen_outputs)
    pythia_gpu_sec = sum(float(po["wall_clock_sec"]) for po in pythia_outputs)
    total_gpu_sec = qwen_gpu_sec + pythia_gpu_sec
    gpu_name = qwen_outputs[0]["gpu_name"]

    def _summarize_norms(outputs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
        nms = [o[key]["norm_match_check"] for o in outputs]
        return {
            "tied_embeddings": bool(nms[0]["tied_embeddings"]),
            "unique_params": int(nms[0]["unique_params"]),
            "max_rand_delta_rel_err": max(x["rand_delta_max_rel_err"] for x in nms),
            "max_rand_weight_rel_err": max(x["rand_weight_max_rel_err"] for x in nms),
            "max_perm_delta_exact_rel_err": max(x["perm_delta_exact_max_rel_err"] for x in nms),
            "max_perm_delta_f32_rel_err": max(x["perm_delta_f32_max_rel_err"] for x in nms),
            "max_perm_weight_rel_err": max(x["perm_weight_max_rel_err"] for x in nms),
            "mean_delta_p1_fro": sum(x["total_delta_p1_fro"] for x in nms) / len(nms),
            "mean_snp_p1_fro": sum(x["snp_p1_delta_fro"] for x in nms) / len(nms),
            "mean_snp_rand_fro": sum(x["snp_rand_delta_fro"] for x in nms) / len(nms),
            "all_rand_under_1e4": all(x["rand_both_under_1e4"] for x in nms),
            "all_rand_under_1e5": all(x["rand_both_under_1e5"] for x in nms),
            "all_perm_delta_under_1e4": all(x["perm_delta_under_1e4"] for x in nms),
        }

    norm_match_summary = {
        cfg["qwen_model"]: _summarize_norms(qwen_outputs, "suite_1a"),
        cfg["pythia_model"]: _summarize_norms(pythia_outputs, "suite_3"),
    }

    suites = {
        SUITE_G5_1A: {
            "model": cfg["qwen_model"],
            "task": "D13_STATE",
            "t_steps": cfg["qwen_d13_steps"],
            "p2_lr": cfg["qwen_d13_lr"],
            "token_pool_mode": qwen_outputs[0]["token_pool_modes"]["d13_state_mode"],
            "arm_aggregates": compute_arm_aggregates(runs_1a),
            "paired_comparisons": compute_pairwise_comparisons(runs_1a),
            "seed_runs": runs_1a,
        },
        SUITE_G5_1B: {
            "model": cfg["qwen_model"],
            "task": "INCONTEXT_VARBIND",
            "t_steps": cfg["qwen_vb_steps"],
            "p2_lr": cfg["qwen_vb_lr"],
            "token_pool_mode": qwen_outputs[0]["token_pool_modes"]["vb_value_mode"],
            "arm_aggregates": compute_arm_aggregates(runs_1b),
            "paired_comparisons": compute_pairwise_comparisons(runs_1b),
            "seed_runs": runs_1b,
        },
        SUITE_G5_3: {
            "model": cfg["pythia_model"],
            "task": "D13_STATE",
            "t_steps": cfg["pythia_d13_steps"],
            "p2_lr": cfg["pythia_d13_lr"],
            "token_pool_mode": pythia_outputs[0]["token_pool_modes"]["d13_state_mode"],
            "arm_aggregates": compute_arm_aggregates(runs_3),
            "paired_comparisons": compute_pairwise_comparisons(runs_3),
            "seed_runs": runs_3,
        },
    }

    pooled_comparisons = {
        "POOLED_G5_1_QWEN_MULTITASK_N10": compute_pairwise_comparisons(runs_1a + runs_1b),
        "POOLED_D13_CROSS_ARCH_QWEN_PYTHIA_N10": compute_pairwise_comparisons(runs_1a + runs_3),
        "POOLED_ALL_3_SUITES_N15": compute_pairwise_comparisons(runs_1a + runs_1b + runs_3),
    }

    full_payload: Dict[str, Any] = {
        "workstream": "G5_1_QWEN05B_MULTITASK_AND_G5_3_PYTHIA160M_T320",
        "division": "div4_neural",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": cfg,
        "runtime": {
            "gpu_name": gpu_name,
            "client_wall_clock_sec": client_wall_sec,
            "qwen_per_seed_gpu_sec": {str(o["seed"]): o["wall_clock_sec"] for o in qwen_outputs},
            "pythia_per_seed_gpu_sec": {str(o["seed"]): o["wall_clock_sec"] for o in pythia_outputs},
            "qwen_total_gpu_sec": qwen_gpu_sec,
            "pythia_total_gpu_sec": pythia_gpu_sec,
            "total_gpu_wall_clock_sec": total_gpu_sec,
            "a100_40gb_usd_per_sec": A100_40GB_USD_PER_SEC,
            "qwen_estimated_usd": qwen_gpu_sec * A100_40GB_USD_PER_SEC,
            "pythia_estimated_usd": pythia_gpu_sec * A100_40GB_USD_PER_SEC,
            "total_estimated_usd": total_gpu_sec * A100_40GB_USD_PER_SEC,
        },
        "dead_rock_checks": dead_rock_checks,
        "norm_match_summary": norm_match_summary,
        "suites": suites,
        "pooled_comparisons": pooled_comparisons,
    }

    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(full_payload, fh, indent=2, sort_keys=True, allow_nan=False)

    summary_md = _render_summary_markdown(full_payload)
    with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as fh:
        fh.write(summary_md)

    print(
        f"\n=== FULL GATE 5 SWEEP COMPLETE ===\n"
        f"  Client Wall-Clock: {client_wall_sec:.1f}s\n"
        f"  Total Modal GPU:   {total_gpu_sec:.1f}s (Qwen={qwen_gpu_sec:.1f}s, Pythia={pythia_gpu_sec:.1f}s)\n"
        f"  Estimated USD:     ${total_gpu_sec * A100_40GB_USD_PER_SEC:.4f}\n"
        f"  JSON: {RESULTS_JSON_PATH}\n"
        f"  MD:   {SUMMARY_MD_PATH}",
        flush=True,
    )
