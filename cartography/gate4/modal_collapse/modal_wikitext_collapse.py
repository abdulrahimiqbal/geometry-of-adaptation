#!/usr/bin/env python3
"""
Project Cartography — Gate 4 Workstream G4-5 (Division IV: Frontier Neural & AI Substrates)
Direct Open-Weight gpt2 (124M) Recursive Model Collapse on Real HuggingFace WikiText-2 (G = 0..5)
on Modal GPU (NVIDIA L4).

Zero synthetic twins:
  - Real open-weight pretrained model: gpt2 (GPT2LMHeadModel, 124M parameters)
  - Real open-source dataset: HuggingFace Salesforce/wikitext (wikitext-2-raw-v1)
  - Deterministic SHA-256 provenance of exact tokenized train (512 x 128 = 65,536 tokens)
    and strictly disjoint test (256 x 128 = 32,768 tokens) corpora.
  - Mandatory Dead-Rock 0.000-bit & exact uniform-chance (PPL = 50,257.0) check on
    zeroed-output-head gpt2 (compatible with oracle_bus.audit_dead_rocks).
  - Size-matched untrained random-weight gpt2 (124M) null baseline.
  - Recursive fine-tuning chain G = 0..5 across N = 3 independent seeds [101, 202, 303]:
      * G = 0 (shared per seed): Fine-tune fresh pretrained gpt2 on 512 real WikiText-2 blocks
        (3 epochs, lr = 5e-5, AdamW).
      * Arm A (ANCHOR_0PCT): 100% recursive synthetic (512 sequences generated from model g-1
        using fixed 16-token prefixes -> fine-tune fresh pretrained gpt2 base for 3 epochs).
      * Arm B (ANCHOR_10PCT): 90% synthetic from model g-1 + 10% (51 of 512) genuine original
        WikiText-2 anchor blocks -> fine-tune fresh pretrained gpt2 base for 3 epochs.
      * Optional Arm C (ANCHOR_25PCT): 75% synthetic + 25% (128 of 512) genuine original
        WikiText-2 anchor blocks.

Safety guardrails on EVERY @app.function:
  gpu="L4", timeout=900, retries=0.

Usage:
  Smoke check first (~30-60s, ~$0.01):
    /Users/rahim/Downloads/control-leverage-probe/.venv_modal/bin/modal run \
        cartography/gate4/modal_collapse/modal_wikitext_collapse.py --mode smoke

  Full 3-seed G=0..5 sweep:
    /Users/rahim/Downloads/control-leverage-probe/.venv_modal/bin/modal run \
        cartography/gate4/modal_collapse/modal_wikitext_collapse.py --mode full
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

# ---------------------------------------------------------------------------
# Paths & Modal Infrastructure (MANDATORY GUARDS: gpu="L4", timeout=900, retries=0)
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2] if len(SCRIPT_DIR.parents) >= 3 else SCRIPT_DIR
INFO_METRICS_LOCAL = REPO_ROOT / "info_metrics.py"

RESULTS_JSON_PATH = SCRIPT_DIR / "wikitext_collapse_results.json"
SUMMARY_MD_PATH = SCRIPT_DIR / "wikitext_collapse_summary.md"
SMOKE_JSON_PATH = SCRIPT_DIR / "smoke_wikitext_collapse.json"

# Modal NVIDIA L4 list price: $0.80/hr
L4_USD_PER_HR = 0.80
L4_USD_PER_SEC = L4_USD_PER_HR / 3600.0

app = modal.App("g4-5-wikitext-model-collapse")
hf_cache_vol = modal.Volume.from_name("g4-llm-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3.0",
        "transformers>=4.44.0",
        "datasets>=2.20.0",
        "numpy>=1.26.0",
        "huggingface_hub>=0.24.0",
    )
    .add_local_file(str(INFO_METRICS_LOCAL), remote_path="/root/info_metrics.py")
)

# ---------------------------------------------------------------------------
# Default Experimental Configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_name": "gpt2",
    "dataset_name": "Salesforce/wikitext",
    "dataset_config": "wikitext-2-raw-v1",
    "n_train_blocks": 512,
    "n_test_blocks": 256,
    "seq_len": 128,
    "prompt_len": 16,
    "n_generations": 5,  # G = 0, 1, 2, 3, 4, 5
    "seeds": [101, 202, 303],
    "arms": [
        {"name": "ANCHOR_0PCT", "anchor_frac": 0.0},
        {"name": "ANCHOR_10PCT", "anchor_frac": 0.10},
    ],
    # Fine-tuning hyperparameters (identical across all arms and generations)
    "epochs": 3,
    "lr": 5.0e-5,
    "batch_size": 16,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "betas": [0.9, 0.999],
    "mask_prefix_loss": False,
    # Autoregressive generation hyperparameters
    "sampling_mode": "nucleus",  # "nucleus" or "beam"
    "temperature": 0.85,
    "top_p": 0.92,
    "num_beams": 5,
    "gen_batch_size": 128,
    "eval_batch_size": 64,
}


# ---------------------------------------------------------------------------
# Deterministic Helpers & Pure-Python Statistics
# ---------------------------------------------------------------------------

def _gpu_setup_environment() -> None:
    os.environ["HF_HOME"] = "/hf_cache"
    os.environ["HF_DATASETS_CACHE"] = "/hf_cache/datasets"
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


def _sha256_int32_array(arr: Any) -> str:
    import numpy as np

    a = np.ascontiguousarray(arr, dtype="<i4")
    return hashlib.sha256(a.tobytes()).hexdigest()


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "sem": 0.0, "min": 0.0, "max": 0.0}
    m = sum(vals) / n
    if n > 1:
        var = sum((x - m) ** 2 for x in vals) / (n - 1)
        sd = math.sqrt(max(0.0, var))
    else:
        sd = 0.0
    return {
        "n": n,
        "mean": float(m),
        "std": float(sd),
        "sem": float(sd / math.sqrt(n)),
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def _student_t_cdf(t_val: float, df: int) -> float:
    """Exact Student-t CDF for integer df >= 1 (closed form for df=1,2; high-accuracy Simpson for df>=3)."""
    if df <= 0:
        raise ValueError(f"df must be >= 1, got {df}")
    if math.isnan(t_val):
        return float("nan")
    if math.isinf(t_val):
        return 1.0 if t_val > 0 else 0.0
    if df == 1:
        return 0.5 + math.atan(t_val) / math.pi
    if df == 2:
        return 0.5 + t_val / (2.0 * math.sqrt(t_val * t_val + 2.0))

    # Numerical integration of symmetric PDF from 0 to |t_val|
    x = abs(t_val)
    if x == 0.0:
        return 0.5
    log_c = (
        math.lgamma(0.5 * (df + 1))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )
    c = math.exp(log_c)

    def _pdf(u: float) -> float:
        return c * ((1.0 + (u * u) / df) ** (-0.5 * (df + 1)))

    n_steps = 2000
    h = x / n_steps
    s = _pdf(0.0) + _pdf(x)
    for i in range(1, n_steps):
        u = i * h
        s += (4.0 if i % 2 == 1 else 2.0) * _pdf(u)
    integral = s * h / 3.0
    cdf = 0.5 + integral if t_val >= 0.0 else 0.5 - integral
    return max(0.0, min(1.0, cdf))


def _paired_ttest(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    """Paired t-test on diffs d_i = a_i - b_i."""
    assert len(a) == len(b) and len(a) >= 2
    n = len(a)
    diffs = [float(x - y) for x, y in zip(a, b)]
    m = sum(diffs) / n
    var = sum((d - m) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(max(0.0, var))
    se = sd / math.sqrt(n)
    if se <= 1e-15:
        t_stat = 0.0 if abs(m) <= 1e-15 else (1e9 if m > 0 else -1e9)
        dz = 0.0 if abs(m) <= 1e-15 else (1e9 if m > 0 else -1e9)
    else:
        t_stat = m / se
        dz = m / sd
    df = n - 1
    cdf = _student_t_cdf(t_stat, df)
    p_less = cdf
    p_greater = 1.0 - cdf
    p_two_sided = min(1.0, 2.0 * min(p_less, p_greater))
    return {
        "n": n,
        "df": df,
        "mean_a": float(sum(a) / n),
        "mean_b": float(sum(b) / n),
        "mean_diff": float(m),
        "std_diff": float(sd),
        "cohen_dz": float(dz),
        "t_stat": float(t_stat),
        "p_less": float(p_less),
        "p_greater": float(p_greater),
        "p_two_sided": float(p_two_sided),
        "per_seed_diffs": diffs,
    }


def fit_eigen_copy_fidelity(generations: Sequence[int], ppls: Sequence[float]) -> Dict[str, Any]:
    """
    Direct Eigen Copy-Fidelity Exponential Fit:
        F(G) = PPL(0) / PPL(G) = exp(-mu_eff * G)
    Exact closed-form OLS on y_G = ln(F(G)) through the origin:
        mu_eff = - sum(G * ln F(G)) / sum(G^2)
    Returns mu_eff, mu_eff_bits_per_gen, R2_log (centered), R2_log_origin (uncentered),
    R2_linear (in F(G) space), RMSEs, observed F(G), and predicted F_hat(G).
    """
    assert len(generations) == len(ppls) and len(generations) >= 2
    assert generations[0] == 0 and ppls[0] > 0.0
    ppl0 = float(ppls[0])
    gs = [int(g) for g in generations]
    f_obs = [ppl0 / float(p) for p in ppls]
    y_obs = [math.log(f) for f in f_obs]

    denom = sum(g * g for g in gs)
    mu_eff = -sum(g * y for g, y in zip(gs, y_obs)) / float(denom)

    y_hat = [-mu_eff * g for g in gs]
    f_hat = [math.exp(yh) for yh in y_hat]

    # Log-space R^2 (centered standard R^2 and uncentered through-origin R^2)
    y_mean = sum(y_obs) / len(y_obs)
    sse_log = sum((y - yh) ** 2 for y, yh in zip(y_obs, y_hat))
    sst_log = sum((y - y_mean) ** 2 for y in y_obs)
    sst_log_origin = sum(y * y for y in y_obs)
    r2_log = 1.0 - (sse_log / sst_log) if sst_log > 1e-15 else 0.0
    r2_log_origin = 1.0 - (sse_log / sst_log_origin) if sst_log_origin > 1e-15 else 0.0

    # Linear fidelity F(G)-space R^2
    f_mean = sum(f_obs) / len(f_obs)
    sse_lin = sum((f - fh) ** 2 for f, fh in zip(f_obs, f_hat))
    sst_lin = sum((f - f_mean) ** 2 for f in f_obs)
    r2_lin = 1.0 - (sse_lin / sst_lin) if sst_lin > 1e-15 else 0.0

    return {
        "generations": gs,
        "mu_eff": float(mu_eff),
        "mu_eff_bits_per_gen": float(mu_eff / math.log(2.0)),
        "r2_log": float(r2_log),
        "r2_log_origin": float(r2_log_origin),
        "r2_linear": float(r2_lin),
        "rmse_log": float(math.sqrt(sse_log / len(gs))),
        "rmse_linear": float(math.sqrt(sse_lin / len(gs))),
        "f_observed": [float(f) for f in f_obs],
        "f_predicted": [float(fh) for fh in f_hat],
        "ln_f_observed": [float(y) for y in y_obs],
        "ln_f_predicted": [float(yh) for yh in y_hat],
    }


# ---------------------------------------------------------------------------
# Dataset Loading, Tokenization & Provenance (Real HuggingFace WikiText-2)
# ---------------------------------------------------------------------------

def _load_wikitext2_blocks(tokenizer: Any, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Load real HuggingFace Salesforce/wikitext (wikitext-2-raw-v1) train and test splits,
    tokenize with gpt2 BPE tokenizer, chunk into non-overlapping seq_len=128 blocks,
    and deterministically select N_train=512 evenly spaced train blocks and N_test=256
    evenly spaced strictly disjoint test blocks across the full split diversity.
    """
    import numpy as np
    from datasets import load_dataset

    ds = load_dataset(
        cfg["dataset_name"],
        cfg["dataset_config"],
        cache_dir="/hf_cache/datasets",
    )

    seq_len = int(cfg["seq_len"])
    n_train = int(cfg["n_train_blocks"])
    n_test = int(cfg["n_test_blocks"])

    def _split_to_blocks(split_name: str, target_blocks: int) -> Tuple[Any, Dict[str, Any]]:
        texts = [t for t in ds[split_name]["text"] if isinstance(t, str) and t.strip()]
        # Tokenize line-by-line without truncation to avoid max_len warning and preserve exact BPE stream
        all_ids: List[int] = []
        for batch_start in range(0, len(texts), 512):
            batch_texts = texts[batch_start : batch_start + 512]
            enc = tokenizer(batch_texts, add_special_tokens=False, truncation=False)["input_ids"]
            for ids in enc:
                all_ids.extend(ids)

        full_arr = np.asarray(all_ids, dtype=np.int32)
        total_full_tokens = int(full_arr.size)
        total_avail_blocks = total_full_tokens // seq_len
        assert total_avail_blocks >= target_blocks, (
            f"Split {split_name} only has {total_avail_blocks} blocks of len {seq_len}, need {target_blocks}"
        )

        trimmed = full_arr[: total_avail_blocks * seq_len].reshape(total_avail_blocks, seq_len)
        # Deterministic evenly spaced block indices spanning the entire split (avoids single-article bias)
        indices = np.linspace(0, total_avail_blocks - 1, num=target_blocks, dtype=np.int64)
        assert len(set(indices.tolist())) == target_blocks, "Non-unique block indices!"
        selected = np.ascontiguousarray(trimmed[indices], dtype=np.int32)

        meta = {
            "split": split_name,
            "non_empty_lines": len(texts),
            "total_split_tokens": total_full_tokens,
            "total_available_blocks": int(total_avail_blocks),
            "selected_blocks": int(target_blocks),
            "selected_tokens": int(selected.size),
            "full_split_tokens_sha256": _sha256_int32_array(full_arr),
            "selected_blocks_sha256": _sha256_int32_array(selected),
            "selected_block_index_first": int(indices[0]),
            "selected_block_index_last": int(indices[-1]),
            "hf_split_fingerprint": getattr(ds[split_name], "_fingerprint", None),
        }
        return selected, meta

    train_blocks, train_meta = _split_to_blocks("train", n_train)
    test_blocks, test_meta = _split_to_blocks("test", n_test)

    # Sanity check: zero overlap between exact train blocks and test blocks
    train_hashes = {hashlib.sha256(row.tobytes()).digest() for row in train_blocks}
    test_hashes = {hashlib.sha256(row.tobytes()).digest() for row in test_blocks}
    exact_overlap = len(train_hashes.intersection(test_hashes))
    assert exact_overlap == 0, f"Found {exact_overlap} overlapping blocks between train and test!"

    # Build reference frequency ranks from real WikiText-2 training continuations
    prompt_len = int(cfg["prompt_len"])
    real_cont_tokens = train_blocks[:, prompt_len:].reshape(-1).tolist()
    real_counts = Counter(real_cont_tokens)
    sorted_vocab = [tok for tok, _ in real_counts.most_common()]
    real_top100 = set(sorted_vocab[:100])
    real_top1000 = set(sorted_vocab[:1000])

    return {
        "train_blocks": train_blocks,
        "test_blocks": test_blocks,
        "real_top100": real_top100,
        "real_top1000": real_top1000,
        "provenance": {
            "dataset_name": cfg["dataset_name"],
            "dataset_config": cfg["dataset_config"],
            "tokenizer_name": cfg["model_name"],
            "vocab_size": int(tokenizer.vocab_size),
            "seq_len": seq_len,
            "prompt_len": prompt_len,
            "train": train_meta,
            "test": test_meta,
            "exact_train_test_block_overlap": exact_overlap,
        },
    }


# ---------------------------------------------------------------------------
# Vocabulary Diversity & Token-Tail Entropy Metrics (using info_metrics.py)
# ---------------------------------------------------------------------------

def _compute_corpus_diversity(
    blocks: Any,
    prompt_len: int,
    real_top100: set,
    real_top1000: set,
) -> Dict[str, Any]:
    """
    Compute empirical vocabulary diversity, Shannon entropy, tail entropy, tail mass,
    and n-gram repetition metrics on generated continuation tokens (and full blocks).
    Uses info_metrics.shannon_entropy for exact Shannon bits.
    """
    import info_metrics

    n_seq, seq_len = blocks.shape
    cont = blocks[:, prompt_len:]
    flat_cont: List[int] = cont.reshape(-1).tolist()
    flat_full: List[int] = blocks.reshape(-1).tolist()

    n_cont = len(flat_cont)
    uniq_cont = len(set(flat_cont))
    h_unigram = float(info_metrics.shannon_entropy(flat_cont))
    eff_vocab = float(2.0 ** h_unigram)

    # Tail tokens outside real WikiText-2 top-100 and top-1000 most frequent tokens
    tail_non_100 = [t for t in flat_cont if t not in real_top100]
    tail_non_1000 = [t for t in flat_cont if t not in real_top1000]
    tail_mass_100 = float(len(tail_non_100) / n_cont) if n_cont > 0 else 0.0
    tail_mass_1000 = float(len(tail_non_1000) / n_cont) if n_cont > 0 else 0.0
    tail_entropy_100 = float(info_metrics.shannon_entropy(tail_non_100)) if tail_non_100 else 0.0
    tail_entropy_1000 = float(info_metrics.shannon_entropy(tail_non_1000)) if tail_non_1000 else 0.0
    tail_unique_1000 = len(set(tail_non_1000))

    # Contribution of tail tokens to total Shannon entropy: -sum_{t not in top100} p(t) log2 p(t)
    counts = Counter(flat_cont)
    tail_entropy_contrib_100 = 0.0
    tail_entropy_contrib_1000 = 0.0
    for tok, c in counts.items():
        p = c / n_cont
        term = -p * math.log2(p)
        if tok not in real_top100:
            tail_entropy_contrib_100 += term
        if tok not in real_top1000:
            tail_entropy_contrib_1000 += term

    # Distinct-2 and Distinct-4 on continuations (repetition/collapse detector)
    bigrams = set()
    fourgrams = set()
    total_bi = 0
    total_four = 0
    for row in cont.tolist():
        L = len(row)
        for i in range(L - 1):
            bigrams.add((row[i], row[i + 1]))
        total_bi += max(0, L - 1)
        for i in range(L - 3):
            fourgrams.add((row[i], row[i + 1], row[i + 2], row[i + 3]))
        total_four += max(0, L - 3)

    distinct_2 = float(len(bigrams) / total_bi) if total_bi > 0 else 0.0
    distinct_4 = float(len(fourgrams) / total_four) if total_four > 0 else 0.0

    # Full-block stats (all 512 x 128 tokens)
    uniq_full = len(set(flat_full))
    h_full = float(info_metrics.shannon_entropy(flat_full))

    return {
        "n_sequences": int(n_seq),
        "continuation_tokens": int(n_cont),
        "unique_tokens": int(uniq_cont),
        "unique_token_ratio": float(uniq_cont / n_cont) if n_cont > 0 else 0.0,
        "shannon_entropy_bits": h_unigram,
        "effective_vocab_size": eff_vocab,
        "tail_entropy_bits": float(tail_entropy_contrib_100),
        "tail_entropy_contrib_non_top100_bits": float(tail_entropy_contrib_100),
        "tail_entropy_contrib_non_top1000_bits": float(tail_entropy_contrib_1000),
        "tail_cond_entropy_non_top100_bits": tail_entropy_100,
        "tail_cond_entropy_non_top1000_bits": tail_entropy_1000,
        "tail_mass_non_top100": tail_mass_100,
        "tail_mass_non_top1000": tail_mass_1000,
        "tail_unique_non_top1000": int(tail_unique_1000),
        "distinct_2": distinct_2,
        "distinct_4": distinct_4,
        "repetition_4gram_rate": float(1.0 - distinct_4),
        "full_block_unique_tokens": int(uniq_full),
        "full_block_shannon_entropy_bits": h_full,
        "corpus_sha256": _sha256_int32_array(blocks),
    }


# ---------------------------------------------------------------------------
# Model Evaluation (Exact fp32 Perplexity + Information-Theoretic Probes)
# ---------------------------------------------------------------------------

def _evaluate_wikitext_test(
    model: Any,
    test_blocks: Any,
    device: Any,
    eval_batch_size: int = 64,
    compute_info_probes: bool = False,
    mi_seed: int = 12345,
) -> Dict[str, Any]:
    """
    Evaluate exact real WikiText-2 test cross-entropy and perplexity in pure float32.
    Optionally computes C_step, C_step_cond, C_mem, C_equi using info_metrics.py on real
    next-token predictions (used for Dead-Rock, Random Null, and diagnostic checkpoints).
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    model.eval()
    test_t = torch.from_numpy(test_blocks.astype(np.int64))
    n_blocks, seq_len = test_t.shape

    total_nll = 0.0
    total_tokens = 0
    block_ces: List[float] = []
    pred_last_tokens: List[int] = []
    true_last_tokens: List[int] = []
    prev_last_tokens: List[int] = []
    prefix_bucket_ids: List[int] = []

    with torch.no_grad():
        for start in range(0, n_blocks, eval_batch_size):
            xb = test_t[start : start + eval_batch_size].to(device, non_blocking=True)
            out = model(input_ids=xb)
            logits = out.logits[:, :-1, :].float()  # exact fp32
            targets = xb[:, 1:]

            # Per-token NLL
            token_nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="none",
            ).reshape(targets.shape)

            total_nll += float(token_nll.sum().item())
            total_tokens += int(targets.numel())
            block_ces.extend(token_nll.mean(dim=-1).cpu().tolist())

            if compute_info_probes:
                preds = logits.argmax(dim=-1).cpu().tolist()
                trues = targets.cpu().tolist()
                prevs = xb[:, :-1].cpu().tolist()
                # Sample 8 evenly spaced positions per block -> 256 * 8 = 2,048 observations
                sample_pos = [15, 31, 47, 63, 79, 95, 111, 126]
                for b_idx in range(len(preds)):
                    # Hash first 8 prefix tokens into 16 discrete context classes for C_mem
                    p_hash = int(sum(prevs[b_idx][:8]) % 16)
                    for pos in sample_pos:
                        pred_last_tokens.append(int(preds[b_idx][pos]))
                        true_last_tokens.append(int(trues[b_idx][pos]))
                        prev_last_tokens.append(int(prevs[b_idx][pos]))
                        prefix_bucket_ids.append(p_hash)

    mean_ce_nats = total_nll / float(total_tokens)
    mean_ce_bits = mean_ce_nats / math.log(2.0)
    ppl = math.exp(min(mean_ce_nats, 700.0))
    block_ce_bits = [c / math.log(2.0) for c in block_ces]
    block_stats = _mean_std(block_ce_bits)

    result: Dict[str, Any] = {
        "test_ce_nats": float(mean_ce_nats),
        "test_ce_bits": float(mean_ce_bits),
        "test_ppl": float(ppl),
        "test_tokens_evaluated": int(total_tokens),
        "block_ce_bits_std": float(block_stats["std"]),
    }

    if compute_info_probes:
        import info_metrics

        # Perturbed-prefix equivariance / invariance probe: corrupt tokens [0:8] with fixed token 0
        pert_preds: List[int] = []
        with torch.no_grad():
            for start in range(0, n_blocks, eval_batch_size):
                xb = test_t[start : start + eval_batch_size].clone().to(device, non_blocking=True)
                xb[:, :8] = 0
                out = model(input_ids=xb)
                preds_p = out.logits[:, :-1, :].float().argmax(dim=-1).cpu().tolist()
                sample_pos = [15, 31, 47, 63, 79, 95, 111, 126]
                for b_idx in range(len(preds_p)):
                    for pos in sample_pos:
                        pert_preds.append(int(preds_p[b_idx][pos]))

        # Quantize large vocab token IDs into 32 deterministic hash bins so finite-sample AMI is well-calibrated
        def _bin32(seq: Sequence[int]) -> List[int]:
            return [int(x % 32) for x in seq]

        # Note: if model output is constant (Dead-Rock), pred_last_tokens has 1 unique value -> exact 0.0 bits!
        pred_b = _bin32(pred_last_tokens)
        true_b = _bin32(true_last_tokens)
        prev_b = _bin32(prev_last_tokens)
        pert_b = _bin32(pert_preds)

        c_step = float(info_metrics.debiased_mutual_information(true_b, pred_b, n_perm=30, seed=mi_seed))
        # Conditional C_step conditioned on previous-token parity/class (4 strata)
        strata_mis: List[float] = []
        for s_id in range(4):
            idx = [i for i, p in enumerate(prev_b) if (p % 4) == s_id]
            if len(idx) >= 32:
                strata_mis.append(
                    info_metrics.debiased_mutual_information(
                        [true_b[i] for i in idx],
                        [pred_b[i] for i in idx],
                        n_perm=20,
                        seed=mi_seed + 17 * s_id,
                    )
                )
        c_step_cond = float(sum(strata_mis) / len(strata_mis)) if strata_mis else 0.0
        c_mem = float(info_metrics.debiased_mutual_information(prefix_bucket_ids, pred_b, n_perm=30, seed=mi_seed + 101))
        c_equi = float(info_metrics.debiased_mutual_information(true_b, pert_b, n_perm=30, seed=mi_seed + 202))

        result.update(
            {
                "c_step": c_step,
                "c_step_cond": c_step_cond,
                "c_mem": c_mem,
                "c_equi": c_equi,
                "unique_argmax_preds_sampled": int(len(set(pred_last_tokens))),
            }
        )

    return result


# ---------------------------------------------------------------------------
# Dead-Rock 0.000-bit & Size-Matched Random-Weight Null Checks
# ---------------------------------------------------------------------------

def _run_dead_rock_and_random_null(
    base_model: Any,
    test_blocks: Any,
    vocab_size: int,
    device: Any,
    eval_batch_size: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    1. Mandatory Dead-Rock check: untie & zero lm_head on cloned gpt2 ->
       exact uniform chance perplexity (50,257.0) and exact 0.000 bits on
       c_step, c_step_cond, c_mem, c_equi (compatible with oracle_bus.audit_dead_rocks).
    2. Size-matched untrained random-weight gpt2 (124M) null check.
    """
    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM

    # --- 1. Dead-Rock Zero-Head Check ---
    dr_model = copy.deepcopy(base_model).to(device)
    head = dr_model.get_output_embeddings()
    assert head is not None, "Could not find output head on gpt2"
    head.weight = nn.Parameter(torch.zeros_like(head.weight))
    if getattr(head, "bias", None) is not None:
        head.bias = nn.Parameter(torch.zeros_like(head.bias))

    dr_eval = _evaluate_wikitext_test(
        dr_model,
        test_blocks,
        device=device,
        eval_batch_size=eval_batch_size,
        compute_info_probes=True,
        mi_seed=999,
    )
    del dr_model
    torch.cuda.empty_cache()

    expected_ppl = float(vocab_size)
    expected_ce_bits = math.log2(expected_ppl)
    ppl_rel_err = abs(dr_eval["test_ppl"] - expected_ppl) / expected_ppl
    ce_abs_err = abs(dr_eval["test_ce_bits"] - expected_ce_bits)

    dr_passed = (
        abs(dr_eval["c_step"]) <= 1e-9
        and abs(dr_eval["c_step_cond"]) <= 1e-9
        and abs(dr_eval["c_mem"]) <= 1e-9
        and abs(dr_eval["c_equi"]) <= 1e-9
        and ppl_rel_err <= 1e-5
        and ce_abs_err <= 1e-5
        and dr_eval["unique_argmax_preds_sampled"] == 1
    )
    assert dr_passed, f"DEAD ROCK CHECK FAILED: {dr_eval}"

    dead_rock_record = {
        "label": "G4_5_gpt2_DeadRock_ZeroHead",
        "model": "gpt2",
        "kind": "dead_rock",
        "is_dead_rock": True,
        "c_step": float(dr_eval["c_step"]),
        "c_step_cond": float(dr_eval["c_step_cond"]),
        "c_mem": float(dr_eval["c_mem"]),
        "c_equi": float(dr_eval["c_equi"]),
        "test_ppl": float(dr_eval["test_ppl"]),
        "expected_uniform_ppl": expected_ppl,
        "ppl_rel_err": float(ppl_rel_err),
        "test_ce_bits": float(dr_eval["test_ce_bits"]),
        "expected_uniform_ce_bits": expected_ce_bits,
        "ce_abs_err": float(ce_abs_err),
        "unique_argmax_preds_sampled": int(dr_eval["unique_argmax_preds_sampled"]),
        "passed": bool(dr_passed),
    }

    # --- 2. Size-Matched Random-Weight Null Model (Untrained 124M GPT-2) ---
    _seed_everything(42)
    rand_model = AutoModelForCausalLM.from_config(base_model.config).to(device)
    rand_eval = _evaluate_wikitext_test(
        rand_model,
        test_blocks,
        device=device,
        eval_batch_size=eval_batch_size,
        compute_info_probes=True,
        mi_seed=4242,
    )
    n_params = sum(p.numel() for p in rand_model.parameters())
    del rand_model
    torch.cuda.empty_cache()

    random_null_record = {
        "label": "G4_5_gpt2_RandomWeightNull_124M",
        "model": "gpt2",
        "kind": "random_weight_null",
        "is_dead_rock": False,
        "init_seed": 42,
        "param_count": int(n_params),
        "test_ppl": float(rand_eval["test_ppl"]),
        "test_ce_bits": float(rand_eval["test_ce_bits"]),
        "c_step": float(rand_eval["c_step"]),
        "c_step_cond": float(rand_eval["c_step_cond"]),
        "c_mem": float(rand_eval["c_mem"]),
        "c_equi": float(rand_eval["c_equi"]),
    }

    return dead_rock_record, random_null_record


# ---------------------------------------------------------------------------
# Fine-Tuning & Autoregressive Generation Routines (Real GPT-2 on GPU)
# ---------------------------------------------------------------------------

def _snapshot_state_cpu(model: Any) -> Dict[str, Any]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _restore_fresh_base(model: Any, w0_state_cpu: Dict[str, Any]) -> None:
    model.load_state_dict(w0_state_cpu, strict=True)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    # Verify GPT-2 tied embedding/head integrity
    if hasattr(model, "lm_head") and hasattr(model, "transformer"):
        assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr(), (
            "GPT-2 weight tying broken after state restore!"
        )


def _finetune_fresh_gpt2(
    model: Any,
    w0_state_cpu: Dict[str, Any],
    train_blocks: Any,
    cfg: Dict[str, Any],
    seed: int,
    gen_idx: int,
    device: Any,
) -> Dict[str, Any]:
    """
    Restore exact fresh pretrained gpt2 weights (Shumailov 2024 protocol) and fine-tune
    for cfg['epochs'] epochs with AdamW (lr=5e-5, bf16 autocast, fp32 master weights).
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    _restore_fresh_base(model, w0_state_cpu)
    _seed_everything(seed * 1000 + gen_idx * 17 + 3)

    model.train()
    betas = tuple(cfg["betas"])
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["lr"]),
        betas=betas,
        weight_decay=float(cfg["weight_decay"]),
    )

    train_t = torch.from_numpy(train_blocks.astype(np.int64))
    n_seq = train_t.shape[0]
    bsz = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    prompt_len = int(cfg["prompt_len"])
    mask_prefix = bool(cfg.get("mask_prefix_loss", False))

    t0 = time.perf_counter()
    epoch_losses: List[float] = []
    total_steps = 0

    for ep in range(epochs):
        # Identical deterministic shuffle per (seed, gen_idx, epoch) across all arms
        rng_ep = random.Random(seed * 10000 + gen_idx * 100 + ep)
        order = list(range(n_seq))
        rng_ep.shuffle(order)

        ep_loss_sum = 0.0
        ep_batches = 0
        for start in range(0, n_seq, bsz):
            batch_idx = order[start : start + bsz]
            xb = train_t[batch_idx].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                out = model(input_ids=xb)
                logits = out.logits[:, :-1, :].float()
                targets = xb[:, 1:].clone()
                if mask_prefix and prompt_len > 1:
                    targets[:, : prompt_len - 1] = -100
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                )

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf loss during training seed={seed} gen={gen_idx} ep={ep}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()

            ep_loss_sum += float(loss.item())
            ep_batches += 1
            total_steps += 1

        epoch_losses.append(ep_loss_sum / max(1, ep_batches))

    elapsed = time.perf_counter() - t0
    return {
        "train_elapsed_sec": float(elapsed),
        "total_steps": int(total_steps),
        "epoch_train_loss_nats": [float(x) for x in epoch_losses],
        "final_epoch_train_loss_bits": float(epoch_losses[-1] / math.log(2.0)),
    }


def _generate_synthetic_corpus(
    model: Any,
    real_train_blocks: Any,
    tokenizer: Any,
    cfg: Dict[str, Any],
    seed: int,
    gen_idx: int,
    arm_idx: int,
    device: Any,
) -> Tuple[Any, float]:
    """
    Autoregressively generate N_seq=512 sequences of length seq_len=128 from the current
    model using the fixed 16-token prefixes real_train_blocks[:, :16].
    """
    import numpy as np
    import torch

    _seed_everything(seed * 10000 + arm_idx * 1000 + gen_idx * 37 + 9)
    model.eval()

    prompt_len = int(cfg["prompt_len"])
    seq_len = int(cfg["seq_len"])
    new_tokens = seq_len - prompt_len
    n_seq = real_train_blocks.shape[0]
    mode = str(cfg["sampling_mode"]).lower()
    gen_bsz = int(cfg["gen_batch_size"])
    if mode == "beam":
        gen_bsz = min(gen_bsz, 32)

    prefixes = torch.from_numpy(real_train_blocks[:, :prompt_len].astype(np.int64))
    out_chunks: List[Any] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n_seq, gen_bsz):
            pb = prefixes[start : start + gen_bsz].to(device, non_blocking=True)
            attn = torch.ones_like(pb)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                if mode == "nucleus":
                    gen = model.generate(
                        input_ids=pb,
                        attention_mask=attn,
                        do_sample=True,
                        temperature=float(cfg["temperature"]),
                        top_p=float(cfg["top_p"]),
                        min_new_tokens=new_tokens,
                        max_new_tokens=new_tokens,
                        pad_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    )
                elif mode == "beam":
                    gen = model.generate(
                        input_ids=pb,
                        attention_mask=attn,
                        do_sample=False,
                        num_beams=int(cfg["num_beams"]),
                        early_stopping=False,
                        min_new_tokens=new_tokens,
                        max_new_tokens=new_tokens,
                        pad_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    )
                else:
                    raise ValueError(f"Unsupported sampling_mode: {mode!r}")

            assert gen.shape == (pb.shape[0], seq_len), (
                f"Expected generated shape {(pb.shape[0], seq_len)}, got {tuple(gen.shape)}"
            )
            out_chunks.append(gen.cpu().numpy().astype(np.int32))

    elapsed = time.perf_counter() - t0
    synth_blocks = np.ascontiguousarray(np.concatenate(out_chunks, axis=0), dtype=np.int32)
    return synth_blocks, float(elapsed)


def _mix_with_real_anchor(
    synth_blocks: Any,
    real_train_blocks: Any,
    anchor_indices: Sequence[int],
) -> Any:
    """Replace exact fixed anchor_indices with genuine original WikiText-2 blocks."""
    import numpy as np

    mixed = synth_blocks.copy()
    if anchor_indices:
        idx = np.asarray(anchor_indices, dtype=np.int64)
        mixed[idx] = real_train_blocks[idx]
    return np.ascontiguousarray(mixed, dtype=np.int32)


def _select_anchor_indices(n_seq: int, anchor_frac: float, seed: int) -> List[int]:
    """Deterministically select a fixed anchor subset of size round(n_seq * anchor_frac) per seed."""
    n_anchor = int(round(n_seq * anchor_frac))
    if n_anchor <= 0:
        return []
    rng = random.Random(seed * 7919 + 13)
    chosen = sorted(rng.sample(range(n_seq), n_anchor))
    return chosen


# ---------------------------------------------------------------------------
# Single-Seed Execution (Shared G=0 -> Parallel Arms G=1..5)
# ---------------------------------------------------------------------------

def _run_single_seed(
    seed: int,
    model: Any,
    w0_state_cpu: Dict[str, Any],
    tokenizer: Any,
    corpus: Dict[str, Any],
    cfg: Dict[str, Any],
    device: Any,
    n_generations: int,
) -> Dict[str, Any]:
    t_seed = time.perf_counter()
    real_train = corpus["train_blocks"]
    real_test = corpus["test_blocks"]
    real_top100 = corpus["real_top100"]
    real_top1000 = corpus["real_top1000"]
    prompt_len = int(cfg["prompt_len"])
    n_seq = real_train.shape[0]

    print(f"\n[SEED {seed}] === Generation 0 (Shared Real WikiText-2 Baseline) ===", flush=True)
    train_g0 = _finetune_fresh_gpt2(
        model, w0_state_cpu, real_train, cfg, seed=seed, gen_idx=0, device=device
    )
    eval_g0 = _evaluate_wikitext_test(
        model,
        real_test,
        device=device,
        eval_batch_size=int(cfg["eval_batch_size"]),
        compute_info_probes=True,
        mi_seed=seed * 100,
    )
    # Generate G=0 synthetic pool once (shared initial generation input for ALL arms!)
    syn_g0, gen_sec_g0 = _generate_synthetic_corpus(
        model, real_train, tokenizer, cfg, seed=seed, gen_idx=0, arm_idx=0, device=device
    )
    div_g0 = _compute_corpus_diversity(syn_g0, prompt_len, real_top100, real_top1000)

    sample_ids = [0, min(100, n_seq - 1), min(256, n_seq - 1)]
    sample_texts: Dict[str, Any] = {
        "G0_shared": {
            f"block_{i}": tokenizer.decode(syn_g0[i].tolist(), skip_special_tokens=True)
            for i in sample_ids
        }
    }

    g0_record = {
        "generation": 0,
        "anchor_blocks_count": int(n_seq),
        "anchor_actual_frac": 1.0,
        "train": train_g0,
        "gen_elapsed_sec": gen_sec_g0,
        "test_ppl": float(eval_g0["test_ppl"]),
        "test_ce_nats": float(eval_g0["test_ce_nats"]),
        "test_ce_bits": float(eval_g0["test_ce_bits"]),
        "delta_bits": 0.0,
        "copy_fidelity": 1.0,
        "ppl_ratio_vs_g0": 1.0,
        "c_step": float(eval_g0["c_step"]),
        "c_step_cond": float(eval_g0["c_step_cond"]),
        "c_mem": float(eval_g0["c_mem"]),
        "c_equi": float(eval_g0["c_equi"]),
        "generated_diversity": div_g0,
    }
    print(
        f"  [seed={seed} G=0] PPL={g0_record['test_ppl']:.3f} | "
        f"H_test={g0_record['test_ce_bits']:.4f} bits | "
        f"uniq={div_g0['unique_tokens']} H_tok={div_g0['shannon_entropy_bits']:.3f} "
        f"H_tail={div_g0['tail_entropy_bits']:.3f} d4={div_g0['distinct_4']:.3f} "
        f"(train={train_g0['train_elapsed_sec']:.1f}s gen={gen_sec_g0:.1f}s)",
        flush=True,
    )

    arms_out: Dict[str, Any] = {}

    for arm_idx, arm_spec in enumerate(cfg["arms"], start=1):
        arm_name = str(arm_spec["name"])
        anchor_frac = float(arm_spec["anchor_frac"])
        anchor_indices = _select_anchor_indices(n_seq, anchor_frac, seed=seed)
        n_anchor = len(anchor_indices)
        print(
            f"\n[SEED {seed}] --- Arm {arm_name} (anchor={n_anchor}/{n_seq} = {n_anchor/n_seq:.3%}) ---",
            flush=True,
        )

        # G=0 record is shared identically across all arms
        gen_records: List[Dict[str, Any]] = [copy.deepcopy(g0_record)]
        prev_synth = syn_g0

        for g in range(1, n_generations + 1):
            train_corpus_g = _mix_with_real_anchor(prev_synth, real_train, anchor_indices)
            tr_info = _finetune_fresh_gpt2(
                model, w0_state_cpu, train_corpus_g, cfg, seed=seed, gen_idx=g, device=device
            )
            ev_info = _evaluate_wikitext_test(
                model,
                real_test,
                device=device,
                eval_batch_size=int(cfg["eval_batch_size"]),
                compute_info_probes=(g == n_generations),
                mi_seed=seed * 1000 + arm_idx * 100 + g,
            )
            # Generate 512 synthetic sequences from model g (used as input to g+1 AND for G=g diversity metrics)
            cur_synth, gen_sec = _generate_synthetic_corpus(
                model, real_train, tokenizer, cfg, seed=seed, gen_idx=g, arm_idx=arm_idx, device=device
            )
            div_g = _compute_corpus_diversity(cur_synth, prompt_len, real_top100, real_top1000)

            delta_bits = float(ev_info["test_ce_bits"] - g0_record["test_ce_bits"])
            copy_fidelity = float(g0_record["test_ppl"] / ev_info["test_ppl"])
            ppl_ratio = float(ev_info["test_ppl"] / g0_record["test_ppl"])

            rec: Dict[str, Any] = {
                "generation": int(g),
                "anchor_blocks_count": int(n_anchor),
                "anchor_actual_frac": float(n_anchor / n_seq),
                "train_corpus_sha256": _sha256_int32_array(train_corpus_g),
                "train": tr_info,
                "gen_elapsed_sec": gen_sec,
                "test_ppl": float(ev_info["test_ppl"]),
                "test_ce_nats": float(ev_info["test_ce_nats"]),
                "test_ce_bits": float(ev_info["test_ce_bits"]),
                "delta_bits": delta_bits,
                "copy_fidelity": copy_fidelity,
                "ppl_ratio_vs_g0": ppl_ratio,
                "generated_diversity": div_g,
            }
            if g == n_generations:
                rec["c_step"] = float(ev_info["c_step"])
                rec["c_step_cond"] = float(ev_info["c_step_cond"])
                rec["c_mem"] = float(ev_info["c_mem"])
                rec["c_equi"] = float(ev_info["c_equi"])
                sample_texts[f"G{g}_{arm_name}"] = {
                    f"block_{i}": tokenizer.decode(cur_synth[i].tolist(), skip_special_tokens=True)
                    for i in sample_ids
                }

            gen_records.append(rec)
            prev_synth = cur_synth

            print(
                f"  [seed={seed} {arm_name:12s} G={g}] PPL={rec['test_ppl']:7.3f} "
                f"(x{ppl_ratio:.3f}) | dBits={delta_bits:+.4f} | F={copy_fidelity:.4f} | "
                f"uniq={div_g['unique_tokens']:4d} H_tok={div_g['shannon_entropy_bits']:.3f} "
                f"H_tail={div_g['tail_entropy_bits']:.3f} d4={div_g['distinct_4']:.3f} "
                f"(train={tr_info['train_elapsed_sec']:.1f}s gen={gen_sec:.1f}s)",
                flush=True,
            )

        eigen_fit = fit_eigen_copy_fidelity(
            [r["generation"] for r in gen_records],
            [r["test_ppl"] for r in gen_records],
        )
        arms_out[arm_name] = {
            "arm_name": arm_name,
            "anchor_frac_target": anchor_frac,
            "anchor_blocks_count": int(n_anchor),
            "anchor_actual_frac": float(n_anchor / n_seq),
            "anchor_indices_sha256": hashlib.sha256(
                json.dumps(anchor_indices).encode("utf-8")
            ).hexdigest(),
            "generations": gen_records,
            "eigen_copy_fidelity_fit": eigen_fit,
        }

    # Restore untouched pretrained base after seed finishes
    _restore_fresh_base(model, w0_state_cpu)
    return {
        "seed": int(seed),
        "seed_elapsed_sec": float(time.perf_counter() - t_seed),
        "g0_shared": g0_record,
        "arms": arms_out,
        "sample_decoded_blocks": sample_texts,
    }


# ---------------------------------------------------------------------------
# Modal Remote GPU Functions (MANDATORY GUARDS: gpu="L4", timeout=900, retries=0)
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="L4",
    timeout=900,
    retries=0,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_smoke_remote(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Low-cost smoke check (~30-60s on L4, ~$0.01):
      1. Load real HuggingFace WikiText-2 (wikitext-2-raw-v1) & record exact SHA-256 hashes.
      2. Run Dead-Rock 0.000-bit & PPL=50257.0 check + random-weight 124M null check.
      3. Evaluate untouched pretrained gpt2 baseline on WikiText-2 test.
      4. Run 1 seed (seed=101) across G=0..5 for ANCHOR_0PCT vs ANCHOR_10PCT to verify
         clean noticeable collapse, timing, and zero numerical issues.
    """
    _gpu_setup_environment()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[SMOKE] GPU={gpu_name} | PyTorch={torch.__version__}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], cache_dir="/hf_cache")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    corpus = _load_wikitext2_blocks(tokenizer, cfg)
    real_train_div = _compute_corpus_diversity(
        corpus["train_blocks"],
        int(cfg["prompt_len"]),
        corpus["real_top100"],
        corpus["real_top1000"],
    )
    print(
        f"[SMOKE] WikiText-2 loaded: train_sha={corpus['provenance']['train']['selected_blocks_sha256'][:16]}... "
        f"test_sha={corpus['provenance']['test']['selected_blocks_sha256'][:16]}... | "
        f"real_train uniq={real_train_div['unique_tokens']} H_tok={real_train_div['shannon_entropy_bits']:.3f}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], dtype=torch.float32, cache_dir="/hf_cache"
    ).to(device)
    w0_state_cpu = _snapshot_state_cpu(model)

    dead_rock, rand_null = _run_dead_rock_and_random_null(
        model,
        corpus["test_blocks"],
        vocab_size=int(tokenizer.vocab_size),
        device=device,
        eval_batch_size=int(cfg["eval_batch_size"]),
    )
    print(
        f"[SMOKE] Dead-Rock PASS={dead_rock['passed']} | PPL={dead_rock['test_ppl']:.2f} "
        f"(exp {dead_rock['expected_uniform_ppl']:.1f}) | "
        f"C_step={dead_rock['c_step']:.4f} C_mem={dead_rock['c_mem']:.4f} C_equi={dead_rock['c_equi']:.4f}",
        flush=True,
    )
    print(
        f"[SMOKE] Random-Weight Null (124M): PPL={rand_null['test_ppl']:.2f} | "
        f"H_test={rand_null['test_ce_bits']:.4f} bits",
        flush=True,
    )

    pretrained_eval = _evaluate_wikitext_test(
        model,
        corpus["test_blocks"],
        device=device,
        eval_batch_size=int(cfg["eval_batch_size"]),
        compute_info_probes=True,
        mi_seed=777,
    )
    print(
        f"[SMOKE] Pretrained untouched gpt2: PPL={pretrained_eval['test_ppl']:.3f} | "
        f"H_test={pretrained_eval['test_ce_bits']:.4f} bits",
        flush=True,
    )

    seed_res = _run_single_seed(
        seed=int(cfg["seeds"][0]),
        model=model,
        w0_state_cpu=w0_state_cpu,
        tokenizer=tokenizer,
        corpus=corpus,
        cfg=cfg,
        device=device,
        n_generations=int(cfg["n_generations"]),
    )

    hf_cache_vol.commit()
    wall_sec = time.perf_counter() - t_start
    return {
        "mode": "smoke",
        "gpu_name": gpu_name,
        "wall_clock_sec": float(wall_sec),
        "estimated_usd": float(wall_sec * L4_USD_PER_SEC),
        "config": cfg,
        "dataset_provenance": corpus["provenance"],
        "real_train_corpus_diversity": real_train_div,
        "dead_rock_checks": [dead_rock],
        "random_weight_null_check": rand_null,
        "pretrained_base_eval": pretrained_eval,
        "seed_run": seed_res,
    }


@app.function(
    image=image,
    gpu="L4",
    timeout=900,
    retries=0,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_baselines_remote(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute real HuggingFace WikiText-2 provenance, corpus diversity references,
    Dead-Rock 0.000-bit + uniform-chance check, Random-Weight 124M null check,
    and untouched Pretrained gpt2 evaluation on Modal L4 (~20s).
    """
    _gpu_setup_environment()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[BASELINES] GPU={gpu_name} | PyTorch={torch.__version__}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], cache_dir="/hf_cache")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    corpus = _load_wikitext2_blocks(tokenizer, cfg)
    real_train_div = _compute_corpus_diversity(
        corpus["train_blocks"],
        int(cfg["prompt_len"]),
        corpus["real_top100"],
        corpus["real_top1000"],
    )
    real_test_div = _compute_corpus_diversity(
        corpus["test_blocks"],
        int(cfg["prompt_len"]),
        corpus["real_top100"],
        corpus["real_top1000"],
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], dtype=torch.float32, cache_dir="/hf_cache"
    ).to(device)
    param_count = int(sum(p.numel() for p in model.parameters()))

    dead_rock, rand_null = _run_dead_rock_and_random_null(
        model,
        corpus["test_blocks"],
        vocab_size=int(tokenizer.vocab_size),
        device=device,
        eval_batch_size=int(cfg["eval_batch_size"]),
    )
    print(
        f"[BASELINES] Dead-Rock PASS={dead_rock['passed']} | PPL={dead_rock['test_ppl']:.2f} | "
        f"C_step={dead_rock['c_step']:.4f} C_mem={dead_rock['c_mem']:.4f} C_equi={dead_rock['c_equi']:.4f}",
        flush=True,
    )

    pretrained_eval = _evaluate_wikitext_test(
        model,
        corpus["test_blocks"],
        device=device,
        eval_batch_size=int(cfg["eval_batch_size"]),
        compute_info_probes=True,
        mi_seed=777,
    )
    print(
        f"[BASELINES] Pretrained untouched gpt2 ({param_count:,} params): "
        f"PPL={pretrained_eval['test_ppl']:.3f} | H_test={pretrained_eval['test_ce_bits']:.4f} bits",
        flush=True,
    )

    hf_cache_vol.commit()
    wall_sec = time.perf_counter() - t_start
    return {
        "gpu_name": gpu_name,
        "param_count": param_count,
        "gpu_sec": float(wall_sec),
        "dataset_provenance": corpus["provenance"],
        "real_train_corpus_diversity": real_train_div,
        "real_test_corpus_diversity": real_test_div,
        "dead_rock_checks": [dead_rock],
        "random_weight_null_check": rand_null,
        "pretrained_base_eval": pretrained_eval,
    }


@app.function(
    image=image,
    gpu="L4",
    timeout=900,
    retries=0,
    volumes={"/hf_cache": hf_cache_vol},
)
def run_seed_remote(seed: int, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute a single independent seed across G=0..5 and all configured arms on
    one dedicated NVIDIA L4 GPU (~220-320s, well below the 900s hard cap).
    """
    _gpu_setup_environment()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[SEED {seed}] GPU={gpu_name} | PyTorch={torch.__version__}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], cache_dir="/hf_cache")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    corpus = _load_wikitext2_blocks(tokenizer, cfg)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], dtype=torch.float32, cache_dir="/hf_cache"
    ).to(device)
    w0_state_cpu = _snapshot_state_cpu(model)

    sr = _run_single_seed(
        seed=int(seed),
        model=model,
        w0_state_cpu=w0_state_cpu,
        tokenizer=tokenizer,
        corpus=corpus,
        cfg=cfg,
        device=device,
        n_generations=int(cfg["n_generations"]),
    )
    gpu_sec = time.perf_counter() - t_start
    sr["container_gpu_sec"] = float(gpu_sec)
    sr["gpu_name"] = gpu_name
    sr["train_blocks_sha256"] = corpus["provenance"]["train"]["selected_blocks_sha256"]
    sr["test_blocks_sha256"] = corpus["provenance"]["test"]["selected_blocks_sha256"]
    print(
        f"[SEED {seed}] Container finished in {gpu_sec:.2f}s (est ${gpu_sec * L4_USD_PER_SEC:.4f} on L4)",
        flush=True,
    )
    return sr


# ---------------------------------------------------------------------------
# Cross-Seed Aggregation, Eigen Fits, Anchor Reduction Tests & Markdown Report
# ---------------------------------------------------------------------------

def aggregate_results(remote_res: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    seed_runs = remote_res["seed_runs"]
    n_gens = int(cfg["n_generations"])
    arm_names = [a["name"] for a in cfg["arms"]]

    per_arm_summary: Dict[str, Any] = {}
    for arm in arm_names:
        by_gen: List[Dict[str, Any]] = []
        mean_ppls: List[float] = []
        mean_fidelities: List[float] = []

        for g in range(n_gens + 1):
            ppls = [sr["arms"][arm]["generations"][g]["test_ppl"] for sr in seed_runs]
            ce_bits = [sr["arms"][arm]["generations"][g]["test_ce_bits"] for sr in seed_runs]
            dbits = [sr["arms"][arm]["generations"][g]["delta_bits"] for sr in seed_runs]
            fids = [sr["arms"][arm]["generations"][g]["copy_fidelity"] for sr in seed_runs]
            ratios = [sr["arms"][arm]["generations"][g]["ppl_ratio_vs_g0"] for sr in seed_runs]
            uniqs = [
                float(sr["arms"][arm]["generations"][g]["generated_diversity"]["unique_tokens"])
                for sr in seed_runs
            ]
            h_toks = [
                sr["arms"][arm]["generations"][g]["generated_diversity"]["shannon_entropy_bits"]
                for sr in seed_runs
            ]
            h_tails = [
                sr["arms"][arm]["generations"][g]["generated_diversity"]["tail_entropy_bits"]
                for sr in seed_runs
            ]
            h_tail_cond = [
                sr["arms"][arm]["generations"][g]["generated_diversity"]["tail_cond_entropy_non_top100_bits"]
                for sr in seed_runs
            ]
            tail_m1000 = [
                sr["arms"][arm]["generations"][g]["generated_diversity"]["tail_mass_non_top1000"]
                for sr in seed_runs
            ]
            tail_u1000 = [
                float(sr["arms"][arm]["generations"][g]["generated_diversity"]["tail_unique_non_top1000"])
                for sr in seed_runs
            ]
            d4s = [
                sr["arms"][arm]["generations"][g]["generated_diversity"]["distinct_4"]
                for sr in seed_runs
            ]

            ppl_st = _mean_std(ppls)
            fid_st = _mean_std(fids)
            mean_ppls.append(ppl_st["mean"])
            mean_fidelities.append(fid_st["mean"])

            by_gen.append(
                {
                    "generation": int(g),
                    "test_ppl": ppl_st,
                    "test_ce_bits": _mean_std(ce_bits),
                    "delta_bits": _mean_std(dbits),
                    "copy_fidelity": fid_st,
                    "ppl_ratio_vs_g0": _mean_std(ratios),
                    "unique_tokens": _mean_std(uniqs),
                    "shannon_entropy_bits": _mean_std(h_toks),
                    "tail_entropy_bits": _mean_std(h_tails),
                    "tail_cond_entropy_non_top100_bits": _mean_std(h_tail_cond),
                    "tail_mass_non_top1000": _mean_std(tail_m1000),
                    "tail_unique_non_top1000": _mean_std(tail_u1000),
                    "distinct_4": _mean_std(d4s),
                    "per_seed_ppl": [float(x) for x in ppls],
                    "per_seed_delta_bits": [float(x) for x in dbits],
                }
            )

        # Eigen fit on 3-seed mean PPL trajectory AND per-seed Eigen fits
        eigen_from_mean_ppl = fit_eigen_copy_fidelity(list(range(n_gens + 1)), mean_ppls)
        # Also fit directly on 3-seed mean copy fidelity F_mean(G)
        gs = list(range(n_gens + 1))
        y_fmean = [math.log(f) for f in mean_fidelities]
        mu_fmean = -sum(g * y for g, y in zip(gs, y_fmean)) / float(sum(g * g for g in gs))
        yh_fmean = [-mu_fmean * g for g in gs]
        ym = sum(y_fmean) / len(y_fmean)
        sse_fm = sum((y - yh) ** 2 for y, yh in zip(y_fmean, yh_fmean))
        sst_fm = sum((y - ym) ** 2 for y in y_fmean)
        r2_log_fmean = 1.0 - (sse_fm / sst_fm) if sst_fm > 1e-15 else 0.0

        per_seed_mus = [sr["arms"][arm]["eigen_copy_fidelity_fit"]["mu_eff"] for sr in seed_runs]
        per_seed_r2_log = [sr["arms"][arm]["eigen_copy_fidelity_fit"]["r2_log"] for sr in seed_runs]
        per_seed_r2_lin = [sr["arms"][arm]["eigen_copy_fidelity_fit"]["r2_linear"] for sr in seed_runs]

        per_arm_summary[arm] = {
            "by_generation": by_gen,
            "eigen_fit_from_mean_ppl": eigen_from_mean_ppl,
            "eigen_fit_from_mean_fidelity": {
                "mu_eff": float(mu_fmean),
                "mu_eff_bits_per_gen": float(mu_fmean / math.log(2.0)),
                "r2_log": float(r2_log_fmean),
                "f_mean_observed": [float(x) for x in mean_fidelities],
                "f_mean_predicted": [float(math.exp(-mu_fmean * g)) for g in gs],
            },
            "eigen_fit_per_seed_summary": {
                "mu_eff": _mean_std(per_seed_mus),
                "r2_log": _mean_std(per_seed_r2_log),
                "r2_linear": _mean_std(per_seed_r2_lin),
                "per_seed_mu_eff": [float(x) for x in per_seed_mus],
                "per_seed_r2_log": [float(x) for x in per_seed_r2_log],
            },
        }

    # Anchor Reduction Tests (comparing every anchored arm vs ANCHOR_0PCT at G=5)
    anchor_reduction_tests: Dict[str, Any] = {}
    if "ANCHOR_0PCT" in arm_names:
        g0_ppls = [sr["g0_shared"]["test_ppl"] for sr in seed_runs]
        g5_0_ppls = [sr["arms"]["ANCHOR_0PCT"]["generations"][n_gens]["test_ppl"] for sr in seed_runs]
        g5_0_dbits = [sr["arms"]["ANCHOR_0PCT"]["generations"][n_gens]["delta_bits"] for sr in seed_runs]
        ratios_0 = [p5 / p0 for p5, p0 in zip(g5_0_ppls, g0_ppls)]

        for arm in arm_names:
            if arm == "ANCHOR_0PCT":
                continue
            g5_a_ppls = [sr["arms"][arm]["generations"][n_gens]["test_ppl"] for sr in seed_runs]
            g5_a_dbits = [sr["arms"][arm]["generations"][n_gens]["delta_bits"] for sr in seed_runs]
            ratios_a = [p5 / p0 for p5, p0 in zip(g5_a_ppls, g0_ppls)]

            per_seed_ppl_red_pct: List[float] = []
            per_seed_bits_red_pct: List[float] = []
            strict_lower_flags: List[bool] = []
            for p0, p0_5, pa_5, b0_5, ba_5 in zip(g0_ppls, g5_0_ppls, g5_a_ppls, g5_0_dbits, g5_a_dbits):
                strict_lower_flags.append(bool(pa_5 < p0_5))
                denom_p = p0_5 - p0
                per_seed_ppl_red_pct.append(
                    100.0 * (p0_5 - pa_5) / denom_p if abs(denom_p) > 1e-12 else 0.0
                )
                per_seed_bits_red_pct.append(
                    100.0 * (b0_5 - ba_5) / b0_5 if abs(b0_5) > 1e-12 else 0.0
                )

            mean_p0 = sum(g0_ppls) / len(g0_ppls)
            mean_p0_5 = sum(g5_0_ppls) / len(g5_0_ppls)
            mean_pa_5 = sum(g5_a_ppls) / len(g5_a_ppls)
            mean_b0_5 = sum(g5_0_dbits) / len(g5_0_dbits)
            mean_ba_5 = sum(g5_a_dbits) / len(g5_a_dbits)

            mean_ppl_red_pct = (
                100.0 * (mean_p0_5 - mean_pa_5) / (mean_p0_5 - mean_p0)
                if abs(mean_p0_5 - mean_p0) > 1e-12
                else 0.0
            )
            mean_bits_red_pct = (
                100.0 * (mean_b0_5 - mean_ba_5) / mean_b0_5
                if abs(mean_b0_5) > 1e-12
                else 0.0
            )

            anchor_reduction_tests[f"{arm}_vs_ANCHOR_0PCT"] = {
                "ratio_0pct_G5_over_G0": _mean_std(ratios_0),
                "ratio_0pct_from_mean_ppl": float(mean_p0_5 / mean_p0),
                "ratio_anchor_G5_over_G0": _mean_std(ratios_a),
                "ratio_anchor_from_mean_ppl": float(mean_pa_5 / mean_p0),
                "seeds_anchor_below_0pct_G5_count": int(sum(strict_lower_flags)),
                "seeds_total": int(len(strict_lower_flags)),
                "all_seeds_anchor_below_0pct_G5": bool(all(strict_lower_flags)),
                "per_seed_anchor_below_0pct_G5": strict_lower_flags,
                "ppl_drift_reduction_pct_from_means": float(mean_ppl_red_pct),
                "ppl_drift_reduction_pct_per_seed": _mean_std(per_seed_ppl_red_pct),
                "per_seed_ppl_drift_reduction_pct": [float(x) for x in per_seed_ppl_red_pct],
                "bits_drift_reduction_pct_from_means": float(mean_bits_red_pct),
                "bits_drift_reduction_pct_per_seed": _mean_std(per_seed_bits_red_pct),
                "paired_ttest_ppl_anchor_minus_0pct_G5": _paired_ttest(g5_a_ppls, g5_0_ppls),
                "paired_ttest_delta_bits_anchor_minus_0pct_G5": _paired_ttest(g5_a_dbits, g5_0_dbits),
            }

    return {
        "workstream": "G4-5_MODAL_WIKITEXT2_MODEL_COLLAPSE",
        "division": "div4_neural",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": cfg,
        "runtime": {
            "gpu_name": remote_res["gpu_name"],
            "model_param_count": remote_res["param_count"],
            "baselines_gpu_sec": float(remote_res["baselines_gpu_sec"]),
            "per_seed_gpu_sec": remote_res["per_seed_gpu_sec"],
            "total_gpu_sec": float(remote_res["total_gpu_sec"]),
            "parallel_wall_clock_sec": float(remote_res["parallel_wall_clock_sec"]),
            "l4_usd_per_hr": L4_USD_PER_HR,
            "l4_usd_per_sec": L4_USD_PER_SEC,
            "estimated_usd": float(remote_res["estimated_usd"]),
            "smoke_gpu_sec": remote_res.get("smoke_gpu_sec"),
            "smoke_estimated_usd": remote_res.get("smoke_estimated_usd"),
            "combined_gpu_sec_including_smoke": remote_res.get("combined_gpu_sec_including_smoke"),
            "combined_estimated_usd_including_smoke": remote_res.get("combined_estimated_usd_including_smoke"),
        },
        "dataset_provenance": remote_res["dataset_provenance"],
        "real_train_corpus_diversity": remote_res["real_train_corpus_diversity"],
        "real_test_corpus_diversity": remote_res["real_test_corpus_diversity"],
        "dead_rock_checks": remote_res["dead_rock_checks"],
        "random_weight_null_check": remote_res["random_weight_null_check"],
        "pretrained_base_eval": remote_res["pretrained_base_eval"],
        "summary_by_arm": per_arm_summary,
        "anchor_reduction_tests": anchor_reduction_tests,
        "seed_runs": seed_runs,
    }


def render_summary_markdown(payload: Dict[str, Any]) -> str:
    cfg = payload["config"]
    rt = payload["runtime"]
    prov = payload["dataset_provenance"]
    dr = payload["dead_rock_checks"][0]
    rn = payload["random_weight_null_check"]
    pre = payload["pretrained_base_eval"]
    rdiv = payload["real_train_corpus_diversity"]

    lines: List[str] = [
        "# Gate 4 Workstream G4-5: Direct Open-Weight `gpt2` (124M) Recursive Model Collapse on Real HuggingFace `WikiText-2` (`G = 0..5`)",
        "",
        f"- **Timestamp (UTC):** `{payload['timestamp_utc']}`",
        f"- **Division:** `{payload['division']}`",
        f"- **Model:** `{cfg['model_name']}` (`{rt['model_param_count']:,}` parameters, fresh pretrained weights restored each generation — exact Shumailov 2024 protocol)",
        f"- **Dataset:** `{prov['dataset_name']}` / `{prov['dataset_config']}` (real HuggingFace open-source corpus)",
        f"- **Hardware & Cost:** Modal `{rt['gpu_name']}` (`timeout=900s, retries=0`), total billed GPU time `{rt['total_gpu_sec']:.2f}s` (`{rt['total_gpu_sec']/60.0:.2f} GPU-min`, parallel wall-clock `{rt['parallel_wall_clock_sec']:.2f}s`), full-sweep estimated cost **`${rt['estimated_usd']:.4f}`** at `${rt['l4_usd_per_hr']:.2f}/hr`"
        + (
            f" (combined with prior smoke run: `{rt['combined_gpu_sec_including_smoke']:.2f}s` = **`${rt['combined_estimated_usd_including_smoke']:.4f}`**)"
            if rt.get("combined_estimated_usd_including_smoke") is not None
            else ""
        ),
        f"- **Seeds:** `{cfg['seeds']}` (`N = {len(cfg['seeds'])}` independent seeds)",
        f"- **Protocol:** `N_seq = {cfg['n_train_blocks']}` blocks (`seq_len = {cfg['seq_len']}`, `65,536` train tokens), disjoint `N_test = {cfg['n_test_blocks']}` blocks (`32,768` test tokens), `epochs = {cfg['epochs']}`, `lr = {cfg['lr']}`, `batch_size = {cfg['batch_size']}`, `prompt_len = {cfg['prompt_len']}`, sampling=`{cfg['sampling_mode']}` (`T={cfg['temperature']}, top_p={cfg['top_p']}, num_beams={cfg['num_beams']}`).",
        "",
        "## 1. Real Dataset Provenance (SHA-256)",
        "",
        f"- **Train split (`{prov['train']['selected_blocks']}` × `{prov['seq_len']}` = `{prov['train']['selected_tokens']:,}` tokens):**",
        f"  - Selected blocks SHA-256: `{prov['train']['selected_blocks_sha256']}`",
        f"  - Full tokenized split (`{prov['train']['total_split_tokens']:,}` tokens) SHA-256: `{prov['train']['full_split_tokens_sha256']}`",
        f"- **Test split (`{prov['test']['selected_blocks']}` × `{prov['seq_len']}` = `{prov['test']['selected_tokens']:,}` tokens, strictly disjoint, overlap=`{prov['exact_train_test_block_overlap']}`):**",
        f"  - Selected blocks SHA-256: `{prov['test']['selected_blocks_sha256']}`",
        f"  - Full tokenized split (`{prov['test']['total_split_tokens']:,}` tokens) SHA-256: `{prov['test']['full_split_tokens_sha256']}`",
        f"- **Real WikiText-2 Train Continuation Reference:** `unique_tokens = {rdiv['unique_tokens']}`, `H_unigram = {rdiv['shannon_entropy_bits']:.4f}` bits, `H_tail(>top100) = {rdiv['tail_entropy_bits']:.4f}` bits, `tail_mass(>top1000) = {rdiv['tail_mass_non_top1000']:.4f}`, `distinct_4 = {rdiv['distinct_4']:.4f}`.",
        "",
        "## 2. Mandatory Sanity & Null Controls",
        "",
        "| Control | Test PPL | Test CE (bits/tok) | `C_step` | `C_step_cond` | `C_mem` | `C_equi` | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        f"| **Dead-Rock (`gpt2` Zero-Head)** | `{dr['test_ppl']:.2f}` (exp `{dr['expected_uniform_ppl']:.1f}`) | `{dr['test_ce_bits']:.6f}` (exp `{dr['expected_uniform_ce_bits']:.6f}`) | `{dr['c_step']:.6f}` | `{dr['c_step_cond']:.6f}` | `{dr['c_mem']:.6f}` | `{dr['c_equi']:.6f}` | **PASS={dr['passed']}** |",
        f"| **Random-Weight Null (`gpt2` 124M untrained)** | `{rn['test_ppl']:.2f}` | `{rn['test_ce_bits']:.4f}` | `{rn['c_step']:.4f}` | `{rn['c_step_cond']:.4f}` | `{rn['c_mem']:.4f}` | `{rn['c_equi']:.4f}` | Null baseline |",
        f"| **Pretrained Untouched `gpt2` (`G = -1`)** | `{pre['test_ppl']:.3f}` | `{pre['test_ce_bits']:.4f}` | `{pre['c_step']:.4f}` | `{pre['c_step_cond']:.4f}` | `{pre['c_mem']:.4f}` | `{pre['c_equi']:.4f}` | Base reference |",
        "",
        "## 3. Recursive Model Collapse Trajectories (`G = 0..5`, Mean ± Std across N = 3 Seeds)",
        "",
    ]

    for arm_name, arm_sum in payload["summary_by_arm"].items():
        lines.append(f"### Arm `{arm_name}`")
        lines.append("")
        lines.append(
            "| Gen | Test PPL (mean ± std) | Test CE (bits/tok) | `delta_bits` | Copy Fidelity `F(G)` | Unique Tokens | Shannon `H` (bits) | Tail `H(>top100)` (bits) | Tail Mass `(>top1000)` | Distinct-4 |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in arm_sum["by_generation"]:
            lines.append(
                f"| `G={row['generation']}` "
                f"| `{row['test_ppl']['mean']:.3f} ± {row['test_ppl']['std']:.3f}` "
                f"| `{row['test_ce_bits']['mean']:.4f} ± {row['test_ce_bits']['std']:.4f}` "
                f"| `{row['delta_bits']['mean']:+.4f} ± {row['delta_bits']['std']:.4f}` "
                f"| `{row['copy_fidelity']['mean']:.4f} ± {row['copy_fidelity']['std']:.4f}` "
                f"| `{row['unique_tokens']['mean']:.1f} ± {row['unique_tokens']['std']:.1f}` "
                f"| `{row['shannon_entropy_bits']['mean']:.4f} ± {row['shannon_entropy_bits']['std']:.4f}` "
                f"| `{row['tail_entropy_bits']['mean']:.4f} ± {row['tail_entropy_bits']['std']:.4f}` "
                f"| `{row['tail_mass_non_top1000']['mean']:.4f} ± {row['tail_mass_non_top1000']['std']:.4f}` "
                f"| `{row['distinct_4']['mean']:.4f} ± {row['distinct_4']['std']:.4f}` |"
            )
        ef = arm_sum["eigen_fit_from_mean_ppl"]
        ef_s = arm_sum["eigen_fit_per_seed_summary"]
        lines.append("")
        lines.append(
            f"- **Direct Eigen Copy-Fidelity Fit** `F(G) = PPL(0)/PPL(G) = exp(-mu_eff * G)` (OLS through origin on `ln F(G)`):"
        )
        lines.append(
            f"  - From 3-seed mean PPL: `mu_eff = {ef['mu_eff']:.5f}` nats/gen (`{ef['mu_eff_bits_per_gen']:.5f}` bits/gen), "
            f"`R^2_log = {ef['r2_log']:.5f}`, `R^2_linear = {ef['r2_linear']:.5f}`, `RMSE_log = {ef['rmse_log']:.5f}`"
        )
        lines.append(
            f"  - Per-seed mean ± std: `mu_eff = {ef_s['mu_eff']['mean']:.5f} ± {ef_s['mu_eff']['std']:.5f}`, "
            f"`R^2_log = {ef_s['r2_log']['mean']:.5f} ± {ef_s['r2_log']['std']:.5f}`"
        )
        lines.append("")

    lines.append("## 4. Anchor Reduction Tests (`G = 5` vs `ANCHOR_0PCT`)")
    lines.append("")
    for comp_name, st in payload["anchor_reduction_tests"].items():
        tt_ppl = st["paired_ttest_ppl_anchor_minus_0pct_G5"]
        tt_bits = st["paired_ttest_delta_bits_anchor_minus_0pct_G5"]
        lines.extend(
            [
                f"### `{comp_name}`",
                "",
                f"- `PPL_0pct(G5) / PPL(G0)`: `{st['ratio_0pct_G5_over_G0']['mean']:.4f} ± {st['ratio_0pct_G5_over_G0']['std']:.4f}` (from mean PPL: `{st['ratio_0pct_from_mean_ppl']:.4f}`)",
                f"- `PPL_anchor(G5) / PPL(G0)`: `{st['ratio_anchor_G5_over_G0']['mean']:.4f} ± {st['ratio_anchor_G5_over_G0']['std']:.4f}` (from mean PPL: `{st['ratio_anchor_from_mean_ppl']:.4f}`)",
                f"- **Strict Per-Seed Win (`PPL_anchor(G5) < PPL_0pct(G5)`):** `{st['seeds_anchor_below_0pct_G5_count']}/{st['seeds_total']}` (`all_seeds = {st['all_seeds_anchor_below_0pct_G5']}`)",
                f"- **PPL Drift Reduction `%`:** `{st['ppl_drift_reduction_pct_from_means']:.2f}%` (per-seed mean ± std: `{st['ppl_drift_reduction_pct_per_seed']['mean']:.2f}% ± {st['ppl_drift_reduction_pct_per_seed']['std']:.2f}%`)",
                f"- **Cross-Entropy Bits Drift Reduction `%`:** `{st['bits_drift_reduction_pct_from_means']:.2f}%` (per-seed mean ± std: `{st['bits_drift_reduction_pct_per_seed']['mean']:.2f}% ± {st['bits_drift_reduction_pct_per_seed']['std']:.2f}%`)",
                f"- **Paired t-test on `PPL(G5)` (`anchor - 0pct`):** `mean_diff = {tt_ppl['mean_diff']:+.3f}`, `t({tt_ppl['df']}) = {tt_ppl['t_stat']:+.3f}`, `Cohen_dz = {tt_ppl['cohen_dz']:+.2f}`, `p_less = {tt_ppl['p_less']:.5f}`, `p_two_sided = {tt_ppl['p_two_sided']:.5f}`",
                f"- **Paired t-test on `delta_bits(G5)` (`anchor - 0pct`):** `mean_diff = {tt_bits['mean_diff']:+.4f}`, `t({tt_bits['df']}) = {tt_bits['t_stat']:+.3f}`, `Cohen_dz = {tt_bits['cohen_dz']:+.2f}`, `p_less = {tt_bits['p_less']:.5f}`",
                "",
            ]
        )

    lines.append("## 5. Per-Seed Exact Test Perplexities (`G = 0..5`)")
    lines.append("")
    lines.append("| Seed | Arm | G=0 | G=1 | G=2 | G=3 | G=4 | G=5 | `PPL(G5)/PPL(G0)` | `mu_eff` | `R^2_log` |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sr in payload["seed_runs"]:
        for arm_name, ares in sr["arms"].items():
            ppls = [r["test_ppl"] for r in ares["generations"]]
            ef = ares["eigen_copy_fidelity_fit"]
            lines.append(
                f"| `{sr['seed']}` | `{arm_name}` | "
                + " | ".join(f"`{p:.3f}`" for p in ppls)
                + f" | `{ppls[-1]/ppls[0]:.4f}` | `{ef['mu_eff']:.5f}` | `{ef['r2_log']:.5f}` |"
            )

    lines.append("")
    lines.append("## 6. Qualitative Samples (Seed 101, Real WikiText-2 Prefixes -> Continuations)")
    lines.append("")
    s0 = payload["seed_runs"][0]["sample_decoded_blocks"]
    for block_key in ["block_0", "block_100", "block_256"]:
        lines.append(f"### `{block_key}`")
        lines.append("")
        for k, block_map in s0.items():
            if block_key in block_map:
                clean = block_map[block_key].replace("\n", " ").strip()[:320]
                lines.append(f"- **`{k}`:** `{clean}`")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Local Entrypoint
# ---------------------------------------------------------------------------

def _parse_arms(arms_csv: str) -> List[Dict[str, Any]]:
    arms: List[Dict[str, Any]] = []
    for tok in arms_csv.split(","):
        tok = tok.strip()
        if not tok:
            continue
        pct = int(tok)
        arms.append({"name": f"ANCHOR_{pct}PCT", "anchor_frac": pct / 100.0})
    assert arms, "Must specify at least one arm"
    return arms


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    sampling_mode: str = DEFAULT_CONFIG["sampling_mode"],
    temperature: float = DEFAULT_CONFIG["temperature"],
    top_p: float = DEFAULT_CONFIG["top_p"],
    num_beams: int = DEFAULT_CONFIG["num_beams"],
    epochs: int = DEFAULT_CONFIG["epochs"],
    lr: float = DEFAULT_CONFIG["lr"],
    batch_size: int = DEFAULT_CONFIG["batch_size"],
    arms: str = "0,10",
    mask_prefix_loss: bool = False,
) -> None:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["sampling_mode"] = str(sampling_mode)
    cfg["temperature"] = float(temperature)
    cfg["top_p"] = float(top_p)
    cfg["num_beams"] = int(num_beams)
    cfg["epochs"] = int(epochs)
    cfg["lr"] = float(lr)
    cfg["batch_size"] = int(batch_size)
    cfg["arms"] = _parse_arms(arms)
    cfg["mask_prefix_loss"] = bool(mask_prefix_loss)

    if mode == "smoke":
        print(
            "=== Running MANDATORY Modal GPU Smoke Check (L4, timeout=900, retries=0) ===\n"
            f"  sampling={cfg['sampling_mode']} T={cfg['temperature']} top_p={cfg['top_p']} "
            f"beams={cfg['num_beams']} epochs={cfg['epochs']} lr={cfg['lr']} bsz={cfg['batch_size']} "
            f"arms={[a['name'] for a in cfg['arms']]}",
            flush=True,
        )
        smoke = run_smoke_remote.remote(cfg)
        SMOKE_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(SMOKE_JSON_PATH, "w", encoding="utf-8") as fh:
            json.dump(smoke, fh, indent=2, sort_keys=True, allow_nan=False)
        print(
            f"\n=== SMOKE COMPLETE: {smoke['wall_clock_sec']:.2f}s GPU "
            f"(est ${smoke['estimated_usd']:.4f} on L4) -> {SMOKE_JSON_PATH} ===",
            flush=True,
        )
        sr = smoke["seed_run"]
        for arm_name, ares in sr["arms"].items():
            ef = ares["eigen_copy_fidelity_fit"]
            ppls = [r["test_ppl"] for r in ares["generations"]]
            uniqs = [r["generated_diversity"]["unique_tokens"] for r in ares["generations"]]
            print(
                f"  {arm_name:12s}: PPLs={[round(p, 2) for p in ppls]} "
                f"(G5/G0={ppls[-1]/ppls[0]:.3f}) | uniqs={uniqs} | "
                f"mu_eff={ef['mu_eff']:.4f} R2_log={ef['r2_log']:.4f}",
                flush=True,
            )
        return

    if mode != "full":
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'smoke' or 'full')")

    print(
        "=== Running FULL G4-5 WikiText-2 Recursive Model Collapse Sweep on Modal L4 (Parallel Seeds) ===\n"
        f"  seeds={cfg['seeds']} arms={[a['name'] for a in cfg['arms']]} "
        f"sampling={cfg['sampling_mode']} T={cfg['temperature']} top_p={cfg['top_p']} "
        f"beams={cfg['num_beams']} epochs={cfg['epochs']} lr={cfg['lr']} bsz={cfg['batch_size']}",
        flush=True,
    )
    t_wall0 = time.perf_counter()
    base_call = run_baselines_remote.spawn(cfg)
    seed_calls = [run_seed_remote.spawn(int(s), cfg) for s in cfg["seeds"]]

    base_res = base_call.get()
    seed_runs = [c.get() for c in seed_calls]
    parallel_wall_sec = time.perf_counter() - t_wall0

    # Cryptographic provenance verification across every parallel container
    exp_train_sha = base_res["dataset_provenance"]["train"]["selected_blocks_sha256"]
    exp_test_sha = base_res["dataset_provenance"]["test"]["selected_blocks_sha256"]
    for sr in seed_runs:
        assert sr["train_blocks_sha256"] == exp_train_sha, (
            f"Train SHA mismatch on seed {sr['seed']}: {sr['train_blocks_sha256']} != {exp_train_sha}"
        )
        assert sr["test_blocks_sha256"] == exp_test_sha, (
            f"Test SHA mismatch on seed {sr['seed']}: {sr['test_blocks_sha256']} != {exp_test_sha}"
        )

    per_seed_gpu_sec = {str(sr["seed"]): float(sr["container_gpu_sec"]) for sr in seed_runs}
    total_gpu_sec = float(base_res["gpu_sec"]) + sum(per_seed_gpu_sec.values())
    estimated_usd = total_gpu_sec * L4_USD_PER_SEC

    smoke_gpu_sec = None
    smoke_est_usd = None
    combined_gpu_sec = None
    combined_est_usd = None
    if SMOKE_JSON_PATH.exists():
        try:
            with open(SMOKE_JSON_PATH, "r", encoding="utf-8") as fh:
                sm = json.load(fh)
            smoke_gpu_sec = float(sm["wall_clock_sec"])
            smoke_est_usd = float(sm["estimated_usd"])
            combined_gpu_sec = total_gpu_sec + smoke_gpu_sec
            combined_est_usd = estimated_usd + smoke_est_usd
        except Exception:
            pass

    remote_res = {
        "gpu_name": base_res["gpu_name"],
        "param_count": base_res["param_count"],
        "baselines_gpu_sec": float(base_res["gpu_sec"]),
        "per_seed_gpu_sec": per_seed_gpu_sec,
        "total_gpu_sec": float(total_gpu_sec),
        "parallel_wall_clock_sec": float(parallel_wall_sec),
        "estimated_usd": float(estimated_usd),
        "smoke_gpu_sec": smoke_gpu_sec,
        "smoke_estimated_usd": smoke_est_usd,
        "combined_gpu_sec_including_smoke": combined_gpu_sec,
        "combined_estimated_usd_including_smoke": combined_est_usd,
        "dataset_provenance": base_res["dataset_provenance"],
        "real_train_corpus_diversity": base_res["real_train_corpus_diversity"],
        "real_test_corpus_diversity": base_res["real_test_corpus_diversity"],
        "dead_rock_checks": base_res["dead_rock_checks"],
        "random_weight_null_check": base_res["random_weight_null_check"],
        "pretrained_base_eval": base_res["pretrained_base_eval"],
        "seed_runs": seed_runs,
    }
    payload = aggregate_results(remote_res, cfg)

    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=False)

    summary_md = render_summary_markdown(payload)
    with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as fh:
        fh.write(summary_md)

    print(
        f"\n=== FULL G4-5 SWEEP COMPLETE: {payload['runtime']['total_gpu_sec']:.2f}s total GPU "
        f"(parallel wall={payload['runtime']['parallel_wall_clock_sec']:.2f}s, "
        f"est ${payload['runtime']['estimated_usd']:.4f} on L4) ===\n"
        f"  JSON: {RESULTS_JSON_PATH}\n"
        f"  MD:   {SUMMARY_MD_PATH}",
        flush=True,
    )
    if combined_est_usd is not None:
        print(
            f"  Combined total (smoke + full): {combined_gpu_sec:.2f}s GPU = ${combined_est_usd:.4f}",
            flush=True,
        )
    for comp, st in payload["anchor_reduction_tests"].items():
        print(
            f"  {comp}: ratio_0pct={st['ratio_0pct_from_mean_ppl']:.4f}, "
            f"ratio_anchor={st['ratio_anchor_from_mean_ppl']:.4f}, "
            f"wins={st['seeds_anchor_below_0pct_G5_count']}/{st['seeds_total']}, "
            f"ppl_drift_reduction={st['ppl_drift_reduction_pct_from_means']:.2f}%",
            flush=True,
        )
