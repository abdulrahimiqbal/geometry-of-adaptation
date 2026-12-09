#!/usr/bin/env python3
"""
Division V — Blind Oracle & Cryptographic Telemetry Bus (Project Cartography).

Pure Python 3 standard-library infrastructure providing:
  1. Canonical SHA-256 hashing for files and sorted-key JSON objects.
  2. Append-only artifact ledger (ledger.jsonl) with integrity verification.
  3. Cryptographic pre-registration (preregistrations.jsonl) and commit-verified
     evaluation logging (evaluations.jsonl).
  4. Immutable falsification / killed-hypothesis registry (DEAD_ENDS.jsonl).
  5. Automated Dead-Rock 0.00-bit verification audits on Gate 1 universe datasets.
  6. Zero-Leak anonymization & case-insensitive substring recall-firewall for
     Gate 2 empirical anchor records.
  7. Unified telemetry validation helper.

All JSONL writes use exclusive advisory file locks (fcntl.flock) and fsync so
concurrent divisions writing to the shared bus cannot interleave or corrupt lines.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

ORACLE_DIR: Path = Path(__file__).resolve().parent

LEDGER_FILENAME = "ledger.jsonl"
PREREG_FILENAME = "preregistrations.jsonl"
EVAL_FILENAME = "evaluations.jsonl"
DEAD_ENDS_FILENAME = "DEAD_ENDS.jsonl"

DEAD_ROCK_METRICS: Tuple[str, ...] = ("c_step", "c_mem", "c_equi")

UNIFIED_TELEMETRY_FIELDS: Tuple[str, ...] = (
    "k_eff",
    "i_env",
    "c_step",
    "c_mem",
    "c_equi",
    "c_scale",
    "c_copy",
    "depth",
    "one_edit_spectrum",
    "lesion_f",
    "recall_flag",
    "sha256",
)

# Identifying metadata keys stripped unconditionally during Gate 2 anonymization.
# Keys are matched case-insensitively.
STRIPPED_METADATA_KEYS: Set[str] = {
    "title",
    "paper_title",
    "paper",
    "paper_id",
    "anchor_name",
    "anchor_paper",
    "citation",
    "citations",
    "doi",
    "url",
    "pmid",
    "arxiv",
    "journal",
    "venue",
    "year",
    "author",
    "authors",
    "first_author",
    "lab",
    "institution",
    "source",
    "source_paper",
    "reference",
    "references",
    "provenance",
    "species",
    "organism",
    "taxon",
    "strain",
    "tissue",
    "cell_type",
    "biological_name",
    "common_name",
    "system_name",
    "system_id",
    "system",
    "substrate_name",
    "model_name",
    "dataset_name",
    "benchmark_name",
    "name",
    "original_id",
    "chemical",
    "chemicals",
    "drug",
    "drugs",
    "reagent",
    "reagents",
    "compound",
    "compounds",
    "gene",
    "genes",
    "protein",
    "proteins",
    "pathway",
    "pathways",
    "description_raw",
    "notes_raw",
}

# System-level identifier keys used to group flat rows into consistent SYS_XX IDs.
SYSTEM_ID_CANDIDATE_KEYS: Tuple[str, ...] = (
    "system_name",
    "system_id",
    "system",
    "paper_id",
    "paper_title",
    "paper",
    "anchor_name",
    "name",
    "id",
    "original_id",
)

# Condition-level identifier keys stripped and mapped into COND_XX tokens.
CONDITION_LABEL_KEYS: Set[str] = {
    "condition",
    "condition_id",
    "condition_name",
    "condition_label",
    "perturbation",
    "perturbation_name",
    "treatment",
    "regime",
    "regime_name",
    "knockout",
    "mutant",
    "dosage_label",
    "label",
    "name",
    "id",
}

# Container keys holding condition / perturbation sub-records.
CONDITION_LIST_KEYS: Set[str] = {
    "conditions",
    "perturbations",
    "regimes",
    "experiments",
    "trials",
}

# Edge endpoint keys inside graph descriptors.
EDGE_ENDPOINT_KEYS: Tuple[str, ...] = (
    "source",
    "target",
    "src",
    "dst",
    "u",
    "v",
    "from",
    "to",
)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------


class OracleIntegrityError(ValueError):
    """Raised when a cryptographic commit, ledger, or epistemic check fails."""

    def __init__(self, message: str, report: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.report = report


class DeadRockLeakError(OracleIntegrityError):
    """Raised loudly whenever any dead-rock control leaks > tol bits or is missing."""


class LeakFirewallError(OracleIntegrityError, AssertionError):
    """Raised loudly when any banned token leaks into a blind packet."""


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision and trailing Z."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_oracle_dir(oracle_dir: Optional[Union[str, Path]] = None) -> Path:
    return Path(oracle_dir).resolve() if oracle_dir is not None else ORACLE_DIR


def _is_real_number(val: Any) -> bool:
    """True for int/float, strictly False for bool (since bool subclasses int)."""
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _canonical_json(obj: Any) -> str:
    """Canonical sorted-key JSON string (strictly forbidding NaN/Infinity)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Atomically append a single canonical JSON line with exclusive flock + fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _canonical_json(record) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read all non-empty lines from a JSONL file. Returns [] if file does not exist."""
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise OracleIntegrityError(
                    f"Corrupted JSONL line {lineno} in {path}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise OracleIntegrityError(
                    f"Expected JSON object on line {lineno} in {path}, got {type(obj).__name__}"
                )
            records.append(obj)
    return records


def _format_token(prefix: str, index: int) -> str:
    """Format neutral IDs like SYS_01, COND_01, NODE_01."""
    return f"{prefix}_{index:02d}"


# ---------------------------------------------------------------------------
# 1. Canonical Cryptographic Hashing
# ---------------------------------------------------------------------------


def sha256_file(path: Union[str, Path]) -> str:
    """Compute lowercase SHA-256 hex digest of a file on disk."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found for SHA-256: {p}")
    if not p.is_file():
        raise IsADirectoryError(f"Expected regular file for SHA-256, got: {p}")
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj: Any) -> str:
    """Compute lowercase SHA-256 hex digest of a canonical sorted-key JSON object."""
    canonical = _canonical_json(obj)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 2. Artifact Ledger Registry & Verification
# ---------------------------------------------------------------------------


def register_artifact(
    name: str,
    filepath: Union[str, Path],
    division: str,
    metadata: Optional[Dict[str, Any]] = None,
    *,
    oracle_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Hash an artifact file and append its immutable record to ledger.jsonl.

    Schema: {timestamp, name, division, filepath, sha256, bytes, metadata}
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Artifact name must be a non-empty string.")
    if not isinstance(division, str) or not division.strip():
        raise ValueError("Division must be a non-empty string.")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("metadata must be a dict or None.")

    resolved = Path(filepath).resolve()
    digest = sha256_file(resolved)
    n_bytes = resolved.stat().st_size

    entry: Dict[str, Any] = {
        "timestamp": _utc_now_iso(),
        "name": name,
        "division": division,
        "filepath": str(resolved),
        "sha256": digest,
        "bytes": n_bytes,
        "metadata": copy.deepcopy(metadata) if metadata is not None else {},
    }
    # Validate JSON serializability (no NaN/Inf) before writing
    _canonical_json(entry)

    ledger_path = _resolve_oracle_dir(oracle_dir) / LEDGER_FILENAME
    _append_jsonl(ledger_path, entry)
    return entry


def verify_ledger(
    *,
    oracle_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Verify that every artifact registered in ledger.jsonl still exists on disk
    and matches its recorded byte size and SHA-256 digest.
    """
    ledger_path = _resolve_oracle_dir(oracle_dir) / LEDGER_FILENAME
    if not ledger_path.exists():
        return {
            "ok": True,
            "ledger_path": str(ledger_path),
            "total": 0,
            "verified": 0,
            "failed": 0,
            "failures": [],
        }

    total = 0
    verified = 0
    failures: List[Dict[str, Any]] = []

    with open(ledger_path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            total += 1
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError as exc:
                failures.append(
                    {
                        "line": lineno,
                        "reason": "CORRUPT_JSONL",
                        "detail": str(exc),
                    }
                )
                continue

            if not isinstance(entry, dict):
                failures.append(
                    {
                        "line": lineno,
                        "reason": "INVALID_ENTRY_TYPE",
                        "detail": f"Expected dict, got {type(entry).__name__}",
                    }
                )
                continue

            required = ("name", "filepath", "sha256", "bytes")
            missing = [k for k in required if k not in entry]
            if missing:
                failures.append(
                    {
                        "line": lineno,
                        "name": entry.get("name"),
                        "reason": "MISSING_LEDGER_FIELDS",
                        "missing": missing,
                    }
                )
                continue

            fpath = Path(entry["filepath"])
            if not fpath.exists():
                failures.append(
                    {
                        "line": lineno,
                        "name": entry["name"],
                        "filepath": entry["filepath"],
                        "reason": "FILE_MISSING",
                    }
                )
                continue
            if not fpath.is_file():
                failures.append(
                    {
                        "line": lineno,
                        "name": entry["name"],
                        "filepath": entry["filepath"],
                        "reason": "NOT_A_FILE",
                    }
                )
                continue

            actual_bytes = fpath.stat().st_size
            actual_sha = sha256_file(fpath)
            reasons: List[str] = []
            if actual_bytes != entry["bytes"]:
                reasons.append("SIZE_MISMATCH")
            if actual_sha != entry["sha256"]:
                reasons.append("SHA256_MISMATCH")

            if reasons:
                failures.append(
                    {
                        "line": lineno,
                        "name": entry["name"],
                        "filepath": entry["filepath"],
                        "reason": ",".join(reasons),
                        "expected_sha256": entry["sha256"],
                        "actual_sha256": actual_sha,
                        "expected_bytes": entry["bytes"],
                        "actual_bytes": actual_bytes,
                    }
                )
            else:
                verified += 1

    return {
        "ok": len(failures) == 0,
        "ledger_path": str(ledger_path),
        "total": total,
        "verified": verified,
        "failed": len(failures),
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 3. Cryptographic Pre-Registration & Commit-Verified Scoring
# ---------------------------------------------------------------------------


def preregister_prediction(
    pred_id: str,
    division: str,
    payload: Any,
    *,
    oracle_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Cryptographically commit a prediction payload BEFORE evaluation runs.

    Appends {timestamp, pred_id, division, prediction_sha256, prediction_payload, status}
    to preregistrations.jsonl. Rejects duplicate pred_id values to preserve immutability.
    """
    if not isinstance(pred_id, str) or not pred_id.strip():
        raise ValueError("pred_id must be a non-empty string.")
    if not isinstance(division, str) or not division.strip():
        raise ValueError("division must be a non-empty string.")

    pred_sha = sha256_obj(payload)
    entry: Dict[str, Any] = {
        "timestamp": _utc_now_iso(),
        "pred_id": pred_id,
        "division": division,
        "prediction_sha256": pred_sha,
        "prediction_payload": copy.deepcopy(payload),
        "status": "PREREGISTERED",
    }
    line = _canonical_json(entry) + "\n"

    prereg_path = _resolve_oracle_dir(oracle_dir) / PREREG_FILENAME
    prereg_path.parent.mkdir(parents=True, exist_ok=True)

    # Atomic duplicate check + append under a single exclusive file lock.
    with open(prereg_path, "a+", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            for lineno, raw in enumerate(fh, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    existing = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise OracleIntegrityError(
                        f"Corrupted preregistrations.jsonl at line {lineno}: {exc}"
                    ) from exc
                if isinstance(existing, dict) and existing.get("pred_id") == pred_id:
                    raise OracleIntegrityError(
                        f"Duplicate pre-registration forbidden: pred_id='{pred_id}' "
                        f"already committed with sha256={existing.get('prediction_sha256')}."
                    )
            fh.seek(0, os.SEEK_END)
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    return entry


def score_preregistration(
    pred_id: str,
    observed: Any,
    score_summary: Any,
    *,
    expected_sha256: Optional[str] = None,
    prediction_payload: Optional[Any] = None,
    oracle_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Verify pre-registration commit integrity for pred_id and append a scored
    evaluation record to evaluations.jsonl.

    Integrity checks enforced before scoring is logged:
      1. pred_id exists uniquely in preregistrations.jsonl.
      2. Recomputed sha256_obj(registered prediction_payload) matches stored
         prediction_sha256 (detects post-hoc tampering of preregistrations.jsonl).
      3. If expected_sha256 is supplied, it matches the registered commit hash.
      4. If prediction_payload is supplied, its SHA-256 matches the registered commit hash.
    """
    if not isinstance(pred_id, str) or not pred_id.strip():
        raise ValueError("pred_id must be a non-empty string.")

    base = _resolve_oracle_dir(oracle_dir)
    prereg_path = base / PREREG_FILENAME
    eval_path = base / EVAL_FILENAME

    preregs = _read_jsonl(prereg_path)
    matches = [r for r in preregs if r.get("pred_id") == pred_id]
    if not matches:
        raise OracleIntegrityError(
            f"Cannot score unregistered prediction: pred_id='{pred_id}' not found in {prereg_path}."
        )
    if len(matches) > 1:
        raise OracleIntegrityError(
            f"Integrity failure: multiple pre-registrations found for pred_id='{pred_id}'."
        )

    prereg = matches[0]
    registered_sha = prereg.get("prediction_sha256")
    if not isinstance(registered_sha, str) or len(registered_sha) != 64:
        raise OracleIntegrityError(
            f"Malformed prediction_sha256 for pred_id='{pred_id}': {registered_sha!r}"
        )

    recomputed_sha = sha256_obj(prereg.get("prediction_payload"))
    if recomputed_sha != registered_sha:
        raise OracleIntegrityError(
            f"TAMPER DETECTED for pred_id='{pred_id}': stored prediction_sha256 "
            f"({registered_sha}) != recomputed payload SHA-256 ({recomputed_sha})."
        )

    if expected_sha256 is not None and expected_sha256 != registered_sha:
        raise OracleIntegrityError(
            f"Commit hash mismatch for pred_id='{pred_id}': expected_sha256 "
            f"({expected_sha256}) != registered prediction_sha256 ({registered_sha})."
        )

    if prediction_payload is not None:
        supplied_sha = sha256_obj(prediction_payload)
        if supplied_sha != registered_sha:
            raise OracleIntegrityError(
                f"Prediction payload substitution detected for pred_id='{pred_id}': "
                f"supplied payload SHA-256 ({supplied_sha}) != registered ({registered_sha})."
            )

    observed_sha = sha256_obj(observed)
    score_sha = sha256_obj(score_summary)

    eval_entry: Dict[str, Any] = {
        "timestamp": _utc_now_iso(),
        "pred_id": pred_id,
        "division": prereg.get("division", ""),
        "prereg_timestamp": prereg.get("timestamp", ""),
        "prediction_sha256": registered_sha,
        "verified_sha256": recomputed_sha,
        "commit_verified": True,
        "observed_sha256": observed_sha,
        "score_summary_sha256": score_sha,
        "observed": copy.deepcopy(observed),
        "score_summary": copy.deepcopy(score_summary),
        "status": "SCORED",
    }
    _append_jsonl(eval_path, eval_entry)
    return eval_entry


# ---------------------------------------------------------------------------
# 4. Immutable Dead-Ends Ledger
# ---------------------------------------------------------------------------


def log_dead_end(
    hypothesis_id: str,
    target: str,
    killed_by: str,
    reason: str,
    metrics: Any,
    artifact_sha256: str = "",
    *,
    oracle_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Append an immutable falsification record to DEAD_ENDS.jsonl.

    Schema: {timestamp, hypothesis_id, target, killed_by, reason, metrics, artifact_sha256}
    """
    for field_name, val in (
        ("hypothesis_id", hypothesis_id),
        ("target", target),
        ("killed_by", killed_by),
        ("reason", reason),
    ):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")
    if not isinstance(artifact_sha256, str):
        raise ValueError("artifact_sha256 must be a string.")

    entry: Dict[str, Any] = {
        "timestamp": _utc_now_iso(),
        "hypothesis_id": hypothesis_id,
        "target": target,
        "killed_by": killed_by,
        "reason": reason,
        "metrics": copy.deepcopy(metrics),
        "artifact_sha256": artifact_sha256,
    }
    # Ensure strict JSON compatibility (no NaN/Inf)
    _canonical_json(entry)

    dead_ends_path = _resolve_oracle_dir(oracle_dir) / DEAD_ENDS_FILENAME
    _append_jsonl(dead_ends_path, entry)
    return entry


# ---------------------------------------------------------------------------
# 5. Automated Dead-Rock 0.00-Bit Audit
# ---------------------------------------------------------------------------


DEAD_ROCK_METRIC_ALIASES: Dict[str, Tuple[str, ...]] = {
    "c_step": ("c_step", "c_step_cond"),
    "c_mem": ("c_mem",),
    "c_equi": ("c_equi",),
}

DEAD_ROCK_CONTAINER_SUMMARY_KEYS: Set[str] = {
    "all_passed",
    "passed_count",
    "total_count",
    "ok",
    "checked_count",
    "tol",
    "summary",
}


def _extract_metric_case_insensitive(record: Dict[str, Any], key: str) -> Tuple[bool, Any]:
    """Find metric key (e.g. c_step / C_step / c_step_cond) on record or nested metrics dicts."""
    targets = DEAD_ROCK_METRIC_ALIASES.get(key.lower(), (key.lower(),))
    containers: List[Dict[str, Any]] = [record]
    for subkey in ("metrics", "competencies", "telemetry", "scores", "bits"):
        sub = record.get(subkey)
        if isinstance(sub, dict):
            containers.append(sub)
    for target in targets:
        for container in containers:
            for k, v in container.items():
                if isinstance(k, str) and k.lower() == target:
                    return True, v
    return False, None


def _format_dead_rock_label(item: Dict[str, Any], fallback: str) -> str:
    """Build a readable control label without dropping falsy numeric IDs like id=0."""
    univ = item.get("universe")
    label = item.get("label")
    if isinstance(label, str) and label.strip():
        return f"{univ}:{label.strip()}" if isinstance(univ, str) and univ.strip() else label.strip()
    for key in ("name", "rule_id", "id"):
        val = item.get(key)
        if val is not None and val != "":
            sval = str(val)
            return f"{univ}:{sval}" if isinstance(univ, str) and univ.strip() else sval
    return fallback


def _collect_dead_rock_records(
    data: Any,
) -> Tuple[List[Tuple[str, Dict[str, Any]]], List[Dict[str, Any]], List[str]]:
    """
    Collect all dead-rock control records from a Gate 1 universe JSON structure.

    Supports:
      - Top-level or nested "dead_rock_checks" (list of dicts or dict of dicts)
      - Top-level or nested "dead_rock_sanity_audit" (list or {"controls": [...]})
        selecting entries whose "kind" is absent or "dead_rock" (and recording
        any explicit non-dead-rock positive controls like "identity" separately).
      - Any dict anywhere in the tree with is_dead_rock == True or kind == "dead_rock".
    Deduplicates by object identity so records are not counted twice.
    Also returns malformed entries and labels of any non-dead-rock positive controls observed.
    """
    found: List[Tuple[str, Dict[str, Any]]] = []
    malformed: List[Dict[str, Any]] = []
    non_dead_rock_controls: List[str] = []
    seen_ids: Set[int] = set()

    def _add(label: str, rec: Dict[str, Any]) -> None:
        oid = id(rec)
        if oid in seen_ids:
            return
        seen_ids.add(oid)
        found.append((label, rec))

    def _ingest_container(container: Any, container_path: str, respect_kind: bool) -> None:
        if isinstance(container, list):
            for idx, item in enumerate(container):
                item_path = f"{container_path}[{idx}]"
                if isinstance(item, dict):
                    kind = item.get("kind")
                    if respect_kind and isinstance(kind, str) and kind.strip().lower() != "dead_rock":
                        non_dead_rock_controls.append(
                            f"{_format_dead_rock_label(item, item_path)} (kind={kind})"
                        )
                        continue
                    _add(_format_dead_rock_label(item, item_path), item)
                else:
                    malformed.append(
                        {
                            "control_id": item_path,
                            "metric": None,
                            "value": repr(item),
                            "reason": "MALFORMED_DEAD_ROCK_ENTRY",
                        }
                    )
        elif isinstance(container, dict):
            for k, item in container.items():
                if isinstance(k, str) and k.lower() in DEAD_ROCK_CONTAINER_SUMMARY_KEYS and not isinstance(item, dict):
                    continue
                item_path = f"{container_path}.{k}"
                if isinstance(item, dict):
                    kind = item.get("kind")
                    if respect_kind and isinstance(kind, str) and kind.strip().lower() != "dead_rock":
                        non_dead_rock_controls.append(
                            f"{_format_dead_rock_label(item, item_path)} (kind={kind})"
                        )
                        continue
                    _add(_format_dead_rock_label(item, str(k)), item)
                else:
                    malformed.append(
                        {
                            "control_id": item_path,
                            "metric": None,
                            "value": repr(item),
                            "reason": "MALFORMED_DEAD_ROCK_ENTRY",
                        }
                    )
        else:
            malformed.append(
                {
                    "control_id": container_path,
                    "metric": None,
                    "value": repr(container),
                    "reason": "MALFORMED_DEAD_ROCK_CONTAINER",
                }
            )

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            # Explicitly capture dead_rock_checks containers
            if "dead_rock_checks" in node:
                _ingest_container(
                    node["dead_rock_checks"],
                    f"{path}.dead_rock_checks",
                    respect_kind=True,
                )

            # Capture dead_rock_sanity_audit containers (Div I Gate 1 schema)
            if "dead_rock_sanity_audit" in node:
                drsa = node["dead_rock_sanity_audit"]
                if isinstance(drsa, dict) and "controls" in drsa:
                    _ingest_container(
                        drsa["controls"],
                        f"{path}.dead_rock_sanity_audit.controls",
                        respect_kind=True,
                    )
                else:
                    _ingest_container(
                        drsa,
                        f"{path}.dead_rock_sanity_audit",
                        respect_kind=True,
                    )

            # Capture any record flagged is_dead_rock=True or kind=="dead_rock"
            kind_val = node.get("kind")
            if node.get("is_dead_rock") is True or (
                isinstance(kind_val, str) and kind_val.strip().lower() == "dead_rock"
            ):
                _add(_format_dead_rock_label(node, path), node)

            for k, v in node.items():
                if k in ("dead_rock_checks", "dead_rock_sanity_audit"):
                    continue
                if isinstance(v, (dict, list)):
                    _walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                if isinstance(item, (dict, list)):
                    _walk(item, f"{path}[{idx}]")

    _walk(data, "root")
    return found, malformed, non_dead_rock_controls


def audit_dead_rocks(
    dataset_path: Union[str, Path],
    tol: float = 1e-9,
    *,
    raise_on_fail: bool = True,
) -> Dict[str, Any]:
    """
    Load a Gate 1 universe JSON dataset and verify EVERY dead-rock control
    satisfies c_step <= tol, c_mem <= tol, and c_equi <= tol (all finite, >= -tol).

    Fails loudly (raises DeadRockLeakError with attached .report) if:
      - Zero dead-rock controls are found in the dataset, OR
      - Any dead-rock control is malformed, missing c_step/c_mem/c_equi, or has non-finite values, OR
      - Any dead-rock control leaks > tol bits.
    """
    if not _is_real_number(tol) or tol < 0.0 or math.isnan(tol) or math.isinf(tol):
        raise ValueError(f"tol must be a finite non-negative number, got {tol!r}")

    path = Path(dataset_path).resolve()
    dataset_sha = sha256_file(path)
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    controls, malformed, non_dead_rock_controls = _collect_dead_rock_records(data)
    violations: List[Dict[str, Any]] = []
    checked_controls: List[Dict[str, Any]] = []
    for m in malformed:
        violations.append({**m, "tol": tol})
    max_vals: Dict[str, float] = {m: 0.0 for m in DEAD_ROCK_METRICS}

    if not controls and not malformed:
        violations.append(
            {
                "control_id": None,
                "metric": None,
                "value": None,
                "tol": tol,
                "reason": "NO_DEAD_ROCK_CONTROLS_FOUND",
            }
        )

    for idx, (label, rec) in enumerate(controls):
        control_summary: Dict[str, Any] = {"control_id": label}
        control_ok = True
        for metric in DEAD_ROCK_METRICS:
            present, val = _extract_metric_case_insensitive(rec, metric)
            if not present or not _is_real_number(val):
                control_ok = False
                control_summary[metric] = None
                violations.append(
                    {
                        "index": idx,
                        "control_id": label,
                        "metric": metric,
                        "value": val,
                        "tol": tol,
                        "reason": "MISSING_OR_NON_NUMERIC_METRIC",
                    }
                )
                continue
            fval = float(val)
            if math.isnan(fval) or math.isinf(fval):
                control_ok = False
                control_summary[metric] = str(val)
                violations.append(
                    {
                        "index": idx,
                        "control_id": label,
                        "metric": metric,
                        "value": str(val),
                        "tol": tol,
                        "reason": "NON_FINITE_METRIC",
                    }
                )
                continue
            control_summary[metric] = fval
            if fval > max_vals[metric]:
                max_vals[metric] = fval
            if fval > tol:
                control_ok = False
                violations.append(
                    {
                        "index": idx,
                        "control_id": label,
                        "metric": metric,
                        "value": fval,
                        "tol": tol,
                        "reason": "DEAD_ROCK_LEAK",
                    }
                )
            elif fval < -tol:
                control_ok = False
                violations.append(
                    {
                        "index": idx,
                        "control_id": label,
                        "metric": metric,
                        "value": fval,
                        "tol": tol,
                        "reason": "NEGATIVE_BITS_INVALID",
                    }
                )
        control_summary["ok"] = control_ok
        checked_controls.append(control_summary)

    max_leak = max(max_vals.values()) if controls else None
    report: Dict[str, Any] = {
        "ok": len(violations) == 0,
        "dataset_path": str(path),
        "dataset_sha256": dataset_sha,
        "tol": tol,
        "checked_count": len(controls),
        "checked_controls": checked_controls,
        "positive_controls_observed": non_dead_rock_controls,
        "max_c_step": max_vals["c_step"],
        "max_c_mem": max_vals["c_mem"],
        "max_c_equi": max_vals["c_equi"],
        "max_leak_bits": max_leak,
        "violation_count": len(violations),
        "violations": violations,
    }

    if not report["ok"] and raise_on_fail:
        summary_lines = [
            f"DEAD-ROCK 0.00-BIT AUDIT FAILED for {path.name} "
            f"(checked={len(controls)}, violations={len(violations)}, tol={tol:.3g}):"
        ]
        for v in violations[:10]:
            summary_lines.append(
                f"  - [{v['reason']}] control={v['control_id']} "
                f"metric={v['metric']} value={v['value']} (tol={v['tol']})"
            )
        if len(violations) > 10:
            summary_lines.append(f"  ... and {len(violations) - 10} more violations")
        raise DeadRockLeakError("\n".join(summary_lines), report=report)

    return report


# ---------------------------------------------------------------------------
# 6. Unified Telemetry Validation Helper
# ---------------------------------------------------------------------------


def validate_telemetry_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate a unified Project Cartography telemetry record for finite numeric
    fields and non-negative bit metrics.
    """
    if not isinstance(record, dict):
        return {"ok": False, "errors": ["Record must be a dict."]}

    errors: List[str] = []
    lower_map = {k.lower().replace("-", "_"): (k, v) for k, v in record.items()}

    bit_fields = ("k_eff", "i_env", "c_step", "c_mem", "c_equi", "c_scale", "c_copy", "depth")
    for bf in bit_fields:
        if bf in lower_map:
            orig_k, val = lower_map[bf]
            if not _is_real_number(val) or math.isnan(float(val)) or math.isinf(float(val)):
                errors.append(f"Field '{orig_k}' must be a finite number, got {val!r}.")
            elif float(val) < -1e-12:
                errors.append(f"Field '{orig_k}' must be non-negative, got {val!r}.")

    if "lesion_f" in lower_map:
        orig_k, val = lower_map["lesion_f"]
        if not _is_real_number(val) or not (0.0 <= float(val) <= 1.0):
            errors.append(f"Field '{orig_k}' must be in [0, 1], got {val!r}.")

    if "recall_flag" in lower_map:
        orig_k, val = lower_map["recall_flag"]
        if not isinstance(val, bool):
            errors.append(f"Field '{orig_k}' must be a bool, got {val!r}.")

    present_canonical = [f for f in UNIFIED_TELEMETRY_FIELDS if f in lower_map]
    return {
        "ok": len(errors) == 0,
        "present_fields": present_canonical,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 7. Gate 2 Anonymization & Zero-Leak Recall Firewall
# ---------------------------------------------------------------------------


def scan_for_leaks(obj: Any, banned_tokens: Sequence[str]) -> List[Dict[str, Any]]:
    """
    Run a strict case-insensitive substring scan of every banned token against
    the serialized JSON representation of `obj` (covering BOTH keys and values).

    Returns a list of leak hit dicts (empty list means zero leaks detected).
    """
    serialized = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)
    folded_blob = serialized.casefold()
    hits: List[Dict[str, Any]] = []
    seen_tokens: Set[str] = set()

    for raw_tok in banned_tokens:
        if not isinstance(raw_tok, str):
            continue
        tok = raw_tok.strip()
        if not tok:
            continue
        folded_tok = tok.casefold()
        if folded_tok in seen_tokens:
            continue
        seen_tokens.add(folded_tok)
        pos = folded_blob.find(folded_tok)
        if pos != -1:
            start = max(0, pos - 30)
            end = min(len(serialized), pos + len(tok) + 30)
            hits.append(
                {
                    "token": tok,
                    "offset": pos,
                    "snippet": serialized[start:end],
                }
            )
    return hits


def audit_recall_leakage(obj_or_text: Any, banned_tokens: Sequence[str]) -> Dict[str, Any]:
    """
    Automated recall-probe audit for Div V / Div VI: flags any prediction or
    text that names a source paper, author, species, gene, or chemical.
    """
    hits = scan_for_leaks(obj_or_text, banned_tokens)
    return {
        "clean": len(hits) == 0,
        "recall_flag": len(hits) > 0,
        "leak_count": len(hits),
        "leaks": hits,
    }


def _anonymize_graph_dict(
    graph: Dict[str, Any],
    stripped_sink: Dict[str, Any],
    node_map_orig_to_id: Dict[str, str],
    node_map_id_to_orig: Dict[str, str],
    path_prefix: str = "graph",
) -> Dict[str, Any]:
    """
    Anonymize node names inside a mathematical graph descriptor into NODE_01..
    while preserving topology, edge weights, edge signs, and numeric attributes.
    """
    out: Dict[str, Any] = {}

    def _get_node_id(raw_node: Any) -> Any:
        if not isinstance(raw_node, str):
            return raw_node
        if raw_node not in node_map_orig_to_id:
            nid = _format_token("NODE", len(node_map_orig_to_id) + 1)
            node_map_orig_to_id[raw_node] = nid
            node_map_id_to_orig[nid] = raw_node
        return node_map_orig_to_id[raw_node]

    # First register explicit nodes list if present so numbering is deterministic
    if isinstance(graph.get("nodes"), list):
        blind_nodes: List[Any] = []
        for idx, n in enumerate(graph["nodes"]):
            if isinstance(n, str):
                blind_nodes.append(_get_node_id(n))
            elif isinstance(n, dict):
                nd: Dict[str, Any] = {}
                node_label = n.get("node_id") or n.get("id") or n.get("name") or n.get("label")
                if isinstance(node_label, str):
                    nd["node_id"] = _get_node_id(node_label)
                for k, v in n.items():
                    kl = k.lower()
                    if kl in ("node_id", "id", "name", "label") or kl in STRIPPED_METADATA_KEYS:
                        stripped_sink[f"{path_prefix}.nodes[{idx}].{k}"] = copy.deepcopy(v)
                        continue
                    nd[k] = _strip_metadata_recursive(
                        v,
                        stripped_sink,
                        node_map_orig_to_id,
                        node_map_id_to_orig,
                        f"{path_prefix}.nodes[{idx}].{k}",
                    )
                blind_nodes.append(nd)
            else:
                blind_nodes.append(copy.deepcopy(n))
        out["nodes"] = blind_nodes

    for k, v in graph.items():
        if k == "nodes":
            continue
        kl = k.lower()
        if kl in STRIPPED_METADATA_KEYS:
            stripped_sink[f"{path_prefix}.{k}"] = copy.deepcopy(v)
            continue
        if kl == "edges" and isinstance(v, list):
            blind_edges: List[Any] = []
            for e_idx, edge in enumerate(v):
                if isinstance(edge, dict):
                    ed: Dict[str, Any] = {}
                    for ek, ev in edge.items():
                        ekl = ek.lower()
                        if ekl in STRIPPED_METADATA_KEYS:
                            stripped_sink[f"{path_prefix}.edges[{e_idx}].{ek}"] = copy.deepcopy(ev)
                            continue
                        if ekl in EDGE_ENDPOINT_KEYS and isinstance(ev, str):
                            ed[ek] = _get_node_id(ev)
                        else:
                            ed[ek] = _strip_metadata_recursive(
                                ev,
                                stripped_sink,
                                node_map_orig_to_id,
                                node_map_id_to_orig,
                                f"{path_prefix}.edges[{e_idx}].{ek}",
                            )
                    blind_edges.append(ed)
                elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
                    remapped = [_get_node_id(edge[0]), _get_node_id(edge[1])]
                    remapped.extend(
                        _strip_metadata_recursive(
                            list(edge[2:]),
                            stripped_sink,
                            node_map_orig_to_id,
                            node_map_id_to_orig,
                            f"{path_prefix}.edges[{e_idx}]",
                        )
                    )
                    blind_edges.append(remapped)
                else:
                    blind_edges.append(copy.deepcopy(edge))
            out[k] = blind_edges
        else:
            out[k] = _strip_metadata_recursive(
                v, stripped_sink, node_map_orig_to_id, node_map_id_to_orig, f"{path_prefix}.{k}"
            )

    return out


def _strip_metadata_recursive(
    obj: Any,
    stripped_sink: Dict[str, Any],
    node_map_orig_to_id: Dict[str, str],
    node_map_id_to_orig: Dict[str, str],
    path_prefix: str = "",
) -> Any:
    """Recursively strip identifying metadata keys and anonymize graph sub-objects."""
    if isinstance(obj, dict):
        # Detect graph-like objects (having "nodes" or "edges")
        if ("nodes" in obj or "edges" in obj) and (
            isinstance(obj.get("nodes"), list) or isinstance(obj.get("edges"), list)
        ):
            return _anonymize_graph_dict(
                obj, stripped_sink, node_map_orig_to_id, node_map_id_to_orig, path_prefix or "graph"
            )

        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            kl = k.lower()
            full_k = f"{path_prefix}.{k}" if path_prefix else k
            if kl in STRIPPED_METADATA_KEYS:
                stripped_sink[full_k] = copy.deepcopy(v)
                continue
            cleaned[k] = _strip_metadata_recursive(
                v, stripped_sink, node_map_orig_to_id, node_map_id_to_orig, full_k
            )
        return cleaned
    if isinstance(obj, list):
        return [
            _strip_metadata_recursive(
                item,
                stripped_sink,
                node_map_orig_to_id,
                node_map_id_to_orig,
                f"{path_prefix}[{idx}]",
            )
            for idx, item in enumerate(obj)
        ]
    return copy.deepcopy(obj)


def anonymize_anchor_records(
    raw_records: Sequence[Dict[str, Any]],
    banned_tokens: Sequence[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Anonymize empirical anchor records for Gate 2 blind testing:
      - Strips all identifying names, citations, authors, species, genes, and
        chemicals into neutral tokens (SYS_01..SYS_N, COND_01.., NODE_01..).
      - Preserves mathematical graph descriptors, channel parameters, and numeric
        experimental curves/telemetry.
      - Does NOT mutate `raw_records`.
      - Enforces a strict Zero-Leak Firewall: asserts ZERO banned tokens appear
        anywhere in the serialized blind_packet (case-insensitive substring scan).
        Raises LeakFirewallError if any banned token survives.

    Returns:
      (blind_packet, key_map)
    """
    if not isinstance(raw_records, (list, tuple)):
        raise ValueError("raw_records must be a sequence of dicts.")

    blind_packet: List[Dict[str, Any]] = []
    sys_name_to_id: Dict[str, str] = {}
    systems_keymap: Dict[str, Dict[str, Any]] = {}
    conditions_keymap: Dict[str, Dict[str, Any]] = {}
    global_cond_counter = 0

    for rec_idx, raw in enumerate(raw_records):
        if not isinstance(raw, dict):
            raise ValueError(f"Record at index {rec_idx} must be a dict, got {type(raw).__name__}")

        # Determine stable SYS_XX identifier (grouping flat rows that share an explicit system key)
        raw_sys_key: Optional[str] = None
        for cand in SYSTEM_ID_CANDIDATE_KEYS:
            val = raw.get(cand)
            if isinstance(val, str) and val.strip():
                raw_sys_key = f"{cand}:{val.strip()}"
                break

        if raw_sys_key is not None and raw_sys_key in sys_name_to_id:
            sys_id = sys_name_to_id[raw_sys_key]
        else:
            sys_id = _format_token("SYS", len(systems_keymap) + 1)
            if raw_sys_key is not None:
                sys_name_to_id[raw_sys_key] = sys_id
            systems_keymap[sys_id] = {
                "original_key": raw_sys_key,
                "stripped_metadata": {},
                "nodes": {},
                "conditions": {},
                "_node_orig_to_id": {},
            }

        sys_entry = systems_keymap[sys_id]
        stripped_meta: Dict[str, Any] = sys_entry["stripped_metadata"]
        node_orig_to_id: Dict[str, str] = sys_entry["_node_orig_to_id"]
        node_id_to_orig: Dict[str, str] = sys_entry["nodes"]

        blind_rec: Dict[str, Any] = {"system_id": sys_id}

        # Check if this top-level record is itself a flat condition row
        top_cond_labels: Dict[str, Any] = {}
        for k, v in raw.items():
            kl = k.lower()
            if kl in CONDITION_LABEL_KEYS and kl not in ("name", "id"):
                top_cond_labels[k] = copy.deepcopy(v)
        row_stripped_sink: Dict[str, Any] = stripped_meta
        if top_cond_labels:
            global_cond_counter += 1
            cond_id = _format_token("COND", global_cond_counter)
            blind_rec["condition_id"] = cond_id
            cond_stripped_flat: Dict[str, Any] = {}
            cond_meta = {
                "system_id": sys_id,
                "labels": top_cond_labels,
                "stripped": cond_stripped_flat,
            }
            sys_entry["conditions"][cond_id] = cond_meta
            conditions_keymap[cond_id] = cond_meta
            row_stripped_sink = cond_stripped_flat

        for k, v in raw.items():
            kl = k.lower()
            if kl in STRIPPED_METADATA_KEYS or kl == "id":
                stripped_meta[k] = copy.deepcopy(v)
                if row_stripped_sink is not stripped_meta:
                    row_stripped_sink[k] = copy.deepcopy(v)
                continue
            if kl in top_cond_labels or (kl in CONDITION_LABEL_KEYS and kl not in ("name", "id")):
                continue

            if kl in CONDITION_LIST_KEYS and isinstance(v, list):
                blind_conds: List[Any] = []
                for c_idx, cond in enumerate(v):
                    if not isinstance(cond, dict):
                        blind_conds.append(copy.deepcopy(cond))
                        continue
                    global_cond_counter += 1
                    cond_id = _format_token("COND", global_cond_counter)
                    cond_stripped: Dict[str, Any] = {}
                    blind_cond: Dict[str, Any] = {"condition_id": cond_id}
                    for ck, cv in cond.items():
                        ckl = ck.lower()
                        if ckl in STRIPPED_METADATA_KEYS or ckl in CONDITION_LABEL_KEYS:
                            cond_stripped[ck] = copy.deepcopy(cv)
                            continue
                        blind_cond[ck] = _strip_metadata_recursive(
                            cv,
                            cond_stripped,
                            node_orig_to_id,
                            node_id_to_orig,
                            f"{k}[{c_idx}].{ck}",
                        )
                    blind_conds.append(blind_cond)
                    cond_record = {"system_id": sys_id, "stripped": cond_stripped}
                    sys_entry["conditions"][cond_id] = cond_record
                    conditions_keymap[cond_id] = cond_record
                blind_rec[k] = blind_conds
                continue

            blind_rec[k] = _strip_metadata_recursive(
                v, row_stripped_sink, node_orig_to_id, node_id_to_orig, k
            )

        blind_packet.append(blind_rec)

    # Clean internal helper maps before building final key_map
    final_systems_keymap: Dict[str, Dict[str, Any]] = {}
    for sid, entry in systems_keymap.items():
        final_systems_keymap[sid] = {
            "original_key": entry["original_key"],
            "stripped_metadata": entry["stripped_metadata"],
            "nodes": entry["nodes"],
            "conditions": entry["conditions"],
        }

    # STRICT ZERO-LEAK FIREWALL: case-insensitive substring scan on serialized blind_packet
    leaks = scan_for_leaks(blind_packet, banned_tokens)
    if leaks:
        leak_tokens = [h["token"] for h in leaks]
        report = {
            "ok": False,
            "leak_count": len(leaks),
            "leaked_tokens": leak_tokens,
            "leaks": leaks,
        }
        details = "; ".join(f"{h['token']!r} @ offset {h['offset']}" for h in leaks[:10])
        raise LeakFirewallError(
            f"ZERO-LEAK FIREWALL VIOLATION: {len(leaks)} banned token(s) detected in "
            f"serialized blind_packet: {details}",
            report=report,
        )

    key_map: Dict[str, Any] = {
        "timestamp": _utc_now_iso(),
        "blind_packet_sha256": sha256_obj(blind_packet),
        "n_records": len(blind_packet),
        "n_systems": len(final_systems_keymap),
        "n_conditions": len(conditions_keymap),
        "banned_tokens_checked": len([t for t in banned_tokens if isinstance(t, str) and t.strip()]),
        "firewall_passed": True,
        "systems": final_systems_keymap,
        "conditions": conditions_keymap,
    }

    return blind_packet, key_map


# ---------------------------------------------------------------------------
# 8. Comprehensive Self-Test (Runs Strictly in Ephemeral Temp Directory)
# ---------------------------------------------------------------------------


def run_self_test() -> Dict[str, Any]:
    """
    Exercise every Division V capability inside an isolated temporary directory
    so the production cartography/oracle/*.jsonl files remain completely untouched.
    """
    results: Dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="oracle_bus_selftest_") as tmp:
        tmp_path = Path(tmp)
        test_oracle = tmp_path / "oracle"
        test_oracle.mkdir()

        # 1. Canonical Hashing Tests
        obj_a = {"b": [1, 2, {"y": 3.5, "x": "ok"}], "a": 42}
        obj_b = {"a": 42, "b": [1, 2, {"x": "ok", "y": 3.5}]}
        h_a = sha256_obj(obj_a)
        h_b = sha256_obj(obj_b)
        assert h_a == h_b and len(h_a) == 64, "Canonical JSON SHA-256 failed key-order invariance"
        try:
            sha256_obj({"bad": float("nan")})
            raise AssertionError("sha256_obj failed to reject NaN")
        except ValueError:
            pass
        sample_file = tmp_path / "artifact_1.json"
        sample_file.write_text(json.dumps(obj_a, sort_keys=True), encoding="utf-8")
        f_hash = sha256_file(sample_file)
        assert len(f_hash) == 64
        results["1_hashing"] = f"PASS (sha256={h_a[:16]}...)"

        # 2. Artifact Ledger Registration & Tamper/Missing Detection
        reg = register_artifact(
            name="gate1_smoke_artifact",
            filepath=sample_file,
            division="Div I",
            metadata={"universe": "CA_1D", "n_rules": 256},
            oracle_dir=test_oracle,
        )
        assert reg["sha256"] == f_hash
        assert reg["bytes"] == sample_file.stat().st_size
        v_ok = verify_ledger(oracle_dir=test_oracle)
        assert v_ok["ok"] is True and v_ok["verified"] == 1 and v_ok["failed"] == 0

        # Tamper with artifact on disk -> verify_ledger MUST fail
        sample_file.write_text(json.dumps({"tampered": True}), encoding="utf-8")
        v_tamper = verify_ledger(oracle_dir=test_oracle)
        assert v_tamper["ok"] is False and v_tamper["failed"] == 1
        assert "SHA256_MISMATCH" in v_tamper["failures"][0]["reason"]

        # Delete artifact on disk -> verify_ledger MUST report FILE_MISSING
        sample_file.unlink()
        v_missing = verify_ledger(oracle_dir=test_oracle)
        assert v_missing["ok"] is False
        assert v_missing["failures"][0]["reason"] == "FILE_MISSING"
        results["2_ledger_verification"] = "PASS (valid + tamper + missing detected)"

        # 3. Pre-registration & Commit Integrity Verification
        pred_payload = {
            "target": "Target_2_Exclusion",
            "prediction": {"max_c_step_plus_c_mem": 3.0, "critical_k_tax": 1.0},
        }
        prereg = preregister_prediction(
            pred_id="PRED_TEST_001",
            division="Div II",
            payload=pred_payload,
            oracle_dir=test_oracle,
        )
        assert prereg["status"] == "PREREGISTERED"
        assert prereg["prediction_sha256"] == sha256_obj(pred_payload)

        # Duplicate pred_id MUST be rejected
        try:
            preregister_prediction(
                pred_id="PRED_TEST_001",
                division="Div II",
                payload={"overwrite": True},
                oracle_dir=test_oracle,
            )
            raise AssertionError("Duplicate pred_id should have been rejected")
        except OracleIntegrityError:
            pass

        # Scoring unregistered pred_id MUST be rejected
        try:
            score_preregistration(
                pred_id="PRED_NONEXISTENT",
                observed={"val": 0.0},
                score_summary={"r2": 0.0},
                oracle_dir=test_oracle,
            )
            raise AssertionError("Unregistered pred_id should have been rejected")
        except OracleIntegrityError:
            pass

        # Valid scoring MUST succeed and log commit_verified=True
        scored = score_preregistration(
            pred_id="PRED_TEST_001",
            observed={"max_c_step_plus_c_mem": 2.94},
            score_summary={"mae": 0.06, "passed": True},
            expected_sha256=prereg["prediction_sha256"],
            prediction_payload=pred_payload,
            oracle_dir=test_oracle,
        )
        assert scored["commit_verified"] is True
        assert scored["verified_sha256"] == prereg["prediction_sha256"]

        # Substituted payload at scoring time MUST be rejected
        try:
            score_preregistration(
                pred_id="PRED_TEST_001",
                observed={"max_c_step_plus_c_mem": 2.94},
                score_summary={"mae": 0.0},
                prediction_payload={"cheated": 2.94},
                oracle_dir=test_oracle,
            )
            raise AssertionError("Substituted prediction payload should have been rejected")
        except OracleIntegrityError:
            pass

        # On-disk tampering of preregistrations.jsonl MUST be caught
        prereg_file = test_oracle / PREREG_FILENAME
        tampered_rec = dict(prereg)
        tampered_rec["prediction_payload"] = {"target": "Target_2_Exclusion", "prediction": {"hacked": True}}
        prereg_file.write_text(_canonical_json(tampered_rec) + "\n", encoding="utf-8")
        try:
            score_preregistration(
                pred_id="PRED_TEST_001",
                observed={"max_c_step_plus_c_mem": 2.94},
                score_summary={"mae": 0.0},
                oracle_dir=test_oracle,
            )
            raise AssertionError("On-disk preregistration tamper should have been caught")
        except OracleIntegrityError:
            pass
        results["3_preregistration_commits"] = "PASS (commit + dup + substitution + disk tamper caught)"

        # 4. Dead-Rock 0.00-Bit Audit (Pass AND Fail Detection)
        good_ds = tmp_path / "gate1_good.json"
        good_ds.write_text(
            json.dumps(
                {
                    "universe": "Boolean_Networks_N6",
                    "dead_rock_checks": [
                        {"id": "const_zero", "c_step": 0.0, "c_mem": 0.0, "c_equi": 0.0},
                        {"id": "const_one", "C_step": 0.0, "C_mem": 0.0, "C_equi": 0.0},
                    ],
                    "records": [
                        {"id": "active_01", "is_dead_rock": False, "c_step": 2.3, "c_mem": 0.1, "c_equi": 1.9},
                        {"id": "rock_inline", "is_dead_rock": True, "c_step": 0.0, "c_mem": 0.0, "c_equi": 0.0},
                    ],
                }
            ),
            encoding="utf-8",
        )
        dr_pass = audit_dead_rocks(good_ds)
        assert dr_pass["ok"] is True and dr_pass["checked_count"] == 3 and dr_pass["max_leak_bits"] == 0.0

        # Failing dead rock: 0.015 bits leak in c_equi
        bad_leak_ds = tmp_path / "gate1_leak.json"
        bad_leak_ds.write_text(
            json.dumps(
                {
                    "universe": "CA_1D_broken",
                    "dead_rock_checks": [
                        {"id": "rock_ok", "c_step": 0.0, "c_mem": 0.0, "c_equi": 0.0},
                        {"id": "rock_leaker", "c_step": 0.0, "c_mem": 0.0, "c_equi": 0.015},
                    ],
                }
            ),
            encoding="utf-8",
        )
        try:
            audit_dead_rocks(bad_leak_ds)
            raise AssertionError("Leaking dead rock should have raised DeadRockLeakError")
        except DeadRockLeakError as err:
            assert err.report is not None and err.report["ok"] is False
            assert err.report["violations"][0]["reason"] == "DEAD_ROCK_LEAK"
            assert err.report["violations"][0]["metric"] == "c_equi"

        # Failing dead rock: bool spoof (False is a subclass of int!)
        bad_bool_ds = tmp_path / "gate1_bool_spoof.json"
        bad_bool_ds.write_text(
            json.dumps(
                {
                    "records": [
                        {"id": "spoof", "is_dead_rock": True, "c_step": False, "c_mem": 0.0, "c_equi": 0.0}
                    ]
                }
            ),
            encoding="utf-8",
        )
        try:
            audit_dead_rocks(bad_bool_ds)
            raise AssertionError("Bool spoof dead rock should have raised DeadRockLeakError")
        except DeadRockLeakError as err:
            assert err.report is not None
            assert err.report["violations"][0]["reason"] == "MISSING_OR_NON_NUMERIC_METRIC"

        # Failing dead rock: NaN value in dead-rock metric
        bad_nan_ds = tmp_path / "gate1_nan.json"
        bad_nan_ds.write_text(
            '{"dead_rock_checks": [{"id": "nan_rock", "c_step": NaN, "c_mem": 0.0, "c_equi": 0.0}]}',
            encoding="utf-8",
        )
        try:
            audit_dead_rocks(bad_nan_ds)
            raise AssertionError("NaN dead rock should have raised DeadRockLeakError")
        except DeadRockLeakError as err:
            assert err.report is not None
            assert err.report["violations"][0]["reason"] == "NON_FINITE_METRIC"

        # Failing dead rock: malformed non-dict entry inside dead_rock_checks
        bad_malformed_ds = tmp_path / "gate1_malformed.json"
        bad_malformed_ds.write_text(
            json.dumps(
                {
                    "dead_rock_checks": [
                        {"id": "ok_rock", "c_step": 0.0, "c_mem": 0.0, "c_equi": 0.0},
                        "corrupted_entry",
                    ]
                }
            ),
            encoding="utf-8",
        )
        try:
            audit_dead_rocks(bad_malformed_ds)
            raise AssertionError("Malformed dead_rock_checks entry should have failed loudly")
        except DeadRockLeakError as err:
            assert err.report is not None
            assert err.report["violations"][0]["reason"] == "MALFORMED_DEAD_ROCK_ENTRY"

        # Failing dead rock: zero dead-rock controls present
        empty_dr_ds = tmp_path / "gate1_no_rocks.json"
        empty_dr_ds.write_text(
            json.dumps({"records": [{"id": "active", "is_dead_rock": False, "c_step": 1.0}]}),
            encoding="utf-8",
        )
        try:
            audit_dead_rocks(empty_dr_ds)
            raise AssertionError("Dataset with 0 dead rocks should have failed loudly")
        except DeadRockLeakError as err:
            assert err.report is not None
            assert err.report["violations"][0]["reason"] == "NO_DEAD_ROCK_CONTROLS_FOUND"
        results["4_dead_rock_audit"] = (
            "PASS (clean pass + leak + bool-spoof + NaN + malformed + missing-control caught)"
        )

        # 5. Immutable Dead-Ends Ledger
        de1 = log_dead_end(
            hypothesis_id="H_ADJ_001",
            target="Target_1_Adjacency",
            killed_by="Div VI Red Team",
            reason="Null model matched 1-edit adjacency correlation (p=0.42).",
            metrics={"spearman_r": 0.08, "p_value": 0.42},
            artifact_sha256=h_a,
            oracle_dir=test_oracle,
        )
        de2 = log_dead_end(
            hypothesis_id="H_DEPTH_002",
            target="Target_3_Depth_Agency",
            killed_by="Div VI Red Team",
            reason="Peak ridge shifted by 2.4x under LZ vs BDM estimator.",
            metrics={"shift_factor": 2.4},
            artifact_sha256=f_hash,
            oracle_dir=test_oracle,
        )
        dead_entries = _read_jsonl(test_oracle / DEAD_ENDS_FILENAME)
        assert len(dead_entries) == 2
        assert dead_entries[0]["hypothesis_id"] == de1["hypothesis_id"]
        assert dead_entries[1]["hypothesis_id"] == de2["hypothesis_id"]
        results["5_dead_ends_ledger"] = "PASS (2 immutable records verified)"

        # 6. Gate 2 Anonymization & Zero-Leak Firewall Detection
        banned = [
            "Durant",
            "Levin",
            "Planaria",
            "Dugesia",
            "octanol",
            "CheR",
            "CheB",
            "E. coli",
            "Doyle",
            "Yi",
        ]
        raw_clean = [
            {
                "system_name": "Planaria bioelectric network",
                "paper_title": "Durant et al. 2017 Biophysical Journal",
                "authors": ["Durant", "Morokuma", "Levin"],
                "species": "Dugesia japonica",
                "chemicals": ["octanol"],
                "dimension": 2,
                "graph": {
                    "nodes": ["anterior_pole", "blastema", "posterior_pole"],
                    "edges": [
                        {"source": "anterior_pole", "target": "blastema", "sign": 1, "weight": 1.0},
                        {"source": "blastema", "target": "posterior_pole", "sign": -1, "weight": 1.0},
                    ],
                },
                "conditions": [
                    {"name": "control_water", "lesion_f": 0.0, "c_equi": 2.40, "outcome_p": 0.01},
                    {"name": "octanol_block", "chemical": "octanol", "lesion_f": 0.48, "c_equi": 0.72, "outcome_p": 0.64},
                ],
            },
            {
                "system_name": "E. coli chemotaxis integral feedback",
                "paper_title": "Yi, Huang, Simon & Doyle (2000) PNAS",
                "species": "E. coli",
                "genes": ["CheR", "CheB"],
                "dimension": 1,
                "graph": {
                    "nodes": ["CheR", "CheB", "CheA"],
                    "edges": [["CheR", "CheA", 1], ["CheB", "CheA", -1]],
                },
                "conditions": [
                    {"perturbation": "wild_type", "c_step": 2.85, "c_mem": 0.05},
                    {"perturbation": "delta_CheR", "gene": "CheR", "c_step": 0.12, "c_mem": 0.04},
                ],
            },
        ]
        raw_snapshot = copy.deepcopy(raw_clean)
        blind_packet, key_map = anonymize_anchor_records(raw_clean, banned)
        assert raw_clean == raw_snapshot, "anonymize_anchor_records mutated raw_records!"
        assert len(blind_packet) == 2
        assert blind_packet[0]["system_id"] == "SYS_01"
        assert blind_packet[1]["system_id"] == "SYS_02"
        assert blind_packet[0]["conditions"][0]["condition_id"] == "COND_01"
        assert blind_packet[0]["conditions"][1]["condition_id"] == "COND_02"
        assert blind_packet[1]["conditions"][0]["condition_id"] == "COND_03"
        assert blind_packet[1]["graph"]["nodes"] == ["NODE_01", "NODE_02", "NODE_03"]
        assert blind_packet[1]["graph"]["edges"] == [["NODE_01", "NODE_03", 1], ["NODE_02", "NODE_03", -1]]
        assert key_map["firewall_passed"] is True
        assert key_map["blind_packet_sha256"] == sha256_obj(blind_packet)
        assert scan_for_leaks(blind_packet, banned) == []

        # Leak-firewall NEGATIVE test 1: banned token smuggled inside a custom value field
        raw_leak_val = copy.deepcopy(raw_clean[:1])
        raw_leak_val[0]["extra_annotation"] = "measured in PLANARIA regeneration assay"
        try:
            anonymize_anchor_records(raw_leak_val, banned)
            raise AssertionError("Leak firewall failed to catch smuggled value token")
        except LeakFirewallError as err:
            assert err.report is not None and "Planaria" in err.report["leaked_tokens"]

        # Leak-firewall NEGATIVE test 2: banned token smuggled inside a dict KEY
        raw_leak_key = copy.deepcopy(raw_clean[:1])
        raw_leak_key[0]["octanol_normalized_dose"] = 0.45
        try:
            anonymize_anchor_records(raw_leak_key, banned)
            raise AssertionError("Leak firewall failed to catch smuggled key token")
        except LeakFirewallError as err:
            assert err.report is not None and "octanol" in err.report["leaked_tokens"]

        # Flat-row schema & pre-existing identifying system_id/condition_id neutralization test
        raw_flat = [
            {
                "system_id": "Durant_Planaria_2017",
                "condition_id": "octanol_high",
                "chemical": "octanol",
                "lesion_f": 0.55,
                "c_equi": 0.41,
            },
            {
                "system_id": "Durant_Planaria_2017",
                "condition_id": "water_sham",
                "chemical": "water",
                "lesion_f": 0.0,
                "c_equi": 2.45,
            },
        ]
        flat_blind, flat_km = anonymize_anchor_records(raw_flat, banned)
        assert len(flat_blind) == 2
        assert flat_blind[0]["system_id"] == "SYS_01" and flat_blind[1]["system_id"] == "SYS_01"
        assert flat_blind[0]["condition_id"] == "COND_01" and flat_blind[1]["condition_id"] == "COND_02"
        assert flat_km["conditions"]["COND_01"]["stripped"]["chemical"] == "octanol"
        assert flat_km["conditions"]["COND_02"]["stripped"]["chemical"] == "water"
        assert scan_for_leaks(flat_blind, banned) == []

        # Recall-probe audit check
        recall_hit = audit_recall_leakage("This matches Levin (2017) octanol planaria data.", banned)
        recall_clean = audit_recall_leakage("SYS_01 shows a 2D percolation cliff near lesion_f=0.50.", banned)
        assert recall_hit["recall_flag"] is True and recall_clean["recall_flag"] is False
        results["6_anonymizer_and_leak_firewall"] = (
            "PASS (clean blinding + flat-row + id-override + value/key leaks + recall probe verified)"
        )

        # 7. Telemetry validator sanity check
        t_ok = validate_telemetry_record(
            {"k_eff": 10.0, "c_step": 1.2, "c_mem": 0.0, "c_equi": 2.1, "lesion_f": 0.25, "recall_flag": False}
        )
        t_bad = validate_telemetry_record({"c_step": -0.5, "lesion_f": 1.7, "recall_flag": "no"})
        assert t_ok["ok"] is True and t_bad["ok"] is False and len(t_bad["errors"]) == 3
        results["7_telemetry_validator"] = "PASS (valid + invalid telemetry detected)"

    return {"ok": True, "tests": results}


# ---------------------------------------------------------------------------
# 9. CLI Interface
# ---------------------------------------------------------------------------


def _load_json_arg(raw_str: Optional[str], file_path: Optional[str], label: str) -> Any:
    if raw_str is not None and file_path is not None:
        raise ValueError(f"Specify either --{label} or --{label}-file, not both.")
    if file_path is not None:
        with open(file_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    if raw_str is not None:
        return json.loads(raw_str)
    raise ValueError(f"Must supply --{label} or --{label}-file.")


def _load_banned_tokens(tokens_csv: Optional[str], banned_file: Optional[str]) -> List[str]:
    tokens: List[str] = []
    if tokens_csv:
        tokens.extend(t.strip() for t in tokens_csv.split(",") if t.strip())
    if banned_file:
        text = Path(banned_file).read_text(encoding="utf-8").strip()
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError("JSON banned-file must be a list of strings.")
            tokens.extend(str(t).strip() for t in parsed if str(t).strip())
        else:
            tokens.extend(line.strip() for line in text.splitlines() if line.strip())
    return tokens


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--oracle-dir",
        type=str,
        default=argparse.SUPPRESS,
        help="Override oracle directory (defaults to cartography/oracle).",
    )

    parser = argparse.ArgumentParser(
        prog="oracle_bus.py",
        description="Division V Blind Oracle & Cryptographic Telemetry Bus (Project Cartography)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run comprehensive isolated self-test suite (does not modify real oracle/*.jsonl files).",
    )
    parser.add_argument(
        "--oracle-dir",
        type=str,
        default=None,
        help="Override oracle directory (defaults to cartography/oracle).",
    )

    sub = parser.add_subparsers(dest="command")

    # sha256-file
    p_sf = sub.add_parser("sha256-file", parents=[common], help="Compute SHA-256 of a file.")
    p_sf.add_argument("path", help="Path to file.")

    # sha256-obj
    p_so = sub.add_parser("sha256-obj", parents=[common], help="Compute canonical sorted-key JSON SHA-256.")
    p_so.add_argument("--json", dest="json_str", default=None, help="Inline JSON string.")
    p_so.add_argument("--json-file", dest="json_file", default=None, help="Path to JSON file.")

    # register-artifact
    p_reg = sub.add_parser("register-artifact", parents=[common], help="Register an artifact in ledger.jsonl.")
    p_reg.add_argument("--name", required=True)
    p_reg.add_argument("--filepath", required=True)
    p_reg.add_argument("--division", required=True)
    p_reg.add_argument("--metadata", default=None, help="Optional JSON object string.")

    # verify-ledger
    sub.add_parser("verify-ledger", parents=[common], help="Verify all registered artifacts in ledger.jsonl.")

    # preregister
    p_pre = sub.add_parser("preregister", parents=[common], help="Pre-register a prediction payload.")
    p_pre.add_argument("--pred-id", required=True)
    p_pre.add_argument("--division", required=True)
    p_pre.add_argument("--payload", default=None, help="Inline JSON payload.")
    p_pre.add_argument("--payload-file", default=None, help="Path to JSON payload file.")

    # score
    p_sc = sub.add_parser("score", parents=[common], help="Verify pre-registration commit and log evaluation score.")
    p_sc.add_argument("--pred-id", required=True)
    p_sc.add_argument("--observed", default=None, help="Inline JSON observed data.")
    p_sc.add_argument("--observed-file", default=None, help="Path to JSON observed data file.")
    p_sc.add_argument("--score-summary", default=None, help="Inline JSON score summary.")
    p_sc.add_argument("--score-summary-file", default=None, help="Path to JSON score summary file.")
    p_sc.add_argument("--expected-sha256", default=None, help="Optional commit hash cross-check.")

    # log-dead-end
    p_de = sub.add_parser("log-dead-end", parents=[common], help="Append a killed hypothesis to DEAD_ENDS.jsonl.")
    p_de.add_argument("--hypothesis-id", required=True)
    p_de.add_argument("--target", required=True)
    p_de.add_argument("--killed-by", required=True)
    p_de.add_argument("--reason", required=True)
    p_de.add_argument("--metrics", default=None, help="Inline JSON metrics.")
    p_de.add_argument("--metrics-file", default=None, help="Path to JSON metrics file.")
    p_de.add_argument("--artifact-sha256", default="")

    # audit-dead-rocks
    p_dr = sub.add_parser(
        "audit-dead-rocks", parents=[common], help="Verify 0.00-bit dead-rock controls in a Gate 1 dataset."
    )
    p_dr.add_argument("dataset_path", help="Path to Gate 1 universe JSON file.")
    p_dr.add_argument("--tol", type=float, default=1e-9, help="Bit tolerance (default: 1e-9).")

    # anonymize
    p_an = sub.add_parser(
        "anonymize", parents=[common], help="Anonymize raw anchor records with Zero-Leak firewall."
    )
    p_an.add_argument("--input", required=True, help="Path to raw records JSON (list of dicts).")
    p_an.add_argument("--banned-tokens", default=None, help="Comma-separated banned tokens.")
    p_an.add_argument("--banned-file", default=None, help="Path to newline or JSON-list banned tokens file.")
    p_an.add_argument("--blind-out", required=True, help="Output path for blind packet JSON.")
    p_an.add_argument("--keymap-out", required=True, help="Output path for private key_map JSON.")

    # scan-leaks
    p_sl = sub.add_parser(
        "scan-leaks", parents=[common], help="Scan a JSON/text file for banned recall-leak tokens."
    )
    p_sl.add_argument("--input", required=True)
    p_sl.add_argument("--banned-tokens", default=None)
    p_sl.add_argument("--banned-file", default=None)

    # validate-telemetry
    p_vt = sub.add_parser(
        "validate-telemetry", parents=[common], help="Validate unified telemetry JSON record(s)."
    )
    p_vt.add_argument("--input", required=True)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if not args.command:
        parser.print_help()
        return 2

    odir = args.oracle_dir

    try:
        if args.command == "sha256-file":
            digest = sha256_file(args.path)
            print(json.dumps({"filepath": str(Path(args.path).resolve()), "sha256": digest}, indent=2))
            return 0

        if args.command == "sha256-obj":
            obj = _load_json_arg(args.json_str, args.json_file, "json")
            digest = sha256_obj(obj)
            print(json.dumps({"sha256": digest}, indent=2))
            return 0

        if args.command == "register-artifact":
            meta = json.loads(args.metadata) if args.metadata else None
            entry = register_artifact(
                name=args.name,
                filepath=args.filepath,
                division=args.division,
                metadata=meta,
                oracle_dir=odir,
            )
            print(json.dumps(entry, indent=2, sort_keys=True))
            return 0

        if args.command == "verify-ledger":
            report = verify_ledger(oracle_dir=odir)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report["ok"] else 1

        if args.command == "preregister":
            payload = _load_json_arg(args.payload, args.payload_file, "payload")
            entry = preregister_prediction(
                pred_id=args.pred_id,
                division=args.division,
                payload=payload,
                oracle_dir=odir,
            )
            print(json.dumps(entry, indent=2, sort_keys=True))
            return 0

        if args.command == "score":
            observed = _load_json_arg(args.observed, args.observed_file, "observed")
            summary = _load_json_arg(args.score_summary, args.score_summary_file, "score-summary")
            entry = score_preregistration(
                pred_id=args.pred_id,
                observed=observed,
                score_summary=summary,
                expected_sha256=args.expected_sha256,
                oracle_dir=odir,
            )
            print(json.dumps(entry, indent=2, sort_keys=True))
            return 0

        if args.command == "log-dead-end":
            metrics = _load_json_arg(args.metrics, args.metrics_file, "metrics")
            entry = log_dead_end(
                hypothesis_id=args.hypothesis_id,
                target=args.target,
                killed_by=args.killed_by,
                reason=args.reason,
                metrics=metrics,
                artifact_sha256=args.artifact_sha256,
                oracle_dir=odir,
            )
            print(json.dumps(entry, indent=2, sort_keys=True))
            return 0

        if args.command == "audit-dead-rocks":
            report = audit_dead_rocks(args.dataset_path, tol=args.tol, raise_on_fail=False)
            print(json.dumps(report, indent=2, sort_keys=True))
            if not report["ok"]:
                print(
                    f"ERROR: DEAD-ROCK 0.00-BIT AUDIT FAILED ({report['violation_count']} violations)!",
                    file=sys.stderr,
                )
                return 1
            return 0

        if args.command == "anonymize":
            with open(args.input, "r", encoding="utf-8") as fh:
                raw_records = json.load(fh)
            tokens = _load_banned_tokens(args.banned_tokens, args.banned_file)
            blind_packet, key_map = anonymize_anchor_records(raw_records, tokens)
            Path(args.blind_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.keymap_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.blind_out).write_text(
                json.dumps(blind_packet, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            Path(args.keymap_out).write_text(
                json.dumps(key_map, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "blind_out": str(Path(args.blind_out).resolve()),
                        "keymap_out": str(Path(args.keymap_out).resolve()),
                        "blind_packet_sha256": key_map["blind_packet_sha256"],
                        "n_systems": key_map["n_systems"],
                        "n_conditions": key_map["n_conditions"],
                        "banned_tokens_checked": key_map["banned_tokens_checked"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        if args.command == "scan-leaks":
            raw_text = Path(args.input).read_text(encoding="utf-8")
            try:
                obj: Any = json.loads(raw_text)
            except json.JSONDecodeError:
                obj = raw_text
            tokens = _load_banned_tokens(args.banned_tokens, args.banned_file)
            audit = audit_recall_leakage(obj, tokens)
            print(json.dumps(audit, indent=2, sort_keys=True))
            return 0 if audit["clean"] else 1

        if args.command == "validate-telemetry":
            with open(args.input, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            records = payload if isinstance(payload, list) else [payload]
            checks = [validate_telemetry_record(r) for r in records]
            ok = all(c["ok"] for c in checks)
            print(json.dumps({"ok": ok, "count": len(checks), "results": checks}, indent=2, sort_keys=True))
            return 0 if ok else 1

    except (OracleIntegrityError, ValueError, FileNotFoundError) as exc:
        err_payload: Dict[str, Any] = {"ok": False, "error": type(exc).__name__, "message": str(exc)}
        if isinstance(exc, OracleIntegrityError) and exc.report is not None:
            err_payload["report"] = exc.report
        print(json.dumps(err_payload, indent=2, sort_keys=True), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
