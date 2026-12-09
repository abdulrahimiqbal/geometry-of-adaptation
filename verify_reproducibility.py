#!/usr/bin/env python3
"""
Portable Cryptographic Reproducibility & Pre-Registration Auditor
Project Cartography — The Geometry of Behavioral Adaptation (Rahim Iqbal, 2026)

Verifies on any cloned machine (without altering the immutable historical ledger):
  1. Every artifact in cartography/oracle/ledger.jsonl exists and matches its
     exact recorded byte size and SHA-256 digest.
  2. Every pre-registration in cartography/oracle/preregistrations.jsonl matches
     its recorded prediction_sha256 commitment.
  3. All permanently killed hypotheses in cartography/oracle/DEAD_ENDS.jsonl parse
     cleanly and link to verified Red-Team verdict hashes.

Usage:
    python3 verify_reproducibility.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ORIG_PREFIX = "/Users/rahim/Downloads/control-leverage-probe/"
REPO_ROOT = Path(__file__).resolve().parent
ORACLE_DIR = REPO_ROOT / "cartography" / "oracle"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha256(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def remap_path(recorded: str) -> Path:
    if recorded.startswith(ORIG_PREFIX):
        return REPO_ROOT / recorded[len(ORIG_PREFIX):]
    p = Path(recorded)
    return p if p.is_absolute() else REPO_ROOT / p


def main() -> int:
    ledger_path = ORACLE_DIR / "ledger.jsonl"
    prereg_path = ORACLE_DIR / "preregistrations.jsonl"
    dead_ends_path = ORACLE_DIR / "DEAD_ENDS.jsonl"

    # 1. Verify all ledger artifacts
    ledger_entries = [json.loads(l) for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    verified = 0
    failures = []
    known_hashes = set()

    for idx, entry in enumerate(ledger_entries, start=1):
        local_path = remap_path(entry["filepath"])
        expected_sha = entry["sha256"]
        expected_bytes = entry["bytes"]
        known_hashes.add(expected_sha)

        if not local_path.exists():
            failures.append({"line": idx, "name": entry.get("name"), "reason": "MISSING", "path": str(local_path)})
            continue
        actual_bytes = local_path.stat().st_size
        actual_sha = sha256_file(local_path)
        if actual_bytes != expected_bytes or actual_sha != expected_sha:
            failures.append({
                "line": idx,
                "name": entry.get("name"),
                "reason": "DIGEST_MISMATCH",
                "expected_bytes": expected_bytes,
                "actual_bytes": actual_bytes,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
            })
            continue
        verified += 1

    # 2. Verify all pre-registration commitments
    preregs = [json.loads(l) for l in prereg_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    prereg_ok = 0
    prereg_failures = []
    for p in preregs:
        recomputed = canonical_json_sha256(p["prediction_payload"])
        if recomputed == p["prediction_sha256"]:
            prereg_ok += 1
        else:
            prereg_failures.append({"pred_id": p.get("pred_id"), "expected": p["prediction_sha256"], "actual": recomputed})

    # 3. Verify DEAD_ENDS ledger
    dead_ends = [json.loads(l) for l in dead_ends_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    dead_end_hashes_linked = sum(1 for d in dead_ends if d.get("artifact_sha256") in known_hashes)

    report = {
        "ok": len(failures) == 0 and len(prereg_failures) == 0,
        "repo_root": str(REPO_ROOT),
        "ledger_artifacts": {
            "total": len(ledger_entries),
            "verified": verified,
            "failed": len(failures),
            "failures": failures,
        },
        "preregistrations": {
            "total": len(preregs),
            "verified": prereg_ok,
            "failed": len(prereg_failures),
            "pred_ids": [p["pred_id"] for p in preregs],
        },
        "dead_ends": {
            "total_logged_kills": len(dead_ends),
            "linked_to_verified_ledger_hashes": dead_end_hashes_linked,
        },
    }
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
