#!/usr/bin/env python3
"""Rewrite `hypotheses.blob_sha256` in a manifest to match its hypotheses file.

Re-binding pre-registration is a deliberate act (D-19): running this makes the
change explicit and forces `analyze` to either agree with the new hash or refuse
(B-018). It is intentionally a separate command rather than something a pipeline
stage does for you.

    python scripts/sync_hypotheses_hash.py experiments.yaml [...]
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import yaml


def sync(manifest_path: Path) -> int:
    raw = yaml.safe_load(manifest_path.read_text())
    hypotheses_path = manifest_path.parent / raw["hypotheses"]["path"]
    digest = hashlib.sha256(hypotheses_path.read_bytes()).hexdigest()
    text = manifest_path.read_text()
    updated, n = re.subn(
        r'(\n\s*blob_sha256:\s*)"[0-9a-f]{64}"', rf'\g<1>"{digest}"', text, count=1
    )
    if n != 1:
        print(f"{manifest_path}: could not locate a blob_sha256 line", file=sys.stderr)
        return 1
    if updated != text:
        manifest_path.write_text(updated)
        print(f"{manifest_path}: blob_sha256 -> {digest} ({hypotheses_path.name})")
    else:
        print(f"{manifest_path}: already in sync ({digest})")
    return 0


def main(argv: list[str]) -> int:
    targets = argv or ["experiments.yaml", "experiments.smoke.yaml"]
    return max(sync(Path(t)) for t in targets)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
