"""Canonical hashing and seed derivation (UPDATED_PROJECT_PLAN.md §7).

Every hash in the project is a SHA-256 over the same canonical JSON encoding,
so two structurally equal configurations always hash equally regardless of YAML
formatting, key order, or comments.

Seed derivation uses one rule everywhere::

    derive_seed(*parts) = int(blake2b(b"\\x00".join(canonical_bytes(parts)), 8))

which makes per-clip work order-independent (I-007).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

_UINT64 = 1 << 64


def canonical_json(value: Any) -> str:
    """Serialise ``value`` to the project's canonical JSON form.

    Sorted keys, no insignificant whitespace, ASCII-escaped. Floats are emitted
    by ``repr`` so that ``1e-5`` and ``0.00001`` produce the same bytes.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_bytes(value: Any) -> bytes:
    return canonical_json(value).encode("utf-8")


def sha256_hex(value: Any) -> str:
    """SHA-256 of the canonical JSON encoding of ``value``."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_blob(data: bytes) -> str:
    """SHA-256 of raw bytes (used for file content digests, D-21, D-19)."""
    return hashlib.sha256(data).hexdigest()


def derive_seed(*parts: Any) -> int:
    """Derive a 64-bit seed from the canonical encoding of ``parts``.

    The result is stable across processes and platforms and independent of the
    order in which clips are processed, which is what makes perturbation output
    independent of worker count and resumption point (I-007).
    """
    payload = b"\x00".join(canonical_bytes(p) for p in parts)
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") % _UINT64


def short(hex_digest: str, n: int = 8) -> str:
    return hex_digest[:n]
