"""Word-level label-noise corruption (D-22, I-015, R-011).

The corruption rate is a **corpus-level edit budget**, not a per-clip rate: a
one-word transcript cannot realise 5 % with integral edits, so a per-clip
tolerance would have to be weakened during implementation rather than met. The
budget ``round(rate * total_words)`` is allocated across clips by largest
remainder over a `derive_seed`-ordered list, which makes the corpus dose exact
and short clips receive 0 or 1 edits.

Every corruption emits an alignment log that replays the corrupted transcript
from the original exactly (R-011, I-015b).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from .hashing import derive_seed

Op = Literal["keep", "sub", "del", "ins"]

_U64 = float(1 << 64)


@dataclass(frozen=True)
class AlignmentRecord:
    """One entry of `alignment.jsonl`, in corrupted-transcript order."""

    word_index: int
    original: str | None
    corrupted: str | None
    op: Op

    def to_json(self) -> dict[str, object]:
        return {
            "word_index": self.word_index,
            "original": self.original,
            "corrupted": self.corrupted,
            "op": self.op,
        }


@dataclass(frozen=True)
class CorruptionResult:
    words: tuple[str, ...]
    alignment: tuple[AlignmentRecord, ...]
    n_edits: int


def tokenize(transcript: str) -> list[str]:
    """Whitespace tokenisation; label noise operates on the transcript as stored."""
    return transcript.split()


def detokenize(words: Sequence[str]) -> str:
    return " ".join(words)


def _uniform(*parts: object) -> float:
    return derive_seed(*parts) / _U64


def allocate_budget(
    word_counts: Mapping[str, int], rate: float, seed_parts: Sequence[object]
) -> dict[str, int]:
    """Split ``round(rate * total_words)`` edits across clips by largest remainder.

    Each clip is capped at its own word count, and any overflow from capping is
    redistributed, so the allocation always sums exactly to the budget whenever
    the budget is reachable (it always is for ``rate <= 1``).
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate must be in [0, 1], got {rate}")
    clip_ids = sorted(word_counts)
    total_words = sum(word_counts[c] for c in clip_ids)
    if total_words == 0 or rate == 0.0:
        return dict.fromkeys(clip_ids, 0)

    budget = round(rate * total_words)
    budget = min(budget, total_words)

    ideal = {c: rate * word_counts[c] for c in clip_ids}
    alloc = {c: min(int(ideal[c]), word_counts[c]) for c in clip_ids}
    remainder = budget - sum(alloc.values())

    # Largest remainder; ties broken by a derived key so the order is stable and
    # independent of dict iteration order.
    ranked = sorted(
        clip_ids,
        key=lambda c: (
            -(ideal[c] - int(ideal[c])),
            derive_seed(*seed_parts, "budget", c),
            c,
        ),
    )
    while remainder > 0:
        progressed = False
        for clip_id in ranked:
            if remainder == 0:
                break
            if alloc[clip_id] < word_counts[clip_id]:
                alloc[clip_id] += 1
                remainder -= 1
                progressed = True
        if not progressed:  # pragma: no cover - unreachable for rate <= 1
            break
    return alloc


def choose_ops(
    n_edits: int, weights: Mapping[str, float], seed_parts: Sequence[object]
) -> list[Op]:
    """Draw one operation kind per edit from the manifest's `op_weights`."""
    kinds: list[Op] = ["sub", "del", "ins"]
    w = [max(0.0, float(weights.get(k, 0.0))) for k in kinds]
    total = sum(w)
    if total <= 0:
        raise ValueError("op_weights must sum to a positive number")
    cumulative: list[float] = []
    running = 0.0
    for value in w:
        running += value / total
        cumulative.append(running)
    out: list[Op] = []
    for i in range(n_edits):
        u = _uniform(*seed_parts, "op", i)
        for kind, bound in zip(kinds, cumulative, strict=True):
            if u < bound:
                out.append(kind)
                break
        else:  # pragma: no cover - float edge
            out.append(kinds[-1])
    return out


def corrupt(
    words: Sequence[str],
    n_edits: int,
    weights: Mapping[str, float],
    vocabulary: Sequence[str],
    seed_parts: Sequence[object],
) -> CorruptionResult:
    """Apply ``n_edits`` word-level edits and emit a replayable alignment.

    Substitutions and deletions consume distinct original positions; insertions
    add a word drawn from ``vocabulary`` immediately before their position.
    """
    n = len(words)
    n_edits = max(0, min(n_edits, n))
    if n == 0 or n_edits == 0:
        unchanged = tuple(AlignmentRecord(i, w, w, "keep") for i, w in enumerate(words))
        return CorruptionResult(tuple(words), unchanged, 0)

    positions = sorted(range(n), key=lambda i: (derive_seed(*seed_parts, "pos", i), i))[:n_edits]
    ops = choose_ops(n_edits, weights, seed_parts)
    plan: dict[int, Op] = dict(zip(sorted(positions), ops, strict=True))

    alignment: list[AlignmentRecord] = []
    out: list[str] = []
    for i, word in enumerate(words):
        op = plan.get(i)
        if op is None:
            alignment.append(AlignmentRecord(i, word, word, "keep"))
            out.append(word)
        elif op == "sub":
            replacement = _substitute(word, vocabulary, seed_parts, i)
            alignment.append(AlignmentRecord(i, word, replacement, "sub"))
            out.append(replacement)
        elif op == "del":
            alignment.append(AlignmentRecord(i, word, None, "del"))
        else:  # insert before the original, then keep the original
            inserted = _draw_word(vocabulary, seed_parts, i)
            alignment.append(AlignmentRecord(i, None, inserted, "ins"))
            out.append(inserted)
            alignment.append(AlignmentRecord(i, word, word, "keep"))
            out.append(word)
    return CorruptionResult(tuple(out), tuple(alignment), n_edits)


def _draw_word(vocabulary: Sequence[str], seed_parts: Sequence[object], i: int) -> str:
    if not vocabulary:
        return "THE"
    idx = derive_seed(*seed_parts, "vocab", i) % len(vocabulary)
    return vocabulary[idx]


def _substitute(word: str, vocabulary: Sequence[str], seed_parts: Sequence[object], i: int) -> str:
    """Draw a replacement that differs from the original where possible."""
    if not vocabulary:
        return word[::-1] if len(word) > 1 else "THE"
    start = derive_seed(*seed_parts, "vocab", i) % len(vocabulary)
    for offset in range(len(vocabulary)):
        candidate = vocabulary[(start + offset) % len(vocabulary)]
        if candidate != word:
            return candidate
    return word[::-1] if len(word) > 1 else "THE"


def replay(alignment: Sequence[AlignmentRecord]) -> list[str]:
    """Reconstruct the corrupted transcript from the alignment log (I-015b)."""
    return [r.corrupted for r in alignment if r.op != "del" and r.corrupted is not None]


def replay_original(alignment: Sequence[AlignmentRecord]) -> list[str]:
    """Reconstruct the original transcript from the alignment log."""
    return [r.original for r in alignment if r.op != "ins" and r.original is not None]


def realised_rate(n_edits: int, total_words: int) -> float:
    return 0.0 if total_words == 0 else n_edits / total_words


def build_vocabulary(transcripts: Sequence[str]) -> tuple[str, ...]:
    """The instance's own vocabulary; insertions never introduce foreign words (D-22)."""
    seen: set[str] = set()
    for text in transcripts:
        seen.update(tokenize(text))
    return tuple(sorted(seen))
