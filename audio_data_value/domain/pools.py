"""Pool ordering, nesting, and capacity (D-04, D-18, I-019).

Independently sampled pools would confound "more hours" with "different speaker
and chapter composition", which is the quantity axis's entire claim. Instead a
single deterministic **total ordering** is computed per `(split, speaker
filter)`, emitted round-robin across speakers, and every pool is a *prefix* of
it. Prefixes are therefore speaker-balanced by construction, and every smaller
pool is an exact subset of every larger one.

Pure: no I/O, no global RNG. All randomness enters through `derive_seed`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .hashing import derive_seed, sha256_hex


@dataclass(frozen=True)
class ClipRef:
    """The minimum a clip must expose to be ordered into a pool."""

    clip_id: str
    speaker_id: str
    chapter_id: str
    duration_s: float


@dataclass(frozen=True)
class Ordering:
    """One total ordering of a `(split, speaker filter)` family."""

    clip_ids: tuple[str, ...]
    durations: tuple[float, ...]
    speaker_ids: tuple[str, ...]
    ordering_hash: str

    def cumulative_hours(self) -> list[float]:
        total = 0.0
        out: list[float] = []
        for d in self.durations:
            total += d
            out.append(total / 3600.0)
        return out

    @property
    def total_hours(self) -> float:
        return sum(self.durations) / 3600.0


def _sorted_speakers(clips: Iterable[ClipRef]) -> list[str]:
    return sorted({c.speaker_id for c in clips})


def shuffled_speakers(
    clips: Sequence[ClipRef], experiment_hash: str, split: str, speaker_filter: str | int
) -> list[str]:
    """Speakers in a deterministic, seed-dependent order.

    Sorting by a derived per-speaker key is a shuffle that needs no RNG state,
    so it is independent of iteration order (I-007). The key deliberately does
    *not* depend on ``speaker_filter``: a 10-speaker selection is then a prefix
    of the all-speaker selection, so the diversity axis draws from a subset of
    the same speakers rather than an unrelated draw.
    """
    _ = speaker_filter
    speakers = _sorted_speakers(clips)
    return sorted(
        speakers,
        key=lambda s: (derive_seed(experiment_hash, "pool_order", split, s), s),
    )


def select_speakers(
    clips: Sequence[ClipRef], experiment_hash: str, split: str, speaker_filter: str | int
) -> list[str]:
    """The speakers a `speaker_filter` admits, in ordering order."""
    order = shuffled_speakers(clips, experiment_hash, split, speaker_filter)
    if speaker_filter == "all":
        return order
    assert isinstance(speaker_filter, int)
    return order[:speaker_filter]


def achievable_hours(
    clips: Sequence[ClipRef], experiment_hash: str, split: str, speaker_filter: str | int
) -> tuple[float, int]:
    """`(hours, n_speakers)` this split can supply under ``speaker_filter`` (B-009)."""
    chosen = set(select_speakers(clips, experiment_hash, split, speaker_filter))
    hours = sum(c.duration_s for c in clips if c.speaker_id in chosen) / 3600.0
    return hours, len(chosen)


def build_ordering(
    clips: Sequence[ClipRef], experiment_hash: str, split: str, speaker_filter: str | int
) -> Ordering:
    """One round-robin ordering across the admitted speakers (D-18)."""
    chosen = select_speakers(clips, experiment_hash, split, speaker_filter)
    chosen_set = set(chosen)
    by_speaker: dict[str, list[ClipRef]] = {s: [] for s in chosen}
    for clip in clips:
        if clip.speaker_id in chosen_set:
            by_speaker[clip.speaker_id].append(clip)
    for speaker, items in by_speaker.items():
        items.sort(
            key=lambda c: (
                derive_seed(experiment_hash, "clip_order", split, speaker, c.clip_id),
                c.clip_id,
            )
        )

    ordered: list[ClipRef] = []
    depth = 0
    remaining = True
    while remaining:
        remaining = False
        for speaker in chosen:
            items = by_speaker[speaker]
            if depth < len(items):
                ordered.append(items[depth])
                remaining = True
        depth += 1

    return Ordering(
        clip_ids=tuple(c.clip_id for c in ordered),
        durations=tuple(c.duration_s for c in ordered),
        speaker_ids=tuple(c.speaker_id for c in ordered),
        ordering_hash=sha256_hex(
            {
                "experiment_hash": experiment_hash,
                "split": split,
                "speaker_filter": speaker_filter,
                "clip_ids": [c.clip_id for c in ordered],
            }
        ),
    )


def prefix_for_hours(ordering: Ordering, hours: float) -> list[str]:
    """The shortest prefix whose cumulative duration reaches ``hours`` (D-18).

    Returns the whole ordering when it is shorter than ``hours``; callers check
    capacity separately with :func:`achievable_hours` so the refusal (B-009)
    carries the achievable maximum.
    """
    target_s = hours * 3600.0
    total = 0.0
    out: list[str] = []
    for clip_id, duration in zip(ordering.clip_ids, ordering.durations, strict=True):
        if total >= target_s:
            break
        out.append(clip_id)
        total += duration
    return out


def pool_hours(ordering: Ordering, clip_ids: Sequence[str]) -> float:
    index = {cid: d for cid, d in zip(ordering.clip_ids, ordering.durations, strict=True)}
    return sum(index[c] for c in clip_ids) / 3600.0
