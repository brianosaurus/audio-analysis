"""Pool ordering, nesting, and capacity — R-001, I-019, D-04, D-18."""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from audio_data_value.domain.pools import (
    ClipRef,
    achievable_hours,
    build_ordering,
    prefix_for_hours,
    select_speakers,
)

EXP = "experiment-hash-0"


def corpus(n_speakers: int = 5, per_speaker: int = 6, duration: float = 60.0) -> list[ClipRef]:
    return [
        ClipRef(f"s{s}-c0-{i:03d}", f"s{s}", "c0", duration)
        for s in range(n_speakers)
        for i in range(per_speaker)
    ]


def test_pool_nesting() -> None:
    """I-019: every smaller pool is an exact prefix-subset of every larger one."""
    clips = corpus()
    ordering = build_ordering(clips, EXP, "train", "all")
    small = prefix_for_hours(ordering, 0.1)
    medium = prefix_for_hours(ordering, 0.3)
    large = prefix_for_hours(ordering, 0.5)
    assert medium[: len(small)] == small
    assert large[: len(medium)] == medium
    assert set(small) <= set(medium) <= set(large)


def test_pool_prefix_stability() -> None:
    """I-003/I-019: the same manifest and seed give byte-identical orderings."""
    clips = corpus()
    a = build_ordering(clips, EXP, "train", "all")
    b = build_ordering(list(reversed(clips)), EXP, "train", "all")
    assert a.clip_ids == b.clip_ids
    assert a.ordering_hash == b.ordering_hash


def test_ordering_is_speaker_balanced() -> None:
    """D-18: round-robin emission keeps prefixes balanced across speakers."""
    ordering = build_ordering(corpus(n_speakers=4, per_speaker=5), EXP, "train", "all")
    first_eight = ordering.speaker_ids[:8]
    counts = {s: first_eight.count(s) for s in set(first_eight)}
    assert len(counts) == 4
    assert max(counts.values()) - min(counts.values()) <= 1


def test_speaker_filter_selects_a_stable_subset() -> None:
    clips = corpus(n_speakers=8)
    two = select_speakers(clips, EXP, "train", 2)
    three = select_speakers(clips, EXP, "train", 3)
    assert len(two) == 2 and len(three) == 3
    assert three[:2] == two  # the filter is a prefix of the same shuffled order


def test_pools_capacity_reports_the_achievable_maximum() -> None:
    """B-009 needs an honest achievable figure, not just a refusal."""
    clips = corpus(n_speakers=10, per_speaker=6, duration=60.0)
    hours_all, n_all = achievable_hours(clips, EXP, "train", "all")
    hours_two, n_two = achievable_hours(clips, EXP, "train", 2)
    assert n_all == 10 and pytest.approx(hours_all, rel=1e-9) == 1.0
    assert n_two == 2 and pytest.approx(hours_two, rel=1e-9) == 0.2


def test_prefix_never_exceeds_available_clips() -> None:
    ordering = build_ordering(corpus(n_speakers=2, per_speaker=2, duration=1.0), EXP, "t", "all")
    assert prefix_for_hours(ordering, 100.0) == list(ordering.clip_ids)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n_speakers=st.integers(min_value=1, max_value=6),
    per_speaker=st.integers(min_value=1, max_value=8),
    target=st.floats(min_value=0.0, max_value=0.5),
)
def test_ordering_is_a_total_order_with_nested_prefixes(
    n_speakers: int, per_speaker: int, target: float
) -> None:
    """Property backing I-019: total order, unique clips, nested prefixes, capped hours."""
    clips = corpus(n_speakers, per_speaker, duration=30.0)
    ordering = build_ordering(clips, EXP, "train", "all")
    assert len(set(ordering.clip_ids)) == len(ordering.clip_ids) == len(clips)

    prefix = prefix_for_hours(ordering, target)
    assert prefix == list(ordering.clip_ids[: len(prefix)])
    bigger = prefix_for_hours(ordering, target + 0.05)
    assert bigger[: len(prefix)] == prefix
    assert len(prefix) <= len(clips)
