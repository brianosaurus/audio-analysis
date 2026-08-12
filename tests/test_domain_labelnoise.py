"""Label-noise dose and alignment replay — R-002, R-011, I-015, D-22."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from audio_data_value.domain import labelnoise

WEIGHTS = {"sub": 0.5, "del": 0.3, "ins": 0.2}
TOLERANCE_PP = 0.005  # I-015(a): +/- 0.5 percentage points at corpus scope


def corrupt_corpus(
    transcripts: dict[str, str], rate: float, seed: object = "seed"
) -> tuple[float, int]:
    counts = {c: len(labelnoise.tokenize(t)) for c, t in transcripts.items()}
    budget = labelnoise.allocate_budget(counts, rate, [seed])
    vocabulary = labelnoise.build_vocabulary(list(transcripts.values()))
    edits = 0
    for clip_id, text in transcripts.items():
        result = labelnoise.corrupt(
            labelnoise.tokenize(text), budget[clip_id], WEIGHTS, vocabulary, [seed, clip_id]
        )
        edits += result.n_edits
    total = sum(counts.values())
    return labelnoise.realised_rate(edits, total), total


def test_labelnoise_corpus_rate_on_short_clips() -> None:
    """I-015(a) with a corpus dominated by 1- and 2-word clips (the AR-009 case)."""
    transcripts = {f"c{i}": ("HELLO" if i % 2 else "HELLO WORLD") for i in range(200)}
    for rate in (0.05, 0.10, 0.20):
        realised, total = corrupt_corpus(transcripts, rate)
        assert abs(realised - rate) <= TOLERANCE_PP, (rate, realised, total)


def test_budget_is_exactly_the_rounded_corpus_budget() -> None:
    counts = {f"c{i}": 7 for i in range(13)}
    for rate in (0.0, 0.05, 0.5, 1.0):
        alloc = labelnoise.allocate_budget(counts, rate, ["s"])
        assert sum(alloc.values()) == round(rate * sum(counts.values()))


def test_single_word_clips_receive_zero_or_one_edit() -> None:
    counts = {f"c{i}": 1 for i in range(20)}
    alloc = labelnoise.allocate_budget(counts, 0.2, ["s"])
    assert set(alloc.values()) <= {0, 1}
    assert sum(alloc.values()) == 4


def test_allocation_is_deterministic_and_order_independent() -> None:
    counts = {f"c{i}": i % 5 + 1 for i in range(50)}
    a = labelnoise.allocate_budget(counts, 0.13, ["s"])
    b = labelnoise.allocate_budget(dict(reversed(list(counts.items()))), 0.13, ["s"])
    assert a == b


def test_alignment_replay_reconstructs_both_transcripts() -> None:
    """I-015(b), R-011: the audit log replays the corruption exactly."""
    words = ["THE", "QUICK", "BROWN", "FOX", "JUMPS", "OVER", "THE", "LAZY", "DOG"]
    result = labelnoise.corrupt(words, 4, WEIGHTS, tuple(sorted(set(words))), ["s", "c0"])
    assert labelnoise.replay(result.alignment) == list(result.words)
    assert labelnoise.replay_original(result.alignment) == words
    assert result.n_edits == 4


def test_rate_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"rate must be in \[0, 1\]"):
        labelnoise.allocate_budget({"c": 3}, 1.5, ["s"])


def test_zero_rate_changes_nothing() -> None:
    words = ["ONE", "TWO", "THREE"]
    result = labelnoise.corrupt(words, 0, WEIGHTS, ("ONE",), ["s"])
    assert list(result.words) == words
    assert all(r.op == "keep" for r in result.alignment)


@settings(max_examples=60, deadline=None)
@given(
    words=st.lists(
        st.sampled_from(["ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON"]), min_size=0, max_size=12
    ),
    n_edits=st.integers(min_value=0, max_value=12),
)
def test_alignment_replay_property(words: list[str], n_edits: int) -> None:
    """I-015(b): replay is exact for any input, including empty transcripts."""
    vocabulary = tuple(sorted(set(words))) or ("ALPHA",)
    result = labelnoise.corrupt(words, n_edits, WEIGHTS, vocabulary, ["p"])
    assert labelnoise.replay(result.alignment) == list(result.words)
    assert labelnoise.replay_original(result.alignment) == words
    assert result.n_edits <= len(words)


@settings(max_examples=30, deadline=None)
@given(rate=st.floats(min_value=0.0, max_value=0.5), n_clips=st.integers(min_value=1, max_value=60))
def test_corpus_rate_property(rate: float, n_clips: int) -> None:
    """I-015(a) over rates in [0, 0.5] and corpora including 1- and 2-word clips."""
    transcripts = {
        f"c{i}": ("A" if i % 3 == 0 else "A B" if i % 3 == 1 else "A B C") for i in range(n_clips)
    }
    realised, total = corrupt_corpus(transcripts, rate)
    # The budget is integral, so the smallest achievable step is 1/total.
    assert abs(realised - rate) <= max(TOLERANCE_PP, 1.0 / total)
