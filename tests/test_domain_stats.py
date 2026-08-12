"""Fits, bootstrap intervals, equivalence, verdict rule — R-005, R-012, D-06, D-17."""

from __future__ import annotations

import numpy as np
import pytest

from audio_data_value.domain import stats


def clip_rows(cell_id: str, replicate: int, test_set: str, errors: list[int], refs: list[int]):
    return [
        {
            "cell_id": cell_id,
            "replicate": replicate,
            "test_set": test_set,
            "clip_id": f"c{i:03d}",
            "sub": e,
            "del": 0,
            "ins": 0,
            "hit": max(0, r - e),
            "n_ref_words": r,
            "csub": e,
            "cdel": 0,
            "cins": 0,
            "n_ref_chars": r * 5,
        }
        for i, (e, r) in enumerate(zip(errors, refs, strict=True))
    ]


# ------------------------------------------------------------------ power law


def test_powerlaw_fit_recovers_an_analytically_known_curve() -> None:
    hours = [5.0, 10.0, 25.0, 50.0]
    wers = [0.4 * h**-0.3 for h in hours]
    fit = stats.fit_powerlaw(hours, wers)
    assert fit is not None
    assert fit.a == pytest.approx(0.4, rel=1e-9)
    assert fit.b == pytest.approx(-0.3, rel=1e-9)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-12)
    assert fit.n_points == 4


def test_powerlaw_refuses_fewer_than_three_hour_levels() -> None:
    """D-17: a two-point fit is not a warning case, it is out of scope."""
    assert stats.fit_powerlaw([5.0, 25.0], [0.4, 0.2]) is None
    assert stats.fit_powerlaw([5.0, 5.0, 5.0], [0.4, 0.3, 0.2]) is None


def test_powerlaw_inversion_round_trips() -> None:
    fit = stats.fit_powerlaw([5.0, 10.0, 25.0], [0.4 * h**-0.3 for h in (5.0, 10.0, 25.0)])
    assert fit is not None
    assert fit.invert(fit.predict(12.0)) == pytest.approx(12.0, rel=1e-9)


def test_equivalence_reports_out_of_support_instead_of_extrapolating() -> None:
    """RSK-04: no equivalence number outside the fitted range."""
    hours = [5.0, 10.0, 25.0]
    fit = stats.fit_powerlaw(hours, [0.4 * h**-0.3 for h in hours])
    assert fit is not None
    inside = stats.clean_hour_equivalence(fit, "cell", fit.predict(12.0))
    assert inside.out_of_support is False
    assert inside.equivalent_hours == pytest.approx(12.0, rel=1e-6)

    outside = stats.clean_hour_equivalence(fit, "cell", 0.9)
    assert outside.out_of_support is True
    assert np.isnan(outside.equivalent_hours)
    assert outside.bound is not None


# ------------------------------------------------------------------ bootstrap


def test_bootstrap_ci_brackets_a_known_difference() -> None:
    n = 200
    rng = np.random.default_rng(0)
    refs = list(rng.integers(5, 15, size=n))
    a_err = [max(0, round(r * 0.30)) for r in refs]
    b_err = [max(0, round(r * 0.10)) for r in refs]
    data = stats.ClipDataset(
        clip_rows("a", 0, "t", a_err, refs) + clip_rows("b", 0, "t", b_err, refs)
    )
    effect = stats.DeltaEffect((("a", 0, "t"),), (("b", 0, "t"),), "t")
    interval = stats.bootstrap_effect(data, effect, 300, 0.95, ["seed"])
    assert interval.ci_low > 0
    assert interval.ci_low <= interval.estimate <= interval.ci_high
    assert interval.estimate == pytest.approx(20.0, abs=2.0)


def test_bootstrap_is_reproducible_from_its_derived_seed() -> None:
    refs = [10] * 50
    data = stats.ClipDataset(clip_rows("a", 0, "t", [3] * 50, refs))
    effect = stats.PointEffect((("a", 0, "t"),), "t")
    first = stats.bootstrap_effect(data, effect, 100, 0.95, ["x"])
    second = stats.bootstrap_effect(data, effect, 100, 0.95, ["x"])
    assert (first.ci_low, first.ci_high) == (second.ci_low, second.ci_high)


def test_aggregate_matches_clip_recomputation() -> None:
    """I-024: the aggregate is a function of the clip table, not a separate number."""
    refs = [4, 7, 9]
    errs = [1, 0, 3]
    data = stats.ClipDataset(clip_rows("a", 0, "t", errs, refs))
    assert data.wer([("a", 0, "t")]) == pytest.approx(sum(errs) / sum(refs))


def test_clip_bootstrap_pairs_cells_within_a_test_set() -> None:
    """D-06: one resampled index vector is applied to every key, preserving pairing."""
    refs = [10] * 40
    data = stats.ClipDataset(
        clip_rows("a", 0, "t", [2] * 40, refs) + clip_rows("b", 0, "t", [2] * 40, refs)
    )
    effect = stats.DeltaEffect((("a", 0, "t"),), (("b", 0, "t"),), "t")
    interval = stats.bootstrap_effect(data, effect, 100, 0.95, ["s"])
    assert interval.ci_low == pytest.approx(0.0)
    assert interval.ci_high == pytest.approx(0.0)


# ------------------------------------------------------------------ verdicts


@pytest.mark.parametrize(
    ("low", "high", "predicted", "expected"),
    [
        (1.0, 3.0, "positive", "supported"),
        (1.0, 3.0, "negative", "refuted"),
        (-3.0, -1.0, "negative", "supported"),
        (-3.0, -1.0, "positive", "refuted"),
        (-1.0, 2.0, "positive", "inconclusive"),
        (0.0, 2.0, "positive", "inconclusive"),
    ],
)
def test_verdict_rule_truth_table(low: float, high: float, predicted: str, expected: str) -> None:
    interval = stats.Interval((low + high) / 2, low, high, 100)
    result = stats.decide("H", interval, predicted, abs((low + high) / 2), 0.5)  # type: ignore[arg-type]
    assert result.verdict == expected


def test_missing_runs_are_inconclusive_not_absent() -> None:
    interval = stats.Interval(float("nan"), float("nan"), float("nan"), 0)
    result = stats.decide("H", interval, "positive", float("nan"), 0.5, available=False)
    assert result.verdict == "inconclusive"
    assert "missing" in result.reason


def test_negligible_flag_separates_statistical_from_practical_significance() -> None:
    interval = stats.Interval(0.2, 0.1, 0.3, 100)
    result = stats.decide("H", interval, "positive", 0.2, 0.5)
    assert result.verdict == "supported"
    assert result.negligible is True

    big = stats.decide("H", stats.Interval(4.0, 3.0, 5.0, 100), "positive", 4.0, 0.5)
    assert big.negligible is False


def test_slope_effect_reports_nan_without_enough_hour_levels() -> None:
    refs = [10] * 20
    data = stats.ClipDataset(clip_rows("a", 0, "t", [2] * 20, refs))
    effect = stats.SlopeEffect((stats.SeriesPoint(5.0, (("a", 0, "t"),)),), "t")
    assert effect.available is False
    assert np.isnan(effect.compute(data))
