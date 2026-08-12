"""Fits, bootstrap intervals, equivalence, and the verdict rule (D-06, D-17, RSK-04).

All of it is pure: the caller supplies the per-clip dataset (D-16), the seeds,
and the configuration. Nothing here reads a file or a global RNG.

Power-law fits are restricted to series with at least three distinct hour
levels — fitting a two-parameter curve through fewer points is a manifest error
caught at load (B-021), not a warning emitted here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .hashing import derive_seed

MIN_FIT_POINTS = 3

Verdict = Literal["supported", "refuted", "inconclusive"]
Sign = Literal["positive", "negative"]


# --------------------------------------------------------------------------- data


ResultKey = tuple[str, int, str]  # (cell_id, replicate, test_set)


class ClipDataset:
    """Per-clip error counts, indexed for repeated bootstrap resampling.

    Within a test set every evaluated key scores the same clip list, so one
    resampled index vector can be applied to every key at once. That is exactly
    the "resampling clips within test set and replicates jointly" of D-06: it
    preserves the pairing between cells that makes a difference-of-WER interval
    meaningful.
    """

    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        by_test: dict[str, list[str]] = {}
        grouped: dict[ResultKey, list[Mapping[str, Any]]] = {}
        for row in rows:
            key: ResultKey = (str(row["cell_id"]), int(row["replicate"]), str(row["test_set"]))
            grouped.setdefault(key, []).append(row)
        for (_, _, test_set), items in grouped.items():
            ids = sorted(str(r["clip_id"]) for r in items)
            existing = by_test.get(test_set)
            if existing is None:
                by_test[test_set] = ids
            elif existing != ids:
                by_test[test_set] = sorted(set(existing) & set(ids))

        self.clip_index: dict[str, dict[str, int]] = {
            t: {c: i for i, c in enumerate(ids)} for t, ids in by_test.items()
        }
        self.errors: dict[ResultKey, NDArray[np.float64]] = {}
        self.ref_words: dict[ResultKey, NDArray[np.float64]] = {}
        self.char_errors: dict[ResultKey, NDArray[np.float64]] = {}
        self.ref_chars: dict[ResultKey, NDArray[np.float64]] = {}
        for key, items in grouped.items():
            index = self.clip_index[key[2]]
            n = len(index)
            err = np.zeros(n, dtype=np.float64)
            ref = np.zeros(n, dtype=np.float64)
            cerr = np.zeros(n, dtype=np.float64)
            cref = np.zeros(n, dtype=np.float64)
            for row in items:
                pos = index.get(str(row["clip_id"]))
                if pos is None:
                    continue
                err[pos] = float(row["sub"]) + float(row["del"]) + float(row["ins"])
                ref[pos] = float(row["n_ref_words"])
                cerr[pos] = float(row["csub"]) + float(row["cdel"]) + float(row["cins"])
                cref[pos] = float(row["n_ref_chars"])
            self.errors[key] = err
            self.ref_words[key] = ref
            self.char_errors[key] = cerr
            self.ref_chars[key] = cref

    @property
    def keys(self) -> list[ResultKey]:
        return sorted(self.errors)

    def n_clips(self, test_set: str) -> int:
        return len(self.clip_index.get(test_set, {}))

    def wer(self, keys: Sequence[ResultKey], sample: NDArray[np.intp] | None = None) -> float:
        """Pooled WER over ``keys`` (typically the replicates of one cell)."""
        num = 0.0
        den = 0.0
        for key in keys:
            err = self.errors[key]
            ref = self.ref_words[key]
            if sample is not None:
                err = err[sample]
                ref = ref[sample]
            num += float(err.sum())
            den += float(ref.sum())
        return num / den if den > 0 else float("nan")

    def cer(self, keys: Sequence[ResultKey]) -> float:
        num = sum(float(self.char_errors[k].sum()) for k in keys)
        den = sum(float(self.ref_chars[k].sum()) for k in keys)
        return num / den if den > 0 else float("nan")


# --------------------------------------------------------------------------- fits


@dataclass(frozen=True)
class PowerLaw:
    """``WER = a * H^b`` fitted by OLS in log-log space."""

    a: float
    b: float
    hours_min: float
    hours_max: float
    n_points: int
    r_squared: float

    def predict(self, hours: float) -> float:
        return float(self.a * hours**self.b)

    def invert(self, wer: float) -> float:
        """Hours whose predicted WER equals ``wer``."""
        if wer <= 0 or self.a <= 0 or self.b == 0:
            return float("nan")
        return float((wer / self.a) ** (1.0 / self.b))

    def supports(self, wer: float) -> bool:
        lo = min(self.predict(self.hours_min), self.predict(self.hours_max))
        hi = max(self.predict(self.hours_min), self.predict(self.hours_max))
        return lo <= wer <= hi


def fit_powerlaw(hours: Sequence[float], wers: Sequence[float]) -> PowerLaw | None:
    """Fit ``WER = a H^b``; ``None`` when the series cannot support a fit (D-17)."""
    pairs = [
        (float(h), float(w))
        for h, w in zip(hours, wers, strict=True)
        if h > 0 and w > 0 and np.isfinite(w)
    ]
    distinct = {h for h, _ in pairs}
    if len(distinct) < MIN_FIT_POINTS:
        return None
    x = np.log(np.array([h for h, _ in pairs]))
    y = np.log(np.array([w for _, w in pairs]))
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    ss_res = float(np.sum((y - predicted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return PowerLaw(
        a=float(np.exp(intercept)),
        b=float(slope),
        hours_min=min(distinct),
        hours_max=max(distinct),
        n_points=len(distinct),
        r_squared=r2,
    )


# --------------------------------------------------------------------------- effects


@dataclass(frozen=True)
class SeriesPoint:
    hours: float
    keys: tuple[ResultKey, ...]


@dataclass(frozen=True)
class SlopeEffect:
    """The fitted power-law exponent of one series (its dose-response slope)."""

    points: tuple[SeriesPoint, ...]
    test_set: str

    def compute(self, data: ClipDataset, sample: NDArray[np.intp] | None = None) -> float:
        hours = [p.hours for p in self.points]
        wers = [data.wer(list(p.keys), sample) for p in self.points]
        fit = fit_powerlaw(hours, wers)
        return float("nan") if fit is None else fit.b

    def wer_points(self, data: ClipDataset) -> float:
        hours = [p.hours for p in self.points]
        wers = [data.wer(list(p.keys)) for p in self.points]
        fit = fit_powerlaw(hours, wers)
        if fit is None:
            return float("nan")
        return abs(fit.predict(fit.hours_max) - fit.predict(fit.hours_min)) * 100.0

    @property
    def available(self) -> bool:
        return len({p.hours for p in self.points}) >= MIN_FIT_POINTS


@dataclass(frozen=True)
class DeltaEffect:
    """ΔWER in absolute WER points between two named cells."""

    a_keys: tuple[ResultKey, ...]
    b_keys: tuple[ResultKey, ...]
    test_set: str

    def compute(self, data: ClipDataset, sample: NDArray[np.intp] | None = None) -> float:
        return (data.wer(list(self.a_keys), sample) - data.wer(list(self.b_keys), sample)) * 100.0

    def wer_points(self, data: ClipDataset) -> float:
        return abs(self.compute(data))

    @property
    def available(self) -> bool:
        return bool(self.a_keys) and bool(self.b_keys)


@dataclass(frozen=True)
class PointEffect:
    """The WER of one cell, in absolute WER points; used for dose-response CIs."""

    keys: tuple[ResultKey, ...]
    test_set: str

    def compute(self, data: ClipDataset, sample: NDArray[np.intp] | None = None) -> float:
        return data.wer(list(self.keys), sample) * 100.0

    def wer_points(self, data: ClipDataset) -> float:
        return abs(self.compute(data))

    @property
    def available(self) -> bool:
        return bool(self.keys)


Effect = SlopeEffect | DeltaEffect | PointEffect


# --------------------------------------------------------------------------- bootstrap


@dataclass(frozen=True)
class Interval:
    estimate: float
    ci_low: float
    ci_high: float
    n_resamples: int


def bootstrap_effect(
    data: ClipDataset,
    effect: Effect,
    resamples: int,
    ci: float,
    seed_parts: Sequence[Any],
) -> Interval:
    """Percentile bootstrap over clips within the effect's test set (D-06)."""
    estimate = effect.compute(data)
    n = data.n_clips(effect.test_set)
    if n == 0 or resamples <= 0:
        return Interval(estimate, float("nan"), float("nan"), 0)
    rng = np.random.default_rng(derive_seed(*seed_parts, "bootstrap", effect.test_set))
    draws = np.empty(resamples, dtype=np.float64)
    for i in range(resamples):
        sample = rng.integers(0, n, size=n, dtype=np.intp)
        draws[i] = effect.compute(data, sample)
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        return Interval(estimate, float("nan"), float("nan"), 0)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(finite, alpha))
    hi = float(np.quantile(finite, 1.0 - alpha))
    return Interval(estimate, lo, hi, int(finite.size))


# --------------------------------------------------------------------------- verdicts


@dataclass(frozen=True)
class VerdictResult:
    hyp_id: str
    estimate: float
    ci_low: float
    ci_high: float
    verdict: Verdict
    negligible: bool
    reason: str


def decide(
    hyp_id: str,
    interval: Interval,
    predicted_sign: Sign,
    wer_points: float,
    negligible_threshold: float,
    available: bool = True,
) -> VerdictResult:
    """The D-06 rule: sign-matched CI exclusion of zero, plus a negligible flag."""
    if not available or not np.isfinite(interval.estimate) or not np.isfinite(interval.ci_low):
        return VerdictResult(
            hyp_id,
            interval.estimate,
            interval.ci_low,
            interval.ci_high,
            "inconclusive",
            False,
            "required runs missing or effect not computable",
        )
    excludes_zero = interval.ci_low > 0 or interval.ci_high < 0
    if not excludes_zero:
        return VerdictResult(
            hyp_id,
            interval.estimate,
            interval.ci_low,
            interval.ci_high,
            "inconclusive",
            False,
            "confidence interval contains zero",
        )
    observed: Sign = "positive" if interval.estimate > 0 else "negative"
    negligible = bool(np.isfinite(wer_points) and abs(wer_points) < negligible_threshold)
    if observed == predicted_sign:
        return VerdictResult(
            hyp_id,
            interval.estimate,
            interval.ci_low,
            interval.ci_high,
            "supported",
            negligible,
            "CI excludes zero with the predicted sign",
        )
    return VerdictResult(
        hyp_id,
        interval.estimate,
        interval.ci_low,
        interval.ci_high,
        "refuted",
        negligible,
        f"CI excludes zero with sign {observed}, predicted {predicted_sign}",
    )


# --------------------------------------------------------------------------- equivalence


@dataclass(frozen=True)
class Equivalence:
    cell_id: str
    wer: float
    equivalent_hours: float
    out_of_support: bool
    bound: str | None


def clean_hour_equivalence(fit: PowerLaw, cell_id: str, wer: float) -> Equivalence:
    """Invert the clean curve at ``wer``, refusing to extrapolate (RSK-04)."""
    if not fit.supports(wer):
        lo = fit.predict(fit.hours_max)
        hi = fit.predict(fit.hours_min)
        bound = f"below {min(lo, hi):.4f}" if wer < min(lo, hi) else f"above {max(lo, hi):.4f}"
        return Equivalence(cell_id, wer, float("nan"), True, bound)
    return Equivalence(cell_id, wer, fit.invert(wer), False, None)
