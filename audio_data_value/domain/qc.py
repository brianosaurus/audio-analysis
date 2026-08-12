"""Per-clip quality-control metrics (R-008).

Computed for every pool and every perturbed instance and stored as Parquet. The
thresholds below are *diagnostic* — they flag clips for a human to look at. They
are deliberately not experiment parameters, so they do not live in the manifest
(R-007 governs cell parameters).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .acoustic import active_frame_mask, active_power, frame_powers

SILENCE_DROP_DB = 40.0
"""A frame counts as silence when more than this far below the clip's peak frame."""

MIN_CHARS_PER_SECOND = 3.0
MAX_CHARS_PER_SECOND = 30.0
"""Plausible speaking-rate band; outside it the transcript probably does not match."""

_EPS = 1e-20


@dataclass
class QCRecord:
    """One row of a `qc.parquet` file."""

    scope: str
    clip_id: str
    duration_s: float = 0.0
    snr_db_est: float | None = None
    snr_db_achieved: float | None = None
    snr_undefined: bool = False
    peak_scaled: bool = False
    silence_ratio: float = 0.0
    chars_per_second: float = 0.0
    length_ratio_flag: bool = False
    n_words: int = 0
    quarantined: bool = False
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def silence_ratio(x: NDArray[np.float64], sr: int) -> float:
    powers = frame_powers(x, sr)
    peak = float(powers.max()) if powers.size else 0.0
    if peak <= 0.0:
        return 1.0
    threshold = peak * (10.0 ** (-SILENCE_DROP_DB / 10.0))
    return float(np.mean(powers < threshold))


def estimate_snr_db(x: NDArray[np.float64], sr: int) -> tuple[float | None, bool]:
    """Estimate in-clip SNR as active-speech power over the noise floor.

    The noise floor is the mean power of the non-active frames; a clip with no
    inactive frame has no measurable floor and reports ``None``.
    Returns ``(snr_db, undefined)``.
    """
    signal = active_power(x, sr)
    if signal is None:
        return None, True
    powers = frame_powers(x, sr)
    mask = active_frame_mask(powers)
    inactive = powers[~mask]
    if inactive.size == 0:
        return None, False
    floor = float(np.mean(inactive))
    if floor <= 0.0:
        return None, False
    return float(10.0 * np.log10((signal + _EPS) / (floor + _EPS))), False


def compute(
    scope: str,
    clip_id: str,
    audio: NDArray[np.float64],
    sr: int,
    transcript: str,
) -> QCRecord:
    """All QC metrics for one clip (R-008)."""
    duration = len(audio) / sr if sr else 0.0
    snr_db, undefined = estimate_snr_db(audio, sr)
    chars = len(transcript)
    cps = chars / duration if duration > 0 else 0.0
    return QCRecord(
        scope=scope,
        clip_id=clip_id,
        duration_s=float(duration),
        snr_db_est=snr_db,
        snr_undefined=undefined,
        silence_ratio=silence_ratio(audio, sr),
        chars_per_second=float(cps),
        length_ratio_flag=bool(
            duration <= 0.0 or cps < MIN_CHARS_PER_SECOND or cps > MAX_CHARS_PER_SECOND
        ),
        n_words=len(transcript.split()),
    )


def quarantine_record(scope: str, clip_id: str, reason: str) -> QCRecord:
    return QCRecord(scope=scope, clip_id=clip_id, quarantined=True, reason=reason)


QC_COLUMNS = tuple(QCRecord(scope="", clip_id="").to_dict().keys())
