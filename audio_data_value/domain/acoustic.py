"""Acoustic degradation maths (D-23, I-012).

The analytical mixing gain is *not* the achieved dose once silence, clipping,
resampling, and lossy encoding are involved, so this module is written so the
pipeline can re-measure the dose from the bytes it actually wrote.

Definitions frozen by D-23:

* **Active speech** = the 25 ms frames whose energy is within 30 dB of the
  clip's peak frame energy. Active power is the mean power over those frames.
* A clip with no active frame, or with active power below -60 dBFS, is
  ``snr_undefined``: excluded from the I-012 check and counted in the summary.
* If mixing would clip, the **whole mixture** is scaled down, preserving SNR,
  and ``peak_scaled`` is recorded.

Pure: no I/O. Randomness enters only through an explicitly derived seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FRAME_MS = 25.0
"""Analysis frame for active-speech detection (D-23)."""

PEAK_DROP_DB = 30.0
"""A frame is active when within this many dB of the clip's peak frame (D-23)."""

MIN_ACTIVE_DBFS = -60.0
"""Below this, active speech is treated as undefined rather than measured (D-23)."""

_EPS = 1e-20


def frame_powers(
    x: NDArray[np.float64], sr: int, frame_ms: float = FRAME_MS
) -> NDArray[np.float64]:
    """Mean square power of consecutive non-overlapping frames."""
    n = max(1, round(sr * frame_ms / 1000.0))
    usable = (len(x) // n) * n
    if usable == 0:
        return np.asarray([float(np.mean(np.square(x)))] if len(x) else [0.0], dtype=np.float64)
    frames = x[:usable].reshape(-1, n)
    return np.asarray(np.mean(np.square(frames), axis=1), dtype=np.float64)


def active_frame_mask(
    powers: NDArray[np.float64], peak_drop_db: float = PEAK_DROP_DB
) -> NDArray[np.bool_]:
    peak = float(powers.max()) if powers.size else 0.0
    if peak <= 0.0:
        return np.zeros_like(powers, dtype=bool)
    threshold = peak * (10.0 ** (-peak_drop_db / 10.0))
    return np.asarray(powers >= threshold, dtype=bool)


def active_power(x: NDArray[np.float64], sr: int) -> float | None:
    """Mean power over active-speech frames, or None when undefined (D-23)."""
    powers = frame_powers(x, sr)
    mask = active_frame_mask(powers)
    if not mask.any():
        return None
    value = float(np.mean(powers[mask]))
    if value <= 0.0:
        return None
    if 10.0 * np.log10(value + _EPS) < MIN_ACTIVE_DBFS:
        return None
    return value


def generate_noise(family: str, n_samples: int, seed: int) -> NDArray[np.float64]:
    """Unit-variance noise of the requested family, deterministic in ``seed``."""
    rng = np.random.default_rng(seed)
    if family == "white":
        noise = rng.standard_normal(n_samples)
    elif family == "pink":
        noise = _pink(rng, n_samples)
    elif family == "babble":  # pragma: no cover - absent from the v1 manifest (D-01)
        raise ValueError(
            "noise_family 'babble' requires a noise-donor partition, which is not built "
            "in the v1 manifest (D-01)"
        )
    else:
        raise ValueError(f"unknown noise_family {family!r}")
    std = float(np.std(noise))
    return np.asarray(noise / std if std > 0 else noise, dtype=np.float64)


def _pink(rng: np.random.Generator, n: int) -> NDArray[np.float64]:
    """1/f noise by spectral shaping of white noise."""
    if n <= 1:
        return rng.standard_normal(max(n, 0))
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.arange(spectrum.size, dtype=np.float64)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    return np.asarray(np.fft.irfft(spectrum * scale, n=n), dtype=np.float64)


def solve_gain(signal_active_power: float, noise_power: float, target_snr_db: float) -> float:
    """Noise gain g such that ``10log10(P_s / (g^2 P_n)) == target_snr_db``."""
    if noise_power <= 0.0:
        raise ValueError("noise power must be positive")
    target_noise_power = signal_active_power / (10.0 ** (target_snr_db / 10.0))
    return float(np.sqrt(target_noise_power / noise_power))


@dataclass(frozen=True)
class MixResult:
    audio: NDArray[np.float64]
    peak_scaled: bool
    peak_scale: float


def mix(
    signal: NDArray[np.float64], noise: NDArray[np.float64], gain: float, headroom: float = 0.999
) -> MixResult:
    """Add scaled noise, scaling the whole mixture down if it would clip (D-23)."""
    mixed = signal + gain * noise
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > headroom:
        scale = headroom / peak
        return MixResult(mixed * scale, True, scale)
    return MixResult(mixed, False, 1.0)


def measure_achieved_snr(
    clean: NDArray[np.float64], mixed: NDArray[np.float64], sr: int, peak_scale: float = 1.0
) -> float | None:
    """SNR of ``mixed`` against ``clean``, measured over the clean clip's active frames.

    This is the measurement D-23 requires: it runs on audio decoded back from
    the file that was written, so it describes the data the model actually
    trains on rather than the gain that was solved for.
    """
    n = min(len(clean), len(mixed))
    if n == 0:
        return None
    clean = clean[:n]
    mixed = mixed[:n]
    reference = clean * peak_scale
    residual = mixed - reference

    sig_powers = frame_powers(reference, sr)
    res_powers = frame_powers(residual, sr)
    mask = active_frame_mask(frame_powers(clean, sr))
    size = min(sig_powers.size, res_powers.size, mask.size)
    mask = mask[:size]
    if not mask.any():
        return None
    sig = float(np.mean(sig_powers[:size][mask]))
    res = float(np.mean(res_powers[:size][mask]))
    if sig <= 0.0 or res <= 0.0:
        return None
    return float(10.0 * np.log10(sig / res))


def to_float64(x: NDArray[np.generic]) -> NDArray[np.float64]:
    return np.asarray(x, dtype=np.float64)
