"""SNR maths and QC metrics — R-008, I-012, D-23."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from audio_data_value.domain import acoustic, qc

SR = 16_000


def tone(seconds: float = 1.0, amplitude: float = 0.3, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return amplitude * np.sin(2 * np.pi * freq * t)


def mix_at(signal: np.ndarray, target_db: float, family: str = "pink", seed: int = 7):
    power = acoustic.active_power(signal, SR)
    assert power is not None
    noise = acoustic.generate_noise(family, len(signal), seed)
    gain = acoustic.solve_gain(power, float((noise**2).mean()), target_db)
    return acoustic.mix(signal, noise, gain)


@pytest.mark.parametrize("target", [0.0, 5.0, 10.0, 20.0, 30.0])
@pytest.mark.parametrize("family", ["pink", "white"])
def test_snr_accuracy(target: float, family: str) -> None:
    """I-012: achieved SNR is within +/-1 dB of target."""
    signal = tone()
    mixed = mix_at(signal, target, family)
    achieved = acoustic.measure_achieved_snr(signal, mixed.audio, SR, mixed.peak_scale)
    assert achieved is not None
    assert abs(achieved - target) <= 1.0


def test_silence_is_snr_undefined() -> None:
    """D-23: a clip with no active speech is flagged, not silently mixed."""
    assert acoustic.active_power(np.zeros(SR), SR) is None
    record = qc.compute("s", "c", np.zeros(SR), SR, "HELLO")
    assert record.snr_undefined is True


def test_near_silence_below_the_floor_is_undefined() -> None:
    """D-23: active power below -60 dBFS counts as undefined."""
    assert acoustic.active_power(tone(amplitude=1e-5), SR) is None


def test_clipping_scales_the_whole_mixture_and_records_it() -> None:
    """D-23: peak management preserves SNR and is recorded."""
    signal = tone(amplitude=0.99)
    mixed = mix_at(signal, 0.0)
    assert mixed.peak_scaled is True
    assert np.max(np.abs(mixed.audio)) <= 1.0
    achieved = acoustic.measure_achieved_snr(signal, mixed.audio, SR, mixed.peak_scale)
    assert achieved is not None and abs(achieved - 0.0) <= 1.0


def test_noise_generation_is_deterministic_in_its_seed() -> None:
    """I-003/I-007: no global RNG anywhere in the acoustic path."""
    a = acoustic.generate_noise("pink", 4096, 1234)
    b = acoustic.generate_noise("pink", 4096, 1234)
    c = acoustic.generate_noise("pink", 4096, 1235)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_babble_is_rejected_without_a_donor_partition() -> None:
    """D-01: babble is declarable but not built in v1."""
    with pytest.raises(ValueError, match="babble"):
        acoustic.generate_noise("babble", 16, 1)


def test_pink_noise_has_more_low_frequency_energy_than_white() -> None:
    pink = np.abs(np.fft.rfft(acoustic.generate_noise("pink", 8192, 3)))
    white = np.abs(np.fft.rfft(acoustic.generate_noise("white", 8192, 3)))
    low = slice(1, 200)
    high = slice(2000, 4000)
    assert pink[low].mean() / pink[high].mean() > white[low].mean() / white[high].mean()


def test_qc_metrics_on_a_known_signal() -> None:
    """R-008: duration, silence ratio, speaking rate, and the length-ratio flag."""
    signal = np.concatenate([tone(0.5), np.zeros(SR // 2)])
    record = qc.compute("pool:p", "c1", signal, SR, "A" * 10)
    assert record.duration_s == pytest.approx(1.0, abs=1e-6)
    assert 0.4 <= record.silence_ratio <= 0.6
    assert record.chars_per_second == pytest.approx(10.0, rel=1e-6)
    assert record.length_ratio_flag is False
    assert record.n_words == 1


def test_length_ratio_flag_catches_an_implausible_speaking_rate() -> None:
    record = qc.compute("pool:p", "c1", tone(1.0), SR, "X" * 500)
    assert record.length_ratio_flag is True


def test_qc_schema_is_stable() -> None:
    assert qc.QC_COLUMNS[:2] == ("scope", "clip_id")
    assert set(qc.QCRecord(scope="", clip_id="").to_dict()) == set(qc.QC_COLUMNS)


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    target=st.floats(min_value=0.0, max_value=30.0),
    amplitude=st.floats(min_value=0.01, max_value=0.4),
)
def test_snr_property(target: float, amplitude: float) -> None:
    """I-012 over targets in [0, 30] dB and a range of signal levels."""
    signal = tone(0.5, amplitude=amplitude)
    mixed = mix_at(signal, target)
    achieved = acoustic.measure_achieved_snr(signal, mixed.audio, SR, mixed.peak_scale)
    assert achieved is not None
    assert abs(achieved - target) <= 1.0
