"""Audio decode/encode, resampling, and digest-verified reads.

Every read of a completed pool goes through :func:`read_pool_clip`, which
verifies the SHA-256 recorded by `prepare` before returning samples (I-022). A
mismatch is a data-integrity failure, never a quarantine: quarantining out of a
completed pool would mutate it and silently change every reference-only cell
pointing into it (D-21).
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from ..domain.hashing import sha256_blob
from ..errors import IntegrityError, RuntimeFailureError

TARGET_SR = 16_000


class DecodeError(RuntimeFailureError):
    """The file could not be decoded (quarantine candidate before completion, B-006)."""


@dataclass(frozen=True)
class Audio:
    samples: NDArray[np.float64]
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate if self.sample_rate else 0.0


def digest_file(path: Path) -> str:
    return sha256_blob(path.read_bytes())


def read_audio(path: Path) -> Audio:
    """Decode any container libsndfile understands; mono float64 at native rate."""
    try:
        data, sr = sf.read(str(path), dtype="float64", always_2d=True)
    except Exception as exc:  # soundfile raises a variety of RuntimeErrors
        raise DecodeError(f"{path}: could not decode ({exc})") from exc
    if data.size == 0:
        raise DecodeError(f"{path}: decoded to zero samples")
    mono = np.asarray(data.mean(axis=1), dtype=np.float64)
    return Audio(mono, int(sr))


def read_pool_clip(path: Path, expected_sha256: str, pool_id: str, clip_id: str) -> Audio:
    """Read a completed-pool clip, verifying its recorded digest first (I-022, B-019)."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise IntegrityError(
            f"pool {pool_id!r}: clip {clip_id!r} is recorded in the pool manifest but "
            f"{path} could not be read ({exc}). Rebuild the pool with:\n"
            f"  audio-data-value prepare --force"
        ) from exc
    actual = sha256_blob(raw)
    if actual != expected_sha256:
        raise IntegrityError(
            f"pool {pool_id!r}: clip {clip_id!r} at {path} has digest {actual} but the pool "
            f"manifest records {expected_sha256}. Completed pools are immutable (I-006); "
            f"this unit refuses to proceed and nothing was mutated. Rebuild with:\n"
            f"  audio-data-value prepare --force"
        )
    return read_audio(path)


def write_flac(path: Path, audio: Audio) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.samples, audio.sample_rate, format="FLAC", subtype="PCM_16")


def write_wav(path: Path, audio: Audio) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.samples, audio.sample_rate, format="WAV", subtype="PCM_16")


def resample(audio: Audio, target_sr: int) -> Audio:
    """Polyphase resampling; deterministic and dependency-light."""
    if audio.sample_rate == target_sr:
        return audio
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(audio.sample_rate, target_sr)
    up = target_sr // g
    down = audio.sample_rate // g
    out = np.asarray(resample_poly(audio.samples, up, down), dtype=np.float64)
    return Audio(out, target_sr)


def transcode_mp3(audio: Audio, bitrate_kbps: int) -> Audio:
    """Encode to MP3 at ``bitrate_kbps`` and decode back (the `mp3_32k` level).

    Round-tripping through a real encoder is the point: the loss it introduces
    is the perturbation under study. The encoder version is recorded in every
    marker and QC row because it changes the bytes (RSK-07).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        src = tmp / "in.wav"
        dst = tmp / "out.mp3"
        back = tmp / "out.wav"
        write_wav(src, audio)
        _run_ffmpeg(
            [
                "-i",
                str(src),
                "-vn",
                "-ar",
                str(audio.sample_rate),
                "-ac",
                "1",
                "-codec:a",
                "libmp3lame",
                "-b:a",
                f"{bitrate_kbps}k",
                str(dst),
            ]
        )
        _run_ffmpeg(["-i", str(dst), "-ar", str(audio.sample_rate), "-ac", "1", str(back)])
        decoded = read_audio(back)
    # LAME pads the stream; trim back to the original length so downstream
    # measurement compares like with like.
    samples = decoded.samples
    if len(samples) > len(audio.samples):
        samples = samples[: len(audio.samples)]
    elif len(samples) < len(audio.samples):
        samples = np.pad(samples, (0, len(audio.samples) - len(samples)))
    return Audio(np.asarray(samples, dtype=np.float64), decoded.sample_rate)


def downsample_roundtrip(audio: Audio, low_sr: int) -> Audio:
    """Downsample to ``low_sr`` and back (the `ds8k` level)."""
    return resample(resample(audio, low_sr), audio.sample_rate)


def _run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeFailureError(
            "ffmpeg is not on PATH; it is required for the mp3 acoustic level "
            "(install ffmpeg with libmp3lame support)"
        ) from exc
    if proc.returncode != 0:
        raise RuntimeFailureError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()[:500]}")
