"""Exception hierarchy and the exit-code contract (D-07, I-016).

The whole package raises exactly two families of error, and `cli.main` is the
only place that turns them into process exit codes:

* :class:`PreconditionError` -> exit 2 (invalid manifest, missing input, drift,
  lock held, unsupported request, unavailable device, hypotheses mismatch)
* :class:`RuntimeFailureError`     -> exit 1 (download, decode, OOM, out-of-disk,
  data-integrity failure)

Anything else that escapes is logged with its unit id and mapped to exit 1.
"""

from __future__ import annotations

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_PRECONDITION = 2


class AudioDataValueError(Exception):
    """Base class for every error this package raises deliberately."""

    exit_code: int = EXIT_RUNTIME


class PreconditionError(AudioDataValueError):
    """A precondition of the requested work is not satisfied (exit 2)."""

    exit_code = EXIT_PRECONDITION


class RuntimeFailureError(AudioDataValueError):
    """Work started but could not complete (exit 1)."""

    exit_code = EXIT_RUNTIME


class ManifestError(PreconditionError):
    """`experiments.yaml` is invalid (B-007, B-021)."""


class DriftError(PreconditionError):
    """A unit's `_COMPLETE` marker disagrees with the current manifest (B-008)."""


class LockHeldError(PreconditionError):
    """Another process holds the lock for this unit (B-010)."""


class MissingInputError(PreconditionError):
    """A required upstream artifact does not exist (B-002, B-012)."""


class DeviceUnavailableError(PreconditionError):
    """The explicitly requested device is not available (B-013)."""


class HypothesesBindingError(PreconditionError):
    """Consumed rows carry a different `hypotheses_hash` than `HYPOTHESES.md` (B-018)."""


class ProtocolMismatchError(PreconditionError):
    """Rows to be combined carry differing eval/recipe hashes (B-023)."""


class CapacityError(PreconditionError):
    """The manifest asks for more hours than a split supplies (B-009)."""


class IntegrityError(RuntimeFailureError):
    """A pool clip's recorded digest does not match its bytes (B-019, I-022)."""


class DownloadError(RuntimeFailureError):
    """A split could not be downloaded or failed its published checksum."""


class OutOfMemoryFailureError(RuntimeFailureError):
    """CUDA OOM during training; there is deliberately no fallback (B-020)."""


class DataQualityError(RuntimeFailureError):
    """Too much of a unit had to be quarantined (`limits.max_quarantine_frac`)."""
