"""Validating coercions from loosely typed values to concrete scalars.

Parquet rows, `pandas` group keys, and JSON ledgers all arrive as `object` or as
wide unions, and the pipeline needs concrete `int`/`float`/`str` to build result
rows whose schema is asserted (I-024). These helpers narrow such a value or
raise, so a schema surprise fails loudly at the boundary instead of silently
becoming a `nan` in a published table.

Pure: no I/O, no module-level randomness.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def as_int(value: object) -> int:
    """Narrow ``value`` to `int`, rejecting anything not integral in value."""
    if isinstance(value, bool | int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        as_float_value = float(value)
        if not as_float_value.is_integer():
            raise TypeError(f"expected an integral value, got {value!r}")
        return int(as_float_value)
    if isinstance(value, str):
        return int(value)
    raise TypeError(f"expected an integral value, got {type(value).__name__}: {value!r}")


def as_float(value: object) -> float:
    """Narrow ``value`` to `float`."""
    if isinstance(value, bool | int | float | np.integer | np.floating):
        return float(value)
    if isinstance(value, str):
        return float(value)
    raise TypeError(f"expected a real value, got {type(value).__name__}: {value!r}")


def as_str(value: object) -> str:
    """Narrow ``value`` to `str`, rejecting `None` rather than stringifying it."""
    if isinstance(value, str):
        return value
    if value is None:
        raise TypeError("expected a string, got None")
    return str(value)


def as_str_map(value: object) -> dict[str, str]:
    """Narrow a mapping of scalars to a `dict[str, str]`."""
    if not isinstance(value, Mapping):
        raise TypeError(f"expected a mapping, got {type(value).__name__}: {value!r}")
    return {as_str(k): as_str(v) for k, v in value.items()}


def str_keyed_records(records: list[dict[Any, Any]]) -> list[dict[str, Any]]:
    """Re-key row dicts to `str`, which `DataFrame.to_dict("records")` does not promise."""
    return [{as_str(k): v for k, v in record.items()} for record in records]
