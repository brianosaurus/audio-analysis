"""Parsing of the pre-registered `HYPOTHESES.md` (R-012, I-004, D-06).

`analyze` opens this file read-only and never edits it. The prose is for
humans; the fenced ``yaml`` block is the machine-readable pre-registration:
each entry names a target effect and a predicted sign, so the verdict rule is
mechanical and fixed before results exist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import yaml

_BLOCK = re.compile(r"```yaml\s*\n(.*?)```", re.S)

Sign = Literal["positive", "negative"]


class HypothesesParseError(ValueError):
    """`HYPOTHESES.md` is present but unparseable (B-015: warn, do not fail)."""


@dataclass(frozen=True)
class CellRef:
    axis: str
    level: str
    hours: float


@dataclass(frozen=True)
class SlopeSpec:
    kind: Literal["slope"]
    axis: str
    level: str
    test_set: str


@dataclass(frozen=True)
class DeltaSpec:
    kind: Literal["delta"]
    a: CellRef
    b: CellRef
    test_set: str


EffectSpec = SlopeSpec | DeltaSpec


@dataclass(frozen=True)
class Hypothesis:
    hyp_id: str
    axis: str
    effect: EffectSpec
    predicted_sign: Sign
    prose: str


def parse(text: str) -> list[Hypothesis]:
    """Parse every fenced ``yaml`` block into hypotheses, in document order."""
    blocks = _BLOCK.findall(text)
    if not blocks:
        raise HypothesesParseError(
            "no fenced ```yaml block found; the machine-readable pre-registration is "
            "required for the verdict table (R-012)"
        )
    entries: list[Any] = []
    for block in blocks:
        try:
            loaded = yaml.safe_load(block)
        except yaml.YAMLError as exc:
            raise HypothesesParseError(f"a ```yaml block is not valid YAML: {exc}") from exc
        if loaded is None:
            continue
        if not isinstance(loaded, list):
            raise HypothesesParseError(
                f"a ```yaml block must contain a list of hypotheses, got {type(loaded).__name__}"
            )
        entries.extend(loaded)
    if not entries:
        raise HypothesesParseError("the ```yaml block(s) declared no hypotheses")

    out: list[Hypothesis] = []
    seen: set[str] = set()
    for raw in entries:
        hyp = _one(raw)
        if hyp.hyp_id in seen:
            raise HypothesesParseError(f"duplicate hypothesis id {hyp.hyp_id!r}")
        seen.add(hyp.hyp_id)
        out.append(hyp)
    return out


def _one(raw: Any) -> Hypothesis:
    if not isinstance(raw, dict):
        raise HypothesesParseError(f"expected a mapping per hypothesis, got {type(raw).__name__}")
    for field in ("id", "axis", "effect", "predicted_sign"):
        if field not in raw:
            raise HypothesesParseError(
                f"hypothesis {raw.get('id', '<unnamed>')!r}: missing {field!r}"
            )
    sign = raw["predicted_sign"]
    if sign not in ("positive", "negative"):
        raise HypothesesParseError(
            f"hypothesis {raw['id']!r}: predicted_sign must be 'positive' or 'negative', "
            f"got {sign!r}"
        )
    return Hypothesis(
        hyp_id=str(raw["id"]),
        axis=str(raw["axis"]),
        effect=_effect(str(raw["id"]), raw["effect"]),
        predicted_sign=sign,
        prose=str(raw.get("prose", "")).strip(),
    )


def _effect(hyp_id: str, raw: Any) -> EffectSpec:
    if not isinstance(raw, dict) or "kind" not in raw:
        raise HypothesesParseError(f"hypothesis {hyp_id!r}: effect must be a mapping with a 'kind'")
    kind = raw["kind"]
    if kind == "slope":
        for field in ("axis", "level", "test_set"):
            if field not in raw:
                raise HypothesesParseError(f"hypothesis {hyp_id!r}: slope effect needs {field!r}")
        return SlopeSpec("slope", str(raw["axis"]), str(raw["level"]), str(raw["test_set"]))
    if kind == "delta":
        for field in ("a", "b", "test_set"):
            if field not in raw:
                raise HypothesesParseError(f"hypothesis {hyp_id!r}: delta effect needs {field!r}")
        return DeltaSpec(
            "delta", _ref(hyp_id, raw["a"]), _ref(hyp_id, raw["b"]), str(raw["test_set"])
        )
    raise HypothesesParseError(
        f"hypothesis {hyp_id!r}: unknown effect kind {kind!r} (expected 'slope' or 'delta')"
    )


def _ref(hyp_id: str, raw: Any) -> CellRef:
    if not isinstance(raw, dict):
        raise HypothesesParseError(f"hypothesis {hyp_id!r}: cell reference must be a mapping")
    for field in ("axis", "level", "hours"):
        if field not in raw:
            raise HypothesesParseError(f"hypothesis {hyp_id!r}: cell reference needs {field!r}")
    return CellRef(str(raw["axis"]), str(raw["level"]), float(raw["hours"]))
