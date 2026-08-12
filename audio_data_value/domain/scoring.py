"""Per-clip word and character error counts (D-16, I-024).

Aggregate WER cannot support a clip bootstrap, so evaluation stores per-clip
S/D/I/H counts and the aggregate row is *derived* from them. Everything here is
pure arithmetic over already-normalised strings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ClipScore:
    clip_id: str
    n_ref_words: int
    sub: int
    delete: int
    ins: int
    hit: int
    n_ref_chars: int
    csub: int
    cdel: int
    cins: int
    chit: int
    reference: str
    hypothesis: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["del"] = d.pop("delete")
        return d


CLIP_COLUMNS = (
    "clip_id",
    "n_ref_words",
    "sub",
    "del",
    "ins",
    "hit",
    "n_ref_chars",
    "csub",
    "cdel",
    "cins",
    "chit",
    "reference",
    "hypothesis",
)


def score_clip(clip_id: str, reference: str, hypothesis: str) -> ClipScore:
    """Word- and character-level edit counts for one clip.

    An empty hypothesis is legal and scores as all-deletions (D-20). Empty
    references are the caller's problem: they are excluded and counted before
    this function is reached.
    """
    import jiwer

    words = jiwer.process_words(reference, hypothesis)
    chars = jiwer.process_characters(reference, hypothesis)
    return ClipScore(
        clip_id=clip_id,
        n_ref_words=len(reference.split()),
        sub=int(words.substitutions),
        delete=int(words.deletions),
        ins=int(words.insertions),
        hit=int(words.hits),
        n_ref_chars=len(reference),
        csub=int(chars.substitutions),
        cdel=int(chars.deletions),
        cins=int(chars.insertions),
        chit=int(chars.hits),
        reference=reference,
        hypothesis=hypothesis,
    )


def aggregate_wer(sub: int, delete: int, ins: int, n_ref_words: int) -> float:
    if n_ref_words == 0:
        return 0.0
    return (sub + delete + ins) / n_ref_words


def aggregate_cer(csub: int, cdel: int, cins: int, n_ref_chars: int) -> float:
    if n_ref_chars == 0:
        return 0.0
    return (csub + cdel + cins) / n_ref_chars
