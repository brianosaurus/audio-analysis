"""Reading LibriSpeech-layout corpora and the on-disk dataset formats.

Three record shapes exist on disk, all JSONL sorted by `clip_id` so that
`prepare` and `perturb` outputs are bit-reproducible (I-003):

* a **split index** (`data/index/<split>/manifest.jsonl`) — every clip a split
  contains, with duration and transcript;
* a **pool / test-set manifest** — the clips a unit selected, each with the
  SHA-256 that readers verify (D-21, I-022);
* an **instance manifest** — for reference-only instances, digest-bearing
  references into the immutable pool; for acoustic instances, the audio the
  instance materialised (D-13).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..domain.pools import ClipRef
from ..errors import MissingInputError
from ..runtime.atomic import read_jsonl, write_jsonl_atomic


@dataclass(frozen=True)
class SplitClip:
    """One clip as the raw corpus presents it."""

    clip_id: str
    speaker_id: str
    chapter_id: str
    rel_path: str
    duration_s: float
    transcript: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    def as_ref(self) -> ClipRef:
        return ClipRef(self.clip_id, self.speaker_id, self.chapter_id, self.duration_s)


@dataclass(frozen=True)
class UnitClip:
    """One clip inside a pool, test set, stress set, or instance."""

    clip_id: str
    speaker_id: str
    chapter_id: str
    audio_path: str
    audio_sha256: str
    duration_s: float
    transcript: str
    source_pool: str | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> UnitClip:
        return cls(
            clip_id=str(raw["clip_id"]),
            speaker_id=str(raw["speaker_id"]),
            chapter_id=str(raw["chapter_id"]),
            audio_path=str(raw["audio_path"]),
            audio_sha256=str(raw["audio_sha256"]),
            duration_s=float(raw["duration_s"]),
            transcript=str(raw["transcript"]),
            source_pool=raw.get("source_pool"),
        )


def scan_librispeech(root: Path) -> list[SplitClip]:
    """Index a LibriSpeech-layout tree: `<speaker>/<chapter>/<utt>.flac` + `.trans.txt`."""
    import soundfile as sf

    if not root.exists():
        raise MissingInputError(f"split directory {root} does not exist; run `prepare` first")
    out: list[SplitClip] = []
    for trans_file in sorted(root.rglob("*.trans.txt")):
        chapter_dir = trans_file.parent
        transcripts: dict[str, str] = {}
        for line in trans_file.read_text(encoding="utf-8").splitlines():
            utt, _, text = line.partition(" ")
            if utt:
                transcripts[utt] = text.strip()
        for utt, text in sorted(transcripts.items()):
            audio = chapter_dir / f"{utt}.flac"
            if not audio.exists():
                continue
            try:
                duration_s = sf.info(str(audio)).duration
            except Exception:  # soundfile raises a variety of errors
                # An unreadable header must stay *visible*: the clip enters the
                # index with no duration, so whichever unit selects it quarantines
                # it with a reason row rather than the split silently losing it
                # (B-006). Zero duration also keeps it out of any hours budget.
                duration_s = 0.0
            speaker, chapter = utt.split("-")[0], utt.split("-")[1]
            out.append(
                SplitClip(
                    clip_id=utt,
                    speaker_id=speaker,
                    chapter_id=chapter,
                    rel_path=str(audio.relative_to(root)),
                    duration_s=duration_s,
                    transcript=text,
                )
            )
    if not out:
        raise MissingInputError(
            f"{root} contains no LibriSpeech-layout utterances (*.trans.txt + *.flac)"
        )
    out.sort(key=lambda c: c.clip_id)
    return out


def write_split_index(path: Path, clips: Sequence[SplitClip]) -> None:
    write_jsonl_atomic(path, [c.to_json() for c in sorted(clips, key=lambda c: c.clip_id)])


def read_split_index(path: Path) -> list[SplitClip]:
    return [SplitClip(**row) for row in read_jsonl(path)]  # type: ignore[arg-type]


def write_unit_manifest(path: Path, clips: Sequence[UnitClip]) -> None:
    write_jsonl_atomic(path, [c.to_json() for c in sorted(clips, key=lambda c: c.clip_id)])


def read_unit_manifest(path: Path) -> list[UnitClip]:
    if not path.exists():
        raise MissingInputError(f"dataset manifest {path} does not exist")
    return [UnitClip.from_json(row) for row in read_jsonl(path)]


def write_transcripts(path: Path, pairs: Sequence[tuple[str, str]]) -> None:
    write_jsonl_atomic(
        path, [{"clip_id": c, "transcript": t} for c, t in sorted(pairs, key=lambda p: p[0])]
    )


def read_transcripts(path: Path) -> dict[str, str]:
    return {str(r["clip_id"]): str(r["transcript"]) for r in read_jsonl(path)}


def iter_unit(path: Path) -> Iterator[UnitClip]:
    yield from read_unit_manifest(path)
