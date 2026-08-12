"""`analyze`: tables, fits, figures, verdicts, and the published snapshot.

Covers R-005, R-012, B-004, B-015, B-018, B-022, B-023 and enforces I-018,
I-020, I-021, I-024, I-025, I-027.

Three properties shape this stage:

* It reads the **published results dataset** — per-clip Parquet plus aggregate
  rows — and nothing else about the experiment beyond `experiments.yaml` and
  `HYPOTHESES.md` (I-018), so the committed figures are reproducible from
  committed inputs (I-020).
* It is the **sole writer** of `results/results.parquet`, under a global lock;
  no evaluator ever compacts (I-027).
* It refuses to present post-hoc hypotheses as pre-registered: rows carrying a
  different `hypotheses_hash` than the current `HYPOTHESES.md` stop the run
  unless `--post-hoc` is passed, which stamps every artifact (I-025, B-018).
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..adapters import figures
from ..adapters import results as results_io
from ..domain import hypotheses as hyp_mod
from ..domain import stats
from ..domain.coerce import as_float, as_int, as_str, str_keyed_records
from ..domain.hashing import sha256_blob
from ..errors import HypothesesBindingError, ProtocolMismatchError
from ..runtime.atomic import write_json_atomic, write_text_atomic
from ..runtime.locks import unit_lock
from ..runtime.log import get
from ..runtime.provenance import utc_now
from .context import Context, remove_tree

log = get("analyze")

POST_HOC_STAMP = "POST-HOC: hypotheses changed after results"


@dataclass
class AnalyzeSummary:
    n_rows: int = 0
    n_keys: int = 0
    missing: list[str] = field(default_factory=list)
    unpaired: list[str] = field(default_factory=list)
    fits: int = 0
    verdicts: int = 0
    post_hoc: bool = False
    analysis_dir: Path | None = None
    published_dir: Path | None = None
    warnings: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = ["", f"consumed {self.n_rows} result rows over {self.n_keys} keys"]
        if self.post_hoc:
            lines.append(f"*** {POST_HOC_STAMP} ***")
        if self.missing:
            lines.append(f"missing runs ({len(self.missing)}), no interpolation performed:")
            lines.extend(f"  - {k}" for k in self.missing)
        for warning in self.warnings:
            lines.append(f"warning: {warning}")
        lines.append(f"power-law fits: {self.fits}   hypothesis verdicts: {self.verdicts}")
        if self.analysis_dir:
            lines.append(f"analysis:  {self.analysis_dir}")
        if self.published_dir:
            lines.append(f"published: {self.published_dir}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- inputs


def _expected_keys(ctx: Context) -> list[tuple[str, int, str]]:
    return [
        (r.cell_id, r.replicate, t)
        for r in ctx.man.runs()
        for t in ctx.man.m.eval_protocol.test_sets
    ]


def _check_protocol_uniformity(rows: pd.DataFrame) -> None:
    """B-023. Rows produced under different protocols may not be combined (I-021)."""
    for column in ("eval_protocol_hash", "recipe_hash"):
        distinct = sorted(set(rows[column].dropna().unique()))
        if len(distinct) > 1:
            detail = []
            for value in distinct:
                keys = rows.loc[rows[column] == value, ["cell_id", "replicate", "test_set"]]
                sample = ", ".join(
                    f"{a}/r{b}/{c}" for a, b, c in keys.head(3).itertuples(index=False)
                )
                detail.append(f"  {value}: {len(keys)} rows (e.g. {sample})")
            raise ProtocolMismatchError(
                f"results carry {len(distinct)} distinct {column} values and cannot be "
                "combined into one analysis (I-021):\n" + "\n".join(detail)
            )


def _check_hypotheses_binding(
    ctx: Context, rows: pd.DataFrame, post_hoc: bool
) -> tuple[str | None, bool]:
    """Return `(on-disk blob hash, post_hoc_active)`; raise on an unstamped mismatch."""
    path = ctx.man.hypotheses_path
    if not path.exists():
        return None, post_hoc
    blob = sha256_blob(path.read_bytes())
    recorded = sorted(set(rows["hypotheses_hash"].dropna().unique()))
    mismatched = [v for v in recorded if v != blob]
    if not mismatched:
        return blob, post_hoc
    first = rows.loc[rows["hypotheses_hash"] == mismatched[0]].iloc[0]
    if not post_hoc:
        raise HypothesesBindingError(
            f"{path.name} hashes to {blob} but consumed rows record "
            f"{mismatched[0]} (first disagreeing row: {first['cell_id']}/r{first['replicate']}/"
            f"{first['test_set']}). The pre-registration binding is broken (B-018, I-025).\n"
            "Re-run with --post-hoc to proceed; every artifact will be stamped "
            f"'{POST_HOC_STAMP}'."
        )
    return blob, True


# --------------------------------------------------------------------------- tables


def _dose_response(ctx: Context, rows: pd.DataFrame, data: stats.ClipDataset) -> pd.DataFrame:
    resamples = ctx.man.m.analysis.bootstrap_resamples
    ci = ctx.man.m.analysis.ci
    records: list[dict[str, Any]] = []
    grouped = rows.groupby(["axis", "level", "hours", "test_set"], dropna=False)
    for (axis, level, hours, test_set), group in grouped:
        keys = tuple(
            (as_str(r.cell_id), as_int(r.replicate), as_str(r.test_set))
            for r in group.itertuples(index=False)
            if (as_str(r.cell_id), as_int(r.replicate), as_str(r.test_set)) in data.errors
        )
        if not keys:
            continue
        effect = stats.PointEffect(keys, str(test_set))
        interval = stats.bootstrap_effect(
            data, effect, resamples, ci, [ctx.man.experiment_hash, "dose", axis, level, hours]
        )
        records.append(
            {
                "axis": axis,
                "level": level,
                "hours": as_float(hours),
                "test_set": test_set,
                "n_replicates": len(keys),
                "n_clips": data.n_clips(str(test_set)),
                "wer": data.wer(list(keys)),
                "cer": data.cer(list(keys)),
                "wer_pct": interval.estimate,
                "ci_low_pct": interval.ci_low,
                "ci_high_pct": interval.ci_high,
                "n_steps": float(group["n_steps"].mean()),
            }
        )
    return pd.DataFrame(records).sort_values(
        ["axis", "level", "hours", "test_set"], ignore_index=True
    )


def _fits(
    ctx: Context, dose: pd.DataFrame
) -> tuple[pd.DataFrame, dict[tuple[str, str], stats.PowerLaw]]:
    """Fit `WER = a H^b` only where the manifest declares `fit: powerlaw` (D-17, B-021)."""
    records: list[dict[str, Any]] = []
    fitted: dict[tuple[str, str], stats.PowerLaw] = {}
    for axis_name, axis in sorted(ctx.man.m.axes.items()):
        if axis.fit != "powerlaw":
            continue
        for level in axis.levels:
            for test_set in ctx.man.m.eval_protocol.test_sets:
                series = dose[
                    (dose["axis"] == axis_name)
                    & (dose["level"] == level.id)
                    & (dose["test_set"] == test_set)
                ].sort_values("hours")
                fit = stats.fit_powerlaw(list(series["hours"]), list(series["wer"]))
                if fit is None:
                    records.append(
                        {
                            "axis": axis_name,
                            "level": level.id,
                            "test_set": test_set,
                            "status": "insufficient_support",
                            "a": float("nan"),
                            "b": float("nan"),
                            "r_squared": float("nan"),
                            "hours_min": float("nan"),
                            "hours_max": float("nan"),
                            "n_points": int(series["hours"].nunique()),
                        }
                    )
                    continue
                fitted[(f"{axis_name}/{level.id}", test_set)] = fit
                records.append(
                    {
                        "axis": axis_name,
                        "level": level.id,
                        "test_set": test_set,
                        "status": "fitted",
                        "a": fit.a,
                        "b": fit.b,
                        "r_squared": fit.r_squared,
                        "hours_min": fit.hours_min,
                        "hours_max": fit.hours_max,
                        "n_points": fit.n_points,
                    }
                )
    return pd.DataFrame(records), fitted


def _equivalence(
    ctx: Context, dose: pd.DataFrame, fitted: dict[tuple[str, str], stats.PowerLaw]
) -> pd.DataFrame:
    """Clean-hour equivalence by inverting the reference curve (D-17, RSK-04)."""
    reference = f"{ctx.man.m.analysis.equivalence_axis}/{ctx.man.m.analysis.equivalence_level}"
    records: list[dict[str, Any]] = []
    for row in dose.itertuples(index=False):
        if row.axis == "baseline":
            continue  # excluded from every fit and equivalence by rule (D-25)
        if f"{row.axis}/{row.level}" == reference:
            continue
        fit = fitted.get((reference, as_str(row.test_set)))
        if fit is None:
            records.append(
                {
                    "axis": row.axis,
                    "level": row.level,
                    "hours": row.hours,
                    "test_set": row.test_set,
                    "wer": row.wer,
                    "equivalent_clean_hours": float("nan"),
                    "status": "no_reference_curve",
                    "bound": None,
                }
            )
            continue
        eq = stats.clean_hour_equivalence(fit, f"{row.axis}/{row.level}", as_float(row.wer))
        records.append(
            {
                "axis": row.axis,
                "level": row.level,
                "hours": row.hours,
                "test_set": row.test_set,
                "wer": row.wer,
                "equivalent_clean_hours": eq.equivalent_hours,
                "status": "out_of_support" if eq.out_of_support else "ok",
                "bound": eq.bound,
            }
        )
    return pd.DataFrame(records)


def _keys_for(
    rows: pd.DataFrame,
    axis: str,
    level: str,
    hours: float | None,
    test_set: str,
    data: stats.ClipDataset,
) -> tuple[stats.ResultKey, ...]:
    subset = rows[
        (rows["axis"] == axis) & (rows["level"] == level) & (rows["test_set"] == test_set)
    ]
    if hours is not None:
        subset = subset[abs(subset["hours"] - hours) < 1e-9]
    return tuple(
        key
        for key in (
            (as_str(r.cell_id), as_int(r.replicate), as_str(r.test_set))
            for r in subset.itertuples(index=False)
        )
        if key in data.errors
    )


def _verdicts(
    ctx: Context,
    rows: pd.DataFrame,
    data: stats.ClipDataset,
    hypotheses: list[hyp_mod.Hypothesis],
    post_hoc: bool,
) -> pd.DataFrame:
    resamples = ctx.man.m.analysis.bootstrap_resamples
    ci = ctx.man.m.analysis.ci
    threshold = ctx.man.m.analysis.negligible_wer_points
    records: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        effect: stats.Effect
        if isinstance(hypothesis.effect, hyp_mod.SlopeSpec):
            spec = hypothesis.effect
            subset = rows[
                (rows["axis"] == spec.axis)
                & (rows["level"] == spec.level)
                & (rows["test_set"] == spec.test_set)
            ]
            points = tuple(
                stats.SeriesPoint(
                    float(hours),
                    _keys_for(rows, spec.axis, spec.level, float(hours), spec.test_set, data),
                )
                for hours in sorted(subset["hours"].unique())
            )
            effect = stats.SlopeEffect(points, spec.test_set)
        else:
            spec_d = hypothesis.effect
            effect = stats.DeltaEffect(
                _keys_for(
                    rows, spec_d.a.axis, spec_d.a.level, spec_d.a.hours, spec_d.test_set, data
                ),
                _keys_for(
                    rows, spec_d.b.axis, spec_d.b.level, spec_d.b.hours, spec_d.test_set, data
                ),
                spec_d.test_set,
            )
        available = effect.available
        interval = (
            stats.bootstrap_effect(
                data, effect, resamples, ci, [ctx.man.experiment_hash, "hyp", hypothesis.hyp_id]
            )
            if available
            else stats.Interval(float("nan"), float("nan"), float("nan"), 0)
        )
        wer_points = effect.wer_points(data) if available else float("nan")
        verdict = stats.decide(
            hypothesis.hyp_id, interval, hypothesis.predicted_sign, wer_points, threshold, available
        )
        records.append(
            {
                "hyp_id": verdict.hyp_id,
                "axis": hypothesis.axis,
                "effect_kind": hypothesis.effect.kind,
                "predicted_sign": hypothesis.predicted_sign,
                "estimate": verdict.estimate,
                "ci_low": verdict.ci_low,
                "ci_high": verdict.ci_high,
                "verdict": verdict.verdict,
                "negligible": verdict.negligible,
                "reason": verdict.reason,
                "post_hoc": post_hoc,
                "prose": hypothesis.prose,
            }
        )
    return pd.DataFrame(records)


# --------------------------------------------------------------------------- outputs


def _md_table(frame: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    """Render a small table as GitHub-flavoured markdown without a new dependency."""
    if frame.empty:
        return "_(empty)_"
    columns = list(frame.columns)

    def cell(value: Any) -> str:
        if isinstance(value, float):
            return "" if pd.isna(value) else float_fmt.format(value)
        return "" if value is None else str(value)

    rows = [[cell(v) for v in record] for record in frame.itertuples(index=False)]
    widths = [
        max(len(str(col)), *(len(r[i]) for r in rows)) if rows else len(str(col))
        for i, col in enumerate(columns)
    ]
    header = "| " + " | ".join(str(c).ljust(w) for c, w in zip(columns, widths, strict=True)) + " |"
    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = [
        "| " + " | ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)) + " |"
        for row in rows
    ]
    return "\n".join([header, rule, *body])


def _write_table(frame: pd.DataFrame, stem: Path, also_csv: bool = True) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(stem.with_suffix(".parquet"), index=False, compression="zstd")
    if also_csv:
        frame.to_csv(stem.with_suffix(".csv"), index=False)


def _publish(
    ctx: Context, staging: Path, row_files: list[Path], clip_files: list[Path], post_hoc: bool
) -> None:
    """D-24. Copy the exact inputs alongside the manifest, hypotheses, and provenance."""
    for name, sources in (("rows", row_files), ("clips", clip_files)):
        target = staging / name
        target.mkdir(parents=True, exist_ok=True)
        for source in sources:
            shutil.copy2(source, target / source.name)
    shutil.copy2(ctx.man.path, staging / ctx.man.path.name)
    if ctx.man.hypotheses_path.exists():
        shutil.copy2(ctx.man.hypotheses_path, staging / ctx.man.hypotheses_path.name)
    write_json_atomic(
        staging / "provenance.json",
        {
            "git_sha": ctx.prov.git_sha,
            "package_versions": ctx.prov.package_versions,
            "platform": ctx.prov.platform,
            "encoder_versions": ctx.prov.encoder_versions,
            "experiment_hash": ctx.man.experiment_hash,
            "analysis_hash": ctx.man.analysis_hash,
            "eval_protocol_hash": ctx.man.eval_protocol_hash,
            "recipe_hash": ctx.man.recipe_hash,
            "generated_at": utc_now(),
            "post_hoc": post_hoc,
        },
    )
    digests = []
    for path in sorted(staging.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.sha256":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            digests.append(f"{digest}  {path.relative_to(staging)}")
    write_text_atomic(staging / "MANIFEST.sha256", "\n".join(digests) + "\n")


def _summary_md(
    ctx: Context,
    summary: AnalyzeSummary,
    dose: pd.DataFrame,
    fits: pd.DataFrame,
    verdicts: pd.DataFrame,
    post_hoc: bool,
) -> str:
    lines: list[str] = []
    if post_hoc:
        lines += [f"> **{POST_HOC_STAMP}**", ""]
    lines += [
        "# Analysis summary",
        "",
        f"- experiment: `{ctx.man.m.experiment_id}`",
        f"- experiment_hash: `{ctx.man.experiment_hash}`",
        f"- eval_protocol_hash: `{ctx.man.eval_protocol_hash}`",
        f"- recipe_hash: `{ctx.man.recipe_hash}`",
        f"- hypotheses_hash: `{ctx.man.hypotheses_hash}`",
        f"- git: `{ctx.prov.git_sha}`",
        f"- generated: {utc_now()}",
        "",
        "## Coverage",
        "",
        f"- result rows consumed: {summary.n_rows}",
        f"- missing runs: {len(summary.missing)}",
    ]
    if summary.missing:
        lines += [
            "",
            "Missing `(cell_id, replicate, test_set)` keys — no interpolation was "
            "performed (B-004):",
            "",
        ]
        lines += [f"- `{k}`" for k in summary.missing]
    if summary.unpaired:
        lines += [
            "",
            "Keys whose clip file and row file were not both present; these are "
            "excluded and their effects marked `clip_bootstrap_unavailable`:",
            "",
        ]
        lines += [f"- `{k}`" for k in summary.unpaired]

    lines += [
        "",
        "## Caveats",
        "",
        "- **Fixed epochs confound data with compute (RSK-03).** Every run trains for the "
        "same number of *epochs*, so a larger pool also means more optimiser steps. The "
        "fitted exponent is a data+compute effect, not a pure data effect. `n_steps` is "
        "recorded per row and reproduced in the dose-response table.",
        "- **Power-law fits are restricted** to series with at least three distinct hour "
        "levels (D-17). Other axes report pointwise contrasts and clean-hour equivalence "
        "by inversion, marked `out_of_support` outside the fitted range.",
        "- **Pre-registration is bound, not proven (RSK-16).** The mechanism guarantees "
        "that the analysis is tied to one `HYPOTHESES.md` blob hash and that any later "
        "change is loudly visible. It cannot establish that the predictions were authored "
        "before the results existed.",
    ]
    if not dose.empty:
        lines += ["", "## Dose-response (WER %, with bootstrap CI over clips)", "", _md_table(dose)]
    if not fits.empty:
        lines += ["", "## Power-law fits", "", _md_table(fits)]
    if not verdicts.empty:
        lines += ["", "## Hypothesis verdicts", "", _md_table(verdicts.drop(columns=["prose"]))]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- entry


def run(ctx: Context, post_hoc: bool = False) -> AnalyzeSummary:
    from ..runtime.offline import enforce_offline

    enforce_offline()
    ctx.ws.results.mkdir(parents=True, exist_ok=True)
    summary = AnalyzeSummary()

    with unit_lock(ctx.ws.results_lock, "results"):
        row_files = results_io.list_row_files(ctx.ws)
        rows = results_io.read_rows(row_files)
        if rows.empty:
            summary.warnings.append(
                "no result rows found; run `eval` first. No analysis outputs were written."
            )
            summary.missing = [f"{c}/r{r}/{t}" for c, r, t in _expected_keys(ctx)]
            return summary

        _check_protocol_uniformity(rows)
        _, post_hoc = _check_hypotheses_binding(ctx, rows, post_hoc)
        summary.post_hoc = post_hoc

        present = {
            (as_str(r.cell_id), as_int(r.replicate), as_str(r.test_set)) for r in rows.itertuples()
        }
        summary.missing = [
            f"{c}/r{r}/{t}" for c, r, t in _expected_keys(ctx) if (c, r, t) not in present
        ]

        clip_files = []
        paired: set[tuple[str, int, str]] = set()
        for cell_id, replicate, test_set in sorted(present):
            path = ctx.ws.clip_file(cell_id, replicate, test_set)
            if path.exists():
                clip_files.append(path)
                paired.add((cell_id, replicate, test_set))
            else:
                summary.unpaired.append(f"{cell_id}/r{replicate}/{test_set}")
        if summary.unpaired:
            summary.warnings.append(
                f"{len(summary.unpaired)} result rows have no paired clip file; they are "
                "excluded and their effects are marked clip_bootstrap_unavailable"
            )
        rows = rows[
            [
                (as_str(r.cell_id), as_int(r.replicate), as_str(r.test_set)) in paired
                for r in rows.itertuples()
            ]
        ].reset_index(drop=True)
        summary.n_rows = len(rows)
        summary.n_keys = len(paired)

        clip_frame = results_io.read_clips(clip_files)
        data = stats.ClipDataset(str_keyed_records(clip_frame.to_dict("records")))

        dose = _dose_response(ctx, rows, data)
        fits, fitted = _fits(ctx, dose)
        summary.fits = int((fits["status"] == "fitted").sum()) if not fits.empty else 0
        equivalence = _equivalence(ctx, dose, fitted)

        verdicts = pd.DataFrame()
        path = ctx.man.hypotheses_path
        if not path.exists():
            summary.warnings.append(f"{path.name} is absent; hypothesis_verdicts.* omitted (B-015)")
        else:
            try:
                parsed = hyp_mod.parse(path.read_text(encoding="utf-8"))
            except hyp_mod.HypothesesParseError as exc:
                summary.warnings.append(
                    f"{path.name} could not be parsed ({exc}); hypothesis_verdicts.* "
                    "omitted (B-015)"
                )
            else:
                verdicts = _verdicts(ctx, rows, data, parsed, post_hoc)
                summary.verdicts = len(verdicts)

        # Regenerate both trees wholesale into staging, then swap (I-018, I-020).
        staging_analysis = ctx.ws.results / ".analysis.staging"
        staging_published = ctx.ws.results / ".published.staging"
        remove_tree(staging_analysis)
        remove_tree(staging_published)
        staging_analysis.mkdir(parents=True)
        staging_published.mkdir(parents=True)
        try:
            _write_table(dose, staging_analysis / "dose_response")
            _write_table(fits, staging_analysis / "powerlaw_fits")
            _write_table(equivalence, staging_analysis / "clean_hour_equivalence")
            if not verdicts.empty:
                _write_table(verdicts, staging_analysis / "hypothesis_verdicts")
                write_text_atomic(
                    staging_analysis / "hypothesis_verdicts.md",
                    (f"> **{POST_HOC_STAMP}**\n\n" if post_hoc else "")
                    + _md_table(verdicts.drop(columns=["prose"]))
                    + "\n",
                )
            for axis_name in sorted(ctx.man.m.axes):
                for test_set in ctx.man.m.eval_protocol.test_sets:
                    figures.dose_response(
                        dose,
                        axis_name,
                        test_set,
                        staging_analysis / f"dose_response_{axis_name}__{test_set}",
                        post_hoc,
                    )
            write_text_atomic(
                staging_analysis / "summary.md",
                _summary_md(ctx, summary, dose, fits, verdicts, post_hoc),
            )
            _publish(ctx, staging_published, row_files, clip_files, post_hoc)

            remove_tree(ctx.ws.analysis)
            remove_tree(ctx.ws.published)
            staging_analysis.replace(ctx.ws.analysis)
            staging_published.replace(ctx.ws.published)
        except BaseException:
            remove_tree(staging_analysis)
            remove_tree(staging_published)
            raise

        results_io.compact(ctx.ws, row_files)  # sole writer, under the global lock (I-027)

    summary.analysis_dir = ctx.ws.analysis
    summary.published_dir = ctx.ws.published
    return summary
