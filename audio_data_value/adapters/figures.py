"""Figure rendering (R-005).

One dose-response figure per axis, written as PNG *and* SVG with the backing
data as Parquet, so every published image can be regenerated — and checked —
from the numbers rather than trusted as a picture (I-018, MC-08).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

DPI = 150
FIGSIZE = (7.0, 4.5)


def dose_response(
    frame: pd.DataFrame, axis_name: str, test_set: str, out_stem: Path, post_hoc: bool
) -> list[Path]:
    """Plot WER against hours (or against level, for a pointwise axis)."""
    subset = frame[(frame["axis"] == axis_name) & (frame["test_set"] == test_set)]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    written: list[Path] = []
    if subset.empty:
        ax.text(0.5, 0.5, "no completed runs", ha="center", va="center")
    else:
        pointwise = subset["hours"].nunique() < 2
        for level, group in subset.groupby("level"):
            group = group.sort_values("hours")
            if pointwise:
                x = list(range(len(group)))
                ax.set_xticks(x)
                ax.set_xticklabels(list(group["level"]))
            else:
                x = list(group["hours"])
            y = list(group["wer_pct"])
            lo = [max(0.0, v - lo) for v, lo in zip(y, group["ci_low_pct"], strict=True)]
            hi = [max(0.0, hi - v) for v, hi in zip(y, group["ci_high_pct"], strict=True)]
            ax.errorbar(x, y, yerr=[lo, hi], marker="o", capsize=3, label=str(level))
        if not pointwise:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("training hours (log scale)")
        else:
            ax.set_xlabel("level")
        ax.set_ylabel("word error rate (%)")
        ax.legend(title="level", fontsize="small")
        ax.grid(True, which="both", alpha=0.3)
    title = f"{axis_name} dose-response — {test_set}"
    if post_hoc:
        title = "POST-HOC: " + title
    ax.set_title(title)
    fig.tight_layout()
    for suffix in (".png", ".svg"):
        path = out_stem.with_suffix(suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=DPI)
        written.append(path)
    plt.close(fig)
    return written
