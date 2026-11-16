"""Score run results and plot accuracy against input size.

For each run directory this writes:

* ``scores.csv``: one row per example, using its latest successful record
  (or latest failed record if no attempt succeeded).
* ``summary.csv``: accuracy and mean reasoning tokens per problem, datatype, and n.
* ``plots/``: one accuracy/reasoning-token figure per problem and datatype, plus
  accuracy split by expected answer for Boolean problems.

API failures (no response after retries) are excluded from accuracy and
counted separately. Responses that cannot be parsed are scored as incorrect.

Usage: python results_analysis.py [RUN_DIR ...] [--results-dir results] [--no-plots]
With no RUN_DIR, every run under ``--results-dir`` is analyzed.
"""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter  # noqa: E402

from run_experiments import read_records  # noqa: E402
from utils import extract_answer, is_boolean_problem, normalize_answer, normalize_output  # noqa: E402

logger = logging.getLogger("apeval.results_analysis")

# Keep figures readable when scaled down for slides.
plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 24,
    "axes.labelsize": 22,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
})


# --- Scoring -----------------------------------------------------------------

def is_correct(problem_name: str, data_type: str, answer: Any, expected: Any) -> bool:
    if answer is None:
        return False
    return (
        normalize_answer(problem_name, str(answer).strip(), data_type)
        == normalize_answer(problem_name, expected, data_type)
    )


def reasoning_tokens(usage: Any) -> float:
    if not isinstance(usage, dict):
        return np.nan
    details = usage.get("completion_tokens_details") or {}
    value = details.get("reasoning_tokens")
    return np.nan if value is None else value


def latest_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep each example's latest success, else its latest failure (file order)."""
    chosen: Dict[str, Dict[str, Any]] = {}
    for record in records:
        current = chosen.get(record["id"])
        if current is None or record.get("error") is None or current.get("error") is not None:
            chosen[record["id"]] = record
    return list(chosen.values())


def score_run(run_dir: Path) -> pd.DataFrame:
    """Return one scored row per example in a run directory."""
    rows = []
    for path in sorted(run_dir.glob("*.jsonl")):
        for record in latest_records(read_records(path)):
            problem = record["problem"]
            failed = record.get("error") is not None
            answer = None if failed else extract_answer(problem, record)
            rows.append({
                "id": record["id"],
                "problem": problem,
                "data_type": record["data_type"],
                "n": record["n"],
                "trial": record["trial"],
                "expected_output": record["expected_output"],
                "answer": answer,
                "api_error": failed,
                "is_correct": None if failed else is_correct(problem, record["data_type"], answer, record["expected_output"]),
                "reasoning_tokens": reasoning_tokens(record.get("usage")),
            })
    columns = ["id", "problem", "data_type", "n", "trial", "expected_output", "answer", "api_error", "is_correct", "reasoning_tokens"]
    return pd.DataFrame(rows, columns=columns)


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scored examples by problem, datatype, and n."""
    keys = ["problem", "data_type", "n"]
    summary = scores.assign(correct=scores["is_correct"].astype(float)).groupby(keys, as_index=False).agg(
        examples=("id", "size"),
        api_errors=("api_error", "sum"),
        scored=("correct", "count"),
        accuracy=("correct", "mean"),
        mean_reasoning_tokens=("reasoning_tokens", "mean"),
    )
    summary["accuracy_sem"] = np.sqrt(summary["accuracy"] * (1 - summary["accuracy"]) / summary["scored"])
    return summary.sort_values(keys)[
        keys + ["examples", "api_errors", "scored", "accuracy", "accuracy_sem", "mean_reasoning_tokens"]
    ]


# --- Plots -------------------------------------------------------------------

def _compute_accuracy(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    grouped = df.groupby(["n"] + group_cols, as_index=False).agg(
        accuracy=("is_correct", "mean"),
        total_trials=("is_correct", "count"),
    )
    grouped["sem"] = np.sqrt(grouped["accuracy"] * (1 - grouped["accuracy"]) / grouped["total_trials"])
    return grouped.sort_values("n")


def _style_accuracy_axis(ax: Axes, subtitle: str) -> None:
    ax.set_title(subtitle, fontsize=14, pad=28)
    ax.set_ylabel("Accuracy", fontsize=18)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_ylim(0, 1.05)


def _save_plot(fig: Figure, path: Path) -> None:
    for axis in fig.axes:
        axis.tick_params(axis="both", which="both", labelsize=18)
        axis.grid(visible=True, which="major", axis="both", color="0.85", linewidth=0.8)
        axis.set_axisbelow(True)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)


def _plot_accuracy_with_tokens(df: pd.DataFrame, problem: str, subtitle: str, path: Path) -> None:
    """Accuracy and mean reasoning tokens (missing counts excluded), with 1-SE bars."""
    accuracy = _compute_accuracy(df, [])
    tokens = df.groupby("n", as_index=False).agg(
        mean_tokens=("reasoning_tokens", "mean"),
        sem_tokens=("reasoning_tokens", "sem"),
    ).sort_values("n")

    fig, (ax, ax_tokens) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]}, layout="constrained",
    )
    ax.errorbar(accuracy["n"], accuracy["accuracy"], yerr=accuracy["sem"],
                marker="o", capsize=3, linewidth=2, markersize=6)
    ax_tokens.errorbar(tokens["n"], tokens["mean_tokens"], yerr=tokens["sem_tokens"].to_numpy(dtype=float),
                       marker="o", capsize=3, linewidth=2, markersize=6)
    fig.suptitle(problem, fontsize=24, fontweight="bold")
    _style_accuracy_axis(ax, subtitle)
    ax_tokens.set_xlabel("Input size ($n$)", fontsize=18)
    ax_tokens.set_ylabel("Mean reasoning\ntokens", fontsize=18)
    ax_tokens.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax_tokens.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _: f"{value / 1000:g}k" if abs(value) >= 1000 else f"{value:g}"
    ))
    ax_tokens.set_ylim(bottom=0)
    if not tokens["mean_tokens"].gt(0).any():
        ax_tokens.set_ylim(0, 1)
    fig.align_ylabels([ax, ax_tokens])
    _save_plot(fig, path)


def _plot_accuracy_by_expected_output(df: pd.DataFrame, problem: str, subtitle: str, path: Path) -> None:
    accuracy = _compute_accuracy(df.assign(expected=df["expected_output"].map(normalize_output)), ["expected"])
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for value, label, color, marker in (
        ("1", "Ground truth: True", "green", "^"),
        ("0", "Ground truth: False", "red", "v"),
    ):
        subset = accuracy[accuracy["expected"] == value]
        if subset.empty:
            continue
        ax.errorbar(subset["n"], subset["accuracy"], yerr=subset["sem"], marker=marker, label=label,
                    color=color, capsize=3, linewidth=2, markersize=6)
    fig.suptitle(problem, fontsize=24, fontweight="bold")
    _style_accuracy_axis(ax, subtitle)
    ax.set_xlabel("Input size ($n$)", fontsize=18)
    ax.legend(loc="best", frameon=False, fontsize=14)
    _save_plot(fig, path)


def plot_run(scores: pd.DataFrame, run_name: str, plot_dir: Path) -> None:
    """Save figures for every problem and datatype in a run."""
    scored = scores[~scores["api_error"]].assign(is_correct=lambda df: df["is_correct"].astype(float))
    for (problem, data_type), group in scored.groupby(["problem", "data_type"]):
        subtitle = f"{run_name} - {data_type}"
        _plot_accuracy_with_tokens(group, problem, subtitle, plot_dir / f"{problem}_{data_type}.png")
        if is_boolean_problem(problem):
            _plot_accuracy_by_expected_output(
                group, problem, subtitle, plot_dir / f"{problem}_{data_type}_by_expected_output.png",
            )


def analyze_run(run_dir: Path, plots: bool = True) -> pd.DataFrame:
    """Score a run, write its CSVs (and plots), and return the summary."""
    scores = score_run(run_dir)
    if scores.empty:
        logger.warning("%s: no results", run_dir)
        return pd.DataFrame()
    scores.to_csv(run_dir / "scores.csv", index=False)
    summary = summarize(scores)
    summary.to_csv(run_dir / "summary.csv", index=False)
    if plots:
        plot_run(scores, run_dir.name, run_dir / "plots")
    logger.info("%s: %d examples, %d API errors", run_dir.name, len(scores), int(scores["api_error"].sum()))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="*", type=Path)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_dirs = args.run_dirs or sorted(p.parent for p in args.results_dir.glob("*/run.json"))
    if not run_dirs:
        parser.error(f"no runs found under {args.results_dir}")
    for run_dir in run_dirs:
        analyze_run(run_dir, plots=not args.no_plots)
