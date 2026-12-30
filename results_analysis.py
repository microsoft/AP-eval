"""Score run results and generate per-run and combined model reports.

For each run directory this writes:

* ``scores.csv``: one row per example, using its latest successful record
  (or latest failed record if no attempt succeeded).
* ``summary.csv``: accuracy and mean reasoning tokens per problem, datatype, and n.
* ``plots/``: one accuracy/reasoning-token figure per problem and datatype, plus
  accuracy split by expected answer for Boolean problems.

API failures (no response after retries) are excluded from accuracy and
counted separately. Responses that cannot be parsed are scored as incorrect.

Usage: python results_analysis.py [RUN_DIR ...] [--results-dir results] [--no-plots]
       python results_analysis.py --report [--results-dir results] [--no-plots]
With no RUN_DIR, every run under ``--results-dir`` is analyzed.
Use --report to combine existing run summaries and generate normalized model
comparisons instead of rescoring runs; it also prints a Markdown table of each
model's normalized accuracy averaged over all n. --no-plots skips figures in
either mode.
"""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter, PercentFormatter

from run_experiments import read_records
from utils import extract_answer, get_problem, is_boolean_problem, normalize_answer, normalize_output

logger = logging.getLogger("apeval.results_analysis")

# Keep figures readable when scaled down for slides.
_RUN_PLOT_STYLE = {
    "font.size": 20,
    "axes.titlesize": 24,
    "axes.labelsize": 22,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
}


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


@plt.rc_context(_RUN_PLOT_STYLE)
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


@plt.rc_context(_RUN_PLOT_STYLE)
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


# --- Combined reports --------------------------------------------------------

def combine_run_summaries(results_dir: str | Path = "results") -> pd.DataFrame:
    """Combine subdirectory summary.csv files and write summary_all.csv.

    The model label comes from the run directory relative to results_dir,
    joined with underscores for nested runs (e.g. gpt-6-sol/none).
    """
    results_dir = Path(results_dir)
    frames: list[pd.DataFrame] = []
    models: set[str] = set()
    columns: set[str] | None = None
    for path in sorted(results_dir.glob("*/**/summary.csv")):
        if not path.is_file():
            continue
        model = "_".join(path.parent.relative_to(results_dir).parts)
        if model in models:
            raise ValueError(f"Duplicate model label {model!r} from {path}")
        frame = pd.read_csv(path, float_precision="round_trip")
        if "model" in frame.columns:
            raise ValueError(f"{path} already has a model column")
        current_columns = set(frame.columns)
        if columns is not None and current_columns != columns:
            raise ValueError(f"{path} has different columns from the other run summaries")
        columns = current_columns
        frame.insert(0, "model", model)
        frames.append(frame)
        models.add(model)

    if not frames:
        raise FileNotFoundError(f"No summary.csv files found in subdirectories of {results_dir}")
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(results_dir / "summary_all.csv", index=False)
    return combined


def compute_normalized_accuracy(csv_path) -> pd.DataFrame:
    """Return CSV rows with an additional normalized_accuracy column.

    For K = possible_answer_count(n, data_type), use
    max(0, (accuracy - 1/K) / (1 - 1/K)). Binary K=2 reproduces
    max(0, 2 * accuracy - 1). Unbounded domains retain raw accuracy.
    Missing accuracies remain missing. Require model, problem, n, data_type, and accuracy columns.
    """
    df = pd.read_csv(csv_path)
    missing = {"model", "problem", "n", "data_type", "accuracy"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    if df[["model", "problem", "data_type"]].isna().any().any():
        raise ValueError("Model, problem, and data_type values must not be missing.")

    sizes = pd.to_numeric(df["n"], errors="raise")
    if (
        pd.api.types.is_bool_dtype(sizes)
        or not np.isfinite(sizes).all()
        or (sizes < 5).any()
        or (sizes % 1 != 0).any()
    ):
        raise ValueError("n must be an integer >= 5")

    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="raise")
    if ((df["accuracy"] < 0) | (df["accuracy"] > 1)).any():
        raise ValueError("Accuracy values must be between 0 and 1.")

    df["normalized_accuracy"] = df["accuracy"].astype(float)
    for (problem, n, data_type), group in df.assign(n=sizes).groupby(
        ["problem", "n", "data_type"], sort=False,
    ):
        count = get_problem(problem).possible_answer_count(int(n), data_type)
        if count == "unbounded":
            continue
        if count <= 1:
            raise ValueError(
                f"{problem} must have more than one possible answer to normalize."
            )
        chance = 1 / count
        df.loc[group.index, "normalized_accuracy"] = (
            (df.loc[group.index, "accuracy"] - chance) / (1 - chance)
        ).clip(lower=0)

    return df


def compute_normalized_average_accuracy_at_each_n(csv_path) -> pd.DataFrame:
    """Return model, n, and normalized_average_accuracy, sorted by model and N.

    Normalize each row before averaging, with equal weight per CSV row.
    Missing accuracies are excluded; groups with no measurements retain NaN.
    Input requirements match compute_normalized_accuracy.
    """
    df = compute_normalized_accuracy(csv_path)
    df["n"] = pd.to_numeric(df["n"], errors="raise")
    return (
        df.groupby(["model", "n"], as_index=False)["normalized_accuracy"]
        .mean()
        .rename(columns={"normalized_accuracy": "normalized_average_accuracy"})
    )


def _save_report_figure(figure: Figure, output_path) -> None:
    """Save a report figure as PNG at ``output_path`` and as a PDF alongside it, tightly cropped."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, format="png", bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")


def _descending(frame: pd.DataFrame, key: str, value: str, keys: list) -> list:
    """Order ``keys`` by the mean of ``value`` per ``key``, descending; unmeasured keys go last."""
    means = frame.groupby(key)[value].mean().reindex(keys)
    return means.sort_values(ascending=False, kind="stable", na_position="last").index.tolist()


def plot_normalized_average_accuracy_at_each_n(csv_path, output_path) -> pd.DataFrame:
    """Save all models' normalized accuracy curves as a PNG and PDF; return averages.

    Use a logarithmic N axis labeled at each measured N, and one line per
    measured model, with the legend ordered best to worst by mean normalized
    accuracy over all N. Missing points leave gaps; entirely
    unmeasured models are not plotted. Require an explicit output_path and at
    least one measured accuracy.
    """
    if output_path is None:
        raise ValueError("output_path must be provided for plotting.")
    averages = compute_normalized_average_accuracy_at_each_n(csv_path)
    if not averages["normalized_average_accuracy"].notna().any():
        raise ValueError("No measured accuracies are available to plot.")

    sizes = sorted(averages["n"].unique())
    models = _descending(averages, "model", "normalized_average_accuracy", sorted(averages["model"].unique()))
    with plt.rc_context(_RUN_PLOT_STYLE):
        figure = Figure(figsize=(15, 7), layout="constrained")
        axis = figure.subplots()
        for model in models:
            group = averages.loc[averages["model"] == model]
            if group["normalized_average_accuracy"].notna().any():
                axis.plot(
                    group["n"], group["normalized_average_accuracy"],
                    marker="o", linewidth=2, label=str(model),
                )
        axis.set_title("Average Normalized Accuracy by Input Size and Model")
        axis.set_xscale("log")
        axis.set_xticks(sizes, [f"{n:g}" for n in sizes])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel("Input size ($n$)")
        axis.set_ylabel("Average normalized accuracy")
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.grid(color="0.85", linewidth=0.8)
        axis.set_axisbelow(True)
        figure.legend(title="Model", loc="outside right center", frameon=False, fontsize=14)
        _save_report_figure(figure, output_path)
    return averages


def plot_normalized_accuracy_heatmaps_by_model(csv_path, output_path) -> pd.DataFrame:
    """Save problem-by-N heatmaps for all models as a PNG and PDF; return cell means.

    Normalize each CSV row before averaging across data types, with equal
    weight per measured row. Return model, problem, n, and
    normalized_average_accuracy, sorted by model, problem, and numeric N.
    All panels share problem rows, N columns, and a 0-1 color scale, and use
    the max-N heatmap's ordering: panels follow its model columns and rows
    follow its problem rows (problems unmeasured at the largest N go last).
    Missing cells are gray, including panels for entirely unmeasured models.
    Annotate measured cells with whole percentages and contrasting text.
    Require an explicit output_path and at least one measured accuracy.
    """
    return _plot_normalized_accuracy_heatmaps(csv_path, output_path, panel_by="model")


def plot_normalized_accuracy_heatmap_at_max_n(csv_path, output_path) -> pd.DataFrame:
    """Save a problem-by-model heatmap at the largest N; return its cell means.

    Normalize each CSV row before averaging across data types, with equal
    weight per measured row. Return model, problem, n, and
    normalized_average_accuracy, sorted by model, problem, and numeric N.
    Order models by mean normalized accuracy at the smallest N and problems
    by mean accuracy at the largest N, both descending. Annotate measured
    cells with whole percentages; missing cells are gray and unlabeled.
    Require an explicit output_path and at least one measured accuracy at the largest N.
    """
    return _plot_normalized_accuracy_heatmaps(csv_path, output_path, panel_by="n")


def _plot_normalized_accuracy_heatmaps(csv_path, output_path, *, panel_by: str) -> pd.DataFrame:
    if output_path is None:
        raise ValueError("output_path must be provided for plotting.")
    df = compute_normalized_accuracy(csv_path)
    df["n"] = pd.to_numeric(df["n"], errors="raise")
    averages = (
        df.groupby(["model", "problem", "n"], as_index=False)["normalized_accuracy"]
        .mean()
        .rename(columns={"normalized_accuracy": "normalized_average_accuracy"})
    )
    if not averages["normalized_average_accuracy"].notna().any():
        raise ValueError("No measured accuracies are available to plot.")

    # Both figures share one ordering: models by mean accuracy at the smallest N
    # and problems by mean accuracy at the largest N, both descending.
    models = _descending(
        df.loc[df["n"] == df["n"].min()], "model", "normalized_accuracy",
        sorted(averages["model"].unique()),
    )
    max_n = averages["n"].max()
    at_max_n = averages.loc[averages["n"] == max_n]
    problems = _descending(
        at_max_n, "problem", "normalized_average_accuracy", sorted(averages["problem"].unique()),
    )
    if panel_by == "model":
        column = "n"
        column_values = sorted(averages["n"].unique())
        groups = dict(list(averages.groupby("model", sort=False)))
        panels = [(model, groups[model]) for model in models]
    else:
        if not at_max_n["normalized_average_accuracy"].notna().any():
            raise ValueError("No measured accuracies are available to plot at the largest N.")
        averages = at_max_n.reset_index(drop=True)
        column = "model"
        column_values = models
        measured = set(averages["problem"])
        problems = [problem for problem in problems if problem in measured]
        panels = [(max_n, averages)]
    columns = min(3, len(panels))
    rows = (len(panels) + columns - 1) // columns
    panel_width = max(4, 0.85 * len(column_values) + 2)
    panel_height = max(3, 0.25 * len(problems) + 1)
    figure = Figure(
        figsize=(panel_width * columns, panel_height * rows),
        layout="constrained",
    )
    if panel_by == "model":
        figure.suptitle("Normalized Accuracy by Problem and Input Size")
    axes = figure.subplots(rows, columns, squeeze=False)
    cmap = colormaps["Blues"].with_extremes(bad="0.85")
    any_missing = False
    for axis, (panel, group) in zip(axes.flat, panels):
        table = group.pivot(
            index="problem", columns=column, values="normalized_average_accuracy",
        ).reindex(index=problems, columns=column_values)
        any_missing = any_missing or table.isna().to_numpy().any()
        axis.imshow(
            np.ma.masked_invalid(table.to_numpy(dtype=float)),
            cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest",
        )
        axis.set_title(
            str(panel) if panel_by == "model"
            else f"Normalized accuracy (%) by task at $n$ = {panel:g}"
        )
        axis.set_xlabel("N" if column == "n" else "Model")
        axis.set_ylabel("Problem")
        axis.set_xticks(
            np.arange(len(column_values)),
            [f"{value:g}" if column == "n" else str(value) for value in column_values],
            rotation=35, ha="right",
        )
        axis.set_yticks(np.arange(len(problems)), problems)
        axis.tick_params(length=0)
        for (i, j), value in np.ndenumerate(table.to_numpy(dtype=float)):
            if not np.isfinite(value):
                continue
            r, g, b, _ = cmap(value)
            color = "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white"
            axis.text(
                j, i, f"{100 * value:.0f}", ha="center", va="center",
                fontsize=9, color=color,
            )
    for axis in axes.flat[len(panels):]:
        axis.set_visible(False)
    figure.colorbar(
        axes.flat[0].images[0], ax=list(axes.flat[:len(panels)]),
        label="Average normalized accuracy" + (" (gray = missing)" if any_missing else ""),
        format=PercentFormatter(xmax=1, decimals=0), shrink=0.5,
    )
    _save_report_figure(figure, output_path)
    return averages


def normalized_accuracy_table(csv_path) -> str:
    """Return a Markdown table of each model's normalized accuracy averaged over all N, best first.

    Each model's score is the mean of its per-N averages, the same value that
    orders the by-N plot's legend. Models with no measured accuracy go last.
    """
    averages = compute_normalized_average_accuracy_at_each_n(csv_path)
    models = _descending(averages, "model", "normalized_average_accuracy", sorted(averages["model"].unique()))
    scores = averages.groupby("model")["normalized_average_accuracy"].mean()
    lines = ["| Rank | Model | Normalized accuracy |", "|---:|---|---:|"]
    for rank, model in enumerate(models, 1):
        score = scores[model]
        lines.append(f"| {rank} | {model} | {'n/a' if pd.isna(score) else f'{100 * score:.1f}%'} |")
    return "\n".join(lines)


def generate_report(
    results_dir: str | Path = "results", *, plots: bool = True,
) -> pd.DataFrame:
    """Combine existing run summaries and optionally save model comparison plots."""
    results_dir = Path(results_dir)
    combined = combine_run_summaries(results_dir)
    if plots:
        csv_path = results_dir / "summary_all.csv"
        plot_normalized_average_accuracy_at_each_n(csv_path, results_dir / "normalized_accuracy_by_n.png")
        plot_normalized_accuracy_heatmaps_by_model(csv_path, results_dir / "normalized_accuracy_heatmaps.png")
        plot_normalized_accuracy_heatmap_at_max_n(csv_path, results_dir / "normalized_accuracy_heatmap_at_max_n.png")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="*", type=Path)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--report", action="store_true",
        help="combine existing run summaries and generate model comparisons instead of scoring runs",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.report:
        if args.run_dirs:
            parser.error("--report uses --results-dir and does not accept run directories")
        generate_report(args.results_dir, plots=not args.no_plots)
        print(normalized_accuracy_table(args.results_dir / "summary_all.csv"))
    else:
        run_dirs = args.run_dirs or sorted(p.parent for p in args.results_dir.glob("*/run.json"))
        if not run_dirs:
            parser.error(f"no runs found under {args.results_dir}")
        for run_dir in run_dirs:
            analyze_run(run_dir, plots=not args.no_plots)
