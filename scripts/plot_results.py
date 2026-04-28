"""Generate paper-style figures from CSV/JSON experiment metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# Windows Anaconda builds can load duplicate Intel OpenMP runtimes when tests
# import PyTorch before matplotlib. Plotting is CPU-only and process-local here.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover - exercised only when dependency missing
    raise ImportError("matplotlib is required for scripts/plot_results.py") from exc

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

METHOD_KEYS = ("method", "baseline", "variant")
STRING_KEYS = {
    "method",
    "baseline",
    "variant",
    "map_type",
    "comm_radius_label",
    "obstacle_density",
    "target_density",
    "setting_id",
    "description",
    "checkpoint",
}

METRIC_ALIASES = {
    "episode_return": ("episode_return", "total_reward", "reward", "mean_episode_return"),
    "coverage_ratio": ("coverage_ratio", "mean_coverage_ratio"),
    "weighted_aoi": ("weighted_aoi", "mean_weighted_aoi"),
    "target_detection_rate": ("target_detection_rate", "mean_target_detection_rate"),
    "safety_violations": (
        "safety_violations",
        "mean_safety_violations",
    ),
}

TRAINING_METRICS = (
    ("episode_return", "Return"),
    ("coverage_ratio", "Coverage Ratio"),
    ("weighted_aoi", "Weighted AoI"),
    ("target_detection_rate", "Target Detection Rate"),
    ("safety_violations", "Safety Violations"),
)

COMPARISON_METRICS = (
    ("coverage_ratio", "Coverage Ratio"),
    ("target_detection_rate", "Target Detection Rate"),
    ("weighted_aoi", "Weighted AoI"),
    ("collision_count", "Collision Count"),
    ("connectivity_ratio", "Connectivity Ratio"),
)

ROBUSTNESS_METRIC = "coverage_ratio"
GENERALIZATION_METRIC = "coverage_ratio"


def collect_result_rows(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Read CSV/JSON result files and return normalized metric rows."""
    rows: list[dict[str, Any]] = []
    for path in _expand_input_paths(paths):
        if path.suffix.lower() == ".csv":
            rows.extend(_read_csv_rows(path))
        elif path.suffix.lower() == ".json":
            rows.append(normalize_row(_read_json_row(path), source_name=path.stem))
    return rows


def normalize_row(row: dict[str, Any], *, source_name: str) -> dict[str, Any]:
    """Normalize one result row from baseline, evaluation, or summary schemas."""
    normalized: dict[str, Any] = {}
    for key, value in row.items():
        normalized[key] = _coerce_value(key, value)

    method = _first_present(normalized, METHOD_KEYS)
    normalized["method"] = str(method if method not in (None, "") else source_name)

    for canonical, aliases in METRIC_ALIASES.items():
        if canonical not in normalized or normalized[canonical] in (None, ""):
            value = _first_present(normalized, aliases)
            if value not in (None, ""):
                normalized[canonical] = value

    if "target_detection_rate" not in normalized and "detected_targets" in normalized:
        normalized["target_detection_rate"] = normalized["detected_targets"]

    if "safety_violations" not in normalized:
        normalized["safety_violations"] = float(
            _numeric(normalized.get("collision_count"))
            + _numeric(normalized.get("no_fly_violation_count"))
            + _numeric(normalized.get("near_miss_count"))
            + _numeric(normalized.get("safety_interventions"))
        )
    return normalized


def generate_figures(
    rows: list[dict[str, Any]],
    *,
    output_dir: str | Path = "results/figures",
    figure_set: str = "all",
) -> list[Path]:
    """Generate requested figure groups and return saved PNG/PDF paths."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    requested = _requested_sets(figure_set)
    outputs: list[Path] = []

    if "training" in requested:
        outputs.extend(_plot_training_curves(rows, output_path))
    if "comparison" in requested:
        outputs.extend(_plot_comparison_bars(rows, output_path))
    if "robustness" in requested:
        outputs.extend(_plot_robustness_curves(rows, output_path))
    if "generalization" in requested:
        outputs.extend(_plot_generalization(rows, output_path))
    return outputs


def _plot_training_curves(rows: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    """Plot metric curves over episode."""
    if not any("episode" in row for row in rows):
        return []
    outputs: list[Path] = []
    for metric, ylabel in TRAINING_METRICS:
        metric_rows = [row for row in rows if _has_numeric(row, metric) and "episode" in row]
        if not metric_rows:
            continue
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        for method in _sorted_unique(metric_rows, "method"):
            method_rows = [row for row in metric_rows if row["method"] == method]
            stats = _aggregate(method_rows, x_key="episode", y_key=metric)
            if not stats:
                continue
            x_values = [item["x"] for item in stats]
            means = [item["mean"] for item in stats]
            ses = [item["se"] for item in stats]
            ax.plot(x_values, means, marker="o", linewidth=1.8, label=str(method))
            if any(se > 0 for se in ses):
                lower = np.asarray(means) - np.asarray(ses)
                upper = np.asarray(means) + np.asarray(ses)
                ax.fill_between(x_values, lower, upper, alpha=0.18)
        outputs.extend(_finish_figure(fig, ax, output_dir, f"training_{metric}", "Episode", ylabel))
    return outputs


def _plot_comparison_bars(rows: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    """Plot method comparison bar charts."""
    outputs: list[Path] = []
    for metric, ylabel in COMPARISON_METRICS:
        metric_rows = [row for row in rows if _has_numeric(row, metric)]
        if not metric_rows:
            continue
        stats = _aggregate(metric_rows, x_key="method", y_key=metric)
        if not stats:
            continue
        labels = [str(item["x"]) for item in stats]
        means = [item["mean"] for item in stats]
        ses = [item["se"] for item in stats]
        fig, ax = plt.subplots(figsize=(max(5.0, 0.7 * len(labels)), 4.0))
        ax.bar(labels, means, yerr=ses, capsize=4, color="#4C78A8")
        ax.tick_params(axis="x", rotation=25)
        outputs.extend(_finish_figure(fig, ax, output_dir, f"comparison_{metric}", "", ylabel))
    return outputs


def _plot_robustness_curves(rows: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    """Plot communication robustness curves."""
    outputs: list[Path] = []
    if any(_has_numeric(row, "packet_loss") and _has_numeric(row, ROBUSTNESS_METRIC) for row in rows):
        outputs.extend(
            _plot_grouped_line(
                rows,
                output_dir,
                x_key="packet_loss",
                y_key=ROBUSTNESS_METRIC,
                filename="robustness_packet_loss_coverage_ratio",
                xlabel="Packet Loss Probability",
                ylabel="Coverage Ratio",
            )
        )
    if any(("comm_radius_label" in row or _has_numeric(row, "comm_radius")) and _has_numeric(row, ROBUSTNESS_METRIC) for row in rows):
        outputs.extend(
            _plot_grouped_line(
                rows,
                output_dir,
                x_key="comm_radius",
                fallback_x_key="comm_radius_label",
                y_key=ROBUSTNESS_METRIC,
                filename="robustness_comm_radius_coverage_ratio",
                xlabel="Communication Radius",
                ylabel="Coverage Ratio",
            )
        )
    return outputs


def _plot_generalization(rows: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    """Plot generalization curves over UAV count and unseen map seeds."""
    outputs: list[Path] = []
    if any(_has_numeric(row, "num_agents") and _has_numeric(row, GENERALIZATION_METRIC) for row in rows):
        outputs.extend(
            _plot_grouped_line(
                rows,
                output_dir,
                x_key="num_agents",
                y_key=GENERALIZATION_METRIC,
                filename="generalization_num_agents_coverage_ratio",
                xlabel="Number of UAVs",
                ylabel="Coverage Ratio",
            )
        )
    if any(_has_numeric(row, "map_seed") and _has_numeric(row, GENERALIZATION_METRIC) for row in rows):
        outputs.extend(
            _plot_grouped_line(
                rows,
                output_dir,
                x_key="map_seed",
                y_key=GENERALIZATION_METRIC,
                filename="generalization_unseen_maps_coverage_ratio",
                xlabel="Unseen Map Seed",
                ylabel="Coverage Ratio",
            )
        )
    return outputs


def _plot_grouped_line(
    rows: list[dict[str, Any]],
    output_dir: Path,
    *,
    x_key: str,
    y_key: str,
    filename: str,
    xlabel: str,
    ylabel: str,
    fallback_x_key: str | None = None,
) -> list[Path]:
    """Plot one grouped line chart with standard-error bands."""
    plot_rows = [
        row
        for row in rows
        if _has_numeric(row, y_key)
        and (x_key in row or (fallback_x_key is not None and fallback_x_key in row))
    ]
    if not plot_rows:
        return []
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    plotted = False
    categorical_labels: dict[Any, str] = {}
    for method in _sorted_unique(plot_rows, "method"):
        method_rows = [row for row in plot_rows if row["method"] == method]
        prepared_rows = []
        for row in method_rows:
            prepared = dict(row)
            if not _has_numeric(prepared, x_key) and fallback_x_key is not None:
                label = str(prepared[fallback_x_key])
                value = _category_index(label)
                prepared[x_key] = value
                categorical_labels[value] = label
            prepared_rows.append(prepared)
        stats = _aggregate(prepared_rows, x_key=x_key, y_key=y_key)
        if not stats:
            continue
        x_values = [item["x"] for item in stats]
        means = [item["mean"] for item in stats]
        ses = [item["se"] for item in stats]
        ax.plot(x_values, means, marker="o", linewidth=1.8, label=str(method))
        if any(se > 0 for se in ses):
            ax.fill_between(
                x_values,
                np.asarray(means) - np.asarray(ses),
                np.asarray(means) + np.asarray(ses),
                alpha=0.18,
            )
        plotted = True
    if not plotted:
        plt.close(fig)
        return []
    if categorical_labels:
        x_ticks = sorted(categorical_labels)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([categorical_labels[value] for value in x_ticks])
    return _finish_figure(fig, ax, output_dir, filename, xlabel, ylabel)


def _finish_figure(
    fig: Any,
    ax: Any,
    output_dir: Path,
    filename: str,
    xlabel: str,
    ylabel: str,
) -> list[Path]:
    """Apply paper-style formatting and save PNG/PDF outputs."""
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False)
    fig.tight_layout()
    png_path = output_dir / f"{filename}.png"
    pdf_path = output_dir / f"{filename}.pdf"
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return [png_path, pdf_path]


def _aggregate(rows: list[dict[str, Any]], *, x_key: str, y_key: str) -> list[dict[str, float | str]]:
    """Aggregate rows by x value with mean and standard error."""
    grouped: dict[Any, list[float]] = defaultdict(list)
    for row in rows:
        if x_key not in row or not _has_numeric(row, y_key):
            continue
        x_value = row[x_key]
        if x_value in (None, ""):
            continue
        grouped[x_value].append(float(row[y_key]))
    stats: list[dict[str, float | str]] = []
    for x_value in sorted(grouped, key=_sort_key):
        values = np.asarray(grouped[x_value], dtype=np.float64)
        if values.size == 0:
            continue
        se = 0.0 if values.size <= 1 else float(np.std(values, ddof=1) / math.sqrt(values.size))
        stats.append({"x": x_value, "mean": float(np.mean(values)), "se": se})
    return stats


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    """Read and normalize rows from one CSV file."""
    rows: list[dict[str, Any]] = []
    with path.open(newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            rows.append(normalize_row(row, source_name=path.stem))
    return rows


def _read_json_row(path: Path) -> dict[str, Any]:
    """Read one JSON object as a row."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _expand_input_paths(paths: Sequence[str | Path]) -> list[Path]:
    """Expand input file or directory paths into CSV/JSON files."""
    expanded: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            expanded.extend(sorted(path.rglob("*.csv")))
            expanded.extend(sorted(path.rglob("*.json")))
        elif path.exists():
            expanded.append(path)
    return expanded


def _requested_sets(figure_set: str) -> set[str]:
    """Return requested figure groups."""
    if figure_set == "all":
        return {"training", "comparison", "robustness", "generalization"}
    requested = {item.strip() for item in figure_set.split(",") if item.strip()}
    valid = {"training", "comparison", "robustness", "generalization"}
    unknown = requested - valid
    if unknown:
        raise ValueError("unknown figure set(s): " + ", ".join(sorted(unknown)))
    return requested


def _first_present(row: dict[str, Any], keys: Iterable[str]) -> Any:
    """Return first present non-empty value."""
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def _coerce_value(key: str, value: Any) -> Any:
    """Convert numeric-looking values while preserving labels."""
    if value is None:
        return None
    if key in STRING_KEYS:
        return str(value)
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip()
    if text == "":
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer() and key in {"seed", "episode", "episode_seed", "num_agents", "map_seed"}:
        return int(number)
    return number


def _numeric(value: Any) -> float:
    """Return a numeric value or zero for missing/non-numeric values."""
    if value in (None, ""):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _has_numeric(row: dict[str, Any], key: str) -> bool:
    """Return whether a row has a numeric metric."""
    if key not in row or row[key] in (None, ""):
        return False
    try:
        float(row[key])
    except (TypeError, ValueError):
        return False
    return True


def _sorted_unique(rows: list[dict[str, Any]], key: str) -> list[Any]:
    """Return sorted unique row values for a key."""
    return sorted({row[key] for row in rows if key in row}, key=_sort_key)


def _sort_key(value: Any) -> tuple[int, Any]:
    """Sort numeric values before strings."""
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value))


def _category_index(label: str) -> int:
    """Return stable order for known communication-radius labels."""
    order = {"short": 0, "medium": 1, "long": 2}
    return order.get(label, len(order))


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["results/baselines"],
        help="CSV/JSON files or directories to read.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    parser.add_argument(
        "--figure-set",
        default="all",
        help="all, training, comparison, robustness, generalization, or comma-separated groups.",
    )
    args = parser.parse_args(argv)

    rows = collect_result_rows(args.inputs)
    outputs = generate_figures(rows, output_dir=args.output_dir, figure_set=args.figure_set)
    print(f"rows={len(rows)} figures={len(outputs)} output_dir={args.output_dir}")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
