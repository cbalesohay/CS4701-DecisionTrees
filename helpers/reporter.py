"""Reporting and visualization module for decision tree experiment results."""

import csv
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _aggregate_by_size(results: list) -> dict:
    """Group raw trial results by training size and compute per-metric mean and std.

    Args:
        results: List of trial result dicts, each containing keys train_size,
            trial, tree_size, train_accuracy, test_accuracy, train_precision,
            test_precision, train_recall, and test_recall.

    Returns:
        A dict mapping each train_size (int) to a nested dict with keys of the
        form ``mean_<metric>`` and ``std_<metric>`` for each of the following
        metrics: tree_size, train_accuracy, test_accuracy, train_precision,
        test_precision, train_recall, test_recall.  Standard deviation is 0.0
        when only one sample is present for a given size.
    """
    metric_keys = [
        "tree_size",
        "train_accuracy",
        "test_accuracy",
        "train_precision",
        "test_precision",
        "train_recall",
        "test_recall",
    ]

    grouped = {}
    for result in results:
        train_size = result["train_size"]
        if train_size not in grouped:
            grouped[train_size] = {key: [] for key in metric_keys}
        for key in metric_keys:
            grouped[train_size][key].append(result[key])

    aggregated = {}
    for train_size, metric_lists in grouped.items():
        aggregated[train_size] = {}
        for key, values in metric_lists.items():
            aggregated[train_size][f"mean_{key}"] = statistics.mean(values)
            if len(values) > 1:
                aggregated[train_size][f"std_{key}"] = statistics.stdev(values)
            else:
                aggregated[train_size][f"std_{key}"] = 0.0

    return aggregated


def _render_accuracy_figure(aggregated: dict):
    """Build and return a matplotlib Figure of accuracy vs. training set size.

    Plots two series with ±1 std error bars: test accuracy (solid, steelblue,
    circle markers) and train accuracy (dashed, darkorange, square markers).

    Args:
        aggregated: Dict mapping train_size (int) to aggregated metric dicts
            as returned by _aggregate_by_size.

    Returns:
        A matplotlib Figure object.  No file I/O or plt.show() is performed.
    """
    sorted_sizes = sorted(aggregated.keys())

    mean_test_acc = [aggregated[size]["mean_test_accuracy"] for size in sorted_sizes]
    std_test_acc = [aggregated[size]["std_test_accuracy"] for size in sorted_sizes]
    mean_train_acc = [aggregated[size]["mean_train_accuracy"] for size in sorted_sizes]
    std_train_acc = [aggregated[size]["std_train_accuracy"] for size in sorted_sizes]

    figure, axis = plt.subplots()

    axis.errorbar(
        sorted_sizes,
        mean_test_acc,
        yerr=std_test_acc,
        label="Test Accuracy",
        linestyle="-",
        marker="o",
        color="steelblue",
        capsize=4,
    )
    axis.errorbar(
        sorted_sizes,
        mean_train_acc,
        yerr=std_train_acc,
        label="Train Accuracy",
        linestyle="--",
        marker="s",
        color="darkorange",
        capsize=4,
    )

    axis.set_xlabel("Training Set Size")
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0.0, 1.0)
    axis.set_xticks(sorted_sizes)
    axis.set_title("Decision Tree Accuracy by Training Set Size")
    axis.legend()
    axis.grid(linestyle="--", alpha=0.4)

    return figure


def _render_tree_size_figure(aggregated: dict):
    """Build and return a matplotlib Figure of tree size vs. training set size.

    Plots mean tree size with ±1 std error bars as a solid seagreen line with
    circle markers.

    Args:
        aggregated: Dict mapping train_size (int) to aggregated metric dicts
            as returned by _aggregate_by_size.

    Returns:
        A matplotlib Figure object.  No file I/O or plt.show() is performed.
    """
    sorted_sizes = sorted(aggregated.keys())

    mean_tree_size = [aggregated[size]["mean_tree_size"] for size in sorted_sizes]
    std_tree_size = [aggregated[size]["std_tree_size"] for size in sorted_sizes]

    figure, axis = plt.subplots()

    axis.errorbar(
        sorted_sizes,
        mean_tree_size,
        yerr=std_tree_size,
        label="Tree Size",
        linestyle="-",
        marker="o",
        color="seagreen",
        capsize=4,
    )

    axis.set_xlabel("Training Set Size")
    axis.set_ylabel("Tree Size (nodes)")
    axis.set_xticks(sorted_sizes)
    axis.set_title("Decision Tree Size by Training Set Size")
    axis.legend()
    axis.grid(linestyle="--", alpha=0.4)

    return figure


def format_results_table(results: list) -> str:
    """Format aggregated experiment results as a fixed-width text table.

    Groups results by training size, computes per-metric means, and returns a
    multi-line string with columns: Training Size, Avg Train Acc, Avg Test Acc,
    Avg Precision (test), Avg Recall (test), and Avg Tree Size.

    Args:
        results: List of trial result dicts as returned by run_trial.

    Returns:
        A formatted multi-line string containing a header row, a divider line,
        and one data row per training size encountered in results.
    """
    aggregated = _aggregate_by_size(results)
    sorted_sizes = sorted(aggregated.keys())

    header = (
        f"{'Training Size':>13} | "
        f"{'Avg Train Acc':>13} | "
        f"{'Avg Test Acc':>12} | "
        f"{'Avg Precision':>13} | "
        f"{'Avg Recall':>10} | "
        f"{'Avg Tree Size':>13}"
    )
    divider = "-" * len(header)

    rows = [header, divider]
    for size in sorted_sizes:
        entry = aggregated[size]
        row = (
            f"{size:>13} | "
            f"{entry['mean_train_accuracy']:>13.4f} | "
            f"{entry['mean_test_accuracy']:>12.4f} | "
            f"{entry['mean_test_precision']:>13.4f} | "
            f"{entry['mean_test_recall']:>10.4f} | "
            f"{entry['mean_tree_size']:>13.1f}"
        )
        rows.append(row)

    return "\n".join(rows)


def print_results_table(results: list) -> None:
    """Print the formatted results table to stdout."""
    print(format_results_table(results))


def save_results_csv(results: list, filepath: str) -> None:
    """Write all raw trial result dicts to a CSV file.

    Args:
        results: List of trial result dicts as returned by run_trial.
        filepath: Destination file path for the CSV output.
    """
    column_names = [
        "train_size",
        "trial",
        "tree_size",
        "train_accuracy",
        "test_accuracy",
        "train_precision",
        "test_precision",
        "train_recall",
        "test_recall",
    ]
    with open(filepath, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=column_names)
        writer.writeheader()
        writer.writerows(results)


def save_accuracy_graph(results: list, filepath: str) -> None:
    """Aggregate results and save the accuracy-vs-training-size figure to disk.

    Args:
        results: List of trial result dicts as returned by run_trial.
        filepath: Destination file path for the PNG (or other format) output.
    """
    aggregated = _aggregate_by_size(results)
    figure = _render_accuracy_figure(aggregated)
    figure.savefig(filepath, bbox_inches="tight")
    plt.close(figure)


def save_tree_size_graph(results: list, filepath: str) -> None:
    """Aggregate results and save the tree-size-vs-training-size figure to disk.

    Args:
        results: List of trial result dicts as returned by run_trial.
        filepath: Destination file path for the PNG (or other format) output.
    """
    aggregated = _aggregate_by_size(results)
    figure = _render_tree_size_figure(aggregated)
    figure.savefig(filepath, bbox_inches="tight")
    plt.close(figure)
