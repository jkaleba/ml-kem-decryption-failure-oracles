"""Compare incremental BP with enumeration on matched synthetic trials."""

import argparse
import csv
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy.stats import binomtest

from ldpc.discrete_experiment import ACCURACIES, VARIABLES, run_trial


def mean_interval(values):
    """Pointwise 95% percentile bootstrap, sampling whole trials in matched order."""
    samples = np.asarray(values, dtype=float)
    if samples.size < 2:
        return float(samples.mean()), None, None
    rng = np.random.default_rng(2026)
    means = np.concatenate([
        rng.choice(samples, (100, samples.size)).mean(axis=1) for _ in range(50)
    ])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(samples.mean()), float(lo), float(hi)


def summarize(rows):
    def condition(row):
        return row.observation_accuracy, row.observations

    for (rho, count), group in groupby(sorted(rows, key=condition), key=condition):
        trials = sorted(group, key=lambda r: r.trial)
        n = len(trials)
        row = dict(observation_accuracy=rho, observations=count, trials=n)
        metrics = {
            "observed_flip_rate": [r.flipped / count for r in trials] if count else [],
            "mean_incorrect": [r.incorrect for r in trials],
            "accuracy": [r.accuracy for r in trials],
            "mean_entropy_bits": [r.entropy_bits for r in trials],
            "mean_iterations": [r.iterations for r in trials],
            "mean_execution_time_ms": [r.execution_time_ms for r in trials],
            "exact_accuracy": [1 - r.exact_incorrect / VARIABLES for r in trials],
            "mean_tv": [r.mean_tv for r in trials],
        }
        for field, values in metrics.items():
            estimate, lo, hi = mean_interval(values) if values else (None, None, None)
            # At the boundary the ordinary bootstrap cannot see any failures.
            # P(all decisions correct) is a lower bound for expected accuracy.
            if field in ("accuracy", "exact_accuracy") and estimate == 1:
                lo, hi = binomtest(n, n).proportion_ci(method="exact")
            if field == "mean_incorrect" and estimate == 0:
                lo, hi = 0, VARIABLES * (1 - binomtest(n, n).proportion_ci().low)
            row[field], row[field + "_lo"], row[field + "_hi"] = estimate, lo, hi
        stable = sum(r.converged for r in trials)
        row["convergence_rate"] = stable / n
        ci = binomtest(stable, n).proportion_ci(method="wilson")
        row["convergence_rate_lo"], row["convergence_rate_hi"] = ci
        yield row


def write_plots(summary, output):
    for filename, title, panels in [
        ("estimates", "Estimates and uncertainty", [
            ("accuracy", "BP accuracy", True),
            ("exact_accuracy", "Exact marginal decision accuracy", True),
            ("mean_incorrect", f"Wrong estimates per {VARIABLES} variables", False),
            ("mean_entropy_bits", "BP entropy per variable (bits)", False),
        ]),
        ("convergence", "Convergence and approximation error", [
            ("convergence_rate", "Trials with stable messages", True),
            ("mean_iterations", "BP rounds per update", False),
            ("mean_execution_time_ms", "BP time per update (ms)", False),
            ("mean_tv", "Mean marginal total variation distance", False),
        ]),
    ]:
        fig = Figure(figsize=(11, 7.5), layout="constrained")
        axes = fig.subplots(2, 2)
        fig.suptitle(f"{title}  ·  {summary[0]['trials']} trials per point", weight="bold")
        for ax, (field, label, percent) in zip(axes.flat, panels):
            ax.set_prop_cycle(color=["#006ca6", "#008568", "#823e91", "#d55e00", "#34465d"])
            for rho, marker in zip(ACCURACIES, "o^sDv"):
                points = [(r["observations"], r[field]) for r in summary
                          if r["observation_accuracy"] == rho and r["observations"]]
                ax.plot(*zip(*points), marker=marker, markersize=4, label=f"{rho:.0%}")
            ax.set_title(label, loc="left", color="#16324b")
            ax.set_xlabel("Cumulative observed bits")
            ax.set_ylim(bottom=0)
            if percent:
                ax.set_ylim(top=1.04)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", color="#dbe4ed")
            ax.spines[["top", "right"]].set_visible(False)
            if len(points) <= 10:
                ax.set_xticks([x for x, _ in points])
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, title="Observation accuracy", ncols=5,
                   frameon=False, loc="outside lower center")
        fig.savefig(output / f"{filename}.png", dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--output", type=Path, default=Path("results/discrete"))
    args = parser.parse_args(argv)
    if args.trials < 1 or args.max_iterations < 1 or min(args.seed, args.batches) < 0:
        parser.error("Expected positive trials and rounds and nonnegative seed and batches")
    if not 0 <= args.tolerance < float("inf"):
        parser.error("Expected a finite nonnegative tolerance")
    rows = [
        row for trial in range(args.trials)
        for row in run_trial(trial, args.seed, args.batches, args.max_iterations, args.tolerance)
    ]
    summary = list(summarize(rows))
    args.output.mkdir(parents=True, exist_ok=True)
    settings = dict(seed=args.seed, variables=VARIABLES, max_iterations=args.max_iterations,
                    tolerance=args.tolerance, batches=args.batches)
    for filename, records in [
        ("trials.csv", [asdict(r) for r in rows]), ("summary.csv", summary)
    ]:
        with (args.output / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(settings) + list(records[0]))
            writer.writeheader()
            writer.writerows(settings | row for row in records)
    write_plots(summary, args.output)
    print(f"Saved {len(summary)} conditions and two figures to {args.output}")


if __name__ == "__main__":
    main()
