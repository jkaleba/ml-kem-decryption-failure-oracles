"""Measure cold BP updates on sparse synthetic graphs without enumeration."""

import argparse
import csv
from pathlib import Path
import tracemalloc

import numpy as np
from matplotlib.figure import Figure

from examples.discrete_benchmark import mean_interval
from ldpc.discrete_bp import DiscreteBP
from ldpc.discrete_experiment import GROUP, INITIAL_BITS, PRIOR, _design, add_batch
from ldpc.factor_graph import FactorGraph


def build_graph(variables, seed, trial, batches, rho):
    rng = np.random.default_rng([seed, trial, variables])
    truth = rng.choice(len(PRIOR), variables, p=PRIOR)
    graph = FactorGraph([PRIOR] * variables)
    for batch in _design(rng, batches, variables):
        add_batch(graph, truth, batch, rho)
    return graph, truth


def measure(variables, seed, trial, batches, rho, rounds):
    # Keep tracing overhead out of the elapsed time. Rebuild the same seeded
    # instance under tracing to include graph storage in the memory measurement.
    graph, truth = build_graph(variables, seed, trial, batches, rho)
    timed = DiscreteBP(graph).infer(max_iterations=rounds)
    del graph
    tracemalloc.start()
    try:
        graph, _ = build_graph(variables, seed, trial, batches, rho)
        tracemalloc.reset_peak()
        traced = DiscreteBP(graph).infer(max_iterations=rounds)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    if timed.iterations != traced.iterations or not np.array_equal(timed.estimates, traced.estimates):
        raise RuntimeError("The timed and memory runs disagree")
    return dict(trial=trial, iterations=timed.iterations, time_ms=timed.execution_time_ms,
                peak_mib=peak / 2**20, accuracy=float(np.mean(timed.estimates == truth)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[8, 32, 128, 512])
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--accuracy", type=float, default=0.95)
    parser.add_argument("--output", type=Path, default=Path("results/discrete"))
    args = parser.parse_args(argv)
    if any(n <= 0 or n % GROUP for n in args.sizes):
        parser.error(f"Sizes must be positive multiples of {GROUP}")
    if min(args.trials, args.rounds) < 1 or min(args.seed, args.batches) < 0:
        parser.error("Expected positive trials and rounds and nonnegative seed and batches")
    if not 0.5 < args.accuracy <= 1:
        parser.error("Expected accuracy in (0.5, 1]")
    rows, summary = [], []
    sizes = sorted(set(args.sizes))
    for n in sizes:
        settings = dict(variables=n, seed=args.seed, batches=args.batches,
                        observation_accuracy=args.accuracy, max_iterations=args.rounds,
                        factors=n // GROUP * (args.batches + 1),
                        observations=n // GROUP * (INITIAL_BITS + args.batches))
        samples = [measure(n, args.seed, i, args.batches, args.accuracy, args.rounds)
                   for i in range(args.trials)]
        rows.extend(settings | sample for sample in samples)
        point = dict(settings, trials=args.trials)
        for field in ("iterations", "time_ms", "peak_mib", "accuracy"):
            estimate, lo, hi = mean_interval([sample[field] for sample in samples])
            point[field], point[field + "_lo"], point[field + "_hi"] = estimate, lo, hi
        summary.append(point)

    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in [("scaling", summary), ("scaling_trials", rows)]:
        with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    fig = Figure(figsize=(10, 4), layout="constrained")
    fig.suptitle(f"Cold BP update · up to {args.rounds} rounds · {args.trials} trials per size")
    for ax, field, title in zip(fig.subplots(1, 2), ["time_ms", "peak_mib"],
                                ["Mean inference time (ms)", "Mean traced peak (MiB)"]):
        ax.plot(sizes, [r[field] for r in summary], "o-", color="#006ca6")
        if args.trials > 1:
            ax.vlines(sizes, [r[field + "_lo"] for r in summary],
                      [r[field + "_hi"] for r in summary], color="#d55e00", linewidth=3,
                      label="95% confidence interval")
            ax.legend(frameon=False)
        ax.set(xscale="log", yscale="log", xlabel="Variables", title=title)
        ax.set_xticks(sizes, labels=sizes)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(args.output / "scaling.png", dpi=150)
    print(f"Saved {len(rows)} measurements to {args.output}")


if __name__ == "__main__":
    main()
