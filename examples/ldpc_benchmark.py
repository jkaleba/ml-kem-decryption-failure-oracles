"""Run a synthetic LDPC sweep and export CSV tables and four presentation plots."""

import argparse
import csv
from dataclasses import asdict
from itertools import product
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from ldpc.metrics import ExperimentResult, run_experiment


def write_tables(results: list[ExperimentResult], output: Path) -> None:
    summary_path = output / "summary.csv"
    rounds_path = output / "rounds.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as summary, \
            rounds_path.open("w", newline="", encoding="utf-8") as rounds:
        columns = list(asdict(results[0]))
        columns.remove("mean_remaining_errors")
        metrics = csv.DictWriter(summary, fieldnames=columns)
        metrics.writeheader()
        history = csv.writer(rounds)
        history.writerow([
            "length", "error_probability", "max_iterations", "trials", "seed",
            "iteration", "mean_remaining_errors",
        ])
        for result in results:
            row = asdict(result)
            errors = row.pop("mean_remaining_errors")
            metrics.writerow(row)
            for i, count in enumerate(errors):
                history.writerow([
                    result.length, result.error_probability, result.max_iterations,
                    result.trials, result.seed, i, count,
                ])


def chart(title, subtitle, xlabel, ylabel):
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    ax.set_title(title, loc="left", fontsize=17, weight="bold", color="#16324b", pad=28)
    ax.text(0, 1.025, subtitle, transform=ax.transAxes, color="#475569")
    ax.set_prop_cycle(color=["#006ca6", "#d55e00", "#008568", "#823e91", "#a57a00", "#34465d"])
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe4ed")
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def write_plots(results: list[ExperimentResult], output: Path) -> None:
    limit = max(r.max_iterations for r in results)
    selected = [r for r in results if r.max_iterations == limit]
    lengths = sorted({r.length for r in selected})
    rates = sorted({r.error_probability for r in selected})
    caption = (
        f"{selected[0].trials} frames per point   /   {limit} rounds maximum"
        f"   /   seed {selected[0].seed}"
    )
    for field, title, ylabel in [
        ("ber_after", "Bit errors after decoding", "Bit error rate"),
        ("mean_iterations", "Rounds used by the decoder", "Mean rounds per frame"),
        ("convergence_rate", "Message convergence", "Frames with stable messages"),
    ]:
        fig, ax = chart(title, caption, "Channel bit flip probability", ylabel)
        for length in lengths:
            points = sorted(
                (r.error_probability, getattr(r, field)) for r in selected if r.length == length
            )
            ax.plot(*zip(*points), marker="o", linewidth=2, label=f"{length} bits")
        if field == "ber_after":
            ax.plot(rates, rates, "--", color="#64748b", label="Expected input BER")
        if field != "mean_iterations":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if field == "convergence_rate":
            ax.set_ylim(top=1.04)
        ax.set_ylim(bottom=0)
        gaps = [b - a for a, b in zip(rates, rates[1:])]
        if gaps and min(gaps) >= 0.04 * (rates[-1] - rates[0]) and len(rates) <= 8:
            ax.set_xticks(rates, [f"{rate * 100:g}%" for rate in rates])
        else:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        fig.savefig(output / f"{field}.png", dpi=160)

    length = max(lengths)
    fig, ax = chart(
        f"Remaining bit errors in {length}-bit frames", caption,
        "Decoding round", "Mean wrong bits per frame",
    )
    for result in sorted(selected, key=lambda r: r.error_probability):
        if result.length == length:
            ax.plot(
                result.mean_remaining_errors, linewidth=2,
                label=f"{100 * result.error_probability:g}%",
            )
    ax.set_xlim(0, limit)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    ax.set_ylim(bottom=0)
    ax.legend(title="Bit flip rate", frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(output / "remaining_errors.png", dpi=160)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--noise", nargs="+", type=float, default=[0, 0.01, 0.05, 0.1, 0.15, 0.2])
    parser.add_argument("--limits", nargs="+", type=int, default=[5, 10, 20, 50, 100])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/ldpc"))
    args = parser.parse_args(argv)
    if any(n <= 0 or n % 8 for n in args.lengths):
        parser.error("Lengths must be positive multiples of eight")
    if any(not 0 <= p <= 1 for p in args.noise):
        parser.error("Noise probabilities must be in [0, 1]")
    if min(args.limits) < 1 or args.trials < 1 or args.seed < 0:
        parser.error("Expected positive limits and trials and a nonnegative seed")

    results = [
        run_experiment(n, p, limit, args.trials, args.seed)
        for n, p, limit in product(args.lengths, args.noise, args.limits)
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    write_tables(results, args.output)
    write_plots(results, args.output)
    print(f"Saved {len(results)} conditions and four plots to {args.output}")


if __name__ == "__main__":
    main()
