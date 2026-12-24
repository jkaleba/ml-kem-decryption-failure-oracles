"""Reproducible, balanced synthetic oracle calibration, separate from ML-KEM."""
import argparse
import csv
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path

from mlkem_oracle.oracle import SimulatedDFOracle


@dataclass(frozen=True)
class Calibration:
    target_accuracy: float
    seed: int
    queries: int
    tn: int
    fp: int
    fn: int
    tp: int
    observed_accuracy: float
    false_positive_rate: float
    false_negative_rate: float
    accuracy_ci_low: float
    accuracy_ci_high: float


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("Expected 0 <= successes <= n and n > 0")
    p = successes / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    radius = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    lo = 0.0 if successes == 0 else max(0.0, center-radius)
    hi = 1.0 if successes == n else min(1.0, center+radius)
    return lo, hi


def calibrate(accuracy: float, per_class: int, seed: int) -> Calibration:
    if per_class <= 0:
        raise ValueError("per_class must be positive")
    oracle = SimulatedDFOracle(accuracy, seed=seed)
    tn = fp = fn = tp = 0
    # Interleave equal numbers of both truth classes.
    for _ in range(per_class):
        y0, y1 = oracle.observe(0), oracle.observe(1)
        tn += 1-y0
        fp += y0
        fn += 1-y1
        tp += y1
    n = oracle.queries
    lo, hi = wilson(tn+tp, n)
    return Calibration(accuracy, seed, n, tn, fp, fn, tp, (tn+tp)/n,
                       fp/per_class, fn/per_class, lo, hi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accuracies", nargs="+", type=float,
                        default=[1, .99, .95, .9, .8, .5])
    parser.add_argument("--per-class", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/oracle/calibration.csv"))
    args = parser.parse_args()
    rows = [asdict(calibrate(rho, args.per_class, args.seed)) for rho in args.accuracies]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"rho={row['target_accuracy']:.2f} measured={row['observed_accuracy']:.5f} "
              f"FPR={row['false_positive_rate']:.5f} FNR={row['false_negative_rate']:.5f} "
              f"95% Wilson CI=[{row['accuracy_ci_low']:.5f}, {row['accuracy_ci_high']:.5f}]")
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    main()
