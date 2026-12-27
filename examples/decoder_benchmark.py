"""Evaluate controlled decoder perturbation separately from DF observation noise."""
import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from examples.oracle_benchmark import wilson
from mlkem_oracle.decoder_lab import N, Q, SyntheticDecoderOracle, expected_rates


@dataclass(frozen=True)
class Result:
    amplitude: int
    target_accuracy: float
    decoder_seed: int
    oracle_seed: int
    queries: int
    bit_errors: int
    clean_failures: int
    observed_failures: int
    tn: int
    fp: int
    fn: int
    tp: int
    bit_error_rate: float
    expected_bit_error_rate: float
    clean_failure_rate: float
    expected_clean_failure_rate: float
    clean_ci_low: float
    clean_ci_high: float
    observed_failure_rate: float
    expected_observed_failure_rate: float
    observed_accuracy: float
    accuracy_ci_low: float
    accuracy_ci_high: float


def evaluate(amplitude: int, accuracy: float, trials: int, decoder_seed: int,
             oracle_seed: int) -> Result:
    if trials <= 0:
        raise ValueError("trials must be positive")
    oracle = SyntheticDecoderOracle(amplitude, accuracy, decoder_seed=decoder_seed,
                                    oracle_seed=oracle_seed)
    errors = tn = fp = fn = tp = 0
    for _ in range(trials):
        row = oracle.diagnostic_trial()
        errors += row.bit_errors
        if row.clean_failure:
            tp += row.observation
            fn += 1 - row.observation
        else:
            fp += row.observation
            tn += 1 - row.observation
    n = oracle.queries
    clean = fn + tp
    observed = fp + tp
    p_bit, p_message = expected_rates(amplitude)
    p_observed = p_message * accuracy + (1 - p_message) * (1 - accuracy)
    clean_lo, clean_hi = wilson(clean, n)
    acc_lo, acc_hi = wilson(tn + tp, n)
    return Result(amplitude, accuracy, decoder_seed, oracle_seed, n, errors, clean,
                  observed, tn, fp, fn, tp, errors/(n*N), p_bit, clean/n, p_message,
                  clean_lo, clean_hi, observed/n, p_observed, (tn+tp)/n,
                  acc_lo, acc_hi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amplitudes", type=int, nargs="+", default=[0, 400, 831, 832, 834, 850, 1000])
    parser.add_argument("--accuracies", type=float, nargs="+", default=[1.0, .95, .8])
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--decoder-seed", type=int, default=42)
    parser.add_argument("--oracle-seed", type=int, default=137)
    parser.add_argument("--output", type=Path, default=Path("results/oracle/decoder.csv"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if any(not 0 <= a <= Q // 2 for a in args.amplitudes):
        parser.error("amplitudes must be in [0, 1664]")
    if any(not .5 <= rho <= 1 for rho in args.accuracies):
        parser.error("accuracies must be in [0.5, 1]")
    rows = []
    for a in args.amplitudes:
        for rho in args.accuracies:
            r = evaluate(a, rho, args.trials, args.decoder_seed, args.oracle_seed)
            rows.append(asdict(r))
            print(f"A={a:4d} rho={rho:.2f} B=1: {r.clean_failure_rate:.4f} "
                  f"(theory {r.expected_clean_failure_rate:.4f}); "
                  f"Y=1: {r.observed_failure_rate:.4f}; accuracy={r.observed_accuracy:.4f}")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    main()
