"""Run standard ML-KEM key establishment on locally generated ephemeral keys."""
import argparse
import json
from dataclasses import asdict

from mlkem_oracle.kem_lab import KEM_PARAMETERS, run_roundtrip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=[*KEM_PARAMETERS, "all"], default="all")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--openssl", default="openssl", help="OpenSSL executable")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    names = KEM_PARAMETERS if args.algorithm == "all" else [args.algorithm]
    results = [run_roundtrip(name, executable=args.openssl)
               for name in names for _ in range(args.trials)]
    print(json.dumps([asdict(result) for result in results], indent=2))
    if not all(result.shared_secrets_match for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
