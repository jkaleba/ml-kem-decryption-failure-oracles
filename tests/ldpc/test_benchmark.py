import csv

import pytest
from matplotlib.image import imread

from examples.ldpc_benchmark import main


def test_benchmark_exports_matching_tables_and_four_plots(tmp_path):
    main([
        "--lengths", "32", "64", "--noise", "0", "0.1", "--limits", "2", "5",
        "--trials", "3", "--seed", "17", "--output", str(tmp_path),
    ])
    with (tmp_path / "summary.csv").open(encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    with (tmp_path / "rounds.csv").open(encoding="utf-8") as file:
        history = list(csv.DictReader(file))

    assert len(summary) == 8
    assert len(history) == 4 * (3 + 6)
    for row in summary:
        assert row["trials"] == "3" and row["seed"] == "17"
        rounds = [
            record for record in history
            if all(record[key] == row[key] for key in ("length", "error_probability", "max_iterations"))
        ]
        assert [int(r["iteration"]) for r in rounds] == list(range(int(row["max_iterations"]) + 1))
        final_errors = float(rounds[-1]["mean_remaining_errors"])
        assert final_errors / int(row["length"]) == pytest.approx(float(row["ber_after"]))

    for name in ("ber_after", "mean_iterations", "convergence_rate", "remaining_errors"):
        image = imread(tmp_path / f"{name}.png")
        assert image.ndim == 3 and image.min() < image.max()


@pytest.mark.parametrize("option", [
    ["--lengths", "31"], ["--noise", "nan"], ["--trials", "0"],
    ["--limits", "-1"], ["--seed", "-1"],
])
def test_invalid_sweep_exits_before_writing_files(tmp_path, option):
    with pytest.raises(SystemExit) as exc:
        main(["--output", str(tmp_path), *option])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())
