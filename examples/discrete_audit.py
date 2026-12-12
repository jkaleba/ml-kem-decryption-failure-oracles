"""Replay the eight-variable benchmark and inspect capped noise-free runs."""

import csv
from pathlib import Path

import networkx as nx
import numpy as np

from ldpc.discrete_bp import DiscreteBP
from ldpc.discrete_experiment import PRIOR, VARIABLES, _design, add_batch
from ldpc.factor_graph import FactorGraph


def graph_history(seed, trial, batches):
    rng = np.random.default_rng([seed, trial])
    truth = rng.choice(len(PRIOR), VARIABLES, p=PRIOR)
    graph = FactorGraph([PRIOR] * VARIABLES)
    for batch in _design(rng, batches):
        add_batch(graph, truth, batch, 1.0)
        yield graph, truth


def topology(graph):
    view = graph.to_networkx()
    components = nx.number_connected_components(view)
    return dict(nodes=len(view), edges=view.size(), components=components,
                cycle_rank=view.size() - len(view) + components, forest=nx.is_forest(view))


def replay(seed, trial, batches, limit, tolerance, extra=150):
    """Keep earlier warm starts intact. Step through just the final update."""
    history = graph_history(seed, trial, batches)
    for batch, (graph, truth) in enumerate(history):
        if batch == 0:
            bp = DiscreteBP(graph)
        if batch < batches:
            previous = bp.infer(max_iterations=limit, tolerance=tolerance)
    for step in range(1, limit + extra + 1):
        # Only the audit reads the internal log messages. infer replaces the
        # dictionary on each round and never mutates the previous arrays.
        before = bp._incoming
        result = bp.infer(max_iterations=1, tolerance=tolerance)
        old = np.array([before.get(edge, np.full_like(m, -np.log(m.size)))
                        for edge, m in bp._incoming.items()])
        new = np.array(list(bp._incoming.values()))
        finite = np.isfinite(old) & np.isfinite(new)
        delta = np.zeros_like(old)
        delta[finite] = np.abs(new[finite] - old[finite])
        edge, state = np.unravel_index(delta.argmax(), delta.shape)
        factor, variable = list(bp._incoming)[edge]
        yield dict(
            trial=trial, step=step, converged=result.converged,
            incorrect=int(np.count_nonzero(result.estimates != truth)),
            marginal_change=float(np.max(np.abs(np.subtract(
                result.marginals, previous.marginals)))),
            support_changes=int(np.count_nonzero(np.isfinite(old) != np.isfinite(new))),
            max_probability_change=float(np.max(np.abs(np.exp(new) - np.exp(old)))),
            max_finite_log_change=float(delta.max()),
            factor=factor, variable=variable, state=state,
            log_before=old[edge, state], log_after=new[edge, state],
        )
        previous = result
        if result.converged:
            break


def main():
    output = Path("results/discrete")
    with (output / "trials.csv").open(encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if float(r["observation_accuracy"]) == 1]
    seed, batches, limit = (int(rows[0][key]) for key in ("seed", "batches", "max_iterations"))
    if not batches:
        raise ValueError("The audit needs at least one linking batch")
    tolerance = float(rows[0]["tolerance"])
    last = max(int(r["observations"]) for r in rows)
    structures, traces = [], []
    for record in rows:
        if int(record["observations"]) != last:
            continue
        trial = int(record["trial"])
        for batch, (graph, _) in enumerate(graph_history(seed, trial, batches)):
            structures.append(dict(trial=trial, batch=batch, **topology(graph)))
        if record["converged"] == "False":
            trace = list(replay(seed, trial, batches, limit, tolerance))
            if (len(trace) < limit or trace[limit - 1]["converged"]
                    or trace[limit - 1]["incorrect"] != int(record["incorrect"])):
                raise RuntimeError(f"Trial {trial} did not replay")
            traces.extend(trace)
    for name, records in [("topology", structures), ("residuals", traces)]:
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            if records:
                writer = csv.DictWriter(file, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        print(f"{name}: {len(records)} records")


if __name__ == "__main__":
    main()
