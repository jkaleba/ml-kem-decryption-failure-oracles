import matplotlib.pyplot as plt
import numpy as np

from ldpc.factor_graph import FactorGraph
from ldpc.tanner_graph import plot_tanner_graph


def test_plot_discrete_snapshot_includes_isolated_variable(monkeypatch):
    graph = FactorGraph([[1, 2, 1], [1, 1], [1, 2, 3]])
    graph.add_factor([1, 0], np.ones((2, 3)))
    monkeypatch.setattr(plt, "show", lambda: None)

    plot_tanner_graph(graph.to_networkx())
    fig = plt.gcf()
    try:
        fig.canvas.draw()
        labels = {text.get_text() for text in fig.axes[0].texts}
        assert labels == {"x1", "x2", "x3", "f1"}
    finally:
        plt.close(fig)
