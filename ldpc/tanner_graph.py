"""Tanner graph construction and visualization for binary parity checks."""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .parity_check import as_binary_array


def build_tanner_graph(H: np.ndarray) -> nx.Graph:
    """Label columns x1, x2, ... and rows c1, c2, ... in matrix order."""
    matrix = as_binary_array(H, ndim=2)
    rows, cols = matrix.shape
    graph = nx.Graph()
    graph.add_nodes_from((f"x{j + 1}" for j in range(cols)), bipartite=0)
    graph.add_nodes_from((f"c{i + 1}" for i in range(rows)), bipartite=1)
    for i, j in zip(*np.nonzero(matrix)):
        graph.add_edge(f"c{i + 1}", f"x{j + 1}")
    return graph


def plot_tanner_graph(graph: nx.Graph) -> None:
    """Display variables as circles and parity checks as squares."""
    variables = [n for n, part in graph.nodes(data="bipartite") if part == 0]
    checks = [n for n, part in graph.nodes(data="bipartite") if part == 1]
    positions = {}
    for nodes, height in [(variables, 1), (checks, 0)]:
        for i, node in enumerate(nodes):
            positions[node] = ((i + 0.5) / len(nodes), height)

    _, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    nx.draw_networkx_edges(graph, positions, edge_color="#64748b", ax=ax)
    for nodes, shape, color in [(variables, "o", "#a5e3ed"), (checks, "s", "#ffd490")]:
        nx.draw_networkx_nodes(
            graph, positions, nodelist=nodes, node_shape=shape,
            node_size=1200, node_color=color, ax=ax,
        )
    nx.draw_networkx_labels(graph, positions, font_weight="bold", ax=ax)
    ax.margins(x=0.1, y=0.2)
    ax.set_title("Tanner graph")
    ax.set_axis_off()
    plt.show()
