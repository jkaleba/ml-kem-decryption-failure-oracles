"""Tanner-style visualization of discrete factor graphs."""

import matplotlib.pyplot as plt
import networkx as nx


def plot_tanner_graph(graph: nx.Graph) -> None:
    """Display a FactorGraph.to_networkx() snapshot with square factor nodes."""
    variables = [n for n, part in graph.nodes(data="bipartite") if part == 0]
    factors = [n for n, part in graph.nodes(data="bipartite") if part == 1]
    positions = {}
    for nodes, height in [(variables, 1), (factors, 0)]:
        for i, node in enumerate(nodes):
            positions[node] = ((i + 0.5) / len(nodes), height)

    _, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    nx.draw_networkx_edges(graph, positions, edge_color="#64748b", ax=ax)
    for nodes, shape, color in [(variables, "o", "#a5e3ed"), (factors, "s", "#ffd490")]:
        nx.draw_networkx_nodes(
            graph, positions, nodelist=nodes, node_shape=shape,
            node_size=1200, node_color=color, ax=ax,
        )
    nx.draw_networkx_labels(graph, positions, font_weight="bold", ax=ax)
    ax.margins(x=0.1, y=0.2)
    ax.set_title("Discrete factor graph")
    ax.set_axis_off()
    plt.show()
