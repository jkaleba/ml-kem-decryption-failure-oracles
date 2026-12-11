import networkx as nx
import numpy as np

from ldpc.tanner_graph import build_tanner_graph


def test_graph_edges_match_nonzero_entries():
    graph = build_tanner_graph(np.array([[1, 1, 0], [0, 1, 1]]))
    assert nx.is_bipartite(graph)
    assert nx.get_node_attributes(graph, "bipartite") == {
        "x1": 0, "x2": 0, "x3": 0, "c1": 1, "c2": 1,
    }
    assert set(graph["c1"]) == {"x1", "x2"}
    assert set(graph["c2"]) == {"x2", "x3"}
    assert graph.number_of_edges() == 4


def test_graph_keeps_isolated_rows_and_columns():
    graph = build_tanner_graph(np.array([[0, 1], [0, 0]]))
    assert set(nx.isolates(graph)) == {"x1", "c2"}
