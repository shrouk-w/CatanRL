from catan_rl.game_core.game import Game
from catan_rl.training.encoding.graph_topology import (
    GraphTopology,
)


def test_graph_node_count(game):

    graph = GraphTopology.from_topology(
        game.state.board.topology
    )

    assert graph.NODE_COUNT == 145


def test_graph_connections(game):

    graph = GraphTopology.from_topology(
        game.state.board.topology
    )

    assert len(graph.connections) == 744

    assert len(set(graph.connections)) == 744

    for source, target in graph.connections:

        assert 0 <= source < graph.NODE_COUNT
        assert 0 <= target < graph.NODE_COUNT
        assert source != target


def test_graph_bidirectional_connections(game):

    graph = GraphTopology.from_topology(
        game.state.board.topology
    )

    connections = set(graph.connections)

    for source, target in connections:

        assert (target, source) in connections


def test_edge_connects_its_vertices(game):

    topology = game.state.board.topology

    graph = GraphTopology.from_topology(topology)

    connections = set(graph.connections)

    for edge in topology.edges:

        edge_node = graph.EDGE_OFFSET + edge.id

        for vertex_id in edge.vertex_ids:

            vertex_node = graph.VERTEX_OFFSET + vertex_id

            assert (edge_node, vertex_node) in connections


def test_topology_independent_of_seed():

    first = Game(seed=42)
    second = Game(seed=123)

    first_graph = GraphTopology.from_topology(
        first.state.board.topology
    )

    second_graph = GraphTopology.from_topology(
        second.state.board.topology
    )

    assert first_graph == second_graph