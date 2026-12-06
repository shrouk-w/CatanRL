import pytest

from catan_rl.game_core.board.board_generator import BoardGenerator
from catan_rl.game_core.board.topology import BoardTopology

@pytest.fixture
def topology() -> BoardTopology:
    return BoardGenerator().generate_topology()

def test_topology_element_counts(topology):
    assert len(topology.hexes) == 19
    assert len(topology.vertices) == 54
    assert len(topology.edges) == 72

def test_topology_ids(topology):
    for index, hex_tile in enumerate(topology.hexes):
        assert hex_tile.id == index

    for index, vertex in enumerate(topology.vertices):
        assert vertex.id == index

    for index, edge in enumerate(topology.edges):
        assert edge.id == index

def test_coordinates_are_unique(topology):
    hex_coordinates = {
        hex_tile.coordinates for hex_tile in topology.hexes
    }

    vertex_coordinates = {
        vertex.coordinates for vertex in topology.vertices
    }

    edge_coordinates = {
        edge.coordinates for edge in topology.edges
    }

    assert len(hex_coordinates) == 19
    assert len(vertex_coordinates) == 54
    assert len(edge_coordinates) == 72

def test_hex_structure(topology):
    for hex_tile in topology.hexes:
        assert len(hex_tile.vertex_ids) == 6
        assert len(hex_tile.edge_ids) == 6

        assert len(set(hex_tile.vertex_ids)) == 6
        assert len(set(hex_tile.edge_ids)) == 6

def test_vertex_structure(topology):
    for vertex in topology.vertices:
        assert 1 <= len(vertex.hex_ids) <= 3
        assert 2 <= len(vertex.edge_ids) <= 3
        assert 2 <= len(vertex.neighbor_ids) <= 3

        assert len(vertex.edge_ids) == len(vertex.neighbor_ids)

        assert len(vertex.hex_ids) == len(set(vertex.hex_ids))
        assert len(vertex.edge_ids) == len(set(vertex.edge_ids))
        assert len(vertex.neighbor_ids) == len(set(vertex.neighbor_ids))

        assert vertex.id not in vertex.neighbor_ids

def test_edge_structure(topology):
    for edge in topology.edges:
        assert len(edge.vertex_ids) == 2

        assert edge.vertex_ids[0] != edge.vertex_ids[1]

        assert 1 <= len(edge.hex_ids) <= 2

        assert len(edge.hex_ids) == len(set(edge.hex_ids))

def test_boundary_edges(topology):
    boundary_edges = [
        edge for edge in topology.edges
        if len(edge.hex_ids) == 1
    ]

    internal_edges = [
        edge for edge in topology.edges
        if len(edge.hex_ids) == 2
    ]

    assert len(boundary_edges) == 30
    assert len(internal_edges) == 42

def test_hex_vertex_relationships(topology):
    for hex_tile in topology.hexes:
        for vertex_id in hex_tile.vertex_ids:
            vertex = topology.get_vertex(vertex_id)

            assert hex_tile.id in vertex.hex_ids

    for vertex in topology.vertices:
        for hex_id in vertex.hex_ids:
            hex_tile = topology.get_hex(hex_id)

            assert vertex.id in hex_tile.vertex_ids

def test_hex_edge_relationships(topology):
    for hex_tile in topology.hexes:
        for edge_id in hex_tile.edge_ids:
            edge = topology.get_edge(edge_id)

            assert hex_tile.id in edge.hex_ids

            for vertex_id in edge.vertex_ids:
                assert vertex_id in hex_tile.vertex_ids

    for edge in topology.edges:
        for hex_id in edge.hex_ids:
            hex_tile = topology.get_hex(hex_id)

            assert edge.id in hex_tile.edge_ids

def test_vertex_edge_relationships(topology):
    for vertex in topology.vertices:
        for edge_id in vertex.edge_ids:
            edge = topology.get_edge(edge_id)

            assert vertex.id in edge.vertex_ids

    for edge in topology.edges:
        for vertex_id in edge.vertex_ids:
            vertex = topology.get_vertex(vertex_id)

            assert edge.id in vertex.edge_ids

def test_vertex_neighbors(topology):
    for vertex in topology.vertices:
        expected_neighbors = set()

        for edge_id in vertex.edge_ids:
            edge = topology.get_edge(edge_id)

            for vertex_id in edge.vertex_ids:
                if vertex_id != vertex.id:
                    expected_neighbors.add(vertex_id)

        assert set(vertex.neighbor_ids) == expected_neighbors

        for neighbor_id in vertex.neighbor_ids:
            neighbor = topology.get_vertex(neighbor_id)

            assert vertex.id in neighbor.neighbor_ids

def test_hex_edge_order(topology):
    for hex_tile in topology.hexes:
        for index, edge_id in enumerate(hex_tile.edge_ids):
            edge = topology.get_edge(edge_id)

            first_vertex = hex_tile.vertex_ids[index]

            second_vertex = hex_tile.vertex_ids[
                (index + 1) % 6
            ]

            assert set(edge.vertex_ids) == {
                first_vertex,
                second_vertex,
            }

def test_topology_is_deterministic():
    generator = BoardGenerator()

    first = generator.generate_topology()
    second = generator.generate_topology()

    assert first == second