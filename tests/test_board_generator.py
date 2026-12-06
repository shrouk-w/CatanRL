from collections import Counter

import pytest

from catan_rl.game_core.board.board_generator import BoardGenerator
from catan_rl.game_core.board.board import Board
from catan_rl.game_core.enums import TerrainType, PortType


@pytest.fixture
def board() -> Board:
    generator = BoardGenerator()
    topology = generator.generate_topology()

    return generator.generate_board(topology, seed=42)

def test_terrain_counts(board):
    counts = Counter(
        tile.terrain for tile in board.tiles
    )

    assert counts == {
        TerrainType.FOREST: 4,
        TerrainType.HILLS: 3,
        TerrainType.PASTURE: 4,
        TerrainType.FIELDS: 4,
        TerrainType.MOUNTAINS: 3,
        TerrainType.DESERT: 1,
    }

def test_production_number_counts(board):
    numbers = Counter(
        tile.production_number
        for tile in board.tiles
    )

    assert numbers == {
        None: 1,
        2: 1,
        3: 2,
        4: 2,
        5: 2,
        6: 2,
        8: 2,
        9: 2,
        10: 2,
        11: 2,
        12: 1,
    }

def test_desert_has_no_production_number(board):
    for tile in board.tiles:
        if tile.terrain == TerrainType.DESERT:
            assert tile.production_number is None
        else:
            assert tile.production_number is not None

def test_tile_ids(board):
    assert len(board.tiles) == 19

    for index, tile in enumerate(board.tiles):
        assert tile.hex_id == index
        assert board.get_tile(tile.hex_id) == tile

@pytest.mark.parametrize("seed", range(50))
def test_red_numbers_are_not_adjacent(seed):
    generator = BoardGenerator()
    topology = generator.generate_topology()

    board = generator.generate_board(topology, seed=seed)

    for edge in topology.edges:
        if len(edge.hex_ids) != 2:
            continue

        first_id, second_id = edge.hex_ids

        first_tile = board.get_tile(first_id)
        second_tile = board.get_tile(second_id)

        assert not (
            first_tile.production_number in (6, 8)
            and second_tile.production_number in (6, 8)
        )

def test_port_counts(board):
    assert len(board.ports) == 9

    counts = Counter(
        port.port_type for port in board.ports
    )

    assert counts == {
        PortType.GENERIC: 4,
        PortType.WOOD: 1,
        PortType.BRICK: 1,
        PortType.WOOL: 1,
        PortType.GRAIN: 1,
        PortType.ORE: 1,
    }

def test_ports_are_on_boundary(board):
    for port in board.ports:
        edge = board.topology.get_edge(port.edge_id)

        assert len(edge.hex_ids) == 1

def test_ports_do_not_overlap(board):
    used_vertices = set()

    for port in board.ports:
        edge = board.topology.get_edge(port.edge_id)

        for vertex_id in edge.vertex_ids:
            assert vertex_id not in used_vertices

            used_vertices.add(vertex_id)

    assert len(used_vertices) == 18

def test_same_seed_generates_same_board():
    generator = BoardGenerator()
    topology = generator.generate_topology()

    first = generator.generate_board(topology, seed=42)
    second = generator.generate_board(topology, seed=42)

    assert first == second

def test_different_seeds_generate_different_boards():
    generator = BoardGenerator()
    topology = generator.generate_topology()

    first = generator.generate_board(topology, seed=42)
    second = generator.generate_board(topology, seed=43)

    assert first != second
