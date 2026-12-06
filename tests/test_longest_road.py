import pytest

from catan_rl.game_core.enums import BuildingType
from catan_rl.game_core.ids import PlayerId
from catan_rl.game_core.entities.building import Building
from catan_rl.game_core.rules.longest_road import LongestRoadRules


def place_roads(game, edge_ids, player_id=PlayerId(0)):
    for edge_id in edge_ids:
        game.state.roads[edge_id] = player_id


def road_length(game, player_id=PlayerId(0)):
    return LongestRoadRules.calculate_length(
        game.state, player_id
    )


def get_center_hex(game):
    return next(
        hex_tile for hex_tile in game.state.board.topology.hexes
        if hex_tile.coordinates.q == 0
        and hex_tile.coordinates.r == 0
    )

def test_no_roads(game):
    assert road_length(game) == 0

@pytest.mark.parametrize("length", range(1, 7))
def test_road_lengths(game, length):
    hex_tile = get_center_hex(game)

    place_roads(game, hex_tile.edge_ids[:length])

    assert road_length(game) == length

def test_opponent_roads_are_ignored(game):
    hex_tile = get_center_hex(game)

    place_roads(game, hex_tile.edge_ids[:3])
    place_roads(
        game,
        hex_tile.edge_ids[3:],
        PlayerId(1),
    )

    assert road_length(game, PlayerId(0)) == 3
    assert road_length(game, PlayerId(1)) == 3

def test_disconnected_roads(game):
    hex_tile = get_center_hex(game)

    edges = hex_tile.edge_ids

    place_roads(game, [edges[0], edges[1], edges[3]])

    assert road_length(game) == 2

def test_branch(game):
    topology = game.state.board.topology
    hex_tile = get_center_hex(game)

    vertex = topology.get_vertex(
        hex_tile.vertex_ids[1]
    )

    extra_edge = next(
        edge_id for edge_id in vertex.edge_ids
        if edge_id not in hex_tile.edge_ids
    )

    place_roads(game, hex_tile.edge_ids[:3])
    place_roads(game, [extra_edge])

    assert road_length(game) == 3

def test_cycle_with_branch(game):
    topology = game.state.board.topology
    hex_tile = get_center_hex(game)

    vertex = topology.get_vertex(
        hex_tile.vertex_ids[0]
    )

    extra_edge = next(
        edge_id for edge_id in vertex.edge_ids
        if edge_id not in hex_tile.edge_ids
    )

    place_roads(game, hex_tile.edge_ids)
    place_roads(game, [extra_edge])

    assert road_length(game) == 7

def test_cycle_with_two_branches(game):
    topology = game.state.board.topology
    hex_tile = get_center_hex(game)

    place_roads(game, hex_tile.edge_ids)

    for index in (0, 3):
        vertex = topology.get_vertex(
            hex_tile.vertex_ids[index]
        )

        extra_edge = next(
            edge_id for edge_id in vertex.edge_ids
            if edge_id not in hex_tile.edge_ids
        )

        place_roads(game, [extra_edge])

    assert road_length(game) == 7

def test_opponent_settlement_breaks_road(game):
    hex_tile = get_center_hex(game)

    place_roads(game, hex_tile.edge_ids[:5])

    assert road_length(game) == 5

    game.state.buildings[hex_tile.vertex_ids[2]] = Building(
        PlayerId(1), BuildingType.SETTLEMENT
    )

    assert road_length(game) == 3

def test_own_building_does_not_break_road(game):
    hex_tile = get_center_hex(game)

    place_roads(game, hex_tile.edge_ids[:5])

    game.state.buildings[hex_tile.vertex_ids[2]] = Building(
        PlayerId(0), BuildingType.CITY
    )

    assert road_length(game) == 5

def test_cycle_blocked_at_one_vertex(game):
    hex_tile = get_center_hex(game)

    place_roads(game, hex_tile.edge_ids)

    game.state.buildings[hex_tile.vertex_ids[0]] = Building(
        PlayerId(1), BuildingType.SETTLEMENT
    )

    assert road_length(game) == 6


def test_cycle_blocked_at_two_vertices(game):
    hex_tile = get_center_hex(game)

    place_roads(game, hex_tile.edge_ids)

    for index in (0, 3):
        game.state.buildings[hex_tile.vertex_ids[index]] = Building(
            PlayerId(1), BuildingType.SETTLEMENT
        )

    assert road_length(game) == 3


@pytest.mark.parametrize(
    "lengths, previous_owner, expected_owner",
    [
        ([4, 3, 2, 1], None, None),
        ([5, 3, 2, 1],  None, 0),
        ([5, 5, 2, 1],  None, None),
        ([5, 5, 2, 1],  0,    0),
        ([5, 5, 2, 1],  1,    1),
        ([5, 6, 2, 1],  0,    1),
        ([4, 6, 6, 1],  0,    None),
        ([4, 4, 3, 2],  0,    None),
        ([4, 5, 6, 3],  0,    2),
        ([7, 7, 7, 3],  2,    2),
    ],
)
def test_longest_road_owner(
    game,
    monkeypatch,
    lengths,
    previous_owner,
    expected_owner,
):
    game.state.longest_road_owner_id = previous_owner

    monkeypatch.setattr(
        LongestRoadRules,
        "calculate_length",
        staticmethod(
            lambda state, player_id: lengths[player_id]
        ),
    )

    LongestRoadRules.update_owner(game.state)

    assert game.state.longest_road_owner_id == expected_owner

def test_longest_road_bonus_integration(game):
    hex_tile = get_center_hex(game)

    place_roads(game, hex_tile.edge_ids[:5])

    LongestRoadRules.update_owner(game.state)

    assert game.state.longest_road_owner_id == 0

    game.state.buildings[hex_tile.vertex_ids[2]] = Building(
        PlayerId(1), BuildingType.SETTLEMENT
    )

    LongestRoadRules.update_owner(game.state)

    assert game.state.longest_road_owner_id is None

