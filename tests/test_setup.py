import pytest

from catan_rl.game_core.enums import (
    GamePhase,
    ActionType,
    ResourceType,
)
from catan_rl.game_core.actions.action import Action
from catan_rl.game_core.economy.terrain_resources import TERRAIN_RESOURCES


def test_initial_state(game):
    state = game.state

    assert len(state.players) == 4
    assert state.current_player_id == 0
    assert state.phase == GamePhase.SETUP_SETTLEMENT
    assert len(state.buildings) == 0
    assert len(state.roads) == 0
    assert len(game.get_legal_actions()) == 54

    for resource in ResourceType:
        assert state.bank.get(resource) == 19


def test_snake_order(game):
    order = []

    for _ in range(8):
        order.append(game.state.current_player_id)

        game.apply_action(game.get_legal_actions()[0])

        assert game.state.phase == GamePhase.SETUP_ROAD

        game.apply_action(game.get_legal_actions()[0])

    assert order == [0, 1, 2, 3, 3, 2, 1, 0]
    assert game.state.phase == GamePhase.ROLL_DICE
    assert game.state.current_player_id == 0
    assert game.state.turn_number == 1


def test_setup_placement_restrictions(game):
    settlement = game.get_legal_actions()[0]
    game.apply_action(settlement)

    vertex = game.state.board.topology.get_vertex(
        settlement.vertex_id
    )

    road_actions = game.get_legal_actions()

    assert {action.edge_id for action in road_actions} == set(
        vertex.edge_ids
    )

    game.apply_action(road_actions[0])

    legal_vertices = {
        action.vertex_id
        for action in game.get_legal_actions()
    }

    assert vertex.id not in legal_vertices

    for neighbor_id in vertex.neighbor_ids:
        assert neighbor_id not in legal_vertices

    with pytest.raises(ValueError):
        game.apply_action(settlement)


def test_initial_resources(game):

    for step in range(8):

        player = game.state.get_current_player()
        action = game.get_legal_actions()[0]

        before = player.resources.to_dict()

        game.apply_action(action)

        expected = before.copy()

        if step >= 4:
            vertex = game.state.board.topology.get_vertex(
                action.vertex_id
            )

            for hex_id in vertex.hex_ids:
                tile = game.state.board.get_tile(hex_id)
                resource = TERRAIN_RESOURCES[tile.terrain]

                if resource is not None:
                    expected[resource] += 1

        assert player.resources.to_dict() == expected

        game.apply_action(game.get_legal_actions()[0])


def test_completed_setup(started_game):
    state = started_game.state

    assert len(state.buildings) == 8
    assert len(state.roads) == 8

    for player in state.players:
        assert player.remaining_roads == 13
        assert player.remaining_settlements == 3
        assert player.remaining_cities == 4

    for resource in ResourceType:
        total = state.bank.get(resource)

        for player in state.players:
            total += player.resources.get(resource)

        assert total == 19