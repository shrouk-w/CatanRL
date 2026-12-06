import pytest

from catan_rl.game_core.enums import (
    ActionType,
    BuildingType,
    ResourceType,
    GamePhase,
)
from catan_rl.game_core.ids import PlayerId
from catan_rl.game_core.actions.action import Action
from catan_rl.game_core.entities.building import Building
from catan_rl.game_core.rules.building import BuildingRules
from catan_rl.game_core.economy.building_costs import BuildingCosts


def give_resources(game, cost):
    player = game.state.get_current_player()

    for resource, amount in cost.items():
        game.state.bank.remove(resource, amount)
        player.resources.add(resource, amount)


def test_build_road(started_game):
    game = started_game
    game.state.phase = GamePhase.MAIN

    give_resources(game, BuildingCosts.ROAD)

    player = game.state.get_current_player()
    before = player.resources.to_dict()

    remaining = player.remaining_roads
    bank_before = game.state.bank.to_dict()

    action = BuildingRules.get_road_actions(game.state)[0]
    game.apply_action(action)

    assert game.state.roads[action.edge_id] == player.id
    assert player.remaining_roads == remaining - 1

    for resource, amount in BuildingCosts.ROAD.items():
        assert player.resources.get(resource) == before[resource] - amount
        assert game.state.bank.get(resource) == bank_before[resource] + amount


def test_road_connection_blocked_by_opponent(game):
    state = game.state
    topology = state.board.topology

    give_resources(game, BuildingCosts.ROAD)

    vertex = next(
        vertex for vertex in topology.vertices
        if len(vertex.edge_ids) == 3
    )

    existing_edge = vertex.edge_ids[0]
    target_edge = vertex.edge_ids[1]

    state.roads[existing_edge] = PlayerId(0)

    action = Action(
        ActionType.BUILD_ROAD,
        edge_id=target_edge,
    )

    assert action in BuildingRules.get_road_actions(state)

    state.buildings[vertex.id] = Building(
        PlayerId(1), BuildingType.SETTLEMENT
    )

    assert action not in BuildingRules.get_road_actions(state)


def test_build_settlement(game):
    state = game.state
    state.phase = GamePhase.MAIN

    give_resources(game, BuildingCosts.SETTLEMENT)

    edge = state.board.topology.edges[0]
    state.roads[edge.id] = PlayerId(0)
    state.players[0].remaining_roads -= 1

    actions = BuildingRules.get_settlement_actions(state)

    assert {action.vertex_id for action in actions} == set(
        edge.vertex_ids
    )

    action = actions[0]
    game.apply_action(action)

    building = state.buildings[action.vertex_id]

    assert building.player_id == 0
    assert building.building_type == BuildingType.SETTLEMENT
    assert state.players[0].remaining_settlements == 4
    assert state.players[0].resources.total() == 0

    give_resources(game, BuildingCosts.SETTLEMENT)

    assert BuildingRules.get_settlement_actions(state) == []


def test_upgrade_city(started_game):
    game = started_game
    state = game.state
    state.phase = GamePhase.MAIN

    give_resources(game, BuildingCosts.CITY)

    player = state.get_current_player()

    actions = BuildingRules.get_city_actions(state)

    assert len(actions) == 2

    action = actions[0]
    game.apply_action(action)

    assert state.buildings[action.vertex_id].building_type == (
        BuildingType.CITY
    )

    assert player.remaining_cities == 3
    assert player.remaining_settlements == 4

    give_resources(game, BuildingCosts.CITY)

    assert action not in BuildingRules.get_city_actions(state)


def test_building_without_resources_or_pieces(game):
    state = game.state
    state.phase = GamePhase.MAIN

    assert BuildingRules.get_legal_actions(state) == []

    player = state.get_current_player()

    for resource in ResourceType:
        state.bank.remove(resource, 5)
        player.resources.add(resource, 5)

    player.remaining_roads = 0
    player.remaining_settlements = 0
    player.remaining_cities = 0

    assert BuildingRules.get_legal_actions(state) == []

    with pytest.raises(ValueError):
        game.apply_action(
            Action(
                ActionType.BUILD_ROAD,
                edge_id=state.board.topology.edges[0].id,
            )
        )