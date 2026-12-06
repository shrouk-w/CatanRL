from random import Random

import pytest

from catan_rl.game_core.game import Game
from catan_rl.game_core.config import GameConfig
from catan_rl.game_core.enums import (
    ResourceType,
    BuildingType,
    GamePhase,
)


def assert_resource_conservation(game):
    state = game.state

    for resource in ResourceType:

        total = state.bank.get(resource)

        assert total >= 0

        for player in state.players:
            amount = player.resources.get(resource)

            assert amount >= 0

            total += amount

        assert total == 19


def assert_piece_conservation(game):
    state = game.state

    for player in state.players:

        roads = 0
        settlements = 0
        cities = 0

        for owner_id in state.roads.values():
            if owner_id == player.id:
                roads += 1

        for building in state.buildings.values():

            if building.player_id != player.id:
                continue

            if building.building_type == BuildingType.SETTLEMENT:
                settlements += 1

            elif building.building_type == BuildingType.CITY:
                cities += 1

        assert player.remaining_roads >= 0
        assert player.remaining_settlements >= 0
        assert player.remaining_cities >= 0

        assert roads + player.remaining_roads == 15
        assert settlements + player.remaining_settlements == 5
        assert cities + player.remaining_cities == 4


def assert_building_distances(game):
    state = game.state

    for vertex_id in state.buildings:

        vertex = state.board.topology.get_vertex(vertex_id)

        for neighbor_id in vertex.neighbor_ids:
            assert neighbor_id not in state.buildings


@pytest.mark.parametrize("seed", range(5))
def test_random_game_invariants(seed):
    game = Game(seed=seed)
    rng = Random(seed)

    for _ in range(5000):

        if game.state.phase == GamePhase.FINISHED:
            break

        actions = game.get_legal_actions()

        assert len(actions) > 0
        assert len(actions) == len(set(actions))

        action = rng.choice(actions)

        game.apply_action(action)

        assert_resource_conservation(game)
        assert_piece_conservation(game)
        assert_building_distances(game)

    assert game.state.turn_number > 0

    if game.state.phase == GamePhase.FINISHED:
        assert game.state.winner_id is not None

        assert game.get_victory_points(
            game.state.winner_id
        ) >= game.config.victory_points

        assert game.get_legal_actions() == []


def test_reproducible_game():
    first = Game(seed=42)
    second = Game(seed=42)

    rng = Random(42)

    for _ in range(500):

        first_actions = first.get_legal_actions()
        second_actions = second.get_legal_actions()

        assert first_actions == second_actions

        if first.state.phase == GamePhase.FINISHED:
            assert second.state.phase == GamePhase.FINISHED
            break

        assert first_actions

        action = rng.choice(first_actions)

        first.apply_action(action)
        second.apply_action(action)

        assert first.state.buildings == second.state.buildings
        assert first.state.roads == second.state.roads

        assert first.state.phase == second.state.phase
        assert first.state.current_player_id == second.state.current_player_id

        assert first.state.last_dice_values == second.state.last_dice_values
        assert first.state.robber_hex_id == second.state.robber_hex_id

        assert first.state.longest_road_owner_id == (
            second.state.longest_road_owner_id
        )

        assert first.state.bank.to_dict() == second.state.bank.to_dict()

        for p1, p2 in zip(
            first.state.players,
            second.state.players,
        ):
            assert p1.resources.to_dict() == p2.resources.to_dict()


@pytest.mark.parametrize("seed", range(3))
def test_short_game_reaches_victory(seed):
    game = Game(
        seed=seed,
        config=GameConfig(victory_points=3),
    )

    rng = Random(seed)

    for _ in range(10000):

        if game.state.phase == GamePhase.FINISHED:
            break

        actions = game.get_legal_actions()

        assert actions

        game.apply_action(rng.choice(actions))

    assert game.state.phase == GamePhase.FINISHED
    assert game.state.winner_id is not None

    assert game.get_victory_points(
        game.state.winner_id
    ) >= 3

    assert_resource_conservation(game)
    assert_piece_conservation(game)