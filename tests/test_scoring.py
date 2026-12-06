import pytest

from catan_rl.game_core.game import Game
from catan_rl.game_core.config import GameConfig
from catan_rl.game_core.enums import (
    BuildingType,
    GamePhase,
    ActionType,
)
from catan_rl.game_core.ids import PlayerId
from catan_rl.game_core.entities.building import Building
from catan_rl.game_core.actions.action import Action
from catan_rl.game_core.rules.scoring import ScoringRules


def test_victory_points(game):
    state = game.state

    state.buildings[0] = Building(
        PlayerId(0), BuildingType.SETTLEMENT
    )

    state.buildings[1] = Building(
        PlayerId(0), BuildingType.CITY
    )

    state.buildings[2] = Building(
        PlayerId(1), BuildingType.CITY
    )

    assert game.get_victory_points(PlayerId(0)) == 3
    assert game.get_victory_points(PlayerId(1)) == 2

    state.longest_road_owner_id = PlayerId(0)

    assert game.get_victory_points(PlayerId(0)) == 5

    state.longest_road_owner_id = PlayerId(1)

    assert game.get_victory_points(PlayerId(0)) == 3
    assert game.get_victory_points(PlayerId(1)) == 4


def test_victory_threshold(game):
    game.state.phase = GamePhase.MAIN

    game.state.buildings[0] = Building(
        PlayerId(0), BuildingType.CITY
    )

    ScoringRules.check_victory(game.state, 3)

    assert game.state.winner_id is None
    assert game.state.phase == GamePhase.MAIN

    ScoringRules.check_victory(game.state, 2)

    assert game.state.winner_id == 0
    assert game.state.phase == GamePhase.FINISHED


def test_victory_only_on_own_turn(game):
    game.state.phase = GamePhase.MAIN

    game.state.buildings[0] = Building(
        PlayerId(1), BuildingType.CITY
    )

    ScoringRules.check_victory(game.state, 2)

    assert game.state.winner_id is None

    game.state.current_player_id = PlayerId(1)

    ScoringRules.check_victory(game.state, 2)

    assert game.state.winner_id == 1
    assert game.state.phase == GamePhase.FINISHED


def test_turn_order(started_game):
    game = started_game

    for expected_player in (1, 2, 3, 0):

        game.apply_action(Action(ActionType.ROLL_DICE))

        if game.state.phase == GamePhase.MOVE_ROBBER:
            game.apply_action(game.get_legal_actions()[0])

        game.apply_action(Action(ActionType.END_TURN))

        assert game.state.current_player_id == expected_player
        assert game.state.phase == GamePhase.ROLL_DICE

    assert game.state.turn_number == 5


def test_finished_game_rejects_actions():
    game = Game(
        seed=42,
        config=GameConfig(victory_points=2),
    )

    while game.state.phase in (
        GamePhase.SETUP_SETTLEMENT,
        GamePhase.SETUP_ROAD,
    ):
        game.apply_action(game.get_legal_actions()[0])

    assert game.state.phase == GamePhase.FINISHED
    assert game.state.winner_id == 0
    assert game.get_legal_actions() == []

    with pytest.raises(ValueError):
        game.apply_action(Action(ActionType.ROLL_DICE))