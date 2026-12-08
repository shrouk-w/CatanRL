import pytest

from catan_rl.game_core.game import Game
from catan_rl.game_core.config import GameConfig
from catan_rl.game_core.enums import GamePhase
from catan_rl.agents.random_agent import RandomAgent
from catan_rl.training.simulation.game_runner import GameRunner


def create_agents():
    return tuple(
        RandomAgent(seed=index)
        for index in range(4)
    )


def test_game_runner_finishes_game():

    game = Game(
        seed=42,
        config=GameConfig(victory_points=2),
    )

    runner = GameRunner(game, create_agents())

    result = runner.run()

    assert result.winner_id == 0
    assert result.victory_points == (2, 2, 2, 2)
    assert result.action_count == 16
    assert not result.truncated


def test_game_runner_action_limit(game):

    runner = GameRunner(
        game,
        create_agents(),
        max_actions=5,
    )

    result = runner.run()

    assert result.action_count == 5
    assert result.truncated
    assert result.winner_id is None
    assert game.state.phase != GamePhase.FINISHED


def test_game_runner_invalid_agent_count(game):

    with pytest.raises(ValueError):
        GameRunner(
            game,
            (RandomAgent(),),
        )


def test_game_runner_invalid_action_limit(game):

    with pytest.raises(ValueError):
        GameRunner(
            game,
            create_agents(),
            max_actions=0,
        )