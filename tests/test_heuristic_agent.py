import pytest

from catan_rl.agents.heuristic.heuristic_agent import HeuristicAgent
from catan_rl.agents.heuristic.evaluation import HeuristicEvaluation
from catan_rl.agents.heuristic.strategy import BALANCED, EXPANSION, CITY

from catan_rl.game_core.game import Game
from catan_rl.game_core.config import GameConfig

from catan_rl.training.simulation.game_runner import GameRunner


@pytest.mark.parametrize(
    "number, expected",
    [
        (None, 0),
        (2, 1),
        (3, 2),
        (4, 3),
        (5, 4),
        (6, 5),
        (7, 0),
        (8, 5),
        (12, 1),
    ],
)
def test_production_weight(number, expected):

    assert (
        HeuristicEvaluation.production_weight(number)
        == expected
    )


@pytest.mark.parametrize(
    "strategy",
    [BALANCED, EXPANSION, CITY],
)
def test_heuristic_agent_returns_legal_action(game, strategy):

    agent = HeuristicAgent(strategy, seed=42)

    actions = game.get_legal_actions()

    action = agent.choose_action(
        game.state,
        actions,
    )

    assert action in actions


def test_heuristic_agent_rejects_empty_actions(game):

    agent = HeuristicAgent()

    with pytest.raises(ValueError):

        agent.choose_action(game.state, [])


def test_heuristic_agent_is_reproducible(game):

    first = HeuristicAgent(BALANCED, seed=42)
    second = HeuristicAgent(BALANCED, seed=42)

    actions = game.get_legal_actions()

    assert first.choose_action(
        game.state, actions
    ) == second.choose_action(
        game.state, actions
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_heuristic_agents_finish_short_game(seed):

    game = Game(
        seed=seed,
        config=GameConfig(victory_points=3),
    )

    agents = (
        HeuristicAgent(BALANCED, seed=100),
        HeuristicAgent(EXPANSION, seed=101),
        HeuristicAgent(CITY, seed=102),
        HeuristicAgent(BALANCED, seed=103),
    )

    runner = GameRunner(
        game,
        agents,
        max_actions=10000,
    )

    result = runner.run()

    assert not result.truncated
    assert result.winner_id is not None
    assert max(result.victory_points) >= 3