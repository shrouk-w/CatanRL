import pytest

from catan_rl.agents.random_agent import RandomAgent


def test_random_agent_returns_legal_action(game):

    agent = RandomAgent(seed=42)

    actions = game.get_legal_actions()

    for _ in range(100):

        action = agent.choose_action(
            game.state,
            actions,
        )

        assert action in actions


def test_random_agent_is_reproducible(game):

    first = RandomAgent(seed=42)
    second = RandomAgent(seed=42)

    actions = game.get_legal_actions()

    for _ in range(100):

        assert first.choose_action(
            game.state, actions
        ) == second.choose_action(
            game.state, actions
        )


def test_random_agent_rejects_empty_actions(game):

    agent = RandomAgent()

    with pytest.raises(ValueError):
        agent.choose_action(game.state, [])