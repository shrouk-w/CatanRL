import json

import pytest
import torch

from catan_rl.agents.alphazero_agent import (
    AlphaZeroAgent,
)

from catan_rl.agents.model_loader import (
    load_model_agent,
)

from catan_rl.training.networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)


@pytest.fixture
def network():

    return MLPPolicyValueNetwork(
        observation_size=1143,
        action_count=221,
        hidden_size=16,
    )


def test_choose_legal_action(game, network):

    agent = AlphaZeroAgent(
        network=network,
        num_simulations=16,
        seed=42,
    )

    legal_actions = game.get_legal_actions()

    action = agent.choose_action(
        game.state,
        legal_actions,
    )

    assert action in legal_actions


def test_search_policy(game, network):

    agent = AlphaZeroAgent(
        network=network,
        num_simulations=32,
        seed=42,
    )

    legal_actions = game.get_legal_actions()

    policy = agent.search_policy(
        game.state,
        legal_actions,
    )

    assert set(policy) == set(legal_actions)

    assert sum(policy.values()) == pytest.approx(
        1.0
    )

    assert all(
        probability >= 0
        for probability in policy.values()
    )


def test_skip_search_for_forced_action(
    started_game,
    network,
    monkeypatch,
):

    agent = AlphaZeroAgent(network)

    def unexpected_search(*args, **kwargs):

        pytest.fail(
            "MCTS should not run for forced action"
        )

    monkeypatch.setattr(
        agent.mcts,
        "search",
        unexpected_search,
    )

    legal_actions = started_game.get_legal_actions()

    assert len(legal_actions) == 1

    action = agent.choose_action(
        started_game.state,
        legal_actions,
    )

    assert action == legal_actions[0]


def test_seed_reproducibility(game, network):

    first_agent = AlphaZeroAgent(
        network=network,
        num_simulations=32,
        seed=42,
    )

    second_agent = AlphaZeroAgent(
        network=network,
        num_simulations=32,
        seed=42,
    )

    legal_actions = game.get_legal_actions()

    first_policy = first_agent.search_policy(
        game.state,
        legal_actions,
    )

    second_policy = second_agent.search_policy(
        game.state,
        legal_actions,
    )

    assert first_policy == second_policy


def test_model_loading(tmp_path, network):

    torch.save(
        network.state_dict(),
        tmp_path / "weights.pt",
    )

    metadata = {
        "name": "alphazero_test",
        "algorithm": "alphazero",
        "architecture": "mlp",
        "weights": "weights.pt",
        "observation_size": 1143,
        "action_count": 221,
        "hidden_size": 16,
        "num_simulations": 32,
        "c_puct": 1.5,
    }

    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    agent = load_model_agent(
        model_path=tmp_path,
        seed=42,
    )

    assert isinstance(agent, AlphaZeroAgent)

    assert agent.mcts.num_simulations == 32

    assert not agent.network.training

    for original, loaded in zip(
        network.parameters(),
        agent.network.parameters(),
    ):

        assert torch.equal(original, loaded)

def test_choose_training_action(game, network):

    agent = AlphaZeroAgent(
        network=network,
        num_simulations=32,
        seed=42,
    )

    legal_actions = game.get_legal_actions()

    action, policy = agent.choose_training_action(
        game.state,
        legal_actions,
        temperature=1.0,
    )

    assert action in legal_actions

    assert set(policy) == set(legal_actions)

    assert sum(policy.values()) == pytest.approx(
        1.0
    )


def test_zero_temperature(game, network):

    agent = AlphaZeroAgent(
        network=network,
        num_simulations=32,
        seed=42,
    )

    action, policy = agent.choose_training_action(
        game.state,
        game.get_legal_actions(),
        temperature=0.0,
    )

    assert policy[action] == max(
        policy.values()
    )


def test_invalid_temperature(game, network):

    agent = AlphaZeroAgent(network)

    with pytest.raises(ValueError):

        agent.choose_training_action(
            game.state,
            game.get_legal_actions(),
            temperature=-1.0,
        )