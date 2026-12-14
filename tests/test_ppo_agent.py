import json

import torch

from catan_rl.agents.ppo_agent import PPOAgent
from catan_rl.game_core.game import Game
from catan_rl.training.networks.mlp_actor_critic import (
    MLPActorCritic,
)


def create_test_model(tmp_path):

    network = MLPActorCritic(1143, 221)

    torch.save(
        network.state_dict(),
        tmp_path / "weights.pt",
    )

    metadata = {
        "name": "test_model",
        "algorithm": "ppo",
        "architecture": "mlp",
        "weights": "weights.pt",
        "observation_size": 1143,
        "hidden_size": 256,
        "action_count": 221,
    }

    with (tmp_path / "metadata.json").open("w") as file:
        json.dump(metadata, file)

    return tmp_path


def test_model_loading(tmp_path):

    model_path = create_test_model(tmp_path)

    agent = PPOAgent(model_path)

    assert not agent.network.training


def test_choose_legal_action(tmp_path):

    model_path = create_test_model(tmp_path)

    agent = PPOAgent(model_path, seed=42)

    game = Game(seed=42)

    legal_actions = game.get_legal_actions()

    for _ in range(100):

        action = agent.choose_action(
            game.state,
            legal_actions,
        )

        assert action in legal_actions


def test_seed_reproducibility(tmp_path):

    model_path = create_test_model(tmp_path)

    first_agent = PPOAgent(model_path, seed=42)
    second_agent = PPOAgent(model_path, seed=42)

    game = Game(seed=42)

    legal_actions = game.get_legal_actions()

    for _ in range(20):

        first_action = first_agent.choose_action(
            game.state,
            legal_actions,
        )

        second_action = second_agent.choose_action(
            game.state,
            legal_actions,
        )

        assert first_action == second_action