import json

import torch

from catan_rl.agents.dqn_agent import DQNAgent
from catan_rl.agents.model_loader import load_model_agent
from catan_rl.game_core.game import Game
from catan_rl.training.encoding.action_encoder import ActionEncoder
from catan_rl.training.networks.mlp_q_network import MLPQNetwork


def create_test_model(tmp_path):

    network = MLPQNetwork(1143, 221)

    torch.save(
        network.state_dict(),
        tmp_path / "weights.pt",
    )

    metadata = {
        "name": "test_dqn",
        "algorithm": "dqn",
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

    agent = load_model_agent(model_path)

    assert isinstance(agent, DQNAgent)
    assert not agent.network.training


def test_choose_best_legal_action(tmp_path):

    model_path = create_test_model(tmp_path)

    agent = DQNAgent(model_path)

    game = Game(seed=42)

    legal_actions = game.get_legal_actions()

    encoder = ActionEncoder()

    best_legal_action = legal_actions[0]

    best_legal_index = encoder.encode(
        best_legal_action
    )

    mask = encoder.create_mask(legal_actions)

    illegal_index = mask.index(False)

    with torch.no_grad():

        for parameter in agent.network.parameters():
            parameter.zero_()

        output_layer = agent.network.network[-1]

        output_layer.bias[best_legal_index] = 10.0

        output_layer.bias[illegal_index] = 100.0

    selected_action = agent.choose_action(
        game.state,
        legal_actions,
    )

    assert selected_action == best_legal_action