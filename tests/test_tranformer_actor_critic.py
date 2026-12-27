import json

import torch

from catan_rl.agents.model_loader import (
    load_model_agent,
)
from catan_rl.game_core.game import Game

from catan_rl.training.encoding.graph_observation_encoder import (
    GraphObservationEncoder,
)

from catan_rl.training.networks.transformer_actor_critic import (
    TransformerActorCritic,
)


def test_single_observation():

    network = TransformerActorCritic()

    observation = torch.randn(
        GraphObservationEncoder.SIZE
    )

    logits, value = network(observation)

    assert logits.shape == (221,)
    assert value.shape == ()

    assert torch.isfinite(logits).all()
    assert torch.isfinite(value)


def test_batch_observation():

    network = TransformerActorCritic()

    observations = torch.randn(
        4,
        GraphObservationEncoder.SIZE,
    )

    logits, values = network(observations)

    assert logits.shape == (4, 221)
    assert values.shape == (4,)

    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()


def test_backward():

    network = TransformerActorCritic()

    observations = torch.randn(
        4,
        GraphObservationEncoder.SIZE,
    )

    logits, values = network(observations)

    loss = (
        logits.square().mean()
        + values.square().mean()
    )

    loss.backward()

    for parameter in network.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

    assert network.position_embedding.grad is not None


def test_parameter_count():

    network = TransformerActorCritic()

    parameters = sum(
        parameter.numel()
        for parameter in network.parameters()
        if parameter.requires_grad
    )

    assert 350_000 < parameters < 450_000


def test_transformer_agent(tmp_path):

    network = TransformerActorCritic()

    torch.save(
        network.state_dict(),
        tmp_path / "weights.pt",
    )

    metadata = {
        "name": "test_transformer",
        "algorithm": "ppo",
        "architecture": "transformer",
        "weights": "weights.pt",
        "observation_size": (
            GraphObservationEncoder.SIZE
        ),
        "action_count": 221,
        "hidden_size": 96,
        "num_layers": 2,
        "num_heads": 4,
        "feedforward_size": 192,
        "context_size": 256,
    }

    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    agent = load_model_agent(
        tmp_path,
        seed=42,
    )

    assert isinstance(
        agent.network,
        TransformerActorCritic,
    )

    assert not agent.network.training

    game = Game(seed=42)

    legal_actions = game.get_legal_actions()

    for _ in range(10):

        action = agent.choose_action(
            game.state,
            legal_actions,
        )

        assert action in legal_actions