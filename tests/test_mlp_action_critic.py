import torch

from catan_rl.training.networks.mlp_actor_critic import (
    MLPActorCritic,
)


def test_single_observation():
    model = MLPActorCritic(1143, 221)

    observation = torch.zeros(1143)

    logits, value = model(observation)

    assert logits.shape == (221,)
    assert value.shape == ()


def test_batch_observations():
    model = MLPActorCritic(1143, 221)

    observations = torch.zeros(32, 1143)

    logits, values = model(observations)

    assert logits.shape == (32, 221)
    assert values.shape == (32,)


def test_gradient_propagation():
    model = MLPActorCritic(1143, 221)

    observations = torch.randn(32, 1143)

    logits, values = model(observations)

    loss = logits.square().mean() + values.square().mean()

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()