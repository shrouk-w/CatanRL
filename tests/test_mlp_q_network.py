import torch

from catan_rl.training.networks.mlp_q_network import (
    MLPQNetwork,
)


def test_single_observation():

    model = MLPQNetwork(1143, 221)

    observation = torch.zeros(1143)

    q_values = model(observation)

    assert q_values.shape == (221,)


def test_batch_observations():

    model = MLPQNetwork(1143, 221)

    observations = torch.zeros(32, 1143)

    q_values = model(observations)

    assert q_values.shape == (32, 221)


def test_gradient_propagation():

    model = MLPQNetwork(1143, 221)

    observations = torch.randn(32, 1143)

    q_values = model(observations)

    loss = q_values.square().mean()

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()