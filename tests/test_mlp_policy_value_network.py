import torch

from catan_rl.training.networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)


def test_single_observation():

    model = MLPPolicyValueNetwork(1143, 221)

    observation = torch.zeros(1143)

    policy_logits, value_logits = model(observation)

    assert policy_logits.shape == (221,)
    assert value_logits.shape == (4,)


def test_batch_observations():

    model = MLPPolicyValueNetwork(1143, 221)

    observations = torch.zeros(32, 1143)

    policy_logits, value_logits = model(observations)

    assert policy_logits.shape == (32, 221)
    assert value_logits.shape == (32, 4)


def test_value_probabilities():

    model = MLPPolicyValueNetwork(1143, 221)

    observations = torch.randn(32, 1143)

    _, value_logits = model(observations)

    probabilities = torch.softmax(
        value_logits,
        dim=-1,
    )

    assert torch.all(probabilities >= 0)
    assert torch.all(probabilities <= 1)

    assert torch.allclose(
        probabilities.sum(dim=-1),
        torch.ones(32),
    )


def test_gradient_propagation():

    model = MLPPolicyValueNetwork(1143, 221)

    observations = torch.randn(32, 1143)

    policy_logits, value_logits = model(observations)

    action_targets = torch.randint(0, 221, (32,))
    winner_targets = torch.randint(0, 4, (32,))

    policy_loss = torch.nn.functional.cross_entropy(
        policy_logits,
        action_targets,
    )

    value_loss = torch.nn.functional.cross_entropy(
        value_logits,
        winner_targets,
    )

    loss = policy_loss + value_loss

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()