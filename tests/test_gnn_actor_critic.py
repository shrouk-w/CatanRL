import torch

from catan_rl.game_core.ids import PlayerId

from catan_rl.training.encoding.graph_observation_encoder import (
    GraphObservationEncoder,
)

from catan_rl.training.networks.gnn_actor_critic import (
    GNNActorCritic,
)

from catan_rl.training.networks.graph_message_passing import (
    GraphMessagePassing,
)


def test_single_observation(game):

    network = GNNActorCritic()

    observation = torch.tensor(
        GraphObservationEncoder().encode(
            game.state,
            PlayerId(0),
        ),
        dtype=torch.float32,
    )

    logits, value = network(observation)

    assert logits.shape == (221,)
    assert value.shape == ()


def test_batch_observation():

    network = GNNActorCritic()

    observations = torch.rand(
        16,
        GraphObservationEncoder.SIZE,
    )

    logits, values = network(observations)

    assert logits.shape == (16, 221)
    assert values.shape == (16,)


def test_adjacency():

    network = GNNActorCritic()

    adjacency = network.adjacency

    assert adjacency.shape == (145, 145)

    assert torch.count_nonzero(adjacency) == 744

    assert torch.allclose(
        adjacency.sum(dim=-1),
        torch.ones(145),
    )


def test_message_passing():

    layer = GraphMessagePassing(hidden_size=1)

    with torch.no_grad():

        layer.linear.weight.copy_(
            torch.tensor([[0.0, 1.0]])
        )

        layer.linear.bias.zero_()

    nodes = torch.tensor([
        [2.0],
        [4.0],
        [8.0],
    ])

    adjacency = torch.tensor([
        [0.0, 1.0, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 1.0, 0.0],
    ])

    result = layer(nodes, adjacency)

    expected = torch.tensor([
        [4.0],
        [5.0],
        [4.0],
    ])

    assert torch.allclose(result, expected)


def test_gradients():

    network = GNNActorCritic()

    observations = torch.rand(
        4,
        GraphObservationEncoder.SIZE,
    )

    logits, values = network(observations)

    loss = logits.square().mean() + values.square().mean()

    loss.backward()

    for parameter in network.parameters():

        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_parameter_count():

    network = GNNActorCritic()

    parameters = sum(
        parameter.numel()
        for parameter in network.parameters()
        if parameter.requires_grad
    )

    assert parameters == 414235