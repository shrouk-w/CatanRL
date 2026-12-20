import numpy as np
import pytest
import torch

from catan_rl.game_core.ids import PlayerId

from catan_rl.training.alphazero.self_play import (
    TrainingSample,
)

from catan_rl.training.alphazero.replay_buffer import (
    ReplayBuffer,
)

from catan_rl.training.alphazero.trainer import (
    AlphaZeroTrainer,
)

from catan_rl.training.networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)


def create_sample(
    marker: float = 1.0,
    winner_index: int | None = 0,
):

    observation = np.full(
        1143,
        marker,
        dtype=np.float32,
    )

    action_mask = np.zeros(221, dtype=np.bool_)

    action_mask[:3] = True

    policy_target = np.zeros(
        221,
        dtype=np.float32,
    )

    policy_target[:3] = [0.7, 0.2, 0.1]

    return TrainingSample(
        observation=observation,
        action_mask=action_mask,
        policy_target=policy_target,
        player_id=PlayerId(0),
        winner_index=winner_index,
    )


def test_replay_buffer_capacity():

    buffer = ReplayBuffer(
        capacity=3,
        seed=42,
    )

    for i in range(5):

        buffer.add(
            create_sample(marker=float(i))
        )

    assert len(buffer) == 3

    assert {
        sample.observation[0]
        for sample in buffer.samples
    } == {2.0, 3.0, 4.0}


def test_replay_buffer_sampling():

    buffer = ReplayBuffer(
        capacity=10,
        seed=42,
    )

    buffer.extend([
        create_sample(marker=float(i))
        for i in range(10)
    ])

    batch = buffer.sample(4)

    assert len(batch) == 4

    assert len({
        sample.observation[0]
        for sample in batch
    }) == 4


def test_replay_buffer_insufficient_samples():

    buffer = ReplayBuffer(capacity=10)

    buffer.add(create_sample())

    with pytest.raises(ValueError):

        buffer.sample(2)


def test_training_updates_parameters():

    network = MLPPolicyValueNetwork(
        1143,
        221,
        hidden_size=16,
    )

    trainer = AlphaZeroTrainer(network)

    before = {
        name: parameter.detach().clone()
        for name, parameter in network.named_parameters()
    }

    metrics = trainer.train_batch([
        create_sample(winner_index=i)
        for i in range(4)
    ])

    assert all(
        np.isfinite(value)
        for value in metrics.values()
    )

    assert metrics["value_samples"] == 4

    for prefix in (
        "encoder",
        "policy_head",
        "value_head",
    ):

        assert any(
            not torch.equal(
                before[name],
                parameter,
            )
            for name, parameter in network.named_parameters()
            if name.startswith(prefix)
        )


def test_training_only_truncated_games():

    network = MLPPolicyValueNetwork(
        1143,
        221,
        hidden_size=16,
    )

    trainer = AlphaZeroTrainer(network)

    before = network.value_head.weight.detach().clone()

    metrics = trainer.train_batch([
        create_sample(winner_index=None)
        for _ in range(4)
    ])

    assert metrics["value_samples"] == 0

    assert metrics["value_loss"] == 0.0

    assert np.isfinite(metrics["total_loss"])

    assert torch.equal(
        before,
        network.value_head.weight,
    )


def test_training_mixed_batch():

    network = MLPPolicyValueNetwork(
        1143,
        221,
        hidden_size=16,
    )

    trainer = AlphaZeroTrainer(network)

    metrics = trainer.train_batch([
        create_sample(winner_index=0),
        create_sample(winner_index=None),
        create_sample(winner_index=2),
        create_sample(winner_index=None),
    ])

    assert metrics["value_samples"] == 2

    assert np.isfinite(metrics["policy_loss"])
    assert np.isfinite(metrics["value_loss"])
    assert np.isfinite(metrics["total_loss"])