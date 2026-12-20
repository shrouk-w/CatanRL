import numpy as np
import torch

from catan_rl.agents.alphazero_agent import (
    AlphaZeroAgent,
)

from catan_rl.agents.model_loader import (
    load_model_agent,
)

from catan_rl.game_core.ids import PlayerId

from catan_rl.training.alphazero.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    export_model,
)

from catan_rl.training.alphazero.replay_buffer import (
    ReplayBuffer,
)

from catan_rl.training.alphazero.trainer import (
    AlphaZeroTrainer,
)

from catan_rl.training.alphazero.self_play import (
    TrainingSample,
)

from catan_rl.training.networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)


def create_sample(winner_index):

    return TrainingSample(
        observation=np.ones(
            1143,
            dtype=np.float32,
        ),
        action_mask=np.ones(
            221,
            dtype=np.bool_,
        ),
        policy_target=np.full(
            221,
            1.0 / 221,
            dtype=np.float32,
        ),
        player_id=PlayerId(0),
        winner_index=winner_index,
    )


def test_checkpoint_roundtrip(tmp_path):

    network = MLPPolicyValueNetwork(
        1143,
        221,
        hidden_size=16,
    )

    trainer = AlphaZeroTrainer(network)

    buffer = ReplayBuffer(
        capacity=3,
        seed=42,
    )

    buffer.extend([
        create_sample(0),
        create_sample(1),
        create_sample(None),
        create_sample(2),
    ])

    trainer.train_batch(buffer.sample(2))

    checkpoint = tmp_path / "iteration_000001"

    progress = {
        "iteration": 1,
        "environment_steps": 100,
        "gradient_updates": 1,
        "total_time": 10.0,
    }

    save_checkpoint(
        checkpoint,
        trainer,
        buffer,
        progress,
    )

    restored_network = MLPPolicyValueNetwork(
        1143,
        221,
        hidden_size=16,
    )

    restored_trainer = AlphaZeroTrainer(
        restored_network
    )

    restored_buffer = ReplayBuffer(
        capacity=3,
        seed=123,
    )

    restored_progress = load_checkpoint(
        checkpoint,
        restored_trainer,
        restored_buffer,
    )

    assert restored_progress == progress

    assert len(restored_buffer) == len(buffer)

    assert (
        restored_buffer.next_index
        == buffer.next_index
    )

    assert (
        restored_buffer.rng.getstate()
        == buffer.rng.getstate()
    )

    for original, restored in zip(
        buffer.samples,
        restored_buffer.samples,
    ):

        assert original.winner_index == restored.winner_index

        assert np.array_equal(
            original.observation,
            restored.observation,
        )

        assert np.array_equal(
            original.action_mask,
            restored.action_mask,
        )

        assert np.array_equal(
            original.policy_target,
            restored.policy_target,
        )

    for original, restored in zip(
        network.parameters(),
        restored_network.parameters(),
    ):

        assert torch.equal(original, restored)

    original_optimizer = (
        trainer.optimizer.state_dict()
    )

    restored_optimizer = (
        restored_trainer.optimizer.state_dict()
    )

    for key, original_state in (
        original_optimizer["state"].items()
    ):

        restored_state = (
            restored_optimizer["state"][key]
        )

        for name, value in original_state.items():

            if torch.is_tensor(value):

                assert torch.equal(
                    value,
                    restored_state[name],
                )

            else:

                assert value == restored_state[name]


def test_export_model(tmp_path):

    network = MLPPolicyValueNetwork(
        1143,
        221,
        hidden_size=16,
    )

    directory = tmp_path / "alphazero_test"

    export_model(
        network=network,
        output_directory=directory,
        source_checkpoint="iteration_000001",
        num_simulations=256,
    )

    agent = load_model_agent(
        model_path=directory,
        seed=42,
    )

    assert isinstance(agent, AlphaZeroAgent)

    assert agent.mcts.num_simulations == 256

    for original, loaded in zip(
        network.parameters(),
        agent.network.parameters(),
    ):

        assert torch.equal(original, loaded)