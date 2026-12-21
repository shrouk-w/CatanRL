import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ...game_core.ids import PlayerId

from ..networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)

from .trainer import AlphaZeroTrainer
from .replay_buffer import ReplayBuffer
from .self_play import TrainingSample


def serialize_replay_buffer(
    buffer: ReplayBuffer,
) -> dict:

    samples = buffer.samples

    data = None

    if samples:

        data = {
            "observations": torch.from_numpy(
                np.stack([
                    sample.observation
                    for sample in samples
                ])
            ),

            "action_masks": torch.from_numpy(
                np.stack([
                    sample.action_mask
                    for sample in samples
                ])
            ),

            "policy_targets": torch.from_numpy(
                np.stack([
                    sample.policy_target
                    for sample in samples
                ])
            ),

            "player_ids": torch.tensor([
                int(sample.player_id)
                for sample in samples
            ]),

            "winner_indices": torch.tensor([
                sample.winner_index
                if sample.winner_index is not None
                else -1
                for sample in samples
            ]),
        }

    return {
        "capacity": buffer.capacity,
        "next_index": buffer.next_index,
        "rng_state": buffer.rng.getstate(),
        "data": data,
    }


def restore_replay_buffer(
    buffer: ReplayBuffer,
    state: dict,
) -> None:

    if buffer.capacity != state["capacity"]:

        raise ValueError(
            "Replay buffer capacity has changed"
        )

    buffer.samples = []

    data = state["data"]

    if data is not None:

        observations = data["observations"].numpy()
        action_masks = data["action_masks"].numpy()
        policy_targets = data["policy_targets"].numpy()

        player_ids = data["player_ids"].tolist()

        winner_indices = data["winner_indices"].tolist()

        for i in range(len(player_ids)):

            winner_index = winner_indices[i]

            buffer.samples.append(
                TrainingSample(
                    observation=observations[i].copy(),
                    action_mask=action_masks[i].copy(),
                    policy_target=policy_targets[i].copy(),
                    player_id=PlayerId(player_ids[i]),
                    winner_index=(
                        winner_index
                        if winner_index >= 0
                        else None
                    ),
                )
            )

    buffer.next_index = state["next_index"]

    buffer.rng.setstate(state["rng_state"])


def save_checkpoint(
    directory: Path,
    trainer: AlphaZeroTrainer,
    replay_buffer: ReplayBuffer,
    progress: dict[str, int | float],
    *,
    run_state: dict | None = None,
) -> None:

    state = {
        "network": trainer.network.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "replay_buffer": serialize_replay_buffer(
            replay_buffer
        ),
        "progress": progress,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state(trainer.device)
            if trainer.device.type == "cuda"
            else None
        ),
    }

    if run_state is not None:
        state["run_state"] = run_state

    write_checkpoint(directory, state)


def write_checkpoint(directory: Path, state: dict) -> None:

    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise ValueError(f"Checkpoint already exists: {directory}")

    with TemporaryDirectory(
        dir=directory.parent
    ) as temporary_directory:

        temporary_path = Path(temporary_directory)

        torch.save(
            state,
            temporary_path / "training.pt",
        )

        temporary_path.rename(directory)


def load_checkpoint(
    directory: Path,
    trainer: AlphaZeroTrainer,
    replay_buffer: ReplayBuffer,
) -> dict[str, int | float]:

    return restore_checkpoint(read_checkpoint(directory), trainer, replay_buffer)


def read_checkpoint(directory: Path) -> dict:

    return torch.load(
        directory / "training.pt",
        map_location="cpu",
        weights_only=True,
    )


def restore_checkpoint(
    state: dict, trainer: AlphaZeroTrainer, replay_buffer: ReplayBuffer
) -> dict[str, int | float]:

    trainer.network.load_state_dict(
        state["network"]
    )

    trainer.optimizer.load_state_dict(
        state["optimizer"]
    )

    restore_replay_buffer(
        replay_buffer,
        state["replay_buffer"],
    )

    torch.set_rng_state(
        state["torch_rng"]
    )

    if (
        trainer.device.type == "cuda"
        and state["cuda_rng"] is not None
    ):

        torch.cuda.set_rng_state(
            state["cuda_rng"],
            device=trainer.device,
        )

    return state["progress"]


def export_model(
    network: MLPPolicyValueNetwork,
    output_directory: Path,
    source_checkpoint: str,
    num_simulations: int = 256,
    c_puct: float = 1.5,
) -> None:

    input_layer = network.encoder[0]

    if not isinstance(input_layer, torch.nn.Linear):
        raise ValueError("Expected linear input layer")

    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    weights = {
        name: parameter.detach().cpu()
        for name, parameter
        in network.state_dict().items()
    }

    torch.save(
        weights,
        output_directory / "weights.pt",
    )

    metadata = {
        "name": output_directory.name,
        "algorithm": "alphazero",
        "architecture": "mlp",
        "weights": "weights.pt",
        "observation_size": input_layer.in_features,
        "hidden_size": input_layer.out_features,
        "action_count": network.policy_head.out_features,
        "num_simulations": num_simulations,
        "c_puct": c_puct,
        "source_checkpoint": source_checkpoint,
    }

    with (output_directory / "metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metadata, file, indent=4)