import json
from pathlib import Path

import torch

from catan_rl.training.networks.mlp_q_network import (
    MLPQNetwork,
)


def export_model(
    network: MLPQNetwork,
    output_directory: Path,
    source_checkpoint: str,
) -> None:

    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    weights = {
        name: parameter.detach().cpu()
        for name, parameter in network.state_dict().items()
    }

    torch.save(
        weights,
        output_directory / "weights.pt",
    )

    metadata = {
        "name": output_directory.name,
        "algorithm": "dqn",
        "architecture": "mlp",
        "weights": "weights.pt",
        "observation_size": int(network.network[0].in_features),
        "hidden_size": int(network.network[0].out_features),
        "action_count": int(network.network[-1].out_features),
        "source_checkpoint": source_checkpoint,
    }

    with (output_directory / "metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print(f"Model exported to: {output_directory}")