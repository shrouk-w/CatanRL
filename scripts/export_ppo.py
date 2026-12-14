import argparse
import json
from pathlib import Path

import torch

from ray.rllib.core.rl_module.rl_module import RLModule


def export_model(
    checkpoint_path: Path,
    output_directory: Path,
) -> None:

    module_path = (
        checkpoint_path
        / "learner_group"
        / "learner"
        / "rl_module"
        / "shared_policy"
    )

    module = RLModule.from_checkpoint(
        str(module_path.resolve())
    )

    network = module.network.cpu()
    network.eval()

    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    weights_path = output_directory / "weights.pt"

    torch.save(
        network.state_dict(),
        weights_path,
    )

    metadata = {
        "name": output_directory.name,
        "algorithm": "ppo",
        "architecture": "mlp",
        "weights": "weights.pt",
        "observation_size": int(
            network.encoder[0].in_features
        ),
        "hidden_size": int(
            network.encoder[0].out_features
        ),
        "action_count": int(
            network.actor.out_features
        ),
        "source_checkpoint": checkpoint_path.name,
    }

    metadata_path = output_directory / "metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"Model exported to: {output_directory}")
    print(f"Weights: {weights_path}")
    print(f"Metadata: {metadata_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    export_model(
        args.checkpoint,
        args.output,
    )


if __name__ == "__main__":
    main()