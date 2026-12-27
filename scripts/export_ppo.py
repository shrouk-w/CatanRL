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

    architecture = module.model_config.get(
        "architecture",
        "mlp",
    )

    metadata = {
        "name": output_directory.name,
        "algorithm": "ppo",
        "architecture": architecture,
        "weights": "weights.pt",

        "observation_size": int(
            module.observation_space["observation"].shape[0]
        ),

        "action_count": int(
            module.action_space.n
        ),

        "source_checkpoint": checkpoint_path.name,
    }

    if architecture == "mlp":

        metadata["hidden_size"] = int(
            module.model_config.get(
                "hidden_size", 256
            )
        )

    elif architecture == "gnn":

        metadata.update({
            "hidden_size": int(
                module.model_config.get(
                    "hidden_size", 128
                )
            ),

            "num_layers": int(
                module.model_config.get(
                    "num_layers", 3
                )
            ),

            "context_size": int(
                module.model_config.get(
                    "context_size", 256
                )
            ),
        })

    elif architecture == "transformer":

        metadata.update({
            "hidden_size": int(
                module.model_config.get(
                    "hidden_size", 96
                )
            ),

            "num_layers": int(
                module.model_config.get(
                    "num_layers", 2
                )
            ),

            "num_heads": int(
                module.model_config.get(
                    "num_heads", 4
                )
            ),

            "feedforward_size": int(
                module.model_config.get(
                    "feedforward_size", 192
                )
            ),

            "context_size": int(
                module.model_config.get(
                    "context_size", 256
                )
            ),
        })

    else:

        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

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