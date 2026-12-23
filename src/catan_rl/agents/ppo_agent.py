import json
from pathlib import Path

import torch

from .agent import Agent

from ..game_core.actions.action import Action
from ..game_core.game_state import GameState

from ..training.encoding.action_encoder import ActionEncoder
from ..training.encoding.observation_encoder_factory import (
    create_observation_encoder,
)

from ..training.networks.actor_critic_factory import (
    create_actor_critic,
)
from ..training.networks.action_masking import mask_logits


class PPOAgent(Agent):

    def __init__(
        self,
        model_path: Path,
        seed: int | None = None,
    ) -> None:

        self.action_encoder = ActionEncoder()

        with (model_path / "metadata.json").open(
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        architecture = metadata.get(
            "architecture",
            "mlp",
        )

        self.observation_encoder = (
            create_observation_encoder(architecture)
        )

        if (
            metadata["observation_size"]
            != self.observation_encoder.SIZE
        ):
            raise ValueError(
                "Model observation size does not match encoder"
            )

        if metadata["action_count"] != self.action_encoder.size:
            raise ValueError(
                "Model action count does not match encoder"
            )

        self.network = create_actor_critic(
            observation_size=metadata["observation_size"],
            action_count=metadata["action_count"],
            model_config=metadata,
        )

        weights = torch.load(
            model_path / metadata["weights"],
            map_location="cpu",
            weights_only=True,
        )

        self.network.load_state_dict(weights)
        self.network.eval()

        self.generator = torch.Generator()

        if seed is not None:
            self.generator.manual_seed(seed)
        else:
            self.generator.seed()

    def choose_action(
        self,
        state: GameState,
        legal_actions: list[Action],
    ) -> Action:

        if not legal_actions:
            raise ValueError("No legal actions")

        if len(legal_actions) == 1:
            return legal_actions[0]

        observation = self.observation_encoder.encode(
            state,
            state.current_player_id,
        )

        mask = self.action_encoder.create_mask(
            legal_actions
        )

        observation_tensor = torch.tensor(
            observation,
            dtype=torch.float32,
        )

        mask_tensor = torch.tensor(
            mask,
            dtype=torch.bool,
        )

        with torch.inference_mode():

            logits, _ = self.network(
                observation_tensor
            )

            masked_logits = mask_logits(
                logits,
                mask_tensor,
            )

            probabilities = torch.softmax(
                masked_logits,
                dim=-1,
            )

            action_index = torch.multinomial(
                probabilities,
                num_samples=1,
                generator=self.generator,
            ).item()

        return self.action_encoder.decode(action_index)