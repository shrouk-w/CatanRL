import json
from pathlib import Path

import torch

from .agent import Agent

from ..game_core.actions.action import Action
from ..game_core.game_state import GameState

from ..training.encoding.action_encoder import ActionEncoder
from ..training.encoding.mlp_observation_encoder import (
    MLPObservationEncoder,
)
from ..training.networks.mlp_q_network import MLPQNetwork
from ..training.networks.action_masking import mask_logits


class DQNAgent(Agent):

    def __init__(
        self,
        model_path: Path,
        seed: int | None = None,
    ) -> None:

        self.action_encoder = ActionEncoder()
        self.observation_encoder = MLPObservationEncoder()

        with (model_path / "metadata.json").open(
            encoding="utf-8"
        ) as file:
            metadata = json.load(file)

        self.network = MLPQNetwork(
            observation_size=metadata["observation_size"],
            action_count=metadata["action_count"],
            hidden_size=metadata["hidden_size"],
        )

        weights = torch.load(
            model_path / metadata["weights"],
            map_location="cpu",
            weights_only=True,
        )

        self.network.load_state_dict(weights)
        self.network.eval()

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

            q_values = self.network(
                observation_tensor
            )

            masked_q_values = mask_logits(
                q_values,
                mask_tensor,
            )

            action_index = torch.argmax(
                masked_q_values
            ).item()

        return self.action_encoder.decode(action_index)