from typing import Any

import torch

from ray.rllib.core import Columns
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.rl_module.apis import ValueFunctionAPI

from ..networks.mlp_actor_critic import MLPActorCritic
from ..networks.action_masking import mask_logits

from ..networks.gnn_actor_critic import GNNActorCritic
from ..encoding.graph_observation_encoder import (
    GraphObservationEncoder,
)

from ..networks.actor_critic_factory import (
    create_actor_critic,
)

class PPORLModule(TorchRLModule, ValueFunctionAPI):

    def setup(self) -> None:

        self.network = create_actor_critic(
            observation_size=(
                self.observation_space["observation"].shape[0]
            ),
            action_count=self.action_space.n,
            model_config=self.model_config,
        )

    def _forward(
        self,
        batch: dict[str, Any],
        **kwargs,
    ) -> dict[str, Any]:

        observation = batch[Columns.OBS]["observation"]

        action_mask = batch[Columns.OBS]["action_mask"]

        logits, _ = self.network(observation)

        masked_logits = mask_logits(
            logits,
            action_mask,
        )

        return {
            Columns.ACTION_DIST_INPUTS: masked_logits,
        }

    def compute_values(
        self,
        batch: dict[str, Any],
        embeddings: Any = None,
    ) -> torch.Tensor:

        observation = batch[Columns.OBS]["observation"]

        _, values = self.network(observation)

        return values