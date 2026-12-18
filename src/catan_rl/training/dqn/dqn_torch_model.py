import torch

from ray.rllib.algorithms.dqn.dqn_torch_model import (
    DQNTorchModel,
)

from ..networks.mlp_q_network import MLPQNetwork
from ..networks.action_masking import mask_logits


class CatanDQNTorchModel(DQNTorchModel):

    def __init__(
        self,
        obs_space,
        action_space,
        num_outputs,
        model_config,
        name,
        **kwargs,
    ) -> None:

        super().__init__(
            obs_space,
            action_space,
            num_outputs,
            model_config,
            name,
            **kwargs,
        )

        observation_space = getattr(
            obs_space,
            "original_space",
            obs_space,
        )

        observation_size = (
            observation_space["observation"].shape[0]
        )

        hidden_size = model_config.get(
            "custom_model_config",
            {},
        ).get("hidden_size", 256)

        self.network = MLPQNetwork(
            observation_size=observation_size,
            action_count=action_space.n,
            hidden_size=hidden_size,
        )

    def forward(
        self,
        input_dict,
        state,
        seq_lens,
    ):

        observation = input_dict["obs"]["observation"]

        action_mask = input_dict["obs"]["action_mask"]

        q_values = self.network(observation)

        masked_q_values = mask_logits(
            q_values,
            action_mask,
        )

        has_legal_actions = action_mask.bool().any(
            dim=-1,
            keepdim=True,
        )

        masked_q_values = torch.where(
            has_legal_actions,
            masked_q_values,
            torch.zeros_like(masked_q_values),
        )

        return masked_q_values, state