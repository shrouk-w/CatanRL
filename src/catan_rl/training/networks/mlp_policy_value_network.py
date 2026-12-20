import torch
from torch import nn


class MLPPolicyValueNetwork(nn.Module):

    PLAYER_COUNT = 4

    def __init__(
        self,
        observation_size: int,
        action_count: int,
        hidden_size: int = 256,
    ) -> None:
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        self.policy_head = nn.Linear(
            hidden_size,
            action_count,
        )

        self.value_head = nn.Linear(
            hidden_size,
            self.PLAYER_COUNT,
        )

    def forward(
        self,
        observation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        features = self.encoder(observation)

        policy_logits = self.policy_head(features)

        value_logits = self.value_head(features)

        return policy_logits, value_logits