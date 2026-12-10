import torch
from torch import nn


class MLPActorCritic(nn.Module):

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

        self.actor = nn.Linear(
            hidden_size,
            action_count,
        )

        self.critic = nn.Linear(
            hidden_size,
            1,
        )

    def forward(
        self,
        observation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        features = self.encoder(observation)

        logits = self.actor(features)

        value = self.critic(features).squeeze(-1)

        return logits, value