import torch
from torch import nn


class MLPQNetwork(nn.Module):

    def __init__(
        self,
        observation_size: int,
        action_count: int,
        hidden_size: int = 256,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(
        self,
        observation: torch.Tensor,
    ) -> torch.Tensor:

        return self.network(observation)