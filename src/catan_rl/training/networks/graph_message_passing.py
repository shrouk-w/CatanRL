import torch

from torch import nn


class GraphMessagePassing(nn.Module):

    def __init__(
        self,
        hidden_size: int,
    ) -> None:

        super().__init__()

        self.linear = nn.Linear(
            hidden_size * 2,
            hidden_size,
        )

        self.activation = nn.ReLU()

    def forward(
        self,
        nodes: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:

        neighbors = torch.matmul(
            adjacency,
            nodes,
        )

        features = torch.cat(
            (nodes, neighbors),
            dim=-1,
        )

        return self.activation(
            self.linear(features)
        )