import torch

from torch import nn

from ..encoding.graph_topology import GraphTopology
from ..encoding.graph_observation_encoder import (
    GraphObservationEncoder,
)


class TransformerActorCritic(nn.Module):

    def __init__(
        self,
        hidden_size: int = 96,
        num_layers: int = 2,
        num_heads: int = 4,
        feedforward_size: int = 192,
        context_size: int = 256,
    ) -> None:

        super().__init__()

        self.hex_encoder = nn.Linear(
            GraphObservationEncoder.HEX_FEATURES,
            hidden_size,
        )

        self.vertex_encoder = nn.Linear(
            GraphObservationEncoder.VERTEX_FEATURES,
            hidden_size,
        )

        self.edge_encoder = nn.Linear(
            GraphObservationEncoder.EDGE_FEATURES,
            hidden_size,
        )

        self.global_encoder = nn.Sequential(
            nn.Linear(
                GraphObservationEncoder.GLOBAL_FEATURES,
                hidden_size,
            ),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        self.position_embedding = nn.Parameter(
            torch.empty(
                1,
                GraphTopology.NODE_COUNT + 1,
                hidden_size,
            )
        )

        nn.init.normal_(
            self.position_embedding,
            mean=0.0,
            std=0.02,
        )

        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=feedforward_size,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
            for _ in range(num_layers)
        ])

        self.context_encoder = nn.Sequential(
            nn.Linear(
                hidden_size * 4,
                context_size,
            ),
            nn.ReLU(),
        )

        actor_input_size = (
            hidden_size + context_size
        )

        self.vertex_actor = nn.Sequential(
            nn.Linear(actor_input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 2),
        )

        self.edge_actor = nn.Sequential(
            nn.Linear(actor_input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

        self.hex_actor = nn.Sequential(
            nn.Linear(actor_input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

        self.global_actor = nn.Linear(
            context_size,
            22,
        )

        self.critic = nn.Linear(
            context_size,
            1,
        )

    @staticmethod
    def _add_context(
        nodes: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:

        expanded_context = context.unsqueeze(-2).expand(
            *nodes.shape[:-1],
            context.shape[-1],
        )

        return torch.cat(
            (nodes, expanded_context),
            dim=-1,
        )

    def forward(
        self,
        observation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        batch_shape = observation.shape[:-1]

        observation = observation.reshape(
            -1,
            GraphObservationEncoder.SIZE,
        )

        (
            hex_features,
            vertex_features,
            edge_features,
            global_features,
        ) = torch.split(
            observation,
            [
                GraphObservationEncoder.HEX_SIZE,
                GraphObservationEncoder.VERTEX_SIZE,
                GraphObservationEncoder.EDGE_SIZE,
                GraphObservationEncoder.GLOBAL_FEATURES,
            ],
            dim=-1,
        )

        hex_nodes = torch.relu(
            self.hex_encoder(
                hex_features.unflatten(
                    -1,
                    (
                        GraphTopology.HEX_COUNT,
                        GraphObservationEncoder.HEX_FEATURES,
                    ),
                )
            )
        )

        vertex_nodes = torch.relu(
            self.vertex_encoder(
                vertex_features.unflatten(
                    -1,
                    (
                        GraphTopology.VERTEX_COUNT,
                        GraphObservationEncoder.VERTEX_FEATURES,
                    ),
                )
            )
        )

        edge_nodes = torch.relu(
            self.edge_encoder(
                edge_features.unflatten(
                    -1,
                    (
                        GraphTopology.EDGE_COUNT,
                        GraphObservationEncoder.EDGE_FEATURES,
                    ),
                )
            )
        )

        global_token = self.global_encoder(
            global_features
        ).unsqueeze(-2)

        tokens = torch.cat(
            (
                hex_nodes,
                vertex_nodes,
                edge_nodes,
                global_token,
            ),
            dim=-2,
        )

        tokens = (
            tokens + self.position_embedding
        )

        for layer in self.transformer_layers:

            tokens = layer(tokens)

        (
            hex_nodes,
            vertex_nodes,
            edge_nodes,
            global_token,
        ) = torch.split(
            tokens,
            [
                GraphTopology.HEX_COUNT,
                GraphTopology.VERTEX_COUNT,
                GraphTopology.EDGE_COUNT,
                1,
            ],
            dim=-2,
        )

        context = self.context_encoder(
            torch.cat(
                (
                    hex_nodes.mean(dim=-2),
                    vertex_nodes.mean(dim=-2),
                    edge_nodes.mean(dim=-2),
                    global_token.squeeze(-2),
                ),
                dim=-1,
            )
        )

        vertex_logits = self.vertex_actor(
            self._add_context(
                vertex_nodes,
                context,
            )
        )

        edge_logits = self.edge_actor(
            self._add_context(
                edge_nodes,
                context,
            )
        ).squeeze(-1)

        hex_logits = self.hex_actor(
            self._add_context(
                hex_nodes,
                context,
            )
        ).squeeze(-1)

        global_logits = self.global_actor(
            context
        )

        logits = torch.cat(
            (
                vertex_logits[..., 0],
                edge_logits,
                vertex_logits[..., 1],
                hex_logits,
                global_logits,
            ),
            dim=-1,
        )

        value = self.critic(context).squeeze(-1)

        return (
            logits.reshape(*batch_shape, 221),
            value.reshape(batch_shape),
        )