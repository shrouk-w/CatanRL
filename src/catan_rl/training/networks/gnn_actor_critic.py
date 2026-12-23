import torch

from torch import nn

from ...game_core.board.board_generator import (
    BoardGenerator,
)

from ..encoding.graph_topology import GraphTopology

from ..encoding.graph_observation_encoder import (
    GraphObservationEncoder,
)

from .graph_message_passing import GraphMessagePassing


class GNNActorCritic(nn.Module):

    def __init__(
        self,
        hidden_size: int = 128,
        num_layers: int = 3,
        context_size: int = 256,
    ) -> None:

        super().__init__()

        encoder = GraphObservationEncoder

        self.hex_encoder = nn.Linear(
            encoder.HEX_FEATURES,
            hidden_size,
        )

        self.vertex_encoder = nn.Linear(
            encoder.VERTEX_FEATURES,
            hidden_size,
        )

        self.edge_encoder = nn.Linear(
            encoder.EDGE_FEATURES,
            hidden_size,
        )

        self.message_passing = nn.ModuleList([
            GraphMessagePassing(hidden_size)
            for _ in range(num_layers)
        ])

        self.global_encoder = nn.Sequential(
            nn.Linear(
                encoder.GLOBAL_FEATURES,
                hidden_size,
            ),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        self.context_encoder = nn.Sequential(
            nn.Linear(hidden_size * 4, context_size),
            nn.ReLU(),
        )

        actor_input_size = hidden_size + context_size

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

        self.register_buffer(
            "adjacency",
            self._create_adjacency(),
            persistent=False,
        )

    @staticmethod
    def _create_adjacency() -> torch.Tensor:

        topology = BoardGenerator().generate_topology()

        graph = GraphTopology.from_topology(topology)

        adjacency = torch.zeros(
            graph.NODE_COUNT,
            graph.NODE_COUNT,
        )

        for source, target in graph.connections:

            adjacency[target, source] = 1.0

        degrees = adjacency.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(1.0)

        return adjacency / degrees

    @staticmethod
    def _add_context(
        nodes: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:

        context = context.unsqueeze(-2).expand(
            *nodes.shape[:-1],
            context.shape[-1],
        )

        return torch.cat(
            (nodes, context),
            dim=-1,
        )

    def forward(
        self,
        observation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        encoder = GraphObservationEncoder
        graph = GraphTopology

        hexes, vertices, edges, global_features = (
            torch.split(
                observation,
                [
                    encoder.HEX_SIZE,
                    encoder.VERTEX_SIZE,
                    encoder.EDGE_SIZE,
                    encoder.GLOBAL_FEATURES,
                ],
                dim=-1,
            )
        )

        hexes = hexes.unflatten(
            -1,
            (graph.HEX_COUNT, encoder.HEX_FEATURES),
        )

        vertices = vertices.unflatten(
            -1,
            (graph.VERTEX_COUNT, encoder.VERTEX_FEATURES),
        )

        edges = edges.unflatten(
            -1,
            (graph.EDGE_COUNT, encoder.EDGE_FEATURES),
        )

        nodes = torch.cat(
            (
                torch.relu(self.hex_encoder(hexes)),
                torch.relu(self.vertex_encoder(vertices)),
                torch.relu(self.edge_encoder(edges)),
            ),
            dim=-2,
        )

        for layer in self.message_passing:

            nodes = layer(
                nodes,
                self.adjacency,
            )

        hexes, vertices, edges = torch.split(
            nodes,
            [
                graph.HEX_COUNT,
                graph.VERTEX_COUNT,
                graph.EDGE_COUNT,
            ],
            dim=-2,
        )

        global_features = self.global_encoder(
            global_features
        )

        context = self.context_encoder(
            torch.cat(
                (
                    hexes.mean(dim=-2),
                    vertices.mean(dim=-2),
                    edges.mean(dim=-2),
                    global_features,
                ),
                dim=-1,
            )
        )

        vertex_logits = self.vertex_actor(
            self._add_context(vertices, context)
        )

        edge_logits = self.edge_actor(
            self._add_context(edges, context)
        ).squeeze(-1)

        hex_logits = self.hex_actor(
            self._add_context(hexes, context)
        ).squeeze(-1)

        global_logits = self.global_actor(context)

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

        return logits, value