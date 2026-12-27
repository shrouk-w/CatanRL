from .mlp_actor_critic import MLPActorCritic
from .gnn_actor_critic import GNNActorCritic

from ..encoding.graph_observation_encoder import (
    GraphObservationEncoder,
)

from .transformer_actor_critic import (
    TransformerActorCritic,
)

def create_actor_critic(
    observation_size: int,
    action_count: int,
    model_config: dict,
) -> MLPActorCritic | GNNActorCritic | TransformerActorCritic:

    architecture = model_config.get(
        "architecture",
        "mlp",
    )

    if architecture == "mlp":

        return MLPActorCritic(
            observation_size=observation_size,
            action_count=action_count,
            hidden_size=model_config.get(
                "hidden_size", 256
            ),
        )

    if architecture == "gnn":

        if observation_size != GraphObservationEncoder.SIZE:
            raise ValueError(
                "Invalid GNN observation size"
            )

        if action_count != 221:
            raise ValueError(
                "Invalid GNN action count"
            )

        return GNNActorCritic(
            hidden_size=model_config.get(
                "hidden_size", 128
            ),
            num_layers=model_config.get(
                "num_layers", 3
            ),
            context_size=model_config.get(
                "context_size", 256
            ),
        )

    if architecture == "transformer":

        if observation_size != GraphObservationEncoder.SIZE:

            raise ValueError(
                "Invalid Transformer observation size"
            )

        if action_count != 221:

            raise ValueError(
                "Invalid Transformer action count"
            )

        return TransformerActorCritic(
            hidden_size=model_config.get(
                "hidden_size", 96
            ),
            num_layers=model_config.get(
                "num_layers", 2
            ),
            num_heads=model_config.get(
                "num_heads", 4
            ),
            feedforward_size=model_config.get(
                "feedforward_size", 192
            ),
            context_size=model_config.get(
                "context_size", 256
            ),
        )

    raise ValueError(
        f"Unsupported architecture: {architecture}"
    )