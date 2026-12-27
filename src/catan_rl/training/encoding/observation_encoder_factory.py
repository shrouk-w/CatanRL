from .mlp_observation_encoder import MLPObservationEncoder
from .graph_observation_encoder import GraphObservationEncoder


def create_observation_encoder(
    architecture: str = "mlp",
) -> MLPObservationEncoder | GraphObservationEncoder:

    if architecture == "mlp":
        return MLPObservationEncoder()

    if architecture in ("gnn", "transformer"):
        return GraphObservationEncoder()

    raise ValueError(
        f"Unsupported architecture: {architecture}"
    )