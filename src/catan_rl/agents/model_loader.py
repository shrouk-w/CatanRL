import json
from pathlib import Path

from .agent import Agent
from .ppo_agent import PPOAgent

from .dqn_agent import DQNAgent

from collections.abc import Callable

from .alphazero_agent import AlphaZeroAgent

MODEL_LOADERS: dict[
    str,
    Callable[[Path, int | None], Agent],
] = {
    "ppo": PPOAgent,
    "dqn": DQNAgent,
    "alphazero": AlphaZeroAgent.from_path,
}

def load_model_agent(
    model_path: Path,
    seed: int | None = None,
) -> Agent:

    metadata = json.loads(
        (model_path / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    algorithm = metadata["algorithm"]

    loader = MODEL_LOADERS.get(algorithm)

    if loader is None:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    return loader(model_path, seed)