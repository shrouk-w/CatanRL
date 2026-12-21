import faulthandler

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from itertools import repeat
from io import BytesIO
from pathlib import Path

import torch

from ...game_core.config import GameConfig

from ..networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)

from .self_play import (
    SelfPlayGenerator,
    SelfPlayResult,
)


def initialize_worker() -> None:

    faulthandler.enable()
    torch.set_num_threads(1)


def generate_episode(
    seed: int,
    weights: bytes,
    network_shape: tuple[int, int, int],
    settings: dict,
) -> SelfPlayResult:

    observation_size, action_count, hidden_size = (
        network_shape
    )

    network = MLPPolicyValueNetwork(
        observation_size=observation_size,
        action_count=action_count,
        hidden_size=hidden_size,
    )

    state_dict = torch.load(
        BytesIO(weights),
        map_location="cpu",
        weights_only=True,
    )

    network.load_state_dict(state_dict)
    network.eval()

    generator = SelfPlayGenerator(
        network=network,
        **settings,
    )

    return generator.generate(seed)


class ParallelSelfPlay:

    def __init__(
        self,
        workers: int = 16,
        history_directory: Path | None = None,
        num_simulations: int = 256,
        c_puct: float = 1.5,
        temperature: float = 1.0,
        max_actions: int = 2000,
        game_config: GameConfig | None = None,
    ) -> None:

        if workers <= 0:
            raise ValueError(
                "Number of workers must be positive"
            )

        self.settings = {
            "history_directory": history_directory,
            "num_simulations": num_simulations,
            "c_puct": c_puct,
            "temperature": temperature,
            "max_actions": max_actions,
            "game_config": game_config,
        }

        self.executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=initialize_worker,
        )

    def generate(
        self,
        network: MLPPolicyValueNetwork,
        seeds: list[int],
    ) -> list[SelfPlayResult]:

        if not seeds:
            return []

        input_layer = network.encoder[0]

        if not isinstance(input_layer, torch.nn.Linear):
            raise ValueError("Expected linear input layer")

        network_shape = (
            input_layer.in_features,
            network.policy_head.out_features,
            input_layer.out_features,
        )

        state_dict = {
            name: parameter.detach().cpu()
            for name, parameter
            in network.state_dict().items()
        }

        buffer = BytesIO()

        torch.save(
            state_dict,
            buffer,
        )

        weights = buffer.getvalue()

        results = self.executor.map(
            generate_episode,
            seeds,
            repeat(weights),
            repeat(network_shape),
            repeat(self.settings),
            chunksize=1,
        )

        return list(results)

    def close(self) -> None:

        self.executor.shutdown(wait=True)

    def __enter__(self) -> "ParallelSelfPlay":

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:

        self.close()