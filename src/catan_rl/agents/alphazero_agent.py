import json
from pathlib import Path

import torch

from .agent import Agent

from ..game_core.actions.action import Action
from ..game_core.game_state import GameState
from ..game_core.config import GameConfig

from ..training.alphazero.mcts import MCTS

from ..training.alphazero.policy_value_evaluator import (
    PolicyValueEvaluator,
)

from ..training.networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)

from math import isfinite
from random import Random


class AlphaZeroAgent(Agent):

    def __init__(
        self,
        network: MLPPolicyValueNetwork,
        seed: int | None = None,
        num_simulations: int = 256,
        c_puct: float = 1.5,
        game_config: GameConfig | None = None,
    ) -> None:

        self.network = network

        self.game_config = (
            game_config
            if game_config is not None
            else GameConfig()
        )

        self.evaluator = PolicyValueEvaluator(
            self.network
        )

        self.mcts = MCTS(
            evaluator=self.evaluator,
            num_simulations=num_simulations,
            c_puct=c_puct,
            seed=seed,
        )

        self.rng = Random(seed)

    @classmethod
    def from_path(
        cls,
        model_path: Path,
        seed: int | None = None,
    ) -> "AlphaZeroAgent":

        with (model_path / "metadata.json").open(
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        network = MLPPolicyValueNetwork(
            observation_size=metadata["observation_size"],
            action_count=metadata["action_count"],
            hidden_size=metadata["hidden_size"],
        )

        weights = torch.load(
            model_path / metadata["weights"],
            map_location="cpu",
            weights_only=True,
        )

        network.load_state_dict(weights)

        return cls(
            network=network,
            seed=seed,
            num_simulations=metadata.get(
                "num_simulations",
                128,
            ),
            c_puct=metadata.get(
                "c_puct",
                1.5,
            ),
        )

    def search_policy(
        self,
        state: GameState,
        legal_actions: list[Action],
        *,
        add_root_noise: bool = False,
    ) -> dict[Action, float]:

        if not legal_actions:
            raise ValueError("No legal actions")

        if len(legal_actions) == 1:

            return {
                legal_actions[0]: 1.0,
            }

        root = self.mcts.search(
            state,
            config=self.game_config,
            add_root_noise=add_root_noise,
        )

        total_visits = sum(
            root.children[action].visit_count
            for action in legal_actions
        )

        if total_visits == 0:
            raise ValueError("No visited actions")

        return {
            action: (
                root.children[action].visit_count
                / total_visits
            )
            for action in legal_actions
        }

    def choose_action(
        self,
        state: GameState,
        legal_actions: list[Action],
    ) -> Action:

        policy = self.search_policy(
            state,
            legal_actions,
        )

        return max(
            policy,
            key=lambda action: policy[action],
        )

    def choose_training_action(
        self,
        state: GameState,
        legal_actions: list[Action],
        temperature: float = 1.0,
    ) -> tuple[Action, dict[Action, float]]:

        if not isfinite(temperature) or temperature < 0:
            raise ValueError("Invalid temperature")

        policy = self.search_policy(
            state,
            legal_actions,
            add_root_noise=True,
        )

        if temperature == 0:

            action = max(
                policy,
                key=lambda action: policy[action],
            )

        else:

            actions = list(policy)

            max_probability = max(policy.values())

            weights = [
                (policy[action] / max_probability)
                ** (1.0 / temperature)
                for action in actions
            ]

            action = self.rng.choices(
                population=actions,
                weights=weights,
                k=1,
            )[0]

        return action, policy