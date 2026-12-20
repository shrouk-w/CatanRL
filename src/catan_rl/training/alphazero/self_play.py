from dataclasses import dataclass
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from ...agents.agent import Agent
from ...agents.alphazero_agent import AlphaZeroAgent
from ...agents.random_agent import RandomAgent
from ...agents.model_loader import load_model_agent

from ...agents.heuristic.heuristic_agent import (
    HeuristicAgent,
)

from ...agents.heuristic.strategy import (
    BALANCED,
    EXPANSION,
    CITY,
)

from ...game_core.game import Game
from ...game_core.config import GameConfig
from ...game_core.enums import GamePhase
from ...game_core.ids import PlayerId

from ..encoding.action_encoder import ActionEncoder

from ..encoding.mlp_observation_encoder import (
    MLPObservationEncoder,
)

from ..encoding.observation_features import (
    ObservationFeatures,
)

from ..networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)

from ..self_play.opponent_sampler import (
    OpponentSampler,
    OpponentType,
)

from ..self_play.historical_pool import HistoricalPool

from ..simulation.game_result import GameResult


@dataclass(slots=True)
class TrainingSample:

    observation: np.ndarray
    action_mask: np.ndarray
    policy_target: np.ndarray
    player_id: PlayerId

    winner_index: int | None = None


@dataclass(slots=True)
class SelfPlayResult:

    samples: list[TrainingSample]
    game_result: GameResult
    lineup: tuple[OpponentType, ...]


class SelfPlayGenerator:

    HEURISTICS = {
        OpponentType.BALANCED: BALANCED,
        OpponentType.EXPANSION: EXPANSION,
        OpponentType.CITY: CITY,
    }

    def __init__(
        self,
        network: MLPPolicyValueNetwork,
        history_directory: Path | None = None,
        num_simulations: int = 256,
        c_puct: float = 1.5,
        temperature: float = 1.0,
        max_actions: int = 10000,
        game_config: GameConfig | None = None,
    ) -> None:

        if max_actions <= 0:
            raise ValueError(
                "Max actions must be positive"
            )

        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temperature = temperature
        self.max_actions = max_actions

        self.game_config = (
            game_config
            if game_config is not None
            else GameConfig()
        )

        self.historical_pool = (
            HistoricalPool(history_directory)
            if history_directory is not None
            else None
        )

        self.action_encoder = ActionEncoder()

        self.observation_encoder = (
            MLPObservationEncoder()
        )

    def generate(
        self,
        seed: int,
    ) -> SelfPlayResult:

        start_time = perf_counter()

        self.network.eval()

        rng = Random(seed)

        sampler = OpponentSampler(
            seed=rng.randrange(2**32)
        )

        if self.historical_pool is not None:

            self.historical_pool.refresh()

        history_available = (
            self.historical_pool is not None
            and self.historical_pool.available
        )

        lineup = sampler.sample(history_available)

        agents = tuple(
            self._create_agent(opponent_type, rng)
            for opponent_type in lineup
        )

        game = Game(
            seed=seed,
            config=self.game_config,
        )

        samples: list[TrainingSample] = []

        action_count = 0

        while (
            game.state.phase != GamePhase.FINISHED
            and action_count < self.max_actions
        ):

            player_id = game.state.current_player_id

            agent = agents[player_id]

            legal_actions = game.get_legal_actions()

            if (
                lineup[player_id] == OpponentType.CURRENT
                and len(legal_actions) > 1
            ):

                if not isinstance(agent, AlphaZeroAgent):
                    raise ValueError(
                        "Expected current AlphaZero agent"
                    )

                action, policy = (
                    agent.choose_training_action(
                        game.state,
                        legal_actions,
                        self.temperature,
                    )
                )

                observation = np.asarray(
                    self.observation_encoder.encode(
                        game.state,
                        player_id,
                        self.game_config.victory_points,
                    ),
                    dtype=np.float32,
                )

                action_mask = np.asarray(
                    self.action_encoder.create_mask(
                        legal_actions
                    ),
                    dtype=np.bool_,
                )

                policy_target = np.zeros(
                    self.action_encoder.size,
                    dtype=np.float32,
                )

                for policy_action, probability in policy.items():

                    index = self.action_encoder.encode(
                        policy_action
                    )

                    policy_target[index] = probability

                samples.append(
                    TrainingSample(
                        observation=observation,
                        action_mask=action_mask,
                        policy_target=policy_target,
                        player_id=player_id,
                    )
                )

            else:

                action = agent.choose_action(
                    game.state,
                    legal_actions,
                )

            game.apply_action(action)

            action_count += 1

        winner = game.state.winner_id

        if winner is not None:

            for sample in samples:

                sample.winner_index = (
                    ObservationFeatures.relative_player_id(
                        winner,
                        sample.player_id,
                    )
                )

        game_result = GameResult(
            winner_id=winner,
            victory_points=tuple(
                game.get_victory_points(player.id)
                for player in game.state.players
            ),
            turn_count=game.state.turn_number,
            action_count=action_count,
            duration_seconds=perf_counter() - start_time,
            truncated=(
                game.state.phase != GamePhase.FINISHED
            ),
        )

        return SelfPlayResult(
            samples=samples,
            game_result=game_result,
            lineup=lineup,
        )

    def _create_agent(
        self,
        opponent_type: OpponentType,
        rng: Random,
    ) -> Agent:

        seed = rng.randrange(2**32)

        if opponent_type == OpponentType.CURRENT:

            return AlphaZeroAgent(
                network=self.network,
                seed=seed,
                num_simulations=self.num_simulations,
                c_puct=self.c_puct,
                game_config=self.game_config,
            )

        if opponent_type == OpponentType.HISTORICAL:

            if self.historical_pool is None:
                raise ValueError(
                    "Historical pool is not configured"
                )

            agent = load_model_agent(
                model_path=self.historical_pool.sample(rng),
                seed=seed,
            )

            if isinstance(agent, AlphaZeroAgent):
                agent.game_config = self.game_config

            return agent

        if opponent_type == OpponentType.RANDOM:

            return RandomAgent(seed)

        if opponent_type in self.HEURISTICS:

            return HeuristicAgent(
                self.HEURISTICS[opponent_type],
                seed,
            )

        raise ValueError("Unsupported opponent type")