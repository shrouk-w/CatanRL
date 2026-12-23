from random import Random

from ray.rllib.env.multi_agent_env import MultiAgentEnv

from ...agents.random_agent import RandomAgent
from ...agents.heuristic.heuristic_agent import HeuristicAgent
from ...agents.heuristic.strategy import (
    BALANCED,
    EXPANSION,
    CITY,
)

from ..self_play.opponent_sampler import (
    OpponentSampler,
    OpponentType,
)

from .catan_environment import CatanEnvironment

from pathlib import Path

from ...agents.model_loader import load_model_agent
from ..self_play.historical_pool import HistoricalPool


class MixedOpponentEnvironment(MultiAgentEnv):

    def __init__(self, config: dict) -> None:

        self.environment = CatanEnvironment(
            max_actions=config.get("max_actions", 10000),
            architecture=config.get("architecture", "mlp"),
        )

        self.possible_agents = (
            self.environment.possible_agents.copy()
        )

        self.agents = self.possible_agents.copy()

        self.observation_spaces = {
            agent: self.environment.observation_space(agent)
            for agent in self.possible_agents
        }

        self.action_spaces = {
            agent: self.environment.action_space(agent)
            for agent in self.possible_agents
        }

        self.rng = Random()
        self.sampler = OpponentSampler()

        history_directory = config.get("history_directory")

        self.historical_pool = (
            HistoricalPool(Path(history_directory))
            if history_directory is not None
            else None
        )

        self.opponents = {}

        super().__init__()

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed, options=options)

        if seed is not None:

            self.rng.seed(seed)
            self.sampler = OpponentSampler(seed)

        self.environment.reset(seed=seed)

        history_available = False

        if self.historical_pool is not None:

            self.historical_pool.refresh()

            history_available = self.historical_pool.available

        lineup = self.sampler.sample(
            history_available=history_available
        )

        self.agents = []
        self.opponents = {}

        for agent, opponent_type in zip(
            self.possible_agents,
            lineup,
        ):

            if opponent_type == OpponentType.CURRENT:

                self.agents.append(agent)

            else:

                self.opponents[agent] = (
                    self._create_opponent(opponent_type)
                )

        self._advance_opponents()

        agent = self.environment.agent_selection

        return {
            agent: self.environment.observe(agent)
        }, {
            agent: {}
        }

    def _create_opponent(self, opponent_type):

        seed = self.rng.randrange(2**32)

        match opponent_type:

            case OpponentType.BALANCED:
                return HeuristicAgent(BALANCED, seed)

            case OpponentType.EXPANSION:
                return HeuristicAgent(EXPANSION, seed)

            case OpponentType.CITY:
                return HeuristicAgent(CITY, seed)

            case OpponentType.RANDOM:
                return RandomAgent(seed)

            case OpponentType.HISTORICAL:
                if self.historical_pool is None:
                    raise ValueError("Historical pool is not configured")

                model_path = self.historical_pool.sample(
                    self.rng
                )

                return load_model_agent(
                    model_path=model_path,
                    seed=seed,
                )

            case _:
                raise ValueError(
                    f"Unsupported opponent: {opponent_type}"
                )

    def _is_finished(self) -> bool:

        return (
            any(self.environment.terminations.values())
            or any(self.environment.truncations.values())
        )

    def _advance_opponents(self, rewards=None) -> None:

        while not self._is_finished():

            agent = self.environment.agent_selection

            if agent in self.agents:
                return

            opponent = self.opponents[agent]

            game = self.environment.game

            legal_actions = game.get_legal_actions()

            action = opponent.choose_action(
                game.state,
                legal_actions,
            )

            action_index = (
                self.environment.action_encoder.encode(action)
            )

            self.environment.step(action_index)

            if rewards is not None:
                self._collect_rewards(rewards)

    def _collect_rewards(self, rewards: dict) -> None:

        for agent in self.agents:

            rewards[agent] += (
                self.environment.rewards[agent]
            )

    def step(self, action_dict: dict):

        agent = self.environment.agent_selection

        if set(action_dict) != {agent}:

            raise ValueError(
                f"Expected action from {agent}"
            )

        rewards = {
            agent: 0.0
            for agent in self.agents
        }

        self.environment.step(action_dict[agent])

        self._collect_rewards(rewards)

        self._advance_opponents(rewards)

        terminated = any(
            self.environment.terminations.values()
        )

        truncated = any(
            self.environment.truncations.values()
        )

        terminations = {
            agent: terminated
            for agent in self.agents
        }

        truncations = {
            agent: truncated
            for agent in self.agents
        }

        terminations["__all__"] = terminated
        truncations["__all__"] = truncated

        if terminated or truncated:

            observations = {
                agent: self.environment.observe(agent)
                for agent in self.agents
            }

        else:

            next_agent = self.environment.agent_selection

            observations = {
                next_agent: self.environment.observe(next_agent)
            }

        infos = {
            agent: {}
            for agent in observations
        }

        return (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        )

    def close(self) -> None:

        self.environment.close()