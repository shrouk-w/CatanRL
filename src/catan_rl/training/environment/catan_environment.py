import numpy as np

from gymnasium import spaces
from pettingzoo import AECEnv

from ...game_core.game import Game
from ...game_core.config import GameConfig
from ...game_core.ids import PlayerId
from ...game_core.enums import GamePhase

from ..encoding.action_encoder import ActionEncoder
from ..encoding.observation_encoder_factory import (
    create_observation_encoder,
)
from ..rewards.reward_function import RewardFunction


class CatanEnvironment(AECEnv):

    metadata = {
        "name": "catan_rl_v0",
        "render_modes": [],
        "is_parallelizable": False,
    }

    def __init__(
        self,
        config: GameConfig | None = None,
        max_actions: int = 10000,
        reward_function: RewardFunction | None = None,
        architecture: str = "mlp",
    ) -> None:

        super().__init__()

        if max_actions <= 0:
            raise ValueError("Max actions must be positive")

        self.config = config or GameConfig()
        self.max_actions = max_actions

        self.action_encoder = ActionEncoder()
        self.observation_encoder = (
            create_observation_encoder(architecture)
        )

        self.reward_function = (
            reward_function or RewardFunction()
        )

        self.possible_agents = [
            "player_0",
            "player_1",
            "player_2",
            "player_3",
        ]

        self.player_ids = {
            agent: PlayerId(index)
            for index, agent in enumerate(self.possible_agents)
        }

        self._action_space = spaces.Discrete(
            self.action_encoder.size
        )

        self._observation_space = spaces.Dict({
            "observation": spaces.Box(
                low=0.0,
                high=np.inf,
                shape=(self.observation_encoder.SIZE,),
                dtype=np.float32,
            ),
            "action_mask": spaces.Box(
                low=0,
                high=1,
                shape=(self.action_encoder.size,),
                dtype=np.int8,
            ),
        })

    def action_space(self, agent):

        return self._action_space

    def observation_space(self, agent):

        return self._observation_space

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> None:

        self.game = Game(
            seed=seed,
            config=self.config,
        )

        self.action_count = 0

        self.agents = self.possible_agents.copy()

        self.rewards = {
            agent: 0.0
            for agent in self.agents
        }

        self._cumulative_rewards = {
            agent: 0.0
            for agent in self.agents
        }

        self.terminations = {
            agent: False
            for agent in self.agents
        }

        self.truncations = {
            agent: False
            for agent in self.agents
        }

        self.infos = {
            agent: {}
            for agent in self.agents
        }

        self._skip_agent_selection = None

        self.agent_selection = self.possible_agents[
            self.game.state.current_player_id
        ]

        self._action_space.seed(seed)

    def observe(self, agent: str) -> dict[str, np.ndarray]:

        player_id = self.player_ids[agent]

        observation = self.observation_encoder.encode(
            self.game.state,
            player_id,
            self.config.victory_points,
        )

        legal_actions = []

        if (
            agent == self.agent_selection
            and not self.terminations.get(agent, True)
            and not self.truncations.get(agent, True)
        ):

            legal_actions = self.game.get_legal_actions()

        mask = self.action_encoder.create_mask(
            legal_actions
        )

        return {
            "observation": np.asarray(
                observation,
                dtype=np.float32,
            ),
            "action_mask": np.asarray(
                mask,
                dtype=np.int8,
            ),
        }

    def step(self, action: int | None) -> None:

        agent = self.agent_selection

        if (
            self.terminations[agent]
            or self.truncations[agent]
        ):

            self._was_dead_step(action)
            return

        if not self._action_space.contains(action):

            raise ValueError(
                f"Invalid action index: {action}"
            )

        decoded_action = self.action_encoder.decode(
            int(action)
        )

        previous_points = self.reward_function.get_points(
            self.game.state
        )

        self.game.apply_action(decoded_action)

        self.action_count += 1

        self._cumulative_rewards[agent] = 0.0

        rewards = self.reward_function.calculate(
            previous_points,
            self.game.state,
        )

        self.rewards = {
            name: rewards[self.player_ids[name]]
            for name in self.agents
        }

        finished = (
            self.game.state.phase == GamePhase.FINISHED
        )

        truncated = (
            not finished
            and self.action_count >= self.max_actions
        )

        if finished or truncated:

            for name in self.agents:

                self.terminations[name] = finished

                self.truncations[name] = truncated

        self.agent_selection = self.possible_agents[
            self.game.state.current_player_id
        ]

        self._accumulate_rewards()

        if finished or truncated:

            self._deads_step_first()

    def close(self) -> None:

        pass