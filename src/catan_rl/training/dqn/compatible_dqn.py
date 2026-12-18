from ray.rllib.algorithms.dqn import DQN
from ray.rllib.utils.replay_buffers.replay_buffer import ReplayBuffer
from ray.rllib.utils.from_config import from_config


class CompatibleDQN(DQN):

    def _create_local_replay_buffer_if_necessary(
        self,
        config,
    ):

        return from_config(
            ReplayBuffer,
            config["replay_buffer_config"],
        )