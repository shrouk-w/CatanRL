from ray.rllib.env.wrappers.pettingzoo_env import (
    PettingZooEnv,
)

from .catan_environment import CatanEnvironment


def create_rllib_environment(config: dict) -> PettingZooEnv:

    environment = CatanEnvironment(
        max_actions=config.get("max_actions", 10000),
    )

    return PettingZooEnv(environment)