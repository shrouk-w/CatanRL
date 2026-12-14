from .mixed_opponent_environment import MixedOpponentEnvironment


def create_rllib_environment(
    config: dict,
) -> MixedOpponentEnvironment:

    return MixedOpponentEnvironment(config)