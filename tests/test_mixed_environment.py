from math import isclose

from catan_rl.training.environment.mixed_opponent_environment import (
    MixedOpponentEnvironment,
)
from catan_rl.training.self_play.opponent_sampler import (
    OpponentType,
)


def test_reset():

    env = MixedOpponentEnvironment({})

    observations, infos = env.reset(seed=42)

    assert len(env.agents) >= 1
    assert len(env.agents) + len(env.opponents) == 4

    assert len(observations) == 1

    agent = next(iter(observations))

    assert agent in env.agents
    assert agent not in env.opponents

    assert env.observation_spaces[agent].contains(
        observations[agent]
    )

    assert observations[agent]["action_mask"].any()

    env.close()


def test_automatic_opponent_actions():

    env = MixedOpponentEnvironment({})

    env.sampler.sample = lambda history_available: (
        OpponentType.BALANCED,
        OpponentType.CURRENT,
        OpponentType.CITY,
        OpponentType.RANDOM,
    )

    observations, _ = env.reset()

    assert env.agents == ["player_1"]

    assert set(observations) == {"player_1"}

    assert env.environment.action_count == 2

    env.close()


def test_complete_game():

    env = MixedOpponentEnvironment({})

    observations, _ = env.reset(seed=42)

    total_rewards = {
        agent: 0.0
        for agent in env.agents
    }

    initial_points = (
        env.environment.reward_function.get_points(
            env.environment.game.state
        )
    )

    learner_steps = 0

    while True:

        assert len(observations) == 1

        agent, observation = next(
            iter(observations.items())
        )

        assert agent in env.agents

        action = env.action_spaces[agent].sample(
            mask=observation["action_mask"]
        )

        (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        ) = env.step({agent: action})

        learner_steps += 1

        for agent, reward in rewards.items():
            total_rewards[agent] += reward

        if (
            terminations["__all__"]
            or truncations["__all__"]
        ):
            break

    game = env.environment.game

    assert learner_steps <= env.environment.action_count

    assert set(observations) == set(env.agents)

    for agent in env.agents:

        player_id = env.environment.player_ids[agent]

        expected_reward = (
            game.get_victory_points(player_id)
            - initial_points[player_id]
        ) * 0.05

        if terminations["__all__"]:

            if game.state.winner_id == player_id:
                expected_reward += 1.0
            else:
                expected_reward -= 1.0

        assert isclose(
            total_rewards[agent],
            expected_reward,
            abs_tol=1e-6,
        )

    env.close()


def test_truncation():

    env = MixedOpponentEnvironment({
        "max_actions": 4,
    })

    env.sampler.sample = lambda history_available: (
        OpponentType.CURRENT,
        OpponentType.CURRENT,
        OpponentType.CURRENT,
        OpponentType.CURRENT,
    )

    observations, _ = env.reset()

    for _ in range(4):

        agent, observation = next(
            iter(observations.items())
        )

        action = env.action_spaces[agent].sample(
            mask=observation["action_mask"]
        )

        (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        ) = env.step({agent: action})

    assert truncations["__all__"]
    assert not terminations["__all__"]

    env.close()