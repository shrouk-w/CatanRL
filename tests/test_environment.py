import pytest
import numpy as np

from pettingzoo.test import api_test

from catan_rl.training.environment.catan_environment import (
    CatanEnvironment,
)

from catan_rl.game_core.config import GameConfig
from catan_rl.game_core.enums import GamePhase


def test_pettingzoo_api():

    env = CatanEnvironment()

    api_test(
        env,
        num_cycles=1000,
        verbose_progress=False,
    )

    env.close()


def test_environment_observation():

    env = CatanEnvironment()

    env.reset(seed=42)

    observation = env.observe(env.agent_selection)

    assert observation["observation"].shape == (1143,)

    assert observation["action_mask"].shape == (221,)

    assert observation["observation"].dtype == np.float32

    assert observation["action_mask"].dtype == np.int8

    assert env.observation_space(
        env.agent_selection
    ).contains(observation)


def test_same_player_after_setup_settlement():

    env = CatanEnvironment()

    env.reset(seed=42)

    agent = env.agent_selection

    observation = env.observe(agent)

    action = env.action_space(agent).sample(
        mask=observation["action_mask"]
    )

    env.step(action)

    assert env.agent_selection == agent

    assert env.game.state.phase == GamePhase.SETUP_ROAD


def test_environment_terminal_rewards():

    env = CatanEnvironment(
        config=GameConfig(victory_points=2),
    )

    env.reset(seed=42)

    total_rewards = {
        agent: 0.0
        for agent in env.possible_agents
    }

    for agent in env.agent_iter():

        observation, reward, terminated, truncated, _ = (
            env.last()
        )

        total_rewards[agent] += reward

        if terminated or truncated:

            action = None

        else:

            action = env.action_space(agent).sample(
                mask=observation["action_mask"]
            )

        env.step(action)

    assert env.game.state.winner_id is not None

    assert env.action_count == 16

    assert len(env.agents) == 0

    for agent, reward in total_rewards.items():

        player_id = env.player_ids[agent]

        if player_id == env.game.state.winner_id:

            assert reward == pytest.approx(1.1)

        else:

            assert reward == pytest.approx(-0.9)


def test_environment_truncation():

    env = CatanEnvironment(max_actions=1)

    env.reset(seed=42)

    agent = env.agent_selection

    observation = env.observe(agent)

    action = env.action_space(agent).sample(
        mask=observation["action_mask"]
    )

    env.step(action)

    assert all(env.truncations.values())

    assert not any(env.terminations.values())

    assert env.game.state.winner_id is None

    assert env.action_count == 1

    assert sum(env.rewards.values()) == pytest.approx(0.05)