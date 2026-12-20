import numpy as np
import pytest

from catan_rl.game_core.config import GameConfig

from catan_rl.training.alphazero.self_play import (
    SelfPlayGenerator,
)

from catan_rl.training.self_play.opponent_sampler import (
    OpponentSampler,
    OpponentType,
)

from catan_rl.training.networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)


@pytest.fixture
def network():

    return MLPPolicyValueNetwork(
        observation_size=1143,
        action_count=221,
        hidden_size=16,
    )


@pytest.fixture
def fixed_lineup(monkeypatch):

    lineup = (
        OpponentType.CURRENT,
        OpponentType.BALANCED,
        OpponentType.CURRENT,
        OpponentType.RANDOM,
    )

    def sample(self, history_available):

        return lineup

    monkeypatch.setattr(
        OpponentSampler,
        "sample",
        sample,
    )

    return lineup


def test_completed_episode(network, fixed_lineup):

    generator = SelfPlayGenerator(
        network=network,
        num_simulations=2,
        game_config=GameConfig(victory_points=2),
    )

    result = generator.generate(seed=42)

    assert not result.game_result.truncated

    assert result.game_result.winner_id == 0

    assert result.game_result.action_count == 16

    assert len(result.samples) > 0

    assert result.lineup == fixed_lineup


def test_only_current_players_generate_samples(
    network,
    fixed_lineup,
):

    generator = SelfPlayGenerator(
        network=network,
        num_simulations=2,
        game_config=GameConfig(victory_points=2),
    )

    result = generator.generate(seed=42)

    assert {
        sample.player_id
        for sample in result.samples
    } == {0, 2}


def test_training_targets(network, fixed_lineup):

    generator = SelfPlayGenerator(
        network=network,
        num_simulations=2,
        game_config=GameConfig(victory_points=2),
    )

    result = generator.generate(seed=42)

    for sample in result.samples:

        assert sample.observation.shape == (1143,)

        assert sample.action_mask.shape == (221,)

        assert sample.policy_target.shape == (221,)

        assert sample.policy_target.sum() == pytest.approx(
            1.0
        )

        assert np.all(
            sample.policy_target[~sample.action_mask] == 0
        )

        assert sample.winner_index == (
            result.game_result.winner_id
            - sample.player_id
        ) % 4


def test_truncated_episode(network, fixed_lineup):

    generator = SelfPlayGenerator(
        network=network,
        num_simulations=2,
        max_actions=1,
    )

    result = generator.generate(seed=42)

    assert result.game_result.truncated

    assert result.game_result.winner_id is None

    assert result.game_result.action_count == 1

    assert len(result.samples) == 1

    assert result.samples[0].winner_index is None