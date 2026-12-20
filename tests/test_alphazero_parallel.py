from catan_rl.game_core.config import GameConfig

from catan_rl.training.alphazero.parallel_self_play import (
    ParallelSelfPlay,
)

from catan_rl.training.networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)


def test_parallel_self_play():

    network = MLPPolicyValueNetwork(
        1143,
        221,
        hidden_size=16,
    )

    with ParallelSelfPlay(
        workers=2,
        num_simulations=2,
        game_config=GameConfig(victory_points=2),
    ) as parallel:

        results = parallel.generate(
            network,
            seeds=[42, 43, 44, 45],
        )

    assert len(results) == 4

    for result in results:

        assert not result.game_result.truncated

        assert result.game_result.winner_id == 0

        assert result.game_result.action_count == 16

        assert len(result.samples) > 0


def test_parallel_empty_seeds():

    network = MLPPolicyValueNetwork(
        1143,
        221,
        hidden_size=16,
    )

    with ParallelSelfPlay(workers=2) as parallel:

        results = parallel.generate(
            network,
            seeds=[],
        )

    assert results == []