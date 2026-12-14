from catan_rl.training.self_play.opponent_sampler import (
    OpponentSampler,
    OpponentType,
)


def test_four_players():

    sampler = OpponentSampler(seed=42)

    opponents = sampler.sample(
        history_available=True
    )

    assert len(opponents) == 4


def test_at_least_one_current_agent():

    sampler = OpponentSampler(seed=42)

    for _ in range(1000):

        opponents = sampler.sample(
            history_available=True
        )

        assert OpponentType.CURRENT in opponents


def test_no_history_available():

    sampler = OpponentSampler(seed=42)

    for _ in range(1000):

        opponents = sampler.sample(
            history_available=False
        )

        assert OpponentType.HISTORICAL not in opponents


def test_history_available():

    sampler = OpponentSampler(seed=42)

    results = [
        sampler.sample(history_available=True)
        for _ in range(1000)
    ]

    assert any(
        OpponentType.HISTORICAL in opponents
        for opponents in results
    )


def test_seed_reproducibility():

    first = OpponentSampler(seed=42)
    second = OpponentSampler(seed=42)

    for _ in range(100):

        assert first.sample(True) == second.sample(True)