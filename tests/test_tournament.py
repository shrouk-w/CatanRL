import pytest

from catan_rl.agents.random_agent import RandomAgent

from catan_rl.game_core.config import GameConfig

from catan_rl.training.evaluation.tournament import (
    Tournament,
)


def create_participants():

    return tuple(
        (f"Agent {index}", RandomAgent)
        for index in range(4)
    )


def test_tournament_game_count():

    tournament = Tournament(
        create_participants(),
        config=GameConfig(victory_points=2),
    )

    result = tournament.run(seeds=range(2))

    assert result.total_games == 48
    assert result.completed_games == 48
    assert result.truncated_games == 0


def test_tournament_rotates_players():

    tournament = Tournament(
        create_participants(),
        config=GameConfig(victory_points=2),
    )

    result = tournament.run(seeds=[42])

    for stats in result.agents:

        assert stats.games == 24
        assert stats.wins == 6
        assert stats.win_rate == 0.25
        assert stats.average_points == 2


def test_tournament_truncated_games():

    tournament = Tournament(
        create_participants(),
        max_actions=1,
    )

    result = tournament.run(seeds=[42])

    assert result.completed_games == 0
    assert result.truncated_games == 24

    assert sum(
        stats.wins
        for stats in result.agents
    ) == 0


def test_tournament_invalid_participants():

    with pytest.raises(ValueError):

        Tournament(
            (("Random", RandomAgent),)
        )


def test_parallel_matches_sequential():

    tournament = Tournament(
        create_participants(),
        config=GameConfig(victory_points=3),
    )

    sequential = tournament.run(
        seeds=[42],
        workers=1,
    )

    parallel = tournament.run(
        seeds=[42],
        workers=2,
    )

    assert sequential.agents == parallel.agents

    assert (
        sequential.total_actions
        == parallel.total_actions
    )

    assert (
        sequential.truncated_games
        == parallel.truncated_games
    )