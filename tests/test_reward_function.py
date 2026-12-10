import pytest

from catan_rl.training.rewards.reward_function import (
    RewardFunction,
)

from catan_rl.game_core.enums import (
    GamePhase,
    BuildingType,
)

from catan_rl.game_core.ids import PlayerId, VertexId

from catan_rl.game_core.entities.building import Building


def test_no_points_change(game):

    reward_function = RewardFunction()

    previous_points = reward_function.get_points(
        game.state
    )

    rewards = reward_function.calculate(
        previous_points,
        game.state,
    )

    assert rewards == (0.0, 0.0, 0.0, 0.0)


def test_settlement_reward(game):

    reward_function = RewardFunction()

    previous_points = reward_function.get_points(
        game.state
    )

    action = game.get_legal_actions()[0]

    game.apply_action(action)

    rewards = reward_function.calculate(
        previous_points,
        game.state,
    )

    assert rewards == pytest.approx(
        (0.05, 0.0, 0.0, 0.0)
    )


def test_longest_road_changes_owner(game):

    reward_function = RewardFunction()

    game.state.longest_road_owner_id = PlayerId(0)

    previous_points = reward_function.get_points(
        game.state
    )

    game.state.longest_road_owner_id = PlayerId(1)

    rewards = reward_function.calculate(
        previous_points,
        game.state,
    )

    assert rewards == pytest.approx(
        (-0.1, 0.1, 0.0, 0.0)
    )


def test_terminal_rewards(game):

    reward_function = RewardFunction()

    previous_points = reward_function.get_points(
        game.state
    )

    game.state.phase = GamePhase.FINISHED
    game.state.winner_id = PlayerId(2)

    rewards = reward_function.calculate(
        previous_points,
        game.state,
    )

    assert rewards == (-1.0, -1.0, 1.0, -1.0)


def test_terminal_reward_with_point_gain(game):

    reward_function = RewardFunction()

    previous_points = reward_function.get_points(
        game.state
    )

    game.state.buildings[VertexId(0)] = Building(
        player_id=PlayerId(0),
        building_type=BuildingType.SETTLEMENT,
    )

    game.state.phase = GamePhase.FINISHED
    game.state.winner_id = PlayerId(0)

    rewards = reward_function.calculate(
        previous_points,
        game.state,
    )

    assert rewards == pytest.approx(
        (1.05, -1.0, -1.0, -1.0)
    )