import pytest

from catan_rl.game_core.game import Game
from catan_rl.game_core.config import GameConfig
from catan_rl.game_core.actions.action import Action
from catan_rl.game_core.enums import ActionType
from catan_rl.game_core.ids import PlayerId
from catan_rl.game_core.economy.building_costs import (
    BuildingCosts,
)

from catan_rl.training.alphazero.mcts import MCTS


def uniform_evaluator(game: Game):

    actions = game.get_legal_actions()

    priors = {
        action: 1.0 / len(actions)
        for action in actions
    }

    return priors, (0.25, 0.25, 0.25, 0.25)


def test_dice_probabilities():

    probabilities = MCTS.DICE_PROBABILITIES

    assert len(probabilities) == 11

    assert sum(probabilities.values()) == pytest.approx(
        1.0
    )

    assert probabilities[2] == pytest.approx(1 / 36)
    assert probabilities[7] == pytest.approx(6 / 36)
    assert probabilities[12] == pytest.approx(1 / 36)


def test_search_visit_counts(game):

    mcts = MCTS(
        evaluator=uniform_evaluator,
        num_simulations=32,
        seed=42,
    )

    root = mcts.search(game.state)

    assert root.visit_count == 32

    assert sum(
        child.visit_count
        for child in root.children.values()
    ) == 32


def test_search_legal_actions(game):

    mcts = MCTS(
        evaluator=uniform_evaluator,
        num_simulations=32,
        seed=42,
    )

    root = mcts.search(game.state)

    assert set(root.children) == set(
        game.get_legal_actions()
    )


def test_search_does_not_modify_game(game):

    before = game.state.copy()

    rng_state = game.rng.getstate()

    mcts = MCTS(
        evaluator=uniform_evaluator,
        num_simulations=64,
        seed=42,
    )

    mcts.search(game.state)

    assert game.state.buildings == before.buildings
    assert game.state.roads == before.roads
    assert game.state.phase == before.phase

    assert (
        game.state.current_player_id
        == before.current_player_id
    )

    assert (
        game.state.bank.to_dict()
        == before.bank.to_dict()
    )

    for player, original_player in zip(
        game.state.players,
        before.players,
    ):

        assert (
            player.resources.to_dict()
            == original_player.resources.to_dict()
        )

    assert game.rng.getstate() == rng_state


def test_search_chance_nodes(started_game):

    game = started_game

    game.apply_action(
        Action(ActionType.ROLL_DICE),
        dice_values=(1, 1),
    )

    end_turn = Action(ActionType.END_TURN)

    def evaluator(game):

        actions = game.get_legal_actions()

        if end_turn in actions:

            return {
                action: float(action == end_turn)
                for action in actions
            }, (0.25, 0.25, 0.25, 0.25)

        return uniform_evaluator(game)

    mcts = MCTS(
        evaluator=evaluator,
        num_simulations=32,
        seed=42,
    )

    root = mcts.search(game.state)

    chance_node = root.children[end_turn]

    assert set(chance_node.children) == set(
        range(2, 13)
    )

    assert sum(
        child.visit_count
        for child in chance_node.children.values()
    ) == chance_node.visit_count


def test_search_terminal_value(started_game):

    game = started_game

    game.apply_action(
        Action(ActionType.ROLL_DICE),
        dice_values=(1, 1),
    )

    player = game.state.get_current_player()

    for resource, amount in BuildingCosts.CITY.items():

        game.state.bank.remove(resource, amount)
        player.resources.add(resource, amount)

    city_action = next(
        action
        for action in game.get_legal_actions()
        if action.action_type == ActionType.BUILD_CITY
    )

    def evaluator(game):

        return {
            action: float(action == city_action)
            for action in game.get_legal_actions()
        }, (0.25, 0.25, 0.25, 0.25)

    mcts = MCTS(
        evaluator=evaluator,
        num_simulations=16,
        seed=42,
    )

    root = mcts.search(
        game.state,
        config=GameConfig(victory_points=3),
    )

    child = root.children[city_action]

    assert child.mean_value(PlayerId(0)) == 1.0
    assert child.mean_value(PlayerId(1)) == 0.0
    assert child.mean_value(PlayerId(2)) == 0.0
    assert child.mean_value(PlayerId(3)) == 0.0


def test_root_noise(game):

    mcts = MCTS(
        evaluator=uniform_evaluator,
        num_simulations=1,
        seed=42,
    )

    root = mcts.search(
        game.state,
        add_root_noise=True,
    )

    priors = [
        child.prior
        for child in root.children.values()
    ]

    assert sum(priors) == pytest.approx(1.0)

    assert all(
        prior >= 0
        for prior in priors
    )

    uniform_prior = 1.0 / len(priors)

    assert any(
        prior != pytest.approx(uniform_prior)
        for prior in priors
    )


def test_root_without_noise(game):

    mcts = MCTS(
        evaluator=uniform_evaluator,
        num_simulations=1,
        seed=42,
    )

    root = mcts.search(game.state)

    uniform_prior = 1.0 / len(root.children)

    for child in root.children.values():

        assert child.prior == pytest.approx(
            uniform_prior
        )