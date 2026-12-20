from catan_rl.game_core.game import Game
from catan_rl.game_core.enums import ResourceType
from catan_rl.game_core.ids import PlayerId

from random import Random

from catan_rl.game_core.enums import GamePhase


def test_copy_shares_immutable_objects(started_game):
    original = started_game
    copied = original.copy()

    assert copied is not original
    assert copied.state is not original.state

    assert copied.state.board is original.state.board
    assert copied.state.board.topology is original.state.board.topology
    assert copied.config is original.config


def test_copy_preserves_state(started_game):
    original = started_game

    original.apply_action(original.get_legal_actions()[0])

    copied = original.copy()

    for field in (
        "robber_hex_id",
        "buildings",
        "roads",
        "current_player_id",
        "phase",
        "setup_step",
        "last_setup_vertex_id",
        "turn_number",
        "last_dice_roll",
        "last_dice_values",
        "longest_road_owner_id",
        "winner_id",
    ):
        assert getattr(original.state, field) == getattr(
            copied.state, field
        )

    assert copied.state.bank.to_dict() == (
        original.state.bank.to_dict()
    )

    for first, second in zip(
        original.state.players,
        copied.state.players,
    ):
        assert first is not second
        assert first.id == second.id

        assert first.resources.to_dict() == (
            second.resources.to_dict()
        )

        assert first.remaining_roads == second.remaining_roads
        assert first.remaining_settlements == second.remaining_settlements
        assert first.remaining_cities == second.remaining_cities


def test_copy_has_independent_mutable_state(started_game):
    original = started_game
    copied = original.copy()

    resources_before = original.state.players[0].resources.to_dict()
    bank_before = original.state.bank.to_dict()

    copied.state.players[0].resources.add(
        ResourceType.WOOD, 3
    )

    copied.state.bank.remove(ResourceType.WOOD, 3)

    copied.state.players[0].remaining_roads -= 1
    copied.state.buildings.clear()
    copied.state.roads.clear()

    assert original.state.players[0].resources.to_dict() == (
        resources_before
    )

    assert original.state.bank.to_dict() == bank_before
    assert original.state.players[0].remaining_roads == 13

    assert len(original.state.buildings) == 8
    assert len(original.state.roads) == 8


def test_copy_actions_do_not_modify_original(game):
    copied = game.copy()

    copied.apply_action(copied.get_legal_actions()[0])

    assert len(copied.state.buildings) == 1
    assert len(game.state.buildings) == 0

    assert game.state.players[0].remaining_settlements == 5
    assert copied.state.players[0].remaining_settlements == 4

    assert copied.state.phase != game.state.phase


def test_rng_copy():
    original = Game(seed=42)

    for _ in range(10):
        original.rng.randint(1, 6)

    copied = original.copy()

    assert copied.rng is not original.rng
    assert copied.rng.getstate() == original.rng.getstate()

    original_rng_state = original.rng.getstate()

    copied_results = [
        copied.rng.randint(1, 6)
        for _ in range(20)
    ]

    assert original.rng.getstate() == original_rng_state

    original_results = [
        original.rng.randint(1, 6)
        for _ in range(20)
    ]

    assert copied_results == original_results



def test_from_state_has_independent_rng(started_game):

    simulation = Game.from_state(
        state=started_game.state,
        seed=123,
        config=started_game.config,
    )

    assert simulation.state is not started_game.state

    assert simulation.state.board is (
        started_game.state.board
    )

    assert simulation.rng is not started_game.rng

    assert simulation.rng.getstate() == (
        Random(123).getstate()
    )

def test_simulated_dice_roll(started_game):

    simulation = Game.from_state(
        state=started_game.state,
        seed=123,
    )

    rng_state = simulation.rng.getstate()

    simulation.apply_action(
        simulation.get_legal_actions()[0],
        dice_values=(3, 5),
    )

    assert simulation.state.last_dice_roll == 8

    assert simulation.state.last_dice_values == (3, 5)

    assert simulation.state.phase == GamePhase.MAIN

    assert simulation.rng.getstate() == rng_state

    assert started_game.state.phase == (
        GamePhase.ROLL_DICE
    )

def test_simulated_robber_roll(started_game):

    simulation = Game.from_state(
        state=started_game.state,
        seed=123,
    )

    simulation.apply_action(
        simulation.get_legal_actions()[0],
        dice_values=(3, 4),
    )

    assert simulation.state.last_dice_roll == 7

    assert simulation.state.phase == (
        GamePhase.MOVE_ROBBER
    )