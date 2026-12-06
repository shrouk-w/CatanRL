import pytest

from catan_rl.game_core.enums import (
    ActionType,
    GamePhase,
    BuildingType,
)
from catan_rl.game_core.ids import PlayerId
from catan_rl.game_core.actions.action import Action
from catan_rl.game_core.entities.building import Building
from catan_rl.game_core.rules.production import ProductionRules
from catan_rl.game_core.economy.terrain_resources import TERRAIN_RESOURCES


def test_robber_starts_on_desert(game):
    tile = game.state.board.get_tile(
        game.state.robber_hex_id
    )

    assert tile.production_number is None


def test_legal_robber_actions(game):
    game.state.phase = GamePhase.MOVE_ROBBER

    actions = game.get_legal_actions()

    assert len(actions) == 18

    assert all(
        action.action_type == ActionType.MOVE_ROBBER
        for action in actions
    )

    destinations = {action.hex_id for action in actions}

    assert len(destinations) == 18
    assert game.state.robber_hex_id not in destinations


def test_move_robber(game):
    game.state.phase = GamePhase.MOVE_ROBBER

    old_position = game.state.robber_hex_id

    action = game.get_legal_actions()[0]
    game.apply_action(action)

    assert game.state.robber_hex_id == action.hex_id
    assert game.state.robber_hex_id != old_position
    assert game.state.phase == GamePhase.MAIN


def test_cannot_skip_robber_move(game):
    game.state.phase = GamePhase.MOVE_ROBBER

    with pytest.raises(ValueError):
        game.apply_action(Action(ActionType.END_TURN))

    with pytest.raises(ValueError):
        game.apply_action(
            Action(
                ActionType.MOVE_ROBBER,
                hex_id=game.state.robber_hex_id,
            )
        )


def test_robber_blocks_production(game):
    state = game.state

    tile = next(
        tile for tile in state.board.tiles
        if tile.production_number in (6, 8)
    )

    resource = TERRAIN_RESOURCES[tile.terrain]
    hex_tile = state.board.topology.get_hex(tile.hex_id)

    state.buildings[hex_tile.vertex_ids[0]] = Building(
        PlayerId(0), BuildingType.SETTLEMENT
    )

    state.robber_hex_id = tile.hex_id

    ProductionRules.produce(state, tile.production_number)

    assert state.players[0].resources.get(resource) == 0

    state.robber_hex_id = next(
        tile.hex_id for tile in state.board.tiles
        if tile.production_number is None
    )

    ProductionRules.produce(state, tile.production_number)

    assert state.players[0].resources.get(resource) == 1