from catan_rl.game_core.enums import (
    BuildingType,
    TerrainType,
    GamePhase,
)
from catan_rl.game_core.ids import PlayerId
from catan_rl.game_core.entities.building import Building
from catan_rl.game_core.rules.production import ProductionRules
from catan_rl.game_core.economy.terrain_resources import TERRAIN_RESOURCES


def get_producing_tile(game):
    return next(
        tile for tile in game.state.board.tiles
        if tile.production_number in (6, 8)
    )


def test_dice_roll(started_game):
    game = started_game
    game.apply_action(game.get_legal_actions()[0])

    dice1, dice2 = game.state.last_dice_values

    assert 1 <= dice1 <= 6
    assert 1 <= dice2 <= 6
    assert game.state.last_dice_roll == dice1 + dice2

    if dice1 + dice2 == 7:
        assert game.state.phase == GamePhase.MOVE_ROBBER
    else:
        assert game.state.phase == GamePhase.MAIN


def test_settlement_and_city_production(game):
    state = game.state
    tile = get_producing_tile(game)
    resource = TERRAIN_RESOURCES[tile.terrain]

    hex_tile = state.board.topology.get_hex(tile.hex_id)

    state.buildings[hex_tile.vertex_ids[0]] = Building(
        PlayerId(0), BuildingType.SETTLEMENT
    )

    state.buildings[hex_tile.vertex_ids[3]] = Building(
        PlayerId(1), BuildingType.CITY
    )

    ProductionRules.produce(state, tile.production_number)

    assert state.players[0].resources.get(resource) == 1
    assert state.players[1].resources.get(resource) == 2
    assert state.bank.get(resource) == 16

def test_seven_does_not_produce(started_game):
    state = started_game.state

    before = [
        player.resources.to_dict()
        for player in state.players
    ]

    bank_before = state.bank.to_dict()

    ProductionRules.produce(state, 7)

    assert state.bank.to_dict() == bank_before

    for player in state.players:
        assert player.resources.to_dict() == before[player.id]


def test_shortage_multiple_players(game):
    state = game.state
    tile = get_producing_tile(game)
    resource = TERRAIN_RESOURCES[tile.terrain]

    hex_tile = state.board.topology.get_hex(tile.hex_id)

    state.buildings[hex_tile.vertex_ids[0]] = Building(
        PlayerId(0), BuildingType.SETTLEMENT
    )

    state.buildings[hex_tile.vertex_ids[3]] = Building(
        PlayerId(1), BuildingType.SETTLEMENT
    )

    state.bank.remove(resource, 18)
    state.players[2].resources.add(resource, 18)

    ProductionRules.produce(state, tile.production_number)

    assert state.players[0].resources.get(resource) == 0
    assert state.players[1].resources.get(resource) == 0
    assert state.bank.get(resource) == 1


def test_shortage_single_player(game):
    state = game.state
    tile = get_producing_tile(game)
    resource = TERRAIN_RESOURCES[tile.terrain]

    hex_tile = state.board.topology.get_hex(tile.hex_id)

    state.buildings[hex_tile.vertex_ids[0]] = Building(
        PlayerId(0), BuildingType.CITY
    )

    state.bank.remove(resource, 18)
    state.players[1].resources.add(resource, 18)

    ProductionRules.produce(state, tile.production_number)

    assert state.players[0].resources.get(resource) == 1
    assert state.bank.get(resource) == 0