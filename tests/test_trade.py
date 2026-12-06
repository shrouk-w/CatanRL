from catan_rl.game_core.enums import (
    ResourceType,
    PortType,
    BuildingType,
    ActionType,
    GamePhase,
)
from catan_rl.game_core.ids import PlayerId
from catan_rl.game_core.entities.building import Building
from catan_rl.game_core.actions.action import Action
from catan_rl.game_core.rules.trade import TradeRules


def occupy_port(game, port_type):
    state = game.state

    port = next(
        port for port in state.board.ports
        if port.port_type == port_type
    )

    edge = state.board.topology.get_edge(port.edge_id)

    state.buildings[edge.vertex_ids[0]] = Building(
        PlayerId(0), BuildingType.SETTLEMENT
    )


def test_default_trade_ratio(game):
    for resource in ResourceType:
        assert TradeRules.get_trade_ratio(
            game.state, PlayerId(0), resource
        ) == 4


def test_generic_port(game):
    occupy_port(game, PortType.GENERIC)

    for resource in ResourceType:
        assert TradeRules.get_trade_ratio(
            game.state, PlayerId(0), resource
        ) == 3

        assert TradeRules.get_trade_ratio(
            game.state, PlayerId(1), resource
        ) == 4


def test_specialized_port_and_best_ratio(game):
    occupy_port(game, PortType.GENERIC)
    occupy_port(game, PortType.WOOD)

    assert TradeRules.get_trade_ratio(
        game.state, PlayerId(0), ResourceType.WOOD
    ) == 2

    assert TradeRules.get_trade_ratio(
        game.state, PlayerId(0), ResourceType.BRICK
    ) == 3


def test_repeated_trade(game):
    state = game.state
    state.phase = GamePhase.MAIN

    occupy_port(game, PortType.GENERIC)

    player = state.get_current_player()

    state.bank.remove(ResourceType.WOOD, 6)
    player.resources.add(ResourceType.WOOD, 6)

    action = Action(
        ActionType.TRADE,
        give_resource=ResourceType.WOOD,
        receive_resource=ResourceType.WOOL,
    )

    for _ in range(2):
        assert action in game.get_legal_actions()
        game.apply_action(action)

    assert player.resources.get(ResourceType.WOOD) == 0
    assert player.resources.get(ResourceType.WOOL) == 2

    assert state.bank.get(ResourceType.WOOD) == 19
    assert state.bank.get(ResourceType.WOOL) == 17

    assert action not in game.get_legal_actions()


def test_illegal_trades(game):
    state = game.state

    assert TradeRules.get_legal_actions(state) == []

    state.bank.remove(ResourceType.WOOD, 4)
    state.players[0].resources.add(ResourceType.WOOD, 4)

    state.bank.remove(ResourceType.ORE, 19)
    state.players[1].resources.add(ResourceType.ORE, 19)

    actions = TradeRules.get_legal_actions(state)

    assert len(actions) == 3

    for action in actions:
        assert action.give_resource == ResourceType.WOOD
        assert action.receive_resource != ResourceType.WOOD
        assert action.receive_resource != ResourceType.ORE