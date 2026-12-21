from threading import local

from ..game_state import GameState
from ..actions.action import Action
from ..enums import ActionType, ResourceType, PortType
from ..ids import EdgeId, PlayerId
from ..economy.port_resources import PORT_RESOURCES


class TradeRules:

    _CACHE_SIZE = 1024
    _cache = local()

    @staticmethod
    def _has_port_access(
        state: GameState,
        edge_id: EdgeId,
        player_id: PlayerId,
    ) -> bool:

        edge = state.board.topology.get_edge(edge_id)

        for vertex_id in edge.vertex_ids:

            building = state.buildings.get(vertex_id)

            if building is not None:
                if building.player_id == player_id:
                    return True

        return False

    @staticmethod
    def get_trade_ratio(
        state: GameState,
        player_id: PlayerId,
        resource: ResourceType,
    ) -> int:

        return TradeRules._trade_ratios(state, player_id)[resource]

    @staticmethod
    def _trade_ratios(
        state: GameState, player_id: PlayerId
    ) -> dict[ResourceType, int]:

        cache = TradeRules._cache
        if getattr(cache, "board", None) is not state.board:
            cache.board = state.board
            cache.ratios = {}

        key = (
            player_id,
            tuple(vertex for vertex, building in state.buildings.items()
                  if building.player_id == player_id),
        )
        ratios = cache.ratios.get(key)
        if ratios is None:
            default_ratio = 4
            specialized = set()
            for port in state.board.ports:
                if TradeRules._has_port_access(state, port.edge_id, player_id):
                    if port.port_type == PortType.GENERIC:
                        default_ratio = 3
                    else:
                        specialized.add(PORT_RESOURCES[port.port_type])

            ratios = {
                resource: 2 if resource in specialized else default_ratio
                for resource in ResourceType
            }
            if len(cache.ratios) >= TradeRules._CACHE_SIZE:
                cache.ratios.clear()
            cache.ratios[key] = ratios

        return ratios

    @staticmethod
    def get_legal_actions(state: GameState) -> list[Action]:

        player = state.get_current_player()

        possible_gives = [
            (resource, amount)
            for resource in ResourceType
            if (amount := player.resources.get(resource)) >= 2
        ]
        if not possible_gives:
            return []

        ratios = TradeRules._trade_ratios(state, player.id)
        actions = []
        for give_resource, amount in possible_gives:

            if amount < ratios[give_resource]:
                continue

            for receive_resource in ResourceType:

                if receive_resource == give_resource:
                    continue

                if state.bank.get(receive_resource) <= 0:
                    continue

                actions.append(
                    Action(
                        action_type=ActionType.TRADE,
                        give_resource=give_resource,
                        receive_resource=receive_resource,
                    )
                )

        return actions

    @staticmethod
    def apply_trade(state: GameState, action: Action) -> None:

        give_resource = action.give_resource
        receive_resource = action.receive_resource

        if give_resource is None or receive_resource is None:
            raise ValueError("Missing trade resources")

        player = state.get_current_player()

        ratio = TradeRules.get_trade_ratio(
            state, player.id, give_resource
        )

        player.resources.remove(give_resource, ratio)
        state.bank.add(give_resource, ratio)

        state.bank.remove(receive_resource, 1)
        player.resources.add(receive_resource, 1)