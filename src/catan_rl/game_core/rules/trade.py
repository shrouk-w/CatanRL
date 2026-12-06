from ..game_state import GameState
from ..actions.action import Action
from ..enums import ActionType, ResourceType, PortType
from ..ids import EdgeId, PlayerId
from ..economy.port_resources import PORT_RESOURCES


class TradeRules:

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

        ratio = 4

        for port in state.board.ports:

            if not TradeRules._has_port_access(
                state, port.edge_id, player_id
            ):
                continue

            if port.port_type == PortType.GENERIC:
                ratio = 3

            elif PORT_RESOURCES[port.port_type] == resource:
                return 2

        return ratio
    
    @staticmethod
    def get_legal_actions(state: GameState) -> list[Action]:

        player = state.get_current_player()

        actions = []

        for give_resource in ResourceType:

            ratio = TradeRules.get_trade_ratio(
                state, player.id, give_resource
            )

            if player.resources.get(give_resource) < ratio:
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