from ..game_state import GameState
from ..actions.action import Action
from ..enums import ActionType
from ..ids import VertexId, PlayerId
from ..economy.building_costs import BuildingCosts
from collections.abc import Mapping
from ..enums import ResourceType

from ..entities.building import Building
from ..enums import BuildingType
from .placement import can_place_settlement


class BuildingRules:

    @staticmethod
    def _has_road_connection(
        state: GameState,
        vertex_id: VertexId,
        player_id: PlayerId,
    ) -> bool:

        building = state.buildings.get(vertex_id)

        if building is not None:
            return building.player_id == player_id

        vertex = state.board.topology.get_vertex(vertex_id)

        for edge_id in vertex.edge_ids:
            if state.roads.get(edge_id) == player_id:
                return True

        return False

    @staticmethod
    def get_road_actions(state: GameState) -> list[Action]:

        player = state.get_current_player()

        if player.remaining_roads <= 0:
            return []

        if not player.resources.can_afford(BuildingCosts.ROAD):
            return []

        actions = []

        for edge in state.board.topology.edges:

            if edge.id in state.roads:
                continue

            v1_id, v2_id = edge.vertex_ids

            connected = (
                BuildingRules._has_road_connection(
                    state, v1_id, player.id
                )
                or BuildingRules._has_road_connection(
                    state, v2_id, player.id
                )
            )

            if connected:
                actions.append(
                    Action(
                        action_type=ActionType.BUILD_ROAD,
                        edge_id=edge.id,
                    )
                )

        return actions

    @staticmethod
    def _pay_cost(
        state: GameState,
        cost: Mapping[ResourceType, int],
    ) -> None:

        player = state.get_current_player()

        player.resources.pay(cost)

        for resource, amount in cost.items():
            state.bank.add(resource, amount)

    @staticmethod
    def apply_road(state: GameState, action: Action) -> None:

        if action.edge_id is None:
            raise ValueError("Missing edge ID")

        player = state.get_current_player()

        BuildingRules._pay_cost(
            state, BuildingCosts.ROAD
        )

        state.roads[action.edge_id] = player.id

        player.remaining_roads -= 1

    @staticmethod
    def get_settlement_actions(state: GameState) -> list[Action]:

        player = state.get_current_player()

        if player.remaining_settlements <= 0:
            return []

        if not player.resources.can_afford(BuildingCosts.SETTLEMENT):
            return []

        actions = []

        for vertex in state.board.topology.vertices:

            if not can_place_settlement(state, vertex.id):
                continue

            connected = False

            for edge_id in vertex.edge_ids:
                if state.roads.get(edge_id) == player.id:
                    connected = True
                    break

            if connected:
                actions.append(
                    Action(
                        action_type=ActionType.BUILD_SETTLEMENT,
                        vertex_id=vertex.id,
                    )
                )

        return actions

    @staticmethod
    def apply_settlement(state: GameState, action: Action) -> None:

        if action.vertex_id is None:
            raise ValueError("Missing vertex ID")

        player = state.get_current_player()

        BuildingRules._pay_cost(
            state, BuildingCosts.SETTLEMENT
        )

        state.buildings[action.vertex_id] = Building(
            player_id=player.id,
            building_type=BuildingType.SETTLEMENT,
        )

        player.remaining_settlements -= 1

    @staticmethod
    def get_city_actions(state: GameState) -> list[Action]:

        player = state.get_current_player()

        if player.remaining_cities <= 0:
            return []

        if not player.resources.can_afford(BuildingCosts.CITY):
            return []

        actions = []

        for vertex_id, building in state.buildings.items():

            if building.player_id != player.id:
                continue

            if building.building_type != BuildingType.SETTLEMENT:
                continue

            actions.append(
                Action(
                    action_type=ActionType.BUILD_CITY,
                    vertex_id=vertex_id,
                )
            )

        return actions

    @staticmethod
    def apply_city(state: GameState, action: Action) -> None:

        if action.vertex_id is None:
            raise ValueError("Missing vertex ID")

        player = state.get_current_player()

        BuildingRules._pay_cost(
            state, BuildingCosts.CITY
        )

        state.buildings[action.vertex_id] = Building(
            player_id=player.id,
            building_type=BuildingType.CITY,
        )

        player.remaining_cities -= 1
        player.remaining_settlements += 1

    @staticmethod
    def get_legal_actions(state: GameState) -> list[Action]:

        actions = []

        actions.extend(BuildingRules.get_road_actions(state))
        actions.extend(BuildingRules.get_settlement_actions(state))
        actions.extend(BuildingRules.get_city_actions(state))

        return actions