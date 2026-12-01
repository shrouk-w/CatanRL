from ..game_state import GameState
from ..actions.action import Action
from ..entities.building import Building
from ..ids import PlayerId, VertexId
from ..enums import (
    ActionType,
    BuildingType,
    GamePhase,
    TerrainType,
    ResourceType,
)

from ..economy.terrain_resources import TERRAIN_RESOURCES

class SetupRules:

    @staticmethod
    def get_settlement_actions(state: GameState) -> list[Action]:
        actions: list[Action] = []

        player = state.get_current_player()

        if player.remaining_settlements <= 0:
            return actions

        for vertex in state.board.topology.vertices:

            if vertex.id in state.buildings:
                continue

            if any(
                neighbor_id in state.buildings
                for neighbor_id in vertex.neighbor_ids
            ):
                continue

            actions.append(
                Action(
                    action_type=ActionType.BUILD_SETTLEMENT,
                    vertex_id=vertex.id,
                )
            )

        return actions

    @staticmethod
    def get_road_actions(state: GameState) -> list[Action]:
        actions: list[Action] = []

        player = state.get_current_player()

        if player.remaining_roads <= 0:
            return actions

        vertex_id = state.last_setup_vertex_id

        if vertex_id is None:
            return actions

        vertex = state.board.topology.get_vertex(vertex_id)

        for edge_id in vertex.edge_ids:

            if edge_id in state.roads:
                continue

            actions.append(
                Action(
                    action_type=ActionType.BUILD_ROAD,
                    edge_id=edge_id,
                )
            )

        return actions

    @staticmethod
    def apply_settlement(state: GameState, action: Action) -> None:

        vertex_id = action.vertex_id

        if vertex_id is None:
            raise ValueError("Settlement requires a vertex ID.")

        player = state.get_current_player()

        state.buildings[vertex_id] = Building(
            player_id=player.id,
            building_type=BuildingType.SETTLEMENT,
        )

        player.remaining_settlements -= 1

        state.last_setup_vertex_id = vertex_id

        if state.setup_step >= len(state.players):
            SetupRules._grant_initial_resources(state, vertex_id)

        state.phase = GamePhase.SETUP_ROAD

    @staticmethod
    def _grant_initial_resources(
        state: GameState,
        vertex_id: VertexId,
    ) -> None:

        player = state.get_current_player()

        vertex = state.board.topology.get_vertex(vertex_id)

        for hex_id in vertex.hex_ids:

            tile = state.board.get_tile(hex_id)

            resource = TERRAIN_RESOURCES[tile.terrain]

            if resource is None:
                continue

            if state.bank.get(resource) <= 0:
                continue

            state.bank.remove(resource, 1)
            player.resources.add(resource, 1)

    @staticmethod
    def apply_road(state: GameState, action: Action) -> None:

        edge_id = action.edge_id

        if edge_id is None:
            raise ValueError("Road requires an edge ID.")

        player = state.get_current_player()

        state.roads[edge_id] = player.id

        player.remaining_roads -= 1

        state.last_setup_vertex_id = None

        SetupRules._advance_setup(state)

    @staticmethod
    def _advance_setup(state: GameState) -> None:

        state.setup_step += 1

        player_count = len(state.players)

        if state.setup_step >= player_count * 2:

            state.current_player_id = PlayerId(0)
            state.phase = GamePhase.ROLL_DICE
            state.turn_number = 1

            return

        if state.setup_step < player_count:
            player_index = state.setup_step
        else:
            player_index = 2 * player_count - 1 - state.setup_step

        state.current_player_id = PlayerId(player_index)

        state.phase = GamePhase.SETUP_SETTLEMENT