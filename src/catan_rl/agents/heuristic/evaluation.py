from ...game_core.game_state import GameState
from ...game_core.ids import VertexId, PlayerId
from ...game_core.enums import ResourceType, BuildingType
from ...game_core.economy.terrain_resources import TERRAIN_RESOURCES

from .strategy import HeuristicStrategy

from ...game_core.ids import EdgeId, HexId
from ...game_core.rules.placement import can_place_settlement


class HeuristicEvaluation:

    @staticmethod
    def production_weight(number: int | None) -> int:

        if number is None or number == 7:
            return 0

        return 6 - abs(7 - number)  # make 6 and 8 most attractive

    @staticmethod
    def vertex_production(
        state: GameState,
        vertex_id: VertexId,
    ) -> dict[ResourceType, int]:

        production = {
            resource: 0
            for resource in ResourceType
        }

        vertex = state.board.topology.get_vertex(vertex_id)

        for hex_id in vertex.hex_ids:

            tile = state.board.get_tile(hex_id)

            resource = TERRAIN_RESOURCES[tile.terrain]

            if resource is None:
                continue

            weight = HeuristicEvaluation.production_weight(
                tile.production_number
            )

            production[resource] += weight

        return production

    @staticmethod
    def player_production(
        state: GameState,
        player_id: PlayerId,
    ) -> dict[ResourceType, int]:

        production = {
            resource: 0
            for resource in ResourceType
        }

        for vertex_id, building in state.buildings.items():

            if building.player_id != player_id:
                continue

            vertex_production = (
                HeuristicEvaluation.vertex_production(
                    state, vertex_id
                )
            )

            multiplier = (
                2 if building.building_type == BuildingType.CITY
                else 1
            )

            for resource, amount in vertex_production.items():

                production[resource] += amount * multiplier

        return production

    @staticmethod
    def evaluate_settlement(
        state: GameState,
        vertex_id: VertexId,
        player_id: PlayerId,
        strategy: HeuristicStrategy,
    ) -> float:

        production = HeuristicEvaluation.vertex_production(
            state, vertex_id
        )

        current_production = HeuristicEvaluation.player_production(
            state, player_id
        )

        score = 0.0

        for resource, amount in production.items():

            if amount == 0:
                continue

            weight = (
                strategy.resource_weight
                if resource in strategy.preferred_resources
                else 1.0
            )

            score += amount * weight

            if current_production[resource] == 0:

                score += strategy.diversity_weight

        return score

    @staticmethod
    def evaluate_city(
        state: GameState,
        vertex_id: VertexId,
        strategy: HeuristicStrategy,
    ) -> float:

        production = HeuristicEvaluation.vertex_production(
            state, vertex_id
        )

        score = 0.0

        for resource, amount in production.items():

            weight = (
                strategy.resource_weight
                if resource in strategy.preferred_resources
                else 1.0
            )

            score += amount * weight

        return score

    @staticmethod
    def evaluate_road(
        state: GameState,
        edge_id: EdgeId,
        player_id: PlayerId,
        strategy: HeuristicStrategy,
    ) -> float:

        topology = state.board.topology
        edge = topology.get_edge(edge_id)

        best_score = 0.0

        for vertex_id in edge.vertex_ids:

            if vertex_id in state.buildings:
                continue

            vertex = topology.get_vertex(vertex_id)

            if can_place_settlement(state, vertex_id):

                score = HeuristicEvaluation.evaluate_settlement(
                    state,
                    vertex_id,
                    player_id,
                    strategy,
                )

                best_score = max(best_score, score)

            for neighbor_id in vertex.neighbor_ids:

                if not can_place_settlement(state, neighbor_id):
                    continue

                score = HeuristicEvaluation.evaluate_settlement(
                    state,
                    neighbor_id,
                    player_id,
                    strategy,
                )

                best_score = max(best_score, score * 0.5)

        return best_score


    @staticmethod
    def evaluate_robber(
        state: GameState,
        hex_id: HexId,
        player_id: PlayerId,
    ) -> float:

        tile = state.board.get_tile(hex_id)

        weight = HeuristicEvaluation.production_weight(
            tile.production_number
        )

        hexagon = state.board.topology.get_hex(hex_id)

        score = 0.0

        for vertex_id in hexagon.vertex_ids:

            building = state.buildings.get(vertex_id)

            if building is None:
                continue

            multiplier = (
                2 if building.building_type == BuildingType.CITY
                else 1
            )

            blocked_production = weight * multiplier

            if building.player_id == player_id:

                score -= blocked_production * 2

            else:

                score += blocked_production

        return score