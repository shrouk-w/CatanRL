from ..game_state import GameState
from ..enums import BuildingType, ResourceType
from ..ids import PlayerId
from ..economy.resources import ResourceInventory
from ..economy.terrain_resources import TERRAIN_RESOURCES


class ProductionRules:

    @staticmethod
    def _calculate_demands(
        state: GameState,
        roll: int,
    ) -> dict[PlayerId, ResourceInventory]:

        demands = {
            player.id: ResourceInventory()
            for player in state.players
        }

        for tile in state.board.tiles:

            if tile.production_number != roll:
                continue

            if tile.hex_id == state.robber_hex_id:
                continue

            resource = TERRAIN_RESOURCES[tile.terrain]

            if resource is None:
                continue

            hex_tile = state.board.topology.get_hex(tile.hex_id)

            for vertex_id in hex_tile.vertex_ids:

                building = state.buildings.get(vertex_id)

                if building is None:
                    continue

                amount = (
                    2 if building.building_type == BuildingType.CITY
                    else 1
                )

                demands[building.player_id].add(resource, amount)

        return demands

    @staticmethod
    def _distribute_resources(
        state: GameState,
        demands: dict[PlayerId, ResourceInventory],
    ) -> None:

        for resource in ResourceType:

            total_demand = 0
            requesting_players = []

            for player in state.players:

                amount = demands[player.id].get(resource)

                if amount > 0:
                    total_demand += amount
                    requesting_players.append(player)

            available = state.bank.get(resource)

            if total_demand > available:

                if len(requesting_players) != 1:
                    continue

            for player in requesting_players:

                amount = min(
                    demands[player.id].get(resource),
                    state.bank.get(resource),
                )

                state.bank.remove(resource, amount)
                player.resources.add(resource, amount)

    @staticmethod
    def produce(state: GameState, roll: int) -> None:

        if roll == 7:
            return

        demands = ProductionRules._calculate_demands(
            state, roll
        )

        ProductionRules._distribute_resources(
            state, demands
        )