from ...game_core.game_state import GameState
from ...game_core.ids import PlayerId
from ...game_core.enums import (
    TerrainType,
    BuildingType,
    PortType,
    GamePhase,
)

from ...game_core.rules.scoring import ScoringRules
from ...game_core.rules.longest_road import LongestRoadRules

from .observation_features import ObservationFeatures


class MLPObservationEncoder:

    SIZE = 1143

    def encode(
        self,
        state: GameState,
        perspective_id: PlayerId,
        victory_points: int = 10,
    ) -> list[float]:

        observation = []

        observation.extend(self._encode_hexes(state))

        observation.extend(
            self._encode_vertices(state, perspective_id)
        )

        observation.extend(
            self._encode_edges(state, perspective_id)
        )

        observation.extend(self._encode_ports(state))

        observation.extend(
            self._encode_players(
                state,
                perspective_id,
                victory_points,
            )
        )

        observation.extend(
            ObservationFeatures.encode_resources(state.bank)
        )

        observation.extend(
            self._encode_game_info(
                state,
                perspective_id,
                victory_points,
            )
        )

        return observation

    def _encode_hexes(
        self,
        state: GameState,
    ) -> list[float]:

        values = []

        terrains = list(TerrainType)

        for tile in state.board.tiles:

            terrain_index = terrains.index(tile.terrain)

            values.extend(
                ObservationFeatures.one_hot(
                    terrain_index,
                    len(terrains),
                )
            )

            number = tile.production_number

            values.append(
                number / 12.0 if number is not None else 0.0
            )

            values.append(
                ObservationFeatures.production_probability(
                    number
                )
            )

            values.append(
                float(tile.hex_id == state.robber_hex_id)
            )

        return values

    def _encode_vertices(
        self,
        state: GameState,
        perspective_id: PlayerId,
    ) -> list[float]:

        values = []

        for vertex in state.board.topology.vertices:

            building = state.buildings.get(vertex.id)

            if building is None:

                owner_id = None
                building_index = 0

            else:

                owner_id = building.player_id

                building_index = (
                    1 if building.building_type
                    == BuildingType.SETTLEMENT
                    else 2
                )

            values.extend(
                ObservationFeatures.encode_owner(
                    owner_id,
                    perspective_id,
                )
            )

            values.extend(
                ObservationFeatures.one_hot(
                    building_index,
                    3,
                )
            )

        return values

    def _encode_edges(
        self,
        state: GameState,
        perspective_id: PlayerId,
    ) -> list[float]:

        values = []

        for edge in state.board.topology.edges:

            owner_id = state.roads.get(edge.id)

            values.extend(
                ObservationFeatures.encode_owner(
                    owner_id,
                    perspective_id,
                )
            )

        return values

    def _encode_ports(
        self,
        state: GameState,
    ) -> list[float]:

        values = []

        port_types = list(PortType)

        ports = sorted(
            state.board.ports,
            key=lambda port: port.edge_id,
        )

        for port in ports:

            port_index = port_types.index(port.port_type)

            values.extend(
                ObservationFeatures.one_hot(
                    port_index,
                    len(port_types),
                )
            )

        return values

    def _encode_players(
        self,
        state: GameState,
        perspective_id: PlayerId,
        victory_points: int,
    ) -> list[float]:

        values = []

        player_ids = ObservationFeatures.ordered_player_ids(
            perspective_id
        )

        for player_id in player_ids:

            player = state.get_player(player_id)

            values.extend(
                ObservationFeatures.encode_resources(
                    player.resources
                )
            )

            values.extend([
                player.remaining_roads / 15.0,
                player.remaining_settlements / 5.0,
                player.remaining_cities / 4.0,
            ])

            points = ScoringRules.calculate_points(
                state,
                player_id,
            )

            values.append(points / victory_points)

            road_length = LongestRoadRules.calculate_length(
                state,
                player_id,
            )

            values.append(road_length / 15.0)

        return values

    def _encode_game_info(
        self,
        state: GameState,
        perspective_id: PlayerId,
        victory_points: int,
    ) -> list[float]:

        values = []

        phases = list(GamePhase)

        phase_index = phases.index(state.phase)

        values.extend(
            ObservationFeatures.one_hot(
                phase_index,
                len(phases),
            )
        )

        values.extend(
            ObservationFeatures.encode_owner(
                state.longest_road_owner_id,
                perspective_id,
            )
        )

        values.append(state.setup_step / 8.0)

        setup_vertex_index = (
            0 if state.last_setup_vertex_id is None
            else state.last_setup_vertex_id + 1
        )

        values.extend(
            ObservationFeatures.one_hot(
                setup_vertex_index,
                55,
            )
        )

        dice_index = (
            0 if state.last_dice_roll is None
            else state.last_dice_roll - 1
        )

        values.extend(
            ObservationFeatures.one_hot(
                dice_index,
                12,
            )
        )

        values.append(state.turn_number / 100.0)

        values.append(victory_points / 10.0)

        return values