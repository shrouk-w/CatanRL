from ...game_core.game_state import GameState
from ...game_core.ids import PlayerId
from ...game_core.enums import (
    TerrainType,
    BuildingType,
    PortType,
)

from .graph_topology import GraphTopology
from .observation_features import ObservationFeatures


class GraphObservationEncoder:

    HEX_FEATURES = 9
    VERTEX_FEATURES = 9
    EDGE_FEATURES = 12
    GLOBAL_FEATURES = 71

    HEX_SIZE = (
        GraphTopology.HEX_COUNT * HEX_FEATURES
    )

    VERTEX_SIZE = (
        GraphTopology.VERTEX_COUNT * VERTEX_FEATURES
    )

    EDGE_SIZE = (
        GraphTopology.EDGE_COUNT * EDGE_FEATURES
    )

    SIZE = (
        HEX_SIZE
        + VERTEX_SIZE
        + EDGE_SIZE
        + GLOBAL_FEATURES
    )

    def encode(
        self,
        state: GameState,
        perspective_id: PlayerId,
        victory_points: int = 10,
    ) -> list[float]:

        observation = self._encode_hexes(state)

        observation.extend(
            self._encode_vertices(state, perspective_id)
        )

        observation.extend(
            self._encode_edges(state, perspective_id)
        )

        observation.extend(
            self._encode_global(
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

            values.extend(
                ObservationFeatures.one_hot(
                    terrains.index(tile.terrain),
                    len(terrains),
                )
            )

            number = tile.production_number

            values.extend([
                number / 12.0 if number is not None else 0.0,

                ObservationFeatures.production_probability(
                    number
                ),

                float(
                    tile.hex_id == state.robber_hex_id
                ),
            ])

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

            values.append(
                float(
                    vertex.id == state.last_setup_vertex_id
                )
            )

        return values

    def _encode_edges(
        self,
        state: GameState,
        perspective_id: PlayerId,
    ) -> list[float]:

        values = []

        port_types = list(PortType)

        ports = {
            port.edge_id: port.port_type
            for port in state.board.ports
        }

        for edge in state.board.topology.edges:

            owner_id = state.roads.get(edge.id)

            values.extend(
                ObservationFeatures.encode_owner(
                    owner_id,
                    perspective_id,
                )
            )

            port_type = ports.get(edge.id)

            port_index = (
                0 if port_type is None
                else port_types.index(port_type) + 1
            )

            values.extend(
                ObservationFeatures.one_hot(
                    port_index,
                    len(port_types) + 1,
                )
            )

        return values

    def _encode_global(
        self,
        state: GameState,
        perspective_id: PlayerId,
        victory_points: int,
    ) -> list[float]:

        values = ObservationFeatures.encode_players(
            state,
            perspective_id,
            victory_points,
        )

        values.extend(
            ObservationFeatures.encode_resources(
                state.bank
            )
        )

        values.extend(
            ObservationFeatures.encode_game_info(
                state,
                perspective_id,
                victory_points,
                include_setup_vertex=False,
            )
        )

        return values