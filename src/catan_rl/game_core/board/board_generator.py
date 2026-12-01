from random import Random

from ..ids import HexId, VertexId, EdgeId
from ..enums import (
    VertexDirection,
    EdgeDirection,
    TerrainType,
    PortType,
)
from .coordinates import (
    HexCoordinates,
    VertexCoordinates,
    EdgeCoordinates,
)
from .topology import BoardTopology, Hex, Vertex, Edge
from .board import Board, HexTile, Port


class BoardGenerator:
    BOARD_RADIUS = 2

    def generate_topology(self) -> BoardTopology:
        hexes: list[Hex] = []

        vertex_lookup: dict[VertexCoordinates, VertexId] = {}
        edge_lookup: dict[EdgeCoordinates, EdgeId] = {}

        for r in range(-self.BOARD_RADIUS, self.BOARD_RADIUS + 1):
            for q in range(-self.BOARD_RADIUS, self.BOARD_RADIUS + 1):

                if max(abs(q), abs(r), abs(q + r)) > self.BOARD_RADIUS:
                    continue

                coordinates = HexCoordinates(q, r)

                vertex_ids = self._get_vertex_ids(
                    coordinates, vertex_lookup
                )

                edge_ids = self._get_edge_ids(
                    coordinates, edge_lookup
                )

                hexes.append(
                    Hex(
                        id=HexId(len(hexes)),
                        coordinates=coordinates,
                        vertex_ids=vertex_ids,
                        edge_ids=edge_ids,
                    )
                )

        edges = self._create_edges(hexes, edge_lookup)
        vertices = self._create_vertices(
            hexes, edges, vertex_lookup
        )

        return BoardTopology(
            hexes=tuple(hexes),
            vertices=tuple(vertices),
            edges=tuple(edges),
        )

    def _get_vertex_coordinates(
        self, coordinates: HexCoordinates
    ) -> tuple[VertexCoordinates, ...]:

        q = coordinates.q
        r = coordinates.r

        return ( # create clock-wise to keep indexes correct
            VertexCoordinates(q, r, VertexDirection.N),
            VertexCoordinates(q + 1, r - 1, VertexDirection.S),
            VertexCoordinates(q, r + 1, VertexDirection.N),
            VertexCoordinates(q, r, VertexDirection.S),
            VertexCoordinates(q - 1, r + 1, VertexDirection.N),
            VertexCoordinates(q, r - 1, VertexDirection.S),
        )

    def _get_edge_coordinates(
        self, coordinates: HexCoordinates
    ) -> tuple[EdgeCoordinates, ...]:

        q = coordinates.q
        r = coordinates.r

        return ( # create clock-wise to keep indexes correct
            EdgeCoordinates(q, r, EdgeDirection.NE),
            EdgeCoordinates(q + 1, r, EdgeDirection.W),
            EdgeCoordinates(q, r + 1, EdgeDirection.NW),
            EdgeCoordinates(q - 1, r + 1, EdgeDirection.NE),
            EdgeCoordinates(q, r, EdgeDirection.W),
            EdgeCoordinates(q, r, EdgeDirection.NW),
        )

    def _get_vertex_ids(
        self,
        coordinates: HexCoordinates,
        vertex_lookup: dict[VertexCoordinates, VertexId],
    ) -> tuple[VertexId, ...]:

        vertex_ids: list[VertexId] = []

        for position in self._get_vertex_coordinates(coordinates):

            if position not in vertex_lookup:
                vertex_lookup[position] = VertexId(len(vertex_lookup))

            vertex_ids.append(vertex_lookup[position])

        return tuple(vertex_ids)

    def _get_edge_ids(
        self,
        coordinates: HexCoordinates,
        edge_lookup: dict[EdgeCoordinates, EdgeId],
    ) -> tuple[EdgeId, ...]:

        edge_ids: list[EdgeId] = []

        for position in self._get_edge_coordinates(coordinates):

            if position not in edge_lookup:
                edge_lookup[position] = EdgeId(len(edge_lookup))

            edge_ids.append(edge_lookup[position])

        return tuple(edge_ids)

    def _create_edges(
        self,
        hexes: list[Hex],
        edge_lookup: dict[EdgeCoordinates, EdgeId],
    ) -> list[Edge]:

        edges: list[Edge] = []

        for coordinates, edge_id in edge_lookup.items():

            hex_ids: list[HexId] = []
            connected_vertices: tuple[VertexId, VertexId] | None = None

            for hex_tile in hexes:

                if edge_id not in hex_tile.edge_ids:
                    continue

                hex_ids.append(hex_tile.id)

                index = hex_tile.edge_ids.index(edge_id)

                # edges are 0-5, vertexes 0-5, edge 3 will have vertexes 3 and 4 around it, edge 5 will have vertex 5 and 0
                v1 = hex_tile.vertex_ids[index]
                v2 = hex_tile.vertex_ids[(index + 1) % 6]

                connected_vertices = (min(v1, v2), max(v1, v2))

            if connected_vertices is None:
                raise ValueError("Edge does not belong to any hex.")

            edges.append(
                Edge(
                    id=edge_id,
                    coordinates=coordinates,
                    vertex_ids=connected_vertices,
                    hex_ids=tuple(hex_ids),
                )
            )

        return edges

    def _create_vertices(
        self,
        hexes: list[Hex],
        edges: list[Edge],
        vertex_lookup: dict[VertexCoordinates, VertexId],
    ) -> list[Vertex]:

        vertices: list[Vertex] = []

        for coordinates, vertex_id in vertex_lookup.items():

            hex_ids: list[HexId] = []
            edge_ids: list[EdgeId] = []
            neighbor_ids: list[VertexId] = []

            for hex_tile in hexes:
                if vertex_id in hex_tile.vertex_ids:
                    hex_ids.append(hex_tile.id)

            for edge in edges:
                v1, v2 = edge.vertex_ids

                if vertex_id == v1:
                    edge_ids.append(edge.id)
                    neighbor_ids.append(v2)

                elif vertex_id == v2:
                    edge_ids.append(edge.id)
                    neighbor_ids.append(v1)

            vertices.append(
                Vertex(
                    id=vertex_id,
                    coordinates=coordinates,
                    hex_ids=tuple(hex_ids),
                    edge_ids=tuple(edge_ids),
                    neighbor_ids=tuple(sorted(neighbor_ids)),
                )
            )

        return vertices


    def generate_board(
        self,
        topology: BoardTopology,
        seed: int | None = None,
    ) -> Board:

        rng = Random(seed)

        tiles = self._generate_tiles(topology, rng)
        ports = self._generate_ports(topology, rng)

        return Board(
            topology=topology,
            tiles=tiles,
            ports=ports,
        )

    def _generate_terrains(
        self,
        rng: Random,
    ) -> list[TerrainType]:

        terrains = (
            [TerrainType.FOREST] * 4
            + [TerrainType.PASTURE] * 4
            + [TerrainType.FIELDS] * 4
            + [TerrainType.HILLS] * 3
            + [TerrainType.MOUNTAINS] * 3
            + [TerrainType.DESERT]
        )

        rng.shuffle(terrains)

        return terrains

    def _generate_production_numbers(
        self,
        topology: BoardTopology,
        terrains: list[TerrainType],
        rng: Random,
    ) -> list[int | None]:

        numbers = (
            [2]
            + [3] * 2
            + [4] * 2
            + [5] * 2
            + [6] * 2
            + [8] * 2
            + [9] * 2
            + [10] * 2
            + [11] * 2
            + [12]
        )

        while True:
            rng.shuffle(numbers)

            production_numbers: list[int | None] = []
            number_index = 0

            for terrain in terrains:

                if terrain == TerrainType.DESERT:
                    production_numbers.append(None)
                else:
                    production_numbers.append(numbers[number_index])
                    number_index += 1

            if self._are_production_numbers_valid(
                topology, production_numbers
            ):
                return production_numbers

    def _are_production_numbers_valid(
        self,
        topology: BoardTopology,
        production_numbers: list[int | None],
    ) -> bool:

        for edge in topology.edges:

            if len(edge.hex_ids) != 2:
                continue

            hex1_id, hex2_id = edge.hex_ids

            number1 = production_numbers[hex1_id]
            number2 = production_numbers[hex2_id]

            if number1 in (6, 8) and number2 in (6, 8):
                return False

        return True

    def _generate_tiles(
        self,
        topology: BoardTopology,
        rng: Random,
    ) -> tuple[HexTile, ...]:

        terrains = self._generate_terrains(rng)

        production_numbers = self._generate_production_numbers(
            topology, terrains, rng
        )

        tiles: list[HexTile] = []

        for hex_tile in topology.hexes:

            tiles.append(
                HexTile(
                    hex_id=hex_tile.id,
                    terrain=terrains[hex_tile.id],
                    production_number=production_numbers[hex_tile.id],
                )
            )

        return tuple(tiles)

    def _generate_ports(
        self,
        topology: BoardTopology,
        rng: Random,
    ) -> tuple[Port, ...]:

        port_coordinates = (
            EdgeCoordinates(0, -2, EdgeDirection.NW),
            EdgeCoordinates(1, -2, EdgeDirection.NE),
            EdgeCoordinates(3, -1, EdgeDirection.W),
            EdgeCoordinates(2, 1, EdgeDirection.NW),
            EdgeCoordinates(1, 2, EdgeDirection.W),
            EdgeCoordinates(-2, 3, EdgeDirection.NE),
            EdgeCoordinates(-3, 2, EdgeDirection.NE),
            EdgeCoordinates(-2, 0, EdgeDirection.W),
            EdgeCoordinates(-1, -1, EdgeDirection.W),
        )

        port_types = (
            [PortType.GENERIC] * 4
            + [
                PortType.WOOD,
                PortType.BRICK,
                PortType.WOOL,
                PortType.GRAIN,
                PortType.ORE,
            ]
        )

        rng.shuffle(port_types)

        edge_lookup = {
            edge.coordinates: edge.id
            for edge in topology.edges
        }

        ports: list[Port] = []

        for index, coordinates in enumerate(port_coordinates):
            edge_id = edge_lookup[coordinates]

            ports.append(
                Port(
                    edge_id=edge_id,
                    port_type=port_types[index],
                )
            )

        return tuple(ports)