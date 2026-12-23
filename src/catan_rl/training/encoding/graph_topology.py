from dataclasses import dataclass

from ...game_core.board.topology import BoardTopology


@dataclass(frozen=True, slots=True)
class GraphTopology:

    HEX_COUNT = 19
    VERTEX_COUNT = 54
    EDGE_COUNT = 72

    HEX_OFFSET = 0
    VERTEX_OFFSET = HEX_COUNT
    EDGE_OFFSET = HEX_COUNT + VERTEX_COUNT

    NODE_COUNT = HEX_COUNT + VERTEX_COUNT + EDGE_COUNT

    connections: tuple[tuple[int, int], ...]

    @classmethod
    def from_topology(
        cls,
        topology: BoardTopology,
    ) -> "GraphTopology":

        if (
            len(topology.hexes) != cls.HEX_COUNT
            or len(topology.vertices) != cls.VERTEX_COUNT
            or len(topology.edges) != cls.EDGE_COUNT
        ):
            raise ValueError("Unsupported board topology")

        connections = set()

        def connect(first: int, second: int) -> None:

            connections.add((first, second))
            connections.add((second, first))

        for hex_tile in topology.hexes:

            hex_node = cls.HEX_OFFSET + hex_tile.id

            for vertex_id in hex_tile.vertex_ids:

                connect(
                    hex_node,
                    cls.VERTEX_OFFSET + vertex_id,
                )

            for edge_id in hex_tile.edge_ids:

                connect(
                    hex_node,
                    cls.EDGE_OFFSET + edge_id,
                )

        for edge in topology.edges:

            edge_node = cls.EDGE_OFFSET + edge.id

            for vertex_id in edge.vertex_ids:

                connect(
                    edge_node,
                    cls.VERTEX_OFFSET + vertex_id,
                )

        return cls(
            connections=tuple(sorted(connections)),
        )