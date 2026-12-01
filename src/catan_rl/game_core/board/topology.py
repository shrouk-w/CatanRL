from dataclasses import dataclass

from ..ids import HexId, VertexId, EdgeId
from .coordinates import (
    HexCoordinates,
    VertexCoordinates,
    EdgeCoordinates,
)


@dataclass(frozen=True, slots=True)
class Hex:
    id: HexId
    coordinates: HexCoordinates
    vertex_ids: tuple[VertexId, ...]
    edge_ids: tuple[EdgeId, ...]


@dataclass(frozen=True, slots=True)
class Vertex:
    id: VertexId
    coordinates: VertexCoordinates
    hex_ids: tuple[HexId, ...]
    edge_ids: tuple[EdgeId, ...]
    neighbor_ids: tuple[VertexId, ...]


@dataclass(frozen=True, slots=True)
class Edge:
    id: EdgeId
    coordinates: EdgeCoordinates
    vertex_ids: tuple[VertexId, VertexId]
    hex_ids: tuple[HexId, ...]

@dataclass(frozen=True, slots=True)
class BoardTopology:
    hexes: tuple[Hex, ...]
    vertices: tuple[Vertex, ...]
    edges: tuple[Edge, ...]

    def get_hex(self, hex_id: HexId) -> Hex:
        return self.hexes[hex_id]

    def get_vertex(self, vertex_id: VertexId) -> Vertex:
        return self.vertices[vertex_id]

    def get_edge(self, edge_id: EdgeId) -> Edge:
        return self.edges[edge_id]