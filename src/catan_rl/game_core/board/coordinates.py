from dataclasses import dataclass

from ..enums import VertexDirection, EdgeDirection


@dataclass(frozen=True, slots=True)
class HexCoordinates:
    q: int
    r: int


@dataclass(frozen=True, slots=True)
class VertexCoordinates:
    q: int
    r: int
    direction: VertexDirection


@dataclass(frozen=True, slots=True)
class EdgeCoordinates:
    q: int
    r: int
    direction: EdgeDirection