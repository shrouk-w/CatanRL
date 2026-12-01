from dataclasses import dataclass

from ..enums import TerrainType, PortType
from ..ids import HexId, EdgeId
from .topology import BoardTopology


@dataclass(frozen=True, slots=True)
class HexTile:
    hex_id: HexId
    terrain: TerrainType
    production_number: int | None


@dataclass(frozen=True, slots=True)
class Port:
    edge_id: EdgeId
    port_type: PortType


@dataclass(frozen=True, slots=True)
class Board:
    topology: BoardTopology
    tiles: tuple[HexTile, ...]
    ports: tuple[Port, ...]

    def get_tile(self, hex_id: HexId) -> HexTile:
        return self.tiles[hex_id]