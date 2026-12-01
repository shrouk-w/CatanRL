from dataclasses import dataclass

from ..ids import PlayerId
from ..enums import BuildingType


@dataclass(frozen=True, slots=True)
class Building:
    player_id: PlayerId
    building_type: BuildingType