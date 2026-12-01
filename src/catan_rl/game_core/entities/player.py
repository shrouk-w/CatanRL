from dataclasses import dataclass, field

from ..ids import PlayerId
from ..economy.resources import ResourceInventory


@dataclass(slots=True)
class Player:
    id: PlayerId

    resources: ResourceInventory = field( #force use ResourceInventory constructor
        default_factory=ResourceInventory
    )

    remaining_roads: int = 15
    remaining_settlements: int = 5
    remaining_cities: int = 4

    def copy(self) -> "Player":
        return Player(
            id=self.id,
            resources=self.resources.copy(),
            remaining_roads=self.remaining_roads,
            remaining_settlements=self.remaining_settlements,
            remaining_cities=self.remaining_cities,
        )