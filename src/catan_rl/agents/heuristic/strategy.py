from dataclasses import dataclass

from ...game_core.enums import ResourceType, ActionType


@dataclass(frozen=True, slots=True)
class HeuristicStrategy:

    name: str

    preferred_resources: tuple[ResourceType, ...]

    resource_weight: float

    diversity_weight: float

    building_priority: tuple[ActionType, ...]


BALANCED = HeuristicStrategy(
    name="Balanced",
    preferred_resources=(),
    resource_weight=1.0,
    diversity_weight=3.0,
    building_priority=(
        ActionType.BUILD_SETTLEMENT,
        ActionType.BUILD_CITY,
        ActionType.BUILD_ROAD,
    ),
)


EXPANSION = HeuristicStrategy(
    name="Expansion",
    preferred_resources=(
        ResourceType.WOOD,
        ResourceType.BRICK,
    ),
    resource_weight=2.0,
    diversity_weight=2.0,
    building_priority=(
        ActionType.BUILD_SETTLEMENT,
        ActionType.BUILD_ROAD,
        ActionType.BUILD_CITY,
    ),
)


CITY = HeuristicStrategy(
    name="City",
    preferred_resources=(
        ResourceType.GRAIN,
        ResourceType.ORE,
    ),
    resource_weight=2.0,
    diversity_weight=1.0,
    building_priority=(
        ActionType.BUILD_CITY,
        ActionType.BUILD_SETTLEMENT,
        ActionType.BUILD_ROAD,
    ),
)