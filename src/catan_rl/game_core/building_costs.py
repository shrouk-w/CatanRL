from types import MappingProxyType #read only

from .enums import ResourceType


class BuildingCosts:

    ROAD = MappingProxyType({
        ResourceType.WOOD: 1,
        ResourceType.BRICK: 1,
    })

    SETTLEMENT = MappingProxyType({
        ResourceType.WOOD: 1,
        ResourceType.BRICK: 1,
        ResourceType.WOOL: 1,
        ResourceType.GRAIN: 1,
    })

    CITY = MappingProxyType({
        ResourceType.GRAIN: 2,
        ResourceType.ORE: 3,
    })