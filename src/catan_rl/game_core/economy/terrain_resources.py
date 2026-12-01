from types import MappingProxyType

from ..enums import TerrainType, ResourceType


TERRAIN_RESOURCES = MappingProxyType({
    TerrainType.FOREST: ResourceType.WOOD,
    TerrainType.HILLS: ResourceType.BRICK,
    TerrainType.PASTURE: ResourceType.WOOL,
    TerrainType.FIELDS: ResourceType.GRAIN,
    TerrainType.MOUNTAINS: ResourceType.ORE,
    TerrainType.DESERT: None,
})