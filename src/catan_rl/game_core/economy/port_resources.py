from types import MappingProxyType

from ..enums import PortType, ResourceType


PORT_RESOURCES = MappingProxyType({
    PortType.GENERIC: None,
    PortType.WOOD: ResourceType.WOOD,
    PortType.BRICK: ResourceType.BRICK,
    PortType.WOOL: ResourceType.WOOL,
    PortType.GRAIN: ResourceType.GRAIN,
    PortType.ORE: ResourceType.ORE,
})