from enum import Enum

class ResourceType(Enum):
    WOOD = "wood"
    BRICK = "brick"
    WOOL = "wool"
    GRAIN = "grain"
    ORE = "ore"

class TerrainType(Enum):
    FOREST = "forest"
    HILLS = "hills"
    PASTURE = "pasture"
    FIELDS = "fields"
    MOUNTAINS = "mountains"
    DESERT = "desert"

class BuildingType(Enum):
    SETTLEMENT = "settlement"
    CITY = "city"


class VertexDirection(Enum):
    N = "N"
    S = "S"

class EdgeDirection(Enum):
    NW = "NW"
    NE = "NE"
    W = "W"


class PortType(Enum):
    GENERIC = "generic"
    WOOD = "wood"
    BRICK = "brick"
    WOOL = "wool"
    GRAIN = "grain"
    ORE = "ore"