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


class GamePhase(Enum):
    SETUP_SETTLEMENT = "setup_settlement"
    SETUP_ROAD = "setup_road"
    ROLL_DICE = "roll_dice"
    MOVE_ROBBER = "move_robber"
    MAIN = "main"
    FINISHED = "finished"

class ActionType(Enum):
    BUILD_SETTLEMENT = "build_settlement"
    BUILD_ROAD = "build_road"
    BUILD_CITY = "build_city"
    ROLL_DICE = "roll_dice"
    MOVE_ROBBER = "move_robber"
    TRADE = "trade"
    END_TURN = "end_turn"