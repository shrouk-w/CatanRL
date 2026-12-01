from dataclasses import dataclass

from ..enums import ActionType, ResourceType
from ..ids import VertexId, EdgeId, HexId


@dataclass(frozen=True, slots=True)
class Action:
    action_type: ActionType

    vertex_id: VertexId | None = None
    edge_id: EdgeId | None = None
    hex_id: HexId | None = None

    give_resource: ResourceType | None = None
    receive_resource: ResourceType | None = None