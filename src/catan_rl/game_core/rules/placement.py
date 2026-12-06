from ..game_state import GameState
from ..ids import VertexId


def can_place_settlement(
    state: GameState,
    vertex_id: VertexId,
) -> bool:

    if vertex_id in state.buildings:
        return False

    vertex = state.board.topology.get_vertex(vertex_id)

    for neighbor_id in vertex.neighbor_ids:
        if neighbor_id in state.buildings:
            return False

    return True