from threading import local

from ..game_state import GameState
from ..ids import VertexId, EdgeId, PlayerId


class LongestRoadRules:

    MIN_LENGTH = 5
    BONUS_POINTS = 2
    _CACHE_SIZE = 8192
    _cache = local()

    @staticmethod
    def _dfs(
        state: GameState,
        player_id: PlayerId,
        vertex_id: VertexId,
        visited_edges: set[EdgeId],
    ) -> int:

        building = state.buildings.get(vertex_id)

        if visited_edges and building is not None:
            if building.player_id != player_id:
                return 0

        vertex = state.board.topology.get_vertex(vertex_id)

        max_length = 0

        for edge_id in vertex.edge_ids:

            if edge_id in visited_edges:
                continue

            if state.roads.get(edge_id) != player_id:
                continue

            edge = state.board.topology.get_edge(edge_id)

            v1_id, v2_id = edge.vertex_ids

            next_vertex_id = (
                v2_id if v1_id == vertex_id else v1_id
            )

            visited_edges.add(edge_id)

            length = 1 + LongestRoadRules._dfs(
                state,
                player_id,
                next_vertex_id,
                visited_edges,
            )

            visited_edges.remove(edge_id)

            max_length = max(max_length, length)

        return max_length

    @staticmethod
    def calculate_length(
        state: GameState,
        player_id: PlayerId,
    ) -> int:

        cache = LongestRoadRules._cache
        topology = state.board.topology
        if getattr(cache, "topology", None) is not topology:
            cache.topology = topology
            cache.lengths = {}

        key = (
            player_id,
            tuple(edge for edge, owner in state.roads.items() if owner == player_id),
            tuple(vertex for vertex, building in state.buildings.items()
                  if building.player_id != player_id),
        )
        length = cache.lengths.get(key)
        if length is None:
            length = LongestRoadRules._calculate_length(state, player_id)
            if len(cache.lengths) >= LongestRoadRules._CACHE_SIZE:
                cache.lengths.clear()
            cache.lengths[key] = length

        return length

    @staticmethod
    def _calculate_length(state: GameState, player_id: PlayerId) -> int:

        start_vertices: set[VertexId] = set()

        for edge_id, owner_id in state.roads.items():

            if owner_id != player_id:
                continue

            edge = state.board.topology.get_edge(edge_id)

            start_vertices.update(edge.vertex_ids)

        max_length = 0

        for vertex_id in start_vertices:

            length = LongestRoadRules._dfs(
                state,
                player_id,
                vertex_id,
                set(),
            )

            max_length = max(max_length, length)

        return max_length

    @staticmethod
    def update_owner(state: GameState) -> None:

        lengths = {}

        for player in state.players:
            lengths[player.id] = LongestRoadRules.calculate_length(
                state, player.id
            )

        max_length = max(lengths.values())

        if max_length < LongestRoadRules.MIN_LENGTH:
            state.longest_road_owner_id = None
            return

        candidates = []

        for player_id, length in lengths.items():

            if length == max_length:
                candidates.append(player_id)

        if len(candidates) == 1:
            state.longest_road_owner_id = candidates[0]

        elif state.longest_road_owner_id not in candidates:
            state.longest_road_owner_id = None