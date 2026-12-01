from ..game_core.board.board import Board, HexTile
from ..game_core.enums import TerrainType, PortType
from ..game_core.game_state import GameState


class ConsoleRenderer:
    RESET = "\033[0m"

    TERRAIN_COLORS = {
        TerrainType.FOREST: "\033[42m",
        TerrainType.HILLS: "\033[41m",
        TerrainType.PASTURE: "\033[47m",
        TerrainType.FIELDS: "\033[43m",
        TerrainType.MOUNTAINS: "\033[100m",
        TerrainType.DESERT: "\033[103m",
    }

    TERRAIN_LABELS = {
        TerrainType.FOREST: "WOOD",
        TerrainType.HILLS: "BRICK",
        TerrainType.PASTURE: "WOOL",
        TerrainType.FIELDS: "GRAIN",
        TerrainType.MOUNTAINS: "ORE",
        TerrainType.DESERT: "DESERT",
    }

    TILE_WIDTH = 12

    def render(self, board: Board) -> None:
        print("\nCATAN BOARD\n")

        self._render_tiles(board)
        self._render_ports(board)

    def _render_tiles(self, board: Board) -> None:
        rows: dict[int, list[HexTile]] = {}

        for hex_tile in board.topology.hexes:
            r = hex_tile.coordinates.r

            if r not in rows:
                rows[r] = []

            rows[r].append(board.get_tile(hex_tile.id))

        max_row_length = max(len(row) for row in rows.values())

        for r in sorted(rows):
            row = rows[r]

            indent = " " * (
                (max_row_length - len(row)) * self.TILE_WIDTH // 2
            )

            lines = [self._format_tile(tile) for tile in row]

            print(indent + "".join(line[0] for line in lines))
            print(indent + "".join(line[1] for line in lines))
            print()

    def _format_tile(
        self,
        tile: HexTile,
    ) -> tuple[str, str]:

        color = self.TERRAIN_COLORS[tile.terrain]
        label = self.TERRAIN_LABELS[tile.terrain]

        number = (
            str(tile.production_number)
            if tile.production_number is not None
            else "--"
        )

        first_line = f"H{tile.hex_id:02d}"
        second_line = f"{label} {number}"

        return (
            color + first_line.center(self.TILE_WIDTH - 1) + self.RESET + " ",
            color + second_line.center(self.TILE_WIDTH - 1) + self.RESET + " ",
        )

    def _render_ports(self, board: Board) -> None:
        print("PORTS\n")

        for port in board.ports:
            edge = board.topology.get_edge(port.edge_id)

            if port.port_type == PortType.GENERIC:
                trade = "3:1 ANY"
            else:
                trade = f"2:1 {port.port_type.value.upper()}"

            print(
                f"Edge {port.edge_id:02d} | "
                f"Vertices {edge.vertex_ids} | "
                f"{trade}"
            )

    def render_state(self, state: GameState) -> None:
        self.render(state.board)

        print("\nGAME STATE\n")

        print(f"Phase: {state.phase.value}")
        print(f"Turn: {state.turn_number}")
        print(f"Current player: P{state.current_player_id + 1}")
        print(f"Robber: H{state.robber_hex_id:02d}")

        print("\nPLAYERS\n")

        for player in state.players:
            print(f"Player {player.id + 1}")

            for resource, amount in player.resources.to_dict().items():
                print(f"  {resource.value}: {amount}")

            print(f"  Roads: {player.remaining_roads}")
            print(f"  Settlements: {player.remaining_settlements}")
            print(f"  Cities: {player.remaining_cities}")
            print()

        print("BANK\n")

        for resource, amount in state.bank.to_dict().items():
            print(f"  {resource.value}: {amount}")