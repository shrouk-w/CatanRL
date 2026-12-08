import pygame

from ...game_core.game_state import GameState
from ...game_core.enums import TerrainType, BuildingType, PortType
from .geometry import BoardGeometry

from ...game_core.actions.action import Action
from ...game_core.enums import ActionType

from .panel import PlayerPanel

from ...game_core.economy.building_costs import BuildingCosts
from .panel import PlayerPanel

class PygameRenderer:
    BACKGROUND_COLOR = (35, 75, 110)
    BORDER_COLOR = (35, 35, 35)
    VERTEX_COLOR = (210, 210, 210)

    TERRAIN_COLORS = {
        TerrainType.FOREST: (45, 115, 65),
        TerrainType.HILLS: (180, 90, 55),
        TerrainType.PASTURE: (238, 238, 230),
        TerrainType.FIELDS: (225, 190, 65),
        TerrainType.MOUNTAINS: (135, 140, 150),
        TerrainType.DESERT: (220, 195, 145),
    }

    PLAYER_COLORS = (
        (230, 60, 60),
        (64, 140, 255),
        (255, 146, 43),
        (160, 100, 220),
    )

    PORT_LABELS = {
        PortType.GENERIC: "3:1",
        PortType.WOOD: "WOOD 2:1",
        PortType.BRICK: "BRICK 2:1",
        PortType.WOOL: "WOOL 2:1",
        PortType.GRAIN: "GRAIN 2:1",
        PortType.ORE: "ORE 2:1",
    }

    def __init__(
        self,
        screen: pygame.Surface,
        geometry: BoardGeometry,
        panel_width: int,
    ) -> None:
        self.screen = screen
        self.geometry = geometry

        self.scale = geometry.hex_size / 75

        self.font = pygame.font.Font(
            None, max(1, self._scaled(24))
        )

        self.number_font = pygame.font.Font(
            None, max(1, self._scaled(36))
        )

        self.port_font = pygame.font.Font(
            None, max(1, self._scaled(18))
        )

        self.panel = PlayerPanel(
            screen,
            panel_width,
            self.PLAYER_COLORS,
        )

    def render(
        self,
        state: GameState,
        actions: list[Action],
        hovered_action: Action | None = None,
    ) -> None:

        self.screen.fill(self.BACKGROUND_COLOR)

        self._draw_tiles(state)
        self._draw_ports(state)
        self._draw_edges(state)
        self._draw_vertices(state)

        self._draw_legal_actions(
            state, actions, hovered_action
        )

        self._draw_building_costs(state)

        self.panel.render(state, actions)

    def _scaled(self, value: float) -> int:
        return round(value * self.scale)

    def _draw_tiles(self, state: GameState) -> None:
        for hex_tile in state.board.topology.hexes:

            tile = state.board.get_tile(hex_tile.id)

            corners = self.geometry.hex_corners(
                hex_tile.coordinates
            )

            x, y = self.geometry.hex_center(
                hex_tile.coordinates
            )

            color = self.TERRAIN_COLORS[tile.terrain]

            pygame.draw.polygon(self.screen, color, corners)

            pygame.draw.polygon(
                self.screen,
                self.BORDER_COLOR,
                corners,
                width=max(1, self._scaled(2)),
            )

            text_color = (
                (35, 35, 35)
                if tile.terrain in (
                    TerrainType.PASTURE,
                    TerrainType.FIELDS,
                    TerrainType.DESERT,
                )
                else (255, 255, 255)
            )

            self._draw_text(
                tile.terrain.value.upper(),
                x,
                y - self._scaled(20),
                text_color,
            )

            if tile.production_number is not None:

                number_color = (
                    (190, 30, 30)
                    if tile.production_number in (6, 8)
                    else (30, 30, 30)
                )

                pygame.draw.circle(
                    self.screen,
                    (245, 230, 195),
                    (x, y + self._scaled(12)),
                    max(1, self._scaled(18)),
                )

                self._draw_text(
                    str(tile.production_number),
                    x,
                    y + self._scaled(12),
                    number_color,
                    self.number_font,
                )

            if tile.hex_id == state.robber_hex_id:
                self._draw_text(
                    "ROBBER",
                    x,
                    y + self._scaled(40),
                    text_color,
                )

    def _draw_edges(self, state: GameState) -> None:
        topology = state.board.topology

        for edge in topology.edges:

            v1_id, v2_id = edge.vertex_ids

            v1 = topology.get_vertex(v1_id)
            v2 = topology.get_vertex(v2_id)

            start = self.geometry.vertex_position(v1.coordinates)
            end = self.geometry.vertex_position(v2.coordinates)

            owner_id = state.roads.get(edge.id)

            if owner_id is None:
                color = self.BORDER_COLOR
                width = self._scaled(2)
            else:
                color = self.PLAYER_COLORS[owner_id]
                width = self._scaled(8)

            pygame.draw.line(
                self.screen,
                color,
                start,
                end,
                width=max(1, width),
            )

    def _draw_vertices(self, state: GameState) -> None:
        for vertex in state.board.topology.vertices:

            x, y = self.geometry.vertex_position(
                vertex.coordinates
            )

            building = state.buildings.get(vertex.id)

            if building is None:

                pygame.draw.circle(
                    self.screen,
                    self.VERTEX_COLOR,
                    (x, y),
                    max(1, self._scaled(4)),
                )

                continue

            color = self.PLAYER_COLORS[building.player_id]

            if building.building_type == BuildingType.SETTLEMENT:

                pygame.draw.circle(
                    self.screen,
                    self.BORDER_COLOR,
                    (x, y),
                    max(1, self._scaled(12)),
                )

                pygame.draw.circle(
                    self.screen,
                    color,
                    (x, y),
                    max(1, self._scaled(10)),
                )

            elif building.building_type == BuildingType.CITY:

                size = self._scaled(14)

                points = [
                    (x, y - size),
                    (x - size, y + size),
                    (x + size, y + size),
                ]

                pygame.draw.polygon(
                    self.screen,
                    color,
                    points,
                )

                pygame.draw.polygon(
                    self.screen,
                    self.BORDER_COLOR,
                    points,
                    width=max(1, self._scaled(2)),
                )

    def _draw_ports(self, state: GameState) -> None:
        topology = state.board.topology

        for port in state.board.ports:

            edge = topology.get_edge(port.edge_id)

            v1_id, v2_id = edge.vertex_ids

            v1 = topology.get_vertex(v1_id)
            v2 = topology.get_vertex(v2_id)

            start = self.geometry.vertex_position(v1.coordinates)
            end = self.geometry.vertex_position(v2.coordinates)

            edge_x, edge_y = self.geometry.midpoint(start, end)

            hex_tile = topology.get_hex(edge.hex_ids[0])

            hex_x, hex_y = self.geometry.hex_center(
                hex_tile.coordinates
            )

            port_x = edge_x + (edge_x - hex_x) * 0.7
            port_y = edge_y + (edge_y - hex_y) * 0.7

            port_position = (port_x, port_y)

            pygame.draw.line(
                self.screen,
                (200, 220, 235),
                start,
                port_position,
                width=max(1, self._scaled(2)),
            )

            pygame.draw.line(
                self.screen,
                (200, 220, 235),
                end,
                port_position,
                width=max(1, self._scaled(2)),
            )

            label = self.PORT_LABELS[port.port_type]

            surface = self.port_font.render(
                label, True, (255, 255, 255)
            )

            rect = surface.get_rect(
                center=(round(port_x), round(port_y))
            )

            background = rect.inflate(
                self._scaled(12),
                self._scaled(8),
            )

            pygame.draw.rect(
                self.screen,
                (25, 50, 75),
                background,
                border_radius=self._scaled(5),
            )

            self.screen.blit(surface, rect)

    def _draw_text(
        self,
        text: str,
        x: float,
        y: float,
        color: tuple[int, int, int] = (255, 255, 255),
        font: pygame.font.Font | None = None,
    ) -> None:

        if font is None:
            font = self.font

        surface = font.render(text, True, color)

        rect = surface.get_rect(center=(round(x), round(y)))

        self.screen.blit(surface, rect)

    def _draw_legal_actions(
        self,
        state: GameState,
        actions: list[Action],
        hovered_action: Action | None,
    ) -> None:

        topology = state.board.topology

        color = self.PLAYER_COLORS[
            state.current_player_id
        ]

        for action in actions:

            hovered = action == hovered_action

            match action.action_type:

                case ActionType.BUILD_SETTLEMENT:

                    if action.vertex_id is None:
                        continue

                    vertex = topology.get_vertex(
                        action.vertex_id
                    )

                    position = self.geometry.vertex_position(
                        vertex.coordinates
                    )

                    radius = max(
                        1, self._scaled(10 if hovered else 6)
                    )

                    pygame.draw.circle(
                        self.screen,
                        color,
                        position,
                        radius,
                    )

                    if hovered:
                        pygame.draw.circle(
                            self.screen,
                            (255, 255, 255),
                            position,
                            radius,
                            width=max(1, self._scaled(2)),
                        )

                case ActionType.BUILD_ROAD:

                    if action.edge_id is None:
                        continue

                    edge = topology.get_edge(action.edge_id)

                    v1_id, v2_id = edge.vertex_ids

                    start = self.geometry.vertex_position(
                        topology.get_vertex(v1_id).coordinates
                    )

                    end = self.geometry.vertex_position(
                        topology.get_vertex(v2_id).coordinates
                    )

                    if hovered:
                        pygame.draw.line(
                            self.screen,
                            (255, 255, 255),
                            start,
                            end,
                            width=max(1, self._scaled(12)),
                        )

                    pygame.draw.line(
                        self.screen,
                        color,
                        start,
                        end,
                        width=max(
                            1, self._scaled(8 if hovered else 3)
                        ),
                    )

                case ActionType.BUILD_CITY:

                    if action.vertex_id is None:
                        continue

                    vertex = topology.get_vertex(
                        action.vertex_id
                    )

                    x, y = self.geometry.vertex_position(
                        vertex.coordinates
                    )

                    size = self._scaled(
                        17 if hovered else 14
                    )

                    points = [
                        (x, y - size),
                        (x - size, y + size),
                        (x + size, y + size),
                    ]

                    if hovered:
                        pygame.draw.polygon(
                            self.screen,
                            color,
                            points,
                        )

                    pygame.draw.polygon(
                        self.screen,
                        (255, 255, 255),
                        points,
                        width=max(1, self._scaled(2)),
                    )

                case ActionType.MOVE_ROBBER:

                    if action.hex_id is None:
                        continue

                    hex_tile = topology.get_hex(
                        action.hex_id
                    )

                    corners = self.geometry.hex_corners(
                        hex_tile.coordinates
                    )

                    if hovered:

                        overlay = pygame.Surface(
                            self.screen.get_size(),
                            pygame.SRCALPHA,
                        )

                        pygame.draw.polygon(
                            overlay,
                            (255, 255, 255, 75),
                            corners,
                        )

                        self.screen.blit(overlay, (0, 0))

                    pygame.draw.polygon(
                        self.screen,
                        (255, 255, 255)
                        if hovered
                        else (220, 200, 80),
                        corners,
                        width=max(
                            1, self._scaled(5 if hovered else 2)
                        ),
                    )

    def _draw_game_info(self, state: GameState) -> None:

        width = self.screen.get_width()

        color = self.PLAYER_COLORS[
            state.current_player_id
        ]

        self._draw_text(
            f"Player {state.current_player_id + 1}",
            width / 2,
            self._scaled(20),
            color,
        )

        self._draw_text(
            state.phase.value.replace("_", " ").upper(),
            width / 2,
            self._scaled(40),
        )

    def _draw_building_costs(self, state: GameState) -> None:

        costs_width = int(self.screen.get_width() * 0.19)

        scale = min(
            costs_width / 310,
            self.screen.get_height() / 560,
        )

        def scaled(value):
            return max(1, round(value * scale))

        background = pygame.Rect(
            scaled(15),
            scaled(15),
            scaled(280),
            scaled(245),
        )

        pygame.draw.rect(
            self.screen,
            (25, 43, 60),
            background,
            border_radius=scaled(8),
        )

        font = pygame.font.Font(None, scaled(24))
        small_font = pygame.font.Font(None, scaled(16))

        title = font.render(
            "BUILDING COSTS",
            True,
            (235, 235, 235),
        )

        self.screen.blit(
            title,
            (scaled(25), scaled(25)),
        )

        costs = [
            ("Road", BuildingCosts.ROAD),
            ("Settlement", BuildingCosts.SETTLEMENT),
            ("City", BuildingCosts.CITY),
        ]

        player = state.get_current_player()

        for index, (name, cost) in enumerate(costs):

            y = 55 + index * 65

            can_afford = player.resources.can_afford(cost)

            title_color = (
                (130, 230, 150)
                if can_afford
                else (235, 235, 235)
            )

            label = font.render(name, True, title_color)

            self.screen.blit(
                label,
                (scaled(25), scaled(y)),
            )

            x = 25

            for resource, amount in cost.items():

                for _ in range(amount):

                    rect = pygame.Rect(
                        scaled(x),
                        scaled(y + 23),
                        scaled(48),
                        scaled(30),
                    )

                    color = PlayerPanel.RESOURCE_COLORS[resource]

                    pygame.draw.rect(
                        self.screen,
                        color,
                        rect,
                        border_radius=scaled(4),
                    )

                    text_color = (
                        (30, 30, 30)
                        if resource.value in ("wool", "grain")
                        else (255, 255, 255)
                    )

                    text = small_font.render(
                        resource.value.upper(),
                        True,
                        text_color,
                    )

                    self.screen.blit(
                        text,
                        text.get_rect(center=rect.center),
                    )

                    x += 50