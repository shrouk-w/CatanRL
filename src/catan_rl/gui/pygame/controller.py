from math import dist

import pygame

from ...game_core.game import Game
from ...game_core.actions.action import Action
from ...game_core.enums import ActionType
from .geometry import BoardGeometry
from .renderer import PygameRenderer


class PygameController:
    WIDTH = 1600
    HEIGHT = 1000
    FPS = 60

    def __init__(self, game: Game) -> None:
        self.game = game

    def run(self) -> None:
        pygame.init()

        screen = pygame.display.set_mode(
            (self.WIDTH, self.HEIGHT),
            pygame.RESIZABLE,
        )

        pygame.display.set_caption("CatanRL")

        clock = pygame.time.Clock()

        renderer = self._create_renderer(screen)

        running = True

        while running:

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.VIDEORESIZE:
                    renderer = self._create_renderer(screen)

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:

                        actions = self.game.get_legal_actions()

                        action = self._find_hovered_action(
                            event.pos,
                            actions,
                            renderer.geometry,
                        )

                        if action is not None:
                            self.game.apply_action(action)

            actions = self.game.get_legal_actions()

            hovered_action = self._find_hovered_action(
                pygame.mouse.get_pos(),
                actions,
                renderer.geometry,
            )

            renderer.render(
                self.game.state,
                actions,
                hovered_action,
            )

            pygame.display.flip()

            clock.tick(self.FPS)

        pygame.quit()

    def _create_renderer(
        self,
        screen: pygame.Surface,
    ) -> PygameRenderer:

        width, height = screen.get_size()

        panel_width = int(width * 0.30)
        board_width = width - panel_width

        hex_size = min(board_width / 11, height / 10)

        geometry = BoardGeometry(
            hex_size=hex_size,
            origin=(board_width / 2, height / 2),
        )

        return PygameRenderer(
            screen,
            geometry,
            panel_width,
        )
    
    def _find_hovered_action(
        self,
        mouse_position: tuple[int, int],
        actions: list[Action],
        geometry: BoardGeometry,
    ) -> Action | None:

        topology = self.game.state.board.topology

        closest_action = None
        closest_distance = geometry.hex_size * 0.18

        for action in actions:

            if action.action_type in (
                ActionType.BUILD_SETTLEMENT,
                ActionType.BUILD_CITY,
            ):

                if action.vertex_id is None:
                    continue

                vertex = topology.get_vertex(
                    action.vertex_id
                )

                position = geometry.vertex_position(
                    vertex.coordinates
                )

                distance = dist(mouse_position, position)

            elif action.action_type == ActionType.BUILD_ROAD:

                if action.edge_id is None:
                    continue

                edge = topology.get_edge(action.edge_id)

                v1_id, v2_id = edge.vertex_ids

                start = geometry.vertex_position(
                    topology.get_vertex(v1_id).coordinates
                )

                end = geometry.vertex_position(
                    topology.get_vertex(v2_id).coordinates
                )

                distance = geometry.distance_to_segment(
                    mouse_position, start, end
                )

            else:
                continue

            if distance < closest_distance:
                closest_distance = distance
                closest_action = action

        return closest_action

