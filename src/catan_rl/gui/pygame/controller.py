from math import dist, sqrt

import pygame

from ...game_core.game import Game
from ...game_core.actions.action import Action
from ...game_core.enums import ActionType
from .geometry import BoardGeometry
from .renderer import PygameRenderer

from ...agents.agent_registry import AgentRegistry
from ...game_core.enums import GamePhase

from .menu import MainMenu
from .simulation_panel import SimulationPanel


class PygameController:

    WIDTH = 1600
    HEIGHT = 1000
    FPS = 60

    def __init__(self) -> None:
        self.registry = AgentRegistry()

    def run(self) -> None:

        pygame.init()

        screen = pygame.display.set_mode(
            (self.WIDTH, self.HEIGHT),
            pygame.RESIZABLE,
        )

        pygame.display.set_caption("CatanRL")

        running = True

        while running:

            menu = MainMenu(self.registry)

            selection = menu.run(screen)

            if selection is None:
                break

            self.game, self.agents = selection

            running = self._run_game(screen)

        pygame.quit()

    def _handle_click(self, position, renderer):

        if not self._is_human_turn():
            return

        panel = renderer.panel

        actions = self.game.get_legal_actions()

        action = panel.get_clicked_action(position)

        if action is None:

            panel_x = (
                renderer.screen.get_width() - panel.width
            )

            if position[0] >= panel_x:
                return

            action = self._find_hovered_action(
                position,
                actions,
                renderer.geometry,
            )

        if action is not None and action in actions:

            self.game.apply_action(action)

            panel.buttons.clear()
            
    def _create_renderer(
        self,
        screen: pygame.Surface,
    ) -> PygameRenderer:

        width, height = screen.get_size()

        panel_width = int(width * 0.32)
        costs_width = int(width * 0.19)

        board_width = width - panel_width - costs_width

        hex_size = min(
            board_width / 11,
            height / 10,
        )

        geometry = BoardGeometry(
            hex_size=hex_size,
            origin=(
                costs_width + board_width / 2,
                height / 2,
            ),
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

            match action.action_type:

                case ActionType.BUILD_SETTLEMENT | ActionType.BUILD_CITY:

                    if action.vertex_id is None:
                        continue

                    vertex = topology.get_vertex(
                        action.vertex_id
                    )

                    position = geometry.vertex_position(
                        vertex.coordinates
                    )

                    distance = dist(mouse_position, position)

                case ActionType.BUILD_ROAD:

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

                case ActionType.MOVE_ROBBER:

                    if action.hex_id is None:
                        continue

                    hex_tile = topology.get_hex(
                        action.hex_id
                    )

                    center = geometry.hex_center(
                        hex_tile.coordinates
                    )

                    if self._point_inside_hex(
                        mouse_position,
                        center,
                        geometry.hex_size,
                    ):
                        return action

                    continue

                case _:
                    continue

            if (
                closest_action is None
                and distance < closest_distance
            ):
                closest_action = action
                closest_distance = distance

            elif distance < closest_distance:
                closest_action = action
                closest_distance = distance

            elif (
                distance == closest_distance
                and 
                action.action_type in (
                    ActionType.BUILD_SETTLEMENT,
                    ActionType.BUILD_CITY,
)
            ):
                closest_action = action

        return closest_action

    def _point_inside_hex(
        self,
        point: tuple[int, int],
        center: tuple[float, float],
        size: float,
    ) -> bool:

        dx = abs(point[0] - center[0])
        dy = abs(point[1] - center[1])

        return (
            dx <= sqrt(3) / 2 * size
            and dy <= size - dx / sqrt(3)
        )

    def _run_game(
        self,
        screen: pygame.Surface,
    ) -> bool:

        clock = pygame.time.Clock()

        renderer = self._create_renderer(screen)

        simulation_panel = SimulationPanel()

        last_action_time = pygame.time.get_ticks()

        while True:

            step_requested = False

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    return False

                elif event.type == pygame.VIDEORESIZE:

                    renderer = self._create_renderer(screen)

                    simulation_panel.buttons.clear()

                elif event.type == pygame.KEYDOWN:

                    match event.key:

                        case pygame.K_ESCAPE:
                            return True

                        case pygame.K_SPACE:
                            simulation_panel.paused = (
                                not simulation_panel.paused
                            )

                        case pygame.K_RIGHT:

                            if simulation_panel.paused:
                                step_requested = True

                        case pygame.K_UP:
                            simulation_panel.change_speed(1)

                        case pygame.K_DOWN:
                            simulation_panel.change_speed(-1)

                elif event.type == pygame.MOUSEBUTTONDOWN:

                    if event.button != 1:
                        continue

                    command = simulation_panel.get_command(
                        event.pos
                    )

                    match command:

                        case "menu":
                            return True

                        case "pause":
                            simulation_panel.paused = (
                                not simulation_panel.paused
                            )

                        case "slower":
                            simulation_panel.change_speed(-1)

                        case "faster":
                            simulation_panel.change_speed(1)

                        case "step":
                            step_requested = True

                        case None:

                            restart_rect = renderer.panel.restart_rect

                            if (
                                self.game.state.phase == GamePhase.FINISHED
                                and restart_rect is not None
                                and restart_rect.collidepoint(event.pos)
                            ):
                                return True

                            costs_width = int(
                                screen.get_width() * 0.19
                            )

                            if event.pos[0] < costs_width:
                                continue

                            if self._is_human_turn():

                                self._handle_click(
                                    event.pos,
                                    renderer,
                                )

                                last_action_time = (
                                    pygame.time.get_ticks()
                                )

            current_time = pygame.time.get_ticks()

            elapsed = current_time - last_action_time

            if (
                self.game.state.phase != GamePhase.FINISHED
                and not self._is_human_turn()
            ):

                if step_requested:

                    self._perform_agent_action()

                    last_action_time = pygame.time.get_ticks()

                elif not simulation_panel.paused:

                    if simulation_panel.unlimited:

                        for _ in range(1000):

                            if self.game.state.phase == GamePhase.FINISHED:
                                break

                            if self._is_human_turn():
                                break

                            self._perform_agent_action()

                        last_action_time = pygame.time.get_ticks()

                    elif elapsed >= simulation_panel.delay_ms:

                        self._perform_agent_action()

                        last_action_time = pygame.time.get_ticks()

            actions = self.game.get_legal_actions()

            hovered_action = None

            if self._is_human_turn():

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

            simulation_panel.render(screen)

            pygame.display.flip()

            clock.tick(self.FPS)

    def _is_human_turn(self) -> bool:

        player_id = self.game.state.current_player_id

        return self.agents[player_id] is None

    def _perform_agent_action(self) -> None:

        state = self.game.state

        agent = self.agents[state.current_player_id]

        if agent is None:
            return

        actions = self.game.get_legal_actions()

        action = agent.choose_action(
            state,
            actions,
        )

        self.game.apply_action(action)