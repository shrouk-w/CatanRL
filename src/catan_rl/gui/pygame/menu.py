import pygame

from ...agents.agent import Agent
from ...agents.agent_registry import AgentRegistry
from ...game_core.game import Game
from ...game_core.config import GameConfig


class MainMenu:

    BACKGROUND = (25, 43, 60)
    CARD_COLOR = (38, 62, 83)
    BUTTON_COLOR = (55, 110, 150)
    TEXT_COLOR = (235, 235, 235)

    PLAYER_COLORS = (
        (230, 60, 60),
        (64, 140, 255),
        (255, 146, 43),
        (160, 100, 220),
    )

    def __init__(self, registry: AgentRegistry) -> None:

        self.registry = registry
        self.registry.refresh()

        self.selected = [0, 1, 1, 1]

        self.victory_points = 10

        self.seed_text = ""
        self.editing_seed = False

        self.buttons = []

    def run(
        self,
        screen: pygame.Surface,
    ) -> tuple[Game, tuple[Agent | None, ...]] | None:

        clock = pygame.time.Clock()

        while True:

            self._render(screen)

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    return None

                if event.type == pygame.KEYDOWN:

                    if event.key == pygame.K_ESCAPE:
                        return None

                    if self.editing_seed:

                        if event.key == pygame.K_BACKSPACE:
                            self.seed_text = self.seed_text[:-1]

                        elif event.key == pygame.K_RETURN:
                            self.editing_seed = False

                        elif event.unicode.isascii() and event.unicode.isdigit():
                            if len(self.seed_text) < 12:
                                self.seed_text += event.unicode

                if (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button == 1
                ):

                    self.editing_seed = False

                    for rect, command, value in self.buttons:

                        if not rect.collidepoint(event.pos):
                            continue

                        match command:

                            case "previous":
                                self._change_agent(value, -1)

                            case "next":
                                self._change_agent(value, 1)

                            case "points":
                                self.victory_points = max(
                                    3,
                                    min(
                                        15,
                                        self.victory_points + value,
                                    ),
                                )

                            case "seed":
                                self.editing_seed = True

                            case "refresh":
                                self.registry.refresh()
                                self.selected = [0, 1, 1, 1]

                            case "start":
                                return self._create_game()

                        break

            pygame.display.flip()
            clock.tick(60)

    def _create_game(self):

        seed = (
            int(self.seed_text)
            if self.seed_text
            else None
        )

        game = Game(
            seed=seed,
            config=GameConfig(
                victory_points=self.victory_points
            ),
        )

        agents = tuple(
            self.registry.create_agent(
                self.registry.options[index],
                seed=None if seed is None else seed + 1000 + player_id,
            )
            for player_id, index in enumerate(self.selected)
        )

        return game, agents

    def _change_agent(self, player_id, direction):

        count = len(self.registry.options)

        index = self.selected[player_id]

        for _ in range(count):

            index = (index + direction) % count

            if self.registry.options[index].available:

                self.selected[player_id] = index

                return

    def _render(self, screen):

        self.screen = screen
        self.buttons.clear()

        width, height = screen.get_size()

        self.scale = min(
            width / 650,
            height / 720,
        )

        self.origin_x = (
            width - 600 * self.scale
        ) / 2

        self.origin_y = (
            height - 680 * self.scale
        ) / 2

        self.font = pygame.font.Font(
            None, self._scaled(27)
        )

        self.title_font = pygame.font.Font(
            None, self._scaled(52)
        )

        screen.fill(self.BACKGROUND)

        self._text(
            "CatanRL",
            300, 30,
            font=self.title_font,
        )

        self._text("NEW GAME", 300, 70)

        for player_id in range(4):

            y = 105 + player_id * 85

            pygame.draw.rect(
                screen,
                self.CARD_COLOR,
                self._rect(10, y, 580, 72),
                border_radius=self._scaled(8),
            )

            color = self.PLAYER_COLORS[player_id]

            self._text(
                f"Player {player_id + 1}",
                85, y + 36,
                color=color,
            )

            self._button(
                "<",
                170, y + 14, 45, 44,
                "previous", player_id,
            )

            option = self.registry.options[
                self.selected[player_id]
            ]

            self._text(
                option.name,
                370, y + 36,
            )

            self._button(
                ">",
                540, y + 14, 40, 44,
                "next", player_id,
            )

        self._text(
            "Victory points", 115, 470
        )

        self._button(
            "-", 320, 449, 50, 42,
            "points", -1,
        )

        self._text(
            str(self.victory_points),
            400, 470,
        )

        self._button(
            "+", 430, 449, 50, 42,
            "points", 1,
        )

        self._text(
            "Board seed", 115, 525
        )

        self._button(
            self.seed_text or "Random",
            250, 504, 330, 42,
            "seed",
        )

        if self.editing_seed:
            pygame.draw.rect(
                screen,
                (255, 255, 255),
                self._rect(250, 504, 330, 42),
                width=self._scaled(2),
            )

        self._button(
            "REFRESH MODELS",
            10, 570, 580, 42,
            "refresh",
        )

        self._button(
            "START GAME",
            10, 625, 580, 50,
            "start",
        )

    def _button(
        self,
        label,
        x, y, width, height,
        command,
        value=None,
    ):

        rect = self._rect(
            x, y, width, height
        )

        color = (
            (80, 145, 190)
            if rect.collidepoint(pygame.mouse.get_pos())
            else self.BUTTON_COLOR
        )

        pygame.draw.rect(
            self.screen,
            color,
            rect,
            border_radius=self._scaled(6),
        )

        surface = self.font.render(
            label,
            True,
            self.TEXT_COLOR,
        )

        self.screen.blit(
            surface,
            surface.get_rect(center=rect.center),
        )

        self.buttons.append(
            (rect, command, value)
        )

    def _text(
        self,
        label, x, y,
        color=TEXT_COLOR,
        font=None,
    ):

        if font is None:
            font = self.font

        surface = font.render(
            label, True, color
        )

        position = (
            round(self.origin_x + x * self.scale),
            round(self.origin_y + y * self.scale),
        )

        self.screen.blit(
            surface,
            surface.get_rect(center=position),
        )

    def _rect(self, x, y, width, height):

        return pygame.Rect(
            round(self.origin_x + x * self.scale),
            round(self.origin_y + y * self.scale),
            self._scaled(width),
            self._scaled(height),
        )

    def _scaled(self, value):

        return max(1, round(value * self.scale))