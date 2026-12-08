import pygame


class SimulationPanel:

    SPEEDS = (0.5, 1, 2, 5, 10, 20, 60, None)

    def __init__(self) -> None:

        self.speed_index = 2
        self.paused = False

        self.buttons = []

    @property
    def actions_per_second(self) -> float | None:

        return self.SPEEDS[self.speed_index]

    @property
    def unlimited(self) -> bool:

        return self.actions_per_second is None

    @property
    def delay_ms(self) -> float:

        if self.unlimited:
            return 0

        return 1000 / self.actions_per_second

    def render(self, screen):

        self.screen = screen
        self.buttons.clear()

        costs_width = int(screen.get_width() * 0.19)

        self.scale = min(
            costs_width / 310,
            screen.get_height() / 560,
        )

        self.origin_y = round(
            275 * self.scale
        )

        self.font = pygame.font.Font(
            None,
            self._scaled(23),
        )

        pygame.draw.rect(
            screen,
            (25, 43, 60),
            self._rect(15, 0, 280, 265),
            border_radius=self._scaled(8),
        )

        self._text(
            "SIMULATION", 155, 20
        )

        self._text(
            "Actions per second", 155, 45
        )

        self._button(
            "-", 25, 60, 50, 35,
            "slower",
        )

        speed_label = (
            "UNLIMITED"
            if self.unlimited
            else f"{self.actions_per_second}/s"
        )

        self._text(speed_label, 155, 77)

        self._button(
            "+", 235, 60, 50, 35,
            "faster",
        )

        self._button(
            "RESUME" if self.paused else "PAUSE",
            25, 105, 260, 40,
            "pause",
        )

        self._button(
            "STEP",
            25, 155, 260, 40,
            "step",
            enabled=self.paused,
        )

        self._button(
            "MAIN MENU",
            25, 210, 260, 40,
            "menu",
        )

    def get_command(self, position):

        for rect, command in self.buttons:

            if rect.collidepoint(position):
                return command

        return None

    def change_speed(self, direction):

        self.speed_index = max(
            0,
            min(
                len(self.SPEEDS) - 1,
                self.speed_index + direction,
            ),
        )

    def _button(
        self,
        label,
        x, y, width, height,
        command,
        enabled=True,
    ):

        rect = self._rect(
            x, y, width, height
        )

        if not enabled:
            color = (42, 52, 62)

        elif rect.collidepoint(pygame.mouse.get_pos()):
            color = (80, 145, 190)

        else:
            color = (55, 110, 150)

        pygame.draw.rect(
            self.screen,
            color,
            rect,
            border_radius=self._scaled(5),
        )

        surface = self.font.render(
            label,
            True,
            (235, 235, 235)
            if enabled
            else (110, 120, 130),
        )

        self.screen.blit(
            surface,
            surface.get_rect(center=rect.center),
        )

        if enabled:
            self.buttons.append((rect, command))

    def _text(self, label, x, y):

        surface = self.font.render(
            label,
            True,
            (235, 235, 235),
        )

        position = (
            self._scaled(x),
            self.origin_y + self._scaled(y),
        )

        self.screen.blit(
            surface,
            surface.get_rect(center=position),
        )

    def _rect(self, x, y, width, height):

        return pygame.Rect(
            self._scaled(x),
            self.origin_y + self._scaled(y),
            self._scaled(width),
            self._scaled(height),
        )

    def _scaled(self, value):

        return max(1, round(value * self.scale))