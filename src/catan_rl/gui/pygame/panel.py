import pygame

from ...game_core.game_state import GameState
from ...game_core.enums import ResourceType, GamePhase
from ...game_core.economy.resources import ResourceInventory


class PlayerPanel:

    BACKGROUND_COLOR = (25, 43, 60)
    CARD_COLOR = (38, 62, 83)
    TEXT_COLOR = (235, 235, 235)

    RESOURCE_COLORS = {
        ResourceType.WOOD: (45, 115, 65),
        ResourceType.BRICK: (180, 90, 55),
        ResourceType.WOOL: (238, 238, 230),
        ResourceType.GRAIN: (225, 190, 65),
        ResourceType.ORE: (135, 140, 150),
    }

    def __init__(
        self,
        screen: pygame.Surface,
        width: int,
        player_colors: tuple[tuple[int, int, int], ...],
    ) -> None:

        self.screen = screen
        self.width = width
        self.player_colors = player_colors

        self.scale = min(
            width / 400,
            screen.get_height() / 1000,
        )

        self.font = pygame.font.Font(
            None, self._scaled(24)
        )

        self.title_font = pygame.font.Font(
            None, self._scaled(34)
        )

        self.small_font = pygame.font.Font(
            None, self._scaled(18)
        )

    def render(self, state: GameState) -> None:

        panel_x = self.screen.get_width() - self.width

        pygame.draw.rect(
            self.screen,
            self.BACKGROUND_COLOR,
            (
                panel_x,
                0,
                self.width,
                self.screen.get_height(),
            ),
        )

        margin = self._scaled(20)

        x = panel_x + margin
        y = margin

        y = self._draw_game_info(state, x, y)

        for player in state.players:
            y = self._draw_player(state, player.id, x, y)

        self._draw_bank(state, x, y)

    def _draw_game_info(
        self,
        state: GameState,
        x: int,
        y: int,
    ) -> int:

        color = self.player_colors[state.current_player_id]

        self._draw_text(
            "GAME STATE", x, y,
            font=self.title_font,
        )

        y += self._scaled(40)

        self._draw_text(
            f"Player {state.current_player_id + 1}",
            x, y, color,
        )

        y += self._scaled(28)

        self._draw_text(
            state.phase.value.replace("_", " ").upper(),
            x, y,
        )

        y += self._scaled(28)

        self._draw_text(
            f"Turn: {state.turn_number}", x, y,
        )

        y += self._scaled(25)

        roll = state.last_dice_roll

        self._draw_text(
            f"Last roll: {roll if roll is not None else '-'}",
            x, y,
        )

        y += self._scaled(25)

        if state.phase in (
            GamePhase.SETUP_SETTLEMENT,
            GamePhase.SETUP_ROAD,
        ):
            total_steps = len(state.players) * 2

            self._draw_text(
                f"Setup: {state.setup_step + 1}/{total_steps}",
                x, y,
            )

        return y + self._scaled(35)

    def _draw_player(
        self,
        state: GameState,
        player_id: int,
        x: int,
        y: int,
    ) -> int:

        player = state.players[player_id]

        color = self.player_colors[player_id]

        margin = self._scaled(20)
        card_width = self.width - margin * 2
        card_height = self._scaled(145)

        rect = pygame.Rect(
            x, y, card_width, card_height
        )

        pygame.draw.rect(
            self.screen,
            self.CARD_COLOR,
            rect,
            border_radius=self._scaled(8),
        )

        if player_id == state.current_player_id:

            pygame.draw.rect(
                self.screen,
                color,
                rect,
                width=self._scaled(2),
                border_radius=self._scaled(8),
            )

        padding = self._scaled(12)

        self._draw_text(
            f"Player {player_id + 1}",
            x + padding,
            y + padding,
            color,
        )

        self._draw_resources(
            player.resources,
            x + padding,
            y + self._scaled(40),
            card_width - padding * 2,
        )

        self._draw_text(
            f"Roads: {player.remaining_roads}  "
            f"Sett: {player.remaining_settlements}  "
            f"Cities: {player.remaining_cities}",
            x + padding,
            y + self._scaled(115),
            font=self.small_font,
        )

        return y + card_height + self._scaled(12)

    def _draw_bank(
        self,
        state: GameState,
        x: int,
        y: int,
    ) -> None:

        self._draw_text(
            "BANK", x, y,
            font=self.title_font,
        )

        self._draw_resources(
            state.bank,
            x,
            y + self._scaled(38),
            self.width - self._scaled(20) * 2,
        )

    def _draw_resources(
        self,
        inventory: ResourceInventory,
        x: int,
        y: int,
        width: int,
    ) -> None:

        gap = self._scaled(5)

        resource_width = (width - 4 * gap) // 5
        resource_height = self._scaled(60)

        for index, resource in enumerate(ResourceType):

            color = self.RESOURCE_COLORS[resource]

            amount = inventory.get(resource)

            rect = pygame.Rect(
                x + index * (resource_width + gap),
                y,
                resource_width,
                resource_height,
            )

            pygame.draw.rect(
                self.screen,
                color,
                rect,
                border_radius=self._scaled(5),
            )

            text_color = (
                (255, 255, 255)
                if resource in (
                    ResourceType.WOOD,
                    ResourceType.BRICK,
                    ResourceType.ORE,
                )
                else (30, 30, 30)
            )

            self._draw_centered_text(
                resource.value.upper(),
                rect.centerx,
                rect.y + self._scaled(14),
                text_color,
                self.small_font,
            )

            self._draw_centered_text(
                str(amount),
                rect.centerx,
                rect.y + self._scaled(38),
                text_color,
                self.font,
            )

    def _draw_text(
        self,
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int] = TEXT_COLOR,
        font: pygame.font.Font | None = None,
    ) -> None:

        if font is None:
            font = self.font

        surface = font.render(text, True, color)

        self.screen.blit(surface, (x, y))

    def _draw_centered_text(
        self,
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
        font: pygame.font.Font,
    ) -> None:

        surface = font.render(text, True, color)

        rect = surface.get_rect(center=(x, y))

        self.screen.blit(surface, rect)

    def _scaled(self, value: float) -> int:
        return max(1, round(value * self.scale))