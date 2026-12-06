import pygame

from ...game_core.game_state import GameState
from ...game_core.actions.action import Action
from ...game_core.enums import ResourceType, ActionType, GamePhase
from ...game_core.rules.scoring import ScoringRules
from ...game_core.rules.longest_road import LongestRoadRules
from ...game_core.rules.trade import TradeRules


class PlayerPanel:

    BACKGROUND_COLOR = (25, 43, 60)
    CARD_COLOR = (38, 62, 83)
    BUTTON_COLOR = (55, 110, 150)
    TEXT_COLOR = (235, 235, 235)

    RESOURCE_COLORS = {
        ResourceType.WOOD: (45, 115, 65),
        ResourceType.BRICK: (180, 90, 55),
        ResourceType.WOOL: (238, 238, 230),
        ResourceType.GRAIN: (225, 190, 65),
        ResourceType.ORE: (135, 140, 150),
    }

    RESOURCE_LABELS = {
        ResourceType.WOOD: "WOOD",
        ResourceType.BRICK: "BRICK",
        ResourceType.WOOL: "WOOL",
        ResourceType.GRAIN: "GRAIN",
        ResourceType.ORE: "ORE",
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
            width / 440,
            screen.get_height() / 1000,
        )

        self.origin_x = (
            screen.get_width() - width
            + (width - 440 * self.scale) / 2
        )

        self.font = pygame.font.Font(None, self._scaled(24))
        self.small_font = pygame.font.Font(None, self._scaled(18))
        self.title_font = pygame.font.Font(None, self._scaled(30))

        self.buttons: list[tuple[pygame.Rect, Action]] = []
        self.restart_rect: pygame.Rect | None = None

    def render(
        self,
        state: GameState,
        actions: list[Action],
    ) -> None:

        self.buttons.clear()
        self.restart_rect = None

        pygame.draw.rect(
            self.screen,
            self.BACKGROUND_COLOR,
            (
                self.screen.get_width() - self.width,
                0,
                self.width,
                self.screen.get_height(),
            ),
        )

        self._draw_game_info(state)

        for index, player in enumerate(state.players):
            self._draw_player(state, player, 110 + index * 108)

        self._text("BANK", 15, 550, font=self.title_font)
        self._draw_resources(state.bank, 15, 579)

        if state.phase == GamePhase.FINISHED:
            self._draw_winner(state)
        else:
            self._draw_actions(state, actions)

    def _draw_game_info(self, state: GameState) -> None:

        color = self.player_colors[state.current_player_id]

        self._text(
            f"Player {state.current_player_id + 1}",
            15, 12, color, self.title_font,
        )

        self._text(
            state.phase.value.replace("_", " ").upper(),
            15, 42,
        )

        self._text(
            f"Turn: {state.turn_number}",
            15, 68,
        )

        if state.phase in (
            GamePhase.SETUP_SETTLEMENT,
            GamePhase.SETUP_ROAD,
        ):
            self._text(
                f"Setup: {state.setup_step + 1}/8",
                15, 89,
                font=self.small_font,
            )

        if state.last_dice_values is not None:

            dice1, dice2 = state.last_dice_values

            self._draw_die(dice1, 295, 15)
            self._draw_die(dice2, 350, 15)

            self._text(
                f"Total: {state.last_dice_roll}",
                320, 70,
            )

    def _draw_player(self, state, player, y):

        color = self.player_colors[player.id]

        rect = self._rect(15, y, 410, 100)

        pygame.draw.rect(
            self.screen,
            self.CARD_COLOR,
            rect,
            border_radius=self._scaled(7),
        )

        if player.id == state.current_player_id:
            pygame.draw.rect(
                self.screen,
                color,
                rect,
                width=self._scaled(2),
                border_radius=self._scaled(7),
            )

        points = ScoringRules.calculate_points(state, player.id)

        road_length = LongestRoadRules.calculate_length(
            state, player.id
        )

        bonus = (
            " +2 VP"
            if state.longest_road_owner_id == player.id
            else ""
        )

        self._text(
            f"P{player.id + 1}  |  {points} VP",
            25, y + 7, color,
        )

        self._text(
            f"Longest: {road_length}{bonus}",
            250, y + 9,
            font=self.small_font,
        )

        self._draw_resources(
            player.resources, 25, y + 30, width=390
        )

        self._text(
            f"Roads: {player.remaining_roads}    "
            f"Sett: {player.remaining_settlements}    "
            f"Cities: {player.remaining_cities}",
            25, y + 79,
            font=self.small_font,
        )

    def _draw_resources(
        self, inventory, x, y, width=410
    ):

        cell_width = (width - 20) / 5

        for index, resource in enumerate(ResourceType):

            rect = self._rect(
                x + index * (cell_width + 5),
                y,
                cell_width,
                43,
            )

            color = self.RESOURCE_COLORS[resource]

            pygame.draw.rect(
                self.screen,
                color,
                rect,
                border_radius=self._scaled(4),
            )

            text_color = (
                (30, 30, 30)
                if resource in (
                    ResourceType.WOOL,
                    ResourceType.GRAIN,
                )
                else (255, 255, 255)
            )

            self._center_text(
                self.RESOURCE_LABELS[resource],
                rect.centerx,
                rect.y + self._scaled(11),
                text_color,
                self.small_font,
            )

            self._center_text(
                str(inventory.get(resource)),
                rect.centerx,
                rect.y + self._scaled(29),
                text_color,
                self.font,
            )

    def _draw_die(self, value, x, y):

        rect = self._rect(x, y, 45, 45)

        pygame.draw.rect(
            self.screen,
            (245, 240, 225),
            rect,
            border_radius=self._scaled(6),
        )

        patterns = {
            1: [(1, 1)],
            2: [(0, 0), (2, 2)],
            3: [(0, 0), (1, 1), (2, 2)],
            4: [(0, 0), (2, 0), (0, 2), (2, 2)],
            5: [(0, 0), (2, 0), (1, 1), (0, 2), (2, 2)],
            6: [(0, 0), (2, 0), (0, 1), (2, 1), (0, 2), (2, 2)],
        }

        for column, row in patterns[value]:

            pygame.draw.circle(
                self.screen,
                (35, 35, 35),
                self._position(
                    x + 11 + column * 11,
                    y + 11 + row * 11,
                ),
                self._scaled(4),
            )

    def _draw_actions(self, state, actions):

        self._text("ACTIONS", 15, 635, font=self.title_font)

        match state.phase:

            case GamePhase.SETUP_SETTLEMENT:
                self._text("Choose a settlement location", 15, 675)

            case GamePhase.SETUP_ROAD:
                self._text("Choose a road location", 15, 675)

            case GamePhase.MOVE_ROBBER:
                self._text("Choose a new robber location", 15, 675)

            case GamePhase.ROLL_DICE:

                action = Action(ActionType.ROLL_DICE)

                if action in actions:
                    self._draw_button(
                        "ROLL DICE", action,
                        15, 675, 410, 50,
                    )

            case GamePhase.MAIN:

                self._draw_trade_table(state, actions)

                action = Action(ActionType.END_TURN)

                if action in actions:
                    self._draw_button(
                        "END TURN", action,
                        15, 937, 410, 45,
                    )

    def _draw_trade_table(self, state, actions):

        self._text(
            "Build on highlighted locations",
            15, 663,
            font=self.small_font,
        )

        self._text(
            "TRADE  -  Give / Receive",
            15, 685,
        )

        resources = list(ResourceType)

        for column, resource in enumerate(resources):

            rect = self._rect(
                110 + column * 63, 714, 59, 27
            )

            self._center_text(
                self.RESOURCE_LABELS[resource],
                rect.centerx, rect.centery,
                self.TEXT_COLOR,
                self.small_font,
            )

        for row, give_resource in enumerate(resources):

            y = 746 + row * 36

            ratio = TradeRules.get_trade_ratio(
                state,
                state.current_player_id,
                give_resource,
            )

            self._text(
                f"{self.RESOURCE_LABELS[give_resource]} {ratio}:1",
                15, y + 9,
                font=self.small_font,
            )

            for column, receive_resource in enumerate(resources):

                action = Action(
                    ActionType.TRADE,
                    give_resource=give_resource,
                    receive_resource=receive_resource,
                )

                x = 110 + column * 63

                if action in actions:
                    self._draw_button(
                        "Trade", action, x, y, 59, 32
                    )
                else:
                    rect = self._rect(x, y, 59, 32)

                    pygame.draw.rect(
                        self.screen,
                        (42, 52, 62),
                        rect,
                        border_radius=self._scaled(4),
                    )

                    self._center_text(
                        "-", rect.centerx, rect.centery,
                        (100, 110, 120), self.small_font,
                    )

    def _draw_winner(self, state):

        color = self.player_colors[state.winner_id]

        self._text(
            f"PLAYER {state.winner_id + 1} WINS!",
            15, 660, color, self.title_font,
        )

        self.restart_rect = self._rect(15, 730, 410, 50)

        pygame.draw.rect(
            self.screen,
            self.BUTTON_COLOR,
            self.restart_rect,
            border_radius=self._scaled(6),
        )

        self._center_text(
            "NEW GAME",
            self.restart_rect.centerx,
            self.restart_rect.centery,
            self.TEXT_COLOR,
            self.font,
        )

    def _draw_button(self, label, action, x, y, width, height):

        rect = self._rect(x, y, width, height)

        hovered = rect.collidepoint(pygame.mouse.get_pos())

        color = (
            (80, 145, 190)
            if hovered
            else self.BUTTON_COLOR
        )

        pygame.draw.rect(
            self.screen,
            color,
            rect,
            border_radius=self._scaled(5),
        )

        self._center_text(
            label,
            rect.centerx,
            rect.centery,
            self.TEXT_COLOR,
            self.small_font,
        )

        self.buttons.append((rect, action))

    def get_clicked_action(self, position) -> Action | None:

        for rect, action in self.buttons:
            if rect.collidepoint(position):
                return action

        return None

    def _position(self, x, y):
        return (
            round(self.origin_x + x * self.scale),
            round(y * self.scale),
        )

    def _rect(self, x, y, width, height):

        px, py = self._position(x, y)

        return pygame.Rect(
            px,
            py,
            self._scaled(width),
            self._scaled(height),
        )

    def _text(
        self, text, x, y,
        color=TEXT_COLOR,
        font=None,
    ):

        if font is None:
            font = self.font

        surface = font.render(text, True, color)

        self.screen.blit(
            surface, self._position(x, y)
        )

    def _center_text(self, text, x, y, color, font):

        surface = font.render(text, True, color)
        rect = surface.get_rect(center=(x, y))

        self.screen.blit(surface, rect)

    def _scaled(self, value):
        return max(1, round(value * self.scale))