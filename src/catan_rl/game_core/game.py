from random import Random

from .board.board_generator import BoardGenerator
from .board.topology import BoardTopology
from .entities.player import Player
from .economy.resources import ResourceInventory
from .game_state import GameState
from .config import GameConfig
from .enums import ActionType, ResourceType, TerrainType
from .ids import PlayerId

from .actions.action import Action
from .rules.setup import SetupRules
from .enums import GamePhase
from .rules.production import ProductionRules

from .rules.robber import RobberRules

from .rules.building import BuildingRules

from .rules.trade import TradeRules

from .rules.longest_road import LongestRoadRules

from .rules.scoring import ScoringRules

class Game:
    PLAYER_COUNT = 4
    BANK_RESOURCE_COUNT = 19

    _board_generator: BoardGenerator = BoardGenerator()
    _topology: BoardTopology = _board_generator.generate_topology()

    def __init__(
        self,
        seed: int | None = None,
        config: GameConfig | None = None,
    ) -> None:

        self.config = config if config is not None else GameConfig()

        self.rng = Random(seed)

        self.state = self._create_initial_state(seed)

    @classmethod
    def from_state(
        cls,
        state: GameState,
        seed: int | None = None,
        config: GameConfig | None = None,
    ) -> "Game":

        game = cls.__new__(cls)

        game.config = (
            config if config is not None
            else GameConfig()
        )

        game.state = state.copy()

        game.rng = Random(seed)

        return game

    def _create_initial_state(self, seed: int | None) -> GameState:

        board = Game._board_generator.generate_board(
            Game._topology, seed
        )

        players = tuple(
            Player(id=PlayerId(i))
            for i in range(self.PLAYER_COUNT)
        )

        bank = ResourceInventory()

        for resource in ResourceType:
            bank.add(resource, self.BANK_RESOURCE_COUNT)

        robber_hex_id = next(
            tile.hex_id
            for tile in board.tiles
            if tile.terrain == TerrainType.DESERT
        )

        return GameState(
            board=board,
            players=players,
            bank=bank,
            robber_hex_id=robber_hex_id,
        )
    
    def get_legal_actions(self) -> list[Action]:

        match self.state.phase:

            case GamePhase.SETUP_SETTLEMENT:
                return SetupRules.get_settlement_actions(self.state)

            case GamePhase.SETUP_ROAD:
                return SetupRules.get_road_actions(self.state)

            case GamePhase.ROLL_DICE:
                return [Action(ActionType.ROLL_DICE)]

            case GamePhase.MOVE_ROBBER:
                return RobberRules.get_legal_actions(self.state)

            case GamePhase.MAIN:
                actions = BuildingRules.get_legal_actions(self.state)
                actions.extend(TradeRules.get_legal_actions(self.state))
                actions.append(Action(ActionType.END_TURN))
                return actions

            case _:
                return []

    def apply_action(
        self,
        action: Action,
        *,
        dice_values: tuple[int, int] | None = None,
    ) -> None:

        if action not in self.get_legal_actions():
            raise ValueError(f"Illegal action: {action}")

        if (
            dice_values is not None
            and action.action_type != ActionType.ROLL_DICE
        ):
            raise ValueError(
                "Dice values require a roll dice action"
            )

        self._apply_legal_action(action, dice_values=dice_values)

    def _apply_legal_action(
        self,
        action: Action,
        *,
        dice_values: tuple[int, int] | None = None,
    ) -> None:
        """Apply an action already generated for this exact state."""
        match self.state.phase:

            case GamePhase.SETUP_SETTLEMENT:
                SetupRules.apply_settlement(self.state, action)

            case GamePhase.SETUP_ROAD:
                SetupRules.apply_road(self.state, action)

            case GamePhase.ROLL_DICE:
                self._roll_dice(dice_values)

            case GamePhase.MOVE_ROBBER:
                RobberRules.apply_move(self.state, action)

            case GamePhase.MAIN:
                self._apply_main_action(action)

        if self.state.phase in (
            GamePhase.MAIN,
            GamePhase.ROLL_DICE,
        ):
            ScoringRules.check_victory(
                self.state,
                self.config.victory_points,
            )

    def _apply_main_action(self, action: Action) -> None:

        match action.action_type:

            case ActionType.BUILD_ROAD:
                BuildingRules.apply_road(self.state, action)
                LongestRoadRules.update_owner(self.state)

            case ActionType.BUILD_SETTLEMENT:
                BuildingRules.apply_settlement(self.state, action)
                LongestRoadRules.update_owner(self.state)

            case ActionType.BUILD_CITY:
                BuildingRules.apply_city(self.state, action)

            case ActionType.TRADE:
                TradeRules.apply_trade(self.state, action)

            case ActionType.END_TURN:
                self._end_turn()

            case _:
                raise ValueError(f"Unsupported main action: {action}")

    def _roll_dice(
        self,
        dice_values: tuple[int, int] | None = None,
    ) -> None:

        if dice_values is None:

            dice1 = self.rng.randint(1, 6)
            dice2 = self.rng.randint(1, 6)

        else:

            dice1, dice2 = dice_values

            if not (
                1 <= dice1 <= 6
                and 1 <= dice2 <= 6
            ):
                raise ValueError("Invalid dice values")

        roll = dice1 + dice2

        self.state.last_dice_values = (
            dice1,
            dice2,
        )

        self.state.last_dice_roll = roll

        if roll == 7:

            self.state.phase = GamePhase.MOVE_ROBBER

        else:

            ProductionRules.produce(
                self.state,
                roll,
            )

            self.state.phase = GamePhase.MAIN

    def _end_turn(self) -> None:

        self.state.current_player_id = PlayerId(
            (self.state.current_player_id + 1)
            % len(self.state.players)
        )

        self.state.turn_number += 1
        self.state.phase = GamePhase.ROLL_DICE

    def get_victory_points(self, player_id: PlayerId) -> int:

        return ScoringRules.calculate_points(
            self.state, player_id
        )


    def copy(self) -> "Game": #fix for using class name inside of yet undefinied class

        copied_game = Game.__new__(Game)

        copied_game.config = self.config
        copied_game.state = self.state.copy()

        copied_game.rng = Random()
        copied_game.rng.setstate(self.rng.getstate())

        return copied_game