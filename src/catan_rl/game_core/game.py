from random import Random

from .board.board_generator import BoardGenerator
from .board.topology import BoardTopology
from .entities.player import Player
from .economy.resources import ResourceInventory
from .game_state import GameState
from .config import GameConfig
from .enums import ResourceType, TerrainType
from .ids import PlayerId

from .actions.action import Action
from .rules.setup import SetupRules
from .enums import GamePhase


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

        if self.state.phase == GamePhase.SETUP_SETTLEMENT:
            return SetupRules.get_settlement_actions(self.state)

        if self.state.phase == GamePhase.SETUP_ROAD:
            return SetupRules.get_road_actions(self.state)

        return []

    def apply_action(self, action: Action) -> None:

        if action not in self.get_legal_actions():
            raise ValueError(f"Illegal action: {action}")

        if self.state.phase == GamePhase.SETUP_SETTLEMENT:
            SetupRules.apply_settlement(self.state, action)

        elif self.state.phase == GamePhase.SETUP_ROAD:
            SetupRules.apply_road(self.state, action)