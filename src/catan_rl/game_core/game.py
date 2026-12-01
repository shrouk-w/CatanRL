from random import Random

from .board.board_generator import BoardGenerator
from .board.topology import BoardTopology
from .entities.player import Player
from .economy.resources import ResourceInventory
from .game_state import GameState
from .config import GameConfig
from .enums import ResourceType, TerrainType
from .ids import PlayerId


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