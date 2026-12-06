from dataclasses import dataclass, field

from .board.board import Board
from .entities.building import Building
from .entities.player import Player
from .economy.resources import ResourceInventory
from .enums import GamePhase
from .ids import PlayerId, HexId, VertexId, EdgeId


@dataclass(slots=True)
class GameState:
    board: Board
    players: tuple[Player, ...]
    bank: ResourceInventory
    robber_hex_id: HexId

    buildings: dict[VertexId, Building] = field(
        default_factory=dict
    )

    roads: dict[EdgeId, PlayerId] = field(
        default_factory=dict
    )

    current_player_id: PlayerId = PlayerId(0)

    phase: GamePhase = GamePhase.SETUP_SETTLEMENT

    setup_step: int = 0

    last_setup_vertex_id: VertexId | None = None

    turn_number: int = 0

    last_dice_roll: int | None = None

    last_dice_values: tuple[int, int] | None = None

    longest_road_owner_id: PlayerId | None = None

    winner_id: PlayerId | None = None

    def get_player(self, player_id: PlayerId) -> Player:
        return self.players[player_id]

    def get_current_player(self) -> Player:
        return self.get_player(self.current_player_id)

    def copy(self) -> "GameState":
        return GameState(
            board=self.board,
            players=tuple(
                player.copy() for player in self.players
            ),
            bank=self.bank.copy(),
            robber_hex_id=self.robber_hex_id,
            buildings=self.buildings.copy(),
            roads=self.roads.copy(),
            current_player_id=self.current_player_id,
            phase=self.phase,
            setup_step=self.setup_step,
            last_setup_vertex_id=self.last_setup_vertex_id,
            turn_number=self.turn_number,
            last_dice_roll=self.last_dice_roll,
            longest_road_owner_id=self.longest_road_owner_id,
            winner_id=self.winner_id,
            last_dice_values=self.last_dice_values,
        )