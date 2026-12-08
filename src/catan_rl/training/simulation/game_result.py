from dataclasses import dataclass

from ...game_core.ids import PlayerId


@dataclass(frozen=True, slots=True)
class GameResult:

    winner_id: PlayerId | None

    victory_points: tuple[int, ...]

    turn_count: int
    action_count: int

    duration_seconds: float

    truncated: bool