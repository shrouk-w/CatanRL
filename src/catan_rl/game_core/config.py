from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GameConfig:
    victory_points: int = 10

    def __post_init__(self) -> None:
        if self.victory_points < 1:
            raise ValueError("Victory points must be positive.")