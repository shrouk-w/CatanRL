from dataclasses import dataclass


@dataclass(slots=True)
class AgentStatistics:

    name: str

    games: int = 0
    wins: int = 0
    total_points: int = 0

    @property
    def win_rate(self) -> float:

        if self.games == 0:
            return 0.0

        return self.wins / self.games

    @property
    def average_points(self) -> float:

        if self.games == 0:
            return 0.0

        return self.total_points / self.games


@dataclass(slots=True)
class TournamentResult:

    agents: tuple[AgentStatistics, ...]

    completed_games: int
    truncated_games: int

    total_turns: int
    total_actions: int

    duration_seconds: float

    @property
    def total_games(self) -> int:

        return self.completed_games + self.truncated_games

    @property
    def average_turns(self) -> float:

        if self.total_games == 0:
            return 0.0

        return self.total_turns / self.total_games

    @property
    def actions_per_second(self) -> float:

        if self.duration_seconds == 0:
            return 0.0

        return self.total_actions / self.duration_seconds