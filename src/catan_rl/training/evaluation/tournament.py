from time import perf_counter
from itertools import permutations
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from collections.abc import Callable, Iterable

from ...agents.agent import Agent
from ...game_core.game import Game
from ...game_core.config import GameConfig

from ..simulation.game_runner import GameRunner
from ..simulation.game_result import GameResult

from .tournament_result import (
    AgentStatistics,
    TournamentResult,
)


AgentFactory = Callable[..., Agent]

MatchTask = tuple[int, tuple[int, ...]]


def run_match(
    task: MatchTask,
    factories: tuple[AgentFactory, ...],
    config: GameConfig,
    max_actions: int,
) -> tuple[tuple[int, ...], GameResult]:

    seed, order = task

    game = Game(
        seed=seed,
        config=config,
    )

    agents = tuple(
        factories[agent_index](
            seed=seed * 100 + agent_index
        )
        for agent_index in order
    )

    runner = GameRunner(
        game=game,
        agents=agents,
        max_actions=max_actions,
    )

    return order, runner.run()


class Tournament:

    def __init__(
        self,
        participants: tuple[
            tuple[str, AgentFactory], ...
        ],
        config: GameConfig | None = None,
        max_actions: int = 10000,
    ) -> None:

        if len(participants) != 4:
            raise ValueError("Tournament requires four agents")

        if max_actions <= 0:
            raise ValueError("Max actions must be positive")

        self.participants = participants

        self.config = config or GameConfig()

        self.max_actions = max_actions

    def run(
        self,
        seeds: Iterable[int],
        workers: int = 1,
    ) -> TournamentResult:

        if workers < 1:
            raise ValueError("Workers must be positive")

        start_time = perf_counter()

        orders = list(permutations(range(4)))

        tasks = (
            (seed, order)
            for seed in seeds
            for order in orders
        )

        factories = tuple(
            factory
            for _, factory in self.participants
        )

        match_function = partial(
            run_match,
            factories=factories,
            config=self.config,
            max_actions=self.max_actions,
        )

        if workers == 1:

            results = map(match_function, tasks)

            result = self._aggregate(results)

        else:

            with ProcessPoolExecutor(
                max_workers=workers
            ) as executor:

                results = executor.map(
                    match_function,
                    tasks,
                    chunksize=24,
                )

                result = self._aggregate(results)

        result.duration_seconds = (
            perf_counter() - start_time
        )

        return result

    def _aggregate(
        self,
        results: Iterable[
            tuple[tuple[int, ...], GameResult]
        ],
    ) -> TournamentResult:

        statistics = tuple(
            AgentStatistics(name=name)
            for name, _ in self.participants
        )

        completed_games = 0
        truncated_games = 0

        total_turns = 0
        total_actions = 0

        for order, result in results:

            total_turns += result.turn_count
            total_actions += result.action_count

            if result.truncated:
                truncated_games += 1
            else:
                completed_games += 1

            for player_id, agent_index in enumerate(order):

                stats = statistics[agent_index]

                stats.games += 1

                stats.total_points += (
                    result.victory_points[player_id]
                )

                if result.winner_id == player_id:

                    stats.wins += 1

        return TournamentResult(
            agents=statistics,
            completed_games=completed_games,
            truncated_games=truncated_games,
            total_turns=total_turns,
            total_actions=total_actions,
            duration_seconds=0.0,
        )