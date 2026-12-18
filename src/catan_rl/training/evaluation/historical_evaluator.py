from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from multiprocessing import get_context

from ...agents.model_loader import load_model_agent
from ...game_core.game import Game
from ..simulation.game_runner import GameRunner

from .model_evaluator import initialize_worker


@dataclass(slots=True)
class HistoricalModelResult:

    model_path: Path
    games: int = 0
    wins: int = 0
    total_points: int = 0

    @property
    def win_rate(self) -> float:

        return self.wins / self.games if self.games else 0.0

    @property
    def average_points(self) -> float:

        return (
            self.total_points / self.games
            if self.games else 0.0
        )


@dataclass(slots=True)
class HistoricalEvaluationResult:

    models: tuple[HistoricalModelResult, ...]
    completed_games: int
    truncated_games: int
    duration_seconds: float

    @property
    def candidate(self) -> HistoricalModelResult:

        return self.models[0]

    @property
    def weakest_opponent(self) -> HistoricalModelResult:

        return min(
            self.models[1:],
            key=lambda model: (
                model.win_rate,
                model.average_points,
            ),
        )

    @property
    def improvement(self) -> float:

        return (
            self.candidate.win_rate
            - self.weakest_opponent.win_rate
        )


def run_historical_game(
    task: tuple[int, tuple[int, ...]],
    model_paths: tuple[Path, ...],
    max_actions: int,
):

    seed, order = task

    game = Game(seed=seed)

    agents = tuple(
        load_model_agent(
            model_path=model_paths[index],
            seed=seed * 100 + index,
        )
        for index in order
    )

    runner = GameRunner(
        game,
        agents,
        max_actions=max_actions,
    )

    return order, runner.run()


class HistoricalEvaluator:

    def __init__(
        self,
        max_actions: int = 10000,
    ) -> None:

        self.max_actions = max_actions

    def evaluate(
        self,
        candidate: Path,
        opponents: tuple[Path, ...],
        seeds: range,
        workers: int = 8,
    ) -> HistoricalEvaluationResult:

        if workers < 1:
            raise ValueError("Workers must be positive")

        if len(opponents) != 3:
            raise ValueError("Expected three opponents")

        model_paths = (
            candidate.resolve(),
            *(path.resolve() for path in opponents),
        )

        if len(set(model_paths)) != 4:
            raise ValueError("Expected four different models")

        orders = list(permutations(range(4)))

        tasks = (
            (seed, order)
            for seed in seeds
            for order in orders
        )

        run_game = partial(
            run_historical_game,
            model_paths=model_paths,
            max_actions=self.max_actions,
        )

        start = perf_counter()

        if workers == 1:

            torch.set_num_threads(1)

            result = self._aggregate(
                model_paths,
                map(run_game, tasks),
            )

        else:

            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=initialize_worker,
                mp_context=get_context("spawn"),
            ) as executor:

                result = self._aggregate(
                    model_paths,
                    executor.map(
                        run_game,
                        tasks,
                        chunksize=24,
                    ),
                )

        result.duration_seconds = (
            perf_counter() - start
        )

        return result

    @staticmethod
    def _aggregate(
        model_paths: tuple[Path, ...],
        games,
    ) -> HistoricalEvaluationResult:

        models = tuple(
            HistoricalModelResult(path)
            for path in model_paths
        )

        completed_games = 0
        truncated_games = 0

        for order, result in games:

            if result.truncated:
                truncated_games += 1
            else:
                completed_games += 1

            for position, model_index in enumerate(order):

                model = models[model_index]

                model.games += 1

                model.total_points += (
                    result.victory_points[position]
                )

                if result.winner_id == position:

                    model.wins += 1

        return HistoricalEvaluationResult(
            models=models,
            completed_games=completed_games,
            truncated_games=truncated_games,
            duration_seconds=0.0,
        )