from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import torch

from ...agents.model_loader import load_model_agent
from ...agents.random_agent import RandomAgent
from ...agents.heuristic.heuristic_agent import HeuristicAgent
from ...agents.heuristic.strategy import (
    BALANCED,
    EXPANSION,
    CITY,
)

from ...game_core.game import Game
from ..simulation.game_runner import GameRunner


SCENARIOS = {
    "random": ("random", "random", "random"),
    "balanced": ("balanced", "balanced", "balanced"),
    "expansion": ("expansion", "expansion", "expansion"),
    "city": ("city", "city", "city"),
    "mixed": ("balanced", "expansion", "city"),
}


@dataclass(slots=True)
class EvaluationResult:

    scenario: str
    games: int = 0
    wins: int = 0
    truncated: int = 0
    total_points: int = 0
    total_turns: int = 0
    total_actions: int = 0
    winning_turns: int = 0
    duration_seconds: float = 0.0

    @property
    def win_rate(self) -> float:

        return self.wins / self.games if self.games else 0.0

    @property
    def average_points(self) -> float:

        return (
            self.total_points / self.games
            if self.games else 0.0
        )

    @property
    def average_turns(self) -> float:

        return (
            self.total_turns / self.games
            if self.games else 0.0
        )

    @property
    def average_winning_turns(self) -> float:

        return (
            self.winning_turns / self.wins
            if self.wins else 0.0
        )


def create_opponent(name: str, seed: int):

    match name:

        case "random":
            return RandomAgent(seed)

        case "balanced":
            return HeuristicAgent(BALANCED, seed)

        case "expansion":
            return HeuristicAgent(EXPANSION, seed)

        case "city":
            return HeuristicAgent(CITY, seed)

        case _:
            raise ValueError(f"Unknown opponent: {name}")


def evaluate_game(
    task: tuple[int, int],
    model_path: Path,
    opponents: tuple[str, ...],
    max_actions: int,
):

    seed, model_position = task

    game = Game(seed=seed)

    model = load_model_agent(
        model_path=model_path,
        seed=seed * 100,
    )

    agents = [
        create_opponent(
            name,
            seed * 100 + index + 1,
        )
        for index, name in enumerate(opponents)
    ]

    agents.insert(model_position, model)

    runner = GameRunner(
        game,
        tuple(agents),
        max_actions=max_actions,
    )

    return model_position, runner.run()


def initialize_worker() -> None:

    torch.set_num_threads(1)


class ModelEvaluator:

    def __init__(
        self,
        model_path: Path,
        max_actions: int = 10000,
    ) -> None:

        self.model_path = model_path.resolve()
        self.max_actions = max_actions

    def evaluate(
        self,
        scenario: str,
        seeds: range,
        workers: int = 1,
    ) -> EvaluationResult:

        if workers < 1:
            raise ValueError("Workers must be positive")

        opponents = SCENARIOS[scenario]

        tasks = [
            (seed, position)
            for seed in seeds
            for position in range(4)
        ]

        run_game = partial(
            evaluate_game,
            model_path=self.model_path,
            opponents=opponents,
            max_actions=self.max_actions,
        )

        result = EvaluationResult(
            scenario=scenario
        )

        start = perf_counter()

        if workers == 1:

            initialize_worker()

            self._aggregate(
                result,
                map(run_game, tasks),
            )

        else:

            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=initialize_worker,
                mp_context=get_context("spawn"),
            ) as executor:

                self._aggregate(
                    result,
                    executor.map(
                        run_game,
                        tasks,
                        chunksize=1,
                    ),
                )

        result.duration_seconds = (
            perf_counter() - start
        )

        return result

    @staticmethod
    def _aggregate(
        result: EvaluationResult,
        games,
    ) -> None:

        for model_position, game_result in games:

            result.games += 1

            result.total_points += (
                game_result.victory_points[model_position]
            )

            result.total_turns += game_result.turn_count

            result.total_actions += game_result.action_count

            if game_result.truncated:

                result.truncated += 1

            if game_result.winner_id == model_position:

                result.wins += 1

                result.winning_turns += (
                    game_result.turn_count
                )