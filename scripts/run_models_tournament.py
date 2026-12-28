import argparse
import csv

from itertools import combinations
from pathlib import Path

from catan_rl.training.evaluation.historical_evaluator import (
    HistoricalEvaluator,
)
from catan_rl.training.evaluation.tournament_result import (
    AgentStatistics,
)

from concurrent.futures.process import BrokenProcessPool
from time import sleep

from catan_rl.training.evaluation.historical_evaluator import (
    HistoricalEvaluator,
    HistoricalEvaluationResult,
)


def evaluate_with_retry(
    evaluator: HistoricalEvaluator,
    lineup: tuple[Path, ...],
    seeds: range,
    workers: int,
    batch_size: int = 5,
) -> HistoricalEvaluationResult:

    aggregated = None

    for start in range(seeds.start, seeds.stop, batch_size):

        batch_seeds = range(
            start,
            min(start + batch_size, seeds.stop),
        )

        current_workers = workers

        for attempt in range(5):

            try:

                result = evaluator.evaluate(
                    candidate=lineup[0],
                    opponents=lineup[1:],
                    seeds=batch_seeds,
                    workers=current_workers,
                )

                break

            except BrokenProcessPool:

                if attempt == 4:
                    raise

                current_workers = max(1, current_workers // 2)

                print(
                    f"Worker crashed. Retrying seeds "
                    f"{batch_seeds.start}-{batch_seeds.stop - 1} "
                    f"with {current_workers} workers.",
                    flush=True,
                )

                sleep(10)

        if aggregated is None:

            aggregated = result

        else:

            aggregated.completed_games += result.completed_games
            aggregated.truncated_games += result.truncated_games
            aggregated.duration_seconds += result.duration_seconds

            for target, source in zip(
                aggregated.models,
                result.models,
                strict=True,
            ):

                target.games += source.games
                target.wins += source.wins
                target.total_points += source.total_points

        print(
            f"Completed seeds: "
            f"{batch_seeds.stop - seeds.start}/{len(seeds)}",
            flush=True,
        )

    if aggregated is None:
        raise ValueError("No games evaluated")

    return aggregated

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--models", nargs=5, type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/models_tournament"),
    )

    args = parser.parse_args()

    models = [path.resolve() for path in args.models]

    if len(set(models)) != 5:
        parser.error("Expected five different models")

    if args.seeds < 1 or args.workers < 1:
        parser.error("Seeds and workers must be positive")

    for model in models:

        if not (model / "metadata.json").is_file():
            raise FileNotFoundError(model / "metadata.json")

        if not (model / "weights.pt").is_file():
            raise FileNotFoundError(model / "weights.pt")

    statistics = {
        model: AgentStatistics(name=model.name)
        for model in models
    }

    seeds = range(
        args.seed_start,
        args.seed_start + args.seeds,
    )

    lineups = list(combinations(models, 4))

    evaluator = HistoricalEvaluator()

    args.output.mkdir(parents=True, exist_ok=True)

    completed_games = 0
    truncated_games = 0

    with (args.output / "lineups.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "lineup",
            "model",
            "games",
            "wins",
            "win_rate",
            "average_points",
            "completed_games",
            "truncated_games",
            "duration_seconds",
        ])

        for index, lineup in enumerate(lineups, start=1):

            print(
                f"\nLineup {index}/{len(lineups)}: "
                + ", ".join(model.name for model in lineup),
                flush=True,
            )

            result = evaluate_with_retry(
                evaluator=evaluator,
                lineup=lineup,
                seeds=seeds,
                workers=args.workers,
            )

            completed_games += result.completed_games
            truncated_games += result.truncated_games

            for model in result.models:

                stats = statistics[model.model_path.resolve()]

                stats.games += model.games
                stats.wins += model.wins
                stats.total_points += model.total_points

                writer.writerow([
                    index,
                    model.model_path.name,
                    model.games,
                    model.wins,
                    model.win_rate,
                    model.average_points,
                    result.completed_games,
                    result.truncated_games,
                    result.duration_seconds,
                ])

                print(
                    f"{stats.name}: "
                    f"WR: {model.win_rate:.2%} | "
                    f"VP: {model.average_points:.2f}"
                )

            file.flush()

            print(
                f"Completed lineup: {index}/{len(lineups)}",
                flush=True,
            )

    ranking = sorted(
        statistics.values(),
        key=lambda stats: (
            -stats.win_rate,
            -stats.average_points,
        ),
    )

    with (args.output / "ranking.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "rank",
            "model",
            "games",
            "wins",
            "win_rate",
            "average_points",
        ])

        print("\nFINAL RANKING")

        for rank, stats in enumerate(ranking, start=1):

            writer.writerow([
                rank,
                stats.name,
                stats.games,
                stats.wins,
                stats.win_rate,
                stats.average_points,
            ])

            print(
                f"{rank}. {stats.name} | "
                f"WR: {stats.win_rate:.2%} | "
                f"VP: {stats.average_points:.2f}"
            )

    print(f"\nWinner: {ranking[0].name}")
    print(f"Completed games: {completed_games}")
    print(f"Truncated games: {truncated_games}")
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()