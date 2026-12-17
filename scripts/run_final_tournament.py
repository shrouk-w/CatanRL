import argparse
import csv
import json

from itertools import combinations
from pathlib import Path

from catan_rl.training.evaluation.historical_evaluator import (
    HistoricalEvaluator,
)
from catan_rl.training.evaluation.tournament_result import (
    AgentStatistics,
)


def select_models(
    directory: Path,
    count: int,
) -> list[Path]:

    candidates = []

    for path in directory.iterdir():

        metadata_path = path / "metadata.json"

        if not metadata_path.is_file():
            continue

        if not (path / "weights.pt").is_file():
            continue

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        score = (
            metadata
            .get("evaluation", {})
            .get("baseline", {})
            .get("weighted_win_rate")
        )

        if score is not None:
            candidates.append((path, score))

    candidates.sort(
        key=lambda candidate: (
            -candidate[1],
            candidate[0].name,
        )
    )

    if len(candidates) < count:
        raise ValueError("Not enough evaluated models")

    return [
        path
        for path, _ in candidates[:count]
    ]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--run-name", required=True)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)

    args = parser.parse_args()

    if args.top < 4:
        parser.error("At least four models are required")

    if args.seeds < 1 or args.workers < 1:
        parser.error("Seeds and workers must be positive")

    history_directory = Path("history") / args.run_name

    models = select_models(
        history_directory,
        args.top,
    )

    statistics = {
        model.resolve(): AgentStatistics(name=model.name)
        for model in models
    }

    lineups = list(combinations(models, 4))

    evaluator = HistoricalEvaluator()

    seeds = range(20000, 20000 + args.seeds)

    print("Selected models:")

    for model in models:
        print(model.name)

    for index, lineup in enumerate(lineups, start=1):

        result = evaluator.evaluate(
            candidate=lineup[0],
            opponents=lineup[1:],
            seeds=seeds,
            workers=args.workers,
        )

        for model in result.models:

            stats = statistics[model.model_path.resolve()]

            stats.games += model.games
            stats.wins += model.wins
            stats.total_points += model.total_points

        print(f"Completed lineup: {index}/{len(lineups)}")

    ranking = sorted(
        statistics.values(),
        key=lambda stats: (
            -stats.win_rate,
            -stats.average_points,
        ),
    )

    output_path = (
        Path("results")
        / args.run_name
        / "final_tournament.csv"
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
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
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()