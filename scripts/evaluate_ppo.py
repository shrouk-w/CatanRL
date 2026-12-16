import argparse
from pathlib import Path

from catan_rl.training.evaluation.model_evaluator import (
    ModelEvaluator,
    SCENARIOS,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    evaluator = ModelEvaluator(
        model_path=args.model
    )

    seeds = range(
        10000,
        10000 + args.seeds,
    )

    results = []

    for scenario in SCENARIOS:

        result = evaluator.evaluate(
            scenario=scenario,
            seeds=seeds,
            workers=args.workers,
        )

        results.append(result)

        print("=" * 50)
        print(f"Scenario: {result.scenario}")
        print(f"Games: {result.games}")
        print(f"Wins: {result.wins}")
        print(f"Win rate: {result.win_rate:.2%}")
        print(f"Average points: {result.average_points:.2f}")
        print(f"Average turns: {result.average_turns:.2f}")
        print(
            f"Average winning turns: "
            f"{result.average_winning_turns:.2f}"
        )
        print(f"Truncated: {result.truncated}")
        print(f"Duration: {result.duration_seconds:.2f} s")

    average_win_rate = (
        sum(result.win_rate for result in results)
        / len(results)
    )

    print("=" * 50)
    print(f"Average win rate: {average_win_rate:.2%}")


if __name__ == "__main__":
    main()