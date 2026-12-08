import csv

from pathlib import Path
from functools import partial

from catan_rl.agents.random_agent import RandomAgent

from catan_rl.agents.heuristic.heuristic_agent import (
    HeuristicAgent,
)

from catan_rl.agents.heuristic.strategy import (
    BALANCED,
    EXPANSION,
    CITY,
)

from catan_rl.training.evaluation.tournament import (
    Tournament,
)


def main():

    participants = (
        ("Random", RandomAgent),
        ("Balanced", partial(HeuristicAgent, BALANCED)),
        ("Expansion", partial(HeuristicAgent, EXPANSION)),
        ("City", partial(HeuristicAgent, CITY)),
    )

    tournament = Tournament(participants)

    result = tournament.run(
        seeds=range(100),
        workers=16,
    )

    ranking = sorted(
        result.agents,
        key=lambda stats: stats.win_rate,
        reverse=True,
    )

    print("BASELINE TOURNAMENT")
    print("=" * 60)

    print(f"Games: {result.total_games}")
    print(f"Completed: {result.completed_games}")
    print(f"Truncated: {result.truncated_games}")
    print(f"Average turns: {result.average_turns:.2f}")
    print(f"Total actions: {result.total_actions}")
    print(f"Duration: {result.duration_seconds:.2f} s")
    print(
        f"Actions per second: "
        f"{result.actions_per_second:.0f}"
    )

    print()
    print(
        f"{'Agent':<15}"
        f"{'Games':>8}"
        f"{'Wins':>8}"
        f"{'Win rate':>12}"
        f"{'Avg VP':>10}"
    )

    print("-" * 60)

    for stats in ranking:

        print(
            f"{stats.name:<15}"
            f"{stats.games:>8}"
            f"{stats.wins:>8}"
            f"{stats.win_rate:>11.2%}"
            f"{stats.average_points:>10.2f}"
        )

    output_directory = Path("results")

    output_directory.mkdir(exist_ok=True)

    output_path = (
        output_directory / "baseline_tournament.csv"
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "agent",
            "games",
            "wins",
            "win_rate",
            "average_points",
        ])

        for stats in ranking:

            writer.writerow([
                stats.name,
                stats.games,
                stats.wins,
                stats.win_rate,
                stats.average_points,
            ])

    print()
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()