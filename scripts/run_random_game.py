from catan_rl.game_core.game import Game
from catan_rl.agents.random_agent import RandomAgent
from catan_rl.training.simulation.game_runner import GameRunner


def main():

    game = Game(seed=42)

    agents = (
        RandomAgent(seed=100),
        RandomAgent(seed=101),
        RandomAgent(seed=102),
        RandomAgent(seed=103),
    )

    runner = GameRunner(
        game=game,
        agents=agents,
        max_actions=10000,
    )

    result = runner.run()

    print("GAME RESULT")
    print("-" * 30)

    if result.winner_id is not None:
        print(f"Winner: Player {result.winner_id + 1}")
    else:
        print("No winner")

    for index, points in enumerate(result.victory_points):
        print(f"Player {index + 1}: {points} VP")

    print(f"Turns: {result.turn_count}")
    print(f"Actions: {result.action_count}")
    print(f"Truncated: {result.truncated}")
    print(f"Duration: {result.duration_seconds:.4f} s")

    if result.duration_seconds > 0:

        speed = result.action_count / result.duration_seconds

        print(f"Actions per second: {speed:.0f}")


if __name__ == "__main__":
    main()