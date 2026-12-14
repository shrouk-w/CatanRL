from pathlib import Path

import torch

from catan_rl.agents.ppo_agent import PPOAgent
from catan_rl.agents.random_agent import RandomAgent
from catan_rl.game_core.game import Game
from catan_rl.training.simulation.game_runner import GameRunner


def main():

    torch.set_num_threads(1)

    agents = (
        PPOAgent(
            Path("models/ppo_mlp_test"),
            seed=42,
        ),
        RandomAgent(seed=43),
        RandomAgent(seed=44),
        RandomAgent(seed=45),
    )

    game = Game(seed=42)

    runner = GameRunner(game, agents)

    result = runner.run()

    print("=" * 40)
    print(f"Winner: {result.winner_id}")
    print(f"Victory points: {result.victory_points}")
    print(f"Turns: {result.turn_count}")
    print(f"Actions: {result.action_count}")
    print(f"Duration: {result.duration_seconds:.4f} s")
    print(f"Truncated: {result.truncated}")


if __name__ == "__main__":
    main()