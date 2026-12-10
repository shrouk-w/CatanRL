from catan_rl.training.environment.catan_environment import (
    CatanEnvironment,
)


def main():

    env = CatanEnvironment()

    env.reset(seed=42)

    total_rewards = {
        agent: 0.0
        for agent in env.possible_agents
    }

    for agent in env.agent_iter():

        observation, reward, terminated, truncated, info = (
            env.last()
        )

        total_rewards[agent] += reward

        if terminated or truncated:

            action = None

        else:

            action = env.action_space(agent).sample(
                mask=observation["action_mask"]
            )

        env.step(action)

    print("PETTINGZOO GAME")
    print("=" * 40)

    print(f"Winner: {env.game.state.winner_id}")
    print(f"Turns: {env.game.state.turn_number}")
    print(f"Actions: {env.action_count}")

    print()

    for agent, reward in total_rewards.items():

        player_id = env.player_ids[agent]

        points = env.game.get_victory_points(player_id)

        print(
            f"{agent}: "
            f"VP={points}, "
            f"Reward={reward:.2f}"
        )

    env.close()


if __name__ == "__main__":
    main()