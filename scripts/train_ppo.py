import ray

from catan_rl.training.ppo.ppo_config import (
    create_ppo_config,
)


def print_metrics(result: dict) -> None:

    env_metrics = result["env_runners"]

    learner_metrics = result["learners"]["shared_policy"]

    iteration = result["training_iteration"]

    print("=" * 60)
    print(f"Iteration: {iteration}")
    print("=" * 60)

    print(
        f"Environment steps: "
        f"{env_metrics['num_env_steps_sampled_lifetime']:.0f}"
    )

    print(
        f"Completed episodes: "
        f"{env_metrics['num_episodes_lifetime']:.0f}"
    )

    print(
        f"Mean episode length: "
        f"{env_metrics.get('episode_len_mean', float('nan')):.2f}"
    )

    print(
        f"Mean episode return: "
        f"{env_metrics.get('episode_return_mean', float('nan')):.4f}"
    )

    print(f"Policy loss: {learner_metrics['policy_loss']:.6f}")
    print(f"Value loss: {learner_metrics['vf_loss']:.6f}")
    print(f"Total loss: {learner_metrics['total_loss']:.6f}")
    print(f"Entropy: {learner_metrics['entropy']:.6f}")
    print(f"KL divergence: {learner_metrics['mean_kl_loss']:.6f}")

    print(
        f"Value explained variance: "
        f"{learner_metrics['vf_explained_var']:.6f}"
    )

    print(f"Iteration time: {result['time_this_iter_s']:.2f} s")
    print(f"Total time: {result['time_total_s']:.2f} s")

    steps_per_second = (
        env_metrics["num_env_steps_sampled"]
        / result["time_this_iter_s"]
    )

    print(f"Steps per second: {steps_per_second:.2f}")


def main():

    ray.init()

    algorithm = None

    try:

        config = create_ppo_config(
            workers=4,
            train_batch_size=4096,
            minibatch_size=256,
            num_epochs=10,
        )

        algorithm = config.build_algo()

        for iteration in range(5):

            result = algorithm.train()

            print_metrics(result)

    finally:

        if algorithm is not None:
            algorithm.stop()

        ray.shutdown()


if __name__ == "__main__":
    main()