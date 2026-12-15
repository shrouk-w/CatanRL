import ray

import argparse
from pathlib import Path

from tempfile import TemporaryDirectory

from export_ppo import export_model

from catan_rl.training.ppo.ppo_config import (
    create_ppo_config,
)

from catan_rl.training.training_logger import TrainingLogger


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


def extract_metrics(
    result: dict,
) -> dict[str, int | float]:

    env_metrics = result["env_runners"]

    learner_metrics = (
        result["learners"]["shared_policy"]
    )

    return {
        "environment_steps": int(
            env_metrics["num_env_steps_sampled_lifetime"]
        ),

        "completed_episodes": int(
            env_metrics["num_episodes_lifetime"]
        ),

        "mean_episode_length": env_metrics.get(
            "episode_len_mean",
            float("nan"),
        ),

        "mean_episode_return": env_metrics.get(
            "episode_return_mean",
            float("nan"),
        ),

        "policy_loss": learner_metrics["policy_loss"],

        "value_loss": learner_metrics["vf_loss"],

        "total_loss": learner_metrics["total_loss"],

        "entropy": learner_metrics["entropy"],

        "kl_divergence": learner_metrics["mean_kl_loss"],

        "value_explained_variance": (
            learner_metrics["vf_explained_var"]
        ),

        "iteration_time": result["time_this_iter_s"],

        "total_time": result["time_total_s"],

        "steps_per_second": (
            env_metrics["num_env_steps_sampled"]
            / result["time_this_iter_s"]
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default="ppo_mlp",
    )

    args = parser.parse_args()

    parser = argparse.ArgumentParser()

    checkpoint_directory = (
        Path("checkpoints") / args.run_name
    ).resolve()

    history_directory = (
        Path("history") / args.run_name
    ).resolve()

    checkpoint_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    ray.init()

    algorithm = None

    logger = None

    try:

        logger = TrainingLogger(
            Path("results") / args.run_name
        )

        config = create_ppo_config(
            workers=4,
            train_batch_size=4096,
            minibatch_size=256,
            num_epochs=10,
            history_directory=str(history_directory),
        )

        algorithm = config.build_algo()

        if args.resume is not None:

            algorithm.restore_from_path(
                str(args.resume.resolve())
            )

            print(f"Restored checkpoint: {args.resume}")

        for index in range(args.iterations):

            result = algorithm.train()

            print_metrics(result)

            iteration = result["training_iteration"]

            logger.log(
                iteration=iteration,
                metrics=extract_metrics(result),
            )

            if (
                iteration % args.checkpoint_interval == 0
                or index == args.iterations - 1
            ):

                checkpoint_path = (
                    checkpoint_directory
                    / f"iteration_{iteration:06d}"
                )

                if checkpoint_path.exists():
                    raise FileExistsError(checkpoint_path)

                saved_path = algorithm.save_to_path(
                    str(checkpoint_path)
                )

                print(f"Saved checkpoint: {saved_path}")

                historical_path = (
                    history_directory
                    / f"iteration_{iteration:06d}"
                )

                with TemporaryDirectory(
                    dir=history_directory.parent
                ) as temporary_directory:

                    temporary_model_path = (
                        Path(temporary_directory)
                        / historical_path.name
                    )

                    export_model(
                        checkpoint_path=Path(saved_path),
                        output_directory=temporary_model_path,
                    )

                    temporary_model_path.rename(historical_path)

                print(f"Historical model added: {historical_path}")

    finally:

        if logger is not None:
            logger.close()

        if algorithm is not None:
            algorithm.stop()

        ray.shutdown()


if __name__ == "__main__":
    main()
