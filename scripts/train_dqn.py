import ray

import argparse
from pathlib import Path

from tempfile import TemporaryDirectory

from export_dqn import export_model

from catan_rl.training.dqn.dqn_config import (
    create_dqn_config,
)

from catan_rl.training.training_logger import TrainingLogger

from catan_rl.training.evaluation.training_evaluator import (
    TrainingEvaluator,
)

from itertools import count

from catan_rl.training.experiment_state import ExperimentState


def extract_metrics(
    result: dict,
) -> dict[str, int | float]:

    env_metrics = result.get(
        "env_runners",
        result.get("sampler_results", {}),
    )

    learner = (
        result.get("info", {})
        .get("learner", {})
        .get("shared_policy", {})
    )

    learner_stats = learner.get(
        "learner_stats", {}
    )

    environment_steps = result.get(
        "num_env_steps_sampled",
        result.get("timesteps_total", 0),
    )

    iteration_steps = result.get(
        "num_env_steps_sampled_this_iter",
        result.get("timesteps_this_iter", 0),
    )

    iteration_time = result["time_this_iter_s"]

    return {
        "environment_steps": int(environment_steps),

        "completed_episodes_this_iteration": env_metrics.get(
            "num_episodes",
            env_metrics.get("episodes_this_iter", float("nan")),
        ),

        "mean_episode_length": env_metrics.get(
            "episode_len_mean",
            float("nan"),
        ),

        "mean_episode_return": env_metrics.get(
            "episode_reward_mean",
            env_metrics.get(
                "episode_return_mean",
                float("nan"),
            ),
        ),

        "mean_q": learner_stats.get(
            "mean_q", float("nan")
        ),

        "min_q": learner_stats.get(
            "min_q", float("nan")
        ),

        "max_q": learner_stats.get(
            "max_q", float("nan")
        ),

        "mean_td_error": learner.get(
            "mean_td_error", float("nan")
        ),

        "gradient_norm": learner_stats.get(
            "grad_gnorm", float("nan")
        ),

        "gradient_updates": learner.get(
            "num_grad_updates_lifetime", 0
        ),

        "iteration_time": iteration_time,

        "total_time": result["time_total_s"],

        "steps_per_second": (
            iteration_steps / iteration_time
            if iteration_time > 0 else 0
        ),
    }


def print_metrics(result: dict) -> None:

    print("=" * 60)
    print(f"Iteration: {result['training_iteration']}")
    print("=" * 60)

    for name, value in extract_metrics(result).items():
        print(f"{name}: {value:.4f}")

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--min-iterations",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--disable-early-stopping",
        action="store_true",
    )

    parser.add_argument(
        "--evaluation-seeds",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--evaluation-workers",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.005,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=250,
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default="dqn_mlp",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    if args.iterations is not None and args.iterations <= 0:
        parser.error("Iterations must be positive")

    if args.checkpoint_interval <= 0:
        parser.error("Checkpoint interval must be positive")

    if args.patience <= 0:
        parser.error("Patience must be positive")

    if args.min_iterations < 0:
        parser.error("Minimum iterations cannot be negative")

    if args.evaluation_seeds <= 0:
        parser.error("Evaluation seeds must be positive")

    if args.evaluation_workers <= 0:
        parser.error("Evaluation workers must be positive")

    if not 0 <= args.min_improvement <= 1:
        parser.error("Minimum improvement must be between 0 and 1")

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

    results_directory = (
        Path("results") / args.run_name
    ).resolve()

    experiment = ExperimentState(
        results_directory
    )

    experiment_config = {
        "algorithm": "dqn",
        "architecture": "mlp",

        "training": {
            "workers": args.workers,
            "train_batch_size": 256,
            "steps_per_iteration": 4096,
            "hidden_size": 256,
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "seed": 42,
            "max_actions": 10000,
            "replay_buffer_capacity": 50000,
            "learning_starts": 10000,
            "target_network_update_freq": 4096,
            "training_intensity": 1.0,
            "initial_epsilon": 1.0,
            "final_epsilon": 0.05,
            "epsilon_timesteps": 1000000,
            "prioritized_replay_alpha": 0.6,
            "prioritized_replay_beta": 0.4,
            "store_buffer_in_checkpoints": True,
            "dueling": False,
            "double_q": False,
            "num_atoms": 1,
            "n_step": 1,
        },

        "self_play": {
            "current": 0.40,
            "historical": 0.30,
            "heuristic": 0.25,
            "random": 0.05,
            "guaranteed_current_players": 1,
        },

        "evaluation": {
            "interval": args.checkpoint_interval,
            "seed_start": 10000,
            "seed_count": args.evaluation_seeds,
            "workers": args.evaluation_workers,
            "elite_pool_size": 3,
            "min_improvement": args.min_improvement,
            "historical_min_improvement": 0.03,
            "baseline_threshold": 0.90,
            "scenario_weights": TrainingEvaluator.SCENARIO_WEIGHTS,
        },

        "early_stopping": {
            "min_iterations": args.min_iterations,
            "patience": args.patience,
            "disabled": args.disable_early_stopping,
        },
    }

    if args.resume is None and experiment.state_path.exists():

        raise ValueError(
            "Experiment already exists. Use --resume"
        )

    experiment.save_config(
        experiment_config
    )

    ray.init(
        runtime_env={
            "excludes": [
                "/checkpoints/",
                "/history/",
                "/results/",
                "/models/",
            ],
        },
    )

    algorithm = None

    logger = None

    try:

        logger = TrainingLogger(
            Path("results") / args.run_name
        )

        evaluator = TrainingEvaluator(
            history_directory=history_directory,
            results_directory=results_directory,
            seed_count=args.evaluation_seeds,
            workers=args.evaluation_workers,
            min_improvement=args.min_improvement,
            historical_min_improvement=0.03,
            baseline_threshold=0.90,
        )

        config = create_dqn_config(
            workers=args.workers,
            train_batch_size=256,
            steps_per_iteration=4096,
            replay_buffer_capacity=50000,
            learning_starts=10000,
            history_directory=str(history_directory),
            seed=42,
        )

        algorithm = config.build_algo()

        if args.resume is not None:

            algorithm.restore(
                str(args.resume.resolve())
            )

            print(f"Restored checkpoint: {args.resume}")

        evaluations_without_improvement = 0

        if args.resume is not None:

            state = experiment.load_state()

            evaluator.best_baseline_score = state["best_baseline_score"]

            expected_checkpoint = (
                checkpoint_directory
                / f"iteration_{state['iteration']:06d}"
            )

            if args.resume.resolve() != expected_checkpoint:

                raise ValueError(
                    "Checkpoint does not match experiment state"
                )

            evaluations_without_improvement = (
                state["evaluations_without_improvement"]
            )

            print(
                f"Restored patience: "
                f"{evaluations_without_improvement}"
                f"/{args.patience}"
            )

        iterations = (
            count()
            if args.iterations is None
            else range(args.iterations)
        )

        for index in iterations:

            result = algorithm.train()

            print_metrics(result)

            iteration = result["training_iteration"]

            logger.log(
                iteration=iteration,
                metrics=extract_metrics(result),
            )

            if (
                iteration % args.checkpoint_interval == 0
                or (
                    args.iterations is not None
                    and index == args.iterations - 1
                )
            ):

                checkpoint_path = (
                    checkpoint_directory
                    / f"iteration_{iteration:06d}"
                )

                if checkpoint_path.exists():
                    raise FileExistsError(checkpoint_path)

                algorithm.save(
                    checkpoint_dir=str(checkpoint_path)
                )

                saved_path = checkpoint_path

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
                        network=algorithm.get_policy(
                            "shared_policy"
                        ).model.network,
                        output_directory=temporary_model_path,
                        source_checkpoint=checkpoint_path.name,
                    )

                    temporary_model_path.rename(historical_path)

                print(f"Historical model added: {historical_path}")

                evaluation_result = evaluator.evaluate(
                    iteration=iteration,
                    model_path=historical_path,
                )

                if evaluation_result is True:

                    evaluations_without_improvement = 0

                elif evaluation_result is False:

                    evaluations_without_improvement += 1

                logger.log_evaluation(
                    iteration=iteration,
                    metrics={
                        **evaluator.last_metrics,
                        "evaluations_without_improvement": (
                            evaluations_without_improvement
                        ),
                        "stage": (
                            2 if evaluator.elite_pool.initialized else 1
                        ),
                    },
                )

                print(
                    f"Evaluations without improvement: "
                    f"{evaluations_without_improvement}"
                    f"/{args.patience}"
                )

                experiment.save_state(
                    iteration=iteration,
                    evaluations_without_improvement=(
                        evaluations_without_improvement
                    ),
                    best_baseline_score=evaluator.best_baseline_score,
                )

                if (
                    not args.disable_early_stopping
                    and iteration >= args.min_iterations
                    and evaluations_without_improvement >= args.patience
                ):

                    print("Early stopping: no evaluation improvement")

                    break

    finally:

        if logger is not None:
            logger.close()

        if algorithm is not None:
            algorithm.stop()

        ray.shutdown()


if __name__ == "__main__":
    main()
