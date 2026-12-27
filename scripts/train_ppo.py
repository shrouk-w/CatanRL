import ray

import argparse
from pathlib import Path

from tempfile import TemporaryDirectory

from export_ppo import export_model

from catan_rl.training.ppo.ppo_config import (
    create_ppo_config,
)

from catan_rl.training.training_logger import TrainingLogger

from catan_rl.training.evaluation.training_evaluator import (
    TrainingEvaluator,
)

from itertools import count

from catan_rl.training.experiment_state import ExperimentState

from catan_rl.training.ppo.run_state import (
    recover_run,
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
        nargs="?",
        const=Path("latest"),
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--architecture",
        choices=["mlp", "gnn", "transformer"],
        default="mlp",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--evaluation-interval",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.run_name is None:

        args.run_name = f"ppo_{args.architecture}"

    if args.evaluation_interval is None:

        args.evaluation_interval = (
            args.checkpoint_interval
        )

    if args.workers <= 0:
        parser.error("Workers must be positive")

    if args.evaluation_interval <= 0:
        parser.error("Evaluation interval must be positive")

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
        "algorithm": "ppo",
        "architecture": args.architecture,

        "training": {
            "workers": args.workers,
            "train_batch_size": 4096,
            "minibatch_size": 256,
            "num_epochs": 10,
            "hidden_size": {
                "mlp": 256,
                "gnn": 128,
                "transformer": 96,
            }[args.architecture],
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_param": 0.2,
            "entropy_coeff": 0.01,
            "vf_loss_coeff": 1.0,
            "seed": 42,
            "max_actions": 10000,
        },

        "self_play": {
            "current": 0.40,
            "historical": 0.30,
            "heuristic": 0.25,
            "random": 0.05,
            "guaranteed_current_players": 1,
        },

        "evaluation": {
            "interval": args.evaluation_interval,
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
    if args.architecture == "gnn":

        experiment_config["training"].update({
            "num_layers": 3,
            "context_size": 256,
        })

    elif args.architecture == "transformer":

        experiment_config["training"].update({
            "num_layers": 2,
            "num_heads": 4,
            "feedforward_size": 192,
            "context_size": 256,
        })

    if args.checkpoint_interval != args.evaluation_interval:

        experiment_config["training"][
            "checkpoint_interval"
        ] = args.checkpoint_interval

    if args.resume is None and experiment.state_path.exists():

        raise ValueError(
            "Experiment already exists. Use --resume"
        )

    if (
        args.resume is not None
        and not experiment.config_path.is_file()
    ):

        raise ValueError(
            "Cannot resume without experiment configuration"
        )

    experiment.save_config(
        experiment_config
    )

    resume_state = None

    if args.resume is not None:

        resume_state = experiment.load_state()

        expected_checkpoint = (
            checkpoint_directory
            / f"iteration_{resume_state['iteration']:06d}"
        )

        if args.resume == Path("latest"):

            args.resume = expected_checkpoint

        if args.resume.resolve() != expected_checkpoint:

            raise ValueError(
                "Checkpoint does not match experiment state"
            )

        if not expected_checkpoint.is_dir():

            raise FileNotFoundError(expected_checkpoint)

        recover_run(
            checkpoint_directory=checkpoint_directory,
            history_directory=history_directory,
            results_directory=results_directory,
            state=resume_state,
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
            results_directory,
            resume_iteration=(
                resume_state["iteration"]
                if resume_state is not None
                else None
            ),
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

        config = create_ppo_config(
            workers=args.workers,
            train_batch_size=4096,
            minibatch_size=256,
            num_epochs=10,
            history_directory=str(history_directory),
            architecture=args.architecture,
        )

        algorithm = config.build_algo()

        evaluations_without_improvement = 0

        if resume_state is not None:

            algorithm.restore_from_path(
                str(args.resume.resolve())
            )

            evaluator.best_baseline_score = (
                resume_state["best_baseline_score"]
            )

            evaluations_without_improvement = (
                resume_state["evaluations_without_improvement"]
            )

            print(f"Restored checkpoint: {args.resume}")

            print(
                f"Restored patience: "
                f"{evaluations_without_improvement}"
                f"/{args.patience}"
            )

            if (
                not args.disable_early_stopping
                and resume_state["iteration"] >= args.min_iterations
                and evaluations_without_improvement >= args.patience
            ):

                print("Training already completed")
                return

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

            final_iteration = (
                args.iterations is not None
                and index == args.iterations - 1
            )

            evaluation_due = (
                iteration % args.evaluation_interval == 0
                or final_iteration
            )

            checkpoint_due = (
                iteration % args.checkpoint_interval == 0
                or evaluation_due
            )

            if not checkpoint_due:
                continue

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

            if evaluation_due:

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

                    temporary_model_path.rename(
                        historical_path
                    )

                print(
                    f"Historical model added: "
                    f"{historical_path}"
                )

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
                            2 if evaluator.elite_pool.initialized
                            else 1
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
                best_baseline_score=(
                    evaluator.best_baseline_score
                ),
                elite_models=[
                    model.name
                    for model in evaluator.elite_pool.models
                ],
            )

            if (
                evaluation_due
                and not args.disable_early_stopping
                and iteration >= args.min_iterations
                and evaluations_without_improvement >= args.patience
            ):

                print(
                    "Early stopping: no evaluation improvement"
                )

                break

    finally:

        if logger is not None:
            logger.close()

        if algorithm is not None:
            algorithm.stop()

        ray.shutdown()


if __name__ == "__main__":
    main()
