import argparse
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from catan_rl.training.alphazero.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    export_model,
)

from catan_rl.training.alphazero.parallel_self_play import (
    ParallelSelfPlay,
)

from catan_rl.training.alphazero.replay_buffer import (
    ReplayBuffer,
)

from catan_rl.training.alphazero.trainer import (
    AlphaZeroTrainer,
)

from catan_rl.training.networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)

from catan_rl.training.encoding.action_encoder import (
    ActionEncoder,
)

from catan_rl.training.encoding.mlp_observation_encoder import (
    MLPObservationEncoder,
)

from catan_rl.training.evaluation.training_evaluator import (
    TrainingEvaluator,
)

from catan_rl.training.training_logger import TrainingLogger

from catan_rl.training.experiment_state import ExperimentState


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--run-name", default="alphazero_mlp")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)

    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--games-per-iteration", type=int, default=16)
    parser.add_argument("--simulations", type=int, default=256)

    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--updates-per-iteration", type=int, default=16)
    parser.add_argument("--learning-starts", type=int, default=1024)
    parser.add_argument("--buffer-capacity", type=int, default=50000)

    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--temperature", type=float, default=1.0)

    parser.add_argument("--max-actions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--evaluation-seeds", type=int, default=5)
    parser.add_argument("--evaluation-workers", type=int, default=8)

    parser.add_argument("--min-iterations", type=int, default=20)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-improvement", type=float, default=0.005)

    parser.add_argument(
        "--disable-early-stopping",
        action="store_true",
    )

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    args = parser.parse_args()

    positive_parameters = (
        "workers",
        "games_per_iteration",
        "simulations",
        "batch_size",
        "updates_per_iteration",
        "learning_starts",
        "buffer_capacity",
        "max_actions",
        "checkpoint_interval",
        "evaluation_workers",
        "patience",
    )

    for name in positive_parameters:

        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")

    if args.iterations is not None and args.iterations <= 0:
        parser.error("Iterations must be positive")

    if args.evaluation_seeds < 0:
        parser.error("Evaluation seeds cannot be negative")

    if args.buffer_capacity < max(
        args.learning_starts,
        args.batch_size,
    ):
        parser.error("Replay buffer capacity is too small")

    if args.seed < 0:
        parser.error("Seed cannot be negative")

    if args.temperature < 0 or args.c_puct < 0:
        parser.error("Temperature and c_puct cannot be negative")

    return args


def run_iteration(
    args,
    iteration,
    parallel,
    trainer,
    replay_buffer,
    progress,
):

    start_time = perf_counter()

    print("=" * 60)
    print(f"Iteration: {iteration}")
    print(
        f"Generating {args.games_per_iteration} games...",
        flush=True,
    )

    seed_start = (
        (args.seed + 1) * 1_000_000
        + progress["games"]
    )

    seeds = list(range(
        seed_start,
        seed_start + args.games_per_iteration,
    ))

    results = parallel.generate(
        trainer.network,
        seeds,
    )

    self_play_time = perf_counter() - start_time

    generated_samples = 0
    environment_steps = 0
    truncated_games = 0

    for result in results:

        replay_buffer.extend(result.samples)

        generated_samples += len(result.samples)

        environment_steps += (
            result.game_result.action_count
        )

        truncated_games += int(
            result.game_result.truncated
        )

    print(
        f"Generated {generated_samples} samples "
        f"in {self_play_time:.2f} s",
        flush=True,
    )

    training_start = perf_counter()

    learner_metrics = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "total_loss": 0.0,
        "gradient_norm": 0.0,
    }

    updates = 0
    value_samples = 0

    if len(replay_buffer) >= max(
        args.learning_starts,
        args.batch_size,
    ):

        for _ in range(args.updates_per_iteration):

            batch = replay_buffer.sample(
                args.batch_size
            )

            metrics = trainer.train_batch(batch)

            for name in learner_metrics:

                learner_metrics[name] += metrics[name]

            value_samples += metrics["value_samples"]

            updates += 1

    if updates:

        for name in learner_metrics:

            learner_metrics[name] /= updates

    training_time = perf_counter() - training_start

    iteration_time = perf_counter() - start_time

    progress["iteration"] = iteration
    progress["games"] += len(results)
    progress["environment_steps"] += environment_steps
    progress["gradient_updates"] += updates
    progress["total_time"] += iteration_time

    return {
        "games": progress["games"],
        "environment_steps": progress["environment_steps"],
        "episodes_this_iteration": len(results),
        "truncated_games": truncated_games,
        "generated_samples": generated_samples,
        "replay_buffer_size": len(replay_buffer),
        "mean_episode_length": (
            environment_steps / len(results)
        ),
        **learner_metrics,
        "value_samples_trained": value_samples,
        "gradient_updates": progress["gradient_updates"],
        "updates_this_iteration": updates,
        "self_play_time": self_play_time,
        "training_time": training_time,
        "iteration_time": iteration_time,
        "total_time": progress["total_time"],
        "steps_per_second": (
            environment_steps / iteration_time
        ),
        "samples_per_second": (
            generated_samples / iteration_time
        ),
    }


def main():

    args = parse_args()

    torch.manual_seed(args.seed)

    checkpoint_directory = (
        Path("checkpoints") / args.run_name
    ).resolve()

    history_directory = (
        Path("history") / args.run_name
    ).resolve()

    results_directory = (
        Path("results") / args.run_name
    ).resolve()

    checkpoint_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    experiment = ExperimentState(results_directory)

    if (
        args.resume is None
        and experiment.config_path.exists()
    ):
        raise ValueError(
            "Experiment already exists. Use --resume"
        )

    config = {
        "algorithm": "alphazero",
        "architecture": "mlp",

        "training": {
            "workers": args.workers,
            "games_per_iteration": args.games_per_iteration,
            "num_simulations": args.simulations,
            "batch_size": args.batch_size,
            "updates_per_iteration": args.updates_per_iteration,
            "learning_starts": args.learning_starts,
            "replay_buffer_capacity": args.buffer_capacity,
            "learning_rate": args.learning_rate,
            "hidden_size": 256,
            "c_puct": args.c_puct,
            "temperature": args.temperature,
            "dirichlet_alpha": 0.3,
            "dirichlet_epsilon": 0.25,
            "max_grad_norm": 5.0,
            "seed": args.seed,
            "max_actions": args.max_actions,
            "device": args.device,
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
            "min_improvement": args.min_improvement,
            "historical_min_improvement": 0.03,
            "baseline_threshold": 0.90,
            "elite_pool_size": 3,
            "scenario_weights": (
                TrainingEvaluator.SCENARIO_WEIGHTS
            ),
        },

        "early_stopping": {
            "min_iterations": args.min_iterations,
            "patience": args.patience,
            "disabled": args.disable_early_stopping,
        },
    }

    experiment.save_config(config)

    network = MLPPolicyValueNetwork(
        observation_size=MLPObservationEncoder.SIZE,
        action_count=ActionEncoder().size,
        hidden_size=256,
    )

    trainer = AlphaZeroTrainer(
        network=network,
        learning_rate=args.learning_rate,
        device=args.device,
    )

    replay_buffer = ReplayBuffer(
        capacity=args.buffer_capacity,
        seed=args.seed,
    )

    evaluator = None

    if args.evaluation_seeds > 0:

        evaluator = TrainingEvaluator(
            history_directory=history_directory,
            results_directory=results_directory,
            seed_count=args.evaluation_seeds,
            workers=args.evaluation_workers,
            min_improvement=args.min_improvement,
            historical_min_improvement=0.03,
            baseline_threshold=0.90,
        )

    progress = {
        "iteration": 0,
        "games": 0,
        "environment_steps": 0,
        "gradient_updates": 0,
        "total_time": 0.0,
    }

    evaluations_without_improvement = 0

    if args.resume is not None:

        state = experiment.load_state()

        expected_checkpoint = (
            checkpoint_directory
            / f"iteration_{state['iteration']:06d}"
        )

        if args.resume.resolve() != expected_checkpoint:

            raise ValueError(
                "Checkpoint does not match experiment state"
            )

        progress = load_checkpoint(
            directory=args.resume,
            trainer=trainer,
            replay_buffer=replay_buffer,
        )

        if progress["iteration"] != state["iteration"]:
            raise ValueError("Invalid checkpoint iteration")

        evaluations_without_improvement = (
            state["evaluations_without_improvement"]
        )

        if evaluator is not None:

            evaluator.best_baseline_score = (
                state["best_baseline_score"]
            )

        print(f"Restored checkpoint: {args.resume}")
        print(f"Restored replay buffer: {len(replay_buffer)}")

        print(
            f"Restored patience: "
            f"{evaluations_without_improvement}/{args.patience}"
        )

    logger = TrainingLogger(results_directory)

    parallel = None

    start_iteration = int(progress["iteration"]) + 1

    end_iteration = (
        start_iteration + args.iterations - 1
        if args.iterations is not None
        else None
    )

    iterations = (
        count(start_iteration)
        if end_iteration is None
        else range(start_iteration, end_iteration + 1)
    )

    print(f"Learner device: {trainer.device}")
    print(f"Self-play workers: {args.workers}")
    print(f"MCTS simulations: {args.simulations}")

    try:

        for iteration in iterations:

            if parallel is None:

                parallel = ParallelSelfPlay(
                    workers=args.workers,
                    history_directory=history_directory,
                    num_simulations=args.simulations,
                    c_puct=args.c_puct,
                    temperature=args.temperature,
                    max_actions=args.max_actions,
                )

            metrics = run_iteration(
                args=args,
                iteration=iteration,
                parallel=parallel,
                trainer=trainer,
                replay_buffer=replay_buffer,
                progress=progress,
            )

            for name, value in metrics.items():

                print(f"{name}: {value:.4f}")

            logger.log(
                iteration=iteration,
                metrics=metrics,
            )

            if (
                iteration % args.checkpoint_interval != 0
                and iteration != end_iteration
            ):
                continue

            name = f"iteration_{iteration:06d}"

            checkpoint_path = checkpoint_directory / name

            save_checkpoint(
                checkpoint_path,
                trainer,
                replay_buffer,
                progress,
            )

            print(f"Saved checkpoint: {checkpoint_path}")

            historical_path = history_directory / name

            with TemporaryDirectory(
                dir=history_directory.parent
            ) as temporary_directory:

                temporary_model = (
                    Path(temporary_directory) / name
                )

                export_model(
                    network=trainer.network,
                    output_directory=temporary_model,
                    source_checkpoint=name,
                    num_simulations=args.simulations,
                    c_puct=args.c_puct,
                )

                temporary_model.rename(historical_path)

            print(f"Historical model added: {historical_path}")

            if evaluator is not None:

                parallel.close()
                parallel = None

                evaluation_start = perf_counter()

                improved = evaluator.evaluate(
                    iteration=iteration,
                    model_path=historical_path,
                )

                if improved:

                    evaluations_without_improvement = 0

                else:

                    evaluations_without_improvement += 1

                logger.log_evaluation(
                    iteration=iteration,
                    metrics={
                        **evaluator.last_metrics,
                        "duration_seconds": (
                            perf_counter() - evaluation_start
                        ),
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
                    "Evaluations without improvement: "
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
                    if evaluator is not None
                    else None
                ),
            )

            if (
                evaluator is not None
                and not args.disable_early_stopping
                and iteration >= args.min_iterations
                and evaluations_without_improvement
                >= args.patience
            ):

                print("Early stopping: no evaluation improvement")

                break

    finally:

        if parallel is not None:
            parallel.close()

        logger.close()


if __name__ == "__main__":

    main()