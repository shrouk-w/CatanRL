from pathlib import Path

from .model_evaluator import (
    ModelEvaluator,
    SCENARIOS,
)

from .historical_evaluator import HistoricalEvaluator
from .evaluation_logger import EvaluationLogger

from ..self_play.elite_pool import ElitePool


class TrainingEvaluator:

    def __init__(
        self,
        history_directory: Path,
        results_directory: Path,
        warmup_iterations: int = 1000,
        seed_count: int = 100,
        workers: int = 8,
        min_improvement: float = 0.03,
    ) -> None:

        self.warmup_iterations = warmup_iterations
        self.workers = workers
        self.min_improvement = min_improvement

        self.seeds = range(
            10000,
            10000 + seed_count,
        )

        self.logger = EvaluationLogger(
            results_directory
        )

        self.elite_pool = ElitePool(
            history_directory
        )

        self.historical_evaluator = (
            HistoricalEvaluator()
        )

    def evaluate(
        self,
        iteration: int,
        model_path: Path,
    ) -> bool | None:

        model_evaluator = ModelEvaluator(
            model_path
        )

        baseline_results = []

        print("=" * 60)
        print(f"Evaluation: iteration {iteration}")
        print("=" * 60)

        for scenario in SCENARIOS:

            result = model_evaluator.evaluate(
                scenario=scenario,
                seeds=self.seeds,
                workers=self.workers,
            )

            baseline_results.append(result)

            print(
                f"{scenario}: "
                f"{result.win_rate:.2%}"
            )

        baseline_score = self.logger.log_baseline(
            iteration=iteration,
            model_path=model_path,
            results=baseline_results,
        )

        print(
            f"Baseline average: "
            f"{baseline_score:.2%}"
        )

        if not self.elite_pool.initialized:

            if iteration >= self.warmup_iterations:

                self.elite_pool.initialize()

                print("Elite pool initialized")

                for model in self.elite_pool.models:
                    print(model.name)

            return None

        historical_result = (
            self.historical_evaluator.evaluate(
                candidate=model_path,
                opponents=tuple(
                    self.elite_pool.models
                ),
                seeds=self.seeds,
                workers=self.workers,
            )
        )

        for model in historical_result.models:

            print(
                f"{model.model_path.name}: "
                f"{model.win_rate:.2%}"
            )

        accepted = (
            historical_result.improvement
            >= self.min_improvement
        )

        self.logger.log_historical(
            iteration=iteration,
            result=historical_result,
            accepted=accepted,
        )

        print(
            f"Historical improvement: "
            f"{historical_result.improvement:+.2%}"
        )

        if accepted:

            self.elite_pool.replace(
                removed_model=(
                    historical_result
                    .weakest_opponent.model_path
                ),
                new_model=model_path,
            )

            print("Candidate accepted")

        else:

            print("Candidate rejected")

        print("Elite pool:")

        for model in self.elite_pool.models:
            print(model.name)

        return accepted