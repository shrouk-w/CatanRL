from pathlib import Path

from .model_evaluator import (
    ModelEvaluator,
    SCENARIOS,
)

from .historical_evaluator import HistoricalEvaluator
from .evaluation_logger import EvaluationLogger

from ..self_play.elite_pool import ElitePool


class TrainingEvaluator:

    SCENARIO_WEIGHTS = {
        "random": 0.10,
        "balanced": 0.25,
        "expansion": 0.20,
        "city": 0.20,
        "mixed": 0.25,
    }

    def __init__(
        self,
        history_directory: Path,
        results_directory: Path,
        seed_count: int = 100,
        workers: int = 8,
        min_improvement: float = 0.005,
        historical_min_improvement: float = 0.03,
        baseline_threshold: float = 0.90,
    ) -> None:

        self.history_directory = history_directory
        self.workers = workers

        self.min_improvement = min_improvement
        self.historical_min_improvement = historical_min_improvement
        self.baseline_threshold = baseline_threshold

        self.best_baseline_score: float | None = None
        self.last_metrics: dict[str, float] = {}

        self.seeds = range(
            10000,
            10000 + seed_count,
        )

        self.logger = EvaluationLogger(results_directory)
        self.elite_pool = ElitePool(history_directory)
        self.historical_evaluator = HistoricalEvaluator()

    def evaluate(
        self,
        iteration: int,
        model_path: Path,
    ) -> bool:

        model_evaluator = ModelEvaluator(
            model_path
        )

        baseline_results = []
        win_rates = {}
        average_points = {}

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

            win_rates[scenario] = result.win_rate
            average_points[scenario] = result.average_points

            print(
                f"{scenario}: "
                f"{result.win_rate:.2%}"
            )

        weighted_score = sum(
            win_rates[scenario] * weight
            for scenario, weight in self.SCENARIO_WEIGHTS.items()
        )

        baseline_score = self.logger.log_baseline(
            iteration=iteration,
            model_path=model_path,
            results=baseline_results,
            weighted_score=weighted_score,
        )

        print(f"Baseline average: {baseline_score:.2%}")
        print(f"Weighted average: {weighted_score:.2%}")

        self.last_metrics = {
            f"win_rate/{scenario}": win_rate
            for scenario, win_rate in win_rates.items()
        }

        for scenario, points in average_points.items():
            self.last_metrics[f"average_points/{scenario}"] = points

        self.last_metrics["average_win_rate"] = baseline_score
        self.last_metrics["weighted_win_rate"] = weighted_score

        if not self.elite_pool.initialized:

            improved = (
                self.best_baseline_score is None
                or weighted_score - self.best_baseline_score
                >= self.min_improvement
            )

            if improved:
                self.best_baseline_score = weighted_score

                print("Baseline improvement accepted")
            else:
                print("No baseline improvement")

            self.last_metrics["best_weighted_win_rate"] = (
                self.best_baseline_score
            )

            historical_models = list(
                self.history_directory.glob("iteration_*/metadata.json")
            )

            if (
                weighted_score >= self.baseline_threshold
                and len(historical_models) >= 3
            ):
                self.elite_pool.initialize()

                print("Historical evaluation stage initialized")

                return True

            return improved

        historical_result = self.historical_evaluator.evaluate(
            candidate=model_path,
            opponents=tuple(self.elite_pool.models),
            seeds=self.seeds,
            workers=self.workers,
        )

        self.last_metrics["historical/win_rate"] = (
            historical_result.candidate.win_rate
        )

        self.last_metrics["historical/improvement"] = (
            historical_result.improvement
        )

        for model in historical_result.models:

            print(
                f"{model.model_path.name}: "
                f"{model.win_rate:.2%}"
            )

        accepted = (
            historical_result.improvement
            >= self.historical_min_improvement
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