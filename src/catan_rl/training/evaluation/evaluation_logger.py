import csv
import json
from pathlib import Path

from .model_evaluator import EvaluationResult
from .historical_evaluator import HistoricalEvaluationResult


class EvaluationLogger:

    def __init__(
        self,
        directory: Path,
    ) -> None:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.baseline_path = (
            directory / "baseline_evaluation.csv"
        )

        self.historical_path = (
            directory / "historical_evaluation.csv"
        )

    def log_baseline(
        self,
        iteration: int,
        model_path: Path,
        results: list[EvaluationResult],
        weighted_score: float,
    ) -> float:

        average_win_rate = (
            sum(result.win_rate for result in results)
            / len(results)
        )

        baseline = {}

        for result in results:

            baseline[result.scenario] = result.win_rate

            row = {
                "iteration": iteration,
                "model": model_path.name,
                "scenario": result.scenario,
                "games": result.games,
                "wins": result.wins,
                "win_rate": result.win_rate,
                "average_points": result.average_points,
                "average_turns": result.average_turns,
                "average_winning_turns": (
                    result.average_winning_turns
                ),
                "total_actions": result.total_actions,
                "truncated": result.truncated,
                "duration_seconds": result.duration_seconds,
            }

            self._append_row(
                self.baseline_path,
                row,
            )

        baseline["average_win_rate"] = average_win_rate
        baseline["weighted_win_rate"] = weighted_score

        self._update_metadata(
            model_path,
            "baseline",
            baseline,
        )

        return average_win_rate

    def log_historical(
        self,
        iteration: int,
        result: HistoricalEvaluationResult,
        accepted: bool,
    ) -> None:

        candidate = result.candidate

        for model in result.models:

            row = {
                "iteration": iteration,
                "candidate": candidate.model_path.name,
                "model": model.model_path.name,
                "games": model.games,
                "wins": model.wins,
                "win_rate": model.win_rate,
                "average_points": model.average_points,
                "truncated_games": result.truncated_games,
                "duration_seconds": result.duration_seconds,
                "accepted": accepted,
            }

            self._append_row(
                self.historical_path,
                row,
            )

        historical = {
            "win_rate": candidate.win_rate,

            "opponents": [
                model.model_path.name
                for model in result.models[1:]
            ],

            "results": {
                model.model_path.name: model.win_rate
                for model in result.models
            },

            "weakest_opponent": (
                result.weakest_opponent.model_path.name
            ),

            "improvement": result.improvement,
            "accepted": accepted,
        }

        self._update_metadata(
            candidate.model_path,
            "historical",
            historical,
        )

    @staticmethod
    def _append_row(
        path: Path,
        row: dict,
    ) -> None:

        file_exists = (
            path.exists()
            and path.stat().st_size > 0
        )

        with path.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(row.keys()),
            )

            if not file_exists:
                writer.writeheader()

            writer.writerow(row)

    @staticmethod
    def _update_metadata(
        model_path: Path,
        evaluation_type: str,
        data: dict,
    ) -> None:

        metadata_path = model_path / "metadata.json"

        with metadata_path.open(
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        evaluation = metadata.setdefault(
            "evaluation",
            {},
        )

        evaluation[evaluation_type] = data

        temporary_path = metadata_path.with_suffix(
            ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(metadata, file, indent=4)

        temporary_path.replace(metadata_path)