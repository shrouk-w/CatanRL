import json
from pathlib import Path


class ExperimentState:

    def __init__(
        self,
        directory: Path,
    ) -> None:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.config_path = directory / "config.json"
        self.state_path = directory / "training_state.json"

    def save_config(
        self,
        config: dict,
    ) -> None:

        if self.config_path.exists():

            existing_config = self._read_json(
                self.config_path
            )

            if existing_config != config:

                raise ValueError(
                    "Experiment configuration has changed"
                )

            return

        self._write_json(
            self.config_path,
            config,
        )

    def save_state(
        self,
        iteration: int,
        evaluations_without_improvement: int,
        best_baseline_score: float | None,
        elite_models: list[str] | None = None,
    ) -> None:

        state = {
            "iteration": iteration,

            "evaluations_without_improvement": (
                evaluations_without_improvement
            ),

            "best_baseline_score": best_baseline_score,
        }

        if elite_models is not None:

            state["elite_models"] = elite_models

        self._write_json(
            self.state_path,
            state,
        )

    def load_state(self) -> dict:

        return self._read_json(
            self.state_path
        )

    @staticmethod
    def _read_json(path: Path) -> dict:

        with path.open(
            encoding="utf-8"
        ) as file:

            return json.load(file)

    @staticmethod
    def _write_json(
        path: Path,
        data: dict,
    ) -> None:

        temporary_path = path.with_suffix(
            ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
            )

        temporary_path.replace(path)