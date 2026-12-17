import json
from pathlib import Path


class ElitePool:

    SIZE = 3

    def __init__(
        self,
        history_directory: Path,
    ) -> None:

        self.directory = history_directory.resolve()

        self.pool_path = (
            self.directory / "elite_pool.json"
        )

        self.models: list[Path] = []

        self.load()

    @property
    def initialized(self) -> bool:

        return len(self.models) == self.SIZE

    def initialize(self) -> None:

        if self.initialized:
            raise ValueError("Elite pool already initialized")

        candidates = []

        for path in self.directory.iterdir():

            metadata_path = path / "metadata.json"

            if not metadata_path.is_file():
                continue

            if not (path / "weights.pt").is_file():
                continue

            with metadata_path.open(
                encoding="utf-8"
            ) as file:

                metadata = json.load(file)

            score = (
                metadata
                .get("evaluation", {})
                .get("baseline", {})
                .get("weighted_win_rate")
            )

            if score is not None:

                candidates.append((path, score))

        if len(candidates) < self.SIZE:

            raise ValueError(
                "Not enough evaluated historical models"
            )

        candidates.sort(
            key=lambda candidate: (
                -candidate[1],
                candidate[0].name,
            ),
        )

        self.models = [
            path
            for path, _ in candidates[:self.SIZE]
        ]

        self.save()

    def replace(
        self,
        removed_model: Path,
        new_model: Path,
    ) -> None:

        removed_model = removed_model.resolve()
        new_model = new_model.resolve()

        if new_model in self.models:
            raise ValueError("Model already in elite pool")

        if new_model.parent != self.directory:
            raise ValueError("Model outside history directory")

        if not (new_model / "weights.pt").is_file():
            raise ValueError("Model weights not found")

        index = self.models.index(removed_model)

        self.models[index] = new_model

        self.save()

    def save(self) -> None:

        data = {
            "models": [
                path.name
                for path in self.models
            ],
        }

        temporary_path = self.pool_path.with_suffix(
            ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(data, file, indent=4)

        temporary_path.replace(self.pool_path)

    def load(self) -> None:

        if not self.pool_path.is_file():
            return

        with self.pool_path.open(
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        self.models = [
            self.directory / name
            for name in data["models"]
        ]

        if (
            len(self.models) != self.SIZE
            or len(set(self.models)) != self.SIZE
        ):
            raise ValueError("Invalid elite pool")

        for path in self.models:

            if not (path / "weights.pt").is_file():
                raise ValueError(
                    f"Missing elite model: {path}"
                )