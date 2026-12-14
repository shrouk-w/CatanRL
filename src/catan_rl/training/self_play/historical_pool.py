from pathlib import Path
from random import Random


class HistoricalPool:

    def __init__(
        self,
        directory: Path,
    ) -> None:

        self.directory = directory

        self.models: list[Path] = []

    def refresh(self) -> None:

        self.models = []

        if not self.directory.is_dir():
            return

        for path in sorted(self.directory.iterdir()):

            if not path.is_dir():
                continue

            if (
                (path / "metadata.json").is_file()
                and (path / "weights.pt").is_file()
            ):

                self.models.append(path)

    @property
    def available(self) -> bool:

        return bool(self.models)

    def sample(self, rng: Random) -> Path:

        if not self.models:
            raise ValueError("Historical pool is empty")

        return rng.choice(self.models)