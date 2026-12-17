import csv
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


class TrainingLogger:

    def __init__(
        self,
        directory: Path,
    ) -> None:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.csv_path = (
            directory / "training_metrics.csv"
        )

        self.writer = SummaryWriter(
            log_dir=str(directory / "tensorboard")
        )

    def log(
        self,
        iteration: int,
        metrics: dict[str, int | float],
    ) -> None:

        row = {
            "iteration": iteration,
            **metrics,
        }

        file_exists = (
            self.csv_path.exists()
            and self.csv_path.stat().st_size > 0
        )

        if file_exists:

            with self.csv_path.open(
                "r",
                newline="",
                encoding="utf-8",
            ) as file:

                reader = csv.reader(file)

                if next(reader) != list(row.keys()):
                    raise ValueError(
                        "CSV metrics do not match existing columns"
                    )

        with self.csv_path.open(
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

        for name, value in metrics.items():

            self.writer.add_scalar(
                name,
                value,
                iteration,
            )

        self.writer.flush()

    def log_evaluation(
        self,
        iteration: int,
        metrics: dict[str, int | float],
    ) -> None:

        for name, value in metrics.items():

            self.writer.add_scalar(
                f"evaluation/{name}",
                value,
                iteration,
            )

        self.writer.flush()

    def close(self) -> None:

        self.writer.close()