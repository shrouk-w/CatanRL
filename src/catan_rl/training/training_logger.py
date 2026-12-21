import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from torch.utils.tensorboard import SummaryWriter


def truncate_metrics_after(path: Path, iteration: int) -> None:
    """Discard rows from work newer than the committed checkpoint."""
    if not path.is_file() or path.stat().st_size == 0:
        return

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader)
        index = header.index("iteration")
        rows = [
            row for row in reader
            if len(row) == len(header) and int(row[index]) <= iteration
        ]

    with NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False
    ) as file:
        temporary_path = Path(file.name)
        try:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
            file.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


class TrainingLogger:

    def __init__(
        self,
        directory: Path,
        *,
        resume_iteration: int | None = None,
    ) -> None:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.csv_path = (
            directory / "training_metrics.csv"
        )

        if resume_iteration is not None:
            truncate_metrics_after(self.csv_path, resume_iteration)

        self.writer = SummaryWriter(
            log_dir=str(directory / "tensorboard"),
            purge_step=resume_iteration + 1 if resume_iteration is not None else None,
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