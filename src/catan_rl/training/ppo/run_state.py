from pathlib import Path
from tempfile import mkdtemp

from ..experiment_state import ExperimentState
from ..training_logger import truncate_metrics_after


def quarantine_uncommitted(
    directory: Path,
    iteration: int,
) -> None:

    uncommitted = []

    for path in directory.glob("iteration_*"):

        suffix = path.name.removeprefix("iteration_")

        if (
            path.is_dir()
            and suffix.isdecimal()
            and int(suffix) > iteration
        ):

            uncommitted.append(path)

    if not uncommitted:
        return

    recovery = Path(
        mkdtemp(
            prefix=".uncommitted-",
            dir=directory,
        )
    )

    for path in uncommitted:

        path.rename(recovery / path.name)


def recover_run(
    checkpoint_directory: Path,
    history_directory: Path,
    results_directory: Path,
    state: dict,
) -> None:

    iteration = state["iteration"]

    pool_path = history_directory / "elite_pool.json"

    elite_models = state.get("elite_models")

    if elite_models is None and pool_path.exists():

        raise ValueError(
            "Legacy checkpoint has no saved elite pool"
        )

    quarantine_uncommitted(
        checkpoint_directory,
        iteration,
    )

    quarantine_uncommitted(
        history_directory,
        iteration,
    )

    for filename in (
        "training_metrics.csv",
        "baseline_evaluation.csv",
        "historical_evaluation.csv",
    ):

        truncate_metrics_after(
            results_directory / filename,
            iteration,
        )

    if elite_models:

        ExperimentState._write_json(
            pool_path,
            {"models": elite_models},
        )

    else:

        pool_path.unlink(missing_ok=True)