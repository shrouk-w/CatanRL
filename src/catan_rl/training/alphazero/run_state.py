import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import is_zipfile

import torch

from ..experiment_state import ExperimentState
from ..training_logger import truncate_metrics_after
from .checkpoint import read_checkpoint, write_checkpoint


def iteration_number(path: Path) -> int | None:
    prefix, _, suffix = path.name.partition("_")
    if prefix == "iteration" and suffix.isdecimal():
        return int(suffix)
    return None


def latest_checkpoint(directory: Path) -> Path:
    candidates = [
        (number, path) for path in directory.glob("iteration_*")
        if (number := iteration_number(path)) is not None
    ]
    for _, path in sorted(candidates, reverse=True):
        # torch.save writes a ZIP archive. An interrupted or empty file has
        # no end-of-directory record.
        if is_zipfile(path / "training.pt"):
            return path
    raise ValueError(f"No complete checkpoint in {directory}")


def quarantine_uncommitted(directory: Path, iteration: int) -> None:
    uncommitted = [
        path for path in directory.glob("iteration_*")
        if path.is_dir() and (number := iteration_number(path)) is not None
        and number > iteration
    ]
    if uncommitted:
        recovery = Path(mkdtemp(prefix=".uncommitted-", dir=directory))
        for path in uncommitted:
            path.rename(recovery / path.name)


def restore_evaluation_files(
    history: Path, results: Path, iteration: int, elite_models: list[str]
) -> None:
    quarantine_uncommitted(history, iteration)

    for name in ("baseline_evaluation.csv", "historical_evaluation.csv"):
        truncate_metrics_after(results / name, iteration)

    pool_path = history / "elite_pool.json"
    if elite_models:
        ExperimentState._write_json(pool_path, {"models": elite_models})
    else:
        pool_path.unlink(missing_ok=True)


def filter_completed_replay(replay: dict) -> int:
    data = replay["data"]
    if data is None:
        return 0

    winners = data["winner_indices"]
    keep = winners >= 0
    discarded = int((~keep).sum())
    if not discarded:
        return 0

    # A full ring starts at next_index. Compact in chronological order so
    # the oldest surviving sample is still the next one to be evicted.
    order = torch.arange(len(winners))
    if len(winners) == replay["capacity"]:
        order = order.roll(-replay["next_index"])
    retained = order[keep[order]]
    replay["data"] = {
        name: values.index_select(0, retained) for name, values in data.items()
    } if len(retained) else None
    replay["next_index"] = len(retained) % replay["capacity"]
    return discarded


def migrate_experiment(
    source: Path,
    checkpoints: Path,
    history: Path,
    results: Path,
    config: dict,
) -> dict:
    destinations = (checkpoints, history, results)
    if any(path.exists() for path in destinations):
        raise ValueError("Migration requires a new run name")

    source = source.resolve()
    source_run = source.parent.name
    if source.parent.parent != checkpoints.parent:
        raise ValueError("Source must be a checkpoint in this project's checkpoints directory")

    source_results = results.parent / source_run
    source_history = history.parent / source_run
    with (source_results / "config.json").open(encoding="utf-8") as file:
        source_config = json.load(file)

    expected = source_config
    previous_defaults = {
        "checkpoint_interval": source_config["evaluation"]["interval"],
        "completed_games_only": False,
    }
    changes = {}
    for section, key in (
        ("training", "max_actions"),
        ("training", "checkpoint_interval"),
        ("training", "completed_games_only"),
        ("evaluation", "interval"),
    ):
        old = expected[section].get(key, previous_defaults.get(key))
        new = config[section][key]
        if old != new:
            changes[f"{section}.{key}"] = {"from": old, "to": new}
        expected[section][key] = new

    if expected != config:
        raise ValueError("Migration requires the source settings apart from the recorded changes")

    checkpoint = read_checkpoint(source)
    progress = checkpoint["progress"]
    iteration = progress["iteration"]
    if iteration_number(source) != iteration:
        raise ValueError("Source checkpoint iteration does not match its directory")

    run_state = checkpoint.get("run_state")
    if run_state is None:
        with (source_results / "training_state.json").open(encoding="utf-8") as file:
            run_state = json.load(file)
        if run_state["iteration"] != iteration:
            raise ValueError("Source checkpoint has no matching evaluation state")
        pool_path = source_history / "elite_pool.json"
        if pool_path.is_file():
            with pool_path.open(encoding="utf-8") as file:
                run_state["elite_models"] = json.load(file)["models"]

    elite_models = run_state.get("elite_models", [])
    checkpoint["run_state"] = {
        "best_baseline_score": run_state["best_baseline_score"],
        "evaluations_without_improvement": 0,
        "elite_models": elite_models,
    }
    discarded = filter_completed_replay(checkpoint["replay_buffer"])
    data = checkpoint["replay_buffer"]["data"]
    migration = {
        "source_run": source_run,
        "source_checkpoint": str(source.relative_to(checkpoints.parent.parent)),
        "iteration": iteration,
        "configuration_changes": changes,
        "accepted_samples": 0 if data is None else len(data["winner_indices"]),
        "discarded_samples": discarded,
    }

    for path in destinations:
        path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".alphazero-migration-", dir=checkpoints.parent) as tmp:
        staging = Path(tmp)
        staged_checkpoints = staging / "checkpoints"
        staged_history = staging / "history"
        staged_results = staging / "results"
        staged_history.mkdir()
        write_checkpoint(staged_checkpoints / source.name, checkpoint)
        for path in source_history.glob("iteration_*"):
            number = iteration_number(path)
            if (number is not None and number <= iteration
                    and (path / "metadata.json").is_file()
                    and (path / "weights.pt").is_file()):
                copytree(path, staged_history / path.name)

        if elite_models:
            if any(not (staged_history / name / "weights.pt").is_file()
                   for name in elite_models):
                raise ValueError("Source elite pool references a missing historical model")
            ExperimentState._write_json(
                staged_history / "elite_pool.json", {"models": elite_models}
            )

        experiment = ExperimentState(staged_results)
        experiment.save_config(config)
        experiment.save_state(iteration, 0, run_state["best_baseline_score"])
        ExperimentState._write_json(staged_results / "migration.json", migration)

        published = []
        try:
            for origin, target in zip(
                (staged_checkpoints, staged_history, staged_results), destinations
            ):
                if target.exists():
                    raise ValueError(f"Migration destination exists: {target}")
                origin.rename(target)
                published.append((origin, target))
        except BaseException:
            for origin, target in reversed(published):
                target.rename(origin)
            raise

    return migration
