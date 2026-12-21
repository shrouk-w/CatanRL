import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from catan_rl.training.alphazero.checkpoint import read_checkpoint, save_checkpoint
from catan_rl.training.alphazero.parallel_self_play import initialize_worker
from catan_rl.training.alphazero.replay_buffer import ReplayBuffer
from catan_rl.training.alphazero.self_play import SelfPlayResult, TrainingSample
from catan_rl.training.alphazero.trainer import AlphaZeroTrainer
from catan_rl.training.networks.mlp_policy_value_network import MLPPolicyValueNetwork
from catan_rl.training.simulation.game_result import GameResult
from catan_rl.training.training_logger import TrainingLogger


@pytest.fixture
def script():
    path = Path(__file__).resolve().parents[1] / "scripts/train_alphazero.py"
    spec = importlib.util.spec_from_file_location("train_alphazero", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample(marker, winner):
    return TrainingSample(
        np.full(1143, marker, dtype=np.float32),
        np.ones(221, dtype=np.bool_),
        np.full(221, 1 / 221, dtype=np.float32),
        0,
        winner,
    )


def episode(winner, truncated, *samples):
    return SelfPlayResult(
        list(samples),
        GameResult(winner, (2, 2, 2, 2), 3, 10, 0.1, truncated),
        (),
    )


def counters(iteration=0, games=0):
    return dict(
        iteration=iteration, games=games, environment_steps=10 * games,
        gradient_updates=1 if games else 0, total_time=1.0,
    )


def test_truncated_episodes_are_counted_but_excluded_from_training(script):
    args = script.parse_args(["--games-per-iteration", "2", "--batch-size", "1",
                              "--learning-starts", "1", "--updates-per-iteration", "1"])
    assert args.max_actions == 2000
    assert (args.checkpoint_interval, args.evaluation_interval) == (5, 50)
    progress = counters(games=16)
    replay = ReplayBuffer()
    truncated = episode(None, True, sample(0, None))
    completed = episode(0, False, sample(1, 0), sample(2, None))
    seen = []
    learner = SimpleNamespace(network=None)
    learner.train_batch = lambda batch: {
        "policy_loss": 0, "value_loss": 0, "total_loss": 0,
        "gradient_norm": 0, "value_samples": 1,
    } if batch == [completed.samples[0]] else pytest.fail("Unexpected batch")

    def generate(_, seeds):
        seen.extend(seeds)
        return [truncated, completed]

    parallel = SimpleNamespace(generate=generate)
    metrics = script.run_iteration(args, 1, parallel, learner, replay, progress)
    assert seen == [43000016, 43000017]
    assert [metrics[name] for name in (
        "completed_games", "truncated_games", "generated_samples",
        "accepted_samples", "discarded_samples", "updates_this_iteration",
    )] == [1, 1, 3, 1, 2, 1]
    assert len(replay) == 1
    assert replay.samples[0] is completed.samples[0]

    parallel.generate = lambda *_: [truncated, truncated]
    learner.train_batch = lambda _: pytest.fail("Update with no new labeled samples")
    metrics = script.run_iteration(args, 2, parallel, learner, replay, progress)
    assert metrics["updates_this_iteration"] == 0
    assert len(replay) == 1

    args.learning_starts = 3
    parallel.generate = lambda *_: [truncated, completed]
    metrics = script.run_iteration(args, 3, parallel, learner, replay, progress)
    assert metrics["accepted_samples"] == 1
    assert metrics["updates_this_iteration"] == 0
    assert len(replay) == 2


def test_migration_preserves_optimizer_progress_and_ring_order(tmp_path, monkeypatch, script):
    monkeypatch.chdir(tmp_path)
    cli = ["--device", "cpu", "--buffer-capacity", "4", "--batch-size", "1",
           "--learning-starts", "1"]
    old_config = script.build_config(script.parse_args(cli))
    del old_config["training"]["completed_games_only"]
    del old_config["training"]["checkpoint_interval"]
    old_config["training"]["max_actions"] = 10000
    original = script.ExperimentState(Path("results/original"))
    original.save_config(old_config)
    original.save_state(50, 7, 0.42)

    trainer = AlphaZeroTrainer(MLPPolicyValueNetwork(1143, 221, hidden_size=16))
    trainer.train_batch([sample(0, 2)])
    replay = ReplayBuffer(capacity=4, seed=72)
    replay.extend([sample(i, None if i == 3 else 2) for i in range(6)])
    path = Path("checkpoints/original/iteration_000050")
    save_checkpoint(path, trainer, replay, counters(50, 800))
    original_model = Path("history/original/iteration_000050")
    original_model.mkdir(parents=True)
    (original_model / "metadata.json").write_text("{}")
    (original_model / "weights.pt").write_bytes(b"historical model")

    migrate = cli + ["--run-name", "new", "--migrate-from", str(path)]
    with pytest.raises(ValueError, match="source settings"):
        script.main(migrate + ["--workers", "2"])
    assert not Path("results/new").exists()
    script.main(migrate)

    before, after = [read_checkpoint(p) for p in (path, Path("checkpoints/new") / path.name)]
    assert after["progress"] == before["progress"]
    assert torch.equal(after["torch_rng"], before["torch_rng"])
    assert after["optimizer"]["param_groups"] == before["optimizer"]["param_groups"]
    for index, state in before["optimizer"]["state"].items():
        for key, tensor in state.items():
            assert torch.equal(tensor, after["optimizer"]["state"][index][key])
    for key, weight in before["network"].items():
        assert torch.equal(weight, after["network"][key])

    migrated = after["replay_buffer"]
    assert migrated["data"]["observations"][:, 0].tolist() == [2, 4, 5]
    assert migrated["data"]["winner_indices"].tolist() == [2, 2, 2]
    assert migrated["next_index"] == 3
    assert migrated["rng_state"] == before["replay_buffer"]["rng_state"]
    assert after["run_state"]["best_baseline_score"] == 0.42
    assert after["run_state"]["evaluations_without_improvement"] == 0
    assert original.load_state()["evaluations_without_improvement"] == 7
    assert (Path("history/new") / path.name / "weights.pt").read_bytes() == b"historical model"
    provenance = json.loads(Path("results/new/migration.json").read_text())
    assert provenance["discarded_samples"] == 1
    assert provenance["source_checkpoint"] == str(path)
    assert provenance["configuration_changes"]["training.checkpoint_interval"] == {
        "from": 50, "to": 5,
    }
    with pytest.raises(ValueError, match="new run name"):
        script.main(migrate)


def test_checkpoint_and_evaluation_cadence_and_resume(tmp_path, monkeypatch, script):
    monkeypatch.chdir(tmp_path)
    evaluated = []
    resumed = []

    class Evaluator:
        SCENARIO_WEIGHTS = {"random": 1}
        best_baseline_score = None
        last_metrics = {}
        elite_pool = SimpleNamespace(initialized=False, models=[])

        def __init__(self, **kwargs):
            pass

        def evaluate(self, iteration, model_path):
            evaluated.append(iteration)
            self.best_baseline_score = 0.2
            return False

    class Pool:
        def __init__(self, **kwargs):
            pass

        def close(self):
            pass

    def run_iteration(args, iteration, parallel, trainer, replay_buffer, progress):
        resumed.append(iteration)
        progress["iteration"] = iteration
        progress["games"] += 16
        return {"games": progress["games"]}

    monkeypatch.setattr(script, "TrainingEvaluator", Evaluator)
    monkeypatch.setattr(script, "ParallelSelfPlay", Pool)
    monkeypatch.setattr(script, "run_iteration", run_iteration)
    cli = ["--run-name", "test", "--device", "cpu",
           "--checkpoint-interval", "2", "--evaluation-interval", "3"]
    script.main(cli + ["--iterations", "4"])

    checkpoints = Path("checkpoints/test")
    history = Path("history/test")
    results = Path("results/test")
    assert sorted(p.name for p in checkpoints.iterdir()) == [
        "iteration_000002", "iteration_000004",
    ]
    assert [p.name for p in history.iterdir()] == ["iteration_000003"]
    assert evaluated == [3]
    assert read_checkpoint(checkpoints / "iteration_000004")["run_state"][
        "evaluations_without_improvement"
    ] == 1

    incomplete = checkpoints / "iteration_000006"
    incomplete.mkdir()
    (incomplete / "training.pt").touch()
    (checkpoints / "iteration_000099").mkdir()
    (history / "iteration_000006").mkdir()
    (results / "baseline_evaluation.csv").write_text("iteration,score\n3,0.2\n6,0.8\n")
    (results / "training_state.json").write_text('{"iteration": 99}')
    logger = TrainingLogger(results)
    logger.log(5, {"games": 1000})
    logger.log_evaluation(6, {"duration_seconds": 1000})
    logger.close()

    with pytest.raises(ValueError, match="configuration has changed"):
        script.main(cli + ["--resume", "--max-actions", "1000", "--iterations", "2"])

    script.main(cli + ["--resume", "--iterations", "2"])
    assert resumed == [1, 2, 3, 4, 5, 6]
    assert evaluated == [3, 6]
    assert (results / "baseline_evaluation.csv").read_text() == "iteration,score\n3,0.2\n"
    assert (history / "iteration_000006/weights.pt").is_file()
    assert list(history.glob(".uncommitted-*/iteration_000006"))
    assert list(checkpoints.glob(".uncommitted-*/iteration_000006"))
    state = read_checkpoint(checkpoints / "iteration_000006")
    assert state["progress"]["games"] == 96
    assert state["run_state"]["evaluations_without_improvement"] == 2

    with (results / "training_metrics.csv").open(newline="") as file:
        assert [int(r["iteration"]) for r in csv.DictReader(file)] == list(range(1, 7))
    events = EventAccumulator(str(results / "tensorboard")).Reload()
    assert [event.step for event in events.Scalars("games")] == list(range(1, 7))
    assert [event.step for event in events.Scalars("evaluation/duration_seconds")] == [3, 6]


def test_worker_enables_native_fault_reporting(monkeypatch):
    from catan_rl.training.alphazero import parallel_self_play

    calls = []
    monkeypatch.setattr(parallel_self_play.faulthandler, "enable", lambda: calls.append("fault"))
    monkeypatch.setattr(torch, "set_num_threads", lambda _: calls.append("threads"))
    initialize_worker()
    assert calls == ["fault", "threads"]
