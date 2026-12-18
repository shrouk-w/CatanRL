from ray.rllib.algorithms.dqn import DQNConfig
from ray.rllib.models import ModelCatalog
from ray.tune.registry import register_env

from ..environment.rllib_environment import (
    create_rllib_environment,
)

from .compatible_dqn import CompatibleDQN
from .dqn_torch_model import CatanDQNTorchModel


def policy_mapping_fn(agent_id, episode, **kwargs):
    return "shared_policy"


def create_dqn_config(
    workers: int = 16,
    train_batch_size: int = 256,
    steps_per_iteration: int = 4096,
    replay_buffer_capacity: int = 50000,
    learning_starts: int = 10000,
    history_directory: str | None = None,
    seed: int = 42,
    gpu_count: int = 1,
) -> DQNConfig:

    register_env(
        "catan",
        create_rllib_environment,
    )

    ModelCatalog.register_custom_model(
        "catan_dqn_model",
        CatanDQNTorchModel,
    )

    config = (
        DQNConfig(algo_class=CompatibleDQN)
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment(
            env="catan",
            env_config={
                "max_actions": 10000,
                "history_directory": history_directory,
            },
        )
        .framework("torch")
        .env_runners(
            num_env_runners=workers,
            num_envs_per_env_runner=1,
            num_cpus_per_env_runner=1,
            num_gpus_per_env_runner=0,
            rollout_fragment_length=256,
            exploration_config={
                "type": "EpsilonGreedy",
                "initial_epsilon": 1.0,
                "final_epsilon": 0.05,
                "epsilon_timesteps": 1000000,
            },
        )
        .resources(
            num_gpus=gpu_count,
        )
        .training(
            gamma=0.99,
            lr=3e-4,
            train_batch_size=train_batch_size,
            num_steps_sampled_before_learning_starts=(
                learning_starts
            ),
            target_network_update_freq=4096,
            training_intensity=1.0,
            replay_buffer_config={
                "type": "MultiAgentPrioritizedReplayBuffer",
                "capacity": replay_buffer_capacity,
                "prioritized_replay_alpha": 0.6,
                "prioritized_replay_beta": 0.4,
            },
            store_buffer_in_checkpoints=True,
            hiddens=[],
            dueling=False,
            double_q=False,
            num_atoms=1,
            noisy=False,
            n_step=1,
            model={
                "custom_model": "catan_dqn_model",
                "custom_model_config": {
                    "hidden_size": 256,
                },
            },
        )
        .multi_agent(
            policies={"shared_policy"},
            policy_mapping_fn=policy_mapping_fn,
            policies_to_train=["shared_policy"],
            count_steps_by="env_steps",
        )
        .reporting(
            min_sample_timesteps_per_iteration=steps_per_iteration,
            min_time_s_per_iteration=0,
        )
        .debugging(
            seed=seed,
        )
    )

    return config