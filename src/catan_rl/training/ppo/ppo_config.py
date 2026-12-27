from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.tune.registry import register_env

from ..environment.rllib_environment import (
    create_rllib_environment,
)
from .ppo_rl_module import PPORLModule


def policy_mapping_fn(agent_id, episode, **kwargs):
    return "shared_policy"


def create_ppo_config(
    workers: int = 4,
    train_batch_size: int = 4096,
    minibatch_size: int = 256,
    num_epochs: int = 10,
    history_directory: str | None = None,
    architecture: str = "mlp",
) -> PPOConfig:


    if architecture == "mlp":

        model_config = {
            "architecture": "mlp",
            "hidden_size": 256,
        }

    elif architecture == "gnn":

        model_config = {
            "architecture": "gnn",
            "hidden_size": 128,
            "num_layers": 3,
            "context_size": 256,
        }

    elif architecture == "transformer":

        model_config = {
            "architecture": "transformer",
            "hidden_size": 96,
            "num_layers": 2,
            "num_heads": 4,
            "feedforward_size": 192,
            "context_size": 256,
        }

    else:

        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    register_env(
        "catan",
        create_rllib_environment,
    )

    config = (
        PPOConfig()
        .environment(
            env="catan",
            env_config={
                "max_actions": 10000,
                "history_directory": history_directory,
                "architecture": architecture,
            },
        )
        .framework("torch")
        .env_runners(
            num_env_runners=workers,
            num_envs_per_env_runner=1,
            num_cpus_per_env_runner=1,
            num_gpus_per_env_runner=0,
        )
        .learners(
            num_learners=0,
            num_gpus_per_learner=1,
        )
        .training(
            gamma=0.99,
            lr=3e-4,
            lambda_=0.95,
            clip_param=0.2,
            entropy_coeff=0.01,
            vf_loss_coeff=1.0,
            train_batch_size_per_learner=train_batch_size,
            minibatch_size=minibatch_size,
            num_epochs=num_epochs,
        )
        .multi_agent(
            policies={"shared_policy"},
            policy_mapping_fn=policy_mapping_fn,
            policies_to_train=["shared_policy"],
            count_steps_by="env_steps",
        )
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=PPORLModule,
                model_config=model_config,
            ),
        )
        .debugging(
            seed=42,
        )
    )

    return config