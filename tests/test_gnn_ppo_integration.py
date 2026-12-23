import numpy as np
import torch

from ray.rllib.core import Columns

from catan_rl.training.environment.catan_environment import (
    CatanEnvironment,
)
from catan_rl.training.environment.mixed_opponent_environment import (
    MixedOpponentEnvironment,
)
from catan_rl.training.networks.gnn_actor_critic import (
    GNNActorCritic,
)
from catan_rl.training.ppo.ppo_rl_module import (
    PPORLModule,
)


def test_graph_environment():

    env = CatanEnvironment(
        architecture="gnn",
    )

    env.reset(seed=42)

    agent = env.agent_selection
    observation = env.observe(agent)

    assert observation["observation"].shape == (1592,)
    assert observation["action_mask"].shape == (221,)

    assert env.observation_space(agent).contains(
        observation
    )

    env.close()


def test_architectures_have_same_action_mask():

    mlp_env = CatanEnvironment()
    gnn_env = CatanEnvironment(architecture="gnn")

    mlp_env.reset(seed=42)
    gnn_env.reset(seed=42)

    mlp_observation = mlp_env.observe(
        mlp_env.agent_selection
    )

    gnn_observation = gnn_env.observe(
        gnn_env.agent_selection
    )

    assert np.array_equal(
        mlp_observation["action_mask"],
        gnn_observation["action_mask"],
    )

    mlp_env.close()
    gnn_env.close()


def test_graph_mixed_environment():

    env = MixedOpponentEnvironment({
        "architecture": "gnn",
    })

    observations, _ = env.reset(seed=42)

    agent, observation = next(
        iter(observations.items())
    )

    assert observation["observation"].shape == (1592,)

    assert env.observation_spaces[agent].contains(
        observation
    )

    env.close()


def test_gnn_ppo_module():

    env = CatanEnvironment(
        architecture="gnn",
    )

    env.reset(seed=42)

    agent = env.agent_selection
    observation = env.observe(agent)

    module = PPORLModule(
        observation_space=env.observation_space(agent),
        action_space=env.action_space(agent),
        model_config={
            "architecture": "gnn",
            "hidden_size": 128,
            "num_layers": 3,
            "context_size": 256,
        },
    )

    assert isinstance(
        module.network,
        GNNActorCritic,
    )

    batch = {
        Columns.OBS: {
            "observation": torch.tensor(
                observation["observation"]
            ).unsqueeze(0).repeat(4, 1),

            "action_mask": torch.tensor(
                observation["action_mask"]
            ).unsqueeze(0).repeat(4, 1),
        },
    }

    result = module.forward_train(batch)

    logits = result[Columns.ACTION_DIST_INPUTS]

    values = module.compute_values(batch)

    assert logits.shape == (4, 221)
    assert values.shape == (4,)

    assert logits.requires_grad
    assert torch.isfinite(values).all()

    probabilities = torch.softmax(
        logits,
        dim=-1,
    )

    illegal_actions = (
        batch[Columns.OBS]["action_mask"] == 0
    )

    assert torch.all(
        probabilities[illegal_actions] == 0
    )

    env.close()