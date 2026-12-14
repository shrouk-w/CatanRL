import torch

from ray.rllib.core import Columns

from catan_rl.training.environment.catan_environment import (
    CatanEnvironment,
)
from catan_rl.training.ppo.ppo_rl_module import (
    PPORLModule,
)


def create_module():
    env = CatanEnvironment()

    return PPORLModule(
        observation_space=env.observation_space("player_0"),
        action_space=env.action_space("player_0"),
        model_config={"hidden_size": 256},
    )


def create_batch():
    observations = torch.randn(4, 1143)

    masks = torch.ones(4, 221, dtype=torch.int8)

    masks[:, 0] = 0

    return {
        Columns.OBS: {
            "observation": observations,
            "action_mask": masks,
        }
    }


def test_forward_inference():
    module = create_module()
    batch = create_batch()

    result = module.forward_inference(batch)

    logits = result[Columns.ACTION_DIST_INPUTS]

    assert logits.shape == (4, 221)


def test_forward_exploration():
    module = create_module()
    batch = create_batch()

    result = module.forward_exploration(batch)

    logits = result[Columns.ACTION_DIST_INPUTS]

    assert logits.shape == (4, 221)


def test_forward_train():
    module = create_module()
    batch = create_batch()

    result = module.forward_train(batch)

    logits = result[Columns.ACTION_DIST_INPUTS]

    assert logits.shape == (4, 221)
    assert logits.requires_grad


def test_compute_values():
    module = create_module()
    batch = create_batch()

    values = module.compute_values(batch)

    assert values.shape == (4,)
    assert torch.isfinite(values).all()


def test_action_masking():
    module = create_module()
    batch = create_batch()

    result = module.forward_inference(batch)

    logits = result[Columns.ACTION_DIST_INPUTS]

    probabilities = torch.softmax(logits, dim=-1)

    assert torch.all(probabilities[:, 0] == 0)