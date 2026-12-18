import ray
import torch

from catan_rl.training.dqn.dqn_config import (
    create_dqn_config,
)
from catan_rl.training.environment.mixed_opponent_environment import (
    MixedOpponentEnvironment,
)

import pytest

def verify_action_masking(policy):

    env = MixedOpponentEnvironment({})

    observations, _ = env.reset(seed=42)

    observation = next(iter(observations.values()))

    env.close()

    legal_actions = observation["action_mask"].nonzero()[0]

    for explore in (False, True):

        for _ in range(100):

            action, _, _ = policy.compute_single_action(
                observation,
                explore=explore,
            )

            assert action in legal_actions, (
                f"Illegal action: {action}"
            )

    print("Action masking passed")

    # Pozostawiamy tylko jedną legalną akcję.

    forced_action = int(legal_actions[0])

    observation["action_mask"].fill(0)
    observation["action_mask"][forced_action] = 1

    for explore in (False, True):

        for _ in range(100):

            action, _, _ = policy.compute_single_action(
                observation,
                explore=explore,
            )

            assert action == forced_action

    print("Single legal action passed")


def verify_q_values(policy):

    env = MixedOpponentEnvironment({})

    observations, _ = env.reset(seed=42)

    observation = next(iter(observations.values()))

    env.close()

    batch = {
        name: torch.as_tensor(value).unsqueeze(0)
        for name, value in observation.items()
    }

    legal_actions = batch["action_mask"].bool()

    models = {
        "Online network": policy.model,
        "Target network": policy.target_model,
    }

    for name, model in models.items():

        with torch.no_grad():

            output, _ = model.forward(
                {"obs": batch},
                [],
                None,
            )

            q_values = model.get_q_value_distributions(
                output
            )[0]

        assert q_values.shape == (1, 221)
        assert torch.isfinite(q_values).all()

        assert (
            q_values[~legal_actions] < -1e20
        ).all()

        assert (
            q_values[legal_actions] > -1e20
        ).all()

        print(f"{name} Q-value masking passed")


@pytest.mark.integration
def test_dqn_training():

    ray.init()

    algorithm = None

    try:

        config = create_dqn_config(
            workers=0,
            train_batch_size=32,
            steps_per_iteration=256,
            replay_buffer_capacity=2000,
            learning_starts=0,
            gpu_count=0,
        )

        algorithm = config.build_algo()

        policy = algorithm.get_policy("shared_policy")

        verify_action_masking(policy)
        verify_q_values(policy)

        before = {
            name: parameter.detach().clone()
            for name, parameter in
            policy.model.network.named_parameters()
        }

        for iteration in range(1, 4):

            result = algorithm.train()

            learner = result["info"]["learner"][
                "shared_policy"
            ]

            print(f"\nIteration: {iteration}")
            print(learner["learner_stats"])

        print("\nPARAMETER VERIFICATION")

        changed = False

        for name, parameter in (
            policy.model.network.named_parameters()
        ):

            parameter_changed = not torch.equal(
                before[name],
                parameter,
            )

            finite = torch.isfinite(parameter).all().item()

            print(
                f"{name}: "
                f"changed={parameter_changed}, "
                f"finite={finite}"
            )

            assert finite

            changed = changed or parameter_changed

        assert changed, "Network parameters did not change"

        verify_action_masking(policy)
        verify_q_values(policy)

        print("\nALL DQN VERIFICATIONS PASSED")

    finally:

        if algorithm is not None:
            algorithm.stop()

        ray.shutdown()