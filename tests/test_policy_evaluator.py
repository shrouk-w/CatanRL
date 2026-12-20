import math

import pytest
import torch

from catan_rl.training.alphazero.mcts import MCTS

from catan_rl.training.alphazero.policy_value_evaluator import (
    PolicyValueEvaluator,
)

from catan_rl.training.networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)

from catan_rl.training.encoding.action_encoder import (
    ActionEncoder,
)


@pytest.fixture
def model():

    network = MLPPolicyValueNetwork(
        observation_size=1143,
        action_count=221,
    )

    with torch.no_grad():

        for parameter in network.parameters():
            parameter.zero_()

    return network


def test_legal_action_probabilities(game, model):

    evaluator = PolicyValueEvaluator(model)

    priors, values = evaluator(game)

    legal_actions = game.get_legal_actions()

    assert set(priors) == set(legal_actions)

    assert sum(priors.values()) == pytest.approx(1.0)

    assert all(
        probability >= 0
        for probability in priors.values()
    )

    assert values == pytest.approx(
        (0.25, 0.25, 0.25, 0.25)
    )


def test_illegal_action_ignored(game, model):

    encoder = ActionEncoder()

    legal_actions = game.get_legal_actions()

    illegal_action = next(
        action
        for action in encoder.actions
        if action not in legal_actions
    )

    illegal_index = encoder.encode(illegal_action)

    with torch.no_grad():

        model.policy_head.bias[illegal_index] = 100.0

    evaluator = PolicyValueEvaluator(model)

    priors, _ = evaluator(game)

    assert illegal_action not in priors

    for prior in priors.values():

        assert prior == pytest.approx(
            1.0 / len(legal_actions)
        )


def test_absolute_player_values(game, model):

    for _ in range(4):

        game.apply_action(
            game.get_legal_actions()[0]
        )

    assert game.state.current_player_id == 2

    with torch.no_grad():

        model.value_head.bias.copy_(
            torch.tensor([
                math.log(0.5),
                math.log(0.2),
                math.log(0.1),
                math.log(0.2),
            ])
        )

    evaluator = PolicyValueEvaluator(model)

    _, values = evaluator(game)

    assert values == pytest.approx(
        (0.1, 0.2, 0.5, 0.2)
    )


def test_mcts_with_neural_network(game, model):

    evaluator = PolicyValueEvaluator(model)

    mcts = MCTS(
        evaluator=evaluator,
        num_simulations=32,
        seed=42,
    )

    root = mcts.search(game.state)

    assert root.visit_count == 32

    assert sum(
        child.visit_count
        for child in root.children.values()
    ) == 32

    assert set(root.children) == set(
        game.get_legal_actions()
    )

    assert math.isfinite(
        root.mean_value(game.state.current_player_id)
    )