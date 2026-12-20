from random import Random

import pytest

from catan_rl.game_core.actions.action import Action
from catan_rl.game_core.enums import ActionType
from catan_rl.game_core.ids import PlayerId

from catan_rl.training.alphazero.mcts_node import (
    MCTSNode,
)


def test_initial_node():

    node = MCTSNode(prior=0.4)

    assert node.prior == 0.4
    assert node.visit_count == 0
    assert not node.expanded

    assert node.mean_value(PlayerId(0)) == 0.0


def test_node_update():

    node = MCTSNode()

    node.update((0.4, 0.3, 0.2, 0.1))
    node.update((0.6, 0.2, 0.1, 0.1))

    assert node.visit_count == 2

    assert node.mean_value(
        PlayerId(0)
    ) == pytest.approx(0.5)

    assert node.mean_value(
        PlayerId(1)
    ) == pytest.approx(0.25)

    assert node.mean_value(
        PlayerId(2)
    ) == pytest.approx(0.15)

    assert node.mean_value(
        PlayerId(3)
    ) == pytest.approx(0.1)


def test_puct_calculation():

    node = MCTSNode(prior=0.4)

    node.update((0.6, 0.2, 0.1, 0.1))

    score = node.puct_score(
        player_id=PlayerId(0),
        parent_visits=25,
        c_puct=1.5,
    )

    assert score == pytest.approx(2.1)


def test_puct_respects_player_perspective():

    node = MCTSNode(prior=0.4)

    node.update((0.6, 0.2, 0.1, 0.1))

    first_score = node.puct_score(
        PlayerId(0), 25, 1.5
    )

    second_score = node.puct_score(
        PlayerId(1), 25, 1.5
    )

    assert first_score > second_score


def test_expand_node():

    node = MCTSNode()

    first = Action(ActionType.ROLL_DICE)
    second = Action(ActionType.END_TURN)

    node.expand({
        first: 0.7,
        second: 0.3,
    })

    assert node.expanded
    assert len(node.children) == 2

    assert node.children[first].prior == 0.7
    assert node.children[second].prior == 0.3

    assert node.children[first].visit_count == 0
    assert node.children[second].visit_count == 0


def test_cannot_expand_twice():

    node = MCTSNode()

    node.expand({7: 1.0})

    with pytest.raises(ValueError):
        node.expand({8: 1.0})


def test_select_child_by_prior():

    node = MCTSNode()

    first = Action(ActionType.ROLL_DICE)
    second = Action(ActionType.END_TURN)

    node.expand({
        first: 0.2,
        second: 0.8,
    })

    action, child = node.select_child(
        player_id=PlayerId(0),
        c_puct=1.5,
    )

    assert action == second
    assert child is node.children[second]


def test_select_child_by_player_perspective():

    node = MCTSNode()

    first = Action(ActionType.ROLL_DICE)
    second = Action(ActionType.END_TURN)

    node.expand({
        first: 0.5,
        second: 0.5,
    })

    node.children[first].update(
        (0.8, 0.1, 0.05, 0.05)
    )

    node.children[second].update(
        (0.1, 0.8, 0.05, 0.05)
    )

    node.visit_count = 2

    first_action, _ = node.select_child(
        player_id=PlayerId(0),
        c_puct=1.5,
    )

    second_action, _ = node.select_child(
        player_id=PlayerId(1),
        c_puct=1.5,
    )

    assert first_action == first
    assert second_action == second


def test_sample_chance_child():

    node = MCTSNode()

    node.expand({
        2: 0.25,
        7: 0.75,
    })

    rng = Random(42)

    counts = {
        2: 0,
        7: 0,
    }

    for _ in range(10000):

        outcome, child = node.sample_chance_child(rng)

        assert child is node.children[outcome]

        counts[outcome] += 1

    assert counts[2] / 10000 == pytest.approx(
        0.25,
        abs=0.02,
    )

    assert counts[7] / 10000 == pytest.approx(
        0.75,
        abs=0.02,
    )