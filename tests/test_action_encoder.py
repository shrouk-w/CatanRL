import pytest

from catan_rl.training.encoding.action_encoder import ActionEncoder

from catan_rl.game_core.actions.action import Action
from catan_rl.game_core.enums import ActionType
from catan_rl.game_core.ids import VertexId, EdgeId, HexId
from catan_rl.game_core.game import Game
from catan_rl.game_core.enums import GamePhase

from catan_rl.agents.random_agent import RandomAgent


def test_action_space_size():

    encoder = ActionEncoder()

    assert encoder.size == 221

    assert len(encoder.action_to_index) == 221


@pytest.mark.parametrize(
    "action, expected_index",
    [
        (
            Action(
                ActionType.BUILD_SETTLEMENT,
                vertex_id=VertexId(12),
            ),
            12,
        ),
        (
            Action(
                ActionType.BUILD_ROAD,
                edge_id=EdgeId(7),
            ),
            61,
        ),
        (
            Action(
                ActionType.BUILD_CITY,
                vertex_id=VertexId(18),
            ),
            144,
        ),
        (
            Action(
                ActionType.MOVE_ROBBER,
                hex_id=HexId(3),
            ),
            183,
        ),
        (Action(ActionType.ROLL_DICE), 219),
        (Action(ActionType.END_TURN), 220),
    ],
)
def test_action_indices(action, expected_index):

    encoder = ActionEncoder()

    assert encoder.encode(action) == expected_index


def test_encode_decode_roundtrip():

    encoder = ActionEncoder()

    for index in range(encoder.size):

        action = encoder.decode(index)

        assert encoder.encode(action) == index


@pytest.mark.parametrize("index", [-1, 221, 1000])
def test_decode_invalid_index(index):

    encoder = ActionEncoder()

    with pytest.raises(ValueError):

        encoder.decode(index)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_mask_matches_legal_actions(seed):

    encoder = ActionEncoder()

    game = Game(seed=seed)

    agent = RandomAgent(seed=seed)

    for _ in range(1000):

        legal_actions = game.get_legal_actions()

        mask = encoder.create_mask(legal_actions)

        assert len(mask) == encoder.size

        assert sum(mask) == len(legal_actions)

        decoded_actions = {
            encoder.decode(index)
            for index, legal in enumerate(mask)
            if legal
        }

        assert decoded_actions == set(legal_actions)

        if game.state.phase == GamePhase.FINISHED:
            break

        action = agent.choose_action(
            game.state,
            legal_actions,
        )

        game.apply_action(action)