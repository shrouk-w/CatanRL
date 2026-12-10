from catan_rl.training.encoding.mlp_observation_encoder import (
    MLPObservationEncoder,
)

from catan_rl.training.encoding.observation_features import (
    ObservationFeatures,
)

from catan_rl.game_core.game import Game
from catan_rl.game_core.ids import PlayerId
from catan_rl.game_core.enums import GamePhase

from catan_rl.agents.random_agent import RandomAgent


def test_observation_size(game):

    encoder = MLPObservationEncoder()

    observation = encoder.encode(
        game.state,
        PlayerId(0),
    )

    assert len(observation) == 1143
    assert len(observation) == encoder.SIZE


def test_observation_contains_floats(game):

    encoder = MLPObservationEncoder()

    observation = encoder.encode(
        game.state,
        PlayerId(0),
    )

    assert all(
        isinstance(value, float)
        for value in observation
    )


def test_relative_player_ids():

    assert ObservationFeatures.relative_player_id(
        PlayerId(2), PlayerId(2)
    ) == 0

    assert ObservationFeatures.relative_player_id(
        PlayerId(3), PlayerId(2)
    ) == 1

    assert ObservationFeatures.relative_player_id(
        PlayerId(0), PlayerId(2)
    ) == 2

    assert ObservationFeatures.relative_player_id(
        PlayerId(1), PlayerId(2)
    ) == 3


def test_owner_encoding():

    features = ObservationFeatures

    assert features.encode_owner(
        None, PlayerId(2)
    ) == [1, 0, 0, 0, 0]

    assert features.encode_owner(
        PlayerId(2), PlayerId(2)
    ) == [0, 1, 0, 0, 0]

    assert features.encode_owner(
        PlayerId(0), PlayerId(2)
    ) == [0, 0, 0, 1, 0]


def test_observation_during_game():

    game = Game(seed=42)

    encoder = MLPObservationEncoder()

    agent = RandomAgent(seed=42)

    for _ in range(1000):

        observation = encoder.encode(
            game.state,
            game.state.current_player_id,
            game.config.victory_points,
        )

        assert len(observation) == encoder.SIZE

        if game.state.phase == GamePhase.FINISHED:
            break

        actions = game.get_legal_actions()

        action = agent.choose_action(
            game.state,
            actions,
        )

        game.apply_action(action)