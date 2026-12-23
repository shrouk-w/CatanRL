from catan_rl.game_core.ids import PlayerId

from catan_rl.training.encoding.graph_observation_encoder import (
    GraphObservationEncoder,
)

from catan_rl.training.encoding.mlp_observation_encoder import (
    MLPObservationEncoder,
)


def test_graph_observation_size(game):

    encoder = GraphObservationEncoder()

    observation = encoder.encode(
        game.state,
        PlayerId(0),
    )

    assert encoder.SIZE == 1592
    assert len(observation) == encoder.SIZE


def test_graph_observation_contains_floats(game):

    observation = GraphObservationEncoder().encode(
        game.state,
        PlayerId(0),
    )

    assert all(
        isinstance(value, float)
        for value in observation
    )


def test_hex_features(game):

    graph = GraphObservationEncoder()
    mlp = MLPObservationEncoder()

    assert graph._encode_hexes(game.state) == (
        mlp._encode_hexes(game.state)
    )


def test_setup_vertex_feature(game):

    action = game.get_legal_actions()[0]
    game.apply_action(action)

    encoder = GraphObservationEncoder()

    vertices = encoder._encode_vertices(
        game.state,
        PlayerId(0),
    )

    setup_flags = vertices[
        encoder.VERTEX_FEATURES - 1
        ::encoder.VERTEX_FEATURES
    ]

    assert sum(setup_flags) == 1.0
    assert setup_flags[action.vertex_id] == 1.0


def test_port_encoding(game):

    encoder = GraphObservationEncoder()

    edges = encoder._encode_edges(
        game.state,
        PlayerId(0),
    )

    port_count = 0

    for offset in range(0, len(edges), encoder.EDGE_FEATURES):

        port_features = edges[
            offset + 5:offset + 12
        ]

        assert sum(port_features) == 1.0

        if port_features[0] == 0.0:
            port_count += 1

    assert port_count == len(game.state.board.ports)


def test_global_features_match_mlp(game):

    graph = GraphObservationEncoder()
    mlp = MLPObservationEncoder()

    player_id = PlayerId(0)

    mlp_global = mlp.encode(
        game.state,
        player_id,
    )[-126:]

    graph_global = graph._encode_global(
        game.state,
        player_id,
        10,
    )

    # Remove the 55-element setup vertex one-hot.
    expected = mlp_global[:57] + mlp_global[112:]

    assert graph_global == expected