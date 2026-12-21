from random import Random
import weakref

import numpy as np
import pytest
import torch

from catan_rl.game_core.actions.action import Action
from catan_rl.game_core.enums import ActionType, GamePhase, PortType, ResourceType
from catan_rl.game_core.game import Game
from catan_rl.game_core.rules.longest_road import LongestRoadRules
from catan_rl.game_core.rules.trade import TradeRules
from catan_rl.game_core.economy.port_resources import PORT_RESOURCES
from catan_rl.training.alphazero.mcts import MCTS
from catan_rl.training.alphazero.mcts_node import MCTSNode
from catan_rl.training.alphazero.policy_value_evaluator import PolicyValueEvaluator
from catan_rl.training.encoding.mlp_observation_encoder import MLPObservationEncoder
from catan_rl.training.encoding.observation_features import ObservationFeatures
from catan_rl.training.networks.mlp_policy_value_network import MLPPolicyValueNetwork


class ReplayMCTS(MCTS):
    """Reference search that replays paths from the root, one copy per simulation."""

    def search(self, state, config=None, *, add_root_noise=False):
        root = MCTSNode()
        self._expand_decision(root, Game.from_state(state, config=config))
        if add_root_noise:
            self._add_root_noise(root)

        for _ in range(self.num_simulations):
            game = Game.from_state(state, config=config)
            node = root
            path = [node]
            while True:
                if game.state.phase == GamePhase.FINISHED:
                    values = self._terminal_values(game)
                    break
                if game.state.phase == GamePhase.ROLL_DICE:
                    if not node.expanded:
                        node.expand(self.DICE_PROBABILITIES)
                    outcome, node = node.sample_chance_child(self.rng)
                    first_die = max(1, outcome - 6)
                    game.apply_action(
                        Action(ActionType.ROLL_DICE), dice_values=(first_die, outcome - first_die)
                    )
                elif not node.expanded:
                    values = self._expand_decision(node, game)
                    break
                else:
                    action, node = node.select_child(game.state.current_player_id, self.c_puct)
                    game.apply_action(action)
                path.append(node)

            for visited in reversed(path):
                visited.update(values)
        return root


def signature(node):
    return node.visit_count, node.prior, node.value_sum, [
        (action, signature(child)) for action, child in node.children.items()
    ]


def snapshot(state):
    return (
        state.phase, state.current_player_id, state.setup_step, state.turn_number,
        state.robber_hex_id, state.last_dice_values, state.longest_road_owner_id,
        state.winner_id, state.buildings.copy(), state.roads.copy(),
        state.bank.to_dict(),
        [(
            player.resources.to_dict(), player.remaining_roads,
            player.remaining_settlements, player.remaining_cities,
        ) for player in state.players],
    )


@pytest.mark.parametrize("seed", [42, 87])
def test_mcts_replays_same_tree_without_mutating_snapshots(seed, monkeypatch):
    game = Game(seed)
    rng = Random(seed)
    torch.manual_seed(seed)
    model = MLPPolicyValueNetwork(1143, 221, hidden_size=16)
    evaluator = PolicyValueEvaluator(model)
    reference_evaluator = PolicyValueEvaluator(model)
    seen = []
    facades = []
    evaluate = PolicyValueEvaluator.__call__

    def observe(self, simulation):
        if self is evaluator:
            seen.append((simulation.state, snapshot(simulation.state)))
            facades.append(weakref.ref(simulation))
        return evaluate(self, simulation)

    monkeypatch.setattr(PolicyValueEvaluator, "__call__", observe)
    fast = MCTS(evaluator, seed=seed, num_simulations=256)
    reference = ReplayMCTS(reference_evaluator, seed=seed, num_simulations=256)
    searched = 0

    for step in range(90):
        legal = game.get_legal_actions()
        if not legal:
            break

        if step in (0, 7, 45, 80) and game.state.phase != GamePhase.ROLL_DICE:
            before, rng_before = snapshot(game.state), game.rng.getstate()
            result = fast.search(game.state, game.config, add_root_noise=True)
            expected = reference.search(game.state, game.config, add_root_noise=True)
            assert result.visit_count == 256
            assert signature(result) == signature(expected)
            assert fast.rng.getstate() == reference.rng.getstate()
            assert snapshot(game.state) == before
            assert game.rng.getstate() == rng_before
            assert all(snapshot(state) == saved for state, saved in seen)
            assert all(facade() is None for facade in facades)
            seen.clear()
            facades.clear()
            searched += 1

        game.apply_action(rng.choice(legal))

    assert searched >= 2


def test_custom_mcts_evaluator_cannot_apply_illegal_action():
    def evaluator(_):
        return {Action(ActionType.END_TURN): 1.0}, (0.25,) * 4

    with pytest.raises(ValueError, match="Illegal action"):
        MCTS(evaluator, seed=3, num_simulations=1).search(Game(3).state)


def test_board_and_rules_caches_follow_gameplay_without_changing_results():
    encoder = MLPObservationEncoder()
    for seed in (14, 33):
        game = Game(seed)
        rng = Random(seed)
        for _ in range(150):
            state = game.state
            player = state.current_player_id
            expected = (
                encoder._encode_hexes(state)
                + encoder._encode_vertices(state, player)
                + encoder._encode_edges(state, player)
                + encoder._encode_ports(state)
                + encoder._encode_players(state, player, game.config.victory_points)
                + ObservationFeatures.encode_resources(state.bank)
                + encoder._encode_game_info(state, player, game.config.victory_points)
            )
            np.testing.assert_array_equal(encoder.encode(state, player), expected)

            for p in state.players:
                assert LongestRoadRules.calculate_length(
                    state, p.id
                ) == LongestRoadRules._calculate_length(state, p.id)

            ratios = {}
            for resource in ResourceType:
                ratio = 4
                for port in state.board.ports:
                    if TradeRules._has_port_access(state, port.edge_id, player):
                        if port.port_type == PortType.GENERIC:
                            ratio = 3
                        elif PORT_RESOURCES[port.port_type] == resource:
                            ratio = 2
                            break
                ratios[resource] = ratio
                assert TradeRules.get_trade_ratio(state, player, resource) == ratio

            expected_trades = [
                Action(ActionType.TRADE, give_resource=give, receive_resource=receive)
                for give in ResourceType
                if state.get_current_player().resources.get(give) >= ratios[give]
                for receive in ResourceType
                if receive != give and state.bank.get(receive) > 0
            ]
            assert TradeRules.get_legal_actions(state) == expected_trades
            assert len(encoder._layouts) <= encoder._LAYOUT_CACHE_SIZE
            assert len(LongestRoadRules._cache.lengths) <= LongestRoadRules._CACHE_SIZE
            assert len(TradeRules._cache.ratios) <= TradeRules._CACHE_SIZE

            legal = game.get_legal_actions()
            if not legal:
                break
            game.apply_action(rng.choice(legal))
