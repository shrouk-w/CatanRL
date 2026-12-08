from random import Random

from ..agent import Agent

from ...game_core.game_state import GameState
from ...game_core.actions.action import Action
from ...game_core.enums import ActionType, GamePhase
from ...game_core.economy.building_costs import BuildingCosts
from ...game_core.rules.trade import TradeRules

from .strategy import HeuristicStrategy, BALANCED
from .evaluation import HeuristicEvaluation


class HeuristicAgent(Agent):

    def __init__(
        self,
        strategy: HeuristicStrategy = BALANCED,
        seed: int | None = None,
    ) -> None:

        self.strategy = strategy
        self.rng = Random(seed)

    def choose_action(
        self,
        state: GameState,
        legal_actions: list[Action],
    ) -> Action:

        if not legal_actions:
            raise ValueError("No legal actions available")

        if len(legal_actions) == 1:
            return legal_actions[0]

        match state.phase:

            case GamePhase.SETUP_SETTLEMENT:

                return self._choose_settlement(
                    state, legal_actions
                )

            case GamePhase.SETUP_ROAD:

                return self._choose_road(
                    state, legal_actions
                )

            case GamePhase.MOVE_ROBBER:

                return self._choose_robber(
                    state, legal_actions
                )

            case GamePhase.MAIN:

                return self._choose_main_action(
                    state, legal_actions
                )

            case _:

                return self.rng.choice(legal_actions)

    def _choose_settlement(self, state, actions):

        return max(
            actions,
            key=lambda action: (
                HeuristicEvaluation.evaluate_settlement(
                    state,
                    action.vertex_id,
                    state.current_player_id,
                    self.strategy,
                ),
                self.rng.random(),
            ),
        )

    def _choose_road(self, state, actions):

        return max(
            actions,
            key=lambda action: (
                HeuristicEvaluation.evaluate_road(
                    state,
                    action.edge_id,
                    state.current_player_id,
                    self.strategy,
                ),
                self.rng.random(),
            ),
        )

    def _choose_city(self, state, actions):

        return max(
            actions,
            key=lambda action: (
                HeuristicEvaluation.evaluate_city(
                    state,
                    action.vertex_id,
                    self.strategy,
                ),
                self.rng.random(),
            ),
        )

    def _choose_robber(self, state, actions):

        return max(
            actions,
            key=lambda action: (
                HeuristicEvaluation.evaluate_robber(
                    state,
                    action.hex_id,
                    state.current_player_id,
                ),
                self.rng.random(),
            ),
        )

    def _choose_main_action(self, state, legal_actions):

        for action_type in self.strategy.building_priority:

            actions = [
                action
                for action in legal_actions
                if action.action_type == action_type
            ]

            if not actions:
                continue

            match action_type:

                case ActionType.BUILD_SETTLEMENT:

                    return self._choose_settlement(
                        state, actions
                    )

                case ActionType.BUILD_CITY:

                    return self._choose_city(
                        state, actions
                    )

                case ActionType.BUILD_ROAD:

                    return self._choose_road(
                        state, actions
                    )

        trade = self._choose_trade(
            state, legal_actions
        )

        if trade is not None:
            return trade

        return next(
            action
            for action in legal_actions
            if action.action_type == ActionType.END_TURN
        )

    def _choose_trade(self, state, legal_actions):

        player = state.get_current_player()

        trade_actions = [
            action
            for action in legal_actions
            if action.action_type == ActionType.TRADE
        ]

        if not trade_actions:
            return None

        for action_type in self.strategy.building_priority:

            match action_type:

                case ActionType.BUILD_SETTLEMENT:

                    if player.remaining_settlements == 0:
                        continue

                    cost = BuildingCosts.SETTLEMENT

                case ActionType.BUILD_CITY:

                    if player.remaining_cities == 0:
                        continue

                    cost = BuildingCosts.CITY

                case ActionType.BUILD_ROAD:

                    if player.remaining_roads == 0:
                        continue

                    cost = BuildingCosts.ROAD

                case _:
                    continue

            for action in trade_actions:

                give = action.give_resource
                receive = action.receive_resource

                ratio = TradeRules.get_trade_ratio(
                    state,
                    player.id,
                    give,
                )

                surplus = (
                    player.resources.get(give)
                    - cost.get(give, 0)
                )

                missing = (
                    cost.get(receive, 0)
                    - player.resources.get(receive)
                )

                if surplus >= ratio and missing > 0:

                    return action

        return None