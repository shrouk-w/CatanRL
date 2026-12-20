from collections.abc import Callable
from random import Random

from ...game_core.game import Game
from ...game_core.game_state import GameState
from ...game_core.config import GameConfig
from ...game_core.actions.action import Action
from ...game_core.enums import ActionType, GamePhase

from .mcts_node import MCTSNode, PlayerValues


PositionEvaluator = Callable[
    [Game],
    tuple[dict[Action, float], PlayerValues],
]


class MCTS:

    DIRICHLET_ALPHA = 0.3
    DIRICHLET_EPSILON = 0.25

    DICE_PROBABILITIES = {
        total: (6 - abs(7 - total)) / 36
        for total in range(2, 13)
    }

    def __init__(
        self,
        evaluator: PositionEvaluator,
        num_simulations: int = 256,
        c_puct: float = 1.5,
        seed: int | None = None,
    ) -> None:

        if num_simulations <= 0:
            raise ValueError(
                "Number of simulations must be positive"
            )

        self.evaluator = evaluator
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.rng = Random(seed)

    def search(
        self,
        state: GameState,
        config: GameConfig | None = None,
        *,
        add_root_noise: bool = False,
    ) -> MCTSNode:

        if state.phase in (
            GamePhase.FINISHED,
            GamePhase.ROLL_DICE,
        ):
            raise ValueError(
                "Search requires a decision state"
            )

        root = MCTSNode()

        game = Game.from_state(
            state,
            config=config,
        )

        self._expand_decision(root, game)

        if add_root_noise:
            self._add_root_noise(root)

        for _ in range(self.num_simulations):

            simulation = Game.from_state(
                state,
                config=config,
            )

            self._simulate(root, simulation)

        return root

    def _simulate(
        self,
        root: MCTSNode,
        game: Game,
    ) -> None:

        node = root

        path = [node]

        while True:

            if game.state.phase == GamePhase.FINISHED:

                values = self._terminal_values(game)

                break

            if game.state.phase == GamePhase.ROLL_DICE:

                node = self._handle_chance(node, game)

                path.append(node)

                continue

            if not node.expanded:

                values = self._expand_decision(
                    node,
                    game,
                )

                break

            action, node = node.select_child(
                player_id=game.state.current_player_id,
                c_puct=self.c_puct,
            )

            if not isinstance(action, Action):
                raise ValueError(
                    "Expected decision action"
                )

            game.apply_action(action)

            path.append(node)

        for visited_node in reversed(path):

            visited_node.update(values)

    def _expand_decision(
        self,
        node: MCTSNode,
        game: Game,
    ) -> PlayerValues:

        priors, values = self.evaluator(game)

        node.expand({
            action: prior
            for action, prior in priors.items()
        })

        return values

    def _handle_chance(
        self,
        node: MCTSNode,
        game: Game,
    ) -> MCTSNode:

        if not node.expanded:

            node.expand({
                total: probability
                for total, probability
                in self.DICE_PROBABILITIES.items()
            })

        outcome, child = node.sample_chance_child(
            self.rng
        )

        if not isinstance(outcome, int):
            raise ValueError(
                "Expected dice outcome"
            )

        first_die = max(1, outcome - 6)
        second_die = outcome - first_die

        game.apply_action(
            Action(ActionType.ROLL_DICE),
            dice_values=(first_die, second_die),
        )

        return child

    @staticmethod
    def _terminal_values(
        game: Game,
    ) -> PlayerValues:

        winner = game.state.winner_id

        if winner is None:
            raise ValueError(
                "Finished game has no winner"
            )

        return (
            float(winner == 0),
            float(winner == 1),
            float(winner == 2),
            float(winner == 3),
        )

    def _add_root_noise(
        self,
        root: MCTSNode,
    ) -> None:

        children = list(root.children.values())

        noise = [
            self.rng.gammavariate(
                self.DIRICHLET_ALPHA,
                1.0,
            )
            for _ in children
        ]

        total = sum(noise)

        epsilon = self.DIRICHLET_EPSILON

        for child, value in zip(children, noise):

            normalized_noise = value / total

            child.prior = (
                (1.0 - epsilon) * child.prior
                + epsilon * normalized_noise
            )