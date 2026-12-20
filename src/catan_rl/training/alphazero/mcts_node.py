from math import sqrt

from ...game_core.actions.action import Action
from ...game_core.ids import PlayerId

from random import Random

PlayerValues = tuple[float, float, float, float]

NodeKey = Action | int


class MCTSNode:

    PLAYER_COUNT = 4

    def __init__(
        self,
        prior: float = 1.0,
    ) -> None:

        self.prior = prior

        self.visit_count = 0

        self.value_sum = [
            0.0 for _ in range(self.PLAYER_COUNT)
        ]

        self.children: dict[NodeKey, "MCTSNode"] = {}

    @property
    def expanded(self) -> bool:

        return bool(self.children)

    def update(
        self,
        values: PlayerValues,
    ) -> None:

        self.visit_count += 1

        for player_id in range(self.PLAYER_COUNT):

            self.value_sum[player_id] += (
                values[player_id]
            )

    def mean_value(
        self,
        player_id: PlayerId,
    ) -> float:

        if self.visit_count == 0:
            return 0.0

        return (
            self.value_sum[player_id]
            / self.visit_count
        )

    def puct_score(
        self,
        player_id: PlayerId,
        parent_visits: int,
        c_puct: float,
    ) -> float:

        exploitation = self.mean_value(
            player_id
        )

        exploration = (
            c_puct
            * self.prior
            * sqrt(max(1, parent_visits))
            / (1 + self.visit_count)
        )

        return exploitation + exploration

    def expand(
        self,
        priors: dict[NodeKey, float],
    ) -> None:

        if self.expanded:
            raise ValueError("Node already expanded")

        if not priors:
            raise ValueError("Cannot expand without children")

        self.children = {
            key: MCTSNode(prior=prior)
            for key, prior in priors.items()
        }

    def select_child(
        self,
        player_id: PlayerId,
        c_puct: float,
    ) -> tuple[NodeKey, "MCTSNode"]:

        if not self.expanded:
            raise ValueError("Node has no children")

        return max(
            self.children.items(),
            key=lambda item: item[1].puct_score(
                player_id=player_id,
                parent_visits=self.visit_count,
                c_puct=c_puct,
            ),
        )

    def sample_chance_child(
        self,
        rng: Random,
    ) -> tuple[NodeKey, "MCTSNode"]:

        if not self.expanded:
            raise ValueError("Node has no children")

        keys = list(self.children)

        weights = [
            self.children[key].prior
            for key in keys
        ]

        selected_key = rng.choices(
            population=keys,
            weights=weights,
            k=1,
        )[0]

        return (
            selected_key,
            self.children[selected_key],
        )