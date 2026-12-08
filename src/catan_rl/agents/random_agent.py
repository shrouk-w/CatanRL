from random import Random

from .agent import Agent
from ..game_core.game_state import GameState
from ..game_core.actions.action import Action


class RandomAgent(Agent):

    def __init__(self, seed: int | None = None) -> None:

        self.rng = Random(seed)

    def choose_action(
        self,
        state: GameState,
        legal_actions: list[Action],
    ) -> Action:

        if not legal_actions:
            raise ValueError("No legal actions available")

        return self.rng.choice(legal_actions)