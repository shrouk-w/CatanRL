from abc import ABC, abstractmethod

from ..game_core.game_state import GameState
from ..game_core.actions.action import Action


class Agent(ABC):

    @abstractmethod
    def choose_action(
        self,
        state: GameState,
        legal_actions: list[Action],
    ) -> Action:

        raise NotImplementedError