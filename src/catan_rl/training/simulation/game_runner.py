from time import perf_counter

from ...agents.agent import Agent
from ...game_core.game import Game
from ...game_core.enums import GamePhase
from .game_result import GameResult


class GameRunner:

    def __init__(
        self,
        game: Game,
        agents: tuple[Agent, ...],
        max_actions: int = 10000,
    ) -> None:

        if len(agents) != len(game.state.players):
            raise ValueError("Invalid number of agents")

        if max_actions <= 0:
            raise ValueError("Max actions must be positive")

        self.game = game
        self.agents = agents
        self.max_actions = max_actions

    def run(self) -> GameResult:

        start_time = perf_counter()
        action_count = 0

        while self.game.state.phase != GamePhase.FINISHED:

            if action_count >= self.max_actions:
                break

            state = self.game.state

            agent = self.agents[state.current_player_id]

            legal_actions = self.game.get_legal_actions()

            action = agent.choose_action(
                state,
                legal_actions,
            )

            self.game.apply_action(action)

            action_count += 1

        duration = perf_counter() - start_time

        truncated = (
            self.game.state.phase != GamePhase.FINISHED
        )

        victory_points = tuple(
            self.game.get_victory_points(player.id)
            for player in self.game.state.players
        )

        return GameResult(
            winner_id=self.game.state.winner_id,
            victory_points=victory_points,
            turn_count=self.game.state.turn_number,
            action_count=action_count,
            duration_seconds=duration,
            truncated=truncated,
        )