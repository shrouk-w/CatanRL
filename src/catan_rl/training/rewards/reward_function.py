from ...game_core.game_state import GameState
from ...game_core.enums import GamePhase
from ...game_core.rules.scoring import ScoringRules


class RewardFunction:

    def __init__(
        self,
        point_reward: float = 0.05,
        win_reward: float = 1.0,
        loss_reward: float = -1.0,
    ) -> None:

        self.point_reward = point_reward
        self.win_reward = win_reward
        self.loss_reward = loss_reward

    def get_points(
        self,
        state: GameState,
    ) -> tuple[int, ...]:

        return tuple(
            ScoringRules.calculate_points(
                state,
                player.id,
            )
            for player in state.players
        )

    def calculate(
        self,
        previous_points: tuple[int, ...],
        state: GameState,
    ) -> tuple[float, ...]:

        current_points = self.get_points(state)

        rewards = []

        for player in state.players:

            player_id = player.id

            points_difference = (
                current_points[player_id]
                - previous_points[player_id]
            )

            reward = (
                points_difference * self.point_reward
            )

            if state.phase == GamePhase.FINISHED:

                if state.winner_id == player_id:

                    reward += self.win_reward

                else:

                    reward += self.loss_reward

            rewards.append(reward)

        return tuple(rewards)