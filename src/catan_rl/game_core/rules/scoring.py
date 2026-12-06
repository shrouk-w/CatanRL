from ..game_state import GameState
from ..enums import BuildingType
from ..ids import PlayerId
from .longest_road import LongestRoadRules

from ..enums import GamePhase


class ScoringRules:

    @staticmethod
    def calculate_points(
        state: GameState,
        player_id: PlayerId,
    ) -> int:

        points = 0

        for building in state.buildings.values():

            if building.player_id != player_id:
                continue

            match building.building_type:

                case BuildingType.SETTLEMENT:
                    points += 1

                case BuildingType.CITY:
                    points += 2

        if state.longest_road_owner_id == player_id:
            points += LongestRoadRules.BONUS_POINTS

        return points

    @staticmethod
    def check_victory(
        state: GameState,
        required_points: int,
    ) -> None:

        player_id = state.current_player_id

        points = ScoringRules.calculate_points(
            state, player_id
        )

        if points >= required_points:
            state.winner_id = player_id
            state.phase = GamePhase.FINISHED