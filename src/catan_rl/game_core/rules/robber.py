from ..game_state import GameState
from ..actions.action import Action
from ..enums import ActionType, GamePhase


class RobberRules:

    @staticmethod
    def get_legal_actions(state: GameState) -> list[Action]:

        actions = []

        for tile in state.board.tiles:

            if tile.hex_id == state.robber_hex_id:
                continue

            actions.append(
                Action(
                    action_type=ActionType.MOVE_ROBBER,
                    hex_id=tile.hex_id,
                )
            )

        return actions

    @staticmethod
    def apply_move(state: GameState, action: Action) -> None:

        if action.hex_id is None:
            raise ValueError("Missing robber destination")

        state.robber_hex_id = action.hex_id
        state.phase = GamePhase.MAIN