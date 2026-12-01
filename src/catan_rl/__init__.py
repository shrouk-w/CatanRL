from .game_core.game import Game
from .game_core.enums import GamePhase
from .gui.console import ConsoleRenderer


def main() -> None:
    game = Game(seed=42)

    while game.state.phase in (
        GamePhase.SETUP_SETTLEMENT,
        GamePhase.SETUP_ROAD,
    ):
        actions = game.get_legal_actions()

        action = actions[0]

        print(
            f"Player {game.state.current_player_id + 1} "
            f"| Step {game.state.setup_step} "
            f"| {action}"
        )

        game.apply_action(action)

    renderer = ConsoleRenderer()
    renderer.render_state(game.state)

    print(f"\nBuildings: {len(game.state.buildings)}")
    print(f"Roads: {len(game.state.roads)}")