from .game_core.game import Game
from .gui.console import ConsoleRenderer


def main() -> None:
    game = Game(seed=42)

    renderer = ConsoleRenderer()
    renderer.render_state(game.state)