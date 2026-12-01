from .game_core.game import Game
from .gui.pygame.controller import PygameController


def main() -> None:
    game = Game(seed=42)

    controller = PygameController(game)
    controller.run()