def main() -> None:

    from .game_core.game import Game
    from .gui.pygame.controller import PygameController

    game = Game()

    controller = PygameController(game)
    controller.run()