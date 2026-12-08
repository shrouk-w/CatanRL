def main() -> None:

    from .gui.pygame.controller import PygameController

    controller = PygameController()

    controller.run()