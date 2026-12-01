from .game_core.board_generator import BoardGenerator
from .gui.console import ConsoleRenderer


def main() -> None:
    generator = BoardGenerator()

    topology = generator.generate_topology()
    board = generator.generate_board(topology, seed=42)

    renderer = ConsoleRenderer()
    renderer.render(board)