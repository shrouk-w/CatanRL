import pytest

from catan_rl.game_core.game import Game
from catan_rl.game_core.enums import GamePhase


@pytest.fixture
def game() -> Game:
    return Game(seed=42)


@pytest.fixture
def started_game(game: Game) -> Game:

    while game.state.phase in (
        GamePhase.SETUP_SETTLEMENT,
        GamePhase.SETUP_ROAD,
    ):
        game.apply_action(game.get_legal_actions()[0])

    return game