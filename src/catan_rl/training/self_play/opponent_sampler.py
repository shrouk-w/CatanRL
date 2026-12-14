from enum import Enum
from random import Random


class OpponentType(Enum):

    CURRENT = "current"
    HISTORICAL = "historical"
    BALANCED = "balanced"
    EXPANSION = "expansion"
    CITY = "city"
    RANDOM = "random"


class OpponentSampler:

    PLAYER_COUNT = 4

    def __init__(
        self,
        seed: int | None = None,
    ) -> None:

        self.rng = Random(seed)

    def sample(
        self,
        history_available: bool,
    ) -> tuple[OpponentType, ...]:

        learner_position = self.rng.randrange(
            self.PLAYER_COUNT
        )

        opponents = []

        for position in range(self.PLAYER_COUNT):

            if position == learner_position:

                opponents.append(OpponentType.CURRENT)

            else:

                opponents.append(
                    self._sample_opponent(
                        history_available
                    )
                )

        return tuple(opponents)

    def _sample_opponent(
        self,
        history_available: bool,
    ) -> OpponentType:

        opponent = self.rng.choices(
            population=[
                OpponentType.CURRENT,
                OpponentType.HISTORICAL,
                OpponentType.BALANCED,
                OpponentType.RANDOM,
            ],
            weights=[40, 30, 25, 5],
            k=1,
        )[0]

        if (
            opponent == OpponentType.HISTORICAL
            and not history_available
        ):
            return self._sample_heuristic()

        if opponent == OpponentType.BALANCED:
            return self._sample_heuristic()

        return opponent

    def _sample_heuristic(self) -> OpponentType:

        return self.rng.choice([
            OpponentType.BALANCED,
            OpponentType.EXPANSION,
            OpponentType.CITY,
        ])