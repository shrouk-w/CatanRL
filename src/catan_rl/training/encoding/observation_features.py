from ...game_core.game_state import GameState
from ...game_core.ids import PlayerId
from ...game_core.enums import ResourceType
from ...game_core.economy.resources import ResourceInventory


class ObservationFeatures:

    @staticmethod
    def one_hot(index: int, size: int) -> list[float]:

        if not 0 <= index < size:
            raise ValueError(f"Invalid one-hot index: {index}")

        values = [0.0] * size
        values[index] = 1.0

        return values

    @staticmethod
    def relative_player_id(
        player_id: PlayerId,
        perspective_id: PlayerId,
    ) -> int:

        return (player_id - perspective_id) % 4

    @staticmethod
    def encode_owner(
        owner_id: PlayerId | None,
        perspective_id: PlayerId,
    ) -> list[float]:

        if owner_id is None:
            return ObservationFeatures.one_hot(0, 5)

        relative_id = ObservationFeatures.relative_player_id(
            owner_id,
            perspective_id,
        )

        return ObservationFeatures.one_hot(
            relative_id + 1,
            5,
        )

    @staticmethod
    def encode_resources(
        resources: ResourceInventory,
    ) -> list[float]:

        return [
            resources.get(resource) / 19.0
            for resource in ResourceType
        ]

    @staticmethod
    def production_probability(
        number: int | None,
    ) -> float:

        if number is None or number == 7:
            return 0.0

        return (6 - abs(7 - number)) / 36.0

    @staticmethod
    def ordered_player_ids(
        perspective_id: PlayerId,
    ) -> list[PlayerId]:

        return [
            PlayerId((perspective_id + offset) % 4)
            for offset in range(4)
        ]