from ...game_core.game_state import GameState
from ...game_core.ids import PlayerId
from ...game_core.enums import ResourceType
from ...game_core.economy.resources import ResourceInventory

from ...game_core.enums import GamePhase
from ...game_core.rules.scoring import ScoringRules
from ...game_core.rules.longest_road import LongestRoadRules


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

    @staticmethod
    def encode_players(
        state: GameState,
        perspective_id: PlayerId,
        victory_points: int,
    ) -> list[float]:

        values = []

        player_ids = ObservationFeatures.ordered_player_ids(
            perspective_id
        )

        for player_id in player_ids:

            player = state.get_player(player_id)

            values.extend(
                ObservationFeatures.encode_resources(
                    player.resources
                )
            )

            values.extend([
                player.remaining_roads / 15.0,
                player.remaining_settlements / 5.0,
                player.remaining_cities / 4.0,
                ScoringRules.calculate_points(
                    state, player_id
                ) / victory_points,
                LongestRoadRules.calculate_length(
                    state, player_id
                ) / 15.0,
            ])

        return values

    @staticmethod
    def encode_game_info(
        state: GameState,
        perspective_id: PlayerId,
        victory_points: int,
        include_setup_vertex: bool = True,
    ) -> list[float]:

        values = []

        phases = list(GamePhase)

        values.extend(
            ObservationFeatures.one_hot(
                phases.index(state.phase),
                len(phases),
            )
        )

        values.extend(
            ObservationFeatures.encode_owner(
                state.longest_road_owner_id,
                perspective_id,
            )
        )

        values.append(state.setup_step / 8.0)

        if include_setup_vertex:

            setup_vertex_index = (
                0 if state.last_setup_vertex_id is None
                else state.last_setup_vertex_id + 1
            )

            values.extend(
                ObservationFeatures.one_hot(
                    setup_vertex_index,
                    55,
                )
            )

        dice_index = (
            0 if state.last_dice_roll is None
            else state.last_dice_roll - 1
        )

        values.extend(
            ObservationFeatures.one_hot(
                dice_index,
                12,
            )
        )

        values.append(state.turn_number / 100.0)
        values.append(victory_points / 10.0)

        return values