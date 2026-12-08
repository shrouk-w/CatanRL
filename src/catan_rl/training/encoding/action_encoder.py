from ...game_core.actions.action import Action
from ...game_core.enums import ActionType, ResourceType
from ...game_core.ids import VertexId, EdgeId, HexId


class ActionEncoder:

    def __init__(self) -> None:

        self.actions = self._create_actions()

        self.action_to_index = {
            action: index
            for index, action in enumerate(self.actions)
        }

    @property
    def size(self) -> int:

        return len(self.actions)

    @staticmethod
    def _create_actions() -> tuple[Action, ...]:

        actions = []

        for vertex_id in range(54):

            actions.append(
                Action(
                    ActionType.BUILD_SETTLEMENT,
                    vertex_id=VertexId(vertex_id),
                )
            )

        for edge_id in range(72):

            actions.append(
                Action(
                    ActionType.BUILD_ROAD,
                    edge_id=EdgeId(edge_id),
                )
            )

        for vertex_id in range(54):

            actions.append(
                Action(
                    ActionType.BUILD_CITY,
                    vertex_id=VertexId(vertex_id),
                )
            )

        for hex_id in range(19):

            actions.append(
                Action(
                    ActionType.MOVE_ROBBER,
                    hex_id=HexId(hex_id),
                )
            )

        for give in ResourceType:

            for receive in ResourceType:

                if give == receive:
                    continue

                actions.append(
                    Action(
                        ActionType.TRADE,
                        give_resource=give,
                        receive_resource=receive,
                    )
                )

        actions.append(Action(ActionType.ROLL_DICE))
        actions.append(Action(ActionType.END_TURN))

        return tuple(actions)

    def encode(self, action: Action) -> int:

        return self.action_to_index[action]

    def decode(self, index: int) -> Action:

        if not 0 <= index < self.size:
            raise ValueError(f"Invalid action index: {index}")

        return self.actions[index]

    def create_mask(
        self,
        legal_actions: list[Action],
    ) -> list[bool]:

        mask = [False] * self.size

        for action in legal_actions:

            index = self.encode(action)

            mask[index] = True

        return mask