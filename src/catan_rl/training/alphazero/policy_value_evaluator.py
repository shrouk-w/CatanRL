import torch

from ...game_core.game import Game
from ...game_core.actions.action import Action

from ..encoding.action_encoder import ActionEncoder
from ..encoding.mlp_observation_encoder import (
    MLPObservationEncoder,
)

from ..networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)

from .mcts_node import PlayerValues


class PolicyValueEvaluator:

    def __init__(
        self,
        model: MLPPolicyValueNetwork,
    ) -> None:

        self.model = model
        self.model.eval()

        self.observation_encoder = (
            MLPObservationEncoder()
        )

        self.action_encoder = ActionEncoder()

    @torch.inference_mode()
    def __call__(
        self,
        game: Game,
    ) -> tuple[dict[Action, float], PlayerValues]:

        player_id = game.state.current_player_id

        legal_actions = game.get_legal_actions()

        if not legal_actions:
            raise ValueError("No legal actions")

        device = next(
            self.model.parameters()
        ).device

        observation = torch.tensor(
            self.observation_encoder.encode(
                state=game.state,
                perspective_id=player_id,
                victory_points=game.config.victory_points,
            ),
            dtype=torch.float32,
            device=device,
        )

        policy_logits, value_logits = (
            self.model(observation)
        )

        indices = [
            self.action_encoder.encode(action)
            for action in legal_actions
        ]

        legal_logits = policy_logits[indices]

        probabilities = torch.softmax(
            legal_logits,
            dim=-1,
        ).tolist()

        priors = dict(
            zip(legal_actions, probabilities)
        )

        relative_values = torch.softmax(
            value_logits,
            dim=-1,
        ).tolist()

        absolute_values = [
            relative_values[(i - player_id) % 4]
            for i in range(4)
        ]

        values = (
            absolute_values[0],
            absolute_values[1],
            absolute_values[2],
            absolute_values[3],
        )

        return priors, values