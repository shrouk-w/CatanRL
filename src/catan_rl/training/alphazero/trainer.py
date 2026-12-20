import numpy as np

import torch
from torch.nn import functional as F

from ..networks.mlp_policy_value_network import (
    MLPPolicyValueNetwork,
)

from ..networks.action_masking import mask_logits

from .self_play import TrainingSample


class AlphaZeroTrainer:

    def __init__(
        self,
        network: MLPPolicyValueNetwork,
        learning_rate: float = 3e-4,
        device: str | torch.device = "cpu",
        max_grad_norm: float = 5.0,
    ) -> None:

        self.device = torch.device(device)

        self.network = network.to(self.device)

        self.max_grad_norm = max_grad_norm

        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=learning_rate,
        )

    def train_batch(
        self,
        samples: list[TrainingSample],
    ) -> dict[str, int | float]:

        if not samples:
            raise ValueError("Empty training batch")

        self.network.train()

        observations = torch.as_tensor(
            np.stack([
                sample.observation
                for sample in samples
            ]),
            dtype=torch.float32,
            device=self.device,
        )

        action_masks = torch.as_tensor(
            np.stack([
                sample.action_mask
                for sample in samples
            ]),
            dtype=torch.bool,
            device=self.device,
        )

        policy_targets = torch.as_tensor(
            np.stack([
                sample.policy_target
                for sample in samples
            ]),
            dtype=torch.float32,
            device=self.device,
        )

        winner_targets = torch.tensor(
            [
                sample.winner_index
                if sample.winner_index is not None
                else -1
                for sample in samples
            ],
            dtype=torch.long,
            device=self.device,
        )

        self.optimizer.zero_grad(set_to_none=True)

        policy_logits, value_logits = (
            self.network(observations)
        )

        masked_logits = mask_logits(
            policy_logits,
            action_masks,
        )

        policy_loss = F.cross_entropy(
            masked_logits,
            policy_targets,
        )

        valid_winners = winner_targets >= 0

        value_samples = int(
            valid_winners.sum().item()
        )

        if value_samples > 0:

            value_loss = F.cross_entropy(
                value_logits[valid_winners],
                winner_targets[valid_winners],
            )

        else:

            value_loss = value_logits.new_zeros(())

        total_loss = policy_loss + value_loss

        total_loss.backward()

        gradient_norm = (
            torch.nn.utils.clip_grad_norm_(
                self.network.parameters(),
                max_norm=self.max_grad_norm,
                error_if_nonfinite=True,
            )
        )

        self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "total_loss": total_loss.item(),
            "gradient_norm": gradient_norm.item(),
            "value_samples": value_samples,
        }