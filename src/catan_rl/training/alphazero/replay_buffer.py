from random import Random

from .self_play import TrainingSample


class ReplayBuffer:

    def __init__(
        self,
        capacity: int = 50000,
        seed: int | None = None,
    ) -> None:

        if capacity <= 0:
            raise ValueError(
                "Capacity must be positive"
            )

        self.capacity = capacity
        self.rng = Random(seed)

        self.samples: list[TrainingSample] = []

        self.next_index = 0

    def __len__(self) -> int:

        return len(self.samples)

    def add(
        self,
        sample: TrainingSample,
    ) -> None:

        if len(self.samples) < self.capacity:

            self.samples.append(sample)

        else:

            self.samples[self.next_index] = sample

        self.next_index = (
            self.next_index + 1
        ) % self.capacity

    def extend(
        self,
        samples: list[TrainingSample],
    ) -> None:

        for sample in samples:

            self.add(sample)

    def sample(
        self,
        batch_size: int,
    ) -> list[TrainingSample]:

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive"
            )

        if batch_size > len(self.samples):
            raise ValueError(
                "Not enough samples in replay buffer"
            )

        return self.rng.sample(
            self.samples,
            batch_size,
        )