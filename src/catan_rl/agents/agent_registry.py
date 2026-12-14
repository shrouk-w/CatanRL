import json

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable

from .agent import Agent
from .random_agent import RandomAgent

from .heuristic.heuristic_agent import HeuristicAgent
from .heuristic.strategy import BALANCED, EXPANSION, CITY

from .ppo_agent import PPOAgent


@dataclass(frozen=True, slots=True)
class AgentOption:

    name: str
    algorithm: str

    model_path: Path | None = None

    available: bool = True


class AgentRegistry:

    def __init__(
        self,
        models_directory: Path = Path("models"),
    ) -> None:

        self.models_directory = models_directory

        self.options: list[AgentOption] = []

        self.model_loaders = {
            "ppo": PPOAgent,
        }

        self.refresh()

    def register_model_loader(
        self,
        algorithm: str,
        loader: Callable[[Path, int | None], Agent],
    ) -> None:

        self.model_loaders[algorithm] = loader

        self.refresh()

    def refresh(self) -> None:

        self.options = [
            AgentOption("Human", "human"),
            AgentOption("RandomAgent", "random"),
            AgentOption("BalancedAgent", "balanced"),
            AgentOption("ExpansionAgent", "expansion"),
            AgentOption("CityAgent", "city"),
        ]

        if not self.models_directory.exists():
            return

        for directory in sorted(
            self.models_directory.iterdir()
        ):

            if not directory.is_dir():
                continue

            metadata_path = directory / "metadata.json"

            if not metadata_path.exists():
                continue

            try:
                metadata = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )

                name = metadata["name"]
                algorithm = metadata["algorithm"]

                weights_path = directory / metadata["weights"]

                available = (
                    weights_path.is_file()
                    and algorithm in self.model_loaders
                )

                self.options.append(
                    AgentOption(
                        name=name,
                        algorithm=algorithm,
                        model_path=directory,
                        available=available,
                    )
                )

            except (OSError, ValueError, KeyError, TypeError):
                continue

    def create_agent(
        self,
        option: AgentOption,
        seed: int | None = None,
    ) -> Agent | None:

        if not option.available:
            raise ValueError("Agent is not available")

        match option.algorithm:

            case "human":
                return None

            case "random":
                return RandomAgent(seed)

            case "balanced":
                return HeuristicAgent(BALANCED, seed)

            case "expansion":
                return HeuristicAgent(EXPANSION, seed)

            case "city":
                return HeuristicAgent(CITY, seed)

            case _:

                loader = self.model_loaders.get(
                    option.algorithm
                )

                if loader is None or option.model_path is None:
                    raise ValueError("Unsupported model")

                return loader(option.model_path, seed)