from collections.abc import Mapping

from ..enums import ResourceType

class ResourceInventory:

    def __init__(self) -> None:
        self._resources: dict[ResourceType, int] = {
            resource: 0
            for resource in ResourceType
        }

    def get(self, resource: ResourceType) -> int:
        return self._resources[resource]

    def add(self, resource: ResourceType, amount: int) -> None:
        if amount < 0:
            raise ValueError("Amount cannot be negative.")

        self._resources[resource] += amount

    def remove(self, resource: ResourceType, amount: int) -> None:
        if amount < 0:
            raise ValueError("Amount cannot be negative.")

        if self._resources[resource] < amount:
            raise ValueError("Not enough resources.")

        self._resources[resource] -= amount

    def can_afford(self, cost: Mapping[ResourceType, int]) -> bool:
        for resource, amount in cost.items():
            if self._resources[resource] < amount:
                return False

        return True

    def pay(self, cost: Mapping[ResourceType, int]) -> None:
        if any(amount < 0 for amount in cost.values()):
            raise ValueError("Cost cannot be negative.")

        if not self.can_afford(cost):
            raise ValueError("Not enough resources.")

        for resource, amount in cost.items():
            self.remove(resource, amount)

    def total(self) -> int:
        return sum(self._resources.values())

    def to_dict(self) -> dict[ResourceType, int]:
        return self._resources.copy()

    def copy(self) -> "ResourceInventory":
        inventory = ResourceInventory()
        inventory._resources = self._resources.copy()

        return inventory