import pytest

from catan_rl.game_core.enums import ResourceType
from catan_rl.game_core.economy.resources import ResourceInventory
from catan_rl.game_core.economy.building_costs import BuildingCosts


def test_empty_inventory():
    inventory = ResourceInventory()

    assert inventory.total() == 0

    for resource in ResourceType:
        assert inventory.get(resource) == 0


def test_add_and_remove():
    inventory = ResourceInventory()

    inventory.add(ResourceType.WOOD, 5)
    inventory.remove(ResourceType.WOOD, 2)

    assert inventory.get(ResourceType.WOOD) == 3
    assert inventory.total() == 3


def test_invalid_operations():
    inventory = ResourceInventory()

    with pytest.raises(ValueError):
        inventory.remove(ResourceType.WOOD, 1)

    with pytest.raises(ValueError):
        inventory.add(ResourceType.WOOD, -1)

    with pytest.raises(ValueError):
        inventory.remove(ResourceType.WOOD, -1)

    assert inventory.total() == 0


def test_pay_building_cost():
    inventory = ResourceInventory()

    inventory.add(ResourceType.WOOD, 2)
    inventory.add(ResourceType.BRICK, 1)

    assert inventory.can_afford(BuildingCosts.ROAD)

    inventory.pay(BuildingCosts.ROAD)

    assert inventory.get(ResourceType.WOOD) == 1
    assert inventory.get(ResourceType.BRICK) == 0
    assert not inventory.can_afford(BuildingCosts.ROAD)


def test_failed_payment_does_not_change_inventory():
    inventory = ResourceInventory()
    inventory.add(ResourceType.WOOD, 2)

    before = inventory.to_dict()

    with pytest.raises(ValueError):
        inventory.pay(BuildingCosts.ROAD)

    assert inventory.to_dict() == before

