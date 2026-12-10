import torch

from catan_rl.training.networks.action_masking import (
    mask_logits,
)


def test_legal_logits_unchanged():
    logits = torch.tensor([1.0, 2.0, 3.0])
    mask = torch.tensor([1, 0, 1])

    result = mask_logits(logits, mask)

    assert result[0] == 1.0
    assert result[2] == 3.0


def test_illegal_action_probability_is_zero():
    logits = torch.tensor([1.0, 2.0, 3.0])
    mask = torch.tensor([1, 0, 1])

    result = mask_logits(logits, mask)

    probabilities = torch.softmax(result, dim=-1)

    assert probabilities[1] == 0.0


def test_single_legal_action():
    logits = torch.tensor([1.0, 2.0, 3.0])
    mask = torch.tensor([0, 1, 0])

    result = mask_logits(logits, mask)

    probabilities = torch.softmax(result, dim=-1)

    assert probabilities[1] == 1.0


def test_batch_masking():
    logits = torch.tensor([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
    ])

    mask = torch.tensor([
        [1, 0, 1],
        [0, 1, 0],
    ])

    result = mask_logits(logits, mask)

    probabilities = torch.softmax(result, dim=-1)

    assert probabilities[0, 1] == 0.0
    assert probabilities[1, 0] == 0.0
    assert probabilities[1, 1] == 1.0
    assert probabilities[1, 2] == 0.0


def test_gradient_propagation():
    logits = torch.tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )

    mask = torch.tensor([1, 0, 1])

    result = mask_logits(logits, mask)

    probabilities = torch.softmax(result, dim=-1)

    loss = -torch.log(probabilities[0])

    loss.backward()

    assert logits.grad is not None
    assert logits.grad[1] == 0.0
    assert logits.grad[0] != 0.0
    assert logits.grad[2] != 0.0