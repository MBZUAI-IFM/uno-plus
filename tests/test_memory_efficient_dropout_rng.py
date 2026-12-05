import torch

from xllm.modules.fused_ops.memory_efficient_dropout import (
    memory_efficient_dropout,
    memory_efficient_dropout_with_rng_state,
)


def _noise_from_state(x: torch.Tensor, p: float, rng_state: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator(device=x.device)
    generator.set_state(rng_state)
    return torch.empty_like(x).bernoulli_(1 - p, generator=generator).div_(1 - p)


def test_explicit_rng_state_dropout_replays_forward_and_backward_without_global_rng_side_effects():
    torch.manual_seed(17)
    x = torch.randn(8, 16, dtype=torch.double, requires_grad=True)
    grad = torch.randn_like(x)
    generator = torch.Generator(device=x.device)
    generator.manual_seed(123456)
    rng_state = generator.get_state()
    expected_noise = _noise_from_state(x, 0.25, rng_state)

    global_rng_before = torch.get_rng_state().clone()
    output = memory_efficient_dropout_with_rng_state(x, 0.25, True, rng_state)
    global_rng_after_forward = torch.get_rng_state().clone()
    (output * grad).sum().backward()
    global_rng_after_backward = torch.get_rng_state().clone()

    torch.testing.assert_close(output, x.detach() * expected_noise)
    torch.testing.assert_close(x.grad, grad * expected_noise)
    torch.testing.assert_close(global_rng_after_forward, global_rng_before)
    torch.testing.assert_close(global_rng_after_backward, global_rng_before)

    replay = memory_efficient_dropout_with_rng_state(
        x.detach(),
        0.25,
        True,
        rng_state,
    )
    torch.testing.assert_close(replay, output.detach(), rtol=0.0, atol=0.0)


def test_native_memory_efficient_dropout_replays_its_local_mask_in_backward():
    torch.manual_seed(29)
    x = torch.randn(4, 32, dtype=torch.double, requires_grad=True)
    grad = torch.randn_like(x)
    rng_state = torch.get_rng_state().clone()
    expected_noise = _noise_from_state(x, 0.4, rng_state)

    output = memory_efficient_dropout(x, 0.4, True)
    rng_after_forward = torch.get_rng_state().clone()
    (output * grad).sum().backward()

    torch.testing.assert_close(output, x.detach() * expected_noise)
    torch.testing.assert_close(x.grad, grad * expected_noise)
    torch.testing.assert_close(torch.get_rng_state(), rng_after_forward)


if __name__ == "__main__":
    test_explicit_rng_state_dropout_replays_forward_and_backward_without_global_rng_side_effects()
    test_native_memory_efficient_dropout_replays_its_local_mask_in_backward()
    print("PASS memory-efficient dropout RNG tests")
