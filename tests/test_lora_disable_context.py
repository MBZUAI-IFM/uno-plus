import copy

import torch
from torch import nn

from xllm.lora import apply_lora, disable_lora, lora_mask


class TinyHiddenModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.output = nn.Linear(4, 3, bias=False)

    def forward(self, x):
        hidden = self.proj(x)
        return hidden, self.output(hidden)


def _make_lora_model(base):
    model = copy.deepcopy(base)
    apply_lora(
        model,
        rank=2,
        alpha=2.0,
        dropout=0.0,
        target_modules="proj,output",
        freeze_base=False,
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_a" in name:
                param.fill_(0.25)
            elif "lora_b" in name:
                param.fill_(0.5)
    return model


def test_disable_lora_matches_base_hidden_and_logits():
    torch.manual_seed(0)
    base = TinyHiddenModel()
    lora = _make_lora_model(base)
    x = torch.randn(2, 3, 4)

    base_hidden, base_logits = base(x)
    lora_hidden, lora_logits = lora(x)
    with disable_lora(lora):
        disabled_hidden, disabled_logits = lora(x)
    restored_hidden, restored_logits = lora(x)

    torch.testing.assert_close(disabled_hidden, base_hidden)
    torch.testing.assert_close(disabled_logits, base_logits)
    assert not torch.allclose(lora_hidden, base_hidden)
    assert not torch.allclose(lora_logits, base_logits)
    torch.testing.assert_close(restored_hidden, lora_hidden)
    torch.testing.assert_close(restored_logits, lora_logits)


def test_disable_lora_restores_state_after_exception():
    torch.manual_seed(1)
    base = TinyHiddenModel()
    lora = _make_lora_model(base)
    x = torch.randn(1, 2, 4)
    expected_hidden, expected_logits = lora(x)

    try:
        with disable_lora(lora):
            raise RuntimeError("expected")
    except RuntimeError:
        pass

    restored_hidden, restored_logits = lora(x)
    torch.testing.assert_close(restored_hidden, expected_hidden)
    torch.testing.assert_close(restored_logits, expected_logits)


def test_lora_mask_applies_lora_delta_per_token_and_restores_state():
    torch.manual_seed(2)
    base = TinyHiddenModel()
    lora = _make_lora_model(base)
    x = torch.randn(1, 4, 4)
    mask = torch.tensor([[True, False, True, False]])

    base_hidden, base_logits = base(x)
    lora_hidden, lora_logits = lora(x)
    with lora_mask(lora, mask):
        masked_hidden, masked_logits = lora(x)
    restored_hidden, restored_logits = lora(x)

    torch.testing.assert_close(masked_hidden[:, 0], lora_hidden[:, 0])
    torch.testing.assert_close(masked_hidden[:, 1], base_hidden[:, 1])
    torch.testing.assert_close(masked_hidden[:, 2], lora_hidden[:, 2])
    torch.testing.assert_close(masked_hidden[:, 3], base_hidden[:, 3])
    torch.testing.assert_close(masked_logits[:, 0], lora_logits[:, 0])
    torch.testing.assert_close(masked_logits[:, 1], base_logits[:, 1])
    torch.testing.assert_close(masked_logits[:, 2], lora_logits[:, 2])
    torch.testing.assert_close(masked_logits[:, 3], base_logits[:, 3])
    torch.testing.assert_close(restored_hidden, lora_hidden)
    torch.testing.assert_close(restored_logits, lora_logits)
