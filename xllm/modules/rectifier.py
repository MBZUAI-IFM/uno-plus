"""Full-vocabulary Markov correction and acceptance-confidence heads."""

import hashlib

import torch
from torch import nn


def _init_seeded_parameter(
    parameter: nn.Parameter, *, seed: int, name: str, full_shape=None, rows: slice = slice(None)
) -> None:
    """Seeded N(0, 0.02) init. A row shard of a larger tensor draws the full
    ``full_shape`` tensor and keeps ``rows``, so every TP layout gets the same values."""
    if name.endswith("bias"):
        nn.init.zeros_(parameter)
        return
    param_seed = int.from_bytes(
        hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8],
        "little",
    ) % (2**63 - 1)
    generator = torch.Generator(device="cpu").manual_seed(param_seed)
    value = torch.empty(full_shape or parameter.shape, dtype=torch.float32, device="cpu")
    nn.init.normal_(value, std=0.02, generator=generator)
    with torch.no_grad():
        parameter.copy_(value[rows])


class RectifierHead(nn.Module):
    """Markov correction ``W2(W1[previous token])`` added to the draft logits.

    Under tensor parallelism (``tp_size > 1``) the logits are split over the
    vocabulary, so ``markov_w2`` holds only this rank's contiguous vocabulary
    rows (the ColumnParallelLinear output layer's split) and the correction it
    returns is this rank's logit shard. ``markov_w1`` and ``gate_proj`` are
    replicated; each rank only sees the part of their gradient that flows
    through its own vocabulary rows, so the caller must sum those gradients
    over the TP group (see ``tp_replicated_parameters``). With ``tp_size=1``
    the module is unchanged: the full ``[vocab, rank]`` W2 with the same init.
    """

    def __init__(self, vocab_size, hidden_size, rank=256, head_type="vanilla", seed=42, tp_rank=0, tp_size=1):
        super().__init__()
        if head_type not in ("vanilla", "gated") or rank < 1:
            raise ValueError("Invalid rectifier type or rank")
        if tp_size < 1 or not 0 <= tp_rank < tp_size or vocab_size % tp_size:
            raise ValueError(f"Rectifier vocab {vocab_size} cannot be split over TP size {tp_size}")
        self.head_type = str(head_type)
        self.rank = int(rank)
        self.tp_size = int(tp_size)
        shard = vocab_size // tp_size
        self.markov_w1 = nn.Embedding(vocab_size, self.rank)
        self.markov_w2 = nn.Linear(self.rank, shard, bias=False)
        self.gate_proj = (
            nn.Linear(hidden_size + self.rank, self.rank)
            if self.head_type == "gated"
            else None
        )
        for name, parameter in self.named_parameters():
            if name == "markov_w2.weight":
                _init_seeded_parameter(
                    parameter, seed=seed, name=name, full_shape=(vocab_size, self.rank),
                    rows=slice(tp_rank * shard, (tp_rank + 1) * shard),
                )
            else:
                _init_seeded_parameter(parameter, seed=seed, name=name)

    def tp_replicated_parameters(self):
        """Parameters that are identical on every TP rank (all but ``markov_w2``)."""
        return [p for name, p in self.named_parameters() if name != "markov_w2.weight"]

    def previous_features(self, previous_ids):
        return self.markov_w1(previous_ids.long())

    def forward(self, hidden_states, previous_ids):
        previous = self.previous_features(previous_ids)
        if self.gate_proj is not None:
            features = torch.cat((hidden_states.to(previous.dtype), previous), dim=-1)
            previous = previous * torch.sigmoid(self.gate_proj(features))
        return self.markov_w2(previous)


class AcceptRatePredictor(nn.Module):
    def __init__(self, input_dim, seed=42):
        super().__init__()
        self.proj = nn.Linear(int(input_dim), 1)
        for name, parameter in self.named_parameters():
            _init_seeded_parameter(parameter, seed=seed, name=f"confidence_head.{name}")

    def forward(self, features):
        return self.proj(features).squeeze(-1)
