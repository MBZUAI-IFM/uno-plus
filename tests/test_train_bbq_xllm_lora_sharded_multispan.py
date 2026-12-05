from types import SimpleNamespace

import torch

from trainers.dense import train_bbq_xllm_lora_sharded as base
from trainers.dense.train_bbq_xllm_lora_sharded_multispan import (
    build_full_sequence_multispan_batch,
)


IGNORE_INDEX = -100


def _config():
    return SimpleNamespace(noise="masking", mask_token_id=7)


def test_multispan_full_sequence_noise_and_loss_routing():
    # Two disjoint assistant spans at [1, 3) and [5, 7), separated by
    # clean user/tool context at [3, 5).
    # xLLM uses -1 padding when the tokenizer has no pad token.  The full
    # sequence builder must make that embedding input valid without supervising it.
    input_ids = torch.tensor([[10, 20, 21, 30, 31, 40, 41, -1]])
    labels = torch.tensor(
        [[IGNORE_INDEX, 20, 21, IGNORE_INDEX, IGNORE_INDEX, 40, 41, IGNORE_INDEX]]
    )

    packed = build_full_sequence_multispan_batch(
        input_ids,
        labels,
        _config(),
        vocab_size=100,
        pad_multiple=1,
    )

    assert packed["total_len"] == 14
    torch.testing.assert_close(
        packed["concat_ids"][0],
        torch.tensor([10, 7, 7, 30, 31, 7, 7, 10, 20, 21, 30, 31, 40, 41]),
    )
    torch.testing.assert_close(
        packed["position_ids"][0],
        torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6]),
    )
    torch.testing.assert_close(
        packed["lora_mask"][0],
        torch.tensor(
            [False, True, True, False, False, True, True] + [False] * 7
        ),
    )
    torch.testing.assert_close(packed["kl_noisy_flat"], torch.tensor([1, 2, 5, 6]))
    torch.testing.assert_close(packed["kl_clean_flat"], torch.tensor([8, 9, 12, 13]))
    torch.testing.assert_close(packed["kl_answer_pos"], torch.tensor([1, 2, 5, 6]))
    torch.testing.assert_close(
        packed["ce_targets"], torch.tensor([21, IGNORE_INDEX, 41, IGNORE_INDEX])
    )
    torch.testing.assert_close(packed["target_span_counts"], torch.tensor([2]))
    torch.testing.assert_close(packed["valid_sequence_lengths"], torch.tensor([7]))


def test_existing_attention_rule_blocks_clean_target_leakage_for_multispan():
    sequence_len = 8
    block_size = 2
    mask = base.build_dense_block_diff_mask(
        prompt_lens=torch.tensor([0]),
        answer_lens=torch.tensor([sequence_len]),
        block_size=block_size,
        total_len=2 * sequence_len,
        device=torch.device("cpu"),
    )[0]

    # Noisy A1 at original position 1 cannot see its clean copy or future clean tokens.
    assert torch.isneginf(mask[1, sequence_len + 1])
    assert torch.isneginf(mask[1, sequence_len + 5])

    # Noisy A2 at position 5 may see clean A1 from an earlier block.
    assert mask[5, sequence_len + 1].item() == 0.0
    # It cannot see its own clean copy, which is in the current block.
    assert torch.isneginf(mask[5, sequence_len + 5])
    # Clean user/tool context at noisy-copy position 4 remains causally visible.
    assert mask[5, 4].item() == 0.0
    # Future noisy tokens remain hidden.
    assert torch.isneginf(mask[5, 6])


def test_single_span_still_uses_the_full_sequence_layout():
    input_ids = torch.tensor([[10, 11, 20, 21]])
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 20, 21]])

    packed = build_full_sequence_multispan_batch(
        input_ids,
        labels,
        _config(),
        vocab_size=100,
        pad_multiple=1,
    )

    torch.testing.assert_close(
        packed["concat_ids"][0], torch.tensor([10, 11, 7, 7, 10, 11, 20, 21])
    )
    torch.testing.assert_close(packed["target_span_counts"], torch.tensor([1]))


def test_rows_are_duplicated_before_batch_padding():
    input_ids = torch.tensor(
        [
            [10, 20, 21, -1, -1],
            [11, 30, 31, 32, 33],
        ]
    )
    labels = torch.tensor(
        [
            [IGNORE_INDEX, 20, 21, IGNORE_INDEX, IGNORE_INDEX],
            [IGNORE_INDEX, IGNORE_INDEX, 31, 32, 33],
        ]
    )

    packed = build_full_sequence_multispan_batch(
        input_ids,
        labels,
        _config(),
        vocab_size=100,
        pad_multiple=4,
    )

    # Valid lengths are 3 and 5.  Duplicate first, then pad the batch from
    # max(2 * 3, 2 * 5) = 10 to the next multiple of four, which is 12.
    assert packed["total_len"] == 12
    torch.testing.assert_close(packed["valid_sequence_lengths"], torch.tensor([3, 5]))
    torch.testing.assert_close(packed["answer_lens"], torch.tensor([3, 5]))
    torch.testing.assert_close(
        packed["concat_ids"][0],
        torch.tensor([10, 7, 7, 10, 20, 21, 0, 0, 0, 0, 0, 0]),
    )
    torch.testing.assert_close(
        packed["position_ids"][0],
        torch.tensor([0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0, 0]),
    )
    torch.testing.assert_close(packed["kl_noisy_flat"], torch.tensor([1, 2, 14, 15, 16]))
    torch.testing.assert_close(packed["kl_clean_flat"], torch.tensor([4, 5, 19, 20, 21]))


def test_negative_padding_must_be_a_trailing_suffix():
    input_ids = torch.tensor([[10, -1, 20]])
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 20]])

    try:
        build_full_sequence_multispan_batch(
            input_ids,
            labels,
            _config(),
            vocab_size=100,
            pad_multiple=1,
        )
    except ValueError as error:
        assert "trailing suffix" in str(error)
    else:
        raise AssertionError("Expected non-trailing negative input ids to be rejected")
