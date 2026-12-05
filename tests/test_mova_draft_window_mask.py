"""Draft-window context trimming in the MoVA block-diffusion mask (blockdiff.draft_window).

The sparse FlexAttention BlockMask (candidate kv tiles, full-tile classification, mask_mod)
must reproduce the dense reference rule exactly, for W=0 (original rule) and W>0.
"""

import pytest
import torch

from trainers.mova import train_mova_xllm_lora_sharded as base


def _original_dense(prompt_lens, answer_lens, block_size, total_len):
    """The pre-window rule, copied verbatim, for the W=0 regression check."""
    bsz = prompt_lens.shape[0]
    q = torch.arange(total_len).view(1, total_len, 1)
    k = torch.arange(total_len).view(1, 1, total_len)
    n0 = prompt_lens.view(bsz, 1, 1)
    n1 = n0 + answer_lens.view(bsz, 1, 1)
    n2 = n0 + 2 * answer_lens.view(bsz, 1, 1)
    q_prompt, q_noisy = q < n0, (q >= n0) & (q < n1)
    q_clean, q_pad = (q >= n1) & (q < n2), q >= n2
    k_prompt, k_noisy, k_clean = k < n0, (k >= n0) & (k < n1), (k >= n1) & (k < n2)
    aq, aqc, ak, akc = q - n0, q - n1, k - n0, k - n1
    noisy = k_prompt | (k_clean & ((akc // block_size) < (aq // block_size))) | (
        k_noisy & ((ak // block_size) == (aq // block_size)) & (ak <= aq))
    return ((q_prompt & k_prompt & (k <= q)) | (q_noisy & noisy)
            | (q_clean & (k_prompt | (k_clean & (akc <= aqc)))) | (q_pad & (k == q)))


def _expand(block_mask, bsz, q_len, kv_len, tile):
    """Token-level visibility a BlockMask encodes (full tiles all-true, partial tiles via mask_mod)."""
    out = torch.zeros(bsz, q_len, kv_len, dtype=torch.bool)
    num = block_mask.kv_num_blocks.cpu()
    idx = block_mask.kv_indices.cpu()
    full_num = block_mask.full_kv_num_blocks.cpu() if block_mask.full_kv_num_blocks is not None else None
    full_idx = block_mask.full_kv_indices.cpu() if block_mask.full_kv_indices is not None else None
    for b in range(bsz):
        for qb in range(num.shape[2]):
            qs, qe = qb * tile, min((qb + 1) * tile, q_len)
            for kb in idx[b, 0, qb, : num[b, 0, qb]].tolist():
                ks, ke = kb * tile, min((kb + 1) * tile, kv_len)
                qi, ki = torch.meshgrid(torch.arange(qs, qe), torch.arange(ks, ke), indexing="ij")
                bi = torch.full_like(qi, b)
                out[b, qs:qe, ks:ke] |= block_mask.mask_mod(bi, torch.zeros_like(bi), qi, ki).bool()
            if full_num is not None:
                for kb in full_idx[b, 0, qb, : full_num[b, 0, qb]].tolist():
                    ks, ke = kb * tile, min((kb + 1) * tile, kv_len)
                    out[b, qs:qe, ks:ke] = True
    return out


LAYOUTS = [
    # (prompt_lens, answer_lens, total_len): multi-span full-sequence (prompt 0) and prompt>0 rows.
    ([0, 0, 0], [96, 61, 37], 192),
    ([7, 0, 21], [40, 70, 33], 160),
]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("block_size", [2, 4, 8])
@pytest.mark.parametrize("window", [0, 1, 5, 17, 40, 1000])
@pytest.mark.parametrize("separate_full", [False, True])
@pytest.mark.parametrize("hybrid_split", [False, True])
def test_sparse_mask_matches_dense(layout, block_size, window, separate_full, hybrid_split):
    prompt, answer, total = layout
    prompt_lens, answer_lens = torch.tensor(prompt), torch.tensor(answer)
    tile = 16
    dense = base.build_dense_block_diff_mask(prompt_lens, answer_lens, block_size, total, "cpu",
                                             draft_window=window) == 0
    if window == 0:
        assert torch.equal(dense, _original_dense(prompt_lens, answer_lens, block_size, total))
    q_len = total
    if hybrid_split:  # noisy-query rows only, as the hybrid Flash+Flex path builds it
        q_len = max(p + a for p, a in zip(prompt, answer))
        q_len = (q_len + tile - 1) // tile * tile
    mask = base.build_block_diff_mask(prompt_lens, answer_lens, block_size, total, len(prompt), "cpu",
                                      sparse=True, q_start=0, q_len=q_len, kv_start=0, kv_len=total,
                                      flex_tile=tile, separate_full_blocks=separate_full,
                                      draft_window=window)
    got = _expand(mask, len(prompt), q_len, total, tile)
    assert torch.equal(got, dense[:, :q_len, :]), (layout, block_size, window)


def test_window_trims_only_noisy_to_clean_and_prompt():
    prompt_lens, answer_lens, total = torch.tensor([5]), torch.tensor([60]), 130
    full = base.build_dense_block_diff_mask(prompt_lens, answer_lens, 4, total, "cpu") == 0
    win = base.build_dense_block_diff_mask(prompt_lens, answer_lens, 4, total, "cpu", draft_window=10) == 0
    n0, n1, n2 = 5, 65, 125
    # Prompt, clean and pad queries are untouched; noisy-to-noisy is untouched.
    assert torch.equal(full[:, :n0], win[:, :n0]) and torch.equal(full[:, n1:], win[:, n1:])
    assert torch.equal(full[:, n0:n1, n0:n1], win[:, n0:n1, n0:n1])
    # A noisy query at answer offset 40 (position 45) sees clean offsets 30..39 and no prompt key.
    q = n0 + 40
    clean_visible = win[0, q, n1:n2].nonzero().flatten().tolist()
    assert clean_visible == list(range(30, 40))
    assert not win[0, q, :n0].any()
    assert win.sum() < full.sum()
