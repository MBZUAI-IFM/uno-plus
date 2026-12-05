import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
import torch.nn.functional as F
from torch import nn

from trainers.mova import train_mova_xllm_lora_sharded_multispan as multi
import xllm.lora_sharded as lora_sharded
import xllm.modules.multihead_attention as attention_module
from xllm.data.iterator.mova_arrow import MoVAArrowIterator


class MoVADataTests(unittest.TestCase):
    def test_arrow_rows_resume_without_repeat(self):
        with tempfile.TemporaryDirectory() as root:
            rows = pa.record_batch({
                "input_ids": [[10, 11, 12], [20, 21], [30, 31, 32], [40, 41]],
                "labels": [[-100, 11, 12], [-100, 21], [-100, 31, 32], [-100, 41]],
            })
            with (Path(root) / "part.arrow").open("wb") as handle:
                with ipc.new_stream(handle, rows.schema) as writer:
                    writer.write_batch(rows)
            first = MoVAArrowIterator(root, 1, 8, 100, rank=0, world_size=2)
            second = MoVAArrowIterator(root, 1, 8, 100, rank=1, world_size=2)
            self.assertEqual(int(next(first).x[0, 0]), 10)
            self.assertEqual(int(next(second).x[0, 0]), 20)
            position = first.get_position()
            expected = next(first)
            resumed = MoVAArrowIterator(root, 1, 8, 100, rank=0, world_size=2)
            resumed.set_position(position)
            actual = next(resumed)
            np.testing.assert_array_equal(actual.x, expected.x)
            np.testing.assert_array_equal(actual.y, expected.y)
            self.assertTrue(np.all(actual.x[0, 3:] == -1))
            self.assertTrue(np.all(actual.y[0, 3:] == -100))

    def test_multispan_labels_drive_lora_mask(self):
        x = torch.tensor([[3, 4, 5, -1], [6, 7, 8, 9]])
        y = torch.tensor([[-100, 4, 5, -100], [-100, 7, -100, 9]])
        self.assertIs(multi.arrow_input_aligned_labels(x, y, None), y)
        cfg = SimpleNamespace(
            block_size=2, previous_block_size=0, noise="uniform",
            fixed_padded_seq_len=128,
        )
        packed = multi.build_full_sequence_multispan_batch(
            x, y, cfg, 100, pad_multiple=128,
        )
        self.assertEqual(packed["total_len"], 256)
        self.assertEqual(packed["answer_lens"].tolist(), [3, 4])
        self.assertEqual(packed["target_span_counts"].tolist(), [1, 2])
        torch.testing.assert_close(packed["lora_mask"][:, :4], y != -100)


class MoVAAttentionTests(unittest.TestCase):
    def test_ragged_hybrid_matches_full_block_mask_forward_backward(self):
        lengths = (71, 128)
        total_len, split_len = 512, 256
        prompt = torch.zeros(len(lengths), dtype=torch.long)
        answer = torch.tensor(lengths)
        full_mask = multi.base.build_block_diff_mask(
            prompt, answer, 8, total_len, len(lengths), torch.device("cpu")
        )
        noisy_mask = multi.base.build_block_diff_mask(
            prompt, answer, 8, total_len, len(lengths), torch.device("cpu"),
            q_len=split_len,
        )
        hybrid_mask = attention_module.HybridFlashFlexMask(
            noisy_mask, split_len, row_lengths=lengths,
        )

        def causal_flash(q, k, v, *args):
            return F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                is_causal=True, enable_gqa=True,
            ).transpose(1, 2)

        torch.manual_seed(42)
        qkv = [torch.randn(len(lengths), total_len, d, requires_grad=True)
               for d in (8, 4, 4)]
        copies = [tensor.detach().clone().requires_grad_(True) for tensor in qkv]
        attention = attention_module._InnerAttention(2, 1, 4, 0, 0.0, "flash").eval()
        with patch.object(attention_module, "get_context_parallel_rank", return_value=0), \
             patch.object(attention_module, "gather_copy_context_parallel_region", side_effect=lambda x, dim=1: x), \
             patch.object(attention_module, "flash_attention", side_effect=causal_flash), \
             patch.object(attention_module, "_run_flex_attention", side_effect=attention_module.flex_attention):
            full, _ = attention(*qkv, None, None, None, block_mask=full_mask)
            hybrid, _ = attention(*copies, None, None, None, block_mask=hybrid_mask)
            torch.testing.assert_close(hybrid, full, atol=2e-5, rtol=2e-5)
            gradient = torch.randn_like(full)
            full.backward(gradient)
            hybrid.backward(gradient)
        for actual, expected in zip(copies, qkv):
            torch.testing.assert_close(actual.grad, expected.grad, atol=3e-5, rtol=3e-5)


class MoVALoRATests(unittest.TestCase):
    def test_grouped_value_mask_dense_and_sparse_match(self):
        class GroupRowParallelLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.in_features = 3
                self.out_features = 2
                self.num_groups = 2
                self.input_is_parallel = True
                self.parallel_output = True
                self.backend = "torch"
                self.weight = nn.Parameter(torch.randn(2, 2, 3))

            def forward(self, x, sizes):
                return torch.cat([
                    F.linear(part, weight)
                    for part, weight in zip(x.split(sizes), self.weight)
                ])

        with patch.dict(os.environ, {"MOVA_LORA_GROUPED_BACKEND": "padded"}), \
             patch.object(lora_sharded, "get_model_parallel_world_size", return_value=1), \
             patch.object(lora_sharded, "get_model_parallel_rank", return_value=0), \
             patch.object(lora_sharded, "reduce_from_model_parallel_region", side_effect=lambda x: x), \
             patch.object(lora_sharded, "scatter_to_model_parallel_region", side_effect=lambda x: x):
            base = GroupRowParallelLinear()
            adapter = lora_sharded.ShardedLoRAGroupRowParallelLinear(
                base, rank=2, alpha=2.0, dropout=0.0,
            )
            with torch.no_grad():
                adapter.lora_a.fill_(0.5)
                adapter.lora_b.fill_(0.25)
            mask = torch.tensor([True, False, True, False])
            x = torch.randn(4, 3)
            dense_input = x.clone().requires_grad_(True)
            sparse_input = x.clone().requires_grad_(True)
            gradient = torch.randn(4, 2)
            dense = adapter(dense_input, [2, 2], routed_lora_mask=mask)
            torch.testing.assert_close(
                dense[~mask], base(dense_input, [2, 2])[~mask]
            )
            dense.backward(gradient)
            dense_grads = {
                name: parameter.grad.detach().clone()
                for name, parameter in adapter.named_parameters()
            }
            adapter.zero_grad(set_to_none=True)
            adapter.sparse_mask_compute = True
            sparse = adapter(
                sparse_input, [2, 2], routed_lora_mask=mask,
                active_group_sizes=[1, 1],
            )
            sparse.backward(gradient)
            torch.testing.assert_close(sparse, dense)
            torch.testing.assert_close(sparse_input.grad, dense_input.grad)
            for name, parameter in adapter.named_parameters():
                torch.testing.assert_close(parameter.grad, dense_grads[name])

    def test_grouped_value_lora_backend_default(self):
        class GroupRowParallelLinear(nn.Module):
            def __init__(self, backend):
                super().__init__()
                self.in_features = 3
                self.out_features = 2
                self.num_groups = 2
                self.input_is_parallel = True
                self.parallel_output = True
                self.backend = backend
                self.weight = nn.Parameter(torch.zeros(2, 2, 3))

        # Unset: a TE base gets torch._grouped_mm; other base backends are kept;
        # the env var still forces any backend.
        cases = [
            ("", "te", "torch"),
            ("", "torch", "torch"),
            ("", "sequential", "sequential"),
            ("", "nested", "nested"),
            ("te", "te", "te"),
            ("padded", "te", "padded"),
        ]
        for env, base_backend, expected in cases:
            with self.subTest(env=env, base=base_backend), \
                 patch.dict(os.environ, {"MOVA_LORA_GROUPED_BACKEND": env}), \
                 patch.object(lora_sharded, "get_model_parallel_world_size", return_value=1), \
                 patch.object(lora_sharded, "get_model_parallel_rank", return_value=0):
                adapter = lora_sharded.ShardedLoRAGroupRowParallelLinear(
                    GroupRowParallelLinear(base_backend), rank=2, alpha=2.0, dropout=0.0,
                )
                self.assertEqual(adapter.lora_backend, expected)

if __name__ == "__main__":
    unittest.main()
