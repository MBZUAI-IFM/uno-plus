import ast
from pathlib import Path
from typing import Any

import pytest
import torch


def _load_vocab_parallel_kl():
    source_path = (
        Path(__file__).resolve().parents[1]
        / "xllm"
        / "modules"
        / "model_parallel"
        / "kl_divergence.py"
    )
    tree = ast.parse(source_path.read_text())
    wanted = {"_global_log_softmax", "VocabParallelKL", "vocab_parallel_kl"}
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name in wanted
    ]
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "Any": Any,
        "Tensor": torch.Tensor,
        "torch": torch,
        "get_model_parallel_world_size": lambda: 1,
        "get_model_parallel_group": lambda: None,
    }
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace["vocab_parallel_kl"]


@pytest.mark.parametrize("reverse", [False, True])
def test_vocab_parallel_kl_matches_dense_value_and_gradient(reverse):
    vocab_parallel_kl = _load_vocab_parallel_kl()
    torch.manual_seed(7)
    student_data = torch.randn(3, 11, dtype=torch.float64)
    teacher = torch.randn(3, 11, dtype=torch.float64, requires_grad=True)
    loss_weights = torch.tensor([0.3, 1.7, -0.2], dtype=torch.float64)

    student = student_data.clone().requires_grad_(True)
    actual = vocab_parallel_kl(
        student,
        teacher,
        reverse=reverse,
        fp32=False,
    )
    (actual * loss_weights).sum().backward()
    actual_gradient = student.grad.clone()

    reference_student = student_data.clone().requires_grad_(True)
    student_log_probs = reference_student.log_softmax(dim=-1)
    teacher_log_probs = teacher.detach().log_softmax(dim=-1)
    if reverse:
        expected = (
            student_log_probs.exp() * (student_log_probs - teacher_log_probs)
        ).sum(dim=-1)
    else:
        expected = (
            teacher_log_probs.exp() * (teacher_log_probs - student_log_probs)
        ).sum(dim=-1)
    (expected * loss_weights).sum().backward()

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_gradient, reference_student.grad)
    assert teacher.grad is None


def test_vocab_parallel_kl_rejects_mismatched_local_shapes():
    vocab_parallel_kl = _load_vocab_parallel_kl()

    with pytest.raises(ValueError, match="identical local shapes"):
        vocab_parallel_kl(
            torch.randn(2, 5),
            torch.randn(2, 6),
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_vocab_parallel_kl_is_finite_for_extreme_logits(reverse):
    vocab_parallel_kl = _load_vocab_parallel_kl()
    student = torch.tensor(
        [[1000.0, -1000.0, 0.0]],
        requires_grad=True,
    )
    teacher = torch.tensor(
        [[-1000.0, 1000.0, 0.0]],
        requires_grad=True,
    )

    loss = vocab_parallel_kl(
        student,
        teacher,
        reverse=reverse,
        fp32=True,
    )
    loss.sum().backward()

    assert torch.isfinite(loss).all()
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None
