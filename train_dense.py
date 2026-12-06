#!/usr/bin/env python3
"""Train a block-diffusion LoRA adapter on a dense K2-Horizon base (0.9B, 3.7B, 7B).

The trainer is ``xllm/training/dense.py``; this is its command-line entry point.
Launch it through ``scripts/k2h-0.9b/train.sh``, ``scripts/k2h-3.7b/train.sh`` or
``scripts/k2h-7b/train.sh``.
"""

from xllm.training.dense import cli_main

if __name__ == "__main__":
    cli_main()
