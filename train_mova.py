#!/usr/bin/env python3
"""Train a block-diffusion LoRA adapter on K2-Horizon-MoVA-36B-A4B.

The trainer is ``xllm/training/mova.py``; this is its command-line entry point.
Launch it through ``scripts/mova-36b/train.sh``.
"""

from xllm.training.mova import cli_main

if __name__ == "__main__":
    cli_main()
