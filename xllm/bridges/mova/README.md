# DCP -> HuggingFace export

Turning a trained xLLM sharded DCP checkpoint into a merged HuggingFace
checkpoint the serving engine can load. This is the step between training
(`train_mova.py`) and serving with [`sglang/`](/sglang).


| file | what it does |
| --- | --- |
| `export_mova_dcp_to_hf.py` | the exporter. MoVA only -- it is the exact inverse of `xllm/bridges/mova/convert_hf_mova_to_xllm.py`, undoing that tool's TP splits, `unpermute_qk`, `gain - 1` norm storage and expert ordering, and merging the sharded LoRA. `--only-verify` re-checks an existing export element-wise. |
| [`scripts/export/export_mova.sbatch`](/scripts/export/export_mova.sbatch) | runs the exporter on a CPU node (`CKPT=... OUT=... SOURCE_HF_DIR=... sbatch scripts/export/export_mova.sbatch`). Host-RAM heavy, one layer at a time, so `--mem=0`. |
| `export_selftest.py` | unit-level self-test of the exporter's shape detection and its four must-not-be-silent failure modes, on synthetic objects. Runs in a second. Two checks need a model-only checkpoint in `MOVA_BASE_MODEL_DIR` and are skipped without one. |
| `hf_smoke.py` | builds a tiny random K2-Horizon from a checkpoint's bundled `trust_remote_code` files and checks import, prefill, cached continuation and cache trimming under the *installed* transformers. Point it at a checkpoint with `MOVA_SOURCE_HF_DIR`. |

The exports carry the model's own `configuration_k2_horizon.py` /
`modeling_k2_horizon.py`, which are written against **transformers 5.x**; the
training environment pins 4.57.3, where `PreTrainedConfig` does not exist. Use
the serving environment for anything that calls `from_pretrained`.
