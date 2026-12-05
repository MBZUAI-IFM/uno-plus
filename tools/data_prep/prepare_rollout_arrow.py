"""
Convert mid3 teacher rollout JSONL files to pyarrow IPC shards for ArrowIterator.

For each domain (math / logic / coding):
  - Keeps only correct rollouts with finish_reason != "length"
  - Correctness:
      math   — extract last \\boxed{...}, string-match to label
      logic  — extract <answer>...</answer>, compare to label (ast.literal_eval)
      coding — extract last ```python``` block, execute label's check() in subprocess
  - Tokenizes with apply_chat_template; prompt tokens get label=-100
  - Truncates to seq_len
  - Writes arrow shards under out_dir/<domain>/

Usage:
    python tools/data_prep/prepare_rollout_arrow.py \
        --tokenizer_dir "$TOKENIZER_DIR" \
        --out_dir "$ARROW_OUT_DIR" \
        --domain math \
        --source_file "$MATH_ROLLOUT_FILE" \
        --seq_len 16384 \
        --rows_per_shard 5000 \
        --num_proc 16
"""
import os
import re
import ast
import json
import fire
import subprocess
import tempfile
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
from multiprocessing import Pool
from transformers import AutoTokenizer

IGNORE_INDEX = -100
CODE_EXEC_TIMEOUT = 10  # seconds per coding rollout

ROLLOUT_FILE_ENVS = {
    "math": "MATH_ROLLOUT_FILE",
    "logic": "LOGIC_ROLLOUT_FILE",
    "coding": "CODING_ROLLOUT_FILE",
}

_TOK = None


def _init_worker(tokenizer_dir):
    global _TOK
    _TOK = AutoTokenizer.from_pretrained(tokenizer_dir)


# ------------------------------------------------------------------
# Correctness checking
# ------------------------------------------------------------------

def _extract_math_answer(text):
    matches = re.findall(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}', text)
    return matches[-1].strip() if matches else None


def _extract_logic_answer(text):
    m = re.search(r'<answer>\s*(.*?)\s*</answer>', text, re.DOTALL)
    return m.group(1).strip() if m else None


def _extract_code(text):
    """Extract last ```python...``` block from rollout text."""
    blocks = re.findall(r'```python\n(.*?)```', text, re.DOTALL)
    return blocks[-1].strip() if blocks else None


def _check_coding(rollout_text, label_str, prefix):
    """Execute the generated code against label's check() function. Returns bool."""
    code = _extract_code(rollout_text)
    if code is None:
        return False
    try:
        label = json.loads(label_str)
        check_fn = label.get("functional", "")
    except Exception:
        return False
    if not check_fn:
        return False

    script = f"{prefix}\n\n{code}\n\n{check_fn}\n"
    try:
        result = subprocess.run(
            ["python3", "-c", script],
            timeout=CODE_EXEC_TIMEOUT,
            capture_output=True,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, Exception):
        return False


def _is_correct(domain, rollout_text, label, finish_reason, metadata):
    if finish_reason == "length":
        return False
    if domain == "math":
        pred = _extract_math_answer(rollout_text)
        return pred is not None and pred.strip() == str(label).strip()
    elif domain == "logic":
        pred = _extract_logic_answer(rollout_text)
        if pred is None:
            return False
        try:
            return ast.literal_eval(pred) == label
        except Exception:
            return pred.strip() == str(label).strip()
    elif domain == "coding":
        prefix = metadata.get("prefix", "")
        return _check_coding(rollout_text, label, prefix)
    return False


# ------------------------------------------------------------------
# Tokenization
# ------------------------------------------------------------------

def _encode(prompt_msgs, rollout_text, seq_len):
    """Returns (input_ids, labels) truncated to seq_len, or None on error."""
    full_msgs = list(prompt_msgs) + [{"role": "assistant", "content": rollout_text}]
    try:
        prompt_ids = _TOK.apply_chat_template(
            prompt_msgs, tokenize=True, add_generation_prompt=True)
        full_ids = _TOK.apply_chat_template(
            full_msgs, tokenize=True, add_generation_prompt=False)
    except Exception:
        return None
    if len(full_ids) <= len(prompt_ids):
        return None
    p = len(prompt_ids)
    labels = [IGNORE_INDEX] * p + list(full_ids[p:])
    return full_ids[:seq_len], labels[:seq_len]


# ------------------------------------------------------------------
# Per-line worker
# ------------------------------------------------------------------

def _process_line(args):
    line, domain, seq_len = args
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return []
    label = obj.get("label")
    prompt_msgs = obj.get("prompt", [])
    metadata = obj.get("metadata", {})
    results = []
    for r in obj.get("rollouts", []):
        if not _is_correct(domain, r["text"], label, r["finish_reason"], metadata):
            continue
        enc = _encode(prompt_msgs, r["text"], seq_len)
        if enc is None:
            continue
        results.append(enc)
    return results


# ------------------------------------------------------------------
# Shard writer
# ------------------------------------------------------------------

def _write_shard(rows, out_path):
    ii = [np.asarray(ids, dtype=np.int32) for ids, _ in rows]
    ll = [np.asarray(lbl, dtype=np.int64) for _, lbl in rows]
    am = [np.ones(len(ids), dtype=np.int8) for ids, _ in rows]
    table = pa.table({
        "input_ids":      pa.array(ii, type=pa.list_(pa.int32())),
        "labels":         pa.array(ll, type=pa.list_(pa.int64())),
        "attention_mask": pa.array(am, type=pa.list_(pa.int8())),
    })
    tmp = out_path + ".tmp"
    with pa.OSFile(tmp, "wb") as sink:
        with ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    os.rename(tmp, out_path)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main(
    tokenizer_dir: str,
    out_dir: str,
    domain: str,                  # "math", "logic", or "coding"
    source_file: str = None,
    seq_len: int = 16384,
    rows_per_shard: int = 5000,
    num_proc: int = 16,
):
    assert domain in ROLLOUT_FILE_ENVS, f"domain must be one of {list(ROLLOUT_FILE_ENVS.keys())}"
    if source_file is None:
        source_file = os.environ.get(ROLLOUT_FILE_ENVS[domain])
    if not source_file:
        raise ValueError(
            f"Set source_file or {ROLLOUT_FILE_ENVS[domain]} for domain={domain}"
        )
    os.makedirs(out_dir, exist_ok=True)

    for domain, fpath in {domain: source_file}.items():
        domain_dir = os.path.join(out_dir, domain)
        os.makedirs(domain_dir, exist_ok=True)
        print(f"\n=== {domain.upper()} -> {domain_dir} ===", flush=True)

        with open(fpath) as f:
            lines = f.readlines()
        print(f"  {len(lines):,} lines loaded", flush=True)

        args = [(line, domain, seq_len) for line in lines]

        shard_idx = 0
        buf = []
        n_ok = n_skip = 0

        with Pool(num_proc, initializer=_init_worker, initargs=(tokenizer_dir,)) as pool:
            for i, results in enumerate(pool.imap(_process_line, args, chunksize=32)):
                for enc in results:
                    buf.append(enc)
                    n_ok += 1
                    if len(buf) >= rows_per_shard:
                        out_path = os.path.join(domain_dir, f"shard-{shard_idx:05d}.arrow")
                        _write_shard(buf, out_path)
                        print(f"  shard {shard_idx:05d} written ({len(buf)} rows)", flush=True)
                        shard_idx += 1
                        buf = []
                if not results:
                    n_skip += 1
                if (i + 1) % 1000 == 0:
                    print(f"  processed {i+1:,}/{len(lines):,} lines, {n_ok:,} correct so far", flush=True)

        if buf:
            out_path = os.path.join(domain_dir, f"shard-{shard_idx:05d}.arrow")
            _write_shard(buf, out_path)
            print(f"  shard {shard_idx:05d} written ({len(buf)} rows, final)", flush=True)
            shard_idx += 1

        print(f"  DONE: {n_ok:,} rows in {shard_idx} shards | {n_skip:,} lines with no correct rollout", flush=True)

    print("\nAll domains done.")


if __name__ == "__main__":
    fire.Fire(main)
