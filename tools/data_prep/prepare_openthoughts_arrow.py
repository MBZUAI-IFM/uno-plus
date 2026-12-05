"""I-DLM arrow preprocessing: OpenThoughts3 conversations -> jais250k-tokenized
arrow shards (input_ids / labels / attention_mask) for the xllm ArrowIterator
consumed by the block-diffusion trainers.

labels = -100 (IGNORE_INDEX) on prompt tokens, real id on answer tokens
(this drives which tokens get block-diffusion noise: prompt_mask = labels==-100).

Each output shard is a pyarrow IPC stream file (input_ids int32, labels int64,
attention_mask int8), readable by xllm/data/iterator/arrow_iterator.py.

    python tools/data_prep/prepare_openthoughts_arrow.py \
        --in_dir "$OPENTHOUGHTS_PARQUET_DIR" \
        --out_dir "$ARROW_OUT_DIR" \
        --tokenizer_dir "$TOKENIZER_DIR" \
        --seq_len 4096 --num_proc 48
"""
import os
import glob
import fire
from functools import partial
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from transformers import AutoTokenizer

IGNORE_INDEX = -100
ROLE_MAP = {"human": "user", "gpt": "assistant", "system": "system",
            "user": "user", "assistant": "assistant"}
MAX_CONTENT_CHARS = 60000  # guard against pathological huge values that hang the jinja template

_TOK = None


def _init_worker(tokenizer_dir):
    global _TOK
    _TOK = AutoTokenizer.from_pretrained(tokenizer_dir)
    assert _TOK.chat_template is not None


def _encode(conv, seq_len):
    """Returns (input_ids, labels) truncated to seq_len, or None if malformed."""
    msgs = []
    for turn in conv:
        role = ROLE_MAP.get(turn.get("from"))
        if role is None:
            return None
        val = turn["value"]
        if len(val) > MAX_CONTENT_CHARS:
            val = val[:MAX_CONTENT_CHARS]
        msgs.append({"role": role, "content": val})
    if len(msgs) < 2:
        return None
    # prompt = everything up to and incl. the final assistant header
    prompt_ids = _TOK.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
    full_ids = _TOK.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
    if len(full_ids) <= len(prompt_ids):
        return None  # empty answer
    p = len(prompt_ids)
    labels = [IGNORE_INDEX] * p + list(full_ids[p:])
    input_ids = list(full_ids)
    return input_ids[:seq_len], labels[:seq_len]


def _process_shard(path, out_dir, seq_len, max_rows):
    name = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(out_dir, f"{name}.arrow")
    tmp_path = out_path + ".tmp"
    rows = pq.read_table(path, columns=["conversations"]).to_pylist()
    if max_rows:
        rows = rows[:max_rows]
    ii, ll, am = [], [], []
    n_skip = 0
    for r in rows:
        enc = _encode(r["conversations"], seq_len)
        if enc is None:
            n_skip += 1
            continue
        input_ids, labels = enc
        ii.append(np.asarray(input_ids, dtype=np.int32))
        ll.append(np.asarray(labels, dtype=np.int64))
        am.append(np.ones(len(input_ids), dtype=np.int8))
    table = pa.table({
        "input_ids": pa.array(ii, type=pa.list_(pa.int32())),
        "attention_mask": pa.array(am, type=pa.list_(pa.int8())),
        "labels": pa.array(ll, type=pa.list_(pa.int64())),
    })
    with pa.OSFile(tmp_path, "wb") as sink:
        with ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    os.rename(tmp_path, out_path)
    return (name, len(ii), n_skip)


def main(in_dir, out_dir, tokenizer_dir, seq_len=4096, num_proc=48,
         max_rows_per_shard=None, limit_shards=None):
    os.makedirs(out_dir, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(in_dir, "*.parquet")))
    if limit_shards:
        shards = shards[:limit_shards]
    print(f"{len(shards)} shards -> {out_dir}  seq_len={seq_len} num_proc={num_proc}")
    fn = partial(_process_shard, out_dir=out_dir, seq_len=seq_len, max_rows=max_rows_per_shard)
    tot_ok = tot_skip = 0
    with Pool(num_proc, initializer=_init_worker, initargs=(tokenizer_dir,)) as pool:
        for name, n_ok, n_skip in pool.imap_unordered(fn, shards):
            tot_ok += n_ok
            tot_skip += n_skip
            print(f"  {name}: ok={n_ok} skip={n_skip}")
    print(f"DONE. total rows={tot_ok} skipped={tot_skip} -> {out_dir}")
    print(f"NOTE: --iter_arrow.data_dir {out_dir}  (input_ids+labels, jais250k)")


if __name__ == "__main__":
    fire.Fire(main)
