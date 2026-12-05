"""Route A preprocessing: OpenThoughts3 conversations -> rendered-text .jsonl for the
xllm MultiJSONLIterator (best_fit, content_key="text").

Each output line: {"text": "<conversation rendered through the model's jais250k chat
template>"}. Native trainers tokenize this text at train time (encode adds bos/eos, special
tokens like <|im_start|> are matched atomically), so we only emit the rendered string.

One output .jsonl per input parquet shard, parallelized across shards.

    python tools/data_prep/prepare_openthoughts_multi.py \
        --in_dir "$OPENTHOUGHTS_PARQUET_DIR" \
        --out_dir "$MULTI_JSONL_OUT_DIR" \
        --tokenizer_dir "$TOKENIZER_DIR" \
        --num_proc 32 [--max_rows_per_shard N] [--limit_shards K]
"""
import os
import glob
import json
import fire
from functools import partial
from multiprocessing import Pool

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROLE_MAP = {"human": "user", "gpt": "assistant", "system": "system",
            "user": "user", "assistant": "assistant"}

_TOK = None  # per-worker tokenizer (set in initializer)


def _init_worker(tokenizer_dir):
    global _TOK
    _TOK = AutoTokenizer.from_pretrained(tokenizer_dir)
    assert _TOK.chat_template is not None, "tokenizer has no chat_template"


def _render(conv):
    """conv: list of {from, value}. Returns rendered string or None if malformed."""
    msgs = []
    for turn in conv:
        role = ROLE_MAP.get(turn.get("from"))
        if role is None:
            return None
        val = turn.get("value")
        if val is None:
            return None
        msgs.append({"role": role, "content": val})
    if len(msgs) < 2:   # need at least a prompt + a response (mirror prepare_openthoughts_arrow.py)
        return None
    return _TOK.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)


def _process_shard(path, out_dir, max_rows):
    name = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(out_dir, f"{name}.jsonl")
    tmp_path = out_path + ".tmp"
    rows = pq.read_table(path, columns=["conversations"]).to_pylist()
    if max_rows:
        rows = rows[:max_rows]
    n_ok = n_skip = 0
    with open(tmp_path, "w") as f:
        for r in rows:
            text = _render(r["conversations"])
            if not text:
                n_skip += 1
                continue
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            n_ok += 1
    os.rename(tmp_path, out_path)
    return (name, n_ok, n_skip)


def main(in_dir, out_dir, tokenizer_dir, num_proc=32,
         max_rows_per_shard=None, limit_shards=None):
    os.makedirs(out_dir, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(in_dir, "*.parquet")))
    if limit_shards:
        shards = shards[:limit_shards]
    print(f"{len(shards)} input shards -> {out_dir}  (num_proc={num_proc}, "
          f"max_rows_per_shard={max_rows_per_shard})")
    fn = partial(_process_shard, out_dir=out_dir, max_rows=max_rows_per_shard)
    tot_ok = tot_skip = 0
    with Pool(num_proc, initializer=_init_worker, initargs=(tokenizer_dir,)) as pool:
        for name, n_ok, n_skip in pool.imap_unordered(fn, shards):
            tot_ok += n_ok
            tot_skip += n_skip
            print(f"  {name}: ok={n_ok} skip={n_skip}")
    print(f"DONE. total lines={tot_ok}  skipped={tot_skip}  -> {out_dir}")
    # quick token-budget hint from one shard
    print(f"NOTE: feed --data {out_dir}:1.0  (content_key=text, packing_type=best_fit)")


if __name__ == "__main__":
    fire.Fire(main)
