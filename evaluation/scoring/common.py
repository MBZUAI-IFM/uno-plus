"""Per-request decode speed (output tokens / request seconds) on the same questions across runs. usage: common.py BENCH RUN..."""
import os
import json, sys, statistics as st
R = os.path.join(os.environ.get("UNO_EVAL_ROOT", os.getcwd()), "runs")
if len(sys.argv) < 3:
    sys.exit(__doc__)
b = sys.argv[1]
data = {r: {x["source_row"]: x for x in map(json.loads, open(f"{R}/{r}/{b}/generations.jsonl"))} for r in sys.argv[2:]}
common = sorted(set.intersection(*(set(d) for d in data.values())))
print(f"{b}: {len(common)} common questions")
for r, d in data.items():
    rows = [d[q] for q in common]
    tps = [x["output_token_count"] / x["request_elapsed_seconds"] for x in rows]
    T = sum(x["output_token_count"] for x in rows); F = sum(x["stats"]["forwards"] for x in rows)
    print(f"  {r:22s} median tok/s/req {st.median(tps):6.1f}  forwards/s/req {st.median(x['stats']['forwards'] / x['request_elapsed_seconds'] for x in rows):6.1f}  TPF {T / F:.3f}")
