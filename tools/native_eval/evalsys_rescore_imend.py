#!/usr/bin/env python3
"""Rescore masked-decoder per-sample JSONLs with <|ifm|im_end|> as a stop, next to the raw numbers.

raw      : generation as saved (decode stops only at tokenizer EOS; text after
           <|ifm|im_end|> can contribute a stray \\boxed{}).
im_end   : generation cut at the first "<|ifm|im_end|>" before scoring; a sample is
           NOT truncated if it hit EOS or emitted <|ifm|im_end|> within GENLEN.
tok/fwd  : full-generation rate (as logged).  Up to the stop point: unverified commits exactly
           bs+1 tokens per forward, so its rate is unchanged; verified per-step acceptance was not
           saved for these runs, so "tpf@stop" is reported only where the decoder logged
           nfe_to_stop (runs after this script was added).
usage: evalsys_rescore_imend.py [root]     (run from duo3-hf-bbq with $PY; CPU only, small files)
"""
import glob, json, os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
sys.set_int_max_str_digits(0)
import evalsys_chat_tasks as C  # noqa: E402

STOP = "<|ifm|im_end|>"
root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EVALSYS_RESULTS_ROOT", "runs/eval-results-masked")
TASK = {"aime24c": C.AIME24ChatTask, "aime25c": C.AIME25ChatTask, "math500c": C.MATH500ChatTask,
        "math500c_s200": C.MATH500ChatS200Task}


def score(cls, pred, raw, fin):
    t = cls.__new__(cls)
    t._last_finished, t._last_ntok = fin, 0
    try:
        return t.evaluate(pred, raw)["acc"]
    except Exception:  # noqa: BLE001
        return 0.0


print("| model | mode | task | n | acc raw | acc @im_end | trunc raw % | trunc @im_end % | im_end w/o EOS % | tok/fwd | tpf@stop | acc-hist m=0..bs (%) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{root}/*/*_win*_*/eval_results/*-test.jsonl")):
    label, mode = f.split("/")[-4].rsplit("-", 1)
    task = f.split("/")[-1][: -len("-test.jsonl")]
    cls = TASK.get(task)
    if cls is None:
        continue
    rows = {}
    for line in open(f):
        r = json.loads(line)
        rows.setdefault(r["raw"].get("problem") or line, r)
    n = len(rows)
    a_raw = a_cut = tr_raw = tr_cut = imnoeos = tpf = 0.0
    stop_tok = stop_fwd = 0.0
    have_stop = True
    hist = None
    for r in rows.values():
        m, g = r["metrics"], r["generation"]
        fin_eos = m["finished"] > 0
        has_stop = STOP in g
        a_raw += m["acc"]
        a_cut += score(cls, g.split(STOP)[0].strip(), r["raw"], fin_eos or has_stop)
        tr_raw += 0 if fin_eos else 1
        tr_cut += 0 if (fin_eos or has_stop) else 1
        imnoeos += 1 if (has_stop and not fin_eos) else 0
        tpf += m.get("tok_per_fwd", 0)
        h = m.get("acc_hist")
        if h:
            hist = h[:] if hist is None else [a + b for a, b in zip(hist, h)]
        if "nfe_to_stop" in m:
            stop_tok += m["tok_to_stop"]; stop_fwd += m["nfe_to_stop"]
        else:
            have_stop = False
    pct = lambda x: 100.0 * x / n
    tps = (f"{stop_tok / stop_fwd:.2f}" if have_stop and stop_fwd else
           ("= tok/fwd" if (mode in ("unverified", "ar") or imnoeos == 0) else "n/a"))
    print(f"| {label} | {mode} | {task} | {n} | {a_raw / n:.1f} | {a_cut / n:.1f} | {pct(tr_raw):.1f} | "
          f"{pct(tr_cut):.1f} | {pct(imnoeos):.1f} | {tpf / n:.2f} | {tps} | "
          f"{'/'.join(f'{100 * x / sum(hist):.0f}' for x in hist) if hist else '-'} |")
