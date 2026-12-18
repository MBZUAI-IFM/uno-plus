"""Shared run reading for the scoring tools. Fail closed: the benchmark list, method and sample count come from the run's
run_manifest.json; every benchmark must be completely generated and graded, with unique generation ids and valid counters."""
import json
import math
import os
import sys

LEGACY_BENCH = ["aime26", "gpqa_diamond", "gsm8k", "humaneval", "ifeval", "math500", "mbpp", "mmlu_pro"]
METHODS = ("speculative", "ar")


def die(msg):
    sys.exit(msg)


def run_dir(root, run):
    # Runs launched before the rename live under runs/pool-<RUN>/.
    return f"{root}/{run}" if os.path.isdir(f"{root}/{run}") or not os.path.isdir(f"{root}/pool-{run}") else f"{root}/pool-{run}"


def manifest(run_dir, legacy_method=None):
    """[(benchmark, expected generations, samples per problem)], speculative?  A missing or malformed manifest is an error; for runs launched
    before manifests existed pass legacy_method ("speculative" or "ar"): the old eight-benchmark list, counts unchecked."""
    try:
        m = json.load(open(f"{run_dir}/run_manifest.json"))
    except (OSError, ValueError) as e:
        if legacy_method is None:
            die(f"{run_dir}: no valid run_manifest.json ({type(e).__name__}); pass --legacy=speculative|ar for old 8-benchmark runs")
        if legacy_method not in METHODS:
            die(f"--legacy must be one of {METHODS}")
        return [(b, None, None) for b in LEGACY_BENCH], legacy_method == "speculative"
    method, ns = m.get("method"), m.get("num_samples")
    if method not in METHODS:
        die(f"{run_dir}: manifest method {method!r} not in {METHODS}")
    if not (type(ns) is int and ns >= 1):
        die(f"{run_dir}: manifest num_samples {ns!r}")
    isint = lambda x: type(x) is int   # bool and float are rejected
    try:
        rows = [(b["name"], b["rows"]) for b in m["benchmarks"]]
    except (KeyError, TypeError) as e:
        die(f"{run_dir}: malformed manifest benchmarks ({type(e).__name__})")
    if not all(isint(r) for _, r in rows):
        die(f"{run_dir}: manifest row counts must be integers")
    bench = [(n, r * ns, ns) for n, r in rows]
    names = [b for b, _, _ in bench]
    if not bench or len(set(names)) != len(names) or any(n < 1 for _, n, _ in bench):
        die(f"{run_dir}: manifest benchmarks empty, duplicated or with no rows")
    return bench, method == "speculative"


def _records(path):
    out = []
    for line in open(path):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                die(f"{path}: malformed line")
    return out


def benchmark(d, expected, spec, samples=None):
    """accuracy, accepted tokens, forwards, length-truncated count and generations of one benchmark directory.
    Generations must be complete: `expected` records with unique ids, each problem (source_row) holding sample_index
    0..samples-1 exactly once. grades.jsonl must hold one grade per generation, carrying the same id and the same
    generation text, with a finite accuracy in [0, 1]; scores.json must count the same generations and its accuracy must
    equal the mean grade accuracy. Speculative runs need integer accepts >= 0 and forwards >= 1 on every sequence; AR runs
    an integer output_token_count >= 0 (one forward per output token)."""
    isint = lambda x: type(x) is int
    if not os.path.exists(f"{d}/scores.json"):
        die(f"{d}: not graded (no scores.json)")
    gens, grades = _records(f"{d}/generations.jsonl"), _records(f"{d}/grades.jsonl")
    ids = [g.get("id") for g in gens]
    if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        die(f"{d}: generations without a string id or with duplicate ids")
    if expected is not None and len(ids) != expected:
        die(f"{d}: {len(ids)} generations, manifest expects {expected} (run incomplete?)")
    if samples is not None:
        cover = {}
        for g in gens:
            r, k = g.get("source_row"), g.get("sample_index")
            if not ((isint(r) or (isinstance(r, str) and r)) and isint(k) and 0 <= k < samples):   # row ids: int or str
                die(f"{d}: generation {g.get('id')} has invalid source_row/sample_index {r!r}/{k!r}")
            if g["id"] != f"{r}:sample{k}":   # the suite's identity convention (evaluation/suite.py)
                die(f"{d}: generation id {g['id']!r} does not match source_row {r!r} / sample_index {k}")
            cover.setdefault(r, set()).add(k)
        if any(v != set(range(samples)) for v in cover.values()) or len(cover) * samples != len(ids):
            die(f"{d}: problems do not each hold samples 0..{samples - 1} exactly once")
    by_id = {g["id"]: g for g in gens}
    if len(grades) != len(gens) or {g.get("id") for g in grades} != set(ids):
        die(f"{d}: grades.jsonl does not hold exactly one grade per generated id (stale grades? re-grade the run)")
    accs = []
    for g in gens:
        if not isinstance(g.get("generation"), str):
            die(f"{d}: generation {g['id']} has no generation text")
    for g in grades:
        if g.get("generation") != by_id[g["id"]]["generation"]:
            die(f"{d}: grade {g['id']} was computed on different generation text (stale grades? re-grade the run)")
        a = g.get("accuracy")
        if type(a) not in (int, float) or not math.isfinite(a) or not 0 <= a <= 1:
            die(f"{d}: grade {g['id']} has invalid accuracy {a!r}")
        accs.append(a)
    sc = json.load(open(f"{d}/scores.json"))
    if type(sc.get("num_generations")) is not int or sc["num_generations"] != len(ids):
        die(f"{d}: scores.json counts {sc.get('num_generations')} generations, the run has {len(ids)} (stale scores?)")
    acc = sc.get("accuracy")
    if type(acc) not in (int, float) or not math.isfinite(acc) or abs(acc - sum(accs) / len(accs)) > 1e-9:
        die(f"{d}: scores.json accuracy {acc!r} does not equal the mean grade accuracy {sum(accs) / len(accs):.6f}")
    t = f = trunc = 0
    for r in gens:
        st = r.get("stats") or {}
        if spec:
            a, fw = st.get("accepts"), st.get("forwards")
            if not (isint(a) and isint(fw) and a >= 0 and fw >= 1):
                die(f"{d}: sequence {r.get('id')} has invalid accepts/forwards {a!r}/{fw!r}")
            t += a; f += fw
        else:
            n = r.get("output_token_count")
            if not (isint(n) and n >= 0):
                die(f"{d}: sequence {r.get('id')} has invalid output_token_count {n!r}")
            t += n; f += n
        trunc += r.get("finish_reason") == "length"
    if f <= 0:
        die(f"{d}: no forwards")
    return acc, t, f, trunc, len(gens)
