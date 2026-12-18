"""Macro accuracy and macro TPF (unweighted means over the run's benchmarks, from its run_manifest.json) per run; for
speculative runs also macro AL = 2 x macro TPF (the blog's ablation metric).
usage: macro_grid.py [--legacy=speculative|ar] RUN...   Exits non-zero if a benchmark is incomplete, ungraded or lacks
valid counters."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runs import benchmark, manifest, run_dir

R = os.path.join(os.environ.get("UNO_EVAL_ROOT", os.getcwd()), "runs")
legacy = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--legacy=")), None)
for run in [a for a in sys.argv[1:] if not a.startswith("--legacy")]:
    base = run_dir(R, run)
    bench, spec = manifest(base, legacy)
    accs, tpfs = [], []
    for b, expected, samples in bench:
        acc, t, f, _, _ = benchmark(f"{base}/{b}", expected, spec, samples)
        accs.append(100 * acc); tpfs.append(t / f)
    tpf = sum(tpfs) / len(bench)
    print(run, f"acc={sum(accs) / len(bench):.2f}", f"tpf={tpf:.3f}" + (f" al={2 * tpf:.2f}" if spec else ""))
