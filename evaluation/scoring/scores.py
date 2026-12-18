"""Accuracy, TPF and acceptance length per benchmark of finished runs, plus the pooled AL (2 x sum accepts / sum forwards,
the number on the model cards). AL is printed for speculative runs only; an AR run has no draft-verify cycle.
usage: scores.py [--legacy=speculative|ar] RUN [RUN ...]   (RUN as printed by eval.sh, e.g. k2h7b-b8; --legacy for runs
launched before run manifests existed). Exits non-zero if a benchmark is incomplete, ungraded or lacks valid counters."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runs import benchmark, manifest, run_dir

R = os.path.join(os.environ.get("UNO_EVAL_ROOT", os.getcwd()), "runs")
legacy = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--legacy=")), None)
for run in [a for a in sys.argv[1:] if not a.startswith("--legacy")]:
    base = run_dir(R, run)
    bench, spec = manifest(base, legacy)
    print(f"== {os.path.basename(base)}  ({len(bench)} benchmarks, {'speculative' if spec else 'AR'})")
    T = F = 0
    for b, expected, samples in bench:
        acc, t, f, trunc, n = benchmark(f"{base}/{b}", expected, spec, samples)
        T += t; F += f
        al = f" AL={2 * t / f:.2f}" if spec else ""
        print(f"  {b:13s} n={n:5d} acc={100 * acc:5.1f}±{100 * (acc * (1 - acc) / n) ** 0.5:3.1f} trunc={trunc:3d} tok/gen={t / n:7.0f} TPF={t / f:.3f}{al}")
    print(f"  pooled TPF={T / F:.3f}" + (f"  pooled AL={2 * T / F:.2f}" if spec else ""))
