#!/usr/bin/env python3
"""Check eval-dataset reachability / gating and materialise task JSONLs.

Two jobs in one script because the answers differ per dataset:
  1. probe  -- can we even see the dataset (network + auth + gating)?
  2. build  -- write xLLM `tasks_root_dir/<dir>/test.jsonl` files.

Prints a machine-readable PROBE/FETCH/GATED verdict line per dataset so the
report can quote gating failures instead of silently producing zero rows.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

CANDIDATES = {
    "aime24": [
        ("HuggingFaceH4/aime_2024", "train"),
        ("Maxwell-Jia/AIME_2024", "train"),
        ("di-zhang-fdu/AIME_1983_2024_math_solutions", None),
    ],
    "aime25": [
        ("opencompass/AIME2025", "test"),
        ("math-ai/aime25", "test"),
    ],
    "aime26": [
        ("math-ai/aime26", "test"),
        ("opencompass/AIME2026", "test"),
    ],
    "math-mini": [
        ("HuggingFaceH4/MATH-500", "test"),
    ],
    "math": [
        ("EleutherAI/hendrycks_math", None),
    ],
}


def probe() -> dict:
    import datasets
    from huggingface_hub import HfApi

    token = None
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.is_file():
        token = tok_path.read_text().strip()
    out = {"token_present": bool(token), "datasets_version": datasets.__version__}
    api = HfApi(token=token)
    try:
        out["whoami"] = api.whoami()["name"]
    except Exception as exc:  # noqa: BLE001
        out["whoami"] = f"ERROR: {type(exc).__name__}: {exc}"
    results = {}
    for name, cands in CANDIDATES.items():
        entry = {"candidates": []}
        for repo, cfg in cands:
            rec = {"repo": repo, "config": cfg}
            try:
                info = api.dataset_info(repo)
                rec["info_ok"] = True
                rec["gated"] = getattr(info, "gated", None)
                rec["private"] = getattr(info, "private", None)
                rec["configs"] = sorted(
                    (getattr(info, "card_data", {}) or {}).get("configs", []) or []
                )
            except Exception as exc:  # noqa: BLE001
                rec["info_ok"] = False
                rec["info_error"] = f"{type(exc).__name__}: {exc}"[:300]
            entry["candidates"].append(rec)
        results[name] = entry
    out["datasets"] = results
    return out


def build(out_root: Path, max_rows: int) -> None:
    import datasets

    token = None
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.is_file():
        token = tok_path.read_text().strip()

    def try_load(repo: str, cfg: str | None):
        last = None
        for split in ("test", "train", "validation"):
            try:
                ds = datasets.load_dataset(repo, cfg, split=split, token=token)
                return ds, split
            except Exception as exc:  # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"[:300]
                continue
        raise RuntimeError(last or "no split worked")

    for name in ("aime24", "aime25", "aime26", "math-mini"):
        target_dir = out_root / name
        target = target_dir / "test.jsonl"
        if target.is_file():
            print(f"FETCH_SKIP {name} already at {target}")
            continue
        done = False
        for repo, cfg in CANDIDATES[name]:
            if done:
                break
            # Config name and split name are independent; most of these repos
            # expose a single `default` config with `test`/`train` splits, so
            # passing a split name as the config is always wrong.  Try the
            # declared config first, then the default.
            try:
                ds, split = try_load(repo, cfg) if cfg else try_load(repo, None)
            except Exception as exc:  # noqa: BLE001
                print(f"FETCH_FAIL {name} {repo} config={cfg}: {exc}")
                try:
                    ds, split = try_load(repo, None)
                except Exception as exc2:  # noqa: BLE001
                    print(f"FETCH_FAIL {name} {repo} config=None: {exc2}")
                    continue
            rows = []
            for i, ex in enumerate(ds):
                if i >= max_rows:
                    break
                q = (
                    ex.get("problem")
                    or ex.get("question")
                    or ex.get("completion_input")
                    or ex.get("text")
                    or ex.get("problem_statement")
                )
                a = (
                    ex.get("answer")
                    or ex.get("solution")
                    or ex.get("ground_truth")
                    or ex.get("final_answer")
                )
                if q is None or a is None:
                    continue
                rows.append(
                    {
                        "problem": str(q),
                        "solution": str(a),
                        "ground_truth": str(a),
                        "level": str(ex.get("level", ex.get("type", ""))),
                        "type": str(ex.get("type", ex.get("level", ""))),
                        "source": f"{repo}:{cfg}:{split}",
                    }
                )
            target_dir.mkdir(parents=True, exist_ok=True)
            with target.open("w") as fp:
                for row in rows:
                    fp.write(json.dumps(row) + "\n")
            print(f"FETCH_OK {name} repo={repo} split={split} rows={len(rows)} -> {target}")
            done = True
        if not done:
            print(f"FETCH_GATED_OR_UNAVAILABLE {name} (see FETCH_FAIL lines above)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "build"], required=True)
    ap.add_argument("--tasks-root", type=Path, default=None)
    ap.add_argument("--max-rows", type=int, default=100000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "probe":
        report = probe()
        text = json.dumps(report, indent=1, default=str)
        print(text)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n")
            print(f"PROBE_WROTE {args.out}")
    else:
        assert args.tasks_root is not None
        build(args.tasks_root, args.max_rows)


if __name__ == "__main__":
    main()