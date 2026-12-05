#!/usr/bin/env python3
"""Minimal client for a server started by inference/serve.sh.

Prints the completion and, when the server reports them, the speculative
decoding counters: how many tokens each forward pass actually committed.

    python inference/generate.py --prompt "Write a haiku about GPUs." --port 20000
    python inference/generate.py --prompt "Write a haiku about GPUs." --chat

Without --chat the prompt goes to /v1/completions verbatim, so an
instruction-tuned base continues the text instead of answering it. --chat posts
to /v1/chat/completions, where the server applies the model's chat template.

Standard library only, so it runs in the same environment as the trainer.
"""
from __future__ import annotations

import argparse
import json
import urllib.request


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument(
        "--chat",
        action="store_true",
        help="post to /v1/chat/completions so the server applies the chat template",
    )
    args = ap.parse_args()

    payload = {
        "model": "served",
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        # SGLang rejects top_k 0; -1 is how it spells "disabled".
        "top_k": args.top_k if args.top_k > 0 else -1,
        # Ask the engine for its speculative counters.
        "return_spec_tokens_details": True,
    }
    if args.chat:
        payload["messages"] = [{"role": "user", "content": args.prompt}]
    else:
        payload["prompt"] = args.prompt
    endpoint = "chat/completions" if args.chat else "completions"
    url = f"http://{args.host}:{args.port}/v1/{endpoint}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=3600) as handle:
        response = json.load(handle)

    choice = response["choices"][0]
    print(choice["message"]["content"] if args.chat else choice["text"])

    emitted = (response.get("usage") or {}).get("completion_tokens")
    print("\n--- decode ---")
    print(f"tokens: {emitted}")

    # Two shapes, depending on the engine build: the stats fork puts counters in
    # meta_info.decode_stats, official SGLang reports sglext.spec_tokens_details.
    stats = (choice.get("meta_info") or {}).get("decode_stats")
    details = (response.get("sglext") or {}).get("spec_tokens_details")
    if isinstance(details, list):
        details = details[0] if details else None

    if stats:
        print(f"decode_stats: {json.dumps(stats, ensure_ascii=False)}")
        forwards = stats.get("forwards") or stats.get("forward_passes")
        if forwards and emitted:
            print(f"tokens per forward: {emitted / forwards:.3f}")
    elif isinstance(details, dict) and "spec_verify_ct" in details:
        verify = int(details["spec_verify_ct"])
        print(f"spec_tokens_details: {json.dumps(details, ensure_ascii=False)}")
        # UNO runs two forwards per cycle: draft, then verify.
        if verify and emitted:
            print(f"tokens per forward: {emitted / (2 * verify):.3f}")
    else:
        print("no speculative counters: the server is decoding plain AR, not UNO")


if __name__ == "__main__":
    main()
