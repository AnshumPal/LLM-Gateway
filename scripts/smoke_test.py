"""Manual smoke test: stream one prompt through the running gateway for each model.

    python scripts/smoke_test.py                       # mock, fast, smart, local
    python scripts/smoke_test.py smart local           # just these
    GATEWAY_URL=http://host:8000/v1 python scripts/smoke_test.py

Uses the official OpenAI SDK as the client, which is the point: any OpenAI client works.
Prints each token as it arrives, plus time-to-first-token and total time.
"""

from __future__ import annotations

import os
import sys
import time

import openai

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://127.0.0.1:8000/v1")
PROMPT = "In one sentence, what is an API gateway?"


def run(client: openai.OpenAI, model: str) -> bool:
    print(f"\n=== {model} ===")
    started = time.perf_counter()
    first_token_at = None
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": PROMPT}],
            max_tokens=80,
            stream=True,
            stream_options={"include_usage": True},
        )
        for event in stream:
            if event.choices and event.choices[0].delta.content:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                print(event.choices[0].delta.content, end="", flush=True)
            if event.usage:
                usage = event.usage
                print(f"\n[usage] prompt={usage.prompt_tokens} completion={usage.completion_tokens}")
    except openai.APIError as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}")
        return False
    total = time.perf_counter() - started
    ttft = (first_token_at - started) if first_token_at else float("nan")
    print(f"[timing] ttft={ttft * 1000:.0f} ms total={total * 1000:.0f} ms")
    return True


def main() -> int:
    models = sys.argv[1:] or ["mock", "fast", "smart", "local"]
    client = openai.OpenAI(base_url=GATEWAY_URL, api_key="not-needed-in-phase-1")
    results = {m: run(client, m) for m in models}
    print("\n" + "  ".join(f"{m}: {'ok' if ok else 'FAILED'}" for m, ok in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
