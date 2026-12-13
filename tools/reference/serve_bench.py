#!/usr/bin/env python3
"""H3 request checks and H4 latency/throughput against a running
`gufo serve embedding` (docs/HARDWARE.md H3 and H4).

Checks (H3, gated): the over-limit text of the frozen set (`long-en-over`,
8,881 ids) returns 400 `context_length_exceeded` without `truncate` and 200
with it; a text part with an image part returns 400 `invalid_image_input`.

Numbers (H4, reported, not gated): wall time per request, measured by the
client on the same host, for one short text, the frozen set's 8,192-id text
(`long-en-limit-8192`) and 64 short texts in one request (the first 64 of
the 120 non-long texts, as joined strings), plus the server's
`usage.prompt_tokens` for each.

    python3 -I tools/reference/serve_bench.py --url http://127.0.0.1:18094 \
        --fixtures tests/fixtures --out serve-bench.json

Written for the GPU phase; not run yet. Standard library only.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

# A valid 1 x 1 red PNG (zlib, CRCs checked); the provider takes text only,
# so the part is refused for what it is, not for a decode error.
PNG = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4"
       "nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")


def post(url, model, body):
    """(status, parsed body, seconds)."""
    req = urllib.request.Request(
        f"{url}/v1/embeddings",
        data=json.dumps({"model": model, **body}).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as err:
        status, raw = err.code, err.read()
    seconds = time.perf_counter() - start
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except ValueError:
        parsed = {"raw": raw.decode("utf-8", "replace")[:500]}
    return status, parsed, seconds


def error_code(parsed):
    error = parsed.get("error") if isinstance(parsed, dict) else None
    return error.get("code") if isinstance(error, dict) else None


def timed(url, model, body, repeats, warmup=1):
    for _ in range(warmup):
        status, parsed, _ = post(url, model, body)
        if status != 200:
            raise SystemExit(f"warm-up returned {status}: {parsed}")
    runs, tokens = [], None
    for _ in range(repeats):
        status, parsed, seconds = post(url, model, body)
        if status != 200:
            raise SystemExit(f"request returned {status}: {parsed}")
        runs.append(seconds)
        tokens = parsed.get("usage", {}).get("prompt_tokens")
    return {"repeats": repeats, "seconds": [round(s, 4) for s in runs],
            "median_s": round(statistics.median(runs), 4), "min_s": round(min(runs), 4),
            "prompt_tokens": tokens}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="qwen3-embedding-4b")
    parser.add_argument("--fixtures", default="tests/fixtures")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(f"{args.fixtures}/reference_texts.json", encoding="utf-8") as f:
        fixture = json.load(f)
    prompts = fixture["prompts"]
    by_id = {e["id"]: prompts[e["prompt_name"]] + e["input"] for e in fixture["texts"]}
    short = [prompts[e["prompt_name"]] + e["input"] for e in fixture["texts"]
             if e["group"] != "long"][:64]

    checks = {}
    over = by_id["long-en-over"]
    status, parsed, _ = post(args.url, args.model, {"input": over})
    checks["over_limit_without_truncate"] = {
        "status": status, "code": error_code(parsed),
        "pass": status == 400 and error_code(parsed) == "context_length_exceeded"}
    status, parsed, _ = post(args.url, args.model, {"input": over, "truncate": True})
    checks["over_limit_with_truncate"] = {
        "status": status, "prompt_tokens": parsed.get("usage", {}).get("prompt_tokens"),
        "pass": status == 200}
    status, parsed, _ = post(args.url, args.model, {"input": [{"content": [
        {"type": "text", "text": "a red square"},
        {"type": "image_url", "image_url": {"url": PNG}}]}]})
    checks["image_part"] = {"status": status, "code": error_code(parsed),
                            "pass": status == 400 and error_code(parsed) == "invalid_image_input"}
    for name, check in checks.items():
        print(f"{name}: {json.dumps(check)}", flush=True)

    perf = {
        "short_1": timed(args.url, args.model, {"input": by_id["q-en-00"]}, repeats=10),
        "limit_8192": timed(args.url, args.model, {"input": by_id["long-en-limit-8192"]},
                            repeats=3),
        "short_64_batch": timed(args.url, args.model, {"input": short}, repeats=3),
    }
    batch = perf["short_64_batch"]
    batch["texts_per_s"] = round(64 / batch["median_s"], 2)
    if batch["prompt_tokens"]:
        batch["tokens_per_s"] = round(batch["prompt_tokens"] / batch["median_s"], 1)
    limit = perf["limit_8192"]
    if limit["prompt_tokens"]:
        limit["tokens_per_s"] = round(limit["prompt_tokens"] / limit["median_s"], 1)
    for name, row in perf.items():
        print(f"{name}: {json.dumps(row)}", flush=True)
    result = {"checks": checks, "pass": all(c["pass"] for c in checks.values()),
              "perf": perf, "measured_by": "client wall time on the serving host"}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"H3 request checks {'pass' if result['pass'] else 'FAIL'}", flush=True)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
