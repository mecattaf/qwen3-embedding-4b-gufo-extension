#!/usr/bin/env python3
"""G3 over HTTP: embed the frozen reference set through a running
`gufo serve embedding` and compare with the llama.cpp b9925 CPU vectors.

Covers what the in-process golden test does not: the host, the provider, the
tokenizer and request batching. Each text is sent as its own request:

- `joined`: the full text (prompt + input) as the input string, as a client
  that writes the instruction itself sends it. Gated as G3 in
  tests/golden_hip_test.cpp: min cosine >= 0.999 and mean >= 0.9995 (the
  8B's gate, kept for the 4B). The relaxation G3r (min >= 0.998, mean >=
  0.9995, docs/QUALITY.md) is reported beside it, not gated.
- `prompt_name`: queries sent as their input with `"prompt_name": "query"`
  (needs `--model` to be a directory with config_sentence_transformers.json).
  Gufo sends the prompt as its own text part and the extension joins the
  parts before tokenizing, so the ids equal the joined string's
  (tests/reference_test.cpp gates this on the CPU). Gated with the same bar.
- `model_card`: the four texts of the Qwen3-Embedding-4B model card (two
  queries with the `query` prompt, two passages). Reported, not gated: their
  2 x 2 scores against the scores the card publishes for the original
  checkpoint and against the llama.cpp CPU reference's
  (docs/artifacts/llamacpp-probes.json).

    python3 -I tools/reference/serve_parity.py --url http://127.0.0.1:8080 \
        --model qwen3-embedding-4b --fixtures tests/fixtures --out parity.json \
        [--prompt-name]

Written for the GPU phase; not run yet. Requires: numpy.
"""
import argparse
import json
import sys
import urllib.request

import numpy as np

GATE_MIN, GATE_MEAN = 0.999, 0.9995   # G3
G3R_MIN = 0.998                       # G3r, reported only


def gate(cosines):
    return min(cosines) >= GATE_MIN and sum(cosines) / len(cosines) >= GATE_MEAN

# Model card of Qwen/Qwen3-Embedding-4B @ 5cf2132a (sentence-transformers and
# transformers examples), the same texts as tools/reference/llamacpp_probes.py.
CARD_QUERIES = ["What is the capital of China?", "Explain gravity"]
CARD_DOCUMENTS = [
    "The capital of China is Beijing.",
    "Gravity is a force that attracts two bodies towards each other. It gives "
    "weight to physical objects and is responsible for the movement of planets "
    "around the sun.",
]
CARD_SCORES = [[0.7534257769584656, 0.1146894246339798],
               [0.03198453038930893, 0.6258305311203003]]


def embed(url, model, body):
    req = urllib.request.Request(
        f"{url}/v1/embeddings",
        data=json.dumps({"model": model, **body}).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    return np.asarray(out["data"][0]["embedding"], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="qwen3-embedding-4b")
    parser.add_argument("--fixtures", default="tests/fixtures")
    parser.add_argument("--out", required=True)
    parser.add_argument("--prompt-name", action="store_true")
    args = parser.parse_args()
    with open(f"{args.fixtures}/reference_texts.json", encoding="utf-8") as f:
        texts = json.load(f)
    with open(f"{args.fixtures}/reference_llamacpp_b9925.json", encoding="utf-8") as f:
        meta = json.load(f)
    shape = tuple(meta["vectors"]["shape"])
    ref = np.fromfile(f"{args.fixtures}/{meta['vectors']['file']}", dtype="<f4").reshape(shape)
    prompts = texts["prompts"]
    rows = []
    for entry in texts["texts"]:
        text = prompts[entry["prompt_name"]] + entry["input"]
        body = {"input": text}
        if entry["truncate"]:
            body["truncate"] = True
        vec = embed(args.url, args.model, body)
        r = ref[entry["index"]].astype(np.float64)
        row = {"id": entry["id"], "joined": float(vec @ r / np.linalg.norm(vec) / np.linalg.norm(r))}
        if args.prompt_name and entry["prompt_name"] == "query":
            vec = embed(args.url, args.model, {"input": entry["input"], "prompt_name": "query"})
            row["prompt_name"] = float(vec @ r / np.linalg.norm(vec) / np.linalg.norm(r))
        rows.append(row)
        print(json.dumps(row), flush=True)
    joined = [r["joined"] for r in rows]
    result = {"gate": {"min": GATE_MIN, "mean": GATE_MEAN}, "g3r_min": G3R_MIN,
              "texts": len(rows), "joined_min": min(joined),
              "joined_mean": sum(joined) / len(joined), "pass": gate(joined),
              "joined_g3r_holds": min(joined) >= G3R_MIN and sum(joined) / len(joined) >= GATE_MEAN, "rows": rows}
    routed = [r["prompt_name"] for r in rows if "prompt_name" in r]
    if routed:
        result["prompt_name_min"] = min(routed)
        result["prompt_name_mean"] = sum(routed) / len(routed)
        result["prompt_name_pass"] = gate(routed)
        result["pass"] = result["pass"] and result["prompt_name_pass"]

    # Model card texts: reported, not gated.
    def unit(vec):
        return vec / np.linalg.norm(vec)
    documents = [unit(embed(args.url, args.model, {"input": d})) for d in CARD_DOCUMENTS]
    card = {"published": CARD_SCORES}
    routes = {"joined": [{"input": prompts["query"] + q} for q in CARD_QUERIES]}
    if args.prompt_name:
        routes["prompt_name"] = [{"input": q, "prompt_name": "query"} for q in CARD_QUERIES]
    for route, bodies in routes.items():
        queries = [unit(embed(args.url, args.model, body)) for body in bodies]
        scores = [[float(q @ d) for d in documents] for q in queries]
        card[route] = scores
        card[route + "_max_abs_diff"] = max(abs(scores[i][j] - CARD_SCORES[i][j])
                                            for i in range(2) for j in range(2))
    result["model_card"] = card
    print(f"model card (reported): {json.dumps(card)}", flush=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"G3 over HTTP {'pass' if result['pass'] else 'FAIL'}: min {result['joined_min']:.6f} "
          f"mean {result['joined_mean']:.6f} over {len(rows)} texts"
          + (f"; prompt_name route min {result['prompt_name_min']:.6f} "
             f"mean {result['prompt_name_mean']:.6f} over {len(routed)} queries"
             if routed else ""))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
