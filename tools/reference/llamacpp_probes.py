#!/usr/bin/env python3
"""Two reported (not gated) checks on the llama.cpp b9925 CPU reference.

1. Prompt route. For every query of tests/fixtures/reference_texts.json, the
   ids of the joined string (prompt + input, what sentence-transformers and
   llama.cpp tokenize; recorded in reference_llamacpp_b9925.json) against the
   ids of the two parts tokenized on their own and joined (prompt ids, input
   ids, EOS: the route this extension took for `prompt_name` until decision
   D1 of docs/STATUS.md; it now joins the strings first). For each
   query whose ids differ, the per-part ids are embedded and compared with the
   joined vector by cosine, and the nearest paired passage is recomputed. The
   joined ids of those queries are embedded again as a check that the server
   reproduces the committed reference rows.

2. Model card. The four texts of the Qwen3-Embedding-4B model card (two
   queries with the `query` prompt, two passages) are embedded and their 2 x 2
   cosine scores compared with the scores the card publishes for the original
   checkpoint, [[0.7534, 0.1147], [0.0320, 0.6258]].

The server runs exactly as for the reference capture (same arguments, CPU
only, prompt cache off). Usage:

    python3 -I tools/reference/llamacpp_probes.py \
        --server /path/to/llama-server --model /path/to/Qwen3-Embedding-4B-Q8_0.gguf \
        --fixtures tests/fixtures --card-readme /path/README.md --out /out/llamacpp-probes.json

Requires: numpy. Network: only 127.0.0.1, to the server this script starts.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llamacpp_reference as ref  # noqa: E402

# Texts of the Qwen3-Embedding-4B model card (same examples as the 8B's card);
# its published scores are read from the card's README (--card-readme).
CARD_QUERIES = ["What is the capital of China?", "Explain gravity"]
CARD_DOCUMENTS = [
    "The capital of China is Beijing.",
    "Gravity is a force that attracts two bodies towards each other. It gives "
    "weight to physical objects and is responsible for the movement of planets "
    "around the sun.",
]


def card_scores(readme_path):
    """The 2 x 2 score matrix printed in the README's sentence-transformers example."""
    import re
    with open(readme_path, encoding="utf-8") as f:
        text = f.read()
    # The first full-precision matrix (the sentence-transformers example's
    # printed list); the tensor print above it has four decimals only.
    m = next((m for m in re.finditer(
        r"\[\[\s*(-?[0-9.]{8,})\s*,\s*(-?[0-9.]{8,})\s*\]\s*,\s*\[\s*(-?[0-9.]{8,})\s*,"
        r"\s*(-?[0-9.]{8,})\s*\]\]", text)), None)
    if not m:
        raise SystemExit("no 2 x 2 score matrix in the README")
    v = [float(x) for x in m.groups()]
    return [v[:2], v[2:]]


def unit(vec):
    return vec / np.linalg.norm(vec)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--card-readme", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--load-timeout", type=int, default=600)
    args = parser.parse_args()

    CARD_SCORES = card_scores(args.card_readme)
    with open(os.path.join(args.fixtures, "reference_texts.json"), "rb") as f:
        texts_bytes = f.read()
    fixture = json.loads(texts_bytes)
    with open(os.path.join(args.fixtures, "reference_llamacpp_b9925.json")) as f:
        meta = json.load(f)
    if meta["texts"]["sha256"] != ref.sha256_bytes(texts_bytes):
        raise SystemExit("reference metadata belongs to another text fixture")
    matrix = np.fromfile(os.path.join(args.fixtures, meta["vectors"]["file"]),
                         dtype="<f4").reshape(-1, meta["vectors"]["shape"][1]).astype(np.float64)
    prompts = fixture["prompts"]
    texts = fixture["texts"]
    by_id = {t["id"]: t for t in texts}
    meta_by_id = {m["id"]: m for m in meta["texts_meta"]}
    passages = [t for t in texts if t.get("pair") and t["prompt_name"] == "document"]
    pmat = matrix[[t["index"] for t in passages]]

    port = ref.free_port()
    server_args = [
        args.server, "-m", args.model,
        "--embedding", "--pooling", "last",
        "-c", "8448", "-b", "8192", "-ub", "8192",
        "-ngl", "0", "--device", "none",
        "-t", str(args.threads), "-tb", str(args.threads),
        "-fa", "on", "-np", "1",
        "--no-cache-prompt", "--cache-ram", "0",
        "--host", "127.0.0.1", "--port", str(port), "--no-webui",
    ]
    log_path = args.out + ".server.log"
    started = time.time()
    with open(log_path, "wb") as log:
        server = subprocess.Popen(server_args, stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL)

    def tokenize(text, add_special):
        return ref.request(port, "/tokenize", {"content": text, "add_special": add_special,
                                               "parse_special": True})["tokens"]

    def embed(ids):
        return ref.pooled_vector(ref.request(port, "/embedding",
                                             {"content": ids, "embd_normalize": -1}))

    try:
        deadline = time.time() + args.load_timeout
        while True:
            if server.poll() is not None:
                raise SystemExit(f"llama-server exited with {server.returncode}; see {log_path}")
            try:
                if ref.request(port, "/health", timeout=5).get("status") == "ok":
                    break
            except (urllib.error.URLError, ConnectionError, OSError, ValueError):
                pass
            if time.time() > deadline:
                raise SystemExit("llama-server did not become ready")
            time.sleep(2)
        props = ref.request(port, "/props", timeout=30)

        # 1. Prompt route.
        route = []
        for entry in texts:
            if entry["prompt_name"] != "query":
                continue
            joined = meta_by_id[entry["id"]]["ids"]
            parts = (tokenize(prompts["query"], False) + tokenize(entry["input"], False)
                     + [ref.EOS])
            if parts == joined:
                continue
            at = next((i for i, (a, b) in enumerate(zip(parts, joined)) if a != b),
                      min(len(parts), len(joined)))
            again = unit(embed(joined))
            per_part = unit(embed(parts))
            reference = matrix[entry["index"]]
            scores_joined = pmat @ reference
            scores_parts = pmat @ per_part
            pair_index = next((i for i, p in enumerate(passages) if p["id"] == entry["pair"]),
                              None)
            row = {
                "id": entry["id"], "input": entry["input"],
                "joined_ids": len(joined), "per_part_ids": len(parts),
                "first_difference": at,
                "joined_ids_at": joined[max(0, at - 2):at + 3],
                "per_part_ids_at": parts[max(0, at - 2):at + 3],
                "joined_reembedded_max_abs_diff_vs_fixture":
                    float(np.max(np.abs(again - reference))),
                "cosine_per_part_vs_joined": float(per_part @ reference),
                "nearest_joined": passages[int(np.argmax(scores_joined))]["id"],
                "nearest_per_part": passages[int(np.argmax(scores_parts))]["id"],
                "own_pair": entry.get("pair"),
            }
            if pair_index is not None:
                row["own_pair_score_joined"] = float(scores_joined[pair_index])
                row["own_pair_score_per_part"] = float(scores_parts[pair_index])
            route.append(row)
            print(f"prompt route {entry['id']}: {len(parts)} vs {len(joined)} ids, "
                  f"cosine {row['cosine_per_part_vs_joined']:.6f}, nearest "
                  f"{row['nearest_per_part']} (joined {row['nearest_joined']})", flush=True)
        queries = sum(1 for t in texts if t["prompt_name"] == "query")

        # 2. Model card.
        card_vectors, card_routes = [], []
        for query in CARD_QUERIES:
            joined = tokenize(prompts["query"] + query, True)
            parts = tokenize(prompts["query"], False) + tokenize(query, False) + [ref.EOS]
            card_routes.append(parts == joined)
            card_vectors.append(unit(embed(joined)))
        for document in CARD_DOCUMENTS:
            card_vectors.append(unit(embed(tokenize(document, True))))
        scores = [[float(card_vectors[q] @ card_vectors[2 + d]) for d in range(2)]
                  for q in range(2)]
        diff = max(abs(scores[q][d] - CARD_SCORES[q][d]) for q in range(2) for d in range(2))
        print(f"model card scores {scores}; published {CARD_SCORES}; max |diff| {diff:.4f}",
              flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()

    out = {
        "schema": "qwen3_embedding_4b.llamacpp-probes.v1",
        "what": "reported checks on the llama.cpp b9925 CPU reference: the prompt_name "
                "route's per-part ids against the joined string, and the model card's "
                "four texts against its published scores",
        "texts_sha256": meta["texts"]["sha256"],
        "vectors_sha256": meta["vectors"]["sha256"],
        "server": {
            "argv": ref.public_argv(server_args),
            "binary_sha256": ref.sha256_file(args.server),
            "build_info": props.get("build_info"),
            "log_sha256": ref.sha256_file(log_path),
        },
        "model": {"file": os.path.basename(args.model), "size": os.path.getsize(args.model)},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "seconds_total": round(time.time() - started, 1),
        "cgroup_memory_peak_bytes": ref.cgroup_memory_peak(),
        "prompt_route": {
            "queries": queries,
            "per_part_equal_to_joined": queries - len(route),
            "differing": route,
        },
        "model_card": {
            "source": "Qwen3-Embedding-4B README (sentence-transformers "
                      "example), file " + os.path.basename(args.card_readme),
            "published": CARD_SCORES,
            "reference_q8_0_cpu": scores,
            "max_abs_diff": diff,
            "per_part_ids_equal_to_joined": card_routes,
        },
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {args.out} in {out['seconds_total']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
