#!/usr/bin/env python3
"""Capture llama.cpp reference vectors for tests/fixtures/reference_texts.json.

The reference is llama.cpp's own server (build 9925, the build this
extension's tokenizer was ported from and 0.1.0's quality figure was measured
against) on the CPU, with the pinned Q8_0 GGUF, last-token pooling and no GPU
device. For every text the script asks the server for its ids
(`POST /tokenize`, special tokens added and parsed, which appends the EOS),
applies the extension's truncation rule (first 8191 ids and the EOS) to texts
marked `truncate`, and embeds exactly those ids (`POST /embedding` with the
id array and `embd_normalize` -1, the raw pooled vector). Vectors are
L2-normalized here in float64 and stored as float32.

Two steps, so each locked run on the shared host stays short:

    # 1. capture a subset into a part file (starts and stops llama-server)
    python3 -I tools/reference/llamacpp_reference.py capture \
        --server /path/to/llama-server --model /path/to/Qwen3-Embedding-4B-Q8_0.gguf \
        --texts tests/fixtures/reference_texts.json --groups query,document,... \
        --part /out/part-short.json

    # 2. merge the parts into the fixture pair
    python3 -I tools/reference/llamacpp_reference.py merge \
        --texts tests/fixtures/reference_texts.json --parts /out/part-*.json \
        --output tests/fixtures/reference_llamacpp_b9925.json

`merge` writes the metadata JSON and, next to it, the vectors as raw
little-endian float32 rows (`.f32`, 128 rows; the row width is the server's) in text order.

The row width is whatever the server answers (2560 for the 4B model); it must
be the same for every text and is recorded in the metadata.

Requires: numpy. Network: only 127.0.0.1, to the server this script starts.
"""
import argparse
import base64
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np

EOS = 151643
MAX_TOKENS = 8192


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(port, path, body=None, timeout=3600):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data,
        headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def pooled_vector(response, dim=None):
    """The single pooled vector of a /embedding response."""
    item = response[0] if isinstance(response, list) else response
    if "data" in item:  # OpenAI shape
        item = item["data"][0]
    vec = item["embedding"]
    if vec and isinstance(vec[0], list):
        if len(vec) != 1:
            raise RuntimeError(f"expected one pooled vector, got {len(vec)}")
        vec = vec[0]
    out = np.asarray(vec, dtype=np.float64)
    if out.ndim != 1 or out.size == 0 or (dim is not None and out.shape != (dim,)):
        raise RuntimeError(f"vector shape {out.shape}, expected width {dim}")
    return out


def public_argv(server_args):
    """The server command with file names only and no port."""
    out, i = [os.path.basename(server_args[0])], 1
    while i < len(server_args):
        arg = server_args[i]
        if arg == "--port":
            i += 2
            continue
        if arg == "-m":
            out += [arg, os.path.basename(server_args[i + 1])]
            i += 2
            continue
        out.append(arg)
        i += 1
    return out


def cgroup_memory_peak():
    try:
        with open("/proc/self/cgroup") as f:
            rel = f.read().strip().split("::", 1)[1]
        with open(f"/sys/fs/cgroup{rel}/memory.peak") as f:
            return int(f.read().strip())
    except (OSError, IndexError, ValueError):
        return None


def capture(args):
    with open(args.texts, "rb") as f:
        texts_bytes = f.read()
    fixture = json.loads(texts_bytes)
    prompts = fixture["prompts"]
    groups = set(args.groups.split(",")) if args.groups else None
    selected = [t for t in fixture["texts"] if groups is None or t["group"] in groups]
    if not selected:
        raise SystemExit("no texts selected")

    port = free_port()
    server_args = [
        args.server, "-m", args.model,
        "--embedding", "--pooling", "last",
        "-c", str(args.ctx), "-b", str(args.ubatch), "-ub", str(args.ubatch),
        "-ngl", "0", "--device", "none",
        "-t", str(args.threads), "-tb", str(args.threads),
        "-fa", args.flash_attn, "-np", "1",
        # Every request computed from scratch: with the prompt cache on, a
        # query reuses the previous request's KV for the shared instruction
        # prefix, and the vector then depends on the request order.
        "--no-cache-prompt", "--cache-ram", "0",
        "--host", "127.0.0.1", "--port", str(port), "--no-webui",
    ]
    log_path = args.part + ".server.log"
    model_sha256 = sha256_file(args.model)
    if args.expect_model_sha256 and model_sha256 != args.expect_model_sha256:
        raise SystemExit(f"model sha256 {model_sha256} != expected {args.expect_model_sha256}")
    started = time.time()
    with open(log_path, "wb") as log:
        server = subprocess.Popen(server_args, stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL)
    results, sanity = [], {}
    dim = None
    try:
        deadline = time.time() + args.load_timeout
        while True:
            if server.poll() is not None:
                raise SystemExit(f"llama-server exited with {server.returncode}; see {log_path}")
            try:
                if request(port, "/health", timeout=5).get("status") == "ok":
                    break
            except (urllib.error.URLError, ConnectionError, OSError, ValueError):
                pass
            if time.time() > deadline:
                raise SystemExit("llama-server did not become ready")
            time.sleep(2)
        load_seconds = time.time() - started
        props = request(port, "/props", timeout=30)
        print(f"server ready in {load_seconds:.1f} s; build {props.get('build_info')}",
              flush=True)

        for entry in selected:
            text = prompts[entry["prompt_name"]] + entry["input"]
            if sha256_bytes(text.encode("utf-8")) != entry["text_sha256"]:
                raise SystemExit(f"{entry['id']}: text_sha256 mismatch")
            ids = request(port, "/tokenize",
                          {"content": text, "add_special": True, "parse_special": True})["tokens"]
            if not ids or ids[-1] != EOS:
                raise SystemExit(f"{entry['id']}: tokenize did not append the EOS")
            full = len(ids)
            if full > MAX_TOKENS:
                if not entry.get("truncate"):
                    raise SystemExit(f"{entry['id']}: {full} ids and not marked truncate")
                ids = ids[:MAX_TOKENS - 1] + [EOS]
            t0 = time.time()
            vec = pooled_vector(request(port, "/embedding",
                                        {"content": ids, "embd_normalize": -1}), dim)
            dim = vec.shape[0]
            seconds = time.time() - t0
            if not np.all(np.isfinite(vec)):
                raise SystemExit(f"{entry['id']}: non-finite vector")
            results.append({
                "id": entry["id"], "ids": ids,
                "full_ids": full if full != len(ids) else None,
                "raw_f32_b64": base64.b64encode(vec.astype("<f4").tobytes()).decode(),
                "raw_is_f32": bool(np.array_equal(vec.astype(np.float32).astype(np.float64), vec)),
                "seconds": round(seconds, 3),
            })
            print(f"{entry['id']}: {len(ids)} ids{' (from %d)' % full if full != len(ids) else ''}, "
                  f"norm {np.linalg.norm(vec):.4f}, {seconds:.2f} s", flush=True)

        # Sanity: the server tokenizing the text itself gives the same vector
        # (first two texts), and repeats of the first texts, in reverse order
        # and after all others, are bit-identical (no order dependence).
        by_text = []
        for entry, res in list(zip(selected, results))[:2]:
            text = prompts[entry["prompt_name"]] + entry["input"]
            vec = pooled_vector(request(port, "/embedding",
                                        {"content": text, "embd_normalize": -1}), dim)
            ref = np.frombuffer(base64.b64decode(res["raw_f32_b64"]), "<f4").astype(np.float64)
            by_text.append({"id": entry["id"], "max_abs_diff": float(np.max(np.abs(vec - ref)))})
        repeats = []
        for res in reversed(results[:4]):
            again = pooled_vector(request(port, "/embedding",
                                          {"content": res["ids"], "embd_normalize": -1}), dim)
            ref = np.frombuffer(base64.b64decode(res["raw_f32_b64"]), "<f4").astype(np.float64)
            repeats.append({"id": res["id"], "max_abs_diff": float(np.max(np.abs(again - ref)))})
        sanity = {"text_content_vs_ids": by_text, "repeats_reversed": repeats}
        print(f"sanity {json.dumps(sanity)}", flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    total = time.time() - started

    part = {
        "schema": "qwen3_embedding_4b.reference-part.v1",
        "texts_sha256": sha256_bytes(texts_bytes),
        "groups": sorted(groups) if groups else None,
        "server": {
            "argv": public_argv(server_args),
            "binary": os.path.basename(args.server),
            "binary_sha256": sha256_file(args.server),
            "build_info": props.get("build_info"),
            "load_seconds": round(load_seconds, 1),
            "log_sha256": sha256_file(log_path),
        },
        "model": {"file": os.path.basename(args.model),
                  "size": os.path.getsize(args.model), "sha256": model_sha256},
        "dim": dim,
        "cpu_count": os.cpu_count(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "seconds_total": round(total, 1),
        "cgroup_memory_peak_bytes": cgroup_memory_peak(),
        "sanity": sanity,
        "results": results,
    }
    with open(args.part, "w") as f:
        json.dump(part, f)
    print(f"wrote {args.part}: {len(results)} texts in {total:.1f} s", flush=True)
    return 0


def merge(args):
    with open(args.texts, "rb") as f:
        texts_bytes = f.read()
    fixture = json.loads(texts_bytes)
    parts = []
    for path in args.parts:
        with open(path) as f:
            parts.append(json.load(f))
    by_id = {}
    for part in parts:
        if part["texts_sha256"] != sha256_bytes(texts_bytes):
            raise SystemExit("a part was captured from a different text fixture")
        for res in part["results"]:
            if res["id"] in by_id:
                raise SystemExit(f"{res['id']} captured twice")
            by_id[res["id"]] = res
    rows, meta = [], []
    for entry in fixture["texts"]:
        res = by_id.get(entry["id"])
        if res is None:
            raise SystemExit(f"{entry['id']} missing from the parts")
        raw = np.frombuffer(base64.b64decode(res["raw_f32_b64"]), "<f4").astype(np.float64)
        norm = math.sqrt(float(np.dot(raw, raw)))
        unit = (raw / norm).astype("<f4")
        rows.append(unit)
        meta.append({
            "index": entry["index"], "id": entry["id"], "group": entry["group"],
            "n_ids": len(res["ids"]), "full_ids": res["full_ids"],
            "raw_norm": round(norm, 6), "row_sha256": sha256_bytes(unit.tobytes()),
            "seconds": res["seconds"], "ids": res["ids"],
        })
    matrix = np.stack(rows)
    dims = {p["dim"] for p in parts}
    if dims != {matrix.shape[1]}:
        raise SystemExit(f"row width {matrix.shape[1]} disagrees with the parts {sorted(dims)}")
    # Retrieval sanity of the reference itself: each query's nearest passage
    # among the passages that have a pair.
    index_of = {e["id"]: e["index"] for e in fixture["texts"]}
    queries = [e for e in fixture["texts"] if e.get("pair") and e["prompt_name"] == "query"]
    passages = [e for e in fixture["texts"] if e.get("pair") and e["prompt_name"] == "document"]
    pmat = matrix[[index_of[e["id"]] for e in passages]].astype(np.float64)
    own = 0
    misses = []
    for q in queries:
        scores = pmat @ matrix[index_of[q["id"]]].astype(np.float64)
        best = passages[int(np.argmax(scores))]["id"]
        if best == q["pair"]:
            own += 1
        else:
            misses.append({"query": q["id"], "nearest": best})
    retrieval = {"queries": len(queries), "passages": len(passages),
                 "own_pair_nearest": own, "misses": misses}
    vectors_path = os.path.splitext(args.output)[0] + ".f32"
    with open(vectors_path, "wb") as f:
        f.write(matrix.astype("<f4").tobytes())
    out = {
        "schema": "qwen3_embedding_4b.reference-vectors.v1",
        "what": "llama.cpp b9925 CPU embeddings of tests/fixtures/reference_texts.json "
                "with the pinned Q8_0 GGUF: last-token pooling over the ids /tokenize "
                "returned (EOS appended; texts marked truncate cut to 8191 ids + EOS), "
                "raw pooled vectors L2-normalized in float64, stored as float32",
        "texts": {"file": os.path.basename(args.texts), "sha256": sha256_bytes(texts_bytes)},
        "vectors": {"file": os.path.basename(vectors_path), "dtype": "float32",
                    "byte_order": "little", "shape": list(matrix.shape),
                    "row_order": "texts[].index", "sha256": sha256_file(vectors_path)},
        "generator": "tools/reference/llamacpp_reference.py",
        "captures": [{k: p[k] for k in ("groups", "server", "model", "dim", "cpu_count", "started_utc",
                                         "seconds_total", "cgroup_memory_peak_bytes",
                                         "sanity")} | {"texts": len(p["results"])}
                     for p in parts],
        "retrieval_sanity": retrieval,
        "texts_meta": meta,
    }
    if args.extra:
        with open(args.extra) as f:
            out["capture_environment"] = json.load(f)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    norms = [m["raw_norm"] for m in meta]
    print(f"wrote {args.output} and {vectors_path} ({matrix.shape[0]} x {matrix.shape[1]}, "
          f"sha256 {out['vectors']['sha256']}); raw norms {min(norms):.3f}..{max(norms):.3f}; "
          f"own pair nearest {own}/{len(queries)}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--server", required=True)
    cap.add_argument("--model", required=True)
    cap.add_argument("--texts", required=True)
    cap.add_argument("--groups", default="")
    cap.add_argument("--part", required=True)
    cap.add_argument("--threads", type=int, default=16)
    cap.add_argument("--ctx", type=int, default=8448)
    cap.add_argument("--ubatch", type=int, default=8192)
    cap.add_argument("--flash-attn", default="on")
    cap.add_argument("--expect-model-sha256", default="")
    cap.add_argument("--load-timeout", type=int, default=1800)
    mer = sub.add_parser("merge")
    mer.add_argument("--texts", required=True)
    mer.add_argument("--parts", nargs="+", required=True)
    mer.add_argument("--output", required=True)
    mer.add_argument("--extra", help="JSON file with the capture environment to embed")
    args = parser.parse_args()
    return capture(args) if args.command == "capture" else merge(args)


if __name__ == "__main__":
    sys.exit(main())
