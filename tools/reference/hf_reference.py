#!/usr/bin/env python3
"""R2 reference: the original checkpoint (Qwen/Qwen3-Embedding-4B @ 5cf2132a)
in transformers, FP32 or BF16 on the CPU, on tests/fixtures/reference_texts.json.

What sentence-transformers runs for this model, without the library: the
Hugging Face tokenizer (EOS appended by its post-processor, so texts marked
`truncate` are cut to 8191 ids + EOS like the extension), one text per forward
(no padding), the last token's final hidden state, L2-normalized. Writes
`<out>.json` (ids and metadata) and `<out>.f32` (N x width float32 rows, width
read from the model, 2560 for the 4B, N the rows captured).

Groups run in the order given by --groups (default: the short groups first and
the long group last). --budget-seconds stops cleanly after the current text
once that many seconds have passed since the model finished loading; the rows
captured are written and the ids of the texts not captured are listed under
`not_captured` in the JSON.

    python3 -I tools/reference/hf_reference.py \
        --model $WEIGHTS/gufoext-qwen3-embedding-4b-bf16 \
        --texts tests/fixtures/reference_texts.json --dtype float32 \
        --groups query,document,multilingual,edge,long --budget-seconds 1800 \
        --out ref-fp32

Memory: FP32 needs about 15 GiB of weights plus attention transients on the
longest texts, so run it as a heavy-memory job. Requires: torch,
transformers, tokenizers, numpy.
"""
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch
import transformers

MAX_TOKENS = 8192
MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
MODEL_REVISION = "5cf2132abc99cad020ac570b19d031efec650f2b"
DEFAULT_GROUPS = "query,document,multilingual,edge,long"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--texts", required=True)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--groups", default=DEFAULT_GROUPS,
                        help="comma-separated group order; groups not listed are not run")
    parser.add_argument("--budget-seconds", type=float, default=0,
                        help="stop after the current text once this many seconds of "
                             "inference have passed (0: no limit)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with open(args.texts, "rb") as f:
        texts_bytes = f.read()
    fixture = json.loads(texts_bytes)
    order = [g for g in args.groups.split(",") if g]
    known = {e["group"] for e in fixture["texts"]}
    if not set(order) <= known:
        raise SystemExit(f"unknown groups {sorted(set(order) - known)}; have {sorted(known)}")
    queue = [e for g in order for e in fixture["texts"] if e["group"] == g]
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = transformers.AutoModel.from_pretrained(
        args.model, local_files_only=True, torch_dtype=getattr(torch, args.dtype))
    model.eval()
    width = int(model.config.hidden_size)
    rows, meta, stopped_at = [], [], None
    begin = time.time()
    for position, entry in enumerate(queue):
        if args.budget_seconds and time.time() - begin >= args.budget_seconds:
            stopped_at = position
            break
        text = fixture["prompts"][entry["prompt_name"]] + entry["input"]
        ids = tokenizer(text)["input_ids"]
        full = len(ids)
        if full > MAX_TOKENS:
            if not entry["truncate"]:
                raise SystemExit(f"{entry['id']}: {full} ids")
            ids = ids[:MAX_TOKENS - 1] + [ids[-1]]
        start = time.time()
        with torch.inference_mode():
            hidden = model(input_ids=torch.tensor([ids])).last_hidden_state[0, -1]
        vec = hidden.to(torch.float64).numpy()
        if vec.shape != (width,):
            raise SystemExit(f"{entry['id']}: vector shape {vec.shape}, expected ({width},)")
        rows.append((vec / np.linalg.norm(vec)).astype("<f4"))
        meta.append({"id": entry["id"], "group": entry["group"], "n_ids": len(ids),
                     "full_ids": full, "seconds": round(time.time() - start, 3), "ids": ids})
        print(f"{entry['id']}: {len(ids)} ids, {time.time() - start:.1f} s", flush=True)
    not_captured = [e["id"] for e in queue[len(rows):]]
    matrix = np.stack(rows) if rows else np.zeros((0, width), dtype="<f4")
    matrix.tofile(args.out + ".f32")
    with open(args.out + ".json", "w") as f:
        json.dump({"schema": "qwen3_embedding_4b.hf-reference.v1", "model": MODEL_NAME,
                   "revision": MODEL_REVISION, "dtype": args.dtype,
                   "transformers": transformers.__version__, "torch": torch.__version__,
                   "texts_sha256": hashlib.sha256(texts_bytes).hexdigest(),
                   "vectors": {"file": args.out.rsplit("/", 1)[-1] + ".f32",
                               "shape": [len(rows), width]},
                   "vectors_sha256": hashlib.sha256(matrix.tobytes()).hexdigest(),
                   "groups": order, "budget_seconds": args.budget_seconds,
                   "budget_stopped": stopped_at is not None,
                   "not_captured": not_captured, "texts_meta": meta}, f)
    if not_captured:
        print(f"captured {len(rows)}, not captured {len(not_captured)}: "
              + ",".join(not_captured), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
