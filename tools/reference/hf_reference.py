#!/usr/bin/env python3
"""G4 reference: the original checkpoint (Qwen/Qwen3-Embedding-4B @ 1d8ad4ca)
in transformers, FP32 or BF16 on the CPU, on tests/fixtures/reference_texts.json.

What sentence-transformers runs for this model, without the library: the
Hugging Face tokenizer (EOS appended by its post-processor, so texts marked
`truncate` are cut to 8191 ids + EOS like the extension), one text per forward
(no padding), the last token's final hidden state, L2-normalized. Writes
`<out>.json` (ids and metadata) and `<out>.f32` (128 x 4096 float32 rows).

    python3 -I tools/reference/hf_reference.py \
        --model $WEIGHTS/gufoext-qwen3-embedding-4b-bf16 \
        --texts tests/fixtures/reference_texts.json --dtype float32 --out ref-fp32

Memory: FP32 needs about 32 GB of RAM and BF16 about 16 GB, both over the
12 GiB per-job cap in force on the GPU host on 2026-12-10, so this is a
GPU-phase item (or a CPU run once the host's memory is free). Written, not run.
Requires: torch, transformers, tokenizers, numpy.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--texts", required=True)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with open(args.texts, "rb") as f:
        texts_bytes = f.read()
    fixture = json.loads(texts_bytes)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = transformers.AutoModel.from_pretrained(
        args.model, local_files_only=True, torch_dtype=getattr(torch, args.dtype))
    model.eval()
    rows, meta = [], []
    for entry in fixture["texts"]:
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
        rows.append((vec / np.linalg.norm(vec)).astype("<f4"))
        meta.append({"id": entry["id"], "n_ids": len(ids), "full_ids": full,
                     "seconds": round(time.time() - start, 3), "ids": ids})
        print(f"{entry['id']}: {len(ids)} ids", flush=True)
    matrix = np.stack(rows)
    matrix.tofile(args.out + ".f32")
    with open(args.out + ".json", "w") as f:
        json.dump({"schema": "qwen3_embedding_4b.hf-reference.v1", "dtype": args.dtype,
                   "transformers": transformers.__version__, "torch": torch.__version__,
                   "texts_sha256": hashlib.sha256(texts_bytes).hexdigest(),
                   "vectors_sha256": hashlib.sha256(matrix.tobytes()).hexdigest(),
                   "texts_meta": meta}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
