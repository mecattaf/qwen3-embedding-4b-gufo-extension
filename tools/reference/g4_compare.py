#!/usr/bin/env python3
"""G4: compare the GPU vectors (golden_hip_test --save) and the llama.cpp
b9925 CPU reference with the original checkpoint in FP32
(tools/reference/hf_reference.py) on the frozen 128-text set (4B: 2560 wide).

Gate G4 (docs/QUALITY.md): the GPU vectors reach mean cosine >= 0.999 and min
>= 0.995 against the FP32 reference, per activation mode saved. Reported: the
llama.cpp CPU reference against the FP32 reference (Q8_0 quantization error
alone), per-group figures, the five worst texts, whether the FP32 reference's
ids equal llama.cpp's, and each source's nearest-passage agreement.

    python3 -I tools/reference/g4_compare.py --fixtures tests/fixtures \
        --fp32 ref-fp32 --golden golden-0.1.0.jsonl --out g4.json

Rows missing from the FP32 file (hf_reference.py --budget-seconds) are skipped
and counted; every figure is over the rows present in both sources. Without
--golden only the llama.cpp CPU reference is compared with FP32 (the Q8_0
quantization error alone). Requires: numpy.
"""
import argparse
import json
import sys

import numpy as np

G4_MEAN, G4_MIN = 0.999, 0.995


def unit(rows):
    rows = rows.astype(np.float64)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def summary(cosines, texts, worst=5):
    order = np.argsort(cosines)
    groups = {}
    for text, cosine in zip(texts, cosines):
        groups.setdefault(text["group"], []).append(float(cosine))
    return {
        "n": len(cosines), "min": float(cosines.min()), "mean": float(cosines.mean()),
        "max": float(cosines.max()),
        "groups": {g: {"n": len(v), "min": min(v), "mean": sum(v) / len(v)}
                   for g, v in sorted(groups.items())},
        "worst": [[texts[i]["id"], float(cosines[i])] for i in order[:worst]],
    }


def own_pair_nearest(vectors, texts):
    index = {t["id"]: i for i, t in enumerate(texts)}
    passages = [t["id"] for t in texts if t.get("pair") and t["id"].startswith("d-")]
    hits = total = 0
    for t in texts:
        if not t.get("pair") or not t["id"].startswith("q-") or t["pair"] not in index:
            continue
        q = vectors[index[t["id"]]]
        best = max(passages, key=lambda p: float(q @ vectors[index[p]]))
        hits += best == t["pair"]
        total += 1
    return [hits, total]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fixtures", default="tests/fixtures")
    parser.add_argument("--fp32", required=True, help="hf_reference.py --out prefix")
    parser.add_argument("--golden", help="golden_hip_test --save JSON lines (optional)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(f"{args.fixtures}/reference_texts.json", encoding="utf-8") as f:
        texts = json.load(f)["texts"]
    with open(f"{args.fixtures}/reference_llamacpp_b9925.json", encoding="utf-8") as f:
        llama_meta = json.load(f)
    n, dim = llama_meta["vectors"]["shape"]
    llama = unit(np.fromfile(f"{args.fixtures}/{llama_meta['vectors']['file']}",
                             dtype="<f4").reshape(n, dim))
    llama_index = {m["id"]: i for i, m in enumerate(llama_meta["texts_meta"])}
    with open(args.fp32 + ".json", encoding="utf-8") as f:
        fp32_meta = json.load(f)
    fp32_rows = np.fromfile(args.fp32 + ".f32", dtype="<f4")
    fp32 = unit(fp32_rows.reshape(-1, dim))
    fp32_index = {m["id"]: i for i, m in enumerate(fp32_meta["texts_meta"])}
    if len(fp32_index) != len(fp32):
        raise SystemExit("fp32 .json and .f32 disagree on the row count")

    common = [t for t in texts if t["id"] in fp32_index and t["id"] in llama_index]
    skipped = [t["id"] for t in texts if t["id"] not in fp32_index]
    llama_c = llama[[llama_index[t["id"]] for t in common]]
    fp32_c = fp32[[fp32_index[t["id"]] for t in common]]
    id_mismatch = [t["id"] for t in common
                   if fp32_meta["texts_meta"][fp32_index[t["id"]]]["ids"]
                   != llama_meta["texts_meta"][llama_index[t["id"]]]["ids"]]
    result = {
        "gate": {"mean": G4_MEAN, "min": G4_MIN},
        "fp32_reference": {k: fp32_meta.get(k) for k in
                           ("model", "revision", "dtype", "transformers", "torch",
                            "texts_sha256", "vectors_sha256")},
        "rows_compared": len(common), "rows_missing_from_fp32": len(skipped),
        "ids_missing_from_fp32": skipped,
        "ids_equal_llamacpp": len(common) - len(id_mismatch), "ids_differ": id_mismatch,
        "llamacpp_cpu_vs_fp32": summary(np.sum(llama_c * fp32_c, axis=1), common),
        "own_pair_nearest": {"note": "only over pairs fully present",
                             "fp32": own_pair_nearest(fp32_c, common),
                             "llamacpp_cpu": own_pair_nearest(llama_c, common)},
        "gpu_vs_fp32": {}, "pass": None,
    }
    if args.golden:
        modes = {}
        with open(args.golden, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                modes.setdefault(row["mode"], {})[row["id"]] = row
        order = [t["id"] for t in common]
        passed = True
        for mode, rows in modes.items():
            absent = [i for i in order if i not in rows]
            if absent:
                raise SystemExit(f"{args.golden}: mode {mode} lacks {len(absent)} texts")
            gpu = unit(np.asarray([rows[i]["embedding"] for i in order], dtype=np.float64))
            vs_fp32 = summary(np.sum(gpu * fp32_c, axis=1), common)
            vs_llama = np.sum(gpu * llama_c, axis=1)
            saved = np.asarray([rows[i]["cosine"] for i in order])
            vs_fp32["gate_pass"] = bool(vs_fp32["mean"] >= G4_MEAN and vs_fp32["min"] >= G4_MIN)
            vs_fp32["vs_llamacpp_recomputed"] = {
                "min": float(vs_llama.min()), "mean": float(vs_llama.mean()),
                "max_abs_diff_from_saved_cosine": float(np.abs(vs_llama - saved).max())}
            result["own_pair_nearest"]["gpu_" + mode] = own_pair_nearest(gpu, common)
            result["gpu_vs_fp32"][mode] = vs_fp32
            passed = passed and vs_fp32["gate_pass"]
        result["pass"] = passed
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "fp32_reference"}, indent=1))
    return 0 if result["pass"] in (None, True) else 1


if __name__ == "__main__":
    sys.exit(main())
