# GPU phase on gfx1151

Everything below needs the GPU. H1 to H4 ran for 0.1.0 on 2026-12-13 and
every gate passed; the results are in
[QUALITY](QUALITY.md#gpu-run-2026-12-13); the FP32 reference was captured
and G4 passes ([QUALITY](QUALITY.md#fp32-reference)). The README's `gufo
model install` route is what remains (see
[QUALITY](QUALITY.md#not-verified)). Each step
names its command, its gate and what a pass or a failure means. Order: H1,
H2, H3, then H4 if time allows; stop at the first failed gate, fix it in the
worktree, push, restage, rebuild ([RECIPES](RECIPES.md)) and rerun. The gates
were fixed before any GPU run ([QUALITY](QUALITY.md)).

Variables (`WORK` is the scratch directory and `WEIGHTS` the weights
directory of the GPU host):

```sh
WORK=/path/to/scratch; WEIGHTS=/path/to/weights
E=$WORK/qwen3-embedding-4b                         # one directory per extension
EXT=$E/repo; B=$E/build                            # staged checkout, in-tree build
GGUF=$WEIGHTS/gufoext-qwen3-embedding-4b-q8-gguf/Qwen3-Embedding-4B-Q8_0.gguf
GPU="--allow-gpu /dev/dri/renderD128"              # the one render node
```

## H0. Preconditions

- The GPU is free: no other job holds the device and no production model is
  loaded on it.
- `/nix` free >= 40 GB and `MemAvailable` >= 30 GiB (RECIPES section 2).
- The build at the commit under test exists ([RECIPES](RECIPES.md) sections
  3 to 5), and the module is installed (section 6).
- The weights are 4.28 GB and are read from the weights directory without a
  copy. GPU-visible memory must hold them plus scratch (about 6.6 GB in all,
  assumed; the load report prints the real figures).

## H1. G2: kernels (`ops_hip_test`)

```sh
nix develop $WORK/sdk/checked-profile --command runtime-test $GPU -- \
  env QWEN3_EMBEDDING_4B_MODEL=$GGUF \
  ctest --test-dir $B -R '^qwen3_embedding_4b\.ops_hip$' --output-on-failure -V
```

Gate: the test passes. Its lines are tagged `[8B]` (the 8B extension's own
checks, which passed on this GPU in its repository), `[4B]` (the same at hidden
2560 and FFN 9728, the output projection with K 4096, and the sweep for n = 1,
7, 31, 32, 64, 512) and `[rows]` ([ENGINE](ENGINE.md) section 4).

- A `[4B]` failure is a kernel bug at a width the 8B never ran. The one
  place the audit marked new is the small-batch GEMM's half-full last K tile
  at K 2560 and 9728 (n = 7 and 31). Fix it generally (a parameter or a
  remainder path, never a 4B-only branch), rerun at both geometries and list
  the change in `UPSTREAM.md`.
- If only `[rows]` fails, the forward pass of both geometries is unaffected, but
  the "rows are unbounded" statement in `CheckKernelGeometry` and ENGINE.md
  must be corrected.
- An `[8B]` failure is a regression of the shared kernels.

## H2. G3: llama.cpp parity on the frozen set (`golden_hip_test`)

```sh
nix develop $WORK/sdk/checked-profile --command runtime-test $GPU -- \
  env QWEN3_EMBEDDING_4B_MODEL=$GGUF \
  ctest --test-dir $B -R '^qwen3_embedding_4b\.golden_hip$' --output-on-failure -V
# the same binary with both activation modes and the vectors saved:
$B/extensions/build/qwen3_embedding_4b/build/qwen3_embedding_4b_golden_hip_test \
  --activations exact,llamacpp-q8 --save golden-0.1.0.jsonl
```

Gates (in `tests/golden_hip_test.cpp`):

- G3: each of the 128 texts alone, from llama.cpp's ids, against
  `tests/fixtures/reference_llamacpp_b9925.f32`: min cosine >= 0.999 and
  mean >= 0.9995.
- Batch consistency: the 120 short texts in packed batches against alone,
  min >= 0.9999.
- Reported: G3r (min >= 0.998, mean >= 0.9995) beside G3, per-group minimum
  and mean, the five worst texts, ms per text, nearest-passage agreement for
  the 56 queries, the load line (weights, scratch) and peak GPU memory.

If G3's minimum fails in `exact`: apply [QUALITY](QUALITY.md#gates) G3r exactly
as written, with the measured numbers, and say "gate G3r" wherever the result
is quoted. If it also fails G3r, nothing is filed: return "parity-fail" with
the per-text table. If it passes in `llamacpp-q8` only, that is the
reference's activation rounding: report both modes.

If an FP32 reference exists (below), compare with it on the CPU:

```sh
python3 -I $EXT/tools/reference/g4_compare.py --fixtures $EXT/tests/fixtures \
  --fp32 <the hf_reference.py --out prefix> --golden golden-0.1.0.jsonl --out g4.json
```

G4: mean >= 0.999 and min >= 0.995 over the captured rows, with llama.cpp
against FP32 beside it (it separates the Q8_0 quantisation error from kernel
error). Without the FP32 file G4 is "not run".

### The FP32 reference (CPU kit job, not a GPU job)

`tools/reference/hf_reference.py` on `Qwen/Qwen3-Embedding-4B` @ `5cf2132a`
(weights directory `gufoext-qwen3-embedding-4b-bf16`) in FP32 on the CPU:
15 GiB of weights plus attention transients, a 40 GiB job of at most 40
minutes (`--budget-seconds 1800`, short texts first, 120 short texts are the
minimum). It needs no GPU, so where the host offers a CPU lane it can run
beside H1. Copy its output to `tests/fixtures/reference_hf_fp32.{json,f32}`,
then run `g4_compare.py --fp32 <prefix>` without `--golden` for llama.cpp
against FP32 into `docs/artifacts/fp32-compare.json`.

## H3. G5: end-to-end serve, `gufo serve embedding`

The module is installed with the v0.41.0 SDK into a fresh store (RECIPES
section 6). Serve a directory holding the GGUF (a symlink) and the pinned
`config_sentence_transformers.json` (SHA-256 `10667c72...6c961`):

```sh
D=$E/serve-model
runtime-test $GPU -- env HOME=$E/modules-gpu/home GUFO_EXTENSIONS_DIR=$E/modules-gpu/store \
  $WORK/sdk/gufo-0.41.0/bin/gufo serve embedding \
  --model $D --served-model-name qwen3-embedding-4b --port 18094 &
python3 -I $EXT/tools/reference/serve_parity.py --url http://127.0.0.1:18094 \
  --fixtures $EXT/tests/fixtures --out serve-parity-0.1.0.json --prompt-name
python3 -I $EXT/tools/reference/serve_bench.py --url http://127.0.0.1:18094 \
  --fixtures $EXT/tests/fixtures --out serve-bench.json
```

Gates: `gufo diagnose --section extensions --json` lists provider
`qwen3-embedding-4b` as available; every request returns 200; G3 over HTTP
(joined text: min >= 0.999 and mean >= 0.9995) and the same bar for the
`prompt_name` route of the 56 queries; an over-limit text returns 400
`context_length_exceeded` without `truncate` and 200 with it; an image part
returns `invalid_image_input`. Reported: the model card's four scores against
the card's and the CPU reference's; the load time; GPU memory idle, after
load and after the bench; latency of one short text and of the 8,192-token
text; throughput of 64 short texts in one request.

The README's own commands (`gufo extension install` by URL, `gufo model
install qwen3-embedding-4b`, serve by name) are not run here: `gufo model
install` downloads from the Hub, outside the weights library. Run them once as
written when the download is allowed, and confirm that a bare GGUF takes no
`prompt_name` (it has no `config_sentence_transformers.json`).

## H4. 8B regression through this engine (optional, cut first)

```sh
$B/extensions/build/qwen3_embedding_4b/build/qwen3_embedding_4b_golden_hip_test \
  --geometry 8b --model $WEIGHTS/qwen3-embedding-8b-q8-gguf/Qwen3-Embedding-8B-Q8_0.gguf \
  --fixtures <the 8B extension's tests/fixtures, read-only> \
  --activations exact,llamacpp-q8 --save golden-8b-regress.jsonl
```

Expected, from the 8B extension's own run: min 0.999063, mean 0.999743, and
the load line "weights 8.04 GB, scratch 2.81 GB (attention 545.26 MB)". Equal
numbers show the 8B path unchanged. This is the only GPU evidence for the
8B geometry; without it the docs make no claim beyond the CPU tests.

## After the GPU phase

Update `docs/STATUS.md`, `docs/QUALITY.md` and the README table with the
measured values and dates (done for 0.1.0); tag the release; compute the
registry digest on a clean clone of the tag; write the registry entry's
notes from the measured values.
