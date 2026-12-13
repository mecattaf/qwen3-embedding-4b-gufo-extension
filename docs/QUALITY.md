# Quality

What has been measured for 0.1.0, what is derived from the 8B extension, and
what has not been run. The GPU steps H1 to H4 ran on gfx1151 on 2026-12-13
(Gufo v0.41.0, Linux 7.4.0-rc6) in one kit job, output
`$WORK/gpu-kit/out/e4b-gpu-chain-20261213T014427Z` (one subdirectory per step); the results are in
[GPU run](#gpu-run-2026-12-13). Evidence labels: **written** (code exists, not built), **compiled**,
**cpu-tested** (run on the CPU, result observed), **measured** (run on the
device), **assumed**. The kernel audit is in [ENGINE](ENGINE.md).

## Gates

The thresholds were fixed before any GPU run. Each states its state now.

| Gate | Threshold | State now |
| --- | --- | --- |
| G1 tokenizer | ids equal to the Hugging Face tokenizer on every NFC case of `tests/fixtures/tokenizer_golden.json` (262 gated cases), truncation to 8,191 ids + EOS | **pass**, cpu-tested with the real 4B GGUF ([details](#tokenizer)) |
| G1b reference ids | the extension's input preparation gives exactly the ids llama.cpp b9925 embedded, for all 128 texts of the frozen set, and for the 56 queries also through the `prompt_name` route (two text parts) | **pass**, cpu-tested (`qwen3_embedding_4b.reference`, [details](#prompt-route)) |
| CPU tests | every `cpu`-labelled test passes with the real GGUF; the `_without_model` entries pass without it | **pass**, cpu-tested ([STATUS](STATUS.md)) |
| G2 kernels | `qwen3_embedding_4b.ops_hip` passes on gfx1151 at the 4B widths (`[4B]`) and at the 8B widths (`[8B]`) | **pass**, measured: 102 of 102 checks (48 `[4B]`, 33 `[8B]`, 9 `[rows]`, 12 shared), 7.3 s ([H1](#h1-kernels)) |
| G3 llama.cpp parity | each of the 128 frozen texts alone, from llama.cpp's ids, against llama.cpp b9925 on the CPU (same Q8_0 GGUF), default `exact` mode: min cosine >= 0.999 and mean >= 0.9995; packed batches against alone: min >= 0.9999. This is the filing gate. | **pass**, measured: min 0.999263, mean 0.999728, 0 of 128 below 0.999; packed vs alone 1.000000 ([H2](#h2-llamacpp-parity)) |
| G3r pre-decided relaxation | used only if G3's minimum fails: min >= 0.998 and mean >= 0.9995, packed against alone >= 0.9999, and, when the FP32 reference exists, the GPU's minimum against FP32 is no lower than llama.cpp's minimum against FP32 minus 0.0005. Anything worse is not filed. | **not used**: G3 passed (G3r also holds) |
| G4 FP32 parity | the GPU vectors against the original checkpoint in FP32 (`Qwen/Qwen3-Embedding-4B` @ `5cf2132a`): mean >= 0.999, min >= 0.995 over the captured rows; llama.cpp against FP32 reported beside it | **pass**, measured: `exact` min 0.999570, mean 0.999813 over 128 of 128 texts; llama.cpp b9925 against FP32 min 0.998955, mean 0.999541 ([below](#fp32-reference)) |
| G5 serve | the installed module answers a real `POST /v1/embeddings`; `serve_parity.py --prompt-name` passes G3's thresholds over HTTP; the model card's example scores are reported, not gated | **pass**, measured: min 0.999263, mean 0.999728 over HTTP; `prompt_name` route min 0.999300, mean 0.999715 on 56 queries ([H3](#h3-serve)) |

The 4B gate is the 8B extension's, kept unchanged. On the 8B the same engine
measured min 0.999063 and mean 0.999743, so the minimum cleared G3 by 0.00006;
the 4B cleared it by 0.00026 (min 0.999263). G3r is fixed here, in advance, so that a
shortfall caused only by the reference (llama.cpp rounds the activations
entering each Q8_0 matmul to Q8_0 blocks, the default `exact` mode does not)
is decided by a stated rule and not after the fact. If G3 fails in `exact`
but the `llamacpp-q8` mode reaches it, the gap is the reference's rounding:
record both modes. `golden_hip_test` and `serve_parity.py` print whether G3r
holds beside G3; the ctest gate remains G3.

## Tokenizer

Reference: the Hugging Face `tokenizers` library running `tokenizer.json`
(SHA-256 `83cdf8c3...6bb7feb8d`), `encode(text).ids` with special tokens
added, which is what sentence-transformers runs. The 4B checkpoint's
`tokenizer.json` has the same SHA-256 as the 8B's (hashed on the Library copy
of `Qwen/Qwen3-Embedding-4B` @ `5cf2132a`, measured), so the golden file
`tests/fixtures/tokenizer_golden.json`, written by
`tools/tokenizer_golden.py` for the 8B checkpoint, is valid unchanged.

The tokenizer under test is this extension's port of llama.cpp b9925, loaded
from the 4B Q8_0 GGUF. `qwen3_embedding_4b.tokenizer` checks it against 262
gated cases (handwritten 57, random 200 over a mixed alphabet, non-NFC 5 by
their NFC form), prompt routes, truncation and the special tokens. Two
differences from the Hugging Face tokenizer are known and reported, not
gated:

- **NFC.** `tokenizer.json` normalizes text to NFC first; llama.cpp, and so
  this port, does not. Clients that need identical ids for text that is not
  NFC should normalize it before sending.
- **`</s>`.** llama.cpp promotes vocabulary entry 128247 `</s>` to a control
  token by its text, so text containing `</s>` tokenizes it as one special
  token; the reference splits it as ordinary text.

## Reference set

`tests/fixtures/reference_texts.json` (SHA-256
`47bf3909c676ea7f4fe45a65c6fa8d2a70e84eab52cb7cd595db5d3cf0c1f5ef`, generator
`tools/reference/reference_texts.py`) is the frozen set, written for the 8B
extension and reused unchanged. It holds no dataset text:

| Group | Texts | Content |
| --- | --- | --- |
| query | 40 | English web-search queries, with the `query` prompt of `config_sentence_transformers.json` prepended |
| document | 40 | English passages, each answering the query of the same number (no prompt) |
| multilingual | 32 | a query (English instruction) and a passage in each of zh, ja, ko, ar, hi, ru, de, fr, es, pt, tr, vi, th, he, el, sw |
| edge | 8 | Python, JSON, a Markdown table, math, emoji with ZWJ sequences, whitespace runs with `\r\n`, literal chat-template special tokens, one word |
| long | 8 | passages of 1,024 to 8,192 ids and one of 8,881 ids marked `truncate` (cut to 8,191 + EOS) |

Reference R1: llama.cpp build 9925 on the CPU, the official Q8_0 GGUF
(`Qwen3-Embedding-4B-Q8_0.gguf`, 4,279,660,224 bytes, SHA-256
`b60ae5ce2dd6a0b77f82cadf21def1f310a3e10cde380ad0081b07a9d416949d`, checked
before the capture), no GPU device, prompt cache off:

```sh
llama-server -m Qwen3-Embedding-4B-Q8_0.gguf --embedding --pooling last \
  -c 8448 -b 8192 -ub 8192 -ngl 0 --device none -t 16 -tb 16 -fa on -np 1 \
  --no-cache-prompt --cache-ram 0 --host 127.0.0.1 --port <free> --no-webui
```

For each text, `POST /tokenize` gave the ids (EOS appended), texts marked
`truncate` were cut to 8,191 ids and the EOS, and `POST /embedding` with those
ids returned the raw pooled vector, which `tools/reference/llamacpp_reference.py`
normalized in float64 and stored as float32:

- `tests/fixtures/reference_llamacpp_b9925.f32`: 128 x 2560 little-endian
  float32 rows, SHA-256 `592094fa7a4f3d9cb3b74fd30ad55a4a7928dea00684560caef5bd2d44593ee5`;
- `tests/fixtures/reference_llamacpp_b9925.json`: per text the ids, the raw
  norm and the row's SHA-256; the server command, build and timings, with
  file basenames only (SHA-256 of the JSON
  `184c31c60c768a93574b3744f587945eb3e0ac7246d55bf94449db04ffbc4810`).

Captured 2026-12-13 on the CPU in two runs (reference-captured, measured):
the 120 short texts in 36.9 s (5.06 GB peak), the 8 long texts in 1,161 s
(14.26 GB peak, mapped model pages included). Checks recorded with the
capture:

- the server tokenizing a text itself gives the bit-identical vector, and
  repeating texts in another order gives bit-identical vectors (difference 0.0);
- the ids of all 128 texts equal the ids of the 8B's capture (45,807 ids, 0
  differences), as expected from the shared tokenizer;
- the rows have unit length (1 +- 2.3e-9);
- retrieval on the reference itself: for 55 of the 56 queries the nearest
  of the 56 paired passages is the query's own; `q-en-33` ("why is the sky
  blue") is nearest to the Russian passage on the same topic (`d-ru`), as in
  the 8B reference.

`qwen3_embedding_4b.reference` checks that the extension's tokenizer and
input preparation reach exactly these ids, so the GPU test, which runs from
them, measures the forward pass alone. Without the GGUF,
`qwen3_embedding_4b.reference_without_model` checks the fixtures: the text
fixture's and the vector file's SHA-256 equal the values in the metadata,
each of the 128 rows hashes to its `row_sha256`, and the rows are 2560
finite floats of unit length (cpu-tested).

What the reference is not: llama.cpp on the CPU rounds activations to Q8_0
blocks where the default `exact` mode does not, so how close the GPU lands is
unknown until H2 runs.

## Prompt route

Gufo sends a `prompt_name` prefix as its own text part ahead of the input
(read in Gufo v0.41.0). The extension joins the text parts and tokenizes the
joined string once, as sentence-transformers does and as Gufo's own
EmbeddingGemma 2 provider does. `qwen3_embedding_4b.reference` gates this: on
the 56 queries, two parts give exactly the ids llama.cpp tokenized for the
joined string (cpu-tested, 56/56).

Encoding each part on its own, the rule of the 0.6B `qwen3_embedding`
extension, would give the joined string's ids for 53 of the 56 queries. For
three it does not, because in the joined string the prompt's final `:` merges
with the start of the query under BPE. Measured on the llama.cpp reference
(`tools/reference/llamacpp_probes.py`, receipt `docs/artifacts/llamacpp-probes.json`):

| Query | Cosine, per-part vs joined | Score with its own passage, joined -> per-part | Nearest passage |
| --- | --- | --- | --- |
| `q-en-03` | 0.998503 | 0.8068 -> 0.8047 | own pair, both routes |
| `q-en-17` | 0.993207 | 0.7317 -> 0.7329 | own pair, both routes |
| `q-sw` | 0.996376 | 0.7997 -> 0.7982 | own pair, both routes |

That is 3 to 14 times the distance that G3's minimum (1 - 0.999) leaves for
kernel error, so on these queries the routing choice weighs more than the GPU
arithmetic.

## Model card

The card of `Qwen/Qwen3-Embedding-4B` publishes 2 x 2 scores for two queries
(with the `query` prompt) against two passages, computed with the original
checkpoint. The same four texts on the llama.cpp CPU reference with the
Q8_0 GGUF (reference-captured, reported, not gated):

| | Published | Q8_0, llama.cpp CPU |
| --- | --- | --- |
| "What is the capital of China?" vs Beijing passage | 0.7534 | 0.7479 |
| "What is the capital of China?" vs gravity passage | 0.1147 | 0.1143 |
| "Explain gravity" vs Beijing passage | 0.0320 | 0.0317 |
| "Explain gravity" vs gravity passage | 0.6258 | 0.6245 |

Largest difference 0.0055. `serve_parity.py` reports the same scores from the
GPU path in H3.

## FP32 reference

R2, the original checkpoint in FP32 on the CPU
(`tools/reference/hf_reference.py`, `Qwen/Qwen3-Embedding-4B` @ `5cf2132a`
from its BF16 safetensors, transformers 5.17.0, torch 2.14.1, what
sentence-transformers computes), was captured on 2026-12-13 in a CPU-only kit
job (`$WORK/gpu-kit/out/e4b-fp32-ref-20261213T014235Z`): all 128 texts, none cut by the time budget, in 678 s
with a peak RSS of 23.0 GiB. Its ids equal llama.cpp's for all 128 texts. It
is committed as `tests/fixtures/reference_hf_fp32.{json,f32}` (the kit's
`ref-fp32.*` files unchanged; the vector file's SHA-256
`bfb27e1ca7d76c15c9a3f461a465c25055b965c377781c3db190c276dd33fffd`).

`tools/reference/g4_compare.py` (on the CPU) gives
(`docs/artifacts/gpu-g4-0.1.0.json`; llama.cpp alone in
`docs/artifacts/fp32-compare.json`):

| Against FP32 | min | mean | worst text |
| --- | --- | --- | --- |
| GPU, `exact` (shipped) | 0.999570 | 0.999813 | `long-en-near-7900` |
| GPU, `llamacpp-q8` | 0.998838 | 0.999540 | `q-he` |
| llama.cpp b9925 CPU (R1) | 0.998955 | 0.999541 | `e-single-word` |

G4 **passes** in both modes (mean >= 0.999, min >= 0.995). The shipped
`exact` mode is closer to the FP32 checkpoint than the llama.cpp reference
is, on every group: the remaining distance between the GPU and R1 (G3 min
0.999263) is mostly R1's own error, from llama.cpp rounding the matmul
inputs to Q8_0. `llamacpp-q8` reproduces that rounding and lands where
llama.cpp lands. The own passage is the nearest one for 55 of the 56 queries
in FP32, in R1 and in both GPU modes.

## Memory

From the code's own allocation expressions (cpu-tested, pinned by
`config_test`; see [ENGINE](ENGINE.md) section 5): weights 4,273,711,264
bytes and scratch 2,302,845,956 bytes at 8,192 batch tokens. Measured on
gfx1151 (H2, H3): the load report prints "weights 4.27 GB, scratch 2.30 GB
(attention 545.26 MB)", equal to the expressions; GPU-visible memory (GTT)
goes from 17 MB idle to 7.14 GB with the server loaded and stays there
through the parity and speed runs; the peak in the in-process golden run is
7.05 GB. Details in [GPU run](#gpu-run-2026-12-13) and
`docs/artifacts/gpu-memory-0.1.0.json`.

## GPU run (2026-12-13)

One kit job ran H1 to H4 in order on gfx1151 with Gufo v0.41.0 (`06aea4c`,
API 0.3.76), Linux 7.4.0-rc6, at commit `6114ad8` (the sources of this
release; later commits add only documents). Kit output:
`$WORK/gpu-kit/out/e4b-gpu-chain-20261213T014427Z`, one subdirectory per step
(`e4b-gpu-ops`, `e4b-gpu-golden`, `e4b-gpu-serve`, `e4b-gpu-8b-regress`).
The job took 10 minutes 20 seconds of device time. The kernel log shows no
amdgpu reset, ring timeout or page fault in its window (read with
`journalctl -k`). A CPU-only job ran on the host's other kit lane during the
whole job, so the speed figures below were measured under CPU load; parity
and memory are unaffected.

### H1 kernels

`qwen3_embedding_4b.ops_hip`: **pass**, 102 of 102 checks in 7.3 s
(`e4b-gpu-ops/ctest-ops_hip.log`): 48 `[4B]` (hidden 2560, FFN 9728, the
output projection with K 4096, and the sweep for n = 1, 7, 31, 32, 64, 512,
including the small-batch GEMM's half-full last K tile at K 2560 and 9728
that the audit marked as never run), 33 `[8B]`, 9 `[rows]` (output rows that
fill no tile), and 12 shared (`QuantizeQ8Rows` bit-exact at K 2560, 4096,
9728 and 12288, `PromptHeads`, `Attention` n = 1 to 2100). Worst relative
error of a `[4B]` projection 4.1e-8, of any `[4B]` check 1.8e-7
(`ResidualNorm`), against a limit of 1e-5. No kernel was
changed: the audit's reading holds on the device, and "rows are unbounded"
in `CheckKernelGeometry` stands.

### H2 llama.cpp parity

`qwen3_embedding_4b.golden_hip` (ctest, default `exact` mode) and the same
binary with both activation modes and the vectors saved
(`e4b-gpu-golden/ctest-golden_hip.log`, `golden-both-modes.log`; per-text
cosines in `docs/artifacts/gpu-golden-0.1.0.json`):

| Mode | min | mean | max | below 0.999 | packed vs alone | G3 |
| --- | --- | --- | --- | --- | --- | --- |
| `exact` (default, shipped) | 0.999263 | 0.999728 | 0.999849 | 0 | 1.000000 | **pass** |
| `llamacpp-q8` (diagnostic) | 0.998955 | 0.999752 | 0.999872 | 1 (`q-he`) | 0.999478 | fails (min and batch) |

- `exact`, per group: query min 0.999656, document 0.999667, multilingual
  0.999300, edge 0.999263, long 0.999544. Worst five: `e-single-word`
  0.999263, `e-special-tokens` 0.999279, `q-he` 0.999300, `d-he` 0.999345,
  `long-en-near-7900` 0.999544. Nearest passage equal to the reference's for
  56 of 56 queries; own pair nearest for 55 of 56 (`q-en-33`, as in the
  reference itself).
- The gate used is **G3** (G3r also holds; it was not needed).
- `llamacpp-q8` rounds the matmul inputs to Q8_0 blocks as llama.cpp does.
  Here it does not bring the GPU closer to the reference: its minimum is
  lower (`q-he` 0.998955) and it is not batch-invariant (0.999478 < 0.9999),
  as on the 8B, where it raised the minimum instead. It stays a diagnostic
  option; the served default is `exact`. Exact against llamacpp-q8 per
  text: min 0.999260, mean 0.999728.
- Load: the first load read the GGUF over NFS with a partly cold page cache,
  81.7 s (upload 80.9 s); the second load in the same job 0.76 s. Weights
  4.27 GB, scratch 2.30 GB (attention 545.26 MB). Peak GTT 7.05 GB.
- Forward time per text alone (second run, `exact`): 38 ms for passages,
  65 ms for queries, 3.45 s on average for the eight long texts (1,024 to
  8,192 ids).

### H3 serve

The module installed with the v0.41.0 SDK into a fresh store;
`gufo serve embedding --model <directory with the GGUF and the pinned
config_sentence_transformers.json> --served-model-name qwen3-embedding-4b`
(`e4b-gpu-serve/`):

- `gufo diagnose --section extensions`: provider `qwen3-embedding-4b`
  available, from the module store.
- Ready 1.0 s after start (warm page cache): "loaded 4.27 GB of Q8_0 weights
  in 0.43 s, 2.30 GB scratch for 8192 tokens, warm-up 0.09 s, activations
  exact".
- `serve_parity.py --prompt-name` sends real `POST /v1/embeddings`
  requests (the first: 27 tokens, 2,560 dimensions, 200)
  (`docs/artifacts/gpu-serve-parity-0.1.0.json`): G3 over HTTP **pass**, min
  0.999263, mean 0.999728 over the 128 texts (the same as in process); the
  `prompt_name` route on the 56 queries min 0.999300, mean 0.999715, each
  equal to its joined text (largest difference 0.0).
- Model card (reported): over HTTP 0.7516 / 0.1155 / 0.0328 / 0.6257 against
  the published 0.7534 / 0.1147 / 0.0320 / 0.6258; largest difference 0.0019.
- `serve_bench.py` (`docs/artifacts/gpu-serve-bench-0.1.0.json`): an
  over-limit text gets 400 `context_length_exceeded`, and 200 with
  `truncate` (8,192 tokens); an image part gets 400 `invalid_image_input`.
  211 requests returned 200 and the two expected ones 400.
- Speed, client wall time on the serving host, one request at a time, under
  CPU load from the other lane: a 27-token text 70 ms (median of 10); the
  8,192-token text 7.06 s (1,161 tokens/s, median of 3); 64 short texts in
  one request 1.70 s (37.7 texts/s, 1,419 tokens/s). Against the 8B
  extension's figures (143 ms, 11.91 s, 2.93 s) that is 0.49, 0.59 and 0.58
  times; the 0.45 estimated from the FLOP count was low.
- Memory (`docs/artifacts/gpu-memory-0.1.0.json`): GTT 17 MB idle, 7.14 GB
  after load, unchanged after parity and the bench, 17 MB after exit. Server
  RSS peaks at 4.43 GB while it stages the weights and is 254 MB once ready.

### H4 8B regression

The Qwen3-Embedding-8B Q8_0 GGUF through this engine
(`golden_hip_test --geometry 8b`) against the 8B extension's own fixtures
(`e4b-gpu-8b-regress/`, `docs/artifacts/gpu-8b-regress-0.1.0.json`):
`exact` min 0.999063, mean 0.999743, max 0.999859; `llamacpp-q8` min
0.999524, mean 0.999826, packed vs alone 0.999646; load "weights 8.04 GB,
scratch 2.81 GB (attention 545.26 MB)", peak GTT 11.35 GB. All 256 vectors
(128 texts, two modes) are bit-identical to the 8B extension's own saved GPU
vectors. The run-time geometry leaves the 8B path unchanged. The test
binary exits 1 here because the `llamacpp-q8` batch check fails, exactly as
in the 8B extension's own run.

## Not verified

- A retrieval benchmark slice.
- `gufo model install qwen3-embedding-4b` and serving by name (it downloads
  from the Hub; H3 served a local directory with the pinned files).
- Speed on an otherwise idle host (H3 ran beside a CPU-only job), and cold
  start from an uncached file at a known read speed.
- Any Gufo other than v0.41.0.
- The kernel audit is a reading, with no second reviewer; the H1 run backs
  it on the device.
