# Quality

What has been measured for 0.1.0, what is derived from the 8B extension, and
what has not been run. Nothing below ran on a GPU: the HIP targets are
compiled only. Evidence labels: **written** (code exists, not built), **compiled**,
**cpu-tested** (run on the CPU, result observed), **measured** (run on the
device), **assumed**. The kernel audit is in [ENGINE](ENGINE.md).

## Gates

The thresholds were fixed before any GPU run. Each states its state now.

| Gate | Threshold | State now |
| --- | --- | --- |
| G1 tokenizer | ids equal to the Hugging Face tokenizer on every NFC case of `tests/fixtures/tokenizer_golden.json` (262 gated cases), truncation to 8,191 ids + EOS | **pass**, cpu-tested with the real 4B GGUF ([details](#tokenizer)) |
| G1b reference ids | the extension's input preparation gives exactly the ids llama.cpp b9925 embedded, for all 128 texts of the frozen set, and for the 56 queries also through the `prompt_name` route (two text parts) | **pass**, cpu-tested (`qwen3_embedding_4b.reference`, [details](#prompt-route)) |
| CPU tests | every `cpu`-labelled test passes with the real GGUF; the `_without_model` entries pass without it | **pass**, cpu-tested ([STATUS](STATUS.md)) |
| G2 kernels | `qwen3_embedding_4b.ops_hip` passes on gfx1151 at the 4B widths (`[4B]`) and at the 8B widths (`[8B]`) | **not run** (written and compiled; hardware step H1) |
| G3 llama.cpp parity | each of the 128 frozen texts alone, from llama.cpp's ids, against llama.cpp b9925 on the CPU (same Q8_0 GGUF), default `exact` mode: min cosine >= 0.999 and mean >= 0.9995; packed batches against alone: min >= 0.9999. This is the filing gate. | **not run** (hardware step H2) |
| G3r pre-decided relaxation | used only if G3's minimum fails: min >= 0.998 and mean >= 0.9995, packed against alone >= 0.9999, and, when the FP32 reference exists, the GPU's minimum against FP32 is no lower than llama.cpp's minimum against FP32 minus 0.0005. Anything worse is not filed. | not applicable until G3 runs |
| G4 FP32 parity | the GPU vectors against the original checkpoint in FP32 (`Qwen/Qwen3-Embedding-4B` @ `5cf2132a`): mean >= 0.999, min >= 0.995 over the captured rows; llama.cpp against FP32 reported beside it | **not run**: no FP32 reference was captured ([below](#fp32-reference)) |
| G5 serve | the installed module answers a real `POST /v1/embeddings`; `serve_parity.py --prompt-name` passes G3's thresholds over HTTP; the model card's example scores are reported, not gated | **not run** (hardware step H3) |

The 4B gate is the 8B extension's, kept unchanged. On the 8B the same engine
measured min 0.999063 and mean 0.999743, so the minimum cleared G3 by 0.00006;
nothing says the 4B has more margin. G3r is fixed here, in advance, so that a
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
(`tools/reference/hf_reference.py`, `Qwen/Qwen3-Embedding-4B` @ `5cf2132a`,
what sentence-transformers computes), was **not captured**: its weights
reached the Library only after the capture slot of the coding round had
closed. Its 15 GiB of FP32 weights plus attention transients on the 8,192-token
texts need a 40 GiB kit job (short texts first, clean stop after 1,800 s; 120
short texts are the minimum). `tools/reference/g4_compare.py` skips and counts
rows missing from the FP32 file and has a mode that compares llama.cpp
against FP32 without GPU vectors. Until R2 exists, G4 is not run and G3r has
no FP32 anchor: it falls back to its first three conditions, which the filer
must state. The launch command is in [HARDWARE](HARDWARE.md).

## Memory

From the code's own allocation expressions (cpu-tested, pinned by
`config_test`; see [ENGINE](ENGINE.md) section 5): weights 4,273,711,264
bytes and scratch 2,302,845,956 bytes at 8,192 batch tokens, 6.58 GB before
the HIP runtime's own allocations. Resident and peak figures are **assumed**
(about 6.6 GB and 7.1 GB) until H2 and H3 measure them.

## Not verified

- Any GPU execution: kernels at the 4B widths, end-to-end vectors, memory use
  and speed on Gufo v0.41.0 ([HARDWARE](HARDWARE.md)).
- The 8B regression through this engine on the GPU (`golden_hip_test
  --geometry 8b`): only the CPU parts (config, tensors, binding, memory
  plan) have run.
- The FP32 reference (G4) and a retrieval slice.
- `gufo extension install` by URL and `gufo model install`.
- The kernel audit is a reading, with no second reviewer.
