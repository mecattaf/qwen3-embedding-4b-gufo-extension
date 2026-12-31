# qwen3-embedding-4b-gufo-extension

A community [Gufo](https://github.com/gufo-org/gufo) extension that serves
[Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF)
from its official Q8_0 GGUF through `gufo serve embedding` and
`POST /v1/embeddings` on AMD gfx1151, Linux only.

Status: 0.1.3. It is a sibling of the
`qwen3_embedding_8b` extension: the same engine with the model shape passed at
run time and set to Qwen3-Embedding-4B (hidden 2560, FFN 9728), under its own
name, provider id and model key (see `UPSTREAM.md`). It compiles against Gufo
v0.41.0 (host and HIP targets), its CPU tests pass, and the tokenizer gives
llama.cpp's ids on all 128 reference texts. On gfx1151 its kernel tests pass
at the 4B and 8B widths, its vectors match a llama.cpp b9925 CPU reference
of the same GGUF (min cosine 0.999263, mean 0.999728 over 128 texts, in
process and over `gufo serve embedding`), and it serves with 7.14 GB of
GPU-visible memory ([QUALITY](docs/QUALITY.md#gpu-run-2026-12-13)).

- Extension `qwen3_embedding_4b`, provider `qwen3-embedding-4b`, model IDs
  `qwen3-embedding-4b` and `Qwen3-Embedding-4B`, model key `gguf:qwen3_embedding_4b`.
  One HIP provider; there is no CPU provider and no CPU-served model ID.
  The 8B extension owns the key `gguf:qwen3` and the registry extension
  `qwen3_embedding` by twstagg (Qwen3-Embedding-0.6B, safetensors) owns
  `safetensors:qwen3_embedding`; the three keys differ, so they install side
  by side, and each probe accepts only its own shape.
- `--model` takes the `.gguf` file or a directory holding exactly one. The
  probe accepts only the Qwen3-Embedding-4B geometry (36 layers, hidden 2560,
  32/8 heads of 128, FFN 9728, last-token pooling, EOS appended, no LM head)
  with Q8_0 matrices.
- `prompt_name` (`query`, `document`) works when `--model` is a directory
  with the GGUF and the checkpoint's `config_sentence_transformers.json`; the
  prompt and the input are joined and tokenized as one string, as
  sentence-transformers does. See the
  [guide](docs/qwen3-embedding-4b.md#queries-and-documents).
- Tokenization is a port of llama.cpp's Qwen2 byte-level BPE (build 9925).
  It gives the Hugging Face tokenizer's ids on every NFC case of the fixture;
  the two documented differences are NFC normalization and `</s>` read as a
  control token.

```sh
gufo extension install qwen3_embedding_4b --yes   # once listed; or <this repository's URL>@<commit of tag v0.1.3>
gufo diagnose --section extensions     # provider qwen3-embedding-4b: available
gufo model install qwen3-embedding-4b  # NOT RUN
gufo serve embedding --model qwen3-embedding-4b \
  --served-model-name qwen3-embedding-4b   # NOT RUN (by name)
```

The install (from a local checkout of the release sources) and `gufo
diagnose` were run with Gufo v0.41.0 into an empty store, and `gufo serve
embedding --model <directory>` served a directory
holding the GGUF and the checkpoint's `config_sentence_transformers.json`
on the GPU. `gufo model install` and serving by name have not been run
(they download from the Hub). `gufo model install` fetches the GGUF only, so `prompt_name` needs the
model directory the [guide](docs/qwen3-embedding-4b.md#queries-and-documents)
describes. The guide covers requests, prompts, truncation, `dimensions` and the
one option.

## Evidence

Every claim carries one label: **written**, **compiled**, **cpu-tested**
(run on the CPU, result observed), **measured** (run on the device) or
**assumed**. Details: [QUALITY](docs/QUALITY.md), [STATUS](docs/STATUS.md).

| Claim | Value | Label |
| --- | --- | --- |
| GGUF pinned | `Qwen/Qwen3-Embedding-4B-GGUF` @ `f4602530`, `Qwen3-Embedding-4B-Q8_0.gguf`, 4,279,660,224 B, SHA-256 `b60ae5ce...416949d` | measured (hashed), recorded in `models.lock.json` |
| Build | all ten manifest targets build against Gufo v0.41.0, zero warnings from this extension | compiled |
| CPU tests | 9 of 9 pass with the real GGUF; the four model tests skip without it | cpu-tested |
| Tokenizer ids equal to the Hugging Face tokenizer (G1) | 0 mismatches on 262 gated cases; the checkpoint's `tokenizer.json` hashes equal to the 8B's | cpu-tested |
| Reference ids (G1b) | 128 of 128 texts (45,807 ids) and 56 of 56 `prompt_name` queries give llama.cpp b9925's ids | cpu-tested |
| llama.cpp b9925 CPU vectors of the same GGUF, 128 x 2560 | committed as `tests/fixtures/reference_llamacpp_b9925.{json,f32}` | measured (CPU) |
| Kernels (G2) at widths 2560, 4096, 9728 and 12288 | `ops_hip` 102 of 102 checks pass on gfx1151; no kernel changed | measured |
| llama.cpp parity (G3), default `exact` | min 0.999263, mean 0.999728, 0 of 128 texts below 0.999; packed batches equal texts alone (1.000000) | measured |
| Serve (G5) | provider available; same parity over HTTP; `prompt_name` route min 0.999300 on 56 queries; over-limit and image requests refused as documented | measured |
| Memory | weights 4.27 GB, scratch 2.30 GB; GTT 7.14 GB with the server loaded; server RSS peak 4.43 GB at load, 254 MB ready | measured |
| Speed, one request at a time | 27 tokens 70 ms; 8,192 tokens 7.06 s (1,161 tokens/s); 64 short texts 1.70 s (37.7 texts/s); measured under CPU load from another job | measured |
| 8B checkpoint through this engine (`--geometry 8b`) | min 0.999063, mean 0.999743; vectors bit-identical to the 8B extension's | measured |
| FP32 parity (G4) against the original checkpoint | min 0.999570, mean 0.999813, closer to FP32 than the llama.cpp reference (min 0.998955, mean 0.999541) | measured |

## Building

Needs a Gufo whose extension SDK was built with HIP (ROCm), so that the
SDK provides the imported target `hip::host`; configure stops with a message
if it is missing. The kernels are the extension's own and target gfx1151: no
hipBLAS or hipBLASLt. C++20. No network access or downloads at build time.

## Gufo compatibility

Version 0.1.3 declares Gufo API 0.3.111 or later (Gufo v0.46.0, `bfb658d4`, is the
revision it was last built against and benchmarked on). Later 0.3 Gufo revisions accept it. For
Gufo v0.41.0 use [v0.1.0](https://github.com/mecattaf/qwen3-embedding-4b-gufo-extension/tree/v0.1.0).
The SDK provides `hip::host` through ROCm CLR. Rebuild the module for each Gufo.

Production code includes only promised headers: `<gufo/ext/embeddings.hpp>`,
`<gufo/ext/gguf_reader.hpp>`, `<gufo/ext/json.hpp>`,
`<gufo/ext/options.hpp>`, `<gufo/ext/registry.hpp>` and the generated
constants header. The HIP helpers the 8B extension took from
`<gufo/ext/experimental/...>` are now local copies (credited in
`THIRD_PARTY_NOTICES.md`). One test, `ops_hip_test`, still includes
`<gufo/ext/experimental/ggml_dequant.hpp>` for its CPU dequantization
reference; it is outside the promise and may change without a record.

Known to build:

| Gufo | Commit | API | Date |
| --- | --- | --- | --- |
| 0.41.0 | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | 0.3.76 | host and HIP targets built, CPU tests passed, module installed with the SDK, GPU tests and serve passed on gfx1151 (2026-12-13) |

## Tests

The tests are declared in `extension.json` and build with a Gufo checkout
(the extension SDK builds no tests), configured with
`-DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-embedding-4b-gufo-extension`.
CPU tests carry the label `cpu`; the two HIP tests (`ops_hip`, `golden_hip`)
carry `gpu` and `hip`.
No CPU test has `gpu`, `hip` or `npu` in a label (the input test is labelled
`prepare`, since any label with `input` in it contains `npu`), so
`ctest -LE gpu`, anchored patterns and the unanchored `-LE 'gpu|hip|npu'` all
select the same nine CPU tests (six binaries; three also run as
`_without_model` entries):

```sh
QWEN3_EMBEDDING_4B_MODEL=/path/to/Qwen3-Embedding-4B-Q8_0.gguf \
  ctest --test-dir build -L cpu -LE 'gpu|hip|npu' \
  -R '^qwen3_embedding_4b\.' --output-on-failure
```

Four of them need the GGUF (they read only its header and vocabulary) and
exit 77 (skipped) without `QWEN3_EMBEDDING_4B_MODEL`: `config`, `tokenizer`,
`probe` and `reference`. Of these, `config`, `probe` and `reference` first
run checks that need no GGUF, and the same binaries run those checks alone as
`config_without_model`, `probe_without_model` and `reference_without_model`
(synthetic configs, synthetic GGUFs, and the reference fixtures' SHA-256),
which pass without the weights. `inputs` and `batch_scheduler` need nothing.
The two HIP tests also exit 77 without a HIP device.

`tools/tokenizer_golden.py` regenerates `tests/fixtures/tokenizer_golden.json`
from the pinned `tokenizer.json` with the Hugging Face `tokenizers` library.
`tools/reference/` holds how the reference set was made and how the GPU
phase checks against it: `reference_texts.py` (the 128 frozen texts),
`llamacpp_reference.py` (the llama.cpp CPU capture), `llamacpp_probes.py`
(two reported checks on that reference: the `prompt_name` route and the model
card's texts), `serve_parity.py` (the same comparison over HTTP) and
`hf_reference.py` and `g4_compare.py` (the FP32 reference and its comparison). `docs/` holds [the guide](docs/qwen3-embedding-4b.md),
[quality](docs/QUALITY.md), [status](docs/STATUS.md), [the kernel
audit](docs/ENGINE.md), [the GPU steps](docs/HARDWARE.md) and [build
recipes](docs/RECIPES.md).

## Credits

- The Qwen team for Qwen3-Embedding-4B and its official GGUF (Apache-2.0).
- twstagg, whose registry extension `qwen3_embedding`
  (Qwen3-Embedding-0.6B) showed how to serve `prompt_name` from
  `config_sentence_transformers.json` and how to map media parts to their
  statuses. Its rule of encoding each text part on its own, which worked
  around a merge in Gufo's in-tree Qwen tokenizer, was followed here at
  first and then dropped (decision D1): this extension's tokenizer gives the
  reference ids for the joined string, so it joins the parts.
- The author's own `qwen3_embedding_8b` extension, whose engine this is.
- The Gufo contributors: the EmbeddingGemma 2 extension's batch scheduler and
  provider shape, the v0.41.0 HIP helpers, and `lfm3-gufo-extension`'s Q8_0
  HIP kernels.
- The llama.cpp contributors: the Qwen2 BPE tokenizer and Unicode tables
  (build 9925), and llama.cpp itself as the reference implementation.

Sources, revisions and license texts: `THIRD_PARTY_NOTICES.md` and
`UPSTREAM.md`.

## License

MIT; see `LICENSE`. Code adapted from Gufo, lfm3-gufo-extension, llama.cpp
and twstagg's qwen3-embedding-gufo-extension is listed with its license in
`THIRD_PARTY_NOTICES.md`. Provenance: `UPSTREAM.md`. The model weights are
Apache-2.0 and are not part of this repository.
