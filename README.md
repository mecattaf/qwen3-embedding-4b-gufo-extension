# qwen3-embedding-4b-gufo-extension

A community [Gufo](https://github.com/gufo-org/gufo) extension that serves
[Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF)
from its official Q8_0 GGUF through `gufo serve embedding` and
`POST /v1/embeddings` on AMD gfx1151 (Strix Halo), Linux only.

Status: 0.2.0 is in development. It compiles against Gufo v0.41.0 (host and
HIP targets), its CPU tests pass, and llama.cpp reference vectors for a
frozen 128-text set are captured on the CPU; **its GPU path has not been run
on v0.41.0**. 0.1.0 ran on Gufo v0.33.0; its quality figure is declared
below, not re-measured. See [docs/STATUS.md](docs/STATUS.md),
[docs/QUALITY.md](docs/QUALITY.md) and, for what is left,
[docs/HARDWARE.md](docs/HARDWARE.md).

- Extension `qwen3_embedding_4b`, provider `qwen3-embedding-4b`, model IDs
  `qwen3-embedding-4b` and `Qwen3-Embedding-4B`, model key `gguf:qwen3`.
  (The registry extension `qwen3_embedding` by twstagg serves
  Qwen3-Embedding-0.6B from safetensors; the two install side by side.)
- `--model` takes the `.gguf` file or a directory holding exactly one. The
  probe accepts only the Qwen3-Embedding-4B geometry (36 layers, hidden 4096,
  32/8 heads of 128, FFN 12288, last-token pooling, EOS appended, no LM head)
  with Q8_0 matrices.
- `prompt_name` (`query`, `document`) works when `--model` is a directory
  with the GGUF and the checkpoint's `config_sentence_transformers.json`; the
  prompt and the input are joined and tokenized as one string, as
  sentence-transformers does. See the
  [guide](docs/qwen3-embedding-4b.md#queries-and-documents).
- Tokenization is a port of llama.cpp's Qwen2 byte-level BPE (build 9925).
  It gives the Hugging Face tokenizer's ids on every NFC case of the fixture;
  see [QUALITY](docs/QUALITY.md#tokenizer) for the two documented
  differences (NFC normalization, and `</s>` read as a control token).

```sh
gufo extension install /path/to/qwen3-embedding-4b-gufo-extension --yes
gufo diagnose --section extensions   # provider qwen3-embedding-4b: available
gufo model install qwen3-embedding-4b
gufo serve embedding --model qwen3-embedding-4b \
  --served-model-name qwen3-embedding-4b
```

These commands have not been run for 0.2.0 (the module install was run from a
local path; [HARDWARE](docs/HARDWARE.md) H3). `gufo model install` fetches the
GGUF only, so `prompt_name` needs the model directory the
[guide](docs/qwen3-embedding-4b.md#queries-and-documents) describes. The
guide covers requests, prompts, truncation and the one option.

## Evidence

Every claim carries one label: **declared** (stated by an earlier build and
not re-checked here), **read** (checked in code or metadata), **compiled**,
**cpu-tested** (run on the CPU, result observed), **reference-captured** (a
reference implementation's output recorded), **measured**, or **not yet
measured**. Nothing has run on a GPU for 0.2.0.

| Claim | Value | Label |
| --- | --- | --- |
| GGUF pinned | `Qwen/Qwen3-Embedding-4B-GGUF` @ `69d0e58a`, `Qwen3-Embedding-4B-Q8_0.gguf`, 8,047,105,824 B, SHA-256 `d20ddc71...7deb4deb` | measured: `models.lock.json` from the Hub's LFS metadata; the same SHA-256 hashed from a local copy, 2026-12-10 |
| Host and HIP targets build against Gufo v0.41.0 | zero warnings from this extension's sources; a clean clone builds too | compiled, 2026-12-10 ([STATUS](docs/STATUS.md)) |
| Module builds with `gufo extension install` (v0.41.0 SDK, fresh store) | `Installed qwen3_embedding_4b 0.2.0` | compiled, 2026-12-10 |
| GGUF accepted by the probe and config reader | 398 tensors, 36 layers, vocabulary 151,665, last-token pooling, EOS appended | cpu-tested (header read), 2026-12-10 |
| Tokenizer ids equal to the Hugging Face tokenizer (`Qwen/Qwen3-Embedding-4B` @ `1d8ad4ca`) | every NFC case of `tests/fixtures/tokenizer_golden.json`; the prompt route; truncation to 8,192 ids | cpu-tested, 2026-12-10 ([QUALITY](docs/QUALITY.md#tokenizer)) |
| Reference vectors: llama.cpp b9925 on the CPU, same GGUF, 128 frozen texts | `tests/fixtures/reference_llamacpp_b9925.{json,f32}` | reference-captured, 2026-12-10 ([QUALITY](docs/QUALITY.md#reference-set)) |
| Tokenizer and input preparation give llama.cpp's ids on those 128 texts | 128/128 texts, 45,807 ids, 0 mismatches (text sent as one part); the `prompt_name` route (prompt and input as two parts, as Gufo sends them) gives the same ids for 56/56 queries ([QUALITY](docs/QUALITY.md#prompt-route)) | cpu-tested, 2026-12-10 |
| Why the parts are joined | encoding each part on its own, this extension's rule until decision D1, gave other ids for 3 of the 56 queries, and their vectors sat at cosine 0.9925 to 0.9979 from the joined string's ([STATUS](docs/STATUS.md#decisions-before-the-gpu-run)) | reference-captured (llama.cpp CPU), 2026-12-10 |
| Model card scores (two queries x two passages) | 0.7510 / 0.0727 / 0.0874 / 0.6323 against the published 0.7493 / 0.0751 / 0.0880 / 0.6318 (largest difference 0.0023) | reference-captured (llama.cpp CPU, same GGUF), 2026-12-10; GPU path not run |
| Vectors match llama.cpp b9925 | cosine >= 0.999508 on 128 texts | **declared** by 0.1.0, from the author's production build on Gufo v0.33.0 (`77dff828`); its texts and vectors were not carried over. Not yet measured on v0.41.0: the GPU test against the new reference is written, not run; it gates on 0.1.0's own thresholds (min >= 0.999, mean >= 0.9995) and reports 0.999508 as the target |
| Vectors match the FP32 original checkpoint | - | not yet measured (needs more than the 12 GiB per-job memory of 2026-12-10, or the GPU phase) |
| GPU kernels (`ops_hip_test`), end-to-end serve, memory, throughput | - | not yet measured ([HARDWARE](docs/HARDWARE.md)) |

## Building

Needs a Gufo whose extension SDK was built with HIP (ROCm), so that the
SDK provides the imported target `hip::host`; configure stops with a message
if it is missing. The kernels are the extension's own and target gfx1151: no
hipBLAS or hipBLASLt. C++20. No network access or downloads at build time.

## Gufo compatibility

The `api_version` `>= 0.3.76` in `extension.json` is a floor only: the 0.3
minor must match the host's, and later 0.3 revisions only add promised API.
The promise is source compatibility; rebuild the module for each Gufo.

Production code includes only promised headers: `<gufo/ext/embeddings.hpp>`,
`<gufo/ext/gguf_reader.hpp>`, `<gufo/ext/json.hpp>`,
`<gufo/ext/options.hpp>`, `<gufo/ext/registry.hpp>` and the generated
constants header. The HIP helpers 0.1.0 took from
`<gufo/ext/experimental/...>` are now local copies (credited in
`THIRD_PARTY_NOTICES.md`). One test, `ops_hip_test`, still includes
`<gufo/ext/experimental/ggml_dequant.hpp>` for its CPU dequantization
reference; it is outside the promise and may change without a record.

Known to build:

| Gufo | Commit | API | Date |
| --- | --- | --- | --- |
| 0.41.0 | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | 0.3.76 | 2026-12-10 (0.2.0): host and HIP targets built, CPU tests passed; GPU not run |
| 0.33.0 | `77dff828be02a498e9951694f31b024e7ac87119` | 0.2.21 | 0.1.0, as the source extension `qwen3_embedding` |

## Tests

The tests are declared in `extension.json` and build with a Gufo checkout
(the extension SDK builds no tests), configured with
`-DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-embedding-4b-gufo-extension`.
CPU tests carry the label `cpu`; the two HIP tests carry `gpu` and `hip`.
No CPU test has `gpu`, `hip` or `npu` in a label (the input test is labelled
`prepare`, since any label with `input` in it contains `npu`), so
`ctest -LE gpu`, anchored patterns and the unanchored `-LE 'gpu|hip|npu'` all
select the same nine CPU tests:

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
`hf_reference.py` (the FP32 reference, not run yet). The GPU steps are listed in [docs/HARDWARE.md](docs/HARDWARE.md).

## Credits

- The Qwen team for Qwen3-Embedding-4B and its official GGUF (Apache-2.0).
- Tristin Stagg (twstagg), whose registry extension `qwen3_embedding`
  (Qwen3-Embedding-0.6B) showed how to serve `prompt_name` from
  `config_sentence_transformers.json` and how to map media parts to their
  statuses. Its rule of encoding each text part on its own, which worked
  around a merge in Gufo's in-tree Qwen tokenizer, was followed here at
  first and then dropped (decision D1): this extension's tokenizer gives the
  reference ids for the joined string, so it joins the parts.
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
