# qwen3-embedding-4b-gufo-extension

A community [Gufo](https://github.com/gufo-org/gufo) extension that serves
[Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF)
from its official Q8_0 GGUF through `gufo serve embedding` and
`POST /v1/embeddings` on AMD gfx1151 (Strix Halo), Linux only.

Status: 0.1.0 is in development. The tree is imported from the
`qwen3_embedding_8b` 0.2.0 extension (see `UPSTREAM.md`) with the shape set to
Qwen3-Embedding-4B (hidden 2560, FFN 9728). It compiles against Gufo v0.41.0
(host and HIP targets) and its CPU tests pass; **nothing has run on a GPU yet**
and no vector has been compared with a reference for the 4B.

- Extension `qwen3_embedding_4b`, provider `qwen3-embedding-4b`, model IDs
  `qwen3-embedding-4b` and `Qwen3-Embedding-4B`, model key `gguf:qwen3_embedding_4b`.
  (The registry extension `qwen3_embedding` by twstagg serves
  Qwen3-Embedding-0.6B from safetensors; the two install side by side.)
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
gufo extension install /path/to/qwen3-embedding-4b-gufo-extension --yes
gufo diagnose --section extensions   # provider qwen3-embedding-4b: available
gufo model install qwen3-embedding-4b
gufo serve embedding --model qwen3-embedding-4b \
  --served-model-name qwen3-embedding-4b
```

These commands have not been run yet. `gufo model install` fetches the
GGUF only, so `prompt_name` needs the model directory the
[guide](docs/qwen3-embedding-4b.md#queries-and-documents) describes. The
guide covers requests, prompts, truncation and the one option.

## Evidence

Every claim carries one label: **read** (checked in code or metadata),
**compiled**, **cpu-tested** (run on the CPU, result observed), **measured**,
or **not yet measured**.

| Claim | Value | Label |
| --- | --- | --- |
| GGUF pinned | `Qwen/Qwen3-Embedding-4B-GGUF` @ `f4602530`, `Qwen3-Embedding-4B-Q8_0.gguf`, 4,279,660,224 B, SHA-256 `b60ae5ce...416949d` | read (Hub metadata), recorded in `models.lock.json` and `docs/artifacts/model-pins.json` |
| Tokenizer ids equal to the Hugging Face tokenizer | `tests/fixtures/tokenizer_golden.json`, generated for the 8B; the 4B `tokenizer.json` has the same SHA-256 | read (checksum compared) |
| Everything else (GPU kernels, parity against llama.cpp and FP32, end-to-end serve, memory, speed) | - | not yet measured |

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
constants header. The HIP helpers the 8B extension took from
`<gufo/ext/experimental/...>` are now local copies (credited in
`THIRD_PARTY_NOTICES.md`). One test, `ops_hip_test`, still includes
`<gufo/ext/experimental/ggml_dequant.hpp>` for its CPU dequantization
reference; it is outside the promise and may change without a record.

Known to build:

| Gufo | Commit | API | Date |
| --- | --- | --- | --- |
| 0.41.0 | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | 0.3.76 | host and HIP targets built, CPU tests passed (this release, 2026-12-13); GPU not run |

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
`hf_reference.py` (the FP32 reference, not run yet).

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
