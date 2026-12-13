# Provenance

This extension serves Qwen3-Embedding-4B. It is the engine of the
`qwen3_embedding_8b` Gufo extension (release 0.2.0, the author's own earlier
repository `mecattaf/qwen3-embedding-8b-gufo-extension`, tag `v0.2.0`, commit
`0b2f6e0ebf736f0f9dabe04ea7e6133a8fefc9f0`) with the model shape changed to
the 4B's. That extension continued a
Qwen3-Embedding-8B extension written for Gufo v0.33.0, ported to v0.41.0
(extension API 0.3.76); its own provenance is in its `UPSTREAM.md`. Code
adapted from other projects is listed with sources, revisions and licenses in
`THIRD_PARTY_NOTICES.md`.

## What was imported

The 8B extension's tree at release 0.2.0 (imported from its development
commit `400a6d1`, whose `src/`, `tests/` outside the fixtures and
`extension.*` are identical to the published `v0.2.0`), without:

- `tests/fixtures/reference_llamacpp_b9925.{json,f32}`: llama.cpp vectors of
  the 8B model, useless for the 4B. They are re-captured for the 4B.
- `docs/STATUS.md`, `MIGRATION.md`, `REVIEW.md`, `HARDWARE.md`, `QUALITY.md`,
  `registry-entry-draft.md`, `docs/artifacts/` and `registry/`: records of the
  8B's own runs and filing.
- `models.lock.json`: the 8B's pin.

## What was changed

1. Mechanical rename: `qwen3_embedding_8b` to
   `qwen3_embedding_4b`, `qwen3-embedding-8b` to `qwen3-embedding-4b`,
   `QWEN3_EMBEDDING_8B` to `QWEN3_EMBEDDING_4B`, `Qwen3-Embedding-8B` to
   `Qwen3-Embedding-4B`, `docs/qwen3-embedding-8b.md` to
   `docs/qwen3-embedding-4b.md`. No behaviour change.
2. Shape and manifest:
   - `src/config.hpp`: hidden 4096 to 2560, feed-forward 12288 to 9728. Layers
     (36), heads (32/8 of 128), vocabulary (151665) and the 8,192-token limit
     are the same for both models. The Q width (32 x 128 = 4096) stays, so
     the 4B has non-square attention projections.
   - `src/hip/*` is unchanged apart from the rename (comment width in
     `encoder_runtime.hpp`). The kernels were run only at the 8B widths; the
     4B widths (K 2560 and 9728) are not run yet.
   - Tests: widths in `config_test`, `probe_test`, `reference_test` and
     `golden_hip_test`; new cases refuse an 8B-shaped GGUF (hidden 4096, FFN
     12288) and a 0.6B-shaped one (hidden 1024) naming the mismatched key.
     `ops_hip_test.cpp` is untouched.
   - `extension.json`: name, entry, targets, provider `qwen3-embedding-4b`,
     key `gguf:qwen3_embedding_4b` (the 8B extension owns `gguf:qwen3`, and
     a module install rejects a shared key, so both can be installed side by
     side), model ids, option, `models[]` pinned to
     `Qwen/Qwen3-Embedding-4B-GGUF` @ `f4602530`, version 0.1.0.
   - `models.lock.json`, `docs/artifacts/model-pins.json`: the 4B GGUF and
     checkpoint pins.
   - README and guide: widths, pins and evidence table rewritten; every claim
     of the 8B extension's own measurements was removed.
   - `tools/reference/llamacpp_probes.py`, `serve_parity.py`: the model card
     scores are the 4B card's; revisions in comments are the 4B checkpoint's
     (`5cf2132a`); `DIM` and row widths are 2560.
3. Kept as imported, on purpose: `tests/fixtures/reference_texts.json` and
   `tests/fixtures/tokenizer_golden.json`, and the two tools that write them
   (`tools/reference/reference_texts.py`, `tools/tokenizer_golden.py`). They
   name `Qwen/Qwen3-Embedding-8B` @ `1d8ad4ca` as the tokenizer source. The
   4B checkpoint's `tokenizer.json` has the same SHA-256
   (`83cdf8c3a34f68862319cb1810ee7b1e2c0a44e0864ae930194ddb76bb7feb8d`), so
   the fixtures are valid unchanged; the mechanical rename had altered them
   and step 2 restored the imported bytes (the reference text set is hashed
   by the reference fixtures).
4. The built-in `query`/`document` prompts of `src/probe.cpp` equal the 4B
   checkpoint's `config_sentence_transformers.json` at `5cf2132a`; no change.
5. Run-time geometry. The shape is one value, not
   compile-time constants; the kernels are unchanged. `docs/ENGINE.md` holds
   the kernel-by-kernel audit at the 4B and 8B widths.
   - `src/config.hpp`: `Geometry` (layers, hidden, feed_forward, heads,
     kv_heads, head_dim, vocab) replaces `kLayers`, `kHidden`,
     `kFeedForward`, `kHeads`, `kKvHeads`, `kHeadDim` and `kVocab`. The one
     shipped instance is `kQwen3Embedding4B`. `CheckConfig`, `CheckTensors`
     and `Weights::Bind` take a geometry; `WeightBytes(geometry)` is new.
   - `src/hip/encoder_runtime.*`: `EncoderOptions::geometry` (default the
     4B) drives the load checks, allocation, forward pass, pooling and L2
     normalisation. `Create` refuses a geometry outside the kernels' bounds
     (`gpu::CheckKernelGeometry`) before loading, instead of failing in the
     first layer. `Allocate` takes every size from `hip::PlanScratch` and
     checks that it allocated exactly that.
   - `src/hip/plan.hpp` (new, host-only): `kMaxSplitParts`,
     `kMaxSplitUnits`, `kDecodeKeys`, `kMaxDecodeSplits`, `kMinPromptSpan`,
     `kMaxPromptSplits`, `kNormItems`, `SplitActivationBytes`,
     `DenseWorkspaceBytes`, `SplitPartialBytes`, `PromptSplits` and
     `AttentionScratchBytes` moved here unchanged from `ops.hip`, `ops.hpp`
     and `q8_prefill.hpp` (LFM3 extension 23efc07), so CPU tests compute the
     sizes the runtime allocates.
   - General change: the split-input workspace is sized for the widest
     projection input, max(hidden, heads x head_dim, feed_forward), instead
     of the FFN width alone. Same bytes for the 4B and the 8B (the FFN width
     is the widest in both); correct for a geometry whose Q width is wider.
   - `src/probe.cpp`, `src/provider.cpp`: always the 4B geometry; the probe
     refuses the 8B. `ExplainModel(model_root, geometry)` is new (tests).
   - Tests: the 8B geometry lives in `tests/support.hpp`. `config_test` and
     `probe_test` check both synthetic checkpoints under their own geometry
     and the other, the memory plan (the 8B's equals the 8B extension's
     measured load log) and, with `QWEN3_EMBEDDING_4B_REGRESSION_8B_MODEL`,
     the real 8B GGUF's header. `ops_hip_test` keeps every 8B check and adds
     the 4B widths and partial row tiles. `golden_hip_test` takes
     `--geometry 4b|8b`, `--fixtures DIR` and `--model PATH`.
6. Integration:
   - `tools/reference/llamacpp_reference.py`, `llamacpp_probes.py`,
     `tests/fixtures/reference_llamacpp_b9925.{json,f32}` and
     `docs/artifacts/llamacpp-probes.json` (the 4B's llama.cpp b9925 CPU
     reference) and `tools/reference/hf_reference.py`, `g4_compare.py` (the
     FP32 reference tools, not run) were added; `llamacpp_probes.py` reads the
     card's published scores from the card's README.
   - `tests/golden_hip_test.cpp` and `tools/reference/serve_parity.py` report
     the pre-decided relaxation G3r where the 8B extension reported the
     minimum its predecessor had observed (0.999508, an 8B figure that says
     nothing about the 4B). The gate stays min 0.999 and mean 0.9995.
   - `tools/reference/serve_bench.py`: port 18094 in its example.
   - Docs: README, `docs/{QUALITY,STATUS,HARDWARE,RECIPES}.md`.
7. GPU phase: the measured results of H1 to H4 and the FP32 reference
   (`tests/fixtures/reference_hf_fp32.{json,f32}`) in the docs and
   `docs/artifacts/`. No source file changed: every gate passed at the
   sources as integrated.
   - Late 8B changes: the 8B extension's published `main` was compared with
     the imported tree; no file under `src/`, `tests/` (outside fixtures) or
     `extension.*` differs, so nothing under `src/` was ported.
