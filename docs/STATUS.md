# Status

State of qwen3_embedding_4b 0.1.0. Evidence labels: **written**, **compiled**,
**cpu-tested**, **measured**, **assumed**. The gates are in
[QUALITY](QUALITY.md), the commands for what is left in
[HARDWARE](HARDWARE.md) and [RECIPES](RECIPES.md).

## Where it stands

| Item | State | Label |
| --- | --- | --- |
| Engine: the 8B extension's, with the shape as a run-time `Geometry`; one shipped instance (4B: 36 layers, hidden 2560, FFN 9728, 32/8 heads of 128) | in the tree; `docs/ENGINE.md` audits the kernels at 2560, 4096, 9728 and 12288 by reading and found no kernel to change | read, compiled |
| Targets: host, HIP (gfx1151), 6 CPU tests, `ops_hip_test`, `golden_hip_test` | build with zero warnings from this extension's sources against Gufo v0.41.0 (`06aea4c2`, API 0.3.76) | compiled |
| CPU tests | 9 of 9 pass with the real Q8_0 GGUF (`config`, `config_without_model`, `tokenizer`, `inputs`, `batch_scheduler`, `probe`, `probe_without_model`, `reference`, `reference_without_model`); without it the four model tests skip (exit 77) and the other five pass | cpu-tested |
| Tokenizer (G1) and reference ids (G1b) | 0 mismatches on 262 gated cases; 128 of 128 frozen texts and 56 of 56 `prompt_name` queries give llama.cpp b9925's ids | cpu-tested |
| llama.cpp b9925 CPU reference vectors (R1), 128 x 2560 | captured and committed with row and file hashes | measured (CPU) |
| Module install into an empty store with the v0.41.0 SDK | builds and installs | compiled |
| Manifest | one provider (`qwen3-embedding-4b`, HIP target `gufo_qwen3_embedding_4b_hip`); no CPU provider and no CPU-served model id | read |
| `ops_hip_test` at the 4B and 8B widths (G2) | pass on gfx1151: 102 of 102 checks (48 `[4B]`, 33 `[8B]`, 9 `[rows]`, 12 shared); no kernel changed | measured (`$WORK/gpu-kit/out/e4b-gpu-chain-20261213T014427Z/e4b-gpu-ops`) |
| `golden_hip_test` (G3), 4B | pass in `exact` (default): min 0.999263, mean 0.999728, 0 of 128 below 0.999, packed vs alone 1.000000; `llamacpp-q8` (diagnostic) min 0.998955, batch 0.999478 | measured (`$WORK/gpu-kit/out/e4b-gpu-chain-20261213T014427Z/e4b-gpu-golden`) |
| FP32 reference (R2) and G4 | R2 captured for all 128 texts (CPU); G4 pass: GPU `exact` against FP32 min 0.999570, mean 0.999813, closer than llama.cpp b9925 (min 0.998955, mean 0.999541) | measured (`$WORK/gpu-kit/out/e4b-fp32-ref-20261213T014235Z`) |
| `gufo serve embedding` (G5) | provider available; G3 over HTTP min 0.999263, mean 0.999728; `prompt_name` route min 0.999300 on 56 queries; request checks pass; GTT 7.14 GB loaded; 70 ms for 27 tokens, 7.06 s for 8,192 tokens, 1.70 s for 64 texts (under CPU load) | measured (`$WORK/gpu-kit/out/e4b-gpu-chain-20261213T014427Z/e4b-gpu-serve`) |
| 8B through this engine on the GPU (`--geometry 8b`) | min 0.999063, mean 0.999743, as the 8B extension measured; all 256 vectors bit-identical to its own | measured (`$WORK/gpu-kit/out/e4b-gpu-chain-20261213T014427Z/e4b-gpu-8b-regress`) |
| Install by URL | see the registry entry's pull request (run on the tagged public commit) | measured by the filer |
| `gufo model install` and serve by name | not run (downloads from the Hub) | not run |

## GPU phase (2026-12-13)

H1 to H4 ran on gfx1151 with Gufo v0.41.0 under Linux 7.4.0-rc6, in one kit
job (`$WORK/gpu-kit/out/e4b-gpu-chain-20261213T014427Z`, 10 minutes 20 seconds of
device time, no amdgpu reset, timeout or fault in the kernel log), at commit
`6114ad8`. Every gate passed; the gate used for filing is G3, not G3r. The
numbers, per step, are in [QUALITY](QUALITY.md#gpu-run-2026-12-13). Speed
was measured while a CPU-only job ran on the host's other lane.

## Decisions

- **Sibling of `qwen3_embedding_8b`, not a second model in it.** The 8B
  extension's name is size-specific and fixed once registered. This extension
  carries the same engine under its own name, provider id and key
  (`gguf:qwen3_embedding_4b`). A module install refuses two providers that
  share a key or a model id, and the 8B owns `gguf:qwen3`, so the keys must
  differ for both to be installed side by side. Selection at run time is by
  probe, and the probes are disjoint: this one accepts only hidden 2560 and
  FFN 9728, the 8B only 4096 and 12288. A later release of either may fold the
  two.
- **The shape is a run-time value, shipped as one instance.** The probe, the
  resolver and the provider always use the 4B geometry, so the shipped module
  refuses an 8B file. The 8B geometry lives in `tests/` and lets the same code
  run the 8B checkpoint as a regression check. If that geometry argument were
  dropped, the shape would be compile-time (two constants) and the claim that
  the 8B path is unchanged would have to go; it is kept because the tree builds
  and its CPU tests pass with it.
- **D1: the text parts are joined before tokenizing** (kept from the 8B
  extension). `prompt_name` reaches the extension as two parts; encoding each
  alone differs from the joined string for 3 of the 56 queries
  ([QUALITY](QUALITY.md#prompt-route)).
- **D2: G3 is 0.999 / 0.9995**, the 8B's gate, kept. G3r is decided in advance
  ([QUALITY](QUALITY.md#gates)).
- **No CPU provider and no CPU-served model id.** CPU code exists for tests and
  references only.
- **No host change.** The capability `embeddings`, `gufo serve embedding` and
  every header used are public at API 0.3.76 and already used by the 8B
  extension. Tested with Gufo v0.41.0 only.
- Related request: gufo-org/gufo#1834 asks for Qwen3-Embedding-4B.

## Late changes on the 8B side

The 8B extension's published `main` was compared with the tree this one was
imported from: no file under `src/`, `tests/` (outside the fixtures) or
`extension.*` differs, so nothing was ported.

## Not done

See the table above and [QUALITY](QUALITY.md#not-verified).
