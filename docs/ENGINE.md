# Engine: one geometry at run time, and what the kernels assume of it

This extension runs the engine of the `qwen3_embedding_8b` extension with the
model shape made a run-time value. This page records how the shape reaches the
code, what every kernel assumes about its widths, and whether the shapes of
Qwen3-Embedding-4B (shipped) and Qwen3-Embedding-8B (regression) meet those
assumptions.

Evidence labels: **read** (from the code at this commit), **compiled** (built
for gfx1151 with the Gufo v0.41.0 SDK), **cpu-tested** (passed under ctest on
the CPU), **written** (a GPU test exists and compiles), **measured** (run on the
GPU: section 4 ran on gfx1151 on 2026-12-13 and passed).

## 1. The geometry

`src/config.hpp` defines `Geometry` (layers, hidden, feed_forward, heads,
kv_heads, head_dim, vocab; derived: `q_width()` = heads x head_dim,
`kv_width()`, `widest_input()`, `tensor_count()`). It has exactly one shipped
instance:

| Instance | Where | layers | hidden | feed_forward | heads / kv_heads | head_dim | vocab |
|---|---|---|---|---|---|---|---|
| `kQwen3Embedding4B` | `src/config.hpp` | 36 | 2560 | 9728 | 32 / 8 | 128 | 151665 |
| `kQwen3Embedding8B` | `tests/support.hpp` (tests only) | 36 | 4096 | 12288 | 32 / 8 | 128 | 151665 |

Where it goes:

- `CheckConfig(config, geometry)`: every width and the vocabulary size.
- `CheckTensors(reader, geometry)`, `Weights::Bind(reader, geometry)`: the
  `geometry.tensor_count()` tensors (398 for 36 layers), their shapes and
  types; `WeightBytes(geometry)` is what the runtime uploads.
- `hip::EncoderOptions::geometry` (default `kQwen3Embedding4B`): the runtime
  checks `gpu::CheckKernelGeometry`, the config and the tensors with it,
  allocates `hip::PlanScratch(geometry, max_batch_tokens)`, and runs the
  forward pass, last-token pooling and the L2 normalisation at its widths.
- `src/probe.cpp` and `src/provider.cpp` always pass `kQwen3Embedding4B`:
  the shipped module probes and serves Qwen3-Embedding-4B only, and its probe
  refuses an 8B file (`qwen3.embedding_length is 4096, expected 2560`).
  `CreateRunner` overwrites any geometry a caller passes.
- Tests pass `kQwen3Embedding8B` to run the 8B checkpoint through the same
  code: `config_test` and `probe_test` (header only, CPU) and
  `golden_hip_test --geometry 8b` (GPU).

`git grep -nwE '2560|9728|4096|12288' src/` finds only `src/config.hpp`'s
instance (hidden, feed_forward) and one comment in
`src/hip/encoder_runtime.hpp`.

## 2. Which kernels the forward pass reaches

Projections (Q8_0 weight `cols` = K, the input width; `rows` = outputs):

| Projection | K | rows | 4B (K -> rows) | 8B (K -> rows) |
|---|---|---|---|---|
| attn_q | hidden | q_width | 2560 -> 4096 | 4096 -> 4096 |
| attn_k, attn_v | hidden | kv_width | 2560 -> 1024 | 4096 -> 1024 |
| attn_output | q_width | hidden | 4096 -> 2560 | 4096 -> 4096 |
| ffn_gate, ffn_up | hidden | feed_forward | 2560 -> 9728 | 4096 -> 12288 |
| ffn_down | feed_forward | hidden | 9728 -> 2560 | 12288 -> 4096 |

The path depends on the batch rows n (tokens of one device batch):

| n | q, k, v | attn_output | gate, up | down |
|---|---|---|---|---|
| 1 | `LaunchMultiGEMV` (one launch) | `LaunchMultiGEMV` | `LaunchMultiGEMV<SwiGLU>` | `LaunchGEMV` (`Q8_0GEMVKernel_2Rows`) |
| 2 to 31 | `Dense` x 3: `LaunchBatchedQuantGEMMFp32` | same | `Dense` x 2 + `BatchedSwiGLUActivationKernel` | `Dense` |
| 32 and more | `ResidualNorm` (split) + `RegQ8Gemm` (one launch) | `SplitRows` + `RegQ8Gemm` | `ResidualNorm` (split) + `RegQ8Gemm<SwiGLU>` | `RegQ8Gemm<raw>` (splits FP32 rows while staging) |

Every projection of both geometries has at least 1024 output rows, so
`LaunchSplit` always picks `RegQ8Gemm`; `SplitQ8Gemm` (all outputs below 1024
rows) is reached by no shipped shape. In the `llamacpp-q8` diagnostic mode the
norm does not split and `QuantizeQ8Rows` rounds every matmul input first; the
projections are the same.

## 3. Kernel audit

"Rows" means output rows (weight rows) for a projection, and token rows (n,
at most 8,192 per batch) for a row-wise kernel. The question for each entry:
the divisibility or bound it assumes on K and on rows, and whether K in
{2560, 4096, 9728} and rows in {4096, 1024, 2560, 9728} meet it. "Not
called" means the forward never passes that value there; the reason is
given. Every verdict below is **read**; the test that will show it on the
GPU is named, **written** (compiled, not run).

### 3.1 `src/hip/ops.hip` launchers and the kernels they reach

| Kernel or launcher | Assumes on K (input width) | Assumes on rows | K 2560 / 4096 / 9728 | rows 4096 / 1024 / 2560 / 9728 | GPU test |
|---|---|---|---|---|---|
| `Embed` (`Embedding`) | Q8_0 row = cols / 32 whole blocks: cols % 32 == 0 (element i of row r is block (r cols + i) / 32). Any cols otherwise; size_t indexing. | n token rows: grid ceil(n cols / 256), guard i < n cols. At 8,192 x 2560: 81,920 blocks. | yes (80 blocks) / yes (128) / yes (304; not called: only `token_embd`, hidden wide, is embedded) | yes / yes / yes / yes (token rows, any n) | `Embed` at H 2560 and 4096 |
| `ResidualNorm` (`ResidualNormKernel`) | H % 256 == 0 and H / 256 <= `kNormItems` (16): one 256-thread block per row, H / 256 values per thread in registers; returns false otherwise (the runtime throws, and `CheckKernelGeometry` refuses the geometry at load). The split output is the `[n][H]` high and low planes plus n scales, the layout `Project` reads with K = H. | One block per token row; any n. | yes (10 per thread) / yes (16) / **no** (38 > 16; not called: only hidden rows are normalised, and `CheckKernelGeometry` refuses a hidden width above 4096) | yes / yes / yes / yes (token rows, any n) | `ResidualNorm` n=1, 33 at H 2560 and 4096 |
| `QuantizeQ8Rows` (`QuantizeQ8RowsKernel`) | K % 32 == 0 (throws otherwise): one wave per q8 block, the early exit i >= K is wave-uniform. Grid ceil(K / 256) per row. | Grid y = n; any n. | yes / yes / yes (all three are also multiples of 256: no partial 256-block) | yes / yes / yes / yes (token rows, any n) | `QuantizeQ8Rows` bit-exact at K 2560, 4096, 9728, 12288 |
| `Project` | K = outputs[0].cols, shared by all outputs. Split path when n >= 32, every weight Q8_0, same cols, at most `Projections::kMax` (4) outputs and a workspace; the workspace must hold `SplitActivationBytes(n, K)`, which the runtime guarantees by sizing it for `widest_input()` (9728 for the 4B, 12288 for the 8B). n == 1: `LaunchMultiGEMV`. Else: `Dense` per output. | Any rows (passed on). | yes (q/k/v) / yes (attn_output) / yes (the forward's down goes through the fused `ProjectFfn`; `Dense` reaches `Project` at K 9728 in the tests and in the non-fused fallback) | yes / yes / yes / yes (as the chosen kernel) | `Project q/k/v` n=1, 31, 64, 300 at K 2560 and 4096 |
| `LaunchSplit` | Passes K / 32 K blocks to `PlanSplit` and the kernel; no other K bound. | Tiles of 256 output rows (`RegQ8Gemm`, any output >= 1024 rows) or 128 with SwiGLU; 64 / 32 (`SplitQ8Gemm`, all outputs < 1024). Row blocks = sum of ceil(rows / tile); tokens in tiles of 64; jobs found by their first row block. Partial tiles are the kernels' guards. | yes / yes / yes | yes / yes / yes / yes: 4096 = 16 tiles, 1024 = 4, 2560 = 10, 9728 = 76 SwiGLU tiles (38 plain tiles in the tests); 8B 12288 = 96 SwiGLU: no partial row tile in either geometry | every `Project`, `ProjectFfn` and `Dense` check with n >= 32; `[rows]` M=1000, 1001, 1100 at n=64 for partial tiles |
| `PlanSplit` (in `LaunchSplit`) | Splits the tiles of the last partial wave of resident blocks into `parts` <= `kMaxSplitParts` (8) while rest x parts <= `kMaxSplitUnits` (192) and K / 32 / parts >= 8. Part p takes K blocks [p B / parts, (p + 1) B / parts): an integer partition of any B. | rest = tiles % resident < resident; any. | yes (B = 80: up to 8 parts of 10) / yes (128) / yes (304) | yes / yes / yes / yes | as `LaunchSplit` (whether a split happens depends on the device's resident blocks) |
| `Dense` | Q8_0 and n >= 32 with a workspace: `Project`. n == 1: `LaunchGEMV`. Q8_0 otherwise: `LaunchBatchedQuantGEMMFp32`. F16: `F16Dense` (not reached: every matrix is Q8_0). | Any rows (passed on). | yes / yes / yes | yes / yes / yes / yes | `Dense Q8_0` sweep, section 4 |
| `LaunchMultiGEMV` (`Q8_0MultiGEMV`) | Every weight Q8_0 with the same cols and cols % 32 == 0, else it returns false and the caller falls back. A wave strides the K / 32 blocks by 32 lanes (`Q8_0Dot2`): any block count. | Two rows per wave (one with SwiGLU), ceil(units / 4) blocks per job; guards unit >= M and m1 < M. At most 4 outputs. | yes / yes / yes (not called by the forward: its n == 1 down uses `LaunchGEMV`) | yes / yes / yes / yes | `Project q/k/v` n=1, `ProjectFfn` n=1, `Dense` n=1 |
| `LaunchGEMV` (`Q8_0GEMVKernel_2Rows`) | Q8_0: K / 32 blocks strided by 32 lanes: K % 32. (The BF16 / F32 branches are not reached.) | Two rows per wave, guard m1 < M; grid ceil(ceil(M / 2) / 4). | yes / yes / yes | yes / yes / yes / yes | `Dense` n=1 sweep, `ProjectFfn down` n=1 |
| `LaunchBatchedQuantGEMMFp32` (`SmallBatchQ8_0ExactFp32VecGEMMKernel`) | K % 32. K is staged in tiles of 32 Q8_0 blocks (**1,024 values**); the last tile's blocks past K / 32 are staged as zeros (`source_block < num_blocks`) and skipped (`block < num_blocks`), and the barriers sit outside those branches. This is the remainder the plan flagged: K = 4096 and 12288 fill 4 and 12 whole tiles, so the 8B never reached it; K = 2560 (80 blocks = 2 tiles + 16) and 9728 (304 = 9 tiles + 16) end in a half tile on every 2-to-31-row batch. Read correct: an idle lane keeps the partial sums of its earlier blocks and the cross-lane reduction adds every lane. | n > 8 runs 16-token (48 rows per block), 12-token (32 rows) and up to 8-token (32 rows) launches; rows clamp to M - 1 for loads and guard row < M for stores, so partial row blocks are normal (the 8B's 4096 = 85 x 48 + 16 already used them). | yes (half last tile) / yes / yes (half last tile) | yes / yes / yes / yes | `Dense` n=7, 31 at K 2560 and 9728; `Project q/k/v` n=31; `ProjectFfn` n=7 |
| `ProjectSwiGLU` | gate and up share cols (K = H) and rows: fused split launch when n >= 32, `LaunchMultiGEMV<SwiGLU>` when n == 1, else two `Dense` and `BatchedSwiGLUActivationKernel` (elementwise over n x rows: any count). | rows = feed_forward. | yes / yes / yes (any K % 32; the forward passes K = hidden: 2560 or 4096) | yes / yes / yes / yes (the forward passes rows = feed_forward: 9728 or 12288) | `ProjectFfn` n=1, 7, 32, 100 |
| `ProjectFfn` | Fused when there is a row_max buffer, gate and up share a split, gate.rows == up.rows, down is Q8_0 with n >= 32 and down.cols == gate.rows: `RegQ8Gemm<SwiGLU>` writes silu(gate) up and per-row maxima, `QuantizeQ8Rows(hidden, F)`, then `RegQ8Gemm<raw>` reads the FP32 rows (K = F) and splits them while staging (16-float halves of each K block: F % 32). Otherwise `ProjectSwiGLU`, `QuantizeQ8Rows`, `Dense(down)`. | gate/up rows F in 128-row SwiGLU tiles, down rows H in 256-row tiles. | yes (gate/up K) / yes (not called: q_width is not an FFN input) / yes (down K) | yes / yes / yes (down: 10 tiles) / yes (gate/up: 76 tiles) | `ProjectFfn` activation and down, n=1, 7, 32, 100 at H/F 2560/9728 and 4096/12288 |
| `PromptHeads` (`DecodeHeadsKernel<128>`) | head_dim == 128 (throws otherwise); independent of hidden and FFN. | Grid (heads + kv_heads, n); any n; RoPE position per row. | yes / yes / yes (no K bound: it reads q_width and kv_width rows, 32 x 128 and 8 x 128 in both geometries) | yes / yes / yes / yes (token rows, any n) | `PromptHeads` (positions to 8191) |
| `Attention` (`WmmaAttn<128, g>`, `DecodeAttn<128>`, `PromptCombine`, `DecodeCombine`) | head_dim == 128, heads % kv_heads == 0, group (heads / kv_heads) in {2, 4, 8}, scratch present (throws otherwise). Independent of hidden and FFN. | Sequence length n: prompt keys in at most 8 spans of at least 2,048 (`PromptSplits`), decode for n == 1; query rows guarded (`live`). | yes / yes / yes (no K bound: group 4, head_dim 128 in both geometries) | yes / yes / yes / yes (sequence rows, n <= 8,192) | `Attention` n=1, 5, 64, 300, 2100 |
| `GatherRows` (`GatherRowsKernel`) | Any width: grid ceil(width / 256), strided loop. | count pooled rows, any. | yes (width = hidden) / yes / yes (not called) | yes / yes / yes / yes (pooled rows, any count) | `GatherRows` at W 2560 and 4096 |
| `RopeFrequencies` (`Frequencies`) | head_dim / 2 threads (64). | none | yes / yes / yes (no K bound; head_dim 128) | yes / yes / yes / yes (no rows) | through `PromptHeads` |

### 3.2 `src/hip/q8_prefill.hpp` kernels

| Kernel | Assumes on K | Assumes on rows | K 2560 / 4096 / 9728 | rows 4096 / 1024 / 2560 / 9728 | GPU test |
|---|---|---|---|---|---|
| `SplitRows` | Any K: 256 threads stride K, row maximum over the 8 waves, scalar stores at row K + k. | One block per token row. | yes / yes / yes | yes / yes / yes / yes (token rows, any n) | every split `Project` (`SplitRows` runs for the output projection's K 4096 input) |
| `SplitActivations::In` | Planes at base, base + n K halves, scales at base + 2 n K halves: 16-byte aligned uint4 reads need n K % 8 == 0, met when K % 8 == 0. | any n | yes / yes / yes | yes / yes / yes / yes (any n) | as above |
| `RegQ8Gemm` (all forward projections at n >= 32) | K / 32 blocks, one per loop step (no K tile): K % 32. Activation rows are read as 64-byte K blocks at t K halves (K % 8 for alignment) or, raw, 64-byte halves of FP32 K blocks (K % 4). Weight rows at row x (K / 32) x 34 bytes; the codes are read with memcpy (no alignment needed). | Tiles of 8 waves x 2 x 16 rows (8 x 16 with SwiGLU). Rows past M load row M - 1 and are not stored; a wave whose first row is past M skips its WMMAs. Any M >= 1. Tokens past n are staged as zeros and not stored. | yes (80 blocks) / yes (128) / yes (304) | yes (16 tiles) / yes (4) / yes (10) / yes (76 SwiGLU tiles; 38 plain) | every n >= 32 projection check; `[rows]` M=1100 at n=64 (partial tile) |
| `SplitQ8Gemm` (outputs all below 1024 rows) | As `RegQ8Gemm`: K % 32 (one K block per step, 34-byte weight blocks read with memcpy). | 64-row tiles (32 with SwiGLU); rows past M take scale 0 and the last row's codes; the epilogue stores 8 rows as two float4 when row + 8 <= M and M % 4 == 0, else one by one with row + l < M. | yes / yes / yes | yes / yes / yes / yes by its guards (not called: every shipped projection has >= 1024 rows, and `LaunchSplit` then picks `RegQ8Gemm`) | `[rows]` M=1000 and 1001 at n=64 |

### 3.3 Sizes and bounds (`src/hip/plan.hpp`)

The byte expressions and bounds moved, unchanged, from `ops.hip`, `ops.hpp`
and `q8_prefill.hpp` into the host-only `src/hip/plan.hpp`, so the CPU tests
compute the same numbers the runtime allocates.

| Entry | What it bounds | Assumes on K / rows | 4B and 8B |
|---|---|---|---|
| `DenseWorkspaceBytes(rows, K)` = `SplitActivationBytes` = rows K x 2 x 2 + rows x 4 | The split input of one projection. | None; it must be sized for the widest split input: the runtime passes `widest_input()` = max(hidden, q_width, feed_forward). | 9728 for the 4B (the FFN down input; q_width 4096 and hidden 2560 are narrower); 12288 for the 8B. Same expression as the 8B extension's `kFeedForward`, generalised. |
| `SplitPartialBytes()` = `kMaxSplitUnits` x 256 x 64 x 4 | Split-K partial sums. | Independent of K and rows: a `RegQ8Gemm` thread keeps 2 x 4 x 8 = 64 accumulators, a `SplitQ8Gemm` thread 16. | 12,582,912 bytes, both. |
| `kMaxSplitUnits` (192), `kMaxSplitParts` (8) | Split units of one launch (and tickets), parts per tile. | `PlanSplit` never plans more than 192 units, whatever the shape; at least 8 K blocks per part. | Met: K 2560 gives 80 blocks, enough for 8 parts. |
| `AttentionScratchBytes(heads, dim, context, rows)` | Prompt span partials or decode span partials. | max(decode spans <= 128, prompt spans x rows) x heads x (dim + 2) floats; independent of hidden and FFN. | 545,259,520 bytes at 8,192 tokens, both. |
| `kNormItems` (16) | `ResidualNorm`'s registers per thread. | hidden / 256 <= 16 (hidden <= 4096). | 10 and 16. |
| `CheckKernelGeometry(geometry)` | The bounds of this section, checked once by `EncoderRuntime::Create`. | hidden % 256, hidden / 256 <= 16, feed_forward % 32, head_dim 128, group 2, 4 or 8. Rows: none. | Both pass (cpu-tested in `config_test`). |

### 3.4 Kernels in `ops.hip` that the forward pass does not reach

`LaunchBatchedRMSNorm`, `LaunchBatchedPerHeadRMSNorm`,
`LaunchBatchedResidualAdd` (replaced by `ResidualNorm` and `PromptHeads`),
the BF16 and F32 branches of `LaunchGEMV` (`Wave32GEMVKernel_1Row`,
`FastGEMVBlockKernel`), `BatchedExactBf16GEMMFp32VecKernel` (no launcher),
`F16Dense` (no F16 matrix), `Rope` (`Rotary`) and `PackKV` (`PackRows`, used
by `ops_hip_test` only). Every matrix of both checkpoints is Q8_0
(`CheckTensors`).

### 3.5 Result

No kernel assumes a width that 2560 or 9728 breaks. The only code that 2560
and 9728 reach and 4096 and 12288 never did is the half-full last K tile of
the small-batch GEMM (2 to 31 rows), which has its guards. No kernel was
changed. What did change around the kernels, generally and with no 4B-only
branch (listed in `UPSTREAM.md`):

- the workspace for split inputs is sized for `widest_input()` instead of
  the FFN width alone (same bytes for both geometries);
- the bounds are checked once at load (`CheckKernelGeometry`) instead of
  failing inside the first layer;
- the byte expressions moved to `plan.hpp`, unchanged.

The reading is not a GPU run. `qwen3_embedding_4b.ops_hip` has since passed
on gfx1151 at the 4B widths (102 of 102 checks, 2026-12-13,
[QUALITY](QUALITY.md#h1-kernels)), so the 4B projections are **measured**.

## 4. GPU tests that back this audit (measured: all pass on gfx1151)

`tests/ops_hip_test.cpp`, `qwen3_embedding_4b.ops_hip` (labels `hip`, `gpu`):

- `[8B]`: every check the 8B extension ran (measured passing on gfx1151 in
  its own repository, G2), unchanged: `Embed`, `GatherRows`, `ResidualNorm`
  n=1 and 33 at 4096; the sweep (n, 1024, 4096), (n, 4096, 4096),
  (n, 4096, 12288) for n in 1, 7, 32, 64, 512; `Project q/k/v` n=1, 31, 64,
  300; `ProjectFfn` n=1, 7, 32, 100.
- `[4B]`: the same at 2560 / 9728, and the sweep, in `Projection(n, rows, K)`
  order, (n, 1024, 2560), (n, 4096, 2560), (n, 2560, 4096) (attn_output),
  (n, 9728, 2560), (n, 2560, 9728), for n in 1, 7, 31, 32, 64, 512.
- Both: `QuantizeQ8Rows` bit-exact at K 2560, 4096, 9728, 12288;
  `PromptHeads`; `Attention` n=1, 5, 64, 300, 2100.
- `[rows]`: (n, 1000, 2560), (n, 1001, 2560), (n, 1100, 2560) for n in 1, 7,
  64: output rows that fill no tile, reaching `SplitQ8Gemm`, the partial
  `RegQ8Gemm` tile and the scalar store branches. No shipped geometry has
  such rows: if only these fail, the forward of both geometries is unaffected,
  but `CheckKernelGeometry`'s "rows are unbounded" is wrong and must be fixed
  (or the bound added) before another geometry is allowed.

A failure at a `[4B]` width is a kernel bug to fix generally (a parameter or
a remainder path), rerun at both geometries, and record in `UPSTREAM.md`.

`tests/golden_hip_test.cpp`, `qwen3_embedding_4b.golden_hip`: G3 for the
shipped geometry (the only run CTest registers). With `--geometry 8b
--model <8B GGUF> --fixtures <the 8B extension's tests/fixtures>` it runs
the 8B checkpoint through this engine against the 8B's llama.cpp fixtures:
the 8B extension measured min 0.999063, mean 0.999743 there, and the same
numbers here show the 8B path unchanged.

## 5. Device memory (from the code's own expressions)

`config_test` prints and pins this table (cpu-tested): `WeightBytes`
(the tensors `CheckTensors` accepts) and `PlanScratch(geometry, 8192)` (the
buffers `EncoderRuntime::Impl::Allocate` allocates, checked equal at load).

| Geometry | Weight bytes | Scratch bytes at 8,192 tokens | of which attention | of which split workspace |
|---|---|---|---|---|
| 4B | 4,273,711,264 (4.27 GB) | 2,302,845,956 (2.30 GB) | 545,259,520 | 318,799,872 |
| 8B | 8,041,156,864 (8.04 GB) | 2,806,162,436 (2.81 GB) | 545,259,520 | 402,685,952 |

The 8B row equals the 8B extension's load log on gfx1151 ("weights 8.04 GB,
scratch 2.81 GB (attention 545.26 MB)", printed as bytes / 1e9 and / 1e6 with
two decimals); `config_test` checks it at that precision. The 4B's resident
total is 6.58 GB before the HIP runtime's own allocations; measured on
gfx1151, the load report prints "weights 4.27 GB, scratch 2.30 GB (attention
545.26 MB)" and GTT use with the server loaded is 7.14 GB.
