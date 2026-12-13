// What the engine needs of a geometry: the kernels' bounds on widths and
// heads (CheckKernelGeometry, see docs/ENGINE.md), and the device memory of
// the encoder runtime, the byte count of every scratch buffer as a function
// of the geometry and the batch rows (PlanScratch). Host-only (no HIP
// headers), so CPU tests can check and print both. The kernels (ops.hip,
// q8_prefill.hpp) take their workspace, split-K, norm and attention bounds
// from here, and EncoderRuntime::Impl::Allocate allocates exactly the buffers
// of PlanScratch. The constants and byte expressions moved here unchanged
// from ops.hip, ops.hpp and q8_prefill.hpp (LFM3 extension 23efc07, MIT,
// gufo contributors).
#ifndef QWEN3_EMBEDDING_4B_HIP_PLAN_HPP_
#define QWEN3_EMBEDDING_4B_HIP_PLAN_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include "../config.hpp"

namespace qwen3_embedding_4b::gpu {

// Split-K of the prompt projections (PlanSplit in ops.hip): a tile of the
// last partial wave is cut into at most kMaxSplitParts parts, and one launch
// has at most kMaxSplitUnits split units (and as many tickets).
inline constexpr int kMaxSplitParts = 8, kMaxSplitUnits = 192;
// Key spans of the attention kernels (Attention in ops.hip): decode splits
// its keys into tiles of kDecodeKeys and at most kMaxDecodeSplits spans; a
// prompt splits its keys into at most kMaxPromptSplits spans of at least
// kMinPromptSpan keys.
inline constexpr int kDecodeKeys = 64, kMaxDecodeSplits = 128;
inline constexpr int kMinPromptSpan = 2048, kMaxPromptSplits = 8;
// ResidualNorm keeps a row in registers: H / 256 values per thread of a
// 256-thread block, at most kNormItems.
inline constexpr int kNormItems = 16;
// Every Q8_0 matrix row and every q8 rounding block holds 32 values.
inline constexpr int kQ8Block = 32;
// The attention and per-head kernels are instantiated for this head width.
inline constexpr int kAttentionHeadDim = 128;

// Prompt activations split into FP16 high parts and FP16 remainders,
// [tokens][K] each, then one FP32 row scale per token (SplitActivations in
// q8_prefill.hpp).
constexpr std::size_t SplitActivationBytes(std::size_t tokens, std::size_t K) {
  return tokens * K * 2 * sizeof(std::uint16_t) + tokens * sizeof(float);
}
// Prompt projections of n rows of width K need DenseWorkspaceBytes(n, K) in
// DenseWorkspace::quantized.
constexpr std::size_t DenseWorkspaceBytes(std::size_t rows, std::size_t K) {
  return SplitActivationBytes(rows, K);
}
// The widest tile keeps 64 accumulators in each of 256 threads.
constexpr std::size_t SplitPartialBytes() {
  return std::size_t(kMaxSplitUnits) * 256 * 64 * sizeof(float);
}
// Spans of one prompt attention over `keys` keys; `span` receives the keys
// per span.
constexpr int PromptSplits(int keys, int& span) {
  span = std::max(kMinPromptSpan,
                  (keys + kMaxPromptSplits - 1) / kMaxPromptSplits);
  return (keys + span - 1) / span;
}
// Scratch of Attention for up to `rows` queries over `context` keys.
constexpr std::size_t AttentionScratchBytes(int heads, int dim, int context,
                                            int rows) {
  int span = 0;
  const int prompt = PromptSplits(context, span);
  const std::size_t decode =
      std::min((context + kDecodeKeys - 1) / kDecodeKeys, kMaxDecodeSplits);
  return std::max(decode, std::size_t(prompt > 1 ? prompt * rows : 0)) * heads *
         (dim + 2) * sizeof(float);
}

// Empty when the kernels can run `geometry`, else the first bound it breaks:
// ResidualNorm needs hidden % 256 == 0 and hidden / 256 <= kNormItems; the
// Q8_0 projections, their split K blocks and the q8 rounding need every
// matrix input width (hidden, q_width, feed_forward) to be a multiple of 32;
// Attention and PromptHeads need head_dim 128 and 2, 4 or 8 query heads per
// KV head. Row counts (matrix outputs, batch tokens) are unbounded: every
// launcher guards partial tiles. docs/ENGINE.md lists each kernel's bounds.
inline std::string CheckKernelGeometry(const Geometry& geometry) {
  const auto width = [](const char* name, std::uint32_t value) {
    return std::string(name) + " " + std::to_string(value);
  };
  if (geometry.layers == 0 || geometry.vocab == 0) {
    return "a geometry needs at least one layer and one token";
  }
  if (geometry.hidden == 0 || geometry.hidden % 256 != 0 ||
      geometry.hidden / 256 > std::uint32_t(kNormItems)) {
    return width("hidden", geometry.hidden) +
           " is not a multiple of 256 up to " +
           std::to_string(256 * kNormItems) + " (ResidualNorm)";
  }
  if (geometry.feed_forward == 0 || geometry.feed_forward % kQ8Block != 0) {
    return width("feed_forward", geometry.feed_forward) +
           " is not a multiple of 32 (Q8_0 blocks)";
  }
  if (geometry.head_dim != std::uint32_t(kAttentionHeadDim)) {
    return width("head_dim", geometry.head_dim) + " is not 128 (Attention)";
  }
  if (geometry.kv_heads == 0 || geometry.heads % geometry.kv_heads != 0) {
    return width("heads", geometry.heads) + " is not a multiple of " +
           width("kv_heads", geometry.kv_heads);
  }
  const std::uint32_t group = geometry.heads / geometry.kv_heads;
  if (group != 2 && group != 4 && group != 8) {
    return std::to_string(group) +
           " query heads per KV head; Attention runs 2, 4 or 8";
  }
  return {};
}

}  // namespace qwen3_embedding_4b::gpu

namespace qwen3_embedding_4b::hip {

/// Bytes of every scratch buffer the runtime allocates for `rows` batch
/// tokens, in allocation order. Widths come from the geometry only.
struct ScratchPlan {
  std::size_t ids, positions, last_rows, styles;
  std::size_t state, normed, q, k, v, ctx, attn_out, ffn_out;
  std::size_t k16, v16, hidden, up_scratch;
  std::size_t quantized, row_max, partial, tickets, attention;
  std::size_t frequencies, pooled, probe;

  [[nodiscard]] constexpr std::size_t total() const {
    return ids + positions + last_rows + styles + state + normed + q + k + v +
           ctx + attn_out + ffn_out + k16 + v16 + hidden + up_scratch +
           quantized + row_max + partial + tickets + attention + frequencies +
           pooled + probe;
  }
};

constexpr ScratchPlan PlanScratch(const Geometry& geometry, std::size_t rows) {
  const std::size_t hidden = geometry.hidden;
  const std::size_t q_width = geometry.q_width();
  const std::size_t kv_width = geometry.kv_width();
  const std::size_t f32 = sizeof(float), f16 = sizeof(std::uint16_t);
  const std::size_t word = sizeof(std::uint32_t);
  ScratchPlan plan{};
  plan.ids = rows * word;
  plan.positions = rows * word;
  plan.last_rows = rows * word;
  plan.styles = rows;
  plan.state = rows * hidden * f32;
  plan.normed = rows * hidden * f32;
  plan.q = rows * q_width * f32;
  plan.k = rows * kv_width * f32;
  plan.v = rows * kv_width * f32;
  plan.ctx = rows * q_width * f32;
  plan.attn_out = rows * hidden * f32;
  plan.ffn_out = rows * hidden * f32;
  plan.k16 = rows * kv_width * f16;
  plan.v16 = rows * kv_width * f16;
  plan.hidden = rows * geometry.feed_forward * f32;
  plan.up_scratch = rows * geometry.feed_forward * f32;
  // A projection may split its input into this workspace: the widest input
  // is the FFN down input for both Qwen3-Embedding geometries, but the
  // output projection's (q_width) or a hidden row could be wider in another.
  plan.quantized = gpu::DenseWorkspaceBytes(rows, geometry.widest_input());
  plan.row_max = rows * word;
  plan.partial = gpu::SplitPartialBytes();
  plan.tickets = std::size_t(gpu::kMaxSplitUnits) * word;
  plan.attention = gpu::AttentionScratchBytes(
      int(geometry.heads), int(geometry.head_dim), int(rows), int(rows));
  plan.frequencies = geometry.head_dim / 2 * f32;
  plan.pooled = rows * hidden * f32;
  plan.probe = word;
  return plan;
}

}  // namespace qwen3_embedding_4b::hip

#endif  // QWEN3_EMBEDDING_4B_HIP_PLAN_HPP_
