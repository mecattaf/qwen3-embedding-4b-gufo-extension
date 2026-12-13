#ifndef QWEN3_EMBEDDING_4B_WEIGHTS_HPP_
#define QWEN3_EMBEDDING_4B_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include <string>
#include <vector>

#include "config.hpp"

namespace qwen3_embedding_4b {

namespace core = gufo::core;

/// One weight as stored in the GGUF: `data` points at its encoded bytes (the
/// reader's mapping on the host, a device buffer after upload). `cols` is the
/// GGUF ne[0] (the input width of a matrix), `rows` is ne[1] (1 for vectors).
struct Tensor {
  const void* data{};
  core::GgmlType type{};
  std::uint32_t cols{}, rows{};
  std::size_t bytes{};
};

struct LayerWeights {
  Tensor attn_norm, q, k, v, q_norm, k_norm, attn_output;
  Tensor ffn_norm, gate, up, down;
};

struct Weights {
  Tensor token_embd, output_norm;
  std::vector<LayerWeights> layers;

  /// Views into the reader's mapping, one LayerWeights per geometry layer.
  /// Fails, with `error`, when CheckTensors(reader, geometry) would refuse
  /// the file.
  static std::optional<Weights> Bind(const core::GgufReader& reader,
                                     const Geometry& geometry,
                                     std::string* error = nullptr);
};

/// Empty when the file holds exactly the tensors of a Qwen3-Embedding
/// checkpoint of `geometry` (geometry.tensor_count(): 398 for 36 layers) with
/// Q8_0 matrices, F32 norms and no `output.weight`, else the first problem,
/// in words.
[[nodiscard]] std::string CheckTensors(const core::GgufReader& reader,
                                       const Geometry& geometry);

/// Bytes of every tensor CheckTensors accepts for `geometry` (Q8_0: 34 bytes
/// per 32 values, F32: 4 bytes per value): what the encoder uploads.
[[nodiscard]] std::size_t WeightBytes(const Geometry& geometry);

}  // namespace qwen3_embedding_4b

#endif  // QWEN3_EMBEDDING_4B_WEIGHTS_HPP_
