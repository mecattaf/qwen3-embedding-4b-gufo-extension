#ifndef QWEN3_EMBEDDING_4B_CONFIG_HPP_
#define QWEN3_EMBEDDING_4B_CONFIG_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include <string>

namespace qwen3_embedding_4b {

/// The shape of a Qwen3-Embedding checkpoint. The engine (config and tensor
/// checks, weight binding, allocation, the forward pass, pooling and
/// normalisation) reads every width from one of these, passed at run time.
struct Geometry {
  std::uint32_t layers;
  std::uint32_t hidden;
  std::uint32_t feed_forward;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t vocab;

  /// Width of a Q row (and of the attention output): heads x head_dim.
  [[nodiscard]] constexpr std::uint32_t q_width() const {
    return heads * head_dim;
  }
  /// Width of a K or V row: kv_heads x head_dim.
  [[nodiscard]] constexpr std::uint32_t kv_width() const {
    return kv_heads * head_dim;
  }
  /// The widest input any projection reads: the FFN down input, the output
  /// projection's input (q_width) or a hidden row, whichever is widest.
  [[nodiscard]] constexpr std::uint32_t widest_input() const {
    std::uint32_t widest = hidden;
    widest = q_width() > widest ? q_width() : widest;
    return feed_forward > widest ? feed_forward : widest;
  }
  /// token_embd, output_norm and eleven tensors per layer.
  [[nodiscard]] constexpr std::size_t tensor_count() const {
    return 2 + std::size_t(layers) * 11;
  }
  friend constexpr bool operator==(const Geometry&, const Geometry&) = default;
};

/// The one geometry this extension ships: Qwen3-Embedding-4B. The provider and
/// the probe always pass this instance. (Other instances, such as the 8B's,
/// exist only in the tests, to run the same engine on another checkpoint.)
inline constexpr Geometry kQwen3Embedding4B{
    .layers = 36,
    .hidden = 2560,
    .feed_forward = 9728,
    .heads = 32,
    .kv_heads = 8,
    .head_dim = 128,
    .vocab = 151665,
};
/// llama.cpp's LLAMA_POOLING_TYPE_LAST.
inline constexpr std::uint32_t kPoolingLast = 3;
/// The longest input, in tokens including the appended EOS.
inline constexpr std::size_t kMaxSequenceTokens = 8192;

/// The `qwen3.*` and `tokenizer.ggml.*` scalars of a GGUF. Missing keys stay
/// unset, so a check can say which one is absent.
struct Config {
  std::string architecture;
  std::optional<std::uint32_t> block_count;
  std::optional<std::uint32_t> context_length;
  std::optional<std::uint32_t> embedding_length;
  std::optional<std::uint32_t> feed_forward_length;
  std::optional<std::uint32_t> head_count;
  std::optional<std::uint32_t> head_count_kv;
  std::optional<std::uint32_t> key_length;
  std::optional<std::uint32_t> value_length;
  std::optional<std::uint32_t> pooling_type;
  std::optional<float> rope_freq_base;
  std::optional<float> rms_eps;
  /// Present only for RoPE scaling, which this model does not use.
  bool has_rope_scaling{false};
  /// `qwen3.attention.causal`; absent means causal (llama.cpp's default).
  std::optional<bool> causal;

  std::string tokenizer_model;
  std::string tokenizer_pre;
  std::optional<bool> add_eos;
  std::optional<bool> add_bos;
  std::optional<std::uint32_t> eos_token_id;
  std::optional<std::uint32_t> bos_token_id;
  std::optional<std::uint32_t> eot_token_id;
  std::size_t vocab_size{0};
  std::size_t merges{0};
};

/// Reads the config scalars. Never fails: absent keys stay unset.
[[nodiscard]] Config ReadConfig(const gufo::core::GgufReader& reader);

/// Empty when `config` is exactly a Qwen3-Embedding checkpoint of `geometry`
/// as this extension runs it, else the first mismatch, in words.
[[nodiscard]] std::string CheckConfig(const Config& config,
                                      const Geometry& geometry);

}  // namespace qwen3_embedding_4b

#endif  // QWEN3_EMBEDDING_4B_CONFIG_HPP_
