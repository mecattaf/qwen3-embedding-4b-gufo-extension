#ifndef QWEN3_EMBEDDING_4B_INPUTS_HPP_
#define QWEN3_EMBEDDING_4B_INPUTS_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/embeddings.hpp>
#include <string>
#include <vector>

#include "tokenizer/tokenizer.hpp"

namespace qwen3_embedding_4b {

/// kInvalidInput: an image part or untokenizable text; the media statuses
/// match gufo::ext::EmbeddingStatus's, so the service reports the right
/// error code.
enum class PrepareStatus {
  kOk,
  kInputTooLong,
  kInvalidInput,
  kInvalidAudioInput,
  kInvalidVideoInput,
};

struct PreparedInputs {
  /// Token ids per input, EOS last; at most kMaxSequenceTokens each.
  std::vector<std::vector<std::uint32_t>> sequences;
  /// Per input, the ids counted for usage (including the EOS).
  std::vector<std::size_t> token_counts;
};

/// Tokenizes embedding inputs. The text parts of an input are joined into one
/// string, which is encoded once (special-token text parsed, no EOS), then
/// the EOS is appended. `gufo serve embedding` sends a `prompt_name` prefix
/// as its own text part ahead of the input; joining gives the ids
/// sentence-transformers gives for prompt + text (BPE may merge across the
/// boundary), and Gufo's in-tree EmbeddingGemma 2 provider joins its text
/// parts the same way. Any input tokenizes exactly as llama-server tokenizes
/// the joined string. An input longer than kMaxSequenceTokens (8192, EOS
/// included) fails with kInputTooLong and its index unless `truncate`, which
/// keeps the first 8191 ids and the EOS. Image, audio and video parts fail
/// with kInvalidInput, kInvalidAudioInput and kInvalidVideoInput.
/// Thread-safe for a shared tokenizer.
[[nodiscard]] PrepareStatus PrepareInputs(
    const Tokenizer& tokenizer,
    const std::vector<gufo::ext::EmbeddingInput>& inputs, bool truncate,
    PreparedInputs* prepared, std::size_t* failed_index, std::string* error);

/// Input bytes above which an input is certainly longer than
/// kMaxSequenceTokens: no token covers more than max_token_bytes() bytes, and
/// one input byte decodes to at least a quarter byte of re-encoded text.
[[nodiscard]] std::size_t ByteLimit(const Tokenizer& tokenizer);

}  // namespace qwen3_embedding_4b

#endif  // QWEN3_EMBEDDING_4B_INPUTS_HPP_
