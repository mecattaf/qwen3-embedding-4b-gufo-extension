#include "inputs.hpp"

#include <stdexcept>
#include <utility>

#include "config.hpp"

namespace qwen3_embedding_4b {

std::size_t ByteLimit(const Tokenizer& tokenizer) {
  // An overlong 4-byte UTF-8 sequence decodes to one ASCII byte, so input
  // bytes can shrink fourfold before the byte-level BPE sees them.
  return kMaxSequenceTokens * tokenizer.max_token_bytes() * 4;
}

PrepareStatus PrepareInputs(const Tokenizer& tokenizer,
                            const std::vector<gufo::ext::EmbeddingInput>& inputs,
                            bool truncate, PreparedInputs* prepared,
                            std::size_t* failed_index, std::string* error) {
  using Part = gufo::ext::EmbeddingPart;
  prepared->sequences.clear();
  prepared->token_counts.clear();
  prepared->sequences.reserve(inputs.size());
  prepared->token_counts.reserve(inputs.size());
  const std::size_t byte_limit = ByteLimit(tokenizer);
  const auto fail = [&](std::size_t index, PrepareStatus status) {
    if (failed_index != nullptr) {
      *failed_index = index;
    }
    return status;
  };
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    const auto& content = inputs[index].content;
    std::size_t bytes = 0;
    for (const auto& part : content) {
      if (part.type == Part::Type::kText) {
        bytes += part.value.size();
        continue;
      }
      if (error != nullptr) {
        *error = std::string("qwen3-embedding-4b embeds text only; input has ") +
                 (part.type == Part::Type::kImage   ? "an image"
                  : part.type == Part::Type::kAudio ? "an audio"
                                                    : "a video") +
                 " part";
      }
      return fail(index, part.type == Part::Type::kAudio
                             ? PrepareStatus::kInvalidAudioInput
                         : part.type == Part::Type::kVideo
                             ? PrepareStatus::kInvalidVideoInput
                             : PrepareStatus::kInvalidInput);
    }
    if (!truncate && bytes > byte_limit) {
      return fail(index, PrepareStatus::kInputTooLong);
    }
    // The text parts joined into one string and encoded once, as
    // sentence-transformers encodes prompt + text: a `prompt_name` prefix
    // arrives as its own part and may merge with the input under BPE (the
    // query prompt's final ':' does with some inputs). The probe requires
    // add_eos_token, so the EOS closes every sequence (the pooled position).
    std::string text;
    text.reserve(bytes);
    for (const auto& part : content) {
      text += part.value;
    }
    std::vector<std::uint32_t> ids;
    try {
      ids = tokenizer.Encode(text, /*add_special=*/false, /*parse_special=*/true);
    } catch (const std::invalid_argument& failure) {
      if (error != nullptr) {
        *error = std::string("input text cannot be tokenized: ") + failure.what();
      }
      return fail(index, PrepareStatus::kInvalidInput);
    }
    ids.push_back(tokenizer.eos_id());
    if (ids.size() > kMaxSequenceTokens) {
      if (!truncate) {
        return fail(index, PrepareStatus::kInputTooLong);
      }
      ids.resize(kMaxSequenceTokens);
      ids.back() = tokenizer.eos_id();
    }
    prepared->token_counts.push_back(ids.size());
    prepared->sequences.push_back(std::move(ids));
  }
  return PrepareStatus::kOk;
}

}  // namespace qwen3_embedding_4b
