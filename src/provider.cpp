// The provider entry: metadata always, and with HIP the embeddings runner.
// The runner tokenizes the way llama.cpp does for this model (the text parts
// joined into one string, see inputs.hpp), packs concurrent callers into
// shared device batches (BatchScheduler) and runs the forward pass
// (hip::EncoderRuntime).
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <gufo/ext/embeddings.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/generated/qwen3_embedding_4b_constants.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "batch_scheduler.hpp"
#include "config.hpp"
#include "hip/encoder_runtime.hpp"
#include "inputs.hpp"
#include "probe.hpp"
#include "tokenizer/tokenizer.hpp"

namespace qwen3_embedding_4b {

#if defined(ENGINE_ENABLE_HIP)
namespace {

namespace ext = gufo::ext;

constexpr const char* kActivationsOption = "--qwen3-embedding-4b-activations";

class Qwen3EmbeddingRunner : public ext::EmbeddingRunner {
public:
  Qwen3EmbeddingRunner(Tokenizer tokenizer,
                       std::unique_ptr<hip::EncoderRuntime> encoder)
      : tokenizer_(std::move(tokenizer)),
        encoder_(std::move(encoder)),
        scheduler_(encoder_->options().max_batch_tokens,
                   [this](const std::vector<const EncoderSequence*>& sequences,
                          std::vector<std::vector<float>>* embeddings,
                          std::string* error) {
                     std::vector<const std::vector<std::uint32_t>*> tokens;
                     tokens.reserve(sequences.size());
                     for (const EncoderSequence* sequence : sequences) {
                       tokens.push_back(&sequence->tokens);
                     }
                     return encoder_->RunBatch(tokens, embeddings, error);
                   }) {}

  ext::EmbeddingStatus EmbedInputs(
      const std::vector<ext::EmbeddingInput>& inputs,
      const std::function<bool()>& is_cancelled, ext::EmbeddingBatch* batch,
      std::string* error = nullptr,
      const ext::EmbeddingRequestOptions& request = {}) override {
    if (device_lost()) {
      if (error != nullptr) {
        *error = "qwen3-embedding-4b: GPU device lost";
      }
      return ext::EmbeddingStatus::kDeviceLost;
    }
    PreparedInputs prepared;
    std::size_t failed_index = 0;
    switch (PrepareInputs(tokenizer_, inputs, request.truncate, &prepared,
                          &failed_index, error)) {
      case PrepareStatus::kOk:
        break;
      case PrepareStatus::kInputTooLong:
        batch->failed_index = failed_index;
        return ext::EmbeddingStatus::kInputTooLong;
      case PrepareStatus::kInvalidInput:
        return ext::EmbeddingStatus::kInvalidInput;
      case PrepareStatus::kInvalidAudioInput:
        return ext::EmbeddingStatus::kInvalidAudioInput;
      case PrepareStatus::kInvalidVideoInput:
        return ext::EmbeddingStatus::kInvalidVideoInput;
    }
    if (is_cancelled && is_cancelled()) {
      return ext::EmbeddingStatus::kCancelled;
    }
    std::vector<EncoderSequence> sequences;
    sequences.reserve(prepared.sequences.size());
    for (auto& tokens : prepared.sequences) {
      sequences.push_back({std::move(tokens), is_cancelled});
    }
    std::string run_error;
    switch (scheduler_.Run(sequences, is_cancelled, &batch->embeddings,
                           &run_error)) {
      case BatchScheduler::Outcome::kOk:
        batch->token_counts = std::move(prepared.token_counts);
        return ext::EmbeddingStatus::kOk;
      case BatchScheduler::Outcome::kCancelled:
        return ext::EmbeddingStatus::kCancelled;
      case BatchScheduler::Outcome::kFailed:
        break;
    }
    if (error != nullptr) {
      *error = std::move(run_error);
    }
    if (encoder_->device_lost()) {
      device_lost_.store(true);
      return ext::EmbeddingStatus::kDeviceLost;
    }
    if (is_cancelled && is_cancelled()) {
      return ext::EmbeddingStatus::kCancelled;
    }
    return ext::EmbeddingStatus::kFailed;
  }

  bool device_lost() const noexcept override {
    return device_lost_.load() || encoder_->device_lost();
  }

private:
  Tokenizer tokenizer_;
  std::unique_ptr<hip::EncoderRuntime> encoder_;
  BatchScheduler scheduler_;
  std::atomic<bool> device_lost_{false};
};

std::unique_ptr<gufo::ext::EmbeddingRunner> CreateRunner(
    const std::string& model_root, hip::EncoderOptions options,
    std::string* error) {
  // The shipped module serves Qwen3-Embedding-4B only: the probe, the load
  // checks and the forward pass all take this one geometry.
  options.geometry = kQwen3Embedding4B;
  const std::string problem = ExplainModel(model_root, options.geometry);
  if (!problem.empty()) {
    if (error != nullptr) {
      *error = "qwen3-embedding-4b cannot serve " + model_root + ": " + problem;
    }
    return nullptr;
  }
  std::string load_error;
  // A model directory holds exactly one .gguf (ExplainModel checked it).
  const std::filesystem::path model_file =
      ResolveModelFile(model_root, &load_error);
  if (model_file.empty()) {
    if (error != nullptr) {
      *error = "qwen3-embedding-4b cannot serve " + model_root + ": " +
               load_error;
    }
    return nullptr;
  }
  std::optional<Tokenizer> tokenizer;
  {
    const auto reader =
        gufo::core::GgufReader::OpenFile(model_file, &load_error);
    if (!reader) {
      if (error != nullptr) {
        *error = "qwen3-embedding-4b: cannot read " + model_file.string() +
                 ": " + load_error;
      }
      return nullptr;
    }
    tokenizer = Tokenizer::Load(*reader, &load_error);
  }
  if (!tokenizer.has_value()) {
    if (error != nullptr) {
      *error = "qwen3-embedding-4b tokenizer failed to load: " + load_error;
    }
    return nullptr;
  }
  auto encoder =
      hip::EncoderRuntime::Create(model_file.string(), &load_error, options);
  if (!encoder) {
    if (error != nullptr) {
      *error = "qwen3-embedding-4b encoder failed to load: " + load_error;
    }
    return nullptr;
  }
  const hip::LoadReport& report = encoder->load_report();
  std::fprintf(stderr,
               "qwen3-embedding-4b: loaded %.2f GB of Q8_0 weights in %.2f s "
               "(open %.2f s), %.2f GB scratch for %zu tokens, warm-up %.2f "
               "s, activations %s%s\n",
               double(report.weight_bytes) / 1e9, report.upload_seconds,
               report.open_seconds, double(report.scratch_bytes) / 1e9,
               encoder->options().max_batch_tokens, report.warmup_seconds,
               std::string(hip::ToString(encoder->options().activations)).c_str(),
               report.managed_fallback ? ", managed-memory fallback used" : "");
  return std::make_unique<Qwen3EmbeddingRunner>(std::move(*tokenizer),
                                                std::move(encoder));
}

}  // namespace

std::unique_ptr<gufo::ext::EmbeddingRunner> CreateQwen3EmbeddingRunner(
    const std::string& model_root, std::string* error) {
  return CreateRunner(model_root, hip::EncoderOptions{}, error);
}

// `gufo serve embedding --qwen3-embedding-4b-activations exact|llamacpp-q8`
// picks the matmul input rounding (default exact; llamacpp-q8 rounds the
// activations to Q8_0 the way llama.cpp does, a diagnostic).
std::unique_ptr<gufo::ext::EmbeddingRunner>
CreateQwen3EmbeddingRunnerWithOptions(
    const gufo::ext::EmbeddingRunnerOptions& runner_options,
    std::string* error) {
  hip::EncoderOptions options;
  if (const std::string* value = gufo::ext::FindOption<std::string>(
          runner_options.provider_options, kActivationsOption);
      value != nullptr) {
    if (!hip::ParseActivations(*value, &options.activations)) {
      if (error != nullptr) {
        *error = std::string(kActivationsOption) +
                 " must be exact or llamacpp-q8, not " + *value;
      }
      return nullptr;
    }
  }
  return CreateRunner(runner_options.model_root, options, error);
}
#endif

}  // namespace qwen3_embedding_4b

void qwen3_embedding_4b_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_qwen3_embedding_4b::
                           kProvider_qwen3_embedding_4b);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddEmbeddingProvider({
      .id = "qwen3-embedding-4b",
      .probe = &qwen3_embedding_4b::ProbeQwen3Embedding,
      .resolve = &qwen3_embedding_4b::ResolveQwen3Embedding,
      .create = &qwen3_embedding_4b::CreateQwen3EmbeddingRunner,
      .create_with_options =
          &qwen3_embedding_4b::CreateQwen3EmbeddingRunnerWithOptions,
  });
#endif
}
