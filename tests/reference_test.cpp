// The frozen reference set on the CPU: the extension's tokenizer and input
// preparation must give exactly the ids llama.cpp b9925 embedded for every
// text of tests/fixtures/reference_texts.json (recorded in
// tests/fixtures/reference_llamacpp_b9925.json by
// tools/reference/llamacpp_reference.py), so the GPU golden test, which runs
// from those ids, measures the forward pass alone and a client's request
// reaches the same ids.
//
// Gated, for all 128 texts: the text sent as one part (what a client that
// writes the instruction itself sends) gives the recorded ids; texts marked
// `truncate` are refused without truncation and cut to the recorded 8191 ids
// plus the EOS with it. Gated for the 56 texts with a non-empty prompt (the
// queries): the `prompt_name` route, the prompt and the input as two text
// parts as Gufo sends them, gives the same recorded ids. The reference
// tokenizes the joined string, as sentence-transformers does, and so does
// PrepareInputs, which joins the text parts before encoding.
//
// Fixture integrity, gated without the GGUF too: the text fixture's SHA-256
// and the vector file's equal the values recorded in the metadata, each row's
// SHA-256 equals its recorded row_sha256, and the rows are 128 x 4096 finite
// float32 of unit length. `--without-model` (CTest
// qwen3_embedding_4b.reference_without_model) runs only these checks.
//
// The id checks need QWEN3_EMBEDDING_4B_MODEL (only the header and vocabulary
// are read); without it the test exits 77 (skipped) after the fixture checks.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <gufo/ext/embeddings.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/sha256.hpp>
#include <iostream>
#include <map>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/inputs.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/support.hpp"

namespace {

using gufo::ext::EmbeddingInput;
using gufo::ext::EmbeddingPart;
using qwen3_embedding_4b::PrepareInputs;
using qwen3_embedding_4b::PrepareStatus;
using qwen3_embedding_4b::PreparedInputs;
using qwen3_embedding_4b::Tokenizer;
using qwen3_embedding_4b::testing::Check;

constexpr std::size_t kTexts = 128;
constexpr std::size_t kDim = 4096;
// Texts with the `query` prompt in the frozen set (40 English queries and
// 16 multilingual ones).
constexpr std::size_t kPromptRoutes = 56;

std::vector<std::uint32_t> Ids(const gufo::json::Value& array) {
  std::vector<std::uint32_t> ids;
  for (const auto& id : array.items()) {
    ids.push_back(static_cast<std::uint32_t>(id.as_size()));
  }
  return ids;
}

std::size_t FirstDifference(const std::vector<std::uint32_t>& a,
                            const std::vector<std::uint32_t>& b) {
  std::size_t at = 0;
  while (at < a.size() && at < b.size() && a[at] == b[at]) {
    ++at;
  }
  return at;
}

std::vector<std::uint32_t> Prepare(const Tokenizer& tokenizer,
                                   std::vector<EmbeddingPart> parts, bool truncate,
                                   PrepareStatus* status) {
  PreparedInputs prepared;
  std::size_t failed = 0;
  std::string error;
  *status = PrepareInputs(tokenizer, {EmbeddingInput{std::move(parts)}}, truncate,
                          &prepared, &failed, &error);
  return *status == PrepareStatus::kOk ? prepared.sequences.at(0)
                                       : std::vector<std::uint32_t>{};
}

}  // namespace

int main(int argc, char** argv) {
  qwen3_embedding_4b::testing::TestName() = "reference_test";
  const auto dir = qwen3_embedding_4b::testing::FixtureDir();
  const auto texts_json = qwen3_embedding_4b::testing::ReadFile(dir / "reference_texts.json");
  const auto meta_json =
      qwen3_embedding_4b::testing::ReadFile(dir / "reference_llamacpp_b9925.json");
  Check(texts_json.has_value(), "missing reference_texts.json");
  Check(meta_json.has_value(), "missing reference_llamacpp_b9925.json");
  const gufo::json::Value texts_root = gufo::json::parse(*texts_json);
  const gufo::json::Value meta_root = gufo::json::parse(*meta_json);
  const auto as_bytes = [](const std::string& data) {
    return std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(data.data()), data.size());
  };

  // The text fixture is the one the vectors were captured from.
  const auto* texts_entry = meta_root.find("texts");
  Check(texts_entry != nullptr, "metadata has no texts entry");
  const std::string texts_sha256 = gufo::crypto::Sha256Hex(as_bytes(*texts_json));
  Check(texts_sha256 == texts_entry->member_str("sha256", ""),
        "reference_texts.json SHA-256 " + texts_sha256 + " differs from the metadata's " +
            texts_entry->member_str("sha256", ""));

  // The vectors: 128 rows of 4096 little-endian float32, unit length, the
  // file and every row hashing to the recorded SHA-256.
  const auto* vectors = meta_root.find("vectors");
  Check(vectors != nullptr, "metadata has no vectors entry");
  const auto blob =
      qwen3_embedding_4b::testing::ReadFile(dir / vectors->member_str("file", ""));
  Check(blob.has_value(), "missing vector file " + vectors->member_str("file", ""));
  Check(blob->size() == kTexts * kDim * sizeof(float),
        "vector file has " + std::to_string(blob->size()) + " bytes");
  const std::string blob_sha256 = gufo::crypto::Sha256Hex(as_bytes(*blob));
  Check(blob_sha256 == vectors->member_str("sha256", ""),
        "vector file SHA-256 " + blob_sha256 + " differs from the metadata's " +
            vectors->member_str("sha256", ""));
  const auto& meta_items = meta_root.find("texts_meta")->items();
  Check(meta_items.size() == kTexts, "expected 128 entries in texts_meta");
  constexpr std::size_t kRowBytes = kDim * sizeof(float);
  double worst_norm = 0;
  for (std::size_t row = 0; row < kTexts; ++row) {
    const auto* row_bytes =
        reinterpret_cast<const std::uint8_t*>(blob->data()) + row * kRowBytes;
    Check(gufo::crypto::Sha256Hex(std::span<const std::uint8_t>(row_bytes, kRowBytes)) ==
              meta_items[row].member_str("row_sha256", ""),
          "row " + std::to_string(row) + " SHA-256 differs from its row_sha256");
    double sum = 0;
    for (std::size_t i = 0; i < kDim; ++i) {
      const auto* bytes = row_bytes + i * 4;
      const std::uint32_t bits = std::uint32_t(bytes[0]) | std::uint32_t(bytes[1]) << 8 |
                                 std::uint32_t(bytes[2]) << 16 |
                                 std::uint32_t(bytes[3]) << 24;
      float value;
      std::memcpy(&value, &bits, sizeof(value));
      Check(std::isfinite(value), "non-finite value in row " + std::to_string(row));
      sum += double(value) * value;
    }
    worst_norm = std::max(worst_norm, std::abs(std::sqrt(sum) - 1.0));
  }
  Check(worst_norm < 1e-5, "a reference row is not unit length");
  std::cout << "reference_test: fixtures intact: texts SHA-256 " << texts_sha256.substr(0, 12)
            << "..., vectors SHA-256 " << blob_sha256.substr(0, 12)
            << "..., 128/128 row SHA-256, 128 x 4096 unit rows (max |norm-1| " << worst_norm
            << ")\n";
  if (qwen3_embedding_4b::testing::WithoutModel(argc, argv)) {
    return 0;
  }

  const auto model = qwen3_embedding_4b::testing::ModelPath();
  if (!model.has_value()) {
    std::cout << "reference_test: QWEN3_EMBEDDING_4B_MODEL unset; id checks skipped\n";
    return qwen3_embedding_4b::testing::kSkip;
  }
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(*model, &error);
  Check(reader != nullptr, "cannot open " + model->string() + ": " + error);
  const auto tokenizer = Tokenizer::Load(*reader, &error);
  Check(tokenizer.has_value(), "tokenizer load failed: " + error);

  // Prompts as the fixture records them (from the checkpoint's
  // config_sentence_transformers.json).
  const auto* prompts = texts_root.find("prompts");
  Check(prompts != nullptr, "text fixture has no prompts");
  const std::map<std::string, std::string> prompt = {
      {"query", prompts->member_str("query", "")},
      {"document", prompts->member_str("document", "")}};
  Check(!prompt.at("query").empty() && prompt.at("document").empty(),
        "unexpected prompts in the text fixture");

  const auto& text_items = texts_root.find("texts")->items();
  Check(text_items.size() == kTexts, "expected 128 texts in the text fixture");

  std::size_t equal = 0, total_ids = 0, truncated = 0;
  std::size_t prompt_routes = 0, prompt_route_differ = 0;
  std::map<std::string, std::size_t> groups;
  std::vector<std::string> failures;
  for (std::size_t index = 0; index < kTexts; ++index) {
    const auto& text_item = text_items[index];
    const auto& meta_item = meta_items[index];
    const std::string id = text_item.member_str("id", "");
    Check(meta_item.member_str("id", "") == id &&
              meta_item.member_size("index", kTexts) == index,
          "fixtures disagree at index " + std::to_string(index));
    const std::string name = text_item.member_str("prompt_name", "");
    const std::string input = text_item.member_str("input", "");
    const bool truncate = text_item.find("truncate")->as_bool();
    const auto expected = Ids(*meta_item.find("ids"));
    Check(expected.size() == meta_item.member_size("n_ids", 0), id + " n_ids");
    total_ids += expected.size();
    ++groups[text_item.member_str("group", "")];

    // One part, as a client that writes the instruction itself sends it.
    const std::string text = prompt.at(name) + input;
    PrepareStatus status{};
    const auto ids = Prepare(*tokenizer, {{EmbeddingPart::Type::kText, text}}, truncate,
                             &status);
    if (status != PrepareStatus::kOk || ids != expected) {
      std::ostringstream line;
      line << id << ": status " << static_cast<int>(status) << ", " << ids.size()
           << " ids vs " << expected.size() << ", first difference at "
           << FirstDifference(ids, expected);
      failures.push_back(line.str());
    } else {
      ++equal;
    }
    if (truncate) {
      ++truncated;
      PrepareStatus refused{};
      (void)Prepare(*tokenizer, {{EmbeddingPart::Type::kText, text}}, false, &refused);
      Check(refused == PrepareStatus::kInputTooLong,
            id + " is over the limit but was accepted without truncation");
      Check(expected.size() == qwen3_embedding_4b::kMaxSequenceTokens &&
                expected.back() == tokenizer->eos_id(),
            id + " recorded ids are not 8191 + EOS");
    }

    // The prompt_name route: the prompt and the input as two parts. Gated.
    if (!prompt.at(name).empty()) {
      ++prompt_routes;
      PrepareStatus route_status{};
      const auto route = Prepare(*tokenizer,
                                 {{EmbeddingPart::Type::kText, prompt.at(name)},
                                  {EmbeddingPart::Type::kText, input}},
                                 truncate, &route_status);
      if (route_status != PrepareStatus::kOk || route != expected) {
        ++prompt_route_differ;
        std::ostringstream line;
        line << id << " (prompt_name route): status " << static_cast<int>(route_status)
             << ", " << route.size() << " ids vs " << expected.size()
             << ", first difference at " << FirstDifference(route, expected);
        failures.push_back(line.str());
      }
    }
  }

  Check(prompt_routes == kPromptRoutes,
        "expected " + std::to_string(kPromptRoutes) + " texts with a prompt, found " +
            std::to_string(prompt_routes));
  std::cout << "reference_test: " << equal << "/" << kTexts
            << " texts give llama.cpp b9925's ids (" << total_ids << " ids; groups";
  for (const auto& [group, count] : groups) {
    std::cout << ' ' << group << ' ' << count;
  }
  std::cout << "); truncated texts " << truncated << "; prompt_name route "
            << prompt_routes - prompt_route_differ << "/" << prompt_routes
            << " give the joined string's ids\n";
  for (std::size_t i = 0; i < failures.size() && i < 20; ++i) {
    std::cout << "MISMATCH " << failures[i] << '\n';
  }
  if (!failures.empty()) {
    std::cout << "FAIL reference_test: " << failures.size()
              << " checks differ (one-part texts and prompt_name routes)\n";
    return 1;
  }
  return 0;
}
