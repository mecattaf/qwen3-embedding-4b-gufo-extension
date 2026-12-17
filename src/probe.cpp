#include "probe.hpp"

#include <exception>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <system_error>
#include <utility>
#include <vector>

#include "config.hpp"
#include "weights.hpp"

namespace qwen3_embedding_4b {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kMaxPromptConfigBytes = 1 << 20;

bool IsGgufFile(const fs::path& path) {
  std::error_code status_error;
  return path.extension() == ".gguf" &&
         fs::is_regular_file(path, status_error);
}

bool Fail(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return false;
}

/// The `prompts` object of a sentence-transformers config, read the way
/// `gufo serve embedding` reads it (a missing or null table is no prompts).
bool ReadPromptConfig(const fs::path& path,
                      std::map<std::string, std::string>* prompts,
                      std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return Fail(error, "cannot read " + path.string());
  }
  // Read at most one byte past the limit, even if the file grows.
  std::string text(kMaxPromptConfigBytes + 1, '\0');
  input.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (input.bad() || (input.fail() && !input.eof())) {
    return Fail(error, "cannot read " + path.string());
  }
  text.resize(static_cast<std::size_t>(input.gcount()));
  if (text.size() > kMaxPromptConfigBytes) {
    return Fail(error, path.string() + " is larger than 1 MiB");
  }
  try {
    const gufo::json::Value root = gufo::json::parse(text);
    const gufo::json::Value* table =
        root.is_object() ? root.find("prompts") : nullptr;
    if (table == nullptr || table->is_null()) {
      return true;
    }
    if (!table->is_object()) {
      return Fail(error, path.string() + ": 'prompts' must be an object");
    }
    for (const auto& [name, value] : table->members()) {
      if (!value.is_string()) {
        return Fail(error,
                    path.string() + ": prompt '" + name + "' must be a string");
      }
      prompts->emplace(name, value.str());
    }
  } catch (const std::exception& parse_error) {
    return Fail(error, path.string() + ": " + parse_error.what());
  }
  return true;
}

}  // namespace

fs::path ResolveModelFile(std::string_view model_root, std::string* error) {
  const fs::path root(model_root);
  std::error_code status_error;
  if (fs::is_directory(root, status_error)) {
    std::vector<fs::path> found;
    fs::directory_iterator entries(root, status_error);
    if (status_error) {
      Fail(error, "cannot list " + root.string() + ": " +
                      status_error.message());
      return {};
    }
    for (const fs::directory_entry& entry : entries) {
      if (IsGgufFile(entry.path())) {
        found.push_back(entry.path());
      }
    }
    if (found.empty()) {
      Fail(error, "no .gguf file in " + root.string());
      return {};
    }
    if (found.size() > 1) {
      Fail(error, root.string() + " holds " + std::to_string(found.size()) +
                      " .gguf files; pass the one to serve");
      return {};
    }
    return found.front();
  }
  if (!IsGgufFile(root)) {
    Fail(error, "not a .gguf file or a directory holding one: " +
                    root.string());
    return {};
  }
  return root;
}

std::string ExplainModel(std::string_view model_root) {
  return ExplainModel(model_root, kQwen3Embedding4B);
}

std::string ExplainModel(std::string_view model_root,
                         const Geometry& geometry) {
  std::string error;
  const fs::path path = ResolveModelFile(model_root, &error);
  if (path.empty()) {
    return error;
  }
  const auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  if (!reader) {
    return "cannot read GGUF " + path.string() + ": " + error;
  }
  if (auto problem = CheckConfig(ReadConfig(*reader), geometry);
      !problem.empty()) {
    return problem;
  }
  return CheckTensors(*reader, geometry);
}

bool ProbeQwen3Embedding(std::string_view model_root) noexcept {
  try {
    return ExplainModel(model_root, kQwen3Embedding4B).empty();
  } catch (const std::exception&) {
    return false;
  } catch (...) {
    return false;
  }
}

bool ResolveQwen3Embedding(std::string_view model_root,
                           std::map<std::string, std::string>* prompts,
                           std::string* error) {
  try {
    if (auto problem = ExplainModel(model_root, kQwen3Embedding4B);
        !problem.empty()) {
      return Fail(error, std::move(problem));
    }
    if (prompts == nullptr) {
      return true;
    }
    prompts->clear();
    const fs::path root(model_root);
    const fs::path config = root / "config_sentence_transformers.json";
    std::error_code status_error;
    if (fs::is_directory(root, status_error) &&
        fs::exists(config, status_error)) {
      return ReadPromptConfig(config, prompts, error);
    }
    prompts->emplace("query", std::string(kQueryPrompt));
    prompts->emplace("document", std::string(kDocumentPrompt));
    return true;
  } catch (const std::exception& failure) {
    return Fail(error, failure.what());
  }
}

}  // namespace qwen3_embedding_4b
