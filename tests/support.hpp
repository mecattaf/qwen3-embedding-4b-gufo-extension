// Shared helpers for the host tests: checks, the GGUF paths, fixtures, the
// 8B geometry (tests only) and a small GGUF writer for synthetic checkpoints.
#ifndef QWEN3_EMBEDDING_4B_TESTS_SUPPORT_HPP_
#define QWEN3_EMBEDDING_4B_TESTS_SUPPORT_HPP_

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

#include "src/config.hpp"

#ifndef QWEN3_EMBEDDING_4B_FIXTURE_DIR
#define QWEN3_EMBEDDING_4B_FIXTURE_DIR "tests/fixtures"
#endif

namespace qwen3_embedding_4b::testing {

inline constexpr int kSkip = 77;

inline const char*& TestName() {
  static const char* name = "qwen3_embedding_4b_test";
  return name;
}

inline void Check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL " << TestName() << ": " << message << '\n';
    std::exit(1);
  }
}

/// Qwen3-Embedding-8B: the same engine at hidden 4096 and FFN 12288. It lives
/// only here: the shipped module serves and probes kQwen3Embedding4B alone.
/// The tests run the 8B through the same code to show its path is unchanged.
inline constexpr Geometry kQwen3Embedding8B{
    .layers = 36,
    .hidden = 4096,
    .feed_forward = 12288,
    .heads = 32,
    .kv_heads = 8,
    .head_dim = 128,
    .vocab = 151665,
};

/// "4b" or "8b" (a test's --geometry value), else nullopt.
inline std::optional<Geometry> GeometryNamed(std::string_view name) {
  if (name == "4b") {
    return kQwen3Embedding4B;
  }
  if (name == "8b") {
    return kQwen3Embedding8B;
  }
  return std::nullopt;
}

/// "4B" or "8B" for the two geometries above, else "custom".
inline std::string_view GeometryLabel(const Geometry& geometry) {
  return geometry == kQwen3Embedding4B   ? "4B"
         : geometry == kQwen3Embedding8B ? "8B"
                                         : "custom";
}

/// The regular file named by `variable`, or nullopt when it is unset, empty
/// or names no regular file.
inline std::optional<std::filesystem::path> PathFromEnvironment(
    const char* variable) {
  const char* value = std::getenv(variable);
  if (value == nullptr || *value == '\0') {
    return std::nullopt;
  }
  std::filesystem::path path(value);
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error)) {
    return std::nullopt;
  }
  return path;
}

/// The Library GGUF from QWEN3_EMBEDDING_4B_MODEL, or nullopt when unset or
/// missing (tests that need it then skip).
inline std::optional<std::filesystem::path> ModelPath() {
  return PathFromEnvironment("QWEN3_EMBEDDING_4B_MODEL");
}

/// The Qwen3-Embedding-8B Q8_0 GGUF from
/// QWEN3_EMBEDDING_4B_REGRESSION_8B_MODEL, or nullopt (the 8B regression
/// checks then skip; they read only its header).
inline std::optional<std::filesystem::path> Regression8BModelPath() {
  return PathFromEnvironment("QWEN3_EMBEDDING_4B_REGRESSION_8B_MODEL");
}

/// True when the test runs as qwen3_embedding_4b.<label>_without_model
/// (`--without-model`): it then stops after the checks that need no GGUF and
/// passes, whether or not QWEN3_EMBEDDING_4B_MODEL is set.
inline bool WithoutModel(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "--without-model") {
    std::cout << TestName()
              << ": --without-model: the checks that need the GGUF run in the "
                 "test without this flag\n";
    return true;
  }
  return false;
}

inline std::filesystem::path FixtureDir() {
  if (const char* value = std::getenv("GUFO_FIXTURE_DIR");
      value != nullptr && *value != '\0') {
    return value;
  }
  return QWEN3_EMBEDDING_4B_FIXTURE_DIR;
}

inline std::optional<std::string> ReadFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return std::nullopt;
  }
  return std::string(std::istreambuf_iterator<char>(input),
                     std::istreambuf_iterator<char>());
}

/// A fresh directory under the system temp dir, removed on destruction.
class TempDir {
public:
  explicit TempDir(std::string_view tag) {
    path_ = std::filesystem::temp_directory_path() /
            (std::string("qwen3_embedding_4b_") + std::string(tag) + "_" +
             std::to_string(::getpid()));
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }
  ~TempDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
  std::filesystem::path path_;
};

/// Writes GGUF v3 files with the value types the probe reads.
class GgufWriter {
public:
  struct StringArray {
    std::vector<std::string> values;
  };
  struct Int32Array {
    std::vector<std::int32_t> values;
  };
  using Value = std::variant<std::uint32_t, float, bool, std::string,
                             StringArray, Int32Array>;
  struct TensorSpec {
    std::string name;
    std::uint32_t type;  // ggml type id: 0 F32, 1 F16, 8 Q8_0
    std::vector<std::uint64_t> dims;
  };

  void Set(std::string key, Value value) {
    for (auto& entry : metadata_) {
      if (entry.first == key) {
        entry.second = std::move(value);
        return;
      }
    }
    metadata_.emplace_back(std::move(key), std::move(value));
  }
  void Erase(std::string_view key) {
    std::erase_if(metadata_, [&](const auto& entry) { return entry.first == key; });
  }
  void AddTensor(TensorSpec tensor) { tensors_.push_back(std::move(tensor)); }
  /// Changes the stored type of a tensor already added.
  bool SetTensorType(std::string_view name, std::uint32_t type) {
    for (auto& tensor : tensors_) {
      if (tensor.name == name) {
        tensor.type = type;
        return true;
      }
    }
    return false;
  }

  void Write(const std::filesystem::path& path) const {
    std::string out;
    Raw(out, "GGUF", 4);
    U32(out, 3);
    U64(out, tensors_.size());
    U64(out, metadata_.size());
    for (const auto& [key, value] : metadata_) {
      Str(out, key);
      std::visit([&](const auto& v) { Put(out, v); }, value);
    }
    std::uint64_t offset = 0;
    for (const auto& tensor : tensors_) {
      Str(out, tensor.name);
      U32(out, static_cast<std::uint32_t>(tensor.dims.size()));
      std::uint64_t elements = 1;
      for (const auto dim : tensor.dims) {
        U64(out, dim);
        elements *= dim;
      }
      U32(out, tensor.type);
      U64(out, offset);
      const std::uint64_t bytes = tensor.type == 0   ? elements * 4
                                  : tensor.type == 1 ? elements * 2
                                                     : elements / 32 * 34;
      offset += (bytes + 31) / 32 * 32;
    }
    out.resize((out.size() + 31) / 32 * 32, '\0');
    {
      std::ofstream file(path, std::ios::binary | std::ios::trunc);
      file.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    // The tensor data is all zeros: extend the file sparsely, so a
    // full-size synthetic checkpoint costs no disk.
    std::filesystem::resize_file(path, out.size() + offset);
  }

private:
  static void Raw(std::string& out, const void* data, std::size_t size) {
    out.append(static_cast<const char*>(data), size);
  }
  static void U32(std::string& out, std::uint32_t value) { Raw(out, &value, 4); }
  static void U64(std::string& out, std::uint64_t value) { Raw(out, &value, 8); }
  static void Str(std::string& out, std::string_view value) {
    U64(out, value.size());
    Raw(out, value.data(), value.size());
  }
  static void Put(std::string& out, std::uint32_t value) {
    U32(out, 4);
    U32(out, value);
  }
  static void Put(std::string& out, float value) {
    U32(out, 6);
    Raw(out, &value, 4);
  }
  static void Put(std::string& out, bool value) {
    U32(out, 7);
    const char byte = value ? 1 : 0;
    Raw(out, &byte, 1);
  }
  static void Put(std::string& out, const std::string& value) {
    U32(out, 8);
    Str(out, value);
  }
  static void Put(std::string& out, const StringArray& value) {
    U32(out, 9);
    U32(out, 8);
    U64(out, value.values.size());
    for (const auto& item : value.values) {
      Str(out, item);
    }
  }
  static void Put(std::string& out, const Int32Array& value) {
    U32(out, 9);
    U32(out, 5);
    U64(out, value.values.size());
    for (const auto item : value.values) {
      Raw(out, &item, 4);
    }
  }

  std::vector<std::pair<std::string, Value>> metadata_;
  std::vector<TensorSpec> tensors_;
};

/// A writer holding the metadata and tensor table of a Qwen3-Embedding Q8_0
/// checkpoint of `geometry`, with a placeholder vocabulary of the right size
/// and all-zero (sparse) tensor data. Every field but the geometry's is the
/// official GGUFs' (Qwen3-Embedding-4B and -8B share them).
inline GgufWriter SyntheticCheckpoint(const Geometry& geometry) {
  constexpr std::uint32_t kF32 = 0, kQ8_0 = 8;
  const std::uint64_t hidden = geometry.hidden;
  const std::uint64_t feed_forward = geometry.feed_forward;
  const std::uint64_t head_dim = geometry.head_dim;
  const std::uint64_t q_width = geometry.q_width();
  const std::uint64_t kv_width = geometry.kv_width();
  GgufWriter writer;
  writer.Set("general.architecture", std::string("qwen3"));
  writer.Set("general.alignment", std::uint32_t{32});
  writer.Set("qwen3.block_count", geometry.layers);
  writer.Set("qwen3.context_length", std::uint32_t{40960});
  writer.Set("qwen3.embedding_length", geometry.hidden);
  writer.Set("qwen3.feed_forward_length", geometry.feed_forward);
  writer.Set("qwen3.attention.head_count", geometry.heads);
  writer.Set("qwen3.attention.head_count_kv", geometry.kv_heads);
  writer.Set("qwen3.attention.key_length", geometry.head_dim);
  writer.Set("qwen3.attention.value_length", geometry.head_dim);
  writer.Set("qwen3.rope.freq_base", 1.0e6F);
  writer.Set("qwen3.attention.layer_norm_rms_epsilon", 1.0e-6F);
  writer.Set("qwen3.pooling_type", std::uint32_t{3});
  writer.Set("tokenizer.ggml.model", std::string("gpt2"));
  writer.Set("tokenizer.ggml.pre", std::string("qwen2"));
  GgufWriter::StringArray tokens;
  tokens.values.reserve(geometry.vocab);
  for (std::uint32_t id = 0; id < geometry.vocab; ++id) {
    tokens.values.push_back("t" + std::to_string(id));
  }
  writer.Set("tokenizer.ggml.tokens", std::move(tokens));
  writer.Set("tokenizer.ggml.token_type",
             GgufWriter::Int32Array{std::vector<std::int32_t>(geometry.vocab, 1)});
  writer.Set("tokenizer.ggml.merges", GgufWriter::StringArray{{"t 1", "t1 2"}});
  writer.Set("tokenizer.ggml.eos_token_id", std::uint32_t{151643});
  writer.Set("tokenizer.ggml.padding_token_id", std::uint32_t{151643});
  writer.Set("tokenizer.ggml.add_eos_token", true);
  writer.Set("tokenizer.ggml.add_bos_token", false);

  writer.AddTensor({"token_embd.weight", kQ8_0, {hidden, geometry.vocab}});
  for (std::uint32_t layer = 0; layer < geometry.layers; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    writer.AddTensor({p + "attn_norm.weight", kF32, {hidden}});
    writer.AddTensor({p + "attn_q.weight", kQ8_0, {hidden, q_width}});
    writer.AddTensor({p + "attn_k.weight", kQ8_0, {hidden, kv_width}});
    writer.AddTensor({p + "attn_v.weight", kQ8_0, {hidden, kv_width}});
    writer.AddTensor({p + "attn_q_norm.weight", kF32, {head_dim}});
    writer.AddTensor({p + "attn_k_norm.weight", kF32, {head_dim}});
    writer.AddTensor({p + "attn_output.weight", kQ8_0, {q_width, hidden}});
    writer.AddTensor({p + "ffn_norm.weight", kF32, {hidden}});
    writer.AddTensor({p + "ffn_gate.weight", kQ8_0, {hidden, feed_forward}});
    writer.AddTensor({p + "ffn_up.weight", kQ8_0, {hidden, feed_forward}});
    writer.AddTensor({p + "ffn_down.weight", kQ8_0, {feed_forward, hidden}});
  }
  writer.AddTensor({"output_norm.weight", kF32, {hidden}});
  return writer;
}

}  // namespace qwen3_embedding_4b::testing

#endif  // QWEN3_EMBEDDING_4B_TESTS_SUPPORT_HPP_
