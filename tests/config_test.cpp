// Checks the geometry, the config reader and the tensor binding.
//
// Without a GGUF: CheckConfig on edited configs; configs and synthetic
// (sparse, full-size) GGUFs of Qwen3-Embedding-4B and -8B, each accepted by
// CheckConfig, CheckTensors and Weights::Bind under its own geometry and
// refused under the other; the kernels' geometry bounds; and the device
// memory plan (weights and scratch at 8,192 batch tokens) of both
// geometries, from the same expressions the runtime allocates with, the 8B's
// equal to the 8B extension's measured load log (weights 8.04 GB, scratch
// 2.81 GB, attention 545.26 MB).
//
// With QWEN3_EMBEDDING_4B_MODEL set: the real Q8_0 GGUF's scalars and the
// shape, type and size of every bound weight under the shipped geometry. With
// QWEN3_EMBEDDING_4B_REGRESSION_8B_MODEL set too: the real 8B GGUF binds all
// 398 tensors under the 8B geometry and is refused under the 4B's (header
// only; skipped when unset).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <gufo/ext/gguf_reader.hpp>
#include <iostream>
#include <string>

#include "src/config.hpp"
#include "src/hip/plan.hpp"
#include "src/weights.hpp"
#include "tests/support.hpp"

namespace {

using qwen3_embedding_4b::Config;
using qwen3_embedding_4b::Geometry;
using qwen3_embedding_4b::kQwen3Embedding4B;
using qwen3_embedding_4b::testing::Check;
using qwen3_embedding_4b::testing::GeometryLabel;
using qwen3_embedding_4b::testing::kQwen3Embedding8B;

/// The scalars of an official Qwen3-Embedding Q8_0 GGUF of `geometry`.
Config GoodConfig(const Geometry& geometry = kQwen3Embedding4B) {
  Config config;
  config.architecture = "qwen3";
  config.block_count = geometry.layers;
  config.context_length = 40960;
  config.embedding_length = geometry.hidden;
  config.feed_forward_length = geometry.feed_forward;
  config.head_count = geometry.heads;
  config.head_count_kv = geometry.kv_heads;
  config.key_length = geometry.head_dim;
  config.value_length = geometry.head_dim;
  config.pooling_type = 3;
  config.rope_freq_base = 1.0e6F;
  config.rms_eps = 1.0e-6F;
  config.tokenizer_model = "gpt2";
  config.tokenizer_pre = "qwen2";
  config.add_eos = true;
  config.add_bos = false;
  config.eos_token_id = 151643;
  config.vocab_size = geometry.vocab;
  config.merges = 151387;
  return config;
}

void CheckRejects(const Config& config, std::string_view mention,
                  const Geometry& geometry = kQwen3Embedding4B) {
  const std::string problem = qwen3_embedding_4b::CheckConfig(config, geometry);
  Check(!problem.empty(), "config accepted, expected a mention of " +
                              std::string(mention));
  Check(problem.find(mention) != std::string::npos,
        "problem '" + problem + "' does not mention " + std::string(mention));
}

void EditedConfigs() {
  const auto check = [](const Config& config) {
    return qwen3_embedding_4b::CheckConfig(config, kQwen3Embedding4B);
  };
  Check(check(GoodConfig()).empty(),
        "the reference config is refused: " + check(GoodConfig()));
  {
    auto config = GoodConfig();
    config.architecture = "qwen2";
    CheckRejects(config, "general.architecture");
  }
  {
    auto config = GoodConfig();
    config.pooling_type.reset();
    CheckRejects(config, "qwen3.pooling_type is missing");
  }
  {
    auto config = GoodConfig();
    config.pooling_type = 1;  // mean
    CheckRejects(config, "qwen3.pooling_type is 1");
  }
  {
    auto config = GoodConfig();
    config.add_eos = false;
    CheckRejects(config, "add_eos_token");
  }
  {
    auto config = GoodConfig();
    config.add_bos = true;
    CheckRejects(config, "add_bos_token");
  }
  {
    auto config = GoodConfig();
    config.tokenizer_pre = "llama3";
    CheckRejects(config, "tokenizer.ggml.pre");
  }
  {
    auto config = GoodConfig();
    config.block_count = 28;  // Qwen3-Embedding-0.6B
    CheckRejects(config, "qwen3.block_count is 28");
  }
  {
    auto config = GoodConfig();
    config.embedding_length = 4096;  // Qwen3-Embedding-8B
    CheckRejects(config, "qwen3.embedding_length is 4096, expected 2560");
  }
  {
    auto config = GoodConfig();
    config.embedding_length = 1024;  // Qwen3-Embedding-0.6B
    CheckRejects(config, "qwen3.embedding_length is 1024, expected 2560");
  }
  {
    auto config = GoodConfig();
    config.feed_forward_length = 12288;  // Qwen3-Embedding-8B
    CheckRejects(config, "qwen3.feed_forward_length is 12288, expected 9728");
  }
  {
    auto config = GoodConfig();
    config.embedding_length = 4096;  // the 8B shape, both widths
    config.feed_forward_length = 12288;
    CheckRejects(config, "qwen3.embedding_length is 4096, expected 2560");
  }
  {
    auto config = GoodConfig();
    config.head_count_kv = 4;
    CheckRejects(config, "head_count_kv");
  }
  {
    auto config = GoodConfig();
    config.has_rope_scaling = true;
    CheckRejects(config, "RoPE scaling");
  }
  {
    auto config = GoodConfig();
    config.causal = false;
    CheckRejects(config, "causal");
  }
  {
    auto config = GoodConfig();
    config.causal = true;
    Check(check(config).empty(), "an explicit causal=true is refused");
  }
  {
    auto config = GoodConfig();
    config.rope_freq_base = 10000.0F;
    CheckRejects(config, "freq_base");
  }
  {
    auto config = GoodConfig();
    config.rms_eps = 1.0e-5F;
    CheckRejects(config, "epsilon");
  }
  {
    auto config = GoodConfig();
    config.vocab_size = 151669;
    CheckRejects(config, "tokenizer.ggml.tokens");
  }
  {
    auto config = GoodConfig();
    config.merges = 0;
    CheckRejects(config, "merges");
  }
  {
    auto config = GoodConfig();
    config.eos_token_id = 151665;
    CheckRejects(config, "eos_token_id");
  }
}

/// Each geometry's config passes under its own geometry and is refused under
/// the other, naming the first differing width.
void ConfigsPerGeometry() {
  Check(qwen3_embedding_4b::CheckConfig(GoodConfig(kQwen3Embedding8B),
                                        kQwen3Embedding8B)
            .empty(),
        "the 8B config is refused under the 8B geometry");
  CheckRejects(GoodConfig(kQwen3Embedding8B),
               "qwen3.embedding_length is 4096, expected 2560",
               kQwen3Embedding4B);
  CheckRejects(GoodConfig(kQwen3Embedding4B),
               "qwen3.embedding_length is 2560, expected 4096",
               kQwen3Embedding8B);
  {
    auto config = GoodConfig(kQwen3Embedding8B);
    config.feed_forward_length = 9728;
    CheckRejects(config, "qwen3.feed_forward_length is 9728, expected 12288",
                 kQwen3Embedding8B);
  }
}

void CheckTensor(const qwen3_embedding_4b::Tensor& tensor, std::string_view name,
                 gufo::core::GgmlType type, std::uint32_t cols,
                 std::uint32_t rows) {
  const std::string what(name);
  Check(tensor.data != nullptr, what + " has no data");
  Check(tensor.type == type, what + " has the wrong type");
  Check(tensor.cols == cols, what + " has " + std::to_string(tensor.cols) +
                                 " columns, expected " + std::to_string(cols));
  Check(tensor.rows == rows, what + " has " + std::to_string(tensor.rows) +
                                 " rows, expected " + std::to_string(rows));
  const std::size_t elements = static_cast<std::size_t>(cols) * rows;
  const std::size_t bytes = type == gufo::core::GgmlType::kQ8_0
                                ? elements / 32 * 34
                                : elements * 4;
  Check(tensor.bytes == bytes, what + " spans " + std::to_string(tensor.bytes) +
                                   " bytes, expected " + std::to_string(bytes));
}

/// Every bound tensor has the shape, type and size `geometry` gives it, and
/// their bytes add up to WeightBytes(geometry).
void CheckBound(const qwen3_embedding_4b::Weights& weights,
                const Geometry& geometry) {
  using gufo::core::GgmlType;
  const std::uint32_t hidden = geometry.hidden, ffn = geometry.feed_forward,
                      q = geometry.q_width(), kv = geometry.kv_width(),
                      head = geometry.head_dim;
  std::size_t bytes = 0;
  CheckTensor(weights.token_embd, "token_embd", GgmlType::kQ8_0, hidden,
              geometry.vocab);
  CheckTensor(weights.output_norm, "output_norm", GgmlType::kF32, hidden, 1);
  bytes += weights.token_embd.bytes + weights.output_norm.bytes;
  Check(weights.layers.size() == geometry.layers, "layer count");
  for (std::size_t index = 0; index < weights.layers.size(); ++index) {
    const auto& layer = weights.layers[index];
    const std::string prefix = "blk." + std::to_string(index) + ".";
    CheckTensor(layer.attn_norm, prefix + "attn_norm", GgmlType::kF32, hidden, 1);
    CheckTensor(layer.q, prefix + "attn_q", GgmlType::kQ8_0, hidden, q);
    CheckTensor(layer.k, prefix + "attn_k", GgmlType::kQ8_0, hidden, kv);
    CheckTensor(layer.v, prefix + "attn_v", GgmlType::kQ8_0, hidden, kv);
    CheckTensor(layer.q_norm, prefix + "attn_q_norm", GgmlType::kF32, head, 1);
    CheckTensor(layer.k_norm, prefix + "attn_k_norm", GgmlType::kF32, head, 1);
    CheckTensor(layer.attn_output, prefix + "attn_output", GgmlType::kQ8_0, q,
                hidden);
    CheckTensor(layer.ffn_norm, prefix + "ffn_norm", GgmlType::kF32, hidden, 1);
    CheckTensor(layer.gate, prefix + "ffn_gate", GgmlType::kQ8_0, hidden, ffn);
    CheckTensor(layer.up, prefix + "ffn_up", GgmlType::kQ8_0, hidden, ffn);
    CheckTensor(layer.down, prefix + "ffn_down", GgmlType::kQ8_0, ffn, hidden);
    for (const auto* tensor :
         {&layer.attn_norm, &layer.q, &layer.k, &layer.v, &layer.q_norm,
          &layer.k_norm, &layer.attn_output, &layer.ffn_norm, &layer.gate,
          &layer.up, &layer.down}) {
      bytes += tensor->bytes;
    }
  }
  Check(bytes == qwen3_embedding_4b::WeightBytes(geometry),
        "bound tensors span " + std::to_string(bytes) + " bytes, WeightBytes " +
            std::to_string(qwen3_embedding_4b::WeightBytes(geometry)));
}

/// The reader passes CheckConfig, CheckTensors and Bind under `own` and is
/// refused under `other` with `mention` in the reason.
void BindsOnlyUnder(const gufo::core::GgufReader& reader, const Geometry& own,
                    const Geometry& other, std::string_view mention,
                    std::string_view what) {
  const std::string name(what);
  const Config config = qwen3_embedding_4b::ReadConfig(reader);
  Check(qwen3_embedding_4b::CheckConfig(config, own).empty(),
        name + ": CheckConfig: " + qwen3_embedding_4b::CheckConfig(config, own));
  Check(qwen3_embedding_4b::CheckTensors(reader, own).empty(),
        name + ": CheckTensors: " + qwen3_embedding_4b::CheckTensors(reader, own));
  Check(reader.GetTensorCount() == own.tensor_count(), name + ": tensor count");
  std::string error;
  const auto weights = qwen3_embedding_4b::Weights::Bind(reader, own, &error);
  Check(weights.has_value(), name + ": Weights::Bind failed: " + error);
  CheckBound(*weights, own);

  const std::string refused = qwen3_embedding_4b::CheckConfig(config, other);
  Check(refused.find(mention) != std::string::npos,
        name + " under the other geometry: '" + refused +
            "', expected a mention of " + std::string(mention));
  const std::string tensors = qwen3_embedding_4b::CheckTensors(reader, other);
  Check(tensors.find("token_embd.weight") != std::string::npos,
        name + " tensors under the other geometry: '" + tensors + "'");
  error.clear();
  Check(!qwen3_embedding_4b::Weights::Bind(reader, other, &error).has_value() &&
            !error.empty(),
        name + " bound under the other geometry");
}

/// Sparse full-size GGUFs of both geometries.
void SyntheticFiles() {
  qwen3_embedding_4b::testing::TempDir dir("config");
  const struct {
    const Geometry& own;
    const Geometry& other;
    std::string_view mention;
  } cases[] = {
      {kQwen3Embedding4B, kQwen3Embedding8B,
       "qwen3.embedding_length is 2560, expected 4096"},
      {kQwen3Embedding8B, kQwen3Embedding4B,
       "qwen3.embedding_length is 4096, expected 2560"},
  };
  for (const auto& c : cases) {
    const std::string label(GeometryLabel(c.own));
    const auto path = dir.path() / ("synthetic_" + label + ".gguf");
    qwen3_embedding_4b::testing::SyntheticCheckpoint(c.own).Write(path);
    std::string error;
    const auto reader = gufo::core::GgufReader::OpenFile(path, &error);
    Check(reader != nullptr, "cannot open " + path.string() + ": " + error);
    BindsOnlyUnder(*reader, c.own, c.other, c.mention, "synthetic " + label);
  }
  std::cout << "config_test: synthetic 4B and 8B GGUFs bind under their own "
               "geometry only\n";
}

void KernelBounds() {
  using qwen3_embedding_4b::gpu::CheckKernelGeometry;
  Check(CheckKernelGeometry(kQwen3Embedding4B).empty(),
        "4B outside the kernel bounds: " + CheckKernelGeometry(kQwen3Embedding4B));
  Check(CheckKernelGeometry(kQwen3Embedding8B).empty(),
        "8B outside the kernel bounds: " + CheckKernelGeometry(kQwen3Embedding8B));
  const auto refuses = [](Geometry geometry, std::string_view mention) {
    const std::string problem = CheckKernelGeometry(geometry);
    Check(problem.find(mention) != std::string::npos,
          "kernel bounds: '" + problem + "', expected " + std::string(mention));
  };
  Geometry g = kQwen3Embedding4B;
  g.hidden = 2600;  // not a multiple of 256
  refuses(g, "ResidualNorm");
  g.hidden = 5120;  // 20 values per thread
  refuses(g, "ResidualNorm");
  g = kQwen3Embedding4B;
  g.feed_forward = 9730;
  refuses(g, "multiple of 32");
  g = kQwen3Embedding4B;
  g.head_dim = 64;
  refuses(g, "head_dim 64");
  g = kQwen3Embedding4B;
  g.kv_heads = 32;  // one query head per KV head
  refuses(g, "Attention runs 2, 4 or 8");
  std::cout << "config_test: both geometries inside the kernel bounds\n";
}

/// The device memory of both geometries at 8,192 batch tokens, from
/// PlanScratch and WeightBytes, the expressions the runtime allocates and
/// uploads with. Pinned to the byte, so a change to the 8B path shows here.
void MemoryPlan() {
  constexpr std::size_t kRows = 8192;
  const struct {
    const Geometry& geometry;
    std::size_t weights, scratch;
  } rows[] = {
      {kQwen3Embedding4B, 4273711264U, 2302845956U},
      {kQwen3Embedding8B, 8041156864U, 2806162436U},
  };
  std::cout << "config_test: device memory at " << kRows << " batch tokens\n"
            << "  geometry  weight bytes  scratch bytes  attention scratch  "
               "split workspace\n";
  for (const auto& row : rows) {
    const auto plan = qwen3_embedding_4b::hip::PlanScratch(row.geometry, kRows);
    const std::size_t weights = qwen3_embedding_4b::WeightBytes(row.geometry);
    char line[160];
    std::snprintf(line, sizeof(line), "  %-8s  %12zu  %13zu  %17zu  %15zu\n",
                  std::string(GeometryLabel(row.geometry)).c_str(), weights,
                  plan.total(), plan.attention, plan.quantized);
    std::cout << line;
    Check(weights == row.weights, "weight bytes changed: " +
                                      std::to_string(weights));
    Check(plan.total() == row.scratch, "scratch bytes changed: " +
                                           std::to_string(plan.total()));
  }
  // The 8B extension's load log (8B kit, Gufo v0.41.0, gfx1151): "weights
  // 8.04 GB, scratch 2.81 GB (attention 545.26 MB)", printed as bytes / 1e9
  // and / 1e6 with two decimals.
  const auto plan8 = qwen3_embedding_4b::hip::PlanScratch(kQwen3Embedding8B, kRows);
  const auto hundredths = [](std::size_t bytes, double unit) {
    return std::llround(double(bytes) / unit * 100.0);
  };
  Check(hundredths(qwen3_embedding_4b::WeightBytes(kQwen3Embedding8B), 1e9) == 804,
        "8B weights differ from the measured 8.04 GB");
  Check(hundredths(plan8.total(), 1e9) == 281,
        "8B scratch differs from the measured 2.81 GB");
  Check(hundredths(plan8.attention, 1e6) == 54526,
        "8B attention scratch differs from the measured 545.26 MB");
  std::cout << "config_test: the 8B plan equals the measured 8B load log "
               "(8.04 GB, 2.81 GB, 545.26 MB)\n";
}

int RealFile(const std::filesystem::path& path, const Geometry& geometry,
             const Geometry& other, std::string_view mention) {
  const std::string label(GeometryLabel(geometry));
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  Check(reader != nullptr, "cannot open " + path.string() + ": " + error);
  const Config config = qwen3_embedding_4b::ReadConfig(*reader);
  Check(config.architecture == "qwen3", "architecture is " + config.architecture);
  Check(config.block_count == geometry.layers, "block_count");
  Check(config.embedding_length == geometry.hidden, "embedding_length");
  Check(config.feed_forward_length == geometry.feed_forward, "feed_forward_length");
  Check(config.head_count == geometry.heads, "head_count");
  Check(config.head_count_kv == geometry.kv_heads, "head_count_kv");
  Check(config.key_length == geometry.head_dim &&
            config.value_length == geometry.head_dim,
        "key/value length");
  Check(config.pooling_type == 3U, "pooling_type is not last (3)");
  Check(config.rope_freq_base.has_value() && *config.rope_freq_base == 1.0e6F,
        "rope freq_base");
  Check(config.rms_eps.has_value() && *config.rms_eps == 1.0e-6F, "rms eps");
  Check(!config.has_rope_scaling, "RoPE scaling keys present");
  Check(config.tokenizer_model == "gpt2" && config.tokenizer_pre == "qwen2",
        "tokenizer is " + config.tokenizer_model + "/" + config.tokenizer_pre);
  Check(config.add_eos == true, "add_eos_token is not true");
  Check(!config.add_bos.value_or(false), "add_bos_token is true");
  Check(config.eos_token_id == 151643U, "eos_token_id is not 151643");
  Check(config.vocab_size == geometry.vocab,
        "vocab is " + std::to_string(config.vocab_size));
  Check(config.merges > 0, "no merges");
  Check(reader->GetTensorCount() == 398, "tensor count");
  BindsOnlyUnder(*reader, geometry, other, mention, "real " + label + " GGUF");
  std::cout << "config_test: real " << label << " GGUF " << path
            << " matches its geometry: 398 tensors bound, "
            << qwen3_embedding_4b::WeightBytes(geometry)
            << " weight bytes, 36 layers, vocab 151665, pooling last; refused "
               "under the other geometry\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  qwen3_embedding_4b::testing::TestName() = "config_test";
  EditedConfigs();
  ConfigsPerGeometry();
  std::cout << "config_test: edited configs refused with the right reason\n";
  KernelBounds();
  MemoryPlan();
  SyntheticFiles();
  if (qwen3_embedding_4b::testing::WithoutModel(argc, argv)) {
    return 0;
  }
  if (const auto regression = qwen3_embedding_4b::testing::Regression8BModelPath()) {
    RealFile(*regression, kQwen3Embedding8B, kQwen3Embedding4B,
             "qwen3.embedding_length is 4096, expected 2560");
  } else {
    std::cout << "config_test: QWEN3_EMBEDDING_4B_REGRESSION_8B_MODEL unset; "
                 "8B regression skipped\n";
  }
  const auto model = qwen3_embedding_4b::testing::ModelPath();
  if (!model.has_value()) {
    std::cout << "config_test: QWEN3_EMBEDDING_4B_MODEL unset; real GGUF checks "
                 "skipped\n";
    return qwen3_embedding_4b::testing::kSkip;
  }
  return RealFile(*model, kQwen3Embedding4B, kQwen3Embedding8B,
                  "qwen3.embedding_length is 2560, expected 4096");
}
