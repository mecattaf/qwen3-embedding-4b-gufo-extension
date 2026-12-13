// Gate G3 on the GPU: every text of the frozen reference set
// (tests/fixtures/reference_texts.json) is run alone through the forward pass,
// from the ids llama.cpp b9925 embedded (tests/fixtures/
// reference_llamacpp_b9925.json), and against llama.cpp's CPU vectors
// (tests/fixtures/reference_llamacpp_b9925.f32) the cosines must reach
// min >= 0.999 and mean >= 0.9995: 0.1.0's own gate (its golden_hip_test.cpp,
// kG2Min and kG2Mean), kept by decision D2 (docs/STATUS.md). Reported, not
// gated: whether the pre-decided relaxation G3r (min >= 0.998, mean >= 0.9995)
// holds, and how many texts fall below it. The CPU reference rounds
// activations to Q8_0 where the default `exact` mode does not.
//
// Also checked: batch consistency, the 120 short texts in greedy packed
// batches against the same texts alone (min cosine >= 0.9999), and
// retrieval, each query's nearest passage among the queries' pairs equal to
// the reference's nearest (reported).
//
// The CPU test qwen3_embedding_4b.reference proves the tokenizer gives those
// ids, so this test measures the forward pass alone.
//
// Arguments (all optional; with none it is the ctest gate, the only run
// CTest registers):
//   --activations exact,llamacpp-q8   modes to run, one model load (default:
//                                      the runtime's default)
//   --groups query,document,...        groups to run (default: all)
//   --save PATH                        write {id, mode, cosine, embedding}
//                                      JSON lines
//   --geometry 4b|8b                   the engine geometry (default 4b, the
//                                      shipped one); the vectors are its
//                                      hidden width wide. 8b runs
//                                      Qwen3-Embedding-8B through the same
//                                      engine: the regression of the 8B path
//   --fixtures DIR                     reference_texts.json and the
//                                      reference_llamacpp_b9925.{json,f32}
//                                      pair to compare with (default: the
//                                      compiled-in tests/fixtures, or
//                                      GUFO_FIXTURE_DIR)
//   --model PATH                       the Q8_0 GGUF (default:
//                                      QWEN3_EMBEDDING_4B_MODEL)
//
// Needs a model (--model or QWEN3_EMBEDDING_4B_MODEL) and a HIP device;
// exits 77 (skipped) without. A --model path that is not a file fails.
// Written 2026-12-10, geometry flags 2026-12-13; not run yet (GPU phase).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iomanip>
#include <iostream>
#include <map>
#include <filesystem>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "src/hip/encoder_runtime.hpp"
#include "tests/support.hpp"

namespace {

using qwen3_embedding_4b::hip::Activations;
using qwen3_embedding_4b::hip::EncoderRuntime;

constexpr std::size_t kTexts = 128;
// G3: 0.1.0's own gate (min and mean over the texts run alone).
constexpr double kG3Min = 0.999, kG3Mean = 0.9995;
// G3r, the relaxation decided in advance (docs/QUALITY.md), reported only: the
// ctest gate stays G3. Used for filing only if G3's minimum fails and the
// other conditions of QUALITY.md hold.
constexpr double kG3rMin = 0.998;
// Packed batches against single sequences.
constexpr double kBatchMin = 0.9999;

struct Text {
  std::string id;
  std::string group;
  std::string pair;
  std::vector<std::uint32_t> ids;
  std::vector<float> reference;
};

double Cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    dot += double(a[i]) * b[i];
    na += double(a[i]) * a[i];
    nb += double(b[i]) * b[i];
  }
  return dot / std::sqrt(na * nb);
}

std::vector<std::string> Split(const std::string& text) {
  std::vector<std::string> out;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) {
      out.push_back(item);
    }
  }
  return out;
}

float LittleEndianFloat(const char* bytes) {
  const auto* b = reinterpret_cast<const unsigned char*>(bytes);
  const std::uint32_t bits = std::uint32_t(b[0]) | std::uint32_t(b[1]) << 8 |
                             std::uint32_t(b[2]) << 16 | std::uint32_t(b[3]) << 24;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

/// For each query with a pair, the id of its nearest pair passage.
std::map<std::string, std::string> Nearest(
    const std::vector<Text>& texts,
    const std::map<std::string, const std::vector<float>*>& vectors) {
  std::vector<const Text*> passages;
  for (const Text& text : texts) {
    if (!text.pair.empty() && text.id.rfind("d-", 0) == 0 && vectors.contains(text.id)) {
      passages.push_back(&text);
    }
  }
  std::map<std::string, std::string> out;
  for (const Text& text : texts) {
    if (text.pair.empty() || text.id.rfind("q-", 0) != 0 || !vectors.contains(text.id)) {
      continue;
    }
    double best = -2;
    for (const Text* passage : passages) {
      const double cosine = Cosine(*vectors.at(text.id), *vectors.at(passage->id));
      if (cosine > best) {
        best = cosine;
        out[text.id] = passage->id;
      }
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  qwen3_embedding_4b::testing::TestName() = "golden_hip_test";
  std::vector<std::string> modes;
  std::set<std::string> groups;
  std::string save_path;
  std::string geometry_name = "4b";
  std::string fixtures_arg;
  std::string model_arg;
  const auto usage = [] {
    std::cerr << "usage: qwen3_embedding_4b_golden_hip_test [--activations MODE[,MODE]] "
                 "[--groups GROUP[,GROUP]] [--save PATH] [--geometry 4b|8b] "
                 "[--fixtures DIR] [--model PATH]\n";
    return 2;
  };
  for (int i = 1; i < argc; i += 2) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) {
      std::cerr << "argument " << flag << " has no value\n";
      return usage();
    }
    const std::string value = argv[i + 1];
    if (flag == "--activations") {
      modes = Split(value);
    } else if (flag == "--groups") {
      const auto list = Split(value);
      groups = std::set<std::string>(list.begin(), list.end());
    } else if (flag == "--save") {
      save_path = value;
    } else if (flag == "--geometry") {
      geometry_name = value;
    } else if (flag == "--fixtures") {
      fixtures_arg = value;
    } else if (flag == "--model") {
      model_arg = value;
    } else {
      std::cerr << "unknown argument " << flag << "\n";
      return usage();
    }
  }
  const auto geometry = qwen3_embedding_4b::testing::GeometryNamed(geometry_name);
  if (!geometry) {
    std::cerr << "--geometry must be 4b or 8b, not " << geometry_name << "\n";
    return usage();
  }
  const std::size_t dim = geometry->hidden;
  std::optional<std::filesystem::path> model;
  if (!model_arg.empty()) {
    std::error_code status;
    if (!std::filesystem::is_regular_file(model_arg, status)) {
      std::cout << "FAIL golden_hip_test: --model " << model_arg << " is not a file\n";
      return 1;
    }
    model = std::filesystem::path(model_arg);
  } else {
    model = qwen3_embedding_4b::testing::ModelPath();
  }
  if (!model) {
    std::cout << "golden_hip_test: no --model and QWEN3_EMBEDDING_4B_MODEL not set; skipped\n";
    return 77;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "golden_hip_test: no HIP device; skipped\n";
    return 77;
  }
  const std::filesystem::path dir = fixtures_arg.empty()
                                        ? qwen3_embedding_4b::testing::FixtureDir()
                                        : std::filesystem::path(fixtures_arg);
  const auto texts_json = qwen3_embedding_4b::testing::ReadFile(dir / "reference_texts.json");
  const auto meta_json =
      qwen3_embedding_4b::testing::ReadFile(dir / "reference_llamacpp_b9925.json");
  const auto blob =
      qwen3_embedding_4b::testing::ReadFile(dir / "reference_llamacpp_b9925.f32");
  if (!texts_json || !meta_json || !blob) {
    std::cout << "FAIL golden_hip_test: reference fixtures missing under " << dir << "\n";
    return 1;
  }
  if (blob->size() != kTexts * dim * sizeof(float)) {
    std::cout << "FAIL golden_hip_test: vector file has " << blob->size()
              << " bytes, expected " << kTexts << " x " << dim
              << " floats (geometry " << geometry_name << ")\n";
    return 1;
  }
  const gufo::json::Value texts_root = gufo::json::parse(*texts_json);
  const gufo::json::Value meta_root = gufo::json::parse(*meta_json);
  const auto& text_items = texts_root.find("texts")->items();
  const auto& meta_items = meta_root.find("texts_meta")->items();
  if (text_items.size() != kTexts || meta_items.size() != kTexts) {
    std::cout << "FAIL golden_hip_test: expected 128 texts\n";
    return 1;
  }
  std::vector<Text> texts;
  for (std::size_t index = 0; index < kTexts; ++index) {
    Text entry;
    entry.id = text_items[index].member_str("id", "");
    entry.group = text_items[index].member_str("group", "");
    entry.pair = text_items[index].member_str("pair", "");
    if (meta_items[index].member_str("id", "") != entry.id) {
      std::cout << "FAIL golden_hip_test: fixtures disagree at " << index << "\n";
      return 1;
    }
    for (const auto& id : meta_items[index].find("ids")->items()) {
      entry.ids.push_back(static_cast<std::uint32_t>(id.as_size()));
    }
    entry.reference.resize(dim);
    for (std::size_t i = 0; i < dim; ++i) {
      entry.reference[i] = LittleEndianFloat(blob->data() + (index * dim + i) * 4);
    }
    texts.push_back(std::move(entry));
  }
  std::cout << "golden_hip_test: " << texts.size() << " reference texts (llama.cpp b9925, CPU) from "
            << dir << "\n"
            << "golden_hip_test: geometry " << qwen3_embedding_4b::testing::GeometryLabel(*geometry)
            << " (hidden " << geometry->hidden << ", FFN " << geometry->feed_forward << ", "
            << geometry->layers << " layers), model " << *model << "\n";

  std::string error;
  const auto loaded = std::chrono::steady_clock::now();
  qwen3_embedding_4b::hip::EncoderOptions options;
  options.geometry = *geometry;
  auto encoder = EncoderRuntime::Create(model->string(), &error, options);
  if (!encoder) {
    std::cout << "FAIL golden_hip_test: " << error << "\n";
    return 1;
  }
  const auto& report = encoder->load_report();
  std::cout << std::fixed << std::setprecision(2) << "loaded in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - loaded).count()
            << " s (upload " << report.upload_seconds << " s, warm-up "
            << report.warmup_seconds << " s), weights "
            << double(report.weight_bytes) / 1e9 << " GB, scratch "
            << double(report.scratch_bytes) / 1e9 << " GB (attention "
            << double(report.attention_scratch_bytes) / 1e6 << " MB)"
            << (report.managed_fallback ? ", managed fallback" : "") << "\n";
  if (modes.empty()) {
    modes.emplace_back(qwen3_embedding_4b::hip::ToString(encoder->options().activations));
  }
  std::ofstream save;
  if (!save_path.empty()) {
    save.open(save_path);
  }

  std::map<std::string, const std::vector<float>*> reference_vectors;
  for (const Text& entry : texts) {
    reference_vectors[entry.id] = &entry.reference;
  }
  const auto reference_nearest = Nearest(texts, reference_vectors);

  bool passed = true;
  for (const auto& mode_name : modes) {
    Activations mode{};
    if (!qwen3_embedding_4b::hip::ParseActivations(mode_name, &mode)) {
      std::cerr << "unknown activations " << mode_name << "\n";
      return 2;
    }
    encoder->set_activations(mode);
    std::cout << std::setprecision(6) << "== activations " << mode_name << "\n";
    // G3: each text alone, from llama.cpp's ids.
    std::vector<double> cosines;
    std::map<std::string, std::vector<double>> per_group;
    std::map<std::string, double> group_seconds;
    std::vector<std::pair<double, std::string>> ranked;
    std::map<std::string, std::vector<float>> alone;
    for (const Text& entry : texts) {
      if (!groups.empty() && !groups.contains(entry.group)) {
        continue;
      }
      std::vector<std::vector<float>> out;
      const auto start = std::chrono::steady_clock::now();
      if (!encoder->RunBatch({&entry.ids}, &out, &error)) {
        std::cout << "FAIL golden_hip_test: " << entry.id << ": " << error << "\n";
        return 1;
      }
      group_seconds[entry.group] +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      const double cosine = Cosine(out[0], entry.reference);
      cosines.push_back(cosine);
      per_group[entry.group].push_back(cosine);
      ranked.emplace_back(cosine, entry.id + "(" + std::to_string(entry.ids.size()) + ")");
      alone[entry.id] = out[0];
      if (save.is_open()) {
        save << R"({"id":")" << entry.id << R"(","mode":")" << mode_name
             << R"(","cosine":)" << std::setprecision(9) << cosine << R"(,"embedding":[)";
        for (std::size_t i = 0; i < out[0].size(); ++i) {
          save << (i ? "," : "") << out[0][i];
        }
        save << "]}\n" << std::setprecision(6);
      }
    }
    if (cosines.empty()) {
      std::cout << "FAIL golden_hip_test: no texts selected\n";
      return 1;
    }
    std::sort(ranked.begin(), ranked.end());
    const double min = *std::min_element(cosines.begin(), cosines.end());
    const double mean =
        std::accumulate(cosines.begin(), cosines.end(), 0.0) / double(cosines.size());
    const double max = *std::max_element(cosines.begin(), cosines.end());
    const auto below = [&](double bar) {
      return std::count_if(cosines.begin(), cosines.end(),
                           [bar](double c) { return c < bar; });
    };
    const bool g3 = min >= kG3Min && mean >= kG3Mean;
    std::cout << "G3 " << (g3 ? "pass" : "FAIL") << " (min >= " << kG3Min << ", mean >= "
              << kG3Mean << "): " << cosines.size() << " texts vs llama.cpp b9925 CPU  min "
              << min << "  mean " << mean << "  max " << max << "  below " << kG3Min << ": "
              << below(kG3Min) << "\n";
    std::cout << "   G3r (min >= " << kG3rMin << ", mean >= " << kG3Mean
              << "; reported, not gated): "
              << (min >= kG3rMin && mean >= kG3Mean ? "holds" : "does not hold")
              << ", below " << kG3rMin << ": " << below(kG3rMin) << "\n";
    for (const auto& [group, values] : per_group) {
      std::cout << "   " << std::left << std::setw(12) << group << std::right
                << " n=" << values.size() << "  min "
                << *std::min_element(values.begin(), values.end()) << "  mean "
                << std::accumulate(values.begin(), values.end(), 0.0) / double(values.size())
                << "  forward " << std::setprecision(1)
                << 1000.0 * group_seconds[group] / double(values.size()) << " ms/text"
                << std::setprecision(6) << "\n";
    }
    std::cout << "   worst:";
    for (std::size_t i = 0; i < ranked.size() && i < 5; ++i) {
      std::cout << " " << ranked[i].second << " " << ranked[i].first;
    }
    std::cout << "\n";
    passed = passed && g3 && (!groups.empty() || cosines.size() == texts.size());

    // Retrieval: nearest passage per query, GPU vs reference (reported).
    std::map<std::string, const std::vector<float>*> gpu_vectors;
    for (const auto& [id, vector] : alone) {
      gpu_vectors[id] = &vector;
    }
    const auto gpu_nearest = Nearest(texts, gpu_vectors);
    std::size_t same = 0, paired = 0;
    for (const auto& [query, passage] : gpu_nearest) {
      same += reference_nearest.contains(query) && reference_nearest.at(query) == passage;
    }
    for (const Text& entry : texts) {
      if (gpu_nearest.contains(entry.id) && gpu_nearest.at(entry.id) == entry.pair) {
        ++paired;
      }
    }
    std::cout << "retrieval: nearest passage equal to the reference's for " << same << "/"
              << gpu_nearest.size() << " queries; own pair nearest for " << paired << "/"
              << gpu_nearest.size() << "\n";

    // Batch consistency: the short texts in greedy packed batches.
    std::vector<std::vector<std::uint32_t>> packed;
    std::vector<const Text*> short_texts;
    for (const Text& entry : texts) {
      if (entry.group != "long" && alone.contains(entry.id)) {
        packed.push_back(entry.ids);
        short_texts.push_back(&entry);
      }
    }
    if (!packed.empty()) {
      std::vector<std::vector<float>> out;
      if (!encoder->Embed(packed, &out, &error)) {
        std::cout << "FAIL golden_hip_test: packed batches: " << error << "\n";
        return 1;
      }
      double batch_min = 1, reference_min = 1;
      for (std::size_t i = 0; i < out.size(); ++i) {
        batch_min = std::min(batch_min, Cosine(out[i], alone[short_texts[i]->id]));
        reference_min = std::min(reference_min, Cosine(out[i], short_texts[i]->reference));
      }
      const bool batch = batch_min >= kBatchMin;
      std::cout << "batch " << (batch ? "pass" : "FAIL") << ": " << out.size()
                << " short texts packed vs alone  min " << batch_min
                << "  (packed vs reference min " << reference_min << ")\n";
      passed = passed && batch;
    }
  }
  std::cout << (passed ? "golden_hip_test: passed\n" : "golden_hip_test: FAILED\n");
  return passed ? 0 : 1;
}
