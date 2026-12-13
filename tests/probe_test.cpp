// Checks the provider probe on synthetic GGUFs (full-size but sparse, so
// they cost no disk): the Qwen3-Embedding-4B layout is accepted, as a file
// or as the only .gguf of a model directory; an empty directory, a directory
// with two GGUFs, another extension, a language-model head, a missing
// pooling key, other geometry and a wrong tensor type are refused, each with
// the reason. The resolver returns the official prompts, or a model
// directory's own config_sentence_transformers.json. With
// QWEN3_EMBEDDING_4B_MODEL set, the real file is accepted too.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "src/probe.hpp"
#include "tests/support.hpp"

namespace {

using qwen3_embedding_4b::testing::Check;
using qwen3_embedding_4b::testing::GgufWriter;

constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kF16 = 1;
constexpr std::uint32_t kQ8_0 = 8;

/// A writer holding the metadata and tensor table of a Qwen3-Embedding Q8_0
/// with a placeholder vocabulary of the right size. The defaults are
/// Qwen3-Embedding-4B; the other sizes share every field but the widths (the
/// Q width, heads x 128, is 4096 for the 4B and 8B, 2048 for the 0.6B).
GgufWriter Qwen3Embedding4B(std::uint32_t hidden = 2560,
                            std::uint32_t feed_forward = 9728,
                            std::uint32_t q_width = 4096) {
  GgufWriter writer;
  writer.Set("general.architecture", std::string("qwen3"));
  writer.Set("general.alignment", std::uint32_t{32});
  writer.Set("qwen3.block_count", std::uint32_t{36});
  writer.Set("qwen3.context_length", std::uint32_t{40960});
  writer.Set("qwen3.embedding_length", hidden);
  writer.Set("qwen3.feed_forward_length", feed_forward);
  writer.Set("qwen3.attention.head_count", std::uint32_t{32});
  writer.Set("qwen3.attention.head_count_kv", std::uint32_t{8});
  writer.Set("qwen3.attention.key_length", std::uint32_t{128});
  writer.Set("qwen3.attention.value_length", std::uint32_t{128});
  writer.Set("qwen3.rope.freq_base", 1.0e6F);
  writer.Set("qwen3.attention.layer_norm_rms_epsilon", 1.0e-6F);
  writer.Set("qwen3.pooling_type", std::uint32_t{3});
  writer.Set("tokenizer.ggml.model", std::string("gpt2"));
  writer.Set("tokenizer.ggml.pre", std::string("qwen2"));
  GgufWriter::StringArray tokens;
  tokens.values.reserve(151665);
  for (std::uint32_t id = 0; id < 151665; ++id) {
    tokens.values.push_back("t" + std::to_string(id));
  }
  writer.Set("tokenizer.ggml.tokens", std::move(tokens));
  writer.Set("tokenizer.ggml.token_type",
             GgufWriter::Int32Array{std::vector<std::int32_t>(151665, 1)});
  writer.Set("tokenizer.ggml.merges", GgufWriter::StringArray{{"t 1", "t1 2"}});
  writer.Set("tokenizer.ggml.eos_token_id", std::uint32_t{151643});
  writer.Set("tokenizer.ggml.padding_token_id", std::uint32_t{151643});
  writer.Set("tokenizer.ggml.add_eos_token", true);
  writer.Set("tokenizer.ggml.add_bos_token", false);

  writer.AddTensor({"token_embd.weight", kQ8_0, {hidden, 151665}});
  for (int layer = 0; layer < 36; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    writer.AddTensor({p + "attn_norm.weight", kF32, {hidden}});
    writer.AddTensor({p + "attn_q.weight", kQ8_0, {hidden, q_width}});
    writer.AddTensor({p + "attn_k.weight", kQ8_0, {hidden, 1024}});
    writer.AddTensor({p + "attn_v.weight", kQ8_0, {hidden, 1024}});
    writer.AddTensor({p + "attn_q_norm.weight", kF32, {128}});
    writer.AddTensor({p + "attn_k_norm.weight", kF32, {128}});
    writer.AddTensor({p + "attn_output.weight", kQ8_0, {q_width, hidden}});
    writer.AddTensor({p + "ffn_norm.weight", kF32, {hidden}});
    writer.AddTensor({p + "ffn_gate.weight", kQ8_0, {hidden, feed_forward}});
    writer.AddTensor({p + "ffn_up.weight", kQ8_0, {hidden, feed_forward}});
    writer.AddTensor({p + "ffn_down.weight", kQ8_0, {feed_forward, hidden}});
  }
  writer.AddTensor({"output_norm.weight", kF32, {hidden}});
  return writer;
}

void ExpectAccepted(const std::filesystem::path& path) {
  const std::string problem = qwen3_embedding_4b::ExplainModel(path.string());
  Check(problem.empty(), path.string() + " refused: " + problem);
  Check(qwen3_embedding_4b::ProbeQwen3Embedding(path.string()),
        path.string() + " not probed");
}

void ExpectRefused(const std::filesystem::path& path, std::string_view mention) {
  const std::string problem = qwen3_embedding_4b::ExplainModel(path.string());
  Check(!problem.empty(), path.string() + " accepted, expected a refusal "
                                          "mentioning " + std::string(mention));
  Check(problem.find(mention) != std::string::npos,
        path.string() + " refused as '" + problem + "', expected a mention of " +
            std::string(mention));
  Check(!qwen3_embedding_4b::ProbeQwen3Embedding(path.string()),
        path.string() + " probed true");
  std::cout << "probe_test: refused " << path.filename() << ": " << problem
            << '\n';
}

using Prompts = std::map<std::string, std::string>;

const Prompts& OfficialPrompts() {
  static const Prompts prompts{
      {"query",
       "Instruct: Given a web search query, retrieve relevant passages that "
       "answer the query\nQuery:"},
      {"document", ""}};
  return prompts;
}

void WriteText(const std::filesystem::path& path, std::string_view text) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(text.data(), static_cast<std::streamsize>(text.size()));
  Check(file.good(), "cannot write " + path.string());
}

void ExpectPrompts(const std::filesystem::path& path, const Prompts& expected) {
  Prompts prompts{{"stale", "x"}};
  std::string error;
  Check(qwen3_embedding_4b::ResolveQwen3Embedding(path.string(), &prompts,
                                                  &error),
        path.string() + " not resolved: " + error);
  Check(prompts == expected, path.string() + " resolved other prompts");
}

/// Model directories: the GGUF beside the sentence-transformers config that
/// `gufo serve embedding` reads prompts from. Links keep the sparse file
/// sparse.
void Directories(const std::filesystem::path& dir,
                 const std::filesystem::path& good) {
  const auto empty = dir / "empty_dir";
  std::filesystem::create_directory(empty);
  ExpectRefused(empty, "no .gguf file in");

  const auto model = dir / "model_dir";
  std::filesystem::create_directory(model);
  const auto file = model / "Qwen3-Embedding-4B-Q8_0.gguf";
  std::filesystem::create_hard_link(good, file);
  ExpectAccepted(model);
  std::string error;
  Check(qwen3_embedding_4b::ResolveModelFile(model.string(), &error) == file,
        "model directory resolved to another file: " + error);
  // Without a config the official prompts; with a config holding the
  // official prompts (as in revision 5cf2132a), the same prompts read from it.
  ExpectPrompts(model, OfficialPrompts());
  WriteText(model / "config_sentence_transformers.json",
            "{\n  \"prompts\": {\n    \"query\": \"Instruct: Given a web "
            "search query, retrieve relevant passages that answer the "
            "query\\nQuery:\",\n    \"document\": \"\"\n  },\n  "
            "\"default_prompt_name\": null,\n  \"similarity_fn_name\": "
            "\"cosine\"\n}");
  ExpectPrompts(model, OfficialPrompts());
  // The directory's file wins over the built-in prompts, as in the host.
  WriteText(model / "config_sentence_transformers.json",
            R"({"prompts": {"code": "Instruct: find code\nQuery:"}})");
  ExpectPrompts(model, Prompts{{"code", "Instruct: find code\nQuery:"}});
  WriteText(model / "config_sentence_transformers.json",
            R"({"prompts": {"query": 7}})");
  Prompts prompts;
  error.clear();
  Check(!qwen3_embedding_4b::ResolveQwen3Embedding(model.string(), &prompts,
                                                   &error),
        "a non-string prompt was accepted");
  Check(error.find("must be a string") != std::string::npos,
        "non-string prompt error: " + error);

  const auto linked = dir / "linked_dir";
  std::filesystem::create_directory(linked);
  std::filesystem::create_symlink(good, linked / "model.gguf");
  ExpectAccepted(linked);

  const auto twice = dir / "two_gguf_dir";
  std::filesystem::create_directory(twice);
  std::filesystem::create_hard_link(good, twice / "a.gguf");
  std::filesystem::create_hard_link(good, twice / "b.gguf");
  ExpectRefused(twice, "holds 2 .gguf files");
}

void Synthetic(const std::filesystem::path& dir) {
  ExpectRefused(dir, "no .gguf file in");
  ExpectRefused(dir / "absent.gguf", "not a .gguf file");

  const auto good = dir / "good.gguf";
  Qwen3Embedding4B().Write(good);
  ExpectAccepted(good);
  ExpectPrompts(good, OfficialPrompts());

  // The same bytes under another extension.
  std::filesystem::create_hard_link(good, dir / "good.bin");
  ExpectRefused(dir / "good.bin", "not a .gguf file");

  Directories(dir, good);

  {
    auto writer = Qwen3Embedding4B();
    writer.AddTensor({"output.weight", kQ8_0, {2560, 151665}});
    writer.Write(dir / "lm_head.gguf");
    ExpectRefused(dir / "lm_head.gguf", "output.weight is present");
  }
  {
    auto writer = Qwen3Embedding4B();
    writer.Erase("qwen3.pooling_type");
    writer.Write(dir / "no_pooling.gguf");
    ExpectRefused(dir / "no_pooling.gguf", "qwen3.pooling_type is missing");
  }
  {
    auto writer = Qwen3Embedding4B();
    writer.Set("qwen3.pooling_type", std::uint32_t{1});
    writer.Write(dir / "mean_pooling.gguf");
    ExpectRefused(dir / "mean_pooling.gguf", "qwen3.pooling_type is 1");
  }
  {
    auto writer = Qwen3Embedding4B();
    writer.Set("general.architecture", std::string("llama"));
    writer.Write(dir / "llama.gguf");
    ExpectRefused(dir / "llama.gguf", "general.architecture");
  }
  {
    auto writer = Qwen3Embedding4B();
    writer.Set("qwen3.block_count", std::uint32_t{28});
    writer.Write(dir / "small.gguf");
    ExpectRefused(dir / "small.gguf", "qwen3.block_count is 28");
  }
  {
    // Qwen3-Embedding-8B: same tensors and types, wider hidden and FFN.
    auto writer = Qwen3Embedding4B(4096, 12288, 4096);
    writer.Write(dir / "embedding_8b.gguf");
    ExpectRefused(dir / "embedding_8b.gguf",
                  "qwen3.embedding_length is 4096, expected 2560");
  }
  {
    // Qwen3-Embedding-0.6B: hidden 1024, 28 layers in the real file; the
    // width is refused first, whatever else differs.
    auto writer = Qwen3Embedding4B(1024, 3072, 2048);
    writer.Write(dir / "embedding_06b.gguf");
    ExpectRefused(dir / "embedding_06b.gguf",
                  "qwen3.embedding_length is 1024, expected 2560");
  }
  {
    // Right config scalars, tensors of the 8B: the tensor table names it.
    auto writer = Qwen3Embedding4B(4096, 12288, 4096);
    writer.Set("qwen3.embedding_length", std::uint32_t{2560});
    writer.Set("qwen3.feed_forward_length", std::uint32_t{9728});
    writer.Write(dir / "8b_tensors.gguf");
    ExpectRefused(dir / "8b_tensors.gguf", "token_embd.weight");
  }
  {
    auto writer = Qwen3Embedding4B();
    Check(writer.SetTensorType("blk.0.attn_q.weight", kF16), "no attn_q");
    writer.Write(dir / "f16_matrix.gguf");
    ExpectRefused(dir / "f16_matrix.gguf", "blk.0.attn_q.weight (F16");
  }
  {
    auto writer = Qwen3Embedding4B();
    writer.AddTensor({"rope_freqs.weight", kF32, {64}});
    writer.Write(dir / "extra_tensor.gguf");
    ExpectRefused(dir / "extra_tensor.gguf", "399 tensors");
  }
}

}  // namespace

int main(int argc, char** argv) {
  qwen3_embedding_4b::testing::TestName() = "probe_test";
  {
    std::map<std::string, std::string> prompts;
    std::string error;
    Check(!qwen3_embedding_4b::ResolveQwen3Embedding("/nonexistent", &prompts,
                                                     &error),
          "resolve accepted a missing model");
    Check(error.find("not a .gguf file") != std::string::npos,
          "missing-model resolve error: " + error);
  }
  {
    qwen3_embedding_4b::testing::TempDir dir("probe");
    Synthetic(dir.path());
  }
  std::cout << "probe_test: synthetic GGUFs probed as expected\n";
  if (qwen3_embedding_4b::testing::WithoutModel(argc, argv)) {
    return 0;
  }

  const auto model = qwen3_embedding_4b::testing::ModelPath();
  if (!model.has_value()) {
    std::cout << "probe_test: QWEN3_EMBEDDING_4B_MODEL unset; real GGUF check "
                 "skipped\n";
    return qwen3_embedding_4b::testing::kSkip;
  }
  ExpectAccepted(*model);
  qwen3_embedding_4b::testing::TempDir links("probe_links");
  std::filesystem::create_symlink(*model, links.path() / "renamed.bin");
  ExpectRefused(links.path() / "renamed.bin", "not a .gguf file");
  std::filesystem::create_symlink(*model, links.path() / "linked.gguf");
  ExpectAccepted(links.path() / "linked.gguf");
  std::cout << "probe_test: real GGUF accepted: " << *model << '\n';
  return 0;
}
