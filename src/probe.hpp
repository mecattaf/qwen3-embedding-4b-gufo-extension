#ifndef QWEN3_EMBEDDING_4B_PROBE_HPP_
#define QWEN3_EMBEDDING_4B_PROBE_HPP_

#include <filesystem>
#include <map>
#include <string>
#include <string_view>

#include "config.hpp"

namespace qwen3_embedding_4b {

/// The sentence-transformers prompts of Qwen/Qwen3-Embedding-4B, verbatim
/// from its config_sentence_transformers.json (revision
/// 5cf2132abc99cad020ac570b19d031efec650f2b): queries take the instruction,
/// documents take nothing. The GGUF does not carry them.
inline constexpr std::string_view kQueryPrompt =
    "Instruct: Given a web search query, retrieve relevant passages that "
    "answer the query\nQuery:";
inline constexpr std::string_view kDocumentPrompt = "";

/// The `.gguf` file to serve for `model_root`: the path itself when it is a
/// `.gguf` file, else the only `.gguf` file directly inside the directory
/// `model_root` (a model directory, which may also hold the
/// config_sentence_transformers.json `gufo serve embedding` reads prompts
/// from). Empty, with the reason in `*error`, otherwise.
[[nodiscard]] std::filesystem::path ResolveModelFile(
    std::string_view model_root, std::string* error);

/// Empty when `model_root` is a `.gguf` file, or a directory holding exactly
/// one, that this extension runs, else why not, in words. GPU-free; reads
/// only the GGUF header. The one-argument form checks the shipped geometry,
/// kQwen3Embedding4B; the other checks `geometry` (tests).
[[nodiscard]] std::string ExplainModel(std::string_view model_root);
[[nodiscard]] std::string ExplainModel(std::string_view model_root,
                                       const Geometry& geometry);

/// The provider probe: ExplainModel(model_root).empty(), so it accepts
/// Qwen3-Embedding-4B only. Never throws.
[[nodiscard]] bool ProbeQwen3Embedding(std::string_view model_root) noexcept;

/// The embeddings resolver. Fails with ExplainModel's reason for a model this
/// extension does not run. Prompts: a model directory's own
/// config_sentence_transformers.json when it has one (the file
/// `gufo serve embedding` reads), else the official prompts above
/// (`query`, `document`).
///
/// Unused by Gufo v0.41.0: its `gufo serve embedding` reads the model
/// directory's config_sentence_transformers.json itself
/// (LoadSentenceTransformerPrompts) and never calls an embedding provider's
/// resolve, so the built-in prompts above reach no request there; a bare
/// GGUF is served without prompts. Kept for the extension API's resolver slot
/// and for hosts that call it.
bool ResolveQwen3Embedding(std::string_view model_root,
                           std::map<std::string, std::string>* prompts,
                           std::string* error);

}  // namespace qwen3_embedding_4b

#endif  // QWEN3_EMBEDDING_4B_PROBE_HPP_
