// Gate G1: the tokenizer, loaded from the Q8_0 GGUF, must give exactly the
// ids of the reference tokenizer for every NFC case of
// tests/fixtures/tokenizer_golden.json: the Hugging Face `tokenizers`
// library running tokenizer.json of Qwen/Qwen3-Embedding-8B at 1d8ad4ca (the same file as the 4B's)
// (what sentence-transformers uses), on hand-written and random cases with
// special tokens parsed, no BOS and the EOS appended (see
// tools/tokenizer_golden.py). Any mismatch fails; the first 20 are printed.
//
// The reference normalizes text to NFC first; this tokenizer, like
// llama.cpp's, does not. For the non-NFC cases the test requires the
// reference ids from the NFC form of the text and reports, without failing,
// whether the raw text differs.
//
// Texts with `</s>` (group eog_text) are reported, not gated: llama.cpp, and
// this port, read that entry as a control token by its text.
//
// It also checks the prompt route (the prompt and the input as two text
// parts, as Gufo sends `prompt_name`, must give the reference's ids for the
// joined string, which is what sentence-transformers encodes) and truncation
// to 8192 ids.
//
// Needs QWEN3_EMBEDDING_4B_MODEL; exits 77 (skipped) without it or without the
// fixture.

#include <algorithm>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/inputs.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/support.hpp"

namespace {

using qwen3_embedding_4b::Tokenizer;
using qwen3_embedding_4b::testing::Check;

std::string Join(const std::vector<std::uint32_t>& ids, std::size_t limit = 40) {
  std::ostringstream out;
  out << '[';
  for (std::size_t i = 0; i < ids.size() && i < limit; ++i) {
    out << (i ? "," : "") << ids[i];
  }
  if (ids.size() > limit) {
    out << ",... (" << ids.size() << " ids)";
  }
  out << ']';
  return out.str();
}

std::string FromHex(const std::string& hex) {
  Check(hex.size() % 2 == 0, "odd hex string in fixture");
  std::string bytes;
  for (std::size_t i = 0; i < hex.size(); i += 2) {
    bytes.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
  }
  return bytes;
}

void Sanity(const Tokenizer& tokenizer) {
  const struct {
    std::string text;
    std::vector<std::uint32_t> ids;
  } cases[] = {
      {"hello world", {14990, 1879, 151643}},
      {"don't 1234 ABC-def_ghi",
       {15007, 944, 220, 16, 17, 18, 19, 19360, 28799, 62, 75076, 151643}},
      {"literal <|endoftext|> and <|im_end|> inside text",
       {35785, 220, 151643, 323, 220, 151645, 4766, 1467, 151643}},
      {"", {151643}},
  };
  for (const auto& entry : cases) {
    const auto ids = tokenizer.Encode(entry.text);
    Check(ids == entry.ids, "'" + entry.text + "' gives " + Join(ids) +
                                ", expected " + Join(entry.ids));
  }
  Check(tokenizer.eos_id() == 151643, "eos id");
  Check(tokenizer.vocab_size() == 151665, "vocab size");
  std::cout << "tokenizer_test: sanity cases ok; " << tokenizer.special_tokens().size()
            << " special tokens, max token " << tokenizer.max_token_bytes()
            << " bytes\n";
}

struct Case {
  std::string id;
  std::string group;
  std::string category;
  std::string text;
  /// False when the text is not NFC; `text_nfc` is then its NFC form.
  bool nfc{true};
  std::string text_nfc;
  std::vector<std::uint32_t> ids;
  std::vector<std::string> pieces;
};

std::vector<std::uint32_t> Ids(const gufo::json::Value& array) {
  std::vector<std::uint32_t> ids;
  for (const auto& id : array.items()) {
    ids.push_back(static_cast<std::uint32_t>(id.as_size()));
  }
  return ids;
}

std::vector<Case> ReadCases(const gufo::json::Value& root) {
  const auto* cases = root.find("cases");
  Check(cases != nullptr && cases->is_array(), "fixture has no cases array");
  std::vector<Case> out;
  for (const auto& item : cases->items()) {
    Case entry;
    entry.id = item.member_str("id", "");
    entry.group = item.member_str("group", "");
    entry.category = item.member_str("category", "");
    if (const auto* hex = item.find("bytes_hex"); hex != nullptr) {
      entry.text = FromHex(hex->str());
    } else {
      const auto* text = item.find("text");
      Check(text != nullptr && text->is_string(), entry.id + " has no text");
      entry.text = text->str();
    }
    if (const auto* nfc = item.find("nfc"); nfc != nullptr && nfc->is_bool()) {
      entry.nfc = nfc->as_bool();
      entry.text_nfc = item.member_str("text_nfc", "");
      Check(entry.nfc || !entry.text_nfc.empty(),
            entry.id + " is not NFC and has no text_nfc");
    }
    const auto* ids = item.find("ids");
    Check(ids != nullptr && ids->is_array(), entry.id + " has no ids");
    entry.ids = Ids(*ids);
    if (const auto* pieces = item.find("pieces"); pieces != nullptr) {
      for (const auto& piece : pieces->items()) {
        if (piece.is_string()) {
          entry.pieces.push_back(piece.str());
        } else {
          std::string bytes;
          for (const auto& byte : piece.items()) {
            bytes.push_back(static_cast<char>(byte.as_size()));
          }
          entry.pieces.push_back(std::move(bytes));
        }
      }
    } else if (const auto* hexes = item.find("pieces_hex"); hexes != nullptr) {
      for (const auto& piece : hexes->items()) {
        entry.pieces.push_back(FromHex(piece.str()));
      }
    }
    out.push_back(std::move(entry));
  }
  return out;
}

int Golden(const Tokenizer& tokenizer, const std::filesystem::path& path) {
  const auto text = qwen3_embedding_4b::testing::ReadFile(path);
  if (!text.has_value()) {
    std::cout << "tokenizer_test: fixture " << path << " missing; G1 pending\n";
    return qwen3_embedding_4b::testing::kSkip;
  }
  const gufo::json::Value root = gufo::json::parse(*text);
  Check(root.member_size("eos_id", 0) == 151643, "fixture eos_id");

  // The special-token set must be the one llama.cpp builds.
  if (const auto* special = root.find("special_tokens"); special != nullptr) {
    std::set<std::uint32_t> expected;
    for (const auto& id : special->find("ids")->items()) {
      expected.insert(static_cast<std::uint32_t>(id.as_size()));
    }
    const std::set<std::uint32_t> actual(tokenizer.special_tokens().begin(),
                                         tokenizer.special_tokens().end());
    for (const std::uint32_t id : actual) {
      if (!expected.contains(id)) {
        std::cout << "tokenizer_test: special here, not in the reference: " << id
                  << " '" << tokenizer.token_text(id) << "'\n";
      }
    }
    for (const std::uint32_t id : expected) {
      if (!actual.contains(id)) {
        std::cout << "tokenizer_test: special in the reference, not here: " << id
                  << '\n';
      }
    }
    // llama.cpp also promotes vocabulary entries to CONTROL by their text
    // (its end-of-generation rule); for this vocabulary that adds `</s>`
    // only. The reference parses just its 22 added tokens.
    std::set<std::uint32_t> allowed = expected;
    for (const std::uint32_t id : actual) {
      if (tokenizer.token_text(id) == "</s>") {
        allowed.insert(id);
      }
    }
    Check(actual == allowed, "special tokens differ from the fixture's (" +
                                 std::to_string(actual.size()) + " vs " +
                                 std::to_string(expected.size()) +
                                 " plus </s>)");
  }

  const std::vector<Case> cases = ReadCases(root);
  std::map<std::string, std::pair<std::size_t, std::size_t>> by_group;
  std::size_t mismatches = 0;
  std::size_t piece_mismatches = 0;
  std::size_t total_ids = 0;
  std::size_t raw_non_nfc_differ = 0;
  std::size_t eog_text_cases = 0;
  std::size_t eog_text_differ = 0;
  for (const Case& entry : cases) {
    if (entry.group == "eog_text") {
      // Known llama.cpp rule (see the special-token check): report only.
      eog_text_differ += tokenizer.Encode(entry.text) != entry.ids ? 1 : 0;
      ++eog_text_cases;
      continue;
    }
    auto& [passed, seen] = by_group[entry.group];
    ++seen;
    std::vector<std::uint32_t> ids;
    std::string failure;
    try {
      // The reference normalizes to NFC; this tokenizer does not, so a
      // non-NFC case is compared through its NFC form.
      ids = tokenizer.Encode(entry.nfc ? entry.text : entry.text_nfc);
      if (!entry.nfc && tokenizer.Encode(entry.text) != entry.ids) {
        ++raw_non_nfc_differ;
      }
    } catch (const std::exception& error) {
      failure = error.what();
    }
    total_ids += entry.ids.size();
    if (!failure.empty() || ids != entry.ids) {
      if (++mismatches <= 20) {
        std::size_t at = 0;
        while (at < ids.size() && at < entry.ids.size() && ids[at] == entry.ids[at]) {
          ++at;
        }
        std::cout << "MISMATCH " << entry.id << " (" << entry.category << "): "
                  << (failure.empty() ? "" : "threw '" + failure + "' ")
                  << "first difference at " << at << "\n  got      "
                  << Join(ids) << "\n  expected " << Join(entry.ids) << '\n';
      }
      continue;
    }
    ++passed;
    if (!entry.pieces.empty()) {
      bool same = entry.pieces.size() == ids.size();
      for (std::size_t i = 0; same && i < ids.size(); ++i) {
        same = tokenizer.Piece(ids[i]) == entry.pieces[i];
      }
      if (!same && ++piece_mismatches <= 5) {
        std::cout << "PIECE MISMATCH " << entry.id << '\n';
      }
    }
  }

  // The prompt route: Gufo sends the `prompt_name` prefix and the input as
  // two text parts. PrepareInputs joins them, so both the parts and the
  // joined string must reproduce the reference's ids for the joined string.
  // (The fixture also records the ids of the parts encoded on their own,
  // `ids_pieces`; on its nine probes they happen to equal the joined ids.)
  std::size_t prompt_checks = 0;
  if (const auto* prompts = root.find("prompt_pieces");
      prompts != nullptr && prompts->is_array()) {
    const std::map<std::string, std::string> table = {
        {"query",
         "Instruct: Given a web search query, retrieve relevant passages that "
         "answer the query\nQuery:"},
        {"document", ""}};
    for (const auto& item : prompts->items()) {
      const std::string name = item.member_str("prompt_name", "");
      const std::string input = item.member_str("input", "");
      const auto found = table.find(name);
      Check(found != table.end(), "unknown prompt_name " + name);
      using gufo::ext::EmbeddingInput;
      using gufo::ext::EmbeddingPart;
      const std::vector<EmbeddingInput> inputs = {EmbeddingInput{
          {{EmbeddingPart::Type::kText, found->second},
           {EmbeddingPart::Type::kText, input}}}};
      qwen3_embedding_4b::PreparedInputs prepared;
      std::size_t failed = 0;
      std::string error;
      Check(qwen3_embedding_4b::PrepareInputs(tokenizer, inputs, false,
                                              &prepared, &failed, &error) ==
                qwen3_embedding_4b::PrepareStatus::kOk,
            "prompt input refused: " + error);
      const auto joined = Ids(*item.find("ids_joined"));
      Check(prepared.sequences[0] == joined,
            name + " + '" + input + "' as parts gives " +
                Join(prepared.sequences[0]) + ", expected " + Join(joined));
      Check(tokenizer.Encode(found->second + input) == joined,
            name + " + '" + input + "' joined differs from the reference");
      ++prompt_checks;
    }
  }

  // Truncation keeps the first 8191 ids and the EOS, as the reference's
  // truncation to 8192 does.
  if (const auto* truncation = root.find("truncation");
      truncation != nullptr && truncation->is_object()) {
    std::string text;
    const std::string repeat = truncation->member_str("text_repeat", "");
    for (std::size_t i = 0; i < truncation->member_size("repeat", 0); ++i) {
      text += repeat;
    }
    const auto full = tokenizer.Encode(text);
    Check(full.size() == truncation->member_size("full_ids", 0),
          "long text gives " + std::to_string(full.size()) + " ids");
    using gufo::ext::EmbeddingInput;
    using gufo::ext::EmbeddingPart;
    const std::vector<EmbeddingInput> inputs = {
        EmbeddingInput{{{EmbeddingPart::Type::kText, text}}}};
    qwen3_embedding_4b::PreparedInputs prepared;
    std::size_t failed = 0;
    Check(qwen3_embedding_4b::PrepareInputs(tokenizer, inputs, false,
                                            &prepared, &failed, nullptr) ==
              qwen3_embedding_4b::PrepareStatus::kInputTooLong,
          "a long input was accepted without truncation");
    Check(qwen3_embedding_4b::PrepareInputs(tokenizer, inputs, true, &prepared,
                                            &failed, nullptr) ==
              qwen3_embedding_4b::PrepareStatus::kOk,
          "truncation failed");
    const auto& cut = prepared.sequences[0];
    Check(cut.size() == truncation->member_size("truncated_ids", 0),
          "truncated to " + std::to_string(cut.size()) + " ids");
    Check(std::equal(cut.begin(), cut.end() - 1, full.begin()) &&
              cut.back() == tokenizer.eos_id(),
          "truncation does not keep the prefix and the EOS");
    const auto tail = Ids(*truncation->find("truncated_tail"));
    Check(std::equal(tail.begin(), tail.end(), cut.end() - tail.size()),
          "truncated tail differs from the reference");
    std::cout << "tokenizer_test: truncation " << full.size() << " -> "
              << cut.size() << " ids as the reference\n";
  }

  // Cases llama.cpp itself cannot tokenize must throw here too.
  std::size_t oracle_failures = 0;
  if (const auto* checks = root.find("checks"); checks != nullptr) {
    if (const auto* failures = checks->find("oracle_failures");
        failures != nullptr && failures->is_array()) {
      for (const auto& failure : failures->items()) {
        const std::string bytes = FromHex(failure.member_str("bytes_hex", ""));
        bool threw = false;
        try {
          (void)tokenizer.Encode(bytes);
        } catch (const std::invalid_argument&) {
          threw = true;
        }
        Check(threw, "oracle failure " + failure.member_str("name", "") +
                         " was tokenized");
        ++oracle_failures;
      }
    }
  }

  // Encode is const and stateless: threads sharing it agree with the
  // serial results.
  {
    std::vector<std::vector<std::uint32_t>> serial(cases.size());
    for (std::size_t i = 0; i < cases.size(); ++i) {
      try {
        serial[i] = tokenizer.Encode(cases[i].text);
      } catch (const std::exception&) {
      }
    }
    std::vector<std::thread> threads;
    std::vector<std::size_t> disagreements(4, 0);
    for (std::size_t t = 0; t < disagreements.size(); ++t) {
      threads.emplace_back([&, t] {
        for (std::size_t round = 0; round < 2; ++round) {
          for (std::size_t i = t; i < cases.size(); i += 2) {
            std::vector<std::uint32_t> ids;
            try {
              ids = tokenizer.Encode(cases[i].text);
            } catch (const std::exception&) {
            }
            disagreements[t] += ids != serial[i] ? 1 : 0;
          }
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    for (const auto count : disagreements) {
      Check(count == 0, "concurrent encoding disagrees with serial encoding");
    }
  }

  std::cout << "tokenizer_test: G1 " << cases.size() - eog_text_cases
            << " gated cases, " << total_ids
            << " expected ids, " << mismatches << " mismatches;";
  for (const auto& [group, counts] : by_group) {
    std::cout << ' ' << group << ' ' << counts.first << '/' << counts.second;
  }
  std::cout << "; piece mismatches " << piece_mismatches
            << "; oracle failures reproduced " << oracle_failures
            << "; prompt routes " << prompt_checks
            << "; non-NFC raw texts differing from the reference "
            << raw_non_nfc_differ << "; texts with </s> differing "
            << eog_text_differ << '/' << eog_text_cases << '\n';
  if (mismatches != 0) {
    std::cout << "FAIL tokenizer_test: G1 has " << mismatches << " mismatches\n";
    return 1;
  }
  Check(piece_mismatches == 0, "pieces differ from llama.cpp's");
  return 0;
}

}  // namespace

int main() {
  qwen3_embedding_4b::testing::TestName() = "tokenizer_test";
  const auto model = qwen3_embedding_4b::testing::ModelPath();
  if (!model.has_value()) {
    std::cout << "tokenizer_test: QWEN3_EMBEDDING_4B_MODEL unset; skipped\n";
    return qwen3_embedding_4b::testing::kSkip;
  }
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(*model, &error);
  Check(reader != nullptr, "cannot open " + model->string() + ": " + error);
  const auto tokenizer = Tokenizer::Load(*reader, &error);
  Check(tokenizer.has_value(), "tokenizer load failed: " + error);
  Sanity(*tokenizer);
  return Golden(*tokenizer,
                qwen3_embedding_4b::testing::FixtureDir() / "tokenizer_golden.json");
}
