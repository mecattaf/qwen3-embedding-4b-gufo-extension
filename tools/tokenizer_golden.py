#!/usr/bin/env python3
"""Write tests/fixtures/tokenizer_golden.json from the Hugging Face tokenizer.

The reference is the `tokenizers` library running the original model's
tokenizer.json (Qwen/Qwen3-Embedding-4B at the pinned revision below), which
is what sentence-transformers and transformers use. For every case it records
the ids `Tokenizer.encode(text)` gives (special tokens parsed, the
post-processor's <|endoftext|> appended), plus:

- `prompt` cases: the ids of the prompt and the input encoded separately and
  joined (what Gufo sends for `prompt_name`, one text part each) next to the
  ids of the joined string, so the fixture shows where the two differ;
- `nfc`: whether the text is already NFC. The reference normalizes to NFC
  first; llama.cpp, and so this extension's tokenizer port, does not;
- `eog_text` cases: texts with `</s>`, which llama.cpp promotes to a control
  token by its text and the reference does not;
- a truncation check: a long input truncated to 8192 ids keeps 8191 and the
  EOS.

    python3 tools/tokenizer_golden.py \
        --tokenizer /path/to/Qwen3-Embedding-4B/tokenizer.json \
        --output tests/fixtures/tokenizer_golden.json

Requires: tokenizers. Reads only tokenizer.json; checks its SHA-256.
"""
import argparse
import hashlib
import json
import random
import sys
import unicodedata

import tokenizers

REPO = "Qwen/Qwen3-Embedding-4B"
REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
TOKENIZER_SHA256 = "83cdf8c3a34f68862319cb1810ee7b1e2c0a44e0864ae930194ddb76bb7feb8d"
EOS = 151643
MAX_TOKENS = 8192
QUERY_PROMPT = ("Instruct: Given a web search query, retrieve relevant passages "
                "that answer the query\nQuery:")
SEED = 20261210

HANDWRITTEN = [
    ("ascii", "hello world"),
    ("ascii", "don't 1234 ABC-def_ghi"),
    ("ascii", "The quick brown fox jumps over the lazy dog."),
    ("ascii", "I'm sure they'll say we've done what you'd expect, isn't it?"),
    ("ascii", "IT'S LOUD: 'S 'T 'RE 'VE 'M 'LL 'D"),
    ("numbers", "3.14159 2,718 1e-6 0x1F 1234567890 -42 +7"),
    ("numbers", "Version 0.41.0 shipped on 2026-12-08 at 16:39Z."),
    ("whitespace", "two  spaces, three   spaces,\ttab\t\tand  trailing  "),
    ("whitespace", "line one\nline two\r\nline three\n\n\nend"),
    ("whitespace", "   leading spaces"),
    ("whitespace", "\n\nleading newlines"),
    ("whitespace", " "),
    ("whitespace", "\t"),
    ("whitespace", "\n"),
    ("code", "def f(x):\n    return x**2 + 1  # square plus one\n"),
    ("code", "for (int i = 0; i < n; ++i) { sum += a[i] * b[i]; }"),
    ("code", '{"model": "qwen3-embedding-4b", "input": ["a", "b"], "dimensions": 512}'),
    ("code", "https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/x.gguf?download=true"),
    ("markdown", "# Title\n\n- item **bold** _italic_ `code`\n> quote\n\n| a | b |\n|---|---|"),
    ("punctuation", "!!! ??? ... --- ___ *** ### @@@ $$$ %%% ^^^ &&& ((( ))) [[[ ]]] {{{ }}}"),
    ("punctuation", "Query:Explain gravity"),
    ("punctuation", "Query: Explain gravity"),
    ("latin", "Ça va? Déjà vu à Zürich, São Paulo, Kraków, Ærøskøbing, İstanbul."),
    ("latin", "naïve café résumé coöperate jalapeño piñata façade"),
    ("greek", "Η γρήγορη καφέ αλεπού πηδάει πάνω από τον τεμπέλη σκύλο."),
    ("cyrillic", "Съешь же ещё этих мягких французских булок, да выпей чаю."),
    ("cjk", "什么是中国的首都？中国的首都是北京。"),
    ("cjk", "日本語のテキスト、カタカナとひらがなと漢字。"),
    ("cjk", "한국어 문장입니다. 서울은 대한민국의 수도입니다."),
    ("arabic", "العاصمة الفرنسية هي باريس."),
    ("hebrew", "שלום עולם, זהו משפט בעברית."),
    ("devanagari", "नमस्ते दुनिया, यह हिंदी में एक वाक्य है।"),
    ("thai", "สวัสดีชาวโลก นี่คือประโยคภาษาไทย"),
    ("emoji", "I love 🍕 and 🍣! 👍🏽 👨‍👩‍👧‍👦 🏳️‍🌈 ❤️"),
    ("symbols", "∑ x² ≤ ∞ — ≠ ≈ ± × ÷ √ ∂ ∫ ∀ ∃ ∈ ∉ ⊂ ∪ ∩ → ⇒ ↔"),
    ("symbols", "€100 £50 ¥1000 ₹500 © ® ™ § ¶ † ‡ • … ‰ ′ ″"),
    ("mixed", "Le modèle Qwen3-Embedding-4B 支持 100+ 语言, including العربية and 日本語."),
    ("special", "literal <|endoftext|> and <|im_end|> inside text"),
    ("special", "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"),
    ("special", "<think>reasoning</think> <tool_call>{\"a\":1}</tool_call>"),
    ("special", "<|endoftext|><|endoftext|>"),
    ("special", "partial <|endoftext and |im_end|> are text"),
    ("special", "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>c<|file_sep|><|repo_name|>"),
    ("special", "<|vision_start|><|image_pad|><|vision_end|><|box_start|><|quad_end|>"),
    ("card", "What is the capital of China?"),
    ("card", "Explain gravity"),
    ("card", "The capital of China is Beijing."),
    ("card", "Gravity is a force that attracts two bodies towards each other. It gives "
             "weight to physical objects and is responsible for the movement of planets "
             "around the sun."),
    ("card", QUERY_PROMPT + "What is the capital of China?"),
    ("card", QUERY_PROMPT + "Explain gravity"),
    ("card", QUERY_PROMPT),
    ("long_word", "Pneumonoultramicroscopicsilicovolcanoconiosis " * 3),
    ("long_word", "a" * 300),
    ("long_word", "ab" * 200),
    ("long_word", "0123456789" * 20),
    ("control", "bell\x07 escape\x1b[0m nul-free \x7f del"),
    ("empty", ""),
]

# Texts that are not NFC. The reference normalizes them first; llama.cpp
# tokenizes the bytes as given.
NON_NFC = [
    ("decomposed", "café résumé naïve"),
    ("decomposed", "Ångström"),
    ("decomposed", "각 한글"),  # Hangul jamo
    ("compat", "Å Ω ̈́"),  # singletons NFC maps elsewhere
    ("decomposed", "Zürich and S̃ao Paulo"),
]

# Texts with `</s>`: llama.cpp (and this extension's port of it) treats that
# vocabulary entry as an end-of-generation control token found by its text;
# the reference tokenizer parses only its 22 added tokens.
EOG_TEXT = [
    ("eog_text", "</s>"),
    ("eog_text", "<s>old price</s> new price"),
    ("eog_text", "end of sentence.</s>"),
]

ALPHABET = (
    [chr(c) for c in range(0x20, 0x7f)] * 4
    + list(" \n\t") * 8
    + list("àéîõüçñßøåæœÀÉÎÕÜÇÑ")
    + list("αβγδεζηθλμπσφωАБВГДЖЗИЙКЛ")
    + list("的一是不了人我在有他这中大来上个国到说们为子和你地出道也时年")
    + list("あいうえおかきくけこアイウエオカキクケコ")
    + list("가나다라마바사아자차카타파하")
    + list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
    + ["😀", "🍕", "👍", "🏽", "‍", "❤", "️", "🚀", "🎉"]
    + ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
)


def random_cases(count):
    rng = random.Random(SEED)
    cases = []
    for _ in range(count):
        length = rng.randint(1, 160)
        text = "".join(rng.choice(ALPHABET) for _ in range(length))
        cases.append(unicodedata.normalize("NFC", text))
    return cases


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", required=True, help="tokenizer.json of the pinned revision")
    parser.add_argument("--output", required=True)
    parser.add_argument("--random", type=int, default=200)
    args = parser.parse_args()

    actual = sha256(args.tokenizer)
    if actual != TOKENIZER_SHA256:
        sys.exit(f"{args.tokenizer}: sha256 {actual}, expected {TOKENIZER_SHA256} ({REPO}@{REVISION})")
    tok = tokenizers.Tokenizer.from_file(args.tokenizer)

    def ids(text):
        return tok.encode(text).ids

    def bare(text):
        return tok.encode(text, add_special_tokens=False).ids if text else []

    cases = []

    def add(group, category, text):
        entry = {
            "id": f"{group}-{len([c for c in cases if c['group'] == group]):03d}",
            "group": group,
            "category": category,
            "nfc": unicodedata.is_normalized("NFC", text),
            "text": text,
            "ids": ids(text),
        }
        if not entry["nfc"]:
            entry["text_nfc"] = unicodedata.normalize("NFC", text)
        assert entry["ids"][-1] == EOS, entry
        cases.append(entry)

    for category, text in HANDWRITTEN:
        add("handwritten", category, text)
    for text in random_cases(args.random):
        add("random", "random", text)
    for category, text in NON_NFC:
        add("non_nfc", category, text)
    for category, text in EOG_TEXT:
        add("eog_text", category, text)

    prompts = []
    for query in ["What is the capital of China?", "Explain gravity",
                  "how do embeddings work", "Qwen3 是什么?", " leading space",
                  "123 numbers first", "<|endoftext|> special first"]:
        pieces = bare(QUERY_PROMPT) + bare(query) + [EOS]
        joined = ids(QUERY_PROMPT + query)
        prompts.append({"prompt_name": "query", "input": query,
                        "ids_pieces": pieces, "ids_joined": joined,
                        "same": pieces == joined})
    for document in ["The capital of China is Beijing.", "Gravity is a force."]:
        pieces = bare("") + bare(document) + [EOS]
        prompts.append({"prompt_name": "document", "input": document,
                        "ids_pieces": pieces, "ids_joined": ids(document),
                        "same": pieces == ids(document)})

    long_text = "The quick brown fox jumps over the lazy dog. " * 1000
    full = ids(long_text)
    tok.enable_truncation(max_length=MAX_TOKENS)
    cut = tok.encode(long_text).ids
    tok.no_truncation()
    truncation = {
        "text_repeat": "The quick brown fox jumps over the lazy dog. ",
        "repeat": 1000,
        "full_ids": len(full),
        "truncated_ids": len(cut),
        "truncated_tail": cut[-3:],
        "keeps_prefix": cut[:-1] == full[:MAX_TOKENS - 1],
        "eos_last": cut[-1] == EOS,
    }

    special = sorted(int(k) for k in tok.get_added_tokens_decoder())
    fixture = {
        "schema": "qwen3_embedding_4b.tokenizer-golden.v2",
        "reference": {
            "library": f"tokenizers {tokenizers.__version__}",
            "python": sys.version.split()[0],
            "repo": REPO,
            "revision": REVISION,
            "file": "tokenizer.json",
            "sha256": TOKENIZER_SHA256,
            "call": "Tokenizer.encode(text).ids (add_special_tokens=True: <|endoftext|> appended)",
            "normalizer": "NFC",
        },
        "generator": "tools/tokenizer_golden.py",
        "seed": SEED,
        "eos_id": EOS,
        "special_tokens": {"ids": special},
        "cases": cases,
        "prompt_pieces": prompts,
        "truncation": truncation,
    }
    # One case per line keeps the file small and its diffs readable.
    def dumps(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    lines = ["{"]
    keys = list(fixture)
    for index, key in enumerate(keys):
        comma = "," if index + 1 < len(keys) else ""
        value = fixture[key]
        if key in ("cases", "prompt_pieces"):
            lines.append(f"{dumps(key)}:[")
            lines += [dumps(item) + ("," if i + 1 < len(value) else "")
                      for i, item in enumerate(value)]
            lines.append("]" + comma)
        else:
            lines.append(f"{dumps(key)}:{dumps(value)}{comma}")
    lines.append("}")
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    json.loads(open(args.output, encoding="utf-8").read())
    differ = [p for p in prompts if not p["same"]]
    print(f"{args.output}: {len(cases)} cases, {sum(len(c['ids']) for c in cases)} ids, "
          f"{len(special)} special tokens; prompt pieces differ from the joined "
          f"string on {len(differ)}/{len(prompts)}; truncation {truncation}")


if __name__ == "__main__":
    main()
