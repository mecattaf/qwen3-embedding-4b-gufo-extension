# Qwen3-Embedding-4B

Qwen3-Embedding-4B turns text into 2560-dimensional unit vectors for search,
clustering and classification in 100+ languages and code. This extension
serves the official Q8_0 GGUF through `gufo serve embedding` and
`POST /v1/embeddings` on AMD gfx1151, Linux only.

Status: compiled and CPU-tested against Gufo v0.41.0; the GPU path has not
been run yet ([STATUS](STATUS.md), [QUALITY](QUALITY.md)). Every command in
this guide that needs the GPU is unrun.

## Files

```sh
gufo model install qwen3-embedding-4b
```

This downloads `Qwen3-Embedding-4B-Q8_0.gguf` (4,279,660,224 bytes, SHA-256
`b60ae5ce2dd6a0b77f82cadf21def1f310a3e10cde380ad0081b07a9d416949d`) from
[Qwen/Qwen3-Embedding-4B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF)
at revision `f4602530db1d980e16da9d7d3a70294cf5c190be` (Apache-2.0, not
gated). A path to the same file works too. Only that Q8_0 file is
supported: the probe accepts exactly the Qwen3-Embedding-4B geometry (36
layers, hidden 2560, 32/8 heads of 128, FFN 9728, last-token pooling, EOS
appended, no LM head) with Q8_0 matrices. Other quantizations, the f16 GGUF
and the safetensors checkpoint are refused with the reason.

## Run

```sh
gufo serve embedding --model qwen3-embedding-4b \
  --served-model-name qwen3-embedding-4b
curl -sS http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding-4b","input":["The capital of China is Beijing."]}'
```

Pass `--served-model-name`: Gufo v0.41.0's embedding server otherwise names
the model `embeddinggemma-2`. `Qwen3-Embedding-4B` is a second model ID the
provider declares.

- `input` is a string or an array of strings or text content objects. Image,
  audio and video parts are refused (`invalid_image_input`,
  `invalid_audio_input`, `invalid_video_input`).
- Each input can hold 8,192 tokens including the appended `<|endoftext|>`. A
  longer one returns 400 `context_length_exceeded` unless the request sets
  `"truncate": true`, which keeps the first 8,191 tokens and the
  `<|endoftext|>`.
- Vectors are L2-normalized, so cosine similarity and dot product rank the
  same. `dimensions` takes 128, 256, 512 or 768 (Gufo's host rule); the host
  keeps the leading components and normalizes again. The model card's other
  widths (32 to 2560) are a client-side truncation of the full vector.
- Text that spells a special token, such as `<|endoftext|>` or
  `<|im_start|>`, is read as that token, as llama.cpp's server and the Hugging
  Face tokenizer both do.

## Queries and documents

The model is trained with an instruction on queries and none on documents.
Without it retrieval quality drops (the model card says by about 1-5%).

**Option 1: in the input.** Send queries as
`Instruct: <task>\nQuery:<query>` and documents as they are. This works with
any `--model`.

**Option 2: `prompt_name`.** Gufo v0.41.0 reads prompts only from
`config_sentence_transformers.json` in the `--model` path, and a single GGUF
file has none. Give `--model` a directory that holds the GGUF and that file
instead:

```sh
mkdir -p ~/models/qwen3-embedding-4b
ln -s /path/to/Qwen3-Embedding-4B-Q8_0.gguf ~/models/qwen3-embedding-4b/
curl -L -o ~/models/qwen3-embedding-4b/config_sentence_transformers.json \
  https://huggingface.co/Qwen/Qwen3-Embedding-4B/resolve/5cf2132abc99cad020ac570b19d031efec650f2b/config_sentence_transformers.json
sha256sum ~/models/qwen3-embedding-4b/config_sentence_transformers.json
# 10667c72ddb772627bf1780cb7f86af8e2ae0032b8c243c731172064105c6961  (expected)
gufo serve embedding --model ~/models/qwen3-embedding-4b \
  --served-model-name qwen3-embedding-4b
```

The directory must hold exactly one `.gguf` file. Requests then take
`"prompt_name": "query"` (the official web-search instruction, `Instruct:
Given a web search query, retrieve relevant passages that answer the
query\nQuery:`) or `"document"` (empty), and `--default-prompt-name query`
applies the query prompt to every text input that names none. Edit the file's
`prompts` table to add your own tasks.

Gufo sends the prompt as its own text part ahead of the input; the
extension joins the parts into one string and tokenizes it once, as
sentence-transformers does with `prompt_name`. Options 1 and 2 therefore give
the same ids: on the 56 queries of the reference set, both reach the ids
llama.cpp tokenized for the joined string (cpu-tested), including the three
where the prompt's final `:` merges with the query's first letters
(`:right`).

Changing the prompt changes every vector: rebuild the index.

## Options

| Option | Values | Effect |
| --- | --- | --- |
| `--qwen3-embedding-4b-activations` | `exact` (default), `llamacpp-q8` | Rounding of the matmul inputs. `llamacpp-q8` rounds activations to Q8_0 the way llama.cpp does; it is a diagnostic for comparing with llama.cpp, not a speed option. |

## Memory and speed

The weights take 4.27 GB of GPU-visible memory and the scratch for one
8,192-token batch 2.30 GB; with the server loaded, GTT use is 7.14 GB
(measured on gfx1151 with Gufo v0.41.0). One request at a time: a 27-token
text takes 70 ms, an 8,192-token text 7.06 s, and 64 short texts in one
request 1.70 s, about 0.5 to 0.6 times the Qwen3-Embedding-8B's time
(measured while another CPU job ran on the host; [QUALITY](QUALITY.md#h3-serve)).
