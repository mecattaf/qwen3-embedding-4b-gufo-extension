# Qwen3-Embedding-4B benchmarks

AMD Strix Halo (Radeon 8060S, gfx1151, 128 GB unified memory), the official
Q8_0 GGUF on local NVMe, Gufo v0.46.0 (`bfb658d4fc406042e2bac270613df935a41678f9`)
built with Nix and `qwen3_embedding_4b` 0.1.3 loaded as a module, built from this repository at
`cd091c96c7505eaec560d1ffdf7402ff561a1646`. Measured on 31 December 2026 with Gufo's
`tools/bench/model-bench.py` (`--bench-dir docs --extension qwen3_embedding_4b=0.1.3@cd091c96`); the
configuration is [artifacts/bench.json](artifacts/bench.json) and the results
are [benchmarks.json](benchmarks.json). The GPU was held by this job alone for
each table, no download was running during the runs, and the model files were
read from the page cache after the first launch of each server, except in the
loading table.

## Text requests

Over HTTP on loopback with `gufo serve embedding` and `POST /v1/embeddings`.
Each input is a run of distinct `word<N>` words, the same every request.
Token counts are the server's `usage.prompt_tokens`, with the appended `<|endoftext|>`
included. Each row is one warm-up and 20 timed bursts of C concurrent requests;
latency is the median and p95 over every request, throughput is C requests'
tokens over the burst's wall time, median over the bursts.

<!-- bench:requests -->
| Concurrent requests | Inputs per request | Words per input | Tokens per request | Median request (ms) | p95 request (ms) | Input throughput (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 16 | 39 | 35.84 | 36.28 | 1,077 |
| 1 | 1 | 128 | 403 | 192.10 | 199.18 | 2,091 |
| 1 | 1 | 512 | 1,939 | 992.11 | 995.15 | 1,952 |
| 1 | 8 | 128 | 3,487 | 1,834.02 | 1,841.28 | 1,900 |
| 1 | 32 | 128 | 15,638 | 8,275.06 | 8,287.40 | 1,889 |
| 4 | 1 | 128 | 403 | 788.39 | 792.17 | 2,037 |
| 4 | 8 | 128 | 3,487 | 5,559.33 | 7,400.91 | 1,886 |
| 16 | 1 | 128 | 403 | 3,460.36 | 3,475.12 | 1,860 |
| 16 | 8 | 128 | 3,487 | 16,709.16 | 29,684.33 | 1,878 |
<!-- /bench -->

Concurrent requests share one device and take turns, so concurrency adds
queueing time and no throughput.

## Loading and memory

Loading is the time from process start to HTTP 200 on `/ready`, with the
model file's pages dropped from the page cache (`sync; echo 3 >
/proc/sys/vm/drop_caches`) before the launch; one launch, not a median.
Memory is the peak device-global HIP memory in use (`hipMemGetInfo` total minus
free, every 100 ms) over three requests of 32 inputs of 128 words, minus the use
before the server started.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Q8_0 | 2.48 |
<!-- /bench -->

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| text | 6.63 |
<!-- /bench -->

## Not measured

- No llama.cpp reference run: this file has Gufo numbers only.
- Embedding quality is not part of these tables; see [docs/QUALITY.md](QUALITY.md).
- Inputs longer than 8192 tokens (refused unless truncated), concurrency above
  16 and image inputs (not supported by this model) have no rows.
- Loading is one cold launch per model, so it carries no spread.
- The memory table covers the text workload only.
