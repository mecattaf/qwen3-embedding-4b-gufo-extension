# Recipes: stage, build, test and install on the GPU host

How the extension is built and CPU-tested against Gufo v0.41.0
(`06aea4c2a05a199eb053e10a14ec6ee4b858673f`, API 0.3.76) with its extension
SDK. Placeholders: `WORK` is a scratch directory on the build host, `WEIGHTS`
its weights directory, `SRC` the checkout. Compiling HIP for gfx1151 needs no
GPU; running the HIP tests does ([HARDWARE](HARDWARE.md)).

```sh
WORK=/path/to/scratch; WEIGHTS=/path/to/weights; SRC=/path/to/checkout
E=$WORK/qwen3-embedding-4b            # repo/ build/ modules-gpu/ serve-model/
GGUF=$WEIGHTS/gufoext-qwen3-embedding-4b-q8-gguf/Qwen3-Embedding-4B-Q8_0.gguf
```

## 1. What is needed

- A Gufo v0.41.0 checkout built as the "checked" in-tree configuration (HIP
  enabled, so the SDK provides `hip::host`), and the deployed `gufo` with its
  SDK.
- The Q8_0 GGUF (4,279,660,224 bytes, SHA-256 `b60ae5ce...16949d`).
- Limits used here: builds one at a time, `-j24`, 32 GiB memory cap; CPU tests
  16 GiB, with no GPU device exposed and `HIP_VISIBLE_DEVICES`,
  `ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` empty.

## 2. Preflight

Stop if `/nix` has less than 40 GB free or `MemAvailable` is under 30 GiB:

```sh
df -h /nix; awk '/MemAvailable/{print int($2/1048576) " GiB"}' /proc/meminfo
```

## 3. Stage the checkout

```sh
rsync -a --delete --exclude .git/ $SRC/ $E/repo/
git -C $SRC rev-parse HEAD > $E/staged-head.txt
```

The build directory is a sibling of `repo/`, so `--delete` keeps it.

## 4. Configure and build every target (in tree)

```sh
flock -w 3600 $WORK/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $WORK/sdk/checked-profile --command \
  bash $WORK/sdk/bin/intree.sh configure $E/repo $E/build
flock -w 3600 $WORK/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $WORK/sdk/checked-profile --command \
  env JOBS=24 bash $WORK/sdk/bin/intree.sh build $E/repo $E/build
```

`intree.sh` is a thin helper that configures and builds an extension inside a
Gufo source tree with the checked derivation's CMake flags (offline vendored
Cargo, HIP flags, ccache). Rerun `configure` after editing `extension.json` or
`extension.cmake`. The ten targets of the manifest are the host target, the
HIP provider target, six CPU tests and the two HIP tests. A clean build gave
zero warnings from this extension's sources (13 warnings, all in Gufo's own
sources). The tests are built here and not by the SDK route of section 6.

## 5. CPU tests

```sh
flock -w 3600 $WORK/locks/ref.lock \
  systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $WORK/sdk/checked-profile --command runtime-test -- \
  env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  TMPDIR=$E/tmp QWEN3_EMBEDDING_4B_MODEL=$GGUF \
  ctest --test-dir $E/build -L cpu -LE 'gpu|hip|npu' -R '^qwen3_embedding_4b\.' --output-on-failure
```

- Expected with the model: 9 of 9 pass. Without `QWEN3_EMBEDDING_4B_MODEL`
  the four model tests (`config`, `tokenizer`, `probe`, `reference`) skip and
  the other five pass.
- Set `TMPDIR` to a directory with room: `config_test` writes two sparse
  synthetic GGUFs of full tensor size (about 2 MB of real data each).
- Add `QWEN3_EMBEDDING_4B_REGRESSION_8B_MODEL=<the 8B Q8_0 GGUF>` to also bind
  the real 8B file under the 8B geometry (header only; no weights are read).

## 6. Install the module with the SDK (compile only)

```sh
mkdir -p $E/modules-gpu/home $E/modules-gpu/store
flock -w 3600 $WORK/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  runtime-test -- \
  env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CMAKE_BUILD_PARALLEL_LEVEL=24 \
  HOME=$E/modules-gpu/home \
  GUFO_SDK_DIR=$WORK/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$E/modules-gpu/store \
  $WORK/sdk/gufo-0.41.0/bin/gufo extension install $E/repo --yes
```

This builds `gufo_ext_module_qwen3_embedding_4b` with the deployed Gufo's own
SDK into a fresh store and an empty HOME, as a user's `gufo extension install`
would. Not run until the GPU phase: `gufo diagnose --section extensions --json`
(the provider listed `available`).

## 7. The directory served in H3

```sh
mkdir -p $E/serve-model
ln -sfn $GGUF $E/serve-model/
cp $WEIGHTS/gufoext-qwen3-embedding-4b-bf16/config_sentence_transformers.json $E/serve-model/
sha256sum $E/serve-model/config_sentence_transformers.json   # 10667c72...6c961
```

## 8. Hardware steps

H1 to H4 in [HARDWARE](HARDWARE.md); each is a kit job that runs a payload
script inside the sandbox with the one render node exposed. The payloads
(`e4b-gpu-ops`, `e4b-gpu-golden`, `e4b-gpu-serve`, `e4b-gpu-8b-regress`) are
clones of the 8B extension's, with this directory, the 4B names and the port
18094. They are not part of this repository.

## 9. References

- R1 (llama.cpp b9925, CPU, the same GGUF): the command is in
  [QUALITY](QUALITY.md#reference-set); `tools/reference/llamacpp_reference.py
  capture` then `merge`, each run under `ref.lock`.
- R2 (original checkpoint, FP32, CPU): [HARDWARE](HARDWARE.md), the FP32
  section.
