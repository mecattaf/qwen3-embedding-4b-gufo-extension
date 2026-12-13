# Qwen3-Embedding-8B (Q8_0 GGUF) text embeddings extension.
#
# Host library: GGUF config and probe, weight views, the Qwen2 byte-level BPE
# tokenizer (a port of llama.cpp's), input preparation and the batch
# scheduler. It builds and probes without a GPU.
# HIP library: the encoder runtime, its kernels and the provider runner.

gufo_extension_target(
  NAME gufo_qwen3_embedding_8b
  SOURCES
    src/config.cpp
    src/weights.cpp
    src/probe.cpp
    src/tokenizer/unicode.cpp
    src/tokenizer/unicode_data.cpp
    src/tokenizer/tokenizer.cpp
    src/inputs.cpp
    src/batch_scheduler.cpp
    src/extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    Threads::Threads
)

if(TARGET gufo_qwen3_embedding_8b)
  target_include_directories(gufo_qwen3_embedding_8b PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
  if(ENGINE_ENABLE_HIP)
    target_compile_definitions(gufo_qwen3_embedding_8b PRIVATE ENGINE_ENABLE_HIP=1)
  endif()
endif()

gufo_extension_target(
  NAME gufo_qwen3_embedding_8b_hip
  SOURCES
    src/hip/encoder_runtime.cpp
    src/provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_embedding_8b
    gufo_ext_runtime
    hip::host
    Threads::Threads
)

# The Gufo SDK's HIP build finds ROCm's HIP CMake package; the manifest's
# packages field names only pkg-config modules, so the imported target is
# checked here at configure. Without it the build would fail only at generate
# time, with a generic CMake error. The kernels are the extension's own: no
# hipBLAS or hipBLASLt is linked.
if(TARGET gufo_qwen3_embedding_8b_hip AND NOT TARGET hip::host)
  message(FATAL_ERROR "qwen3_embedding_8b: gufo_qwen3_embedding_8b_hip links "
    "hip::host, which this Gufo SDK did not provide. Install ROCm HIP and use "
    "a Gufo SDK whose HIP build found it.")
endif()

if(TARGET gufo_qwen3_embedding_8b_hip)
  gufo_extension_hip_sources(gufo_qwen3_embedding_8b_hip
    SOURCES
      src/hip/ops.hip
  )
  target_compile_definitions(gufo_qwen3_embedding_8b_hip PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_qwen3_embedding_8b_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>
  )
  target_include_directories(gufo_qwen3_embedding_8b_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
endif()

# gufo_ext_runtime only declares the public services; tests are executables
# that stand apart from `gufo`, so they link the implementations too. Host
# tests need only the core services (GGUF reader); GPU tests add the HIP host.
set(_qwen3_embedding_8b_test_libs gufo_ext_core)
set(_qwen3_embedding_8b_gpu_test_libs gufo_ext_core)
if(ENGINE_ENABLE_HIP)
  list(APPEND _qwen3_embedding_8b_gpu_test_libs gufo_ext_hip)
endif()

# Fixtures are compiled in; GUFO_FIXTURE_DIR overrides the directory. Tests
# that need the GGUF read its path from QWEN3_EMBEDDING_8B_MODEL and exit 77
# (skipped) without it.
set(_qwen3_embedding_8b_fixture_dir "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")

# Registers qwen3_embedding_8b.<label>, labelled `cpu` and its TAG (default:
# <label>). The input test's tag is `prepare`: `inputs`, like any word with
# `input` in it, contains `npu`, and a filter such as -LE 'gpu|hip|npu' would
# drop it. WITHOUT_MODEL also registers
# qwen3_embedding_8b.<label>_without_model, the same binary with
# --without-model: it runs the checks that need no GGUF and passes, so a run
# without the weights still reports them instead of showing only a skip.
function(_qwen3_embedding_8b_cpu_test name source label)
  cmake_parse_arguments(PARSE_ARGV 3 _arg "WITHOUT_MODEL" "TAG" "")
  set(_tag "${label}")
  if(_arg_TAG)
    set(_tag "${_arg_TAG}")
  endif()
  gufo_extension_target(
    NAME ${name}
    SOURCES
      ${source}
    LINK_LIBRARIES
      gufo_qwen3_embedding_8b
      gufo_ext_runtime
      ${_qwen3_embedding_8b_test_libs}
      Threads::Threads
  )
  if(TARGET ${name})
    target_compile_definitions(${name} PRIVATE
      "QWEN3_EMBEDDING_8B_FIXTURE_DIR=\"${_qwen3_embedding_8b_fixture_dir}\"")
    add_test(NAME qwen3_embedding_8b.${label} COMMAND ${name})
    set_tests_properties(qwen3_embedding_8b.${label} PROPERTIES
      LABELS "qwen3_embedding_8b;cpu;${_tag}"
      SKIP_RETURN_CODE 77)
    if(_arg_WITHOUT_MODEL)
      add_test(NAME qwen3_embedding_8b.${label}_without_model
               COMMAND ${name} --without-model)
      set_tests_properties(qwen3_embedding_8b.${label}_without_model PROPERTIES
        LABELS "qwen3_embedding_8b;cpu;${_tag};without_model")
    endif()
  endif()
endfunction()

_qwen3_embedding_8b_cpu_test(qwen3_embedding_8b_config_test tests/config_test.cpp config
  WITHOUT_MODEL)
_qwen3_embedding_8b_cpu_test(qwen3_embedding_8b_tokenizer_test tests/tokenizer_test.cpp tokenizer)
_qwen3_embedding_8b_cpu_test(qwen3_embedding_8b_inputs_test tests/inputs_test.cpp inputs
  TAG prepare)
_qwen3_embedding_8b_cpu_test(qwen3_embedding_8b_batch_scheduler_test tests/batch_scheduler_test.cpp batch_scheduler)
_qwen3_embedding_8b_cpu_test(qwen3_embedding_8b_probe_test tests/probe_test.cpp probe
  WITHOUT_MODEL)
_qwen3_embedding_8b_cpu_test(qwen3_embedding_8b_reference_test tests/reference_test.cpp reference
  WITHOUT_MODEL)

function(_qwen3_embedding_8b_gpu_test name source label)
  gufo_extension_target(
    NAME ${name}
    SOURCES
      ${source}
    LINK_LIBRARIES
      gufo_qwen3_embedding_8b_hip
      gufo_qwen3_embedding_8b
      gufo_ext_runtime
      ${_qwen3_embedding_8b_gpu_test_libs}
      hip::host
      Threads::Threads
  )
  if(TARGET ${name})
    target_compile_definitions(${name} PRIVATE
      ENGINE_ENABLE_HIP=1
      "QWEN3_EMBEDDING_8B_FIXTURE_DIR=\"${_qwen3_embedding_8b_fixture_dir}\"")
    add_test(NAME qwen3_embedding_8b.${label} COMMAND ${name})
    set_tests_properties(qwen3_embedding_8b.${label} PROPERTIES
      LABELS "qwen3_embedding_8b;hip;gpu;gfx1151;${label}"
      SKIP_RETURN_CODE 77
      RUN_SERIAL TRUE)
  endif()
endfunction()

_qwen3_embedding_8b_gpu_test(qwen3_embedding_8b_ops_hip_test tests/ops_hip_test.cpp ops_hip)
_qwen3_embedding_8b_gpu_test(qwen3_embedding_8b_golden_hip_test tests/golden_hip_test.cpp golden_hip)

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  DESTINATION share/licenses/gufo/extensions/qwen3_embedding_8b)
