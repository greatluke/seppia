#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
build_dir="${BUILD_DIR:-/tmp/opencode/mg_attn}"
arch="${ARCH:-sm_120}"
cuda_arch_num="${CUDA_ARCH_NUM:-120}"

mkdir -p "${build_dir}"
cd "${repo_root}"

nvcc -std=c++20 -O2 -gencode=arch=compute_${cuda_arch_num},code=${arch} \
  -I src -I include -Xcompiler -Wall,-Wextra,-Werror \
  -c src/kernels/attn/muse_glimmer_attn.cu \
  -o "${build_dir}/muse_glimmer_attn.o"

nvcc -std=c++20 -O2 -gencode=arch=compute_${cuda_arch_num},code=${arch} \
  -I src -I include -Xcompiler -Wall,-Wextra,-Werror \
  tests/muse_glimmer/attn/test_muse_glimmer_attn.cu \
  "${build_dir}/muse_glimmer_attn.o" \
  -o "${build_dir}/test_muse_glimmer_attn"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${build_dir}/test_muse_glimmer_attn"
