#include "models/muse_glimmer/ops.h"

#include "core/cuda_check.h"

#include <cmath>
#include <cstddef>

namespace seppia::models::muse_glimmer {
namespace {

__global__ void scale_softcap_logits_kernel(float* __restrict__ logits, std::size_t count,
                                            float multiplier, float softcap) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    if (i >= count) return;
    float v = logits[i] * multiplier;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    logits[i] = v;
}

}  // namespace

void scale_softcap_logits_f32(float* logits, int rows, int vocab, float multiplier,
                              float softcap, Stream stream) {
    if (logits == nullptr || rows <= 0 || vocab <= 0) return;
    const std::size_t count =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(vocab);
    constexpr int k_threads = 256;
    const unsigned blocks = static_cast<unsigned>((count + k_threads - 1) / k_threads);
    scale_softcap_logits_kernel<<<blocks, k_threads, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, count, multiplier, softcap);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::muse_glimmer
