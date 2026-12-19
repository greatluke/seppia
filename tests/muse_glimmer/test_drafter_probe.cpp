#include "gguf_writer.h"
#include "models/common/registry.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/probe.h"
#include "seppia/kv.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <string>

namespace {

using namespace seppia;
using namespace seppia::models;
using namespace seppia::models::muse_glimmer;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) return;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    ++g_failures;
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

std::filesystem::path write_drafter_gguf() {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "seppia_muse_drafter_probe.gguf";
    test::GgufWriter w;
    w.header(1, 1);
    w.kv_str("general.architecture", "dflash");
    const float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    w.add_f32_tensor("fc.weight", {4u}, vals);
    w.emit_tensors();
    w.write_to(path);
    return path;
}

DetectedModel detected_muse() {
    DetectedModel det{};
    det.family = ArchFamily::muse_glimmer;
    det.config = ModelConfig::muse_glimmer_15_30b();
    return det;
}

FootprintProbeInput base_input() {
    FootprintProbeInput in{};
    in.config = ModelConfig::muse_glimmer_15_30b();
    in.profile.precision.dense = weights::DenseFormat::bf16;
    return in;
}

void test_drafter_footprint() {
    const std::filesystem::path drafter = write_drafter_gguf();
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } cleanup{drafter};

    constexpr std::size_t kExpectedWorkspace = std::size_t{64} << 20;
    constexpr std::size_t kExpectedDrafterTensor = 256;
    const DetectedModel det = detected_muse();
    {
        FootprintProbeInput in = base_input();
        in.has_drafter = true;
        in.drafter_path = drafter;
        const gpu::ModelFootprint fp = models::probe_footprint(det, in);
        CHECK(fp.drafter_bytes == kExpectedWorkspace + kExpectedDrafterTensor);
    }
    {
        FootprintProbeInput in = base_input();
        in.has_drafter = false;
        in.drafter_path = drafter;
        const gpu::ModelFootprint fp = models::probe_footprint(det, in);
        CHECK(fp.drafter_bytes == 0);
    }
    {
        FootprintProbeInput in = base_input();
        in.has_drafter = true;
        const gpu::ModelFootprint fp = models::probe_footprint(det, in);
        CHECK(fp.drafter_bytes == 0);
    }
    {
        FootprintProbeInput in = base_input();
        const gpu::ModelFootprint fp = models::probe_footprint(det, in);
        CHECK(fp.drafter_bytes == 0);
    }
}

}  // namespace

int main() {
    test_drafter_footprint();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("muse_glimmer drafter probe: PASS");
    return 0;
}
