#include "models/muse_glimmer/vision.h"
#include "test_support.h"
#include "seppia/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models::muse_glimmer;

std::filesystem::path fixtures_dir() {
    const std::filesystem::path rel =
        std::filesystem::path(__FILE__).parent_path().parent_path() / "muse_glimmer" / "vision" /
        "fixtures";
    if (std::filesystem::exists(rel)) return rel;
    const std::filesystem::path cwd = std::filesystem::current_path() / "tests" / "muse_glimmer" /
                                      "vision" / "fixtures";
    if (std::filesystem::exists(cwd)) return cwd;
    return rel;
}

std::string default_mmproj() {
    if (const char* p = std::getenv("MUSE_GLIMMER_MMPROJ")) return p;
    return "/mnt/avd/seppia/models/muse-glimmer/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf";
}

std::string default_main() {
    if (const char* p = std::getenv("MUSE_GLIMMER_MAIN")) return p;
    return "/mnt/avd/seppia/models/muse-glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";
}

template <class T>
std::vector<T> read_bin(const std::string& name) {
    const std::filesystem::path p = fixtures_dir() / name;
    std::ifstream f(p, std::ios::binary);
    if (!f) test::fail_at(__FILE__, __LINE__, "missing fixture " + p.string());
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    f.seekg(0);
    std::vector<T> out(static_cast<std::size_t>(n) / sizeof(T));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
    if (!f) test::fail_at(__FILE__, __LINE__, "short read " + p.string());
    return out;
}

void test_smart_resize_table() {
    struct Case {
        int h, w, eh, ew;
    };
    const Case cases[] = {
        {1, 1, 28, 28},           {40, 40, 28, 28},         {29, 29, 28, 28},
        {100, 100, 112, 112},     {150, 150, 168, 168},     {300, 300, 280, 280},
        {500, 500, 476, 476},     {896, 896, 896, 896},     {1792, 1792, 1792, 1792},
        {2048, 2048, 1792, 1792}, {320, 80, 336, 84},       {3000, 1000, 3024, 1008},
        {31, 29, 28, 28},         {57, 58, 84, 84},         {42, 112, 56, 112},
        {123, 457, 112, 448},     {56, 84, 56, 84},         {100, 200, 112, 224},
        {4096, 128, 4116, 140},   {10000, 10000, 1792, 1792}, {7, 999, 28, 1008},
    };
    for (const Case& c : cases) {
        const auto [h, w] = vision::smart_resize(c.h, c.w);
        SEPPIA_TEST_EQ(h, c.eh);
        SEPPIA_TEST_EQ(w, c.ew);
        SEPPIA_TEST_EQ(MuseVisionEncoder::smart_resize(c.h, c.w).first, c.eh);
        SEPPIA_TEST_EQ(MuseVisionEncoder::smart_resize(c.h, c.w).second, c.ew);
        SEPPIA_TEST_EQ(h % 28, 0);
        SEPPIA_TEST_EQ(w % 28, 0);
        SEPPIA_TEST_CHECK((h / 28) * (w / 28) <= 4096);
        image::GridSpec mg{};
        mg.tile_px = 28;
        mg.max_tokens = 4096;
        mg.alpha_bg = image::AlphaBg::white;
        mg.patch_px = 14;
        mg.merge_size = 2;
        SEPPIA_TEST_EQ(mg.tokens(c.h, c.w), (c.eh / 28) * (c.ew / 28));
        SEPPIA_TEST_EQ(mg.dims(c.h, c.w).rows, c.eh / 28);
        SEPPIA_TEST_EQ(mg.dims(c.h, c.w).cols, c.ew / 28);
        image::GridSpec mg512 = mg;
        mg512.max_tokens = 512;
        const auto [h512, w512] = vision::smart_resize(c.h, c.w, 14, 2, 512);
        SEPPIA_TEST_EQ(mg512.tokens(c.h, c.w), (h512 / 28) * (w512 / 28));
    }
    // Caps for non-default max_tokens.
    const auto [h64, w64] = vision::smart_resize(320, 80, 14, 2, 64);
    SEPPIA_TEST_CHECK((h64 / 28) * (w64 / 28) <= 64);
    SEPPIA_TEST_EQ(h64 % 28, 0);
    SEPPIA_TEST_EQ(w64 % 28, 0);
    const auto [h1, w1] = vision::smart_resize(40, 40, 14, 2, 1);
    SEPPIA_TEST_EQ(h1, 28);
    SEPPIA_TEST_EQ(w1, 28);
    SEPPIA_TEST_EQ(vision::num_patches_for_image(896, 896), 64 * 64);
    SEPPIA_TEST_EQ(vision::num_patches_for_image(40, 40), 4);
    bool threw = false;
    try {
        (void)vision::smart_resize(0, 10);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
}

void test_preprocess_fixtures() {
    struct Fixture {
        const char* name;
        int h, w;
        int th, tw;
        int gh, gw;
    };
    const Fixture fx[] = {
        {"prep_a_40x40", 40, 40, 28, 28, 2, 2},
        {"prep_c_31x29", 31, 29, 28, 28, 2, 2},
        {"prep_b_56x84", 56, 84, 56, 84, 4, 6},
    };
    for (const Fixture& f : fx) {
        const auto rgb = read_bin<std::uint8_t>(std::string(f.name) + ".rgb");
        const auto gold = read_bin<float>(std::string(f.name) + ".patches.f32");
        SEPPIA_TEST_EQ(rgb.size(), std::size_t(f.h) * f.w * 3);
        const vision::PreprocessedImage prep = vision::preprocess_image(rgb.data(), f.h, f.w);
        SEPPIA_TEST_EQ(prep.orig_height_px, f.h);
        SEPPIA_TEST_EQ(prep.orig_width_px, f.w);
        SEPPIA_TEST_EQ(prep.target_height_px, f.th);
        SEPPIA_TEST_EQ(prep.target_width_px, f.tw);
        SEPPIA_TEST_EQ(prep.grid_h, f.gh);
        SEPPIA_TEST_EQ(prep.grid_w, f.gw);
        SEPPIA_TEST_EQ(prep.num_patches, f.gh * f.gw);
        SEPPIA_TEST_EQ(prep.tokens(), (f.gh / 2) * (f.gw / 2));
        SEPPIA_TEST_EQ(prep.patches.size(), gold.size());
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < gold.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(gold[i] - prep.patches[i]));
        }
        SEPPIA_TEST_CHECK(max_diff <= 1e-6f);
    }
    // Patchify layout: temporal slabs duplicate each other and channels are inside each slab.
    const auto rgb = read_bin<std::uint8_t>("prep_a_40x40.rgb");
    const auto norm = vision::normalize_rgb_u8(rgb.data(), 40, 40);
    const auto norm28 = vision::resize_lanczos_rgb_f32(rgb.data(), 40, 40, 28, 28);
    (void)norm28;
    const auto prep = vision::preprocess_image(rgb.data(), 40, 40);
    for (int p = 0; p < prep.num_patches; ++p) {
        const float* row = prep.patches.data() + std::size_t(p) * 1176;
        for (int i = 0; i < 588; ++i) {
            SEPPIA_TEST_CHECK(row[i] == row[588 + i]);
        }
    }
    (void)norm;
}

void test_alpha_white() {
    const std::uint8_t rgba[4 * 4] = {
        255, 0, 0, 128,    // half alpha red -> white composite ~(255,127,127)
        10, 20, 30, 0,     // fully transparent -> white
        10, 20, 30, 255,   // opaque
        1, 2, 3, 64,       // mostly white
    };
    const auto out = vision::convert_to_rgb_white(rgba, 1, 4, 4);
    SEPPIA_TEST_EQ(out.size(), std::size_t(12));
    SEPPIA_TEST_EQ(out[0], 255);
    SEPPIA_TEST_EQ(out[1], 127);
    SEPPIA_TEST_EQ(out[2], 127);
    SEPPIA_TEST_EQ(out[3], 255);
    SEPPIA_TEST_EQ(out[4], 255);
    SEPPIA_TEST_EQ(out[5], 255);
    SEPPIA_TEST_EQ(out[6], 10);
    SEPPIA_TEST_EQ(out[7], 20);
    SEPPIA_TEST_EQ(out[8], 30);
    SEPPIA_TEST_CHECK(out[9] > 190 && out[10] > 190 && out[11] > 190);
    const std::uint8_t gray[3] = {17, 128, 240};
    const auto g = vision::convert_to_rgb_white(gray, 1, 3, 1);
    for (int i = 0; i < 3; ++i) {
        SEPPIA_TEST_EQ(g[i * 3], gray[i]);
        SEPPIA_TEST_EQ(g[i * 3 + 1], gray[i]);
        SEPPIA_TEST_EQ(g[i * 3 + 2], gray[i]);
    }
}

void test_window_order() {
    std::vector<std::int32_t> perm, lens;
    vision::window_order(64, 64, perm, lens);
    SEPPIA_TEST_EQ(perm.size(), std::size_t(4096));
    SEPPIA_TEST_EQ(lens.size(), std::size_t(4));
    for (auto l : lens) SEPPIA_TEST_EQ(l, 1024);
    SEPPIA_TEST_EQ(perm[0], 0);
    SEPPIA_TEST_EQ(perm[32], 64);  // window (0,0) local row 1 -> raster row 1
    SEPPIA_TEST_EQ(perm[1024], 32);  // window (0,1) first token -> raster (0,32)

    vision::window_order(32, 32, perm, lens);
    SEPPIA_TEST_EQ(perm.size(), std::size_t(1024));
    SEPPIA_TEST_EQ(lens.size(), std::size_t(1));
    SEPPIA_TEST_EQ(lens[0], 1024);
    SEPPIA_TEST_EQ(perm.back(), 1023);

    vision::window_order(33, 33, perm, lens);
    SEPPIA_TEST_EQ(perm.size(), std::size_t(1089));
    SEPPIA_TEST_EQ(lens.size(), std::size_t(4));
    SEPPIA_TEST_EQ(lens[0], 1024);
    SEPPIA_TEST_EQ(lens[1], 32);
    SEPPIA_TEST_EQ(lens[2], 32);
    SEPPIA_TEST_EQ(lens[3], 1);

    vision::window_order(4, 6, perm, lens);
    SEPPIA_TEST_EQ(perm.size(), std::size_t(24));
    SEPPIA_TEST_EQ(lens.size(), std::size_t(1));
    SEPPIA_TEST_EQ(lens[0], 24);
    for (int i = 0; i < 24; ++i) SEPPIA_TEST_EQ(perm[std::size_t(i)], i);
}

void test_schedule_and_config() {
    int full = 0, window = 0;
    for (int l = 0; l < vision_cfg::k_layers; ++l) {
        if (vision_cfg::is_full_attention_layer(l)) {
            ++full;
            SEPPIA_TEST_CHECK(l == 49 || ((l + 1) % 4) == 0);
        } else {
            ++window;
        }
    }
    SEPPIA_TEST_EQ(full, 13);
    SEPPIA_TEST_EQ(window, 37);
    SEPPIA_TEST_CHECK(vision_cfg::is_full_attention_layer(3));
    SEPPIA_TEST_CHECK(vision_cfg::is_full_attention_layer(47));
    SEPPIA_TEST_CHECK(vision_cfg::is_full_attention_layer(49));
    SEPPIA_TEST_CHECK(!vision_cfg::is_full_attention_layer(48));
    const MuseVisionConfig cfg{};
    SEPPIA_TEST_EQ(cfg.layers, 50);
    SEPPIA_TEST_EQ(cfg.hidden, 1536);
    SEPPIA_TEST_EQ(cfg.inter, 8960);
    SEPPIA_TEST_EQ(cfg.heads, 16);
    SEPPIA_TEST_EQ(cfg.head_dim, 96);
    SEPPIA_TEST_EQ(cfg.max_tokens, 4096);
    SEPPIA_TEST_EQ(vision_cfg::k_max_patches, 16384);
    SEPPIA_TEST_EQ(vision_cfg::k_rope_freqs, 24);
    const MuseVisionGridInfo gi = vision_grid_info();
    SEPPIA_TEST_EQ(gi.tile_px, 28);
    SEPPIA_TEST_EQ(gi.max_image_tokens, 4096);
    SEPPIA_TEST_EQ(gi.image_token_id, 200092);
}

void test_real_mmproj_inventory() {
    const std::string mmproj = default_mmproj();
    if (!std::filesystem::exists(mmproj)) {
        std::fprintf(stderr, "mmproj inventory test skipped (missing %s)\n", mmproj.c_str());
        return;
    }
    const VisionValidationReport rep = validate_vision_mmproj(mmproj);
    SEPPIA_TEST_CHECK(rep.ok);
    SEPPIA_TEST_EQ(rep.architecture, std::string("clip"));
    SEPPIA_TEST_EQ(rep.projector_type, std::string("muse-glimmer-1.5"));
    SEPPIA_TEST_EQ(rep.embedding_length, 1536);
    SEPPIA_TEST_EQ(rep.feed_forward_length, 8960);
    SEPPIA_TEST_EQ(rep.block_count, 50);
    SEPPIA_TEST_EQ(rep.head_count, 16);
    SEPPIA_TEST_EQ(rep.projection_dim, 6656);
    SEPPIA_TEST_EQ(rep.patch_size, 14);
    SEPPIA_TEST_EQ(rep.spatial_merge_size, 2);
    SEPPIA_TEST_EQ(rep.tensor_count, std::size_t(810));
    SEPPIA_TEST_CHECK(rep.metadata_errors.empty());
    SEPPIA_TEST_CHECK(rep.missing.empty());
    SEPPIA_TEST_CHECK(rep.unexpected.empty());
    SEPPIA_TEST_CHECK(rep.shape_errors.empty());
    SEPPIA_TEST_CHECK(rep.dtype_errors.empty());
    SEPPIA_TEST_EQ(rep.storage_counts.at(weights::Storage::q4_1), std::size_t(200));
    SEPPIA_TEST_EQ(rep.storage_counts.at(weights::Storage::q8_0), std::size_t(100));
    SEPPIA_TEST_EQ(rep.storage_counts.at(weights::Storage::f32), std::size_t(507));
    SEPPIA_TEST_EQ(rep.storage_counts.at(weights::Storage::bf16), std::size_t(3));
    SEPPIA_TEST_CHECK(is_muse_glimmer_mmproj(mmproj));
    SEPPIA_TEST_CHECK(!is_muse_glimmer_mmproj(default_main()));

    const auto found = find_muse_glimmer_mmproj(default_main());
    SEPPIA_TEST_CHECK(found.has_value());
    SEPPIA_TEST_EQ(found->filename().string(),
                   std::filesystem::path(mmproj).filename().string());

    const VisionValidationReport bad = validate_vision_mmproj("/nonexistent/mmproj.gguf");
    SEPPIA_TEST_CHECK(!bad.ok);
    const VisionValidationReport wrong = validate_vision_mmproj(default_main());
    SEPPIA_TEST_CHECK(!wrong.ok);
    SEPPIA_TEST_CHECK(!wrong.metadata_errors.empty());
}

}  // namespace

int main() {
    return test::run("models_muse_glimmer_vision", [] {
        test_smart_resize_table();
        test_preprocess_fixtures();
        test_alpha_white();
        test_schedule_and_config();
        test_window_order();
        test_real_mmproj_inventory();
    });
}
