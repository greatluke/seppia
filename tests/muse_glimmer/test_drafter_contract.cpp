#include "models/muse_glimmer/ops.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models::muse_glimmer;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) return;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    ++g_failures;
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

template <class Fn>
void check_throws(Fn&& fn, int line) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::fprintf(stderr, "FAIL line %d: expected exception\n", line);
    ++g_failures;
}

#define CHECK_THROWS(expr) check_throws([&] { (void)(expr); }, __LINE__)

void test_tap_layer_plan() {
    const std::vector<int> dflash_layers{1, 13, 25, 37, 49};
    const TapLayerPlan plan = plan_tap_layers(dflash_layers);
    CHECK(!plan.final_hidden);
    CHECK(plan.count == 5);
    for (int layer = 0; layer < k_layers; ++layer) {
        const auto it = std::find(dflash_layers.begin(), dflash_layers.end(), layer);
        if (it == dflash_layers.end()) {
            CHECK(plan.slot[static_cast<std::size_t>(layer)] == -1);
        } else {
            CHECK(plan.slot[static_cast<std::size_t>(layer)] ==
                  static_cast<int>(it - dflash_layers.begin()));
        }
    }
    CHECK(plan.slot[1] == 0);
    CHECK(plan.slot[13] == 1);
    CHECK(plan.slot[25] == 2);
    CHECK(plan.slot[37] == 3);
    CHECK(plan.slot[49] == 4);
    CHECK(plan.slot[0] == -1);
    CHECK(plan.slot[51] == -1);

    const std::vector<int> reversed{51, 3};
    const TapLayerPlan rev = plan_tap_layers(reversed);
    CHECK(rev.count == 2);
    CHECK(rev.slot[51] == 0);
    CHECK(rev.slot[3] == 1);
    CHECK(rev.slot[0] == -1);

    const TapLayerPlan empty = plan_tap_layers({});
    CHECK(empty.final_hidden);
    CHECK(empty.count == 0);
    for (int slot : empty.slot) CHECK(slot == -1);

    CHECK_THROWS(plan_tap_layers(std::vector<int>{-1}));
    CHECK_THROWS(plan_tap_layers(std::vector<int>{k_layers}));
    CHECK_THROWS(plan_tap_layers(std::vector<int>{1, 1}));
}

void test_shared_weights() {
    const int sentinel_embed = 1;
    const int sentinel_unembed = 2;
    weights::Dense embed{};
    embed.data = &sentinel_embed;
    embed.rows = k_vocab_size;
    embed.cols = k_hidden;
    embed.format = weights::DenseFormat::q4_k;
    weights::Dense unembed{};
    unembed.data = &sentinel_unembed;
    unembed.rows = k_vocab_size;
    unembed.cols = k_hidden;
    unembed.format = weights::DenseFormat::q4_k;
    const draft::SharedWeights sw = make_shared_weights(embed, unembed, k_vocab_size,
                                                        k_image_token_id);
    CHECK(sw.embed.data == embed.data);
    CHECK(sw.embed.rows == k_vocab_size);
    CHECK(sw.embed.cols == k_hidden);
    CHECK(sw.embed.format == weights::DenseFormat::q4_k);
    CHECK(sw.embed_norm_dev == nullptr);
    CHECK(sw.unembed.data == unembed.data);
    CHECK(sw.unembed.rows == k_vocab_size);
    CHECK(sw.unembed.cols == k_hidden);
    CHECK(sw.unembed.format == weights::DenseFormat::q4_k);
    CHECK(sw.valid_vocab_size == 202048);
    CHECK(sw.image_placeholder_token_id == 200092);
    CHECK(!sw.embed_on_host);
    CHECK(sw.embed.data != sw.unembed.data);
}

void test_tap_row_elems() {
    CHECK(tap_row_elems(5) == 5 * k_hidden);
    CHECK(tap_row_elems(0) == k_hidden);
    CHECK(tap_row_elems(1) == k_hidden);
}

}  // namespace

int main() {
    test_tap_layer_plan();
    test_shared_weights();
    test_tap_row_elems();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("muse_glimmer drafter contract: PASS");
    return 0;
}
