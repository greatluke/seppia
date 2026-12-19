#include "models/muse_glimmer/vision_processor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::muse_glimmer::vision {
namespace {

constexpr double k_pi = 3.14159265358979323846;

// Exact CPython 3.12 small-set iteration for a set of 2-int tuples (the HF
// smart_resize calls `set(itertools.product(...))` and feeds that order to `min`,
// so exact ties are decided by CPython's hash table slot order).
std::uint64_t tuple_hash_bits(int a, int b) {
    constexpr std::uint64_t k_prime1 = 11400714785074694791ULL;
    constexpr std::uint64_t k_prime2 = 14029467366897019727ULL;
    constexpr std::uint64_t k_prime5 = 2870177450012600261ULL;
    auto rotl31 = [](std::uint64_t x) { return (x << 31) | (x >> 33); };
    std::uint64_t acc = k_prime5;
    const int items[2] = {a, b};
    for (int item : items) {
        const auto lane = static_cast<std::uint64_t>(static_cast<std::uint64_t>(item));
        acc += lane * k_prime2;
        acc = rotl31(acc);
        acc *= k_prime1;
    }
    acc += static_cast<std::uint64_t>(2u) ^ (k_prime5 ^ 3527539ULL);
    if (acc == std::numeric_limits<std::uint64_t>::max()) return 1546275796ULL;
    return acc;
}

struct PySmallSet2 {
    struct Slot {
        bool used = false;
        int a = 0;
        int b = 0;
    };
    // `set(list_of_4)` reserves an 8-entry table; all smart_resize candidates fit
    // in four entries and never resize.
    std::array<Slot, 8> table{};
    void insert(int a, int b) {
        const std::uint64_t hash = tuple_hash_bits(a, b);
        std::size_t i = static_cast<std::size_t>(hash) & 7u;
        std::uint64_t perturb = hash;
        for (;;) {
            Slot& s = table[i];
            if (!s.used) {
                s.used = true;
                s.a = a;
                s.b = b;
                return;
            }
            if (s.a == a && s.b == b) return;
            perturb >>= 5;
            i = (i * 5u + 1u + static_cast<std::size_t>(perturb)) & 7u;
        }
    }
    std::vector<std::pair<int, int>> order() const {
        std::vector<std::pair<int, int>> out;
        for (const Slot& s : table) {
            if (s.used) out.emplace_back(s.a, s.b);
        }
        return out;
    }
};

int py_round_half_even(double x) {
    // Python round(float) -> int: ties to even.
    return static_cast<int>(std::nearbyint(x));
}

struct AxisTaps {
    int max_taps = 0;
    std::vector<int> xmin;
    std::vector<int> xsize;
    std::vector<double> weights;  // [out, max_taps]
};

double lanczos_filter(double x) {
    const double ax = std::fabs(x);
    if (!(ax < 3.0)) return 0.0;
    auto sinc = [](double v) {
        if (v == 0.0) return 1.0;
        const double pv = v * k_pi;
        return std::sin(pv) / pv;
    };
    return sinc(ax) * sinc(ax / 3.0);
}

AxisTaps build_axis_taps(int input_size, int output_size) {
    AxisTaps t;
    if (input_size == output_size) {
        t.max_taps = 1;
        t.xmin.resize(1);
        t.xsize.resize(1);
        t.weights.resize(1);
        t.xmin[0] = 0;
        t.xsize[0] = input_size;
        t.weights[0] = 1.0;
        return t;
    }
    const double scale = static_cast<double>(input_size) / static_cast<double>(output_size);
    const double support = (scale >= 1.0) ? 3.0 * scale : 3.0;
    const int max_taps = static_cast<int>(std::ceil(support)) * 2 + 1;
    t.max_taps = max_taps;
    t.xmin.assign(static_cast<std::size_t>(output_size), 0);
    t.xsize.assign(static_cast<std::size_t>(output_size), 0);
    t.weights.assign(static_cast<std::size_t>(output_size) * static_cast<std::size_t>(max_taps), 0.0);
    const double invscale = (scale >= 1.0) ? (1.0 / scale) : 1.0;
    for (int i = 0; i < output_size; ++i) {
        const double center = scale * (static_cast<double>(i) + 0.5);
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > input_size) xmax = input_size;
        int xsize = xmax - xmin;
        if (xsize < 0) xsize = 0;
        if (xsize > max_taps) xsize = max_taps;
        double* w = t.weights.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(max_taps);
        double total = 0.0;
        for (int j = 0; j < xsize; ++j) {
            const double arg =
                (static_cast<double>(j + xmin) - center + 0.5) * invscale;
            const double wt = lanczos_filter(arg);
            w[j] = wt;
            total += wt;
        }
        if (total != 0.0) {
            const double inv_total = 1.0 / total;
            for (int j = 0; j < xsize; ++j) w[j] *= inv_total;
        }
        t.xmin[static_cast<std::size_t>(i)] = xmin;
        t.xsize[static_cast<std::size_t>(i)] = xsize;
    }
    return t;
}

struct AxisTapsI16 {
    int max_taps = 0;
    int precision = 0;
    std::vector<int> xmin;
    std::vector<int> xsize;
    std::vector<int> weights;  // int16-range values stored as int for convenience
};

AxisTapsI16 quantize_axis_taps_u8(const AxisTaps& t) {
    AxisTapsI16 q;
    q.max_taps = t.max_taps;
    q.xmin = t.xmin;
    q.xsize = t.xsize;
    q.weights.assign(t.weights.size(), 0);
    double wt_max = 0.0;
    for (double w : t.weights) wt_max = std::max(wt_max, std::fabs(w));
    int precision = 0;
    for (precision = 0; precision < 22; ++precision) {
        const int next_value = static_cast<int>(0.5 + wt_max * (1 << (precision + 1)));
        if (next_value >= (1 << 15)) break;
    }
    q.precision = precision;
    const double scale = static_cast<double>(1 << precision);
    for (std::size_t i = 0; i < t.weights.size(); ++i) {
        const double v = t.weights[i] * scale;
        // Match PyTorch _convert_weights_to_int16: (v < 0) ? (int)(-0.5 + v) : (int)(0.5 + v).
        q.weights[i] = v < 0.0 ? static_cast<int>(v - 0.5) : static_cast<int>(v + 0.5);
    }
    return q;
}

std::vector<std::uint8_t> resize_lanczos_u8_py_path(const std::uint8_t* rgb, int height_px,
                                                    int width_px, int out_height_px,
                                                    int out_width_px) {
    if (rgb == nullptr || height_px <= 0 || width_px <= 0 || out_height_px <= 0 ||
        out_width_px <= 0) {
        throw std::invalid_argument("vision::resize_lanczos: invalid dimensions");
    }
    if (height_px == out_height_px && width_px == out_width_px) {
        return std::vector<std::uint8_t>(
            rgb, rgb + static_cast<std::size_t>(height_px) * width_px * 3u);
    }
    const AxisTaps tw = build_axis_taps(width_px, out_width_px);
    const AxisTaps th = build_axis_taps(height_px, out_height_px);
    const AxisTapsI16 qw = quantize_axis_taps_u8(tw);
    const AxisTapsI16 qh = quantize_axis_taps_u8(th);
    const std::size_t tmp_row_elems = static_cast<std::size_t>(out_width_px) * 3u;
    // Horizontal pass: input uint8 -> intermediate uint8 (clamped each pass).
    std::vector<std::uint8_t> tmp(static_cast<std::size_t>(height_px) * tmp_row_elems);
    const int64_t bias_w = int64_t{1} << (qw.precision > 0 ? qw.precision - 1 : 0);
    for (int y = 0; y < height_px; ++y) {
        const std::uint8_t* src_row = rgb + static_cast<std::size_t>(y) * width_px * 3u;
        std::uint8_t* dst_row = tmp.data() + static_cast<std::size_t>(y) * tmp_row_elems;
        for (int x = 0; x < out_width_px; ++x) {
            const int xmin = qw.xmin[static_cast<std::size_t>(x)];
            const int count = qw.xsize[static_cast<std::size_t>(x)];
            const int* w = qw.weights.data() +
                           static_cast<std::size_t>(x) * static_cast<std::size_t>(qw.max_taps);
            int64_t acc[3] = {bias_w, bias_w, bias_w};
            for (int j = 0; j < count; ++j) {
                const std::uint8_t* p = src_row + static_cast<std::size_t>(xmin + j) * 3u;
                const int64_t wj = w[j];
                acc[0] += static_cast<int64_t>(p[0]) * wj;
                acc[1] += static_cast<int64_t>(p[1]) * wj;
                acc[2] += static_cast<int64_t>(p[2]) * wj;
            }
            std::uint8_t* d = dst_row + static_cast<std::size_t>(x) * 3u;
            for (int c = 0; c < 3; ++c) {
                const int64_t v = acc[c] >> qw.precision;
                d[c] = static_cast<std::uint8_t>(std::clamp<int64_t>(v, 0, 255));
            }
        }
    }
    // Vertical pass.
    std::vector<std::uint8_t> out(static_cast<std::size_t>(out_height_px) * tmp_row_elems);
    const int64_t bias_h = int64_t{1} << (qh.precision > 0 ? qh.precision - 1 : 0);
    for (int y = 0; y < out_height_px; ++y) {
        const int ymin = qh.xmin[static_cast<std::size_t>(y)];
        const int count = qh.xsize[static_cast<std::size_t>(y)];
        const int* w = qh.weights.data() +
                       static_cast<std::size_t>(y) * static_cast<std::size_t>(qh.max_taps);
        std::uint8_t* dst = out.data() + static_cast<std::size_t>(y) * tmp_row_elems;
        for (std::size_t i = 0; i < tmp_row_elems; ++i) {
            int64_t acc = bias_h;
            for (int j = 0; j < count; ++j) {
                const std::uint8_t* p =
                    tmp.data() + static_cast<std::size_t>(ymin + j) * tmp_row_elems;
                acc += static_cast<int64_t>(p[i]) * static_cast<int64_t>(w[j]);
            }
            const int64_t v = acc >> qh.precision;
            dst[i] = static_cast<std::uint8_t>(std::clamp<int64_t>(v, 0, 255));
        }
    }
    return out;
}

// Separable 2D Lanczos resize of interleaved RGB u8 to double float RGB in [0,255]
// (unrounded, before clamp).
std::vector<double> resize_lanczos_rgb_f64(const std::uint8_t* rgb, int height_px, int width_px,
                                           int out_height_px, int out_width_px) {
    if (rgb == nullptr || height_px <= 0 || width_px <= 0 || out_height_px <= 0 ||
        out_width_px <= 0) {
        throw std::invalid_argument("vision::resize_lanczos: invalid dimensions");
    }
    if (height_px == out_height_px && width_px == out_width_px) {
        std::vector<double> out(static_cast<std::size_t>(height_px) * width_px * 3u);
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<double>(rgb[i]);
        return out;
    }
    const AxisTaps tx = build_axis_taps(width_px, out_width_px);
    const AxisTaps ty = build_axis_taps(height_px, out_height_px);
    const std::size_t out_w3 = static_cast<std::size_t>(out_width_px) * 3u;
    // Horizontal pass keeps the input height.
    std::vector<double> tmp(static_cast<std::size_t>(height_px) * out_w3, 0.0);
    for (int y = 0; y < height_px; ++y) {
        const std::uint8_t* src_row = rgb + static_cast<std::size_t>(y) * width_px * 3u;
        double* dst_row = tmp.data() + static_cast<std::size_t>(y) * out_w3;
        for (int x = 0; x < out_width_px; ++x) {
            const int xmin = tx.xmin[static_cast<std::size_t>(x)];
            const int count = tx.xsize[static_cast<std::size_t>(x)];
            const double* w =
                tx.weights.data() + static_cast<std::size_t>(x) * static_cast<std::size_t>(tx.max_taps);
            double r = 0.0, g = 0.0, b = 0.0;
            for (int i = 0; i < count; ++i) {
                const std::uint8_t* p = src_row + static_cast<std::size_t>(xmin + i) * 3u;
                const double wi = w[i];
                r += wi * static_cast<double>(p[0]);
                g += wi * static_cast<double>(p[1]);
                b += wi * static_cast<double>(p[2]);
            }
            double* d = dst_row + static_cast<std::size_t>(x) * 3u;
            d[0] = r;
            d[1] = g;
            d[2] = b;
        }
    }
    // Vertical pass.
    std::vector<double> out(static_cast<std::size_t>(out_height_px) * out_w3, 0.0);
    for (int y = 0; y < out_height_px; ++y) {
        const int ymin = ty.xmin[static_cast<std::size_t>(y)];
        const int count = ty.xsize[static_cast<std::size_t>(y)];
        const double* w =
            ty.weights.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(ty.max_taps);
        double* dst_row = out.data() + static_cast<std::size_t>(y) * out_w3;
        for (int i = 0; i < count; ++i) {
            const double* src_row =
                tmp.data() + static_cast<std::size_t>(ymin + i) * out_w3;
            const double wi = w[i];
            for (std::size_t j = 0; j < out_w3; ++j) dst_row[j] += wi * src_row[j];
        }
    }
    return out;
}

}  // namespace

std::pair<int, int> smart_resize(int height_px, int width_px, int patch_px, int merge,
                                 int max_tokens) {
    if (height_px <= 0 || width_px <= 0 || patch_px <= 0 || merge <= 0 || max_tokens <= 0) {
        throw std::invalid_argument("vision::smart_resize: invalid arguments");
    }
    const double tile = static_cast<double>(patch_px * merge);
    double ideal_h = static_cast<double>(height_px) / tile;
    double ideal_w = static_cast<double>(width_px) / tile;
    const double ratio = ideal_h > 0.0 ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
        ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }
    const int fh = static_cast<int>(std::floor(ideal_h));
    const int ch = static_cast<int>(std::ceil(ideal_h));
    const int fw = static_cast<int>(std::floor(ideal_w));
    const int cw = static_cast<int>(std::ceil(ideal_w));
    // HP `itertools.product([floor(h), ceil(h)], [floor(w), ceil(w)])`
    // (duplicates collapse in the set emulation below).
    const std::array<std::pair<int, int>, 4> raw = {
        std::pair<int, int>{fh, fw}, std::pair<int, int>{fh, cw},
        std::pair<int, int>{ch, fw}, std::pair<int, int>{ch, cw}};
    PySmallSet2 set;
    for (const auto& p : raw) set.insert(p.first, p.second);
    std::vector<std::pair<int, int>> cands;
    for (const auto& p : set.order()) {
        if (p.first >= 1 && p.second >= 1 &&
            static_cast<long long>(p.first) * p.second <= max_tokens) {
            cands.push_back(p);
        }
    }
    if (cands.empty()) {
        const int ph = std::max(1, py_round_half_even(ideal_h));
        const int pw = std::max(1, py_round_half_even(ideal_w));
        cands.emplace_back(ph, pw);
    }
    const double aspect = static_cast<double>(height_px) / static_cast<double>(width_px);
    std::pair<int, int> best = cands.front();
    double best_err =
        std::fabs(static_cast<double>(best.first) / static_cast<double>(best.second) - aspect);
    for (std::size_t i = 1; i < cands.size(); ++i) {
        const double err = std::fabs(
            static_cast<double>(cands[i].first) / static_cast<double>(cands[i].second) - aspect);
        if (err < best_err) {
            best = cands[i];
            best_err = err;
        }
    }
    return {best.first * patch_px * merge, best.second * patch_px * merge};
}

int num_patches_for_image(int height_px, int width_px, int patch_px, int merge, int max_tokens) {
    const auto [h, w] = smart_resize(height_px, width_px, patch_px, merge, max_tokens);
    return (h / patch_px) * (w / patch_px);
}

std::vector<float> resize_lanczos_rgb_f32(const std::uint8_t* rgb, int height_px, int width_px,
                                          int out_height_px, int out_width_px) {
    const std::vector<double> tmp =
        resize_lanczos_rgb_f64(rgb, height_px, width_px, out_height_px, out_width_px);
    std::vector<float> out(tmp.size());
    for (std::size_t i = 0; i < tmp.size(); ++i) {
        const double v = std::clamp(tmp[i], 0.0, 255.0);
        out[i] = static_cast<float>(v);
    }
    return out;
}

std::vector<std::uint8_t> resize_lanczos_rgb_u8(const std::uint8_t* rgb, int height_px,
                                                int width_px, int out_height_px,
                                                int out_width_px) {
    return resize_lanczos_u8_py_path(rgb, height_px, width_px, out_height_px, out_width_px);
}

std::vector<std::uint8_t> convert_to_rgb_white(const std::uint8_t* pixels, int height_px,
                                               int width_px, int channels) {
    if (pixels == nullptr || height_px <= 0 || width_px <= 0) {
        throw std::invalid_argument("vision::convert_to_rgb_white: invalid arguments");
    }
    const std::size_t n = static_cast<std::size_t>(height_px) * width_px;
    std::vector<std::uint8_t> out(n * 3u);
    auto composite_white = [](int value, int alpha) -> std::uint8_t {
        // PIL alpha_composite over opaque white / HF numpy path: round(alpha/255*v + (1-alpha/255)*255).
        const double a = static_cast<double>(alpha) / 255.0;
        const double c = a * static_cast<double>(value) + (1.0 - a) * 255.0;
        return static_cast<std::uint8_t>(std::clamp<long>(std::lrint(c), 0, 255));
    };
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t* p = pixels + i * static_cast<std::size_t>(channels);
        std::uint8_t rgb[3];
        if (channels == 3) {
            rgb[0] = p[0];
            rgb[1] = p[1];
            rgb[2] = p[2];
        } else if (channels == 4) {
            const int a = p[3];
            rgb[0] = composite_white(p[0], a);
            rgb[1] = composite_white(p[1], a);
            rgb[2] = composite_white(p[2], a);
        } else if (channels == 1) {
            rgb[0] = rgb[1] = rgb[2] = p[0];
        } else if (channels == 2) {
            const std::uint8_t g = composite_white(p[0], p[1]);
            rgb[0] = rgb[1] = rgb[2] = g;
        } else {
            throw std::invalid_argument("vision::convert_to_rgb_white: unsupported channels");
        }
        out[i * 3u + 0] = rgb[0];
        out[i * 3u + 1] = rgb[1];
        out[i * 3u + 2] = rgb[2];
    }
    return out;
}

std::vector<float> normalize_rgb_u8(const std::uint8_t* rgb, int height_px, int width_px) {
    if (rgb == nullptr || height_px <= 0 || width_px <= 0) {
        throw std::invalid_argument("vision::normalize_rgb_u8: invalid arguments");
    }
    const std::size_t n = static_cast<std::size_t>(height_px) * width_px * 3u;
    std::vector<float> out(n);
    // TorchvisionBackend fuses rescale+normalize: mean = 0.5/(1/255) = 127.5,
    // std = 0.5/(1/255) = 127.5, normalize in float32: (x - 127.5) / 127.5.
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = (static_cast<float>(rgb[i]) - 127.5f) / 127.5f;
    }
    return out;
}

std::vector<float> patchify(const float* rgb_norm, int height_px, int width_px, int patch_px,
                            int temporal_patch) {
    if (rgb_norm == nullptr || height_px <= 0 || width_px <= 0 || patch_px <= 0 ||
        temporal_patch <= 0 || (height_px % patch_px) != 0 || (width_px % patch_px) != 0) {
        throw std::invalid_argument("vision::patchify: invalid arguments");
    }
    const int grid_h = height_px / patch_px;
    const int grid_w = width_px / patch_px;
    const std::size_t patch_dim =
        static_cast<std::size_t>(temporal_patch) * 3u * patch_px * patch_px;
    std::vector<float> out(static_cast<std::size_t>(grid_h) * grid_w * patch_dim);
    float* dst = out.data();
    for (int gh = 0; gh < grid_h; ++gh) {
        for (int gw = 0; gw < grid_w; ++gw) {
            for (int t = 0; t < temporal_patch; ++t) {
                (void)t;  // still image: frame duplicated across temporal slabs
                for (int c = 0; c < 3; ++c) {
                    for (int ph = 0; ph < patch_px; ++ph) {
                        const float* src_row =
                            rgb_norm +
                            (static_cast<std::size_t>(gh * patch_px + ph) * width_px +
                             static_cast<std::size_t>(gw * patch_px)) * 3u + c;
                        for (int pw = 0; pw < patch_px; ++pw) {
                            *dst++ = src_row[static_cast<std::size_t>(pw) * 3u];
                        }
                    }
                }
            }
        }
    }
    return out;
}

void window_order(int grid_h, int grid_w, std::vector<std::int32_t>& perm,
                  std::vector<std::int32_t>& seg_lens) {
    if (grid_h <= 0 || grid_w <= 0) {
        throw std::invalid_argument("vision::window_order: invalid grid");
    }
    const int win = vision_cfg::k_attn_window_patches;
    const int nwin_h = (grid_h + win - 1) / win;
    const int nwin_w = (grid_w + win - 1) / win;
    perm.clear();
    seg_lens.clear();
    perm.reserve(static_cast<std::size_t>(grid_h) * grid_w);
    for (int wy = 0; wy < nwin_h; ++wy) {
        for (int wx = 0; wx < nwin_w; ++wx) {
            int cnt = 0;
            for (int ly = 0; ly < win; ++ly) {
                const int gy = wy * win + ly;
                if (gy >= grid_h) break;
                for (int lx = 0; lx < win; ++lx) {
                    const int gx = wx * win + lx;
                    if (gx >= grid_w) break;
                    perm.push_back(gy * grid_w + gx);
                    ++cnt;
                }
            }
            if (cnt > 0) seg_lens.push_back(cnt);
        }
    }
}

PreprocessedImage preprocess_image(const std::uint8_t* rgb, int height_px, int width_px,
                                   int max_tokens) {
    if (rgb == nullptr || height_px <= 0 || width_px <= 0) {
        throw std::invalid_argument("vision::preprocess_image: invalid image");
    }
    PreprocessedImage res;
    res.orig_height_px = height_px;
    res.orig_width_px = width_px;
    const auto [th, tw] = smart_resize(height_px, width_px, vision_cfg::k_patch_px,
                                       vision_cfg::k_merge, max_tokens);
    res.target_height_px = th;
    res.target_width_px = tw;
    res.grid_h = th / vision_cfg::k_patch_px;
    res.grid_w = tw / vision_cfg::k_patch_px;
    res.num_patches = res.grid_h * res.grid_w;
    if (res.num_patches > vision_cfg::k_max_patches) {
        throw std::invalid_argument("vision::preprocess_image: exceeds max patch count");
    }
    std::vector<std::uint8_t> resized;
    const std::uint8_t* src = rgb;
    if (th != height_px || tw != width_px) {
        resized = resize_lanczos_rgb_u8(rgb, height_px, width_px, th, tw);
        src = resized.data();
    }
    const std::vector<float> norm = normalize_rgb_u8(src, th, tw);
    res.patches = patchify(norm.data(), th, tw, vision_cfg::k_patch_px, vision_cfg::k_temporal);
    return res;
}

}  // namespace seppia::models::muse_glimmer::vision
