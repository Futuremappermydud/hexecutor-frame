#include <cstdio>
#include <cstdlib>
// Detector pre/post-processing, stereo seeding, keypoint crops and decode: ports of
// stereo_nir_hands nirhands/training/detector.py, samples.py, adapter/rectified_crop.py and
// adapter/photometric.py. Comments name the Python function each block mirrors.
#include "nirhands/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <future>
#include <limits>
#include <numeric>
#include <stdexcept>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace nirhands {
namespace {

constexpr double kPi = 3.14159265358979323846;

// OpenCV computeResizeAreaTab: (source index, weight) per destination index.
std::vector<std::vector<std::pair<int, float>>> area_table(int ssize, int dsize) {
    const double scale = double(ssize) / dsize;
    std::vector<std::vector<std::pair<int, float>>> tab(dsize);
    for (int dx = 0; dx < dsize; ++dx) {
        const double fsx1 = dx * scale, fsx2 = fsx1 + scale;
        int sx1 = int(std::ceil(fsx1)), sx2 = int(std::floor(fsx2));
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        const double cell = std::min(scale, ssize - fsx1);
        if (sx1 - fsx1 > 1e-3) tab[dx].push_back({sx1 - 1, float((sx1 - fsx1) / cell)});
        for (int sx = sx1; sx < sx2; ++sx) tab[dx].push_back({sx, float(1.0 / cell)});
        if (fsx2 - sx2 > 1e-3) tab[dx].push_back({sx2, float(std::min(std::min(fsx2 - sx2, 1.0), cell) / cell)});
    }
    return tab;
}

uint8_t round_u8(double v) { return uint8_t(std::clamp<long>(std::lrint(v), 0, 255)); }

// A bilinear sample is a convex combination of bytes. Round the float to
// nearest even in place, without a scalar libm call per pixel.
uint8_t round_bilinear_u8(float pixel) {
#if defined(__aarch64__)
    return uint8_t(vcvtns_u32_f32(pixel));
#else
    const int whole = int(pixel);
    const float fraction = pixel - float(whole);
    return uint8_t(whole + (fraction > 0.5f || (fraction == 0.5f && (whole & 1))));
#endif
}

Vec3 camera_center(const KbCamera& c) { return c.center(); }

VirtualCamera make_virtual(const Vec3& center, const Mat3& R, double f, const Vec3& hand, int size) {
    const Vec3 p = R * (hand - center);
    return {center, R, f, {f * p[0] / p[2] - size / 2.0, f * p[1] / p[2] - size / 2.0}, size};
}

struct StereoPair {
    VirtualCamera left, right;
    double baseline_m = 0, baseline_angle_deg = 0;
};

// rectified_crop.stereo_crop_pair
StereoPair stereo_crop_pair(const Rig& rig, const Vec3& h, int size, double radius, double fill) {
    const Vec3 cl = camera_center(rig.left), cr = camera_center(rig.right);
    const Vec3 b = cr - cl;
    const double baseline = norm(b);
    const Vec3 x = (1.0 / baseline) * b;
    const Vec3 z0 = h - 0.5 * (cl + cr);
    const double angle = std::acos(std::clamp(std::abs(dot(z0, x)) / norm(z0), 0.0, 1.0)) * 180.0 / kPi;
    const Vec3 z = unit(z0 - dot(z0, x) * x);
    const Vec3 y = cross(z, x);
    const Mat3 R = Mat3::rows(x, y, z);
    const double z_hand = dot(z, h - cl);
    const double f = fill * (size / 2.0) * z_hand / radius;
    return {make_virtual(cl, R, f, h, size), make_virtual(cr, R, f, h, size), baseline, angle};
}

// rectified_crop.monocular_crop
VirtualCamera monocular_crop(const KbCamera& cam, const Vec3& h, const Vec3& up, int size, double radius, double fill) {
    const Vec3 c = camera_center(cam);
    const double z_hand = norm(h - c);
    const Vec3 z = (1.0 / z_hand) * (h - c);
    const Vec3 y = unit(-1.0 * (up - dot(up, z) * z));
    const Vec3 x = cross(y, z);
    const double f = fill * (size / 2.0) * z_hand / radius;
    return make_virtual(c, Mat3::rows(x, y, z), f, h, size);
}

// samples._rig_down
Vec3 rig_down(const Rig& rig, const Vec3& baseline_dir) {
    Vec3 forward = rig.left.R_cw.row(2) + rig.right.R_cw.row(2);
    forward = forward - dot(forward, baseline_dir) * baseline_dir;
    return cross(unit(forward), baseline_dir);
}

// samples._monocular_view
VirtualCamera monocular_view(const KbCamera& cam, const Vec3& center, const Vec3& down, const Vec3& baseline_dir,
                             int size, double radius, double fill) {
    const Vec3 view = unit(center - camera_center(cam));
    const Vec3 up = norm(cross(down, view)) > 1e-3 ? -1.0 * down : -1.0 * cross(view, baseline_dir);
    return monocular_crop(cam, center, up, size, radius, fill);
}

// photometric.robust_normalize: 2nd/98th percentiles of valid pixels -> 0/1, clipped to [-0.5, 1.5].
void robust_normalize(const uint8_t* crop, const uint8_t* valid, int n, float* out) {
    uint32_t hist[256] = {};
    uint32_t total = 0;
    for (int i = 0; i < n; ++i) if (valid[i]) { ++hist[crop[i]]; ++total; }
    if (!total) {
        for (int i = 0; i < n; ++i) ++hist[crop[i]];
        total = uint32_t(n);
    }
    auto at_rank = [&](uint32_t k) -> double {
        uint32_t acc = 0;
        for (int b = 0; b < 256; ++b) {
            acc += hist[b];
            if (acc > k) return double(float(b) / 255.0f);
        }
        return 1.0;
    };
    auto pct = [&](double p) {  // numpy "linear"
        const double idx = p / 100.0 * (total - 1);
        const uint32_t lo = uint32_t(std::floor(idx)), hi = std::min(lo + 1, total - 1);
        const double vlo = at_rank(lo);
        return lo == hi ? vlo : vlo + (at_rank(hi) - vlo) * (idx - lo);
    };
    const double lo = pct(2.0), hi = pct(98.0);
    if (hi - lo < 1e-3 * std::max(1.0, std::abs(hi))) {
        std::fill(out, out + n, 0.5f);
        return;
    }
    const double inv = 1.0 / (hi - lo);
    float lut[256];
    for (int b = 0; b < 256; ++b)
        lut[b] = float(std::clamp((double(float(b) / 255.0f) - lo) * inv, -0.5, 1.5));
    for (int i = 0; i < n; ++i) out[i] = lut[crop[i]];
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

}  // namespace

// ------------------------------------------------------------------------------------------- detector

namespace {
#if defined(__linux__) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
struct AreaSpan {
    int start, count, first, last;
};

template<int Numerator, int Denominator>
constexpr AreaSpan area_span(int dst) {
    const int begin = dst * Numerator, end = begin + Numerator;
    const int start = begin / Denominator, stop = (end + Denominator - 1) / Denominator;
    return {start, stop - start, Denominator - begin % Denominator, end - (stop - 1) * Denominator};
}

// Separable integer area resize for the Frame detector sizes. Each output
// is a weighted sum of bytes over a rational interval in each direction.
template<int Size, int XNumerator, int XDenominator, int YNumerator, int YDenominator>
void resize_frame_detector(const uint8_t* image, uint8_t* out) {
    constexpr int width = 1056;
    constexpr int divisor = XNumerator * YNumerator;
    static_assert(Size * XNumerator == width * XDenominator);
    static_assert(Size * YNumerator == 1024 * YDenominator);
    static_assert(divisor % 2 == 0);
    uint16_t columns[width];
    for (int y = 0; y < Size; ++y) {
        const AreaSpan sy = area_span<YNumerator, YDenominator>(y);
        const uint8_t* rows = image + size_t(sy.start) * width;
        for (int x = 0; x < width; x += 8) {
            if constexpr (YNumerator == 4 && YDenominator == 1) {
                const uint16x8_t a = vaddl_u8(vld1_u8(rows + x), vld1_u8(rows + width + x));
                const uint16x8_t b = vaddl_u8(vld1_u8(rows + 2 * width + x), vld1_u8(rows + 3 * width + x));
                vst1q_u16(columns + x, vaddq_u16(a, b));
            } else {
                const auto load = [&](int row) { return vmovl_u8(vld1_u8(rows + row * width + x)); };
                uint16x8_t sum = vmulq_n_u16(load(0), uint16_t(sy.first));
                for (int k = 1; k < sy.count - 1; ++k) sum = vmlaq_n_u16(sum, load(k), YDenominator);
                sum = vmlaq_n_u16(sum, load(sy.count - 1), uint16_t(sy.last));
                vst1q_u16(columns + x, sum);
            }
        }
        for (int x = 0; x < Size; ++x) {
            const AreaSpan sx = area_span<XNumerator, XDenominator>(x);
            const uint16_t* col = columns + sx.start;
            int sum = sx.first * col[0] + sx.last * col[sx.count - 1];
            for (int k = 1; k < sx.count - 1; ++k) sum += XDenominator * col[k];
            int pixel = (sum + divisor / 2) / divisor;
            if (sum % divisor == divisor / 2) {
                // At half-integers, reproduce the ARM64 float accumulation
                // of the generic resize before rounding the byte.
                const auto wx = [&](int k) {
                    return float(k == 0 ? sx.first : k == sx.count - 1 ? sx.last : XDenominator) / XNumerator;
                };
                float value = 0.0f;
                for (int row = 0; row < sy.count; ++row) {
                    const uint8_t* src = rows + row * width + sx.start;
                    float horizontal = 0.0f;
                    for (int k = 0; k < sx.count; ++k) horizontal = std::fma(wx(k), float(src[k]), horizontal);
                    const int weight = row == 0 ? sy.first : row == sy.count - 1 ? sy.last : YDenominator;
                    value = std::fma(float(weight) / YNumerator, horizontal, value);
                }
                pixel = round_u8(value);
            }
            out[size_t(y) * Size + x] = uint8_t(pixel);
        }
    }
}
#endif

// cv2.resize(view, (size, size), INTER_AREA) on uint8 (rounded), as detector.preprocess / prepare_views.
void area_resize_u8(const Image& view, int size, uint8_t* small_out) {
#if defined(__linux__) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
    if (view.width == 1056 && view.height == 1024) {
        if (size == 224) {
            resize_frame_detector<224, 33, 7, 32, 7>(view.data, small_out);
            return;
        }
        if (size == 256) {
            resize_frame_detector<256, 33, 8, 4, 1>(view.data, small_out);
            return;
        }
    }
#endif
    struct Span { int start = 0, count = 0; float w[8] = {}; };
    auto build_flat = [](int ssize, int dsize) {
        const auto tab = area_table(ssize, dsize);
        std::vector<Span> flat(dsize);
        for (int d = 0; d < dsize; ++d) {
            if (tab[d].empty() || tab[d].size() > 8) return std::vector<Span>{};
            flat[d].start = tab[d][0].first;
            flat[d].count = int(tab[d].size());
            for (size_t k = 0; k < tab[d].size(); ++k) {
                if (tab[d][k].first != flat[d].start + int(k)) return std::vector<Span>{};
                flat[d].w[k] = tab[d][k].second;
            }
        }
        return flat;
    };
    // Cache flat tables for the common (1056, 1024, 224) geometry.
    static thread_local int cached_w = 0, cached_h = 0, cached_s = 0;
    static thread_local std::vector<Span> fx, fy;
    if (view.width != cached_w || view.height != cached_h || size != cached_s) {
        fx = build_flat(view.width, size);
        fy = build_flat(view.height, size);
        cached_w = view.width; cached_h = view.height; cached_s = size;
    }
    uint8_t* small = small_out;
    std::vector<float> acc(size);
    if (!fx.empty() && !fy.empty()) {
        for (int dy = 0; dy < size; ++dy) {
            std::fill(acc.begin(), acc.end(), 0.0f);
            const Span& sy_span = fy[dy];
            for (int ky = 0; ky < sy_span.count; ++ky) {
                const uint8_t* src = view.data + size_t(sy_span.start + ky) * view.width;
                const float wy = sy_span.w[ky];
                for (int dx = 0; dx < size; ++dx) {
                    const Span& sx_span = fx[dx];
                    const uint8_t* p = src + sx_span.start;
                    float s = 0.0f;
                    switch (sx_span.count) {
                        case 4:
                            for (int kx = 0; kx < 4; ++kx) s += sx_span.w[kx] * p[kx];
                            break;
                        case 5:
                            for (int kx = 0; kx < 5; ++kx) s += sx_span.w[kx] * p[kx];
                            break;
                        case 6:
                            for (int kx = 0; kx < 6; ++kx) s += sx_span.w[kx] * p[kx];
                            break;
                        default:
                            for (int kx = 0; kx < sx_span.count; ++kx) s += sx_span.w[kx] * p[kx];
                            break;
                    }
                    acc[dx] += wy * s;
                }
            }
            uint8_t* dst = small + size_t(dy) * size;
            for (int dx = 0; dx < size; ++dx) dst[dx] = round_u8(double(acc[dx]));
        }
    } else {
        const auto tx = area_table(view.width, size), ty = area_table(view.height, size);
        std::vector<double> dacc(size);
        for (int dy = 0; dy < size; ++dy) {
            std::fill(dacc.begin(), dacc.end(), 0.0);
            for (const auto& [sy, wy] : ty[dy]) {
                const uint8_t* src = view.data + size_t(sy) * view.width;
                for (int dx = 0; dx < size; ++dx) {
                    float s = 0;
                    for (const auto& [sx, wx] : tx[dx]) s += wx * src[sx];
                    dacc[dx] += double(wy) * s;
                }
            }
            for (int dx = 0; dx < size; ++dx) small[size_t(dy) * size + dx] = round_u8(dacc[dx]);
        }
    }
}
}  // namespace

void detector_preprocess(const Image& view, int size, float* out) {
    std::vector<uint8_t> small(size_t(size) * size);
    area_resize_u8(view, size, small.data());
    // detector.standardize (float32) via 256-bin histogram
    const size_t n = small.size();
    uint32_t hist[256] = {};
    for (size_t i = 0; i < n; ++i) ++hist[small[i]];
    double mean = 0;
    for (int b = 0; b < 256; ++b) if (hist[b]) mean += double(hist[b]) * (float(b) / 255.0f);
    mean /= n;
    double var = 0;
    for (int b = 0; b < 256; ++b) if (hist[b]) { const double d = float(b) / 255.0f - mean; var += double(hist[b]) * d * d; }
    const double inv_sd = 1.0 / std::max(std::sqrt(var / n), 0.02);
    float lut[256];
    for (int b = 0; b < 256; ++b) lut[b] = float((float(b) / 255.0f - mean) * inv_sd);
    for (size_t i = 0; i < n; ++i) out[i] = lut[small[i]];
}

// detector.repdet_input: glare_safe_standardize -> pixel_unshuffle(4) -> geometry channels -> zeros.
void detector_input_repdet(const Image& view, int size, const float* geometry, float* out, bool nhwc) {
    if (size % 4) throw std::runtime_error("RepDet detector size must be a multiple of 4");
    std::vector<uint8_t> small(size_t(size) * size);
    area_resize_u8(view, size, small.data());
    const size_t n = small.size();
    uint32_t hist[256] = {};
    for (size_t i = 0; i < n; ++i) ++hist[small[i]];
    // Unsaturated pixels: x < 245/255 (uint8 < 245); all pixels when fewer than 20% are unsaturated.
    size_t ok = 0;
    for (int b = 0; b < 245; ++b) ok += hist[b];
    const int top = double(ok) / double(n) >= 0.2 ? 245 : 256;
    size_t count = 0;
    double mean = 0;
    for (int b = 0; b < top; ++b) if (hist[b]) { mean += double(hist[b]) * (float(b) / 255.0f); count += hist[b]; }
    mean /= double(count);
    double var = 0;
    for (int b = 0; b < top; ++b) if (hist[b]) { const double d = float(b) / 255.0f - mean; var += double(hist[b]) * d * d; }
    const double inv_sd = 1.0 / std::max(std::sqrt(var / double(count)), 0.02);
    float lut[256];
    for (int b = 0; b < 256; ++b) lut[b] = float(std::clamp((float(b) / 255.0f - mean) * inv_sd, -4.0, 4.0));
    const int g = size / 4;
    const size_t plane = size_t(g) * g;
    if (nhwc) {
        for (int y = 0; y < g; ++y) {
            const uint8_t* rows = small.data() + size_t(4 * y) * size;
            for (int x = 0; x < g; ++x) {
                const size_t pixel = size_t(y) * g + x;
                float* dst = out + pixel * kRepDetInChannels;
                for (int dy = 0; dy < 4; ++dy)
                    for (int dx = 0; dx < 4; ++dx)
                        dst[dy * 4 + dx] = lut[rows[dy * size + 4 * x + dx]];
                if (geometry)
                    std::copy_n(geometry + pixel * kRepDetGeomChannels, kRepDetGeomChannels, dst + 16);
                else
                    std::fill_n(dst + 16, kRepDetGeomChannels, 0.0f);
                std::fill(dst + 16 + kRepDetGeomChannels, dst + kRepDetInChannels, 0.0f);
            }
        }
        return;
    }
    std::fill(out, out + kRepDetInChannels * plane, 0.0f);
    // channel i*4 + j holds pixel (4y + i, 4x + j) (torch pixel_unshuffle order)
    for (int y = 0; y < g; ++y)
        for (int i = 0; i < 4; ++i) {
            const uint8_t* row = small.data() + size_t(4 * y + i) * size;
            for (int x = 0; x < g; ++x)
                for (int j = 0; j < 4; ++j) out[size_t(i * 4 + j) * plane + size_t(y) * g + x] = lut[row[4 * x + j]];
        }
    if (geometry) std::copy(geometry, geometry + kRepDetGeomChannels * plane, out + 16 * plane);
}

// detector.geometry_maps, Kannala-Brandt branch (_kb_theta with a monotonic lookup up to lens_theta_limit).
std::vector<float> detector_geometry(const KbCamera& cam, int image_w, int image_h, int grid, bool nhwc) {
    const double W = image_w, H = image_h;
    const auto& k = cam.k;
    auto distorted = [&](double t) { const double t2 = t * t; return t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))); };
    // CameraCalibration.lens_theta_limit: first falling step of r(theta) on linspace(0, pi, 4096).
    double limit = kPi;
    for (int i = 0; i + 1 < 4096; ++i) {
        const double a = kPi * i / 4095.0, b = kPi * (i + 1) / 4095.0;
        if (distorted(b) - distorted(a) < 0) { limit = a; break; }
    }
    constexpr int kTable = 8192;
    std::vector<double> tt(kTable), table(kTable);
    for (int i = 0; i < kTable; ++i) { tt[i] = limit * i / (kTable - 1.0); table[i] = distorted(tt[i]); }
    auto interp = [&](double r) {  // np.interp(r, table, tt): clamps outside
        if (r <= table[0]) return tt[0];
        if (r >= table.back()) return tt.back();
        const size_t hi = size_t(std::upper_bound(table.begin(), table.end(), r) - table.begin());
        const size_t lo = hi - 1;
        const double f = (r - table[lo]) / (table[hi] - table[lo]);
        return tt[lo] + f * (tt[hi] - tt[lo]);
    };
    const size_t plane = size_t(grid) * grid;
    std::vector<float> maps(kRepDetGeomChannels * plane);
    for (int gy = 0; gy < grid; ++gy)
        for (int gx = 0; gx < grid; ++gx) {
            const double u = (gx + 0.5) / grid * W - 0.5, v = (gy + 0.5) / grid * H - 0.5;
            const double du = u - cam.cx, dv = v - cam.cy;
            const double mx = du / cam.fx, my = dv / cam.fy;  // no skew in the Frame calibration
            const double rd = std::hypot(mx, my);
            const double theta = interp(rd);
            const double t2 = theta * theta;
            const double drd = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
            double scale_r = 1.0 / std::max(drd, 1e-6);
            scale_r = rd > table.back() ? 4.0 : std::clamp(scale_r, 0.0, 4.0);
            const double ux = rd > 1e-12 ? mx / std::max(rd, 1e-12) : 1.0, uy = rd > 1e-12 ? my / std::max(rd, 1e-12) : 0.0;
            const double un = du / (W / 2), vn = dv / (H / 2);
            const double vals[kRepDetGeomChannels] = {un, vn, std::hypot(un, vn), theta / (kPi / 2), scale_r,
                                                      std::sin(theta) * ux, std::sin(theta) * uy, std::cos(theta)};
            const size_t pixel = size_t(gy) * grid + gx;
            for (int c = 0; c < kRepDetGeomChannels; ++c) {
                const size_t offset = nhwc ? pixel * kRepDetGeomChannels + c : c * plane + pixel;
                maps[offset] = std::isfinite(vals[c]) ? float(vals[c]) : 0.0f;
            }
        }
    return maps;
}

// detector._decode_shared
std::vector<Detection> decode_view_shared(const float* maps, int h, int w, int image_w, int image_h, double threshold,
                                          int top_k, double merge_fraction) {
    std::vector<Detection> kept;
    if (top_k <= 0) return kept;
    const size_t plane = size_t(h) * w;
    std::vector<float> heat(plane);
    for (size_t i = 0; i < plane; ++i)
        heat[i] = 1.0f / (1.0f + std::exp(-std::clamp(maps[i], -80.0f, 80.0f)));
    std::vector<int> cells;
    for (size_t i = 0; i < plane; ++i) if (heat[i] >= threshold) cells.push_back(int(i));
    std::stable_sort(cells.begin(), cells.end(), [&](int a, int b) { return heat[a] > heat[b]; });
    auto is_max = [&](int i, int j) {
        const float v = heat[size_t(i) * w + j];
        for (int di = -1; di <= 1; ++di)
            for (int dj = -1; dj <= 1; ++dj) {
                const int a = i + di, b = j + dj;
                if (a < 0 || b < 0 || a >= h || b >= w) continue;  // padding -1 never exceeds a sigmoid
                if (heat[size_t(a) * w + b] > v) return false;
            }
        return true;
    };
    const double norm_wh = std::sqrt(double(image_w) * image_h);
    std::vector<std::pair<int, int>> kept_cells;
    for (int cell : cells) {
        const int i = cell / w, j = cell % w;
        const float dx = maps[plane + cell], dy = maps[2 * plane + cell];
        const float log_r = maps[3 * plane + cell], log_z = maps[4 * plane + cell];
        if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(log_r) || !std::isfinite(log_z)) continue;
        Detection det;
        det.side = -1;
        det.score = heat[cell];
        det.u = (j + double(dx)) * image_w / w - 0.5;
        det.v = (i + double(dy)) * image_h / h - 0.5;
        det.radius_px = std::exp(std::clamp(double(log_r), -12.0, 2.0)) * norm_wh;
        det.distance_m = std::exp(std::clamp(double(log_z), -12.0, 2.0));
        if (!is_max(i, j)) {
            // Keep an adjacent shoulder only when its distance supports a separate hand.
            bool separate = false;
            for (size_t q = 0; q < kept.size() && !separate; ++q)
                separate = std::abs(i - kept_cells[q].first) <= 1 && std::abs(j - kept_cells[q].second) <= 1 &&
                           std::abs(std::log(det.distance_m / kept[q].distance_m)) >= 0.20;
            if (!separate) continue;
        }
        bool merged = false;
        for (const auto& k : kept)
            if (std::hypot(det.u - k.u, det.v - k.v) < merge_fraction * std::max(det.radius_px, k.radius_px) &&
                std::abs(std::log(det.distance_m / k.distance_m)) < 0.20) { merged = true; break; }
        if (merged) continue;
        kept.push_back(det);
        kept_cells.push_back({i, j});
        if (int(kept.size()) >= top_k) break;
    }
    return kept;
}

// detector.decode_view
std::vector<Detection> decode_view(const float* maps, int h, int w, int image_w, int image_h, double threshold,
                                   int top_k, double merge_fraction, double cross_side_merge_fraction) {
    const double norm_wh = std::sqrt(double(image_w) * image_h);
    std::vector<Detection> found;
    const size_t plane = size_t(h) * w;
    std::vector<double> heat(plane);
    for (int side = 0; side < 2; ++side) {
        for (size_t i = 0; i < plane; ++i) heat[i] = sigmoid(maps[side * plane + i]);
        std::vector<int> peaks;
        for (int i = 0; i < h; ++i)
            for (int j = 0; j < w; ++j) {
                const double v = heat[size_t(i) * w + j];
                bool peak = true;
                for (int di = -1; di <= 1 && peak; ++di)
                    for (int dj = -1; dj <= 1; ++dj) {
                        const int a = i + di, b = j + dj;
                        const double n = (a < 0 || b < 0 || a >= h || b >= w) ? -1.0 : heat[size_t(a) * w + b];
                        if (n > v) { peak = false; break; }
                    }
                if (peak) peaks.push_back(i * w + j);
            }
        std::stable_sort(peaks.begin(), peaks.end(), [&](int a, int b) { return heat[a] > heat[b]; });
        for (int k = 0; k < std::min<int>(top_k, peaks.size()); ++k) {
            const int idx = peaks[k], i = idx / w, j = idx % w;
            const double score = heat[idx];
            if (score < threshold) break;
            const float* r = maps + (2 + 4 * side) * plane + idx;
            const double xn = (j + r[0]) / w, yn = (i + r[plane]) / h;
            found.push_back({side, score, xn * image_w - 0.5, yn * image_h - 0.5,
                             std::exp(double(r[2 * plane])) * norm_wh, std::exp(double(r[3 * plane]))});
        }
    }
    std::stable_sort(found.begin(), found.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> kept;
    for (const auto& d : found) {
        bool ok = true;
        for (const auto& k : kept) {
            const double mf = d.side == k.side ? merge_fraction : cross_side_merge_fraction;
            if (std::hypot(d.u - k.u, d.v - k.v) < mf * std::max(d.radius_px, k.radius_px)) { ok = false; break; }
        }
        if (ok) kept.push_back(d);
    }
    return kept;
}

// detector.seed_hands
std::vector<Seed> seed_hands(const std::array<std::vector<Detection>, 2>& detections, const Rig& rig,
                             const SeedConfig& cfg) {
    const KbCamera* cams[2] = {&rig.left, &rig.right};
    bool agnostic = false;
    for (const auto& view : detections) for (const auto& d : view) agnostic = agnostic || !d.side_known();
    std::array<std::vector<std::pair<Vec3, Vec3>>, 2> rays;
    for (int v = 0; v < 2; ++v)
        for (const auto& d : detections[v]) {
            const Vec3 dir = unit(cams[v]->R_cw.tmul(cams[v]->unproject({d.u, d.v})));
            rays[v].push_back({cams[v]->center(), dir});
        }
    struct Cand { double cost; int i, j; double gap; Vec3 mid; };
    std::vector<Cand> cands;
    for (size_t i = 0; i < detections[0].size(); ++i)
        for (size_t j = 0; j < detections[1].size(); ++j) {
            const auto& [c1, d1] = rays[0][i];
            const auto& [c2, d2] = rays[1][j];
            const Vec3 w0 = c1 - c2;
            const double b = dot(d1, d2), d = dot(d1, w0), e = dot(d2, w0), denom = 1.0 - b * b;
            if (denom < 1e-9) continue;
            const double s = (b * e - d) / denom, t = (e - b * d) / denom;
            const Vec3 p1 = c1 + s * d1, p2 = c2 + t * d2;
            const double gap = norm(p1 - p2);
            const Vec3 mid = 0.5 * (p1 + p2);
            {
                static const bool trace = std::getenv("NIRHANDS_TRACE_SEEDS") != nullptr;
                if (trace) {
                    const auto& a = detections[0][i];
                    const auto& bb = detections[1][j];
                    std::fprintf(stderr, "[pair] L%zu(%.0f,%.0f s%.2f %c d%.2f) R%zu(%.0f,%.0f s%.2f %c d%.2f) gap %.3f s %.2f t %.2f\n",
                                 i, a.u, a.v, a.score, a.side ? 'R' : 'L', a.distance_m, j, bb.u, bb.v, bb.score,
                                 bb.side ? 'R' : 'L', bb.distance_m, gap, s, t);
                }
            }
            if (!(cfg.depth_lo <= s && s <= cfg.depth_hi && cfg.depth_lo <= t && t <= cfg.depth_hi) || gap > cfg.max_ray_gap_m)
                continue;
            const auto& a = detections[0][i];
            const auto& bb = detections[1][j];
            if (std::abs(s - a.distance_m) > cfg.max_distance_ratio * a.distance_m ||
                std::abs(t - bb.distance_m) > cfg.max_distance_ratio * bb.distance_m)
                continue;
            const double cost = agnostic ? gap + cfg.agnostic_score_cost_m * (1.0 - std::min(a.score, bb.score))
                                         : gap + (a.side != bb.side ? cfg.side_mismatch_cost_m : 0.0);
            cands.push_back({cost, int(i), int(j), gap, mid});
        }
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.cost != b.cost ? a.cost < b.cost : (a.i != b.i ? a.i < b.i : a.j < b.j);
    });
    const double same_views_dedupe = agnostic ? std::min(cfg.dedupe_m, 0.025) : cfg.dedupe_m;
    if (agnostic) {
        // Up to four candidates per view: evaluate every disjoint pairing (itertools.combinations order) so an early
        // greedy match cannot block both hands; take the largest viable count, then the lowest total cost.
        const int n_max = std::min<int>({cfg.max_hands, int(detections[0].size()), int(detections[1].size())});
        for (int n = n_max; n > 0; --n) {
            std::vector<int> idx(n), best;
            double best_cost = std::numeric_limits<double>::infinity();
            const int m = int(cands.size());
            if (n > m) continue;
            for (int q = 0; q < n; ++q) idx[q] = q;
            while (true) {
                bool ok = true;
                double total = 0;
                for (int a = 0; a < n && ok; ++a) {
                    total += cands[idx[a]].cost;
                    for (int b = a + 1; b < n && ok; ++b) {
                        const Cand &ca = cands[idx[a]], &cb = cands[idx[b]];
                        ok = ca.i != cb.i && ca.j != cb.j && norm(ca.mid - cb.mid) > std::min(cfg.dedupe_m, 0.025);
                    }
                }
                if (ok && total < best_cost) { best_cost = total; best = idx; }
                int q = n - 1;
                while (q >= 0 && idx[q] == m - n + q) --q;
                if (q < 0) break;
                ++idx[q];
                for (int r = q + 1; r < n; ++r) idx[r] = idx[r - 1] + 1;
            }
            if (!best.empty()) {
                std::vector<Cand> chosen;
                for (int q : best) chosen.push_back(cands[q]);
                cands = std::move(chosen);
                break;
            }
        }
    }
    std::vector<bool> used0(detections[0].size()), used1(detections[1].size());
    std::vector<Seed> seeds;
    for (const auto& c : cands) {
        if (used0[c.i] || used1[c.j]) continue;
        used0[c.i] = used1[c.j] = true;
        const auto& a = detections[0][c.i];
        const auto& b = detections[1][c.j];
        if (agnostic) {
            seeds.push_back({c.mid, false, (a.score + b.score) / 2, {0, 1}, {a, b}, c.gap, false});
            continue;
        }
        double side_score[2] = {0, 0};
        side_score[a.side] += a.score;
        side_score[b.side] += b.score;
        seeds.push_back({c.mid, side_score[1] > side_score[0], (a.score + b.score) / 2, {0, 1}, {a, b}, c.gap});
    }
    for (int v = 0; v < 2; ++v) {
        const auto& used = v == 0 ? used0 : used1;
        for (size_t k = 0; k < detections[v].size(); ++k) {
            const auto& d = detections[v][k];
            if (used[k] || d.score < cfg.single_view_threshold) continue;
            if (agnostic && !(cfg.depth_lo <= d.distance_m && d.distance_m <= cfg.depth_hi)) continue;
            const auto& [c, dir] = rays[v][k];
            seeds.push_back({c + d.distance_m * dir, d.is_right(), d.score, {v}, {d}, NAN, d.side_known()});
        }
    }
    std::stable_sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) {
        return a.views.size() != b.views.size() ? a.views.size() > b.views.size() : a.score > b.score;
    });
    std::vector<Seed> kept;
    for (const auto& s : seeds) {
        bool ok = true;
        for (const auto& k : kept)
            if (norm(s.center - k.center) <= (s.views == k.views ? same_views_dedupe : cfg.dedupe_m)) { ok = false; break; }
        if (ok) kept.push_back(s);
    }
    // Legacy seeds are ranked by score; class-agnostic seeds keep stereo first (detector.seed_hands).
    if (!agnostic)
        std::stable_sort(kept.begin(), kept.end(), [](const Seed& a, const Seed& b) { return a.score > b.score; });
    if (int(kept.size()) > cfg.max_hands) kept.resize(cfg.max_hands);
    return kept;
}

// ------------------------------------------------------------------------------------------- crops

// VirtualCamera.resample: bilinear with zero border and the valid mask
// (inside the image and within 95 degrees of the optical axis).
void resample(const VirtualCamera& v, const Image& image, const KbCamera& camera, uint8_t* crop, uint8_t* valid) {
    const double min_z = std::cos(95.0 * kPi / 180.0);
    // At the 95-degree limit, z / radial equals cot(95 degrees).
    const double min_z_per_radial = min_z / std::sqrt(1.0 - min_z * min_z);
    const int S = v.size, W = image.width, H = image.height;
    const double inv_f = 1.0 / v.f;
    const Vec3 col_x = inv_f * (camera.R_cw * v.R.row(0));
    const Vec3 col_y = inv_f * (camera.R_cw * v.R.row(1));
    const Vec3 base = camera.R_cw * v.R.row(2) + v.offset[0] * col_x + v.offset[1] * col_y;
    const uint8_t* img = image.data;
    for (int r = 0; r < S; ++r) {
        const Vec3 row_base = base + double(r) * col_y;
        uint8_t* crop_row = crop + size_t(r) * S;
        uint8_t* valid_row = valid + size_t(r) * S;
        for (int c = 0; c < S; ++c) {
            const Vec3 raw = row_base + double(c) * col_x;
            // Kannala–Brandt projection is invariant to positive ray scaling.
            const double radial = std::sqrt(raw[0] * raw[0] + raw[1] * raw[1]);
            const double z = raw[2];
            Vec2 px;
            bool in_cone;
            if (radial > 1e-7 && radial < 1e4 && std::abs(z) < 1e4) {
                const double theta = z > 0.0 ? std::atan(radial / z) : std::atan2(radial, z);
                const double scale = camera.distort(theta) / radial;
                px = {camera.fx * raw[0] * scale + camera.cx,
                      camera.fy * raw[1] * scale + camera.cy};
                in_cone = z > min_z_per_radial * radial;
            } else {
                // Preserve the normalized projector's optical-axis threshold and
                // degenerate-ray handling outside the usual crop range.
                const Vec3 ray = (1.0 / norm(raw)) * raw;
                px = camera.project_camera(ray);
                in_cone = ray[2] > min_z;
            }
            const float fx = float(px[0]), fy = float(px[1]);
            const bool inside = px[0] >= 0 && px[0] <= W - 1 && px[1] >= 0 && px[1] <= H - 1;
            valid_row[c] = inside && in_cone;
            // Beyond one pixel from the image all four bilinear weights read the zero border.
            if (!(fx > -1.0f && fx < float(W) && fy > -1.0f && fy < float(H))) {
                crop_row[c] = 0;
                continue;
            }
            const int x0 = int(fx) - (fx < 0.0f);
            const int y0 = int(fy) - (fy < 0.0f);
            const float ax = fx - float(x0), ay = fy - float(y0);
            if (x0 >= 0 && y0 >= 0 && x0 + 1 < W && y0 + 1 < H) {
                const uint8_t* p0 = img + size_t(y0) * W + x0;
                const uint8_t* p1 = p0 + W;
                const float top = float(p0[0]) + ax * float(int(p0[1]) - int(p0[0]));
                const float bot = float(p1[0]) + ax * float(int(p1[1]) - int(p1[0]));
                crop_row[c] = round_bilinear_u8(top + ay * (bot - top));
            } else {
                auto px_at = [&](int x, int y) -> float {
                    return (x < 0 || y < 0 || x >= W || y >= H) ? 0.0f : float(img[size_t(y) * W + x]);
                };
                const float top = px_at(x0, y0) + ax * (px_at(x0 + 1, y0) - px_at(x0, y0));
                const float bot = px_at(x0, y0 + 1) + ax * (px_at(x0 + 1, y0 + 1) - px_at(x0, y0 + 1));
                crop_row[c] = round_bilinear_u8(top + ay * (bot - top));
            }
        }
    }
}

// samples.build_sample (inference part: crops, network input and decode geometry).
Sample build_sample(const std::array<Image, 2>& images, const Rig& rig, const Vec3& center, bool is_right, int size,
                    double radius, double fill, Sample* opposite) {
    constexpr double min_valid = 0.5, min_angle = 20.0;
    const KbCamera* cams[2] = {&rig.left, &rig.right};
    const StereoPair pair = stereo_crop_pair(rig, center, size, radius, fill);
    const VirtualCamera virtuals[2] = {pair.left, pair.right};
    const size_t n = size_t(size) * size;
    std::vector<uint8_t> s_crop[2], s_valid[2], m_crop[2], m_valid[2];
    VirtualCamera m_cams[2];
    const Vec3 baseline_dir = (1.0 / pair.baseline_m) * (pair.right.center - pair.left.center);
    const Vec3 down = rig_down(rig, baseline_dir);
    double rect_frac[2] = {0, 0}, mono_frac[2] = {0, 0};
    bool have_mono[2] = {false, false};
    auto crop_eye = [&](int i) {
        s_crop[i].resize(n); s_valid[i].resize(n);
        resample(virtuals[i], images[i], *cams[i], s_crop[i].data(), s_valid[i].data());
        int sum = 0;
        for (size_t k = 0; k < n; ++k) sum += s_valid[i][k];
        rect_frac[i] = double(sum) / n;
    };
    auto right_crop = std::async(std::launch::async, crop_eye, 1);
    crop_eye(0);
    right_crop.get();
    auto ensure_mono = [&](int i) {
        if (have_mono[i]) return;
        m_crop[i].resize(n); m_valid[i].resize(n);
        m_cams[i] = monocular_view(*cams[i], center, down, baseline_dir, size, radius, fill);
        resample(m_cams[i], images[i], *cams[i], m_crop[i].data(), m_valid[i].data());
        int sum = 0;
        for (size_t k = 0; k < n; ++k) sum += m_valid[i][k];
        mono_frac[i] = double(sum) / n;
        have_mono[i] = true;
    };
    bool both = pair.baseline_angle_deg >= min_angle && rect_frac[0] >= min_valid && rect_frac[1] >= min_valid;
    if (both) {
        // Only check mono_frac near the border; squarely-visible stereo crops always satisfy mono_frac >= 0.5.
        for (int i = 0; i < 2; ++i) {
            if (rect_frac[i] < 0.75) {
                ensure_mono(i);
                if (mono_frac[i] < min_valid) both = false;
            }
        }
    }
    const bool stereo = both;
    if (!stereo) { ensure_mono(0); ensure_mono(1); }
    const double* frac = stereo ? rect_frac : mono_frac;
    // samples.off_axis_angle / OFF_AXIS_SCALE_RAD for the real cameras feeding the two slots.
    auto off_axis = [&](const KbCamera& cam) {
        const double c = std::max(-1.0, std::min(1.0, dot(unit(center - camera_center(cam)), cam.R_cw.row(2))));
        return std::acos(c) / (0.5 * 3.14159265358979323846);
    };
    auto describe = [&](Sample& sample, bool right) {
        const int preferred = right ? 1 : 0;
        const int primary = frac[preferred] < min_valid && frac[1 - preferred] >= min_valid ? 1 - preferred : preferred;
        sample.input.resize(2 * n);
        sample.second_valid = stereo;
        Geometry& g = sample.geometry;
        g.baseline_m = pair.baseline_m;
        g.primary_view = primary;
        g.mirrored = right;
        g.stereo = stereo;
        g.off_axis[0] = off_axis(*cams[primary]);
        g.off_axis[1] = stereo ? off_axis(*cams[1 - primary]) : 0.0;
        g.camera = stereo ? virtuals[primary] : m_cams[primary];
        g.center_depth_m = stereo ? pair.left.depth(center) : g.camera.depth(center);
    };
    const int views = stereo ? 2 : 1;
    const auto& crops = stereo ? s_crop : m_crop;
    const auto& masks = stereo ? s_valid : m_valid;
    auto fill_view = [&](int view, bool mirrored, float* dst) {
        robust_normalize(crops[view].data(), masks[view].data(), int(n), dst);
        if (mirrored)
            for (int y = 0; y < size; ++y)
                std::reverse(dst + size_t(y) * size, dst + size_t(y + 1) * size);
    };
    auto fill_sample = [&](Sample& sample) {
        for (int k = 0; k < views; ++k) {
            const int view = sample.geometry.primary_view ^ k;
            fill_view(view, sample.geometry.mirrored, sample.input.data() + size_t(k) * n);
        }
    };
    Sample out;
    describe(out, is_right);
    fill_sample(out);
    if (opposite) {
        *opposite = Sample{};
        describe(*opposite, !is_right);
        const int swap = out.geometry.primary_view ^ opposite->geometry.primary_view;
        // Each view's histogram is invariant to reflection. A mono retry
        // that changes cameras still needs its own normalization.
        if (stereo || !swap) {
            for (int k = 0; k < views; ++k) {
                const float* src = out.input.data() + size_t(k ^ swap) * n;
                float* dst = opposite->input.data() + size_t(k) * n;
                for (int y = 0; y < size; ++y)
                    std::reverse_copy(src + size_t(y) * size, src + size_t(y + 1) * size, dst + size_t(y) * size);
            }
        } else {
            fill_sample(*opposite);
        }
    }
    return out;
}

// samples.decode_prediction
Joints decode_prediction(const Geometry& g, const float* keypoints, const float* disparity) {
    const VirtualCamera& cam = g.camera;
    const double size = cam.size;
    Joints out{};
    for (int j = 0; j < kJoints; ++j) {
        double pu = double(keypoints[2 * j]) * (size / 2) + size / 2;
        const double pv = double(keypoints[2 * j + 1]) * (size / 2) + size / 2;
        if (g.mirrored) pu = (size - 1) - pu;
        const double dc = double(disparity[j]) * size / 8.0;
        const double z = 1.0 / (dc / (cam.f * g.baseline_m) + 1.0 / g.center_depth_m);
        const Vec3 p{(pu + cam.offset[0]) * z / cam.f, (pv + cam.offset[1]) * z / cam.f, z};
        out[j] = cam.R.tmul(p) + cam.center;
    }
    return out;
}

}  // namespace nirhands
