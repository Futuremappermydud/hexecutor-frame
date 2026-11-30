#include <cstdio>
#include <cstdlib>
// Detector pre/post-processing, stereo seeding, keypoint crops and decode: ports of
// stereo_nir_hands nirhands/training/detector.py, samples.py, adapter/rectified_crop.py and
// adapter/photometric.py. Comments name the Python function each block mirrors.
#include "nirhands/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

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

void detector_preprocess(const Image& view, int size, float* out) {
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
    std::vector<uint8_t> small(size_t(size) * size);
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
                    for (int kx = 0; kx < sx_span.count; ++kx) s += sx_span.w[kx] * p[kx];
                    acc[dx] += wy * s;
                }
            }
            uint8_t* dst = small.data() + size_t(dy) * size;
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
            cands.push_back({gap + (a.side != bb.side ? cfg.side_mismatch_cost_m : 0.0), int(i), int(j), gap, mid});
        }
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.cost != b.cost ? a.cost < b.cost : (a.i != b.i ? a.i < b.i : a.j < b.j);
    });
    std::vector<bool> used0(detections[0].size()), used1(detections[1].size());
    std::vector<Seed> seeds;
    for (const auto& c : cands) {
        if (used0[c.i] || used1[c.j]) continue;
        used0[c.i] = used1[c.j] = true;
        const auto& a = detections[0][c.i];
        const auto& b = detections[1][c.j];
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
            const auto& [c, dir] = rays[v][k];
            seeds.push_back({c + d.distance_m * dir, d.is_right(), d.score, {v}, {d}, NAN});
        }
    }
    std::stable_sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) {
        return a.views.size() != b.views.size() ? a.views.size() > b.views.size() : a.score > b.score;
    });
    std::vector<Seed> kept;
    for (const auto& s : seeds) {
        bool ok = true;
        for (const auto& k : kept) if (norm(s.center - k.center) <= cfg.dedupe_m) { ok = false; break; }
        if (ok) kept.push_back(s);
    }
    std::stable_sort(kept.begin(), kept.end(), [](const Seed& a, const Seed& b) { return a.score > b.score; });
    if (int(kept.size()) > cfg.max_hands) kept.resize(cfg.max_hands);
    return kept;
}

// ------------------------------------------------------------------------------------------- crops

// VirtualCamera.resample: bilinear (OpenCV remap, 1/32-pixel fixed point, zero border) and the valid mask
// (inside the image and within 95 degrees of the optical axis).
void resample(const VirtualCamera& v, const Image& image, const KbCamera& camera, uint8_t* crop, uint8_t* valid) {
    const double min_z = std::cos(95.0 * kPi / 180.0);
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
            const double inv_n = 1.0 / norm(raw);
            const Vec3 cd{raw[0] * inv_n, raw[1] * inv_n, raw[2] * inv_n};
            const Vec2 px = camera.project_camera(cd);
            const float fx = float(px[0]), fy = float(px[1]);
            const bool inside = px[0] >= 0 && px[0] <= W - 1 && px[1] >= 0 && px[1] <= H - 1;
            valid_row[c] = inside && cd[2] > min_z;
            if (!std::isfinite(fx) || !std::isfinite(fy) || std::abs(fx) > 1e6f || std::abs(fy) > 1e6f) { crop_row[c] = 0; continue; }
            const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
            const float ax = fx - float(x0), ay = fy - float(y0);
            if (x0 >= 0 && y0 >= 0 && x0 + 1 < W && y0 + 1 < H) {
                const uint8_t* p0 = img + size_t(y0) * W + x0;
                const uint8_t* p1 = p0 + W;
                const float top = float(p0[0]) + ax * float(int(p0[1]) - int(p0[0]));
                const float bot = float(p1[0]) + ax * float(int(p1[1]) - int(p1[0]));
                crop_row[c] = round_u8(double(top + ay * (bot - top)));
            } else {
                auto px_at = [&](int x, int y) -> float {
                    return (x < 0 || y < 0 || x >= W || y >= H) ? 0.0f : float(img[size_t(y) * W + x]);
                };
                const float top = px_at(x0, y0) + ax * (px_at(x0 + 1, y0) - px_at(x0, y0));
                const float bot = px_at(x0, y0 + 1) + ax * (px_at(x0 + 1, y0 + 1) - px_at(x0, y0 + 1));
                crop_row[c] = round_u8(double(top + ay * (bot - top)));
            }
        }
    }
}

// samples.build_sample (inference part: crops, network input and decode geometry).
Sample build_sample(const std::array<Image, 2>& images, const Rig& rig, const Vec3& center, bool is_right, int size,
                    double radius, double fill) {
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
    for (int i = 0; i < 2; ++i) {
        s_crop[i].resize(n); s_valid[i].resize(n);
        resample(virtuals[i], images[i], *cams[i], s_crop[i].data(), s_valid[i].data());
        int sum = 0;
        for (size_t k = 0; k < n; ++k) sum += s_valid[i][k];
        rect_frac[i] = double(sum) / n;
    }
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
    int order[2] = {is_right ? 1 : 0, is_right ? 0 : 1};
    const double* frac = stereo ? rect_frac : mono_frac;
    if (frac[order[0]] < min_valid && frac[order[1]] >= min_valid) std::swap(order[0], order[1]);
    // samples.off_axis_angle / OFF_AXIS_SCALE_RAD for the real cameras feeding the two slots.
    auto off_axis = [&](const KbCamera& cam) {
        const double c = std::max(-1.0, std::min(1.0, dot(unit(center - camera_center(cam)), cam.R_cw.row(2))));
        return std::acos(c) / (0.5 * 3.14159265358979323846);
    };
    auto mirror = [&](std::vector<uint8_t>& a) {
        for (int r = 0; r < size; ++r) std::reverse(a.begin() + size_t(r) * size, a.begin() + size_t(r + 1) * size);
    };
    Sample out;
    out.input.assign(2 * n, 0.0f);
    out.second_valid = stereo;
    Geometry& g = out.geometry;
    g.baseline_m = pair.baseline_m;
    g.primary_view = order[0];
    g.mirrored = is_right;
    g.stereo = stereo;
    g.off_axis[0] = off_axis(*cams[order[0]]);
    g.off_axis[1] = stereo ? off_axis(*cams[order[1]]) : 0.0;
    if (stereo) {
        if (is_right) for (int i = 0; i < 2; ++i) { mirror(s_crop[i]); mirror(s_valid[i]); }
        g.camera = virtuals[order[0]];
        g.center_depth_m = pair.left.depth(center);
        robust_normalize(s_crop[order[0]].data(), s_valid[order[0]].data(), int(n), out.input.data());
        robust_normalize(s_crop[order[1]].data(), s_valid[order[1]].data(), int(n), out.input.data() + n);
    } else {
        if (is_right) { mirror(m_crop[order[0]]); mirror(m_valid[order[0]]); }
        g.camera = m_cams[order[0]];
        g.center_depth_m = g.camera.depth(center);
        robust_normalize(m_crop[order[0]].data(), m_valid[order[0]].data(), int(n), out.input.data());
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
