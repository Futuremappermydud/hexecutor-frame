#include "ir_dot_correct.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <stdexcept>

namespace FrameSpatial {
namespace {
constexpr int W = 256, H = 320, HW = 2 * W, HH = 2 * H;
constexpr int kSearch = 3;     // 2x pixels each way; the dot grid repeats every ~7
constexpr int kWindow = 6;     // matching window radius, 2x pixels
constexpr int kTile = 32, kStride = 16;
constexpr int kPasses = 2;
constexpr float kInlierPx = 0.35f;
constexpr float kNone = -1.f;

// Mean over a (2r+1)^2 window, edges clamped to the window that exists.
void boxMean(const std::vector<float>& in, std::vector<float>& out, int width, int height, int r) {
    std::vector<float> rows(in.size());
    out.resize(in.size());
#pragma omp parallel for schedule(static) num_threads(4)
    for (int y = 0; y < height; ++y) {
        const float* src = &in[size_t(y) * width];
        double sum = 0;
        for (int x = 0; x < std::min(r, width); ++x) sum += src[x];
        for (int x = 0; x < width; ++x) {
            if (x + r < width) sum += src[x + r];
            if (x - r - 1 >= 0) sum -= src[x - r - 1];
            rows[size_t(y) * width + x] = float(sum / (std::min(width - 1, x + r) - std::max(0, x - r) + 1));
        }
    }
    std::vector<double> sum(width, 0);
    for (int y = 0; y < std::min(r, height); ++y)
        for (int x = 0; x < width; ++x) sum[x] += rows[size_t(y) * width + x];
    for (int y = 0; y < height; ++y) {
        const int count = std::min(height - 1, y + r) - std::max(0, y - r) + 1;
        for (int x = 0; x < width; ++x) {
            if (y + r < height) sum[x] += rows[size_t(y + r) * width + x];
            if (y - r - 1 >= 0) sum[x] -= rows[size_t(y - r - 1) * width + x];
            out[size_t(y) * width + x] = float(sum[x] / count);
        }
    }
}

std::vector<float> highPass(const std::vector<uint8_t>& image) {
    std::vector<float> in(image.begin(), image.end()), blur, again;
    boxMean(in, blur, HW, HH, 3);
    boxMean(blur, again, HW, HH, 3);
    for (size_t i = 0; i < in.size(); ++i) in[i] -= again[i];
    return in;
}

std::vector<float> median5(const std::vector<float>& in) {
    std::vector<float> out(in.size());
#pragma omp parallel for schedule(static) num_threads(4)
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            std::array<float, 25> v;
            int n = 0;
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx)
                    v[n++] = in[size_t(std::clamp(y + dy, 0, H - 1)) * W + std::clamp(x + dx, 0, W - 1)];
            std::nth_element(v.begin(), v.begin() + 12, v.end());
            out[size_t(y) * W + x] = v[12];
        }
    return out;
}

// Dot disparity (model pixels, offset removed) on the model grid, kNone where unsure.
std::vector<float> matchDots(const std::vector<uint8_t>& left, const std::vector<uint8_t>& right,
                             const std::vector<float>& l, const std::vector<float>& r,
                             const std::vector<float>& prior, float offsetPx) {
    const size_t n = size_t(HW) * HH;
    std::vector<float> shift(n);  // prior in 2x pixels, bilinear between model pixels
    for (int y = 0; y < HH; ++y) {
        const float my = std::clamp((y - .5f) * .5f, 0.f, H - 1.f);
        const int y0 = int(my), y1 = std::min(y0 + 1, H - 1);
        for (int x = 0; x < HW; ++x) {
            const float mx = std::clamp((x - .5f) * .5f, 0.f, W - 1.f);
            const int x0 = int(mx), x1 = std::min(x0 + 1, W - 1);
            const float a = mx - x0, b = my - y0;
            shift[size_t(y) * HW + x] = 2.f * ((1 - b) * ((1 - a) * prior[size_t(y0) * W + x0] + a * prior[size_t(y0) * W + x1]) +
                                               b * ((1 - a) * prior[size_t(y1) * W + x0] + a * prior[size_t(y1) * W + x1]));
        }
    }
    std::vector<float> ll(n), meanL, meanLL;
    for (size_t i = 0; i < n; ++i) ll[i] = l[i] * l[i];
    boxMean(l, meanL, HW, HH, kWindow);
    boxMean(ll, meanLL, HW, HH, kWindow);

    std::array<std::vector<float>, 2 * kSearch + 1> score;
#pragma omp parallel for schedule(dynamic) num_threads(4)
    for (int k = -kSearch; k <= kSearch; ++k) {
        std::vector<float> w(n), ww(n), lw(n), meanW, meanWW, meanLW;
        for (int y = 0; y < HH; ++y)
            for (int x = 0; x < HW; ++x) {
                const size_t i = size_t(y) * HW + x;
                const float at = std::clamp(x - shift[i] - k, 0.f, HW - 1.001f);
                const int x0 = int(at);
                const float a = at - x0;
                w[i] = (1 - a) * r[size_t(y) * HW + x0] + a * r[size_t(y) * HW + x0 + 1];
                ww[i] = w[i] * w[i];
                lw[i] = l[i] * w[i];
            }
        boxMean(w, meanW, HW, HH, kWindow);
        boxMean(ww, meanWW, HW, HH, kWindow);
        boxMean(lw, meanLW, HW, HH, kWindow);
        auto& out = score[size_t(k + kSearch)];
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const float variance = (meanLL[i] - meanL[i] * meanL[i]) * (meanWW[i] - meanW[i] * meanW[i]);
            out[i] = (meanLW[i] - meanL[i] * meanW[i]) / std::sqrt(std::max(variance, 1e-3f));
        }
    }

    std::vector<float> hint(size_t(W) * H, kNone);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const int hx = 2 * x + 1, hy = 2 * y + 1;
            const size_t i = size_t(hy) * HW + hx;
            if (!left[i]) continue;
            int best = 0;
            for (int k = 1; k <= 2 * kSearch; ++k)
                if (score[k][i] > score[best][i]) best = k;
            if (best == 0 || best == 2 * kSearch || score[best][i] < .45f) continue;
            const int rx = int(hx - shift[i] - (best - kSearch));
            if (rx < 4 || rx >= HW - 4 || !right[size_t(hy) * HW + rx - 4] || !right[size_t(hy) * HW + rx + 4]) continue;
            const float a = score[best - 1][i], b = score[best][i], c = score[best + 1][i];
            const float sub = std::clamp(.5f * (a - c) / std::min(a - 2 * b + c, -1e-4f), -.5f, .5f);
            hint[size_t(y) * W + x] = (shift[i] + (best - kSearch) + sub) * .5f - offsetPx;
        }
    return hint;
}

// A plane n.X = k is linear in this basis when disparity is mapped to
// w = sin(delta) / (cos(az - delta) cos(az)), so patches fit by least squares.
struct Rays {
    std::array<float, W> az{}, tanAz{}, cosAz{}, sinAz{};
    std::array<float, H> sinEl{}, cosEl{};
    float step;
    explicit Rays(float stepRadians) : step(stepRadians) {
        for (int x = 0; x < W; ++x) {
            az[x] = (x - (W - 1) * .5f) * step;
            tanAz[x] = std::tan(az[x]);
            cosAz[x] = std::cos(az[x]);
            sinAz[x] = std::sin(az[x]);
        }
        for (int y = 0; y < H; ++y) {
            const float el = (y - (H - 1) * .5f) * step;
            sinEl[y] = std::sin(el);
            cosEl[y] = std::cos(el);
        }
    }
    float toW(int x, float disparity) const {
        const float d = disparity * step;
        return std::sin(d) / (std::cos(az[x] - d) * cosAz[x]);
    }
    float toDisparity(int x, float w) const {
        return std::atan(w * cosAz[x] * cosAz[x] / (1.f - w * sinAz[x] * cosAz[x])) / step;
    }
    std::array<float, 3> basis(int x, int y) const { return {tanAz[x], sinEl[y], cosEl[y]}; }
};

using Plane = std::array<float, 3>;

bool solve(std::array<std::array<double, 4>, 3> m, Plane& out) {
    for (int c = 0; c < 3; ++c) {
        int pivot = c;
        for (int r = c + 1; r < 3; ++r)
            if (std::abs(m[r][c]) > std::abs(m[pivot][c])) pivot = r;
        if (std::abs(m[pivot][c]) < 1e-10) return false;
        std::swap(m[c], m[pivot]);
        for (int r = 0; r < 3; ++r) {
            if (r == c) continue;
            const double f = m[r][c] / m[c][c];
            for (int j = c; j < 4; ++j) m[r][j] -= f * m[c][j];
        }
    }
    for (int c = 0; c < 3; ++c) out[c] = float(m[c][3] / m[c][c]);
    return true;
}

struct Sample {
    std::array<float, 3> basis;
    float w, tolerance;  // the disparity in the linear domain, and kInlierPx there
};

// RANSAC over one tile's hints, then two least-squares passes on its inliers.
bool fitTile(const std::vector<Sample>& samples, std::minstd_rand& random, Plane& out) {
    if (samples.size() < kTile * kTile * 2 / 5) return false;
    auto agrees = [](const Plane& p, const Sample& s) {
        return std::abs(p[0] * s.basis[0] + p[1] * s.basis[1] + p[2] * s.basis[2] - s.w) < s.tolerance;
    };
    auto inliers = [&](const Plane& p, size_t every) {
        size_t count = 0;
        for (size_t i = 0; i < samples.size(); i += every) count += agrees(p, samples[i]);
        return count;
    };
    auto fit = [&](const std::vector<const Sample*>& points, Plane& p) {
        std::array<std::array<double, 4>, 3> m{};
        for (const auto* s : points)
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) m[r][c] += double(s->basis[r]) * s->basis[c];
                m[r][3] += double(s->basis[r]) * s->w;
            }
        // The cos(el) column is near constant inside a tile, so keep the pivots finite.
        return solve(m, p);
    };
    size_t best = 0;
    std::uniform_int_distribution<size_t> pick(0, samples.size() - 1);
    std::vector<const Sample*> points(3);
    for (int iteration = 0; iteration < 48; ++iteration) {
        for (auto& p : points) p = &samples[pick(random)];
        Plane candidate;
        if (!fit(points, candidate)) continue;
        const size_t count = inliers(candidate, 4);
        if (count > best) {
            best = count;
            out = candidate;
        }
    }
    if (!best) return false;
    for (int pass = 0; pass < 2; ++pass) {
        points.clear();
        for (const auto& s : samples)
            if (agrees(out, s)) points.push_back(&s);
        if (points.size() < samples.size() / 2 || !fit(points, out)) return false;
    }
    return inliers(out, 1) >= samples.size() * 6 / 10;
}
float planeDisparity(const Rays& rays, const Plane& p, int x, int y) {
    const auto b = rays.basis(x, y);
    return rays.toDisparity(x, p[0] * b[0] + p[1] * b[1] + p[2] * b[2]);
}

float expectedBulge(float model, const IrDotCorrectConfig& config) {
    return std::min(config.bulge * model * model, 6.f);
}

bool plausible(float surface, float model, bool textured, float known, const IrDotCorrectConfig& config) {
    // A remembered surface says where to expect it better than the model does.
    if (known > 0 && !textured) return std::abs(surface - known) <= config.maxFromKnownPx;
    const float change = surface - model;
    const float bulge = textured ? 0.f : expectedBulge(model, config);
    return change >= -(bulge + config.maxFartherPx) && change <= config.maxNearerPx;
}

// Model pixels with structure much coarser than the dot grid: edges, tags, objects.
std::vector<uint8_t> texturedPixels(const std::vector<uint8_t>& image, const std::vector<float>& highPassed,
                                    float limit) {
    std::vector<float> low(image.size()), square(image.size()), mean, meanSquare;
    for (size_t i = 0; i < image.size(); ++i) {
        low[i] = float(image[i]) - highPassed[i];
        square[i] = low[i] * low[i];
    }
    boxMean(low, mean, HW, HH, 8);
    boxMean(square, meanSquare, HW, HH, 8);
    std::vector<uint8_t> out(size_t(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const size_t i = size_t(2 * y + 1) * HW + 2 * x + 1;
            out[size_t(y) * W + x] = meanSquare[i] - mean[i] * mean[i] > limit * limit;
        }
    return out;
}
}  // namespace

void irDotCorrect(const std::vector<uint8_t>& highLeft, const std::vector<uint8_t>& highRight,
                  std::vector<float>& disparity, const IrDotCorrectConfig& config, IrDotCorrectResult& result,
                  const std::vector<float>* known) {
    if (highLeft.size() != size_t(HW) * HH || highRight.size() != highLeft.size() ||
        disparity.size() != size_t(W) * H || !(config.stepRadians > 0))
        throw std::invalid_argument("invalid IR dot correction input");
    const Rays rays(config.stepRadians);
    result.corrected.assign(size_t(W) * H, 0);
    result.replaced = 0;

    // The second pass searches around the patches the first one found, which
    // reaches surfaces the model placed farther than the search range away.
    auto prior = median5(disparity);
    for (auto& d : prior) d += config.offsetPx - expectedBulge(d, config);
    auto remembered = [&](size_t i) { return known && known->size() == disparity.size() ? (*known)[i] : 0.f; };
    for (size_t i = 0; i < prior.size(); ++i)
        if (remembered(i) > 0) prior[i] = remembered(i) + config.offsetPx;
    std::vector<float> passLeft, passRight;
#pragma omp parallel sections num_threads(4)
    {
#pragma omp section
        passLeft = highPass(highLeft);
#pragma omp section
        passRight = highPass(highRight);
    }
    const auto textured = texturedPixels(highLeft, passLeft, config.textureLimit);
    std::vector<float> hint, sum, weight;
    constexpr int columns = (W - kTile) / kStride + 1, rows = (H - kTile) / kStride + 1;
    for (int pass = 0; pass < kPasses; ++pass) {
        hint = matchDots(highLeft, highRight, passLeft, passRight, prior, config.offsetPx);
        std::vector<Sample> all(hint.size());
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const size_t i = size_t(y) * W + x;
                if (!(hint[i] > 0)) continue;
                const float w = rays.toW(x, hint[i]);
                all[i] = {rays.basis(x, y), w, rays.toW(x, hint[i] + kInlierPx) - w};
            }
        std::array<Plane, columns * rows> planes;
        std::array<bool, columns * rows> found{};
#pragma omp parallel for schedule(dynamic) num_threads(4)
        for (int tile = 0; tile < columns * rows; ++tile) {
            const int tx = tile % columns * kStride, ty = tile / columns * kStride;
            std::vector<Sample> samples;
            samples.reserve(kTile * kTile);
            for (int y = ty; y < ty + kTile; ++y)
                for (int x = tx; x < tx + kTile; ++x)
                    if (hint[size_t(y) * W + x] > 0) samples.push_back(all[size_t(y) * W + x]);
            std::minstd_rand random(unsigned(tile) + 1);
            found[tile] = fitTile(samples, random, planes[tile]);
        }
        sum.assign(size_t(W) * H, 0);
        weight.assign(size_t(W) * H, 0);
        for (int tile = 0; tile < columns * rows; ++tile) {
            if (!found[tile]) continue;
            const int tx = tile % columns * kStride, ty = tile / columns * kStride;
            for (int y = ty; y < ty + kTile; ++y)
                for (int x = tx; x < tx + kTile; ++x) {
                    const float tent = (kTile * .5f - std::abs(x - tx - (kTile - 1) * .5f)) *
                                       (kTile * .5f - std::abs(y - ty - (kTile - 1) * .5f));
                    sum[size_t(y) * W + x] += tent * planeDisparity(rays, planes[tile], x, y);
                    weight[size_t(y) * W + x] += tent;
                }
        }
        if (pass + 1 == kPasses) break;
        for (size_t i = 0; i < prior.size(); ++i)
            if (weight[i] > 0 && plausible(sum[i] / weight[i], disparity[i], textured[i], remembered(i), config))
                prior[i] = sum[i] / weight[i] + config.offsetPx;
    }
    result.matched = size_t(std::count_if(hint.begin(), hint.end(), [](float v) { return v > 0; }));

    // A pixel changes only where the matches around it agree with the fitted surface,
    // which keeps objects standing in front of a wall.
    std::vector<float> agree(size_t(W) * H, 0), density;
    for (size_t i = 0; i < agree.size(); ++i)
        if (weight[i] > 0 && hint[i] > 0) agree[i] = std::abs(hint[i] - sum[i] / weight[i]) < kInlierPx ? 1.f : 0.f;
    boxMean(agree, density, W, H, 4);
    for (size_t i = 0; i < disparity.size(); ++i) {
        if (!(weight[i] > 0) || density[i] < .5f) continue;
        const float surface = sum[i] / weight[i];
        if (!plausible(surface, disparity[i], textured[i], remembered(i), config)) continue;
        disparity[i] = surface;
        result.corrected[i] = 1;
        ++result.replaced;
    }
}

}  // namespace FrameSpatial
