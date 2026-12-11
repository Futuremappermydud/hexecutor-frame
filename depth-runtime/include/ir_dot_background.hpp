#pragma once
// Removes the room from a dot-lit IR image using an unlit one taken just before it.
// The head moves between the two exposures, so the unlit image is reprojected into
// the lit view first.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace FrameSpatial {

// lit, unlit: 512 x 640 rectified images of the same eye (0 = outside the lens).
// disparity: the 256 x 320 model output for the lit pair, only used for parallax.
// rotation (row-major) and translation map left camera coordinates to the world.
// out is lit - unlit + 64, 0 outside the lit lens, flat 64 where the unlit image
// has nothing to offer.
inline void irDotSubtractBackground(const std::vector<uint8_t>& lit, const std::vector<uint8_t>& unlit,
                                    const std::vector<float>& disparity, float stepRadians, float baseline,
                                    bool rightEye, const float litRotation[9], const float litTranslation[3],
                                    const float unlitRotation[9], const float unlitTranslation[3],
                                    std::vector<uint8_t>& out) {
    constexpr int W = 256, H = 320, HW = 2 * W, HH = 2 * H;
    constexpr int kCell = 8, kColumns = HW / kCell + 1, kRows = HH / kCell + 1;
    constexpr uint8_t kZero = 64;
    if (lit.size() != size_t(HW) * HH || unlit.size() != lit.size() || disparity.size() != size_t(W) * H ||
        !(stepRadians > 0) || !(baseline > 0))
        throw std::invalid_argument("invalid IR background input");
    const float half = stepRadians * .5f, centre = rightEye ? baseline : 0.f;

    // Source position in the unlit image on a coarse grid; it varies slowly.
    std::vector<float> sourceX(size_t(kColumns) * kRows), sourceY(sourceX.size());
    for (int j = 0; j < kRows; ++j)
        for (int i = 0; i < kColumns; ++i) {
            const float az = (i * kCell - (HW - 1) * .5f) * half, el = (j * kCell - (HH - 1) * .5f) * half;
            const int my = std::clamp(int(std::lround((j * kCell - .5f) * .5f)), 0, H - 1);
            auto disparityAt = [&](float leftAz) {
                const int mx = std::clamp(int(std::lround(leftAz / stepRadians + (W - 1) * .5f)), 0, W - 1);
                return disparity[size_t(my) * W + mx] * stepRadians;
            };
            // A right-image ray meets the left image one disparity further along.
            const float d = rightEye ? disparityAt(az + disparityAt(az)) : disparityAt(az);
            const float range = d > .5f * stepRadians
                ? std::clamp(baseline * std::cos(rightEye ? az + d : az - d) / std::sin(d), .2f, 6.f) : 3.f;
            const float point[3] = {centre + range * std::sin(az), range * std::cos(az) * std::sin(el),
                                    range * std::cos(az) * std::cos(el)};
            float world[3], q[3];
            for (int r = 0; r < 3; ++r)
                world[r] = litRotation[3 * r] * point[0] + litRotation[3 * r + 1] * point[1] +
                           litRotation[3 * r + 2] * point[2] + litTranslation[r] - unlitTranslation[r];
            for (int r = 0; r < 3; ++r)
                q[r] = unlitRotation[r] * world[0] + unlitRotation[3 + r] * world[1] + unlitRotation[6 + r] * world[2];
            q[0] -= centre;
            const float length = std::max(1e-6f, std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]));
            sourceX[size_t(j) * kColumns + i] =
                std::asin(std::clamp(q[0] / length, -1.f, 1.f)) / half + (HW - 1) * .5f;
            sourceY[size_t(j) * kColumns + i] = std::atan2(q[1], q[2]) / half + (HH - 1) * .5f;
        }

    out.resize(lit.size());
#pragma omp parallel for schedule(static) num_threads(4)
    for (int y = 0; y < HH; ++y) {
        const int j = y / kCell;
        const float fy = float(y % kCell) / kCell;
        for (int x = 0; x < HW; ++x) {
            const size_t at = size_t(y) * HW + x;
            if (!lit[at]) {
                out[at] = 0;
                continue;
            }
            const int i = x / kCell;
            const float fx = float(x % kCell) / kCell;
            const size_t n = size_t(j) * kColumns + i;
            auto blend = [&](const std::vector<float>& v) {
                return (1 - fy) * ((1 - fx) * v[n] + fx * v[n + 1]) +
                       fy * ((1 - fx) * v[n + kColumns] + fx * v[n + kColumns + 1]);
            };
            const float sx = blend(sourceX), sy = blend(sourceY);
            out[at] = kZero;
            if (!(sx >= 0 && sy >= 0 && sx < HW - 1 && sy < HH - 1)) continue;
            const int x0 = int(sx), y0 = int(sy);
            const size_t s = size_t(y0) * HW + x0;
            const uint8_t a = unlit[s], b = unlit[s + 1], c = unlit[s + HW], d = unlit[s + HW + 1];
            if (!a || !b || !c || !d) continue;
            const float ax = sx - x0, ay = sy - y0;
            const float background = (1 - ay) * ((1 - ax) * a + ax * b) + ay * ((1 - ax) * c + ax * d);
            out[at] = uint8_t(std::clamp(float(lit[at]) - background + kZero, 1.f, 255.f) + .5f);
        }
    }
}

}  // namespace FrameSpatial
