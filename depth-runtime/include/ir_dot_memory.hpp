#pragma once
// Surface points the IR dots have confirmed, kept in world space so a later frame can
// start its dot search from them instead of from the model's estimate. The dot pattern
// repeats every few pixels, so the search is only as good as where it starts.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace FrameSpatial {

class IrDotMemory {
    static constexpr int W = 256, H = 320;
    static constexpr float kVoxel = .04f;
    static constexpr size_t kLimit = 60000;

public:
    IrDotMemory(float stepRadians, float baseline) : step_(stepRadians), baseline_(baseline) {}

    size_t size() const { return points_.size(); }

    // rotation (row-major) and translation map left camera coordinates to the world.
    void add(const std::vector<float>& disparity, const std::vector<uint8_t>& confirmed,
             const float rotation[9], const float translation[3]) {
        ++frame_;
        for (int y = 1; y < H; y += 2)
            for (int x = 1; x < W; x += 2) {
                const size_t i = size_t(y) * W + x;
                if (!confirmed[i] || !(disparity[i] > 1.f)) continue;
                const float az = (x - (W - 1) * .5f) * step_, el = (y - (H - 1) * .5f) * step_;
                const float range = baseline_ * std::cos(az - disparity[i] * step_) / std::sin(disparity[i] * step_);
                if (!(range > .15f) || range > 3.f) continue;
                const float c[3] = {range * std::sin(az), range * std::cos(az) * std::sin(el), range * std::cos(az) * std::cos(el)};
                float world[3];
                for (int r = 0; r < 3; ++r)
                    world[r] = rotation[3 * r] * c[0] + rotation[3 * r + 1] * c[1] + rotation[3 * r + 2] * c[2] + translation[r];
                const auto key = keyOf(world);
                auto found = points_.find(key);
                if (found == points_.end()) {
                    if (points_.size() < kLimit) points_.emplace(key, Point{{world[0], world[1], world[2]}, 1.f, frame_});
                    continue;
                }
                auto& p = found->second;
                for (int r = 0; r < 3; ++r) p.at[r] += (world[r] - p.at[r]) / (p.weight + 1.f);
                p.weight = std::min(p.weight + 1.f, 8.f);
                p.seen = frame_;
            }
    }

    // Expected model-grid disparity from the remembered points; 0 where there are none.
    void render(const float rotation[9], const float translation[3], std::vector<float>& disparity) const {
        std::vector<float> nearest(size_t(W) * H, 1e9f);
        for (const auto& entry : points_) {
            const auto& p = entry.second;
            float d[3], c[3];
            for (int r = 0; r < 3; ++r) d[r] = p.at[r] - translation[r];
            for (int r = 0; r < 3; ++r) c[r] = rotation[r] * d[0] + rotation[3 + r] * d[1] + rotation[6 + r] * d[2];
            if (c[2] < .15f) continue;
            const float range = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
            const float u = std::asin(c[0] / range) / step_ + (W - 1) * .5f;
            const float v = std::atan2(c[1], c[2]) / step_ + (H - 1) * .5f;
            const int radius = std::clamp(int(std::ceil(.75f * kVoxel / range / step_)), 1, 8);
            const int cx = int(std::lround(u)), cy = int(std::lround(v));
            for (int y = std::max(0, cy - radius); y <= std::min(H - 1, cy + radius); ++y)
                for (int x = std::max(0, cx - radius); x <= std::min(W - 1, cx + radius); ++x)
                    nearest[size_t(y) * W + x] = std::min(nearest[size_t(y) * W + x], range);
        }
        disparity.assign(size_t(W) * H, 0.f);
        for (int x = 0; x < W; ++x) {
            const float az = (x - (W - 1) * .5f) * step_;
            for (int y = 0; y < H; ++y) {
                const float range = nearest[size_t(y) * W + x];
                if (range < 1e8f)
                    disparity[size_t(y) * W + x] = std::atan(baseline_ * std::cos(az) / (range - baseline_ * std::sin(az))) / step_;
            }
        }
    }

private:
    struct Point {
        float at[3];
        float weight;
        uint32_t seen;
    };
    static uint64_t keyOf(const float p[3]) {
        uint64_t key = 0;
        for (int i = 0; i < 3; ++i) key = key << 20 | (uint64_t(int64_t(std::floor(p[i] / kVoxel)) + (1 << 19)) & 0xfffff);
        return key;
    }
    float step_, baseline_;
    uint32_t frame_ = 0;
    std::unordered_map<uint64_t, Point> points_;
};

}  // namespace FrameSpatial
