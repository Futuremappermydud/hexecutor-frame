#pragma once
// Right-camera roll, pitch and yaw from how far matched features sit above or below each
// other in the rectified pair. It needs no head pose or depth, so it can run for the whole
// session and follow the rig as it warms.
#include "ir_motion_stereo_yaw.hpp"
#include "yaw_scan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace FrameSpatial {

// Degrees, in the right-camera rotation pitch(pitch) * yaw(yaw) * roll(roll) applied to
// the rectification axes. roll is the whole roll, not a correction to the assumed one.
struct IrRightAngles {
    double roll = 0, pitch = 0, yaw = 0;
};

// A headset's own row residual that no camera angle explains (lens-model error), on a grid
// over the right image, in rows. Without it the fitted yaw depends on where the features are.
// File: columns rows u0 u1 v0 v1 yawOffsetDegrees, then columns*rows values, row by row.
struct IrRowField {
    int columns = 0, rows = 0;
    double u0 = 0, u1 = 0, v0 = 0, v1 = 0, yawOffset = 0;
    std::vector<float> values;

    static IrRowField load(const std::string& path) {
        std::ifstream in(path);
        IrRowField f;
        in >> f.columns >> f.rows >> f.u0 >> f.u1 >> f.v0 >> f.v1 >> f.yawOffset;
        if (in && f.columns > 1 && f.rows > 1 && f.columns <= 64 && f.rows <= 64 && f.u1 > f.u0 && f.v1 > f.v0) {
            f.values.resize(size_t(f.columns) * f.rows);
            for (float& v : f.values) in >> v;
        }
        if (!in || f.values.empty()) throw std::runtime_error("invalid IR row field " + path);
        return f;
    }

    float at(double u, double v) const {
        const double x = std::clamp((u - u0) / (u1 - u0) * (columns - 1), 0., columns - 1 - 1e-6);
        const double y = std::clamp((v - v0) / (v1 - v0) * (rows - 1), 0., rows - 1 - 1e-6);
        const int i = int(x), j = int(y);
        const double fx = x - i, fy = y - j;
        const float* row = values.data() + size_t(j) * columns + i;
        return float((1 - fy) * ((1 - fx) * row[0] + fx * row[1]) +
                     fy * ((1 - fx) * row[columns] + fx * row[columns + 1]));
    }
};

class IrRowAlignment {
public:
    // How rows move per degree at one right-image position, and what they ask for.
    struct Match {
        float roll, pitch, yaw, target;
    };

    explicit IrRowAlignment(size_t windowFrames = 240) : window_(windowFrames) {}

    // With a field the fit is trusted as an absolute value; set it before adding frames.
    void setField(IrRowField field) { field_ = std::move(field); }

    // left, right: 512 x 640 rectified pair; disparity: model-grid (256 x 320) estimate of it,
    // used only to bound the search (+-search columns); applied: the angles the pair was
    // rectified with.
    void add(const MotionYaw::detail::Remapped& left, const MotionYaw::detail::Remapped& right,
             const std::vector<float>& disparity, const IrRightAngles& applied, double stepRadians,
             int search = 10) {
        using namespace MotionYaw;
        std::vector<Match> found;
        constexpr int kRows = 4, kLines = 2 * kRows + 1;
        const int kColumns = 2 * search + 1;
        std::vector<float> score(size_t(kColumns) * kLines);
        for (const auto& corner : detail::corners(left.image, left.ok)) {
            const int x = int(corner[0]), y = int(corner[1]);
            const float guess = 2.f * disparity.at(size_t(y / 2) * (kWidth / 2) + x / 2);
            if (!(guess > 1.f)) continue;
            const int centre = x - int(std::lround(guess));
            if (centre - search - kHalf < 0 || centre + search + kHalf >= kWidth ||
                y - kRows - kHalf < 0 || y + kRows + kHalf >= kHeight) continue;
            float patch[kPatch], mean = 0, square = 0;
            bool inside = true;
            for (int k = 0, dy = -kHalf; dy <= kHalf; ++dy)
                for (int dx = -kHalf; dx <= kHalf; ++dx, ++k) {
                    const size_t at = size_t(y + dy) * kWidth + x + dx;
                    inside = inside && left.ok[at];
                    patch[k] = left.image[at];
                    mean += patch[k];
                }
            if (!inside) continue;
            mean /= kPatch;
            for (float& value : patch) {
                value -= mean;
                square += value * value;
            }
            for (int j = 0; j < kLines; ++j)
                for (int i = 0; i < kColumns; ++i) {
                    const int cx = centre + i - search, cy = y + j - kRows;
                    float sum = 0, sumSquare = 0, product = 0;
                    bool ok = true;
                    for (int k = 0, dy = -kHalf; dy <= kHalf; ++dy) {
                        const size_t at = size_t(cy + dy) * kWidth + cx - kHalf;
                        for (int n = 0; n < 2 * kHalf + 1; ++n, ++k) {
                            const float value = right.image[at + n];
                            ok = ok && right.ok[at + n];
                            sum += value;
                            sumSquare += value * value;
                            product += patch[k] * value;
                        }
                    }
                    const float spread = sumSquare - sum * sum / kPatch;
                    score[size_t(j) * kColumns + i] =
                        ok && spread > 0 && square > 0 ? product / std::sqrt(square * spread) : -1.f;
                }
            const size_t best = size_t(std::max_element(score.begin(), score.end()) - score.begin());
            const int bi = int(best % kColumns), bj = int(best / kColumns);
            if (score[best] < .85f || bi == 0 || bi == kColumns - 1 || bj == 0 || bj == kLines - 1) continue;
            float other = -1.f;
            for (size_t n = 0; n < score.size(); ++n)
                if (std::abs(int(n % kColumns) - bi) > 3) other = std::max(other, score[n]);
            if (score[best] - other < .1f) continue;
            const auto peak = [](float a, float b, float c) {
                const float curve = a - 2 * b + c;
                return std::abs(curve) > 1e-9f ? .5f * (a - c) / curve : 0.f;
            };
            const double column = centre + bi - search + peak(score[best - 1], score[best], score[best + 1]);
            const double rows = bj - kRows + peak(score[best - kColumns], score[best], score[best + kColumns]);
            found.push_back(match(column, y, rows, applied, stepRadians));
            if (field_) found.back().target -= field_->at(column, y);
        }
        frames_.push_back(std::move(found));
        while (frames_.size() > window_) frames_.pop_front();
    }

    void add(std::vector<Match> frame) {
        frames_.push_back(std::move(frame));
        while (frames_.size() > window_) frames_.pop_front();
    }

    static Match match(double rightColumn, double row, double rowOffset, const IrRightAngles& applied,
                       double stepRadians) {
        const double theta = (rightColumn - MotionYaw::kCenterU) * stepRadians;
        const double phi = (row - MotionYaw::kCenterV) * stepRadians;
        const std::array<double, 3> ray{std::tan(theta), std::sin(phi), std::cos(phi)};
        constexpr double probe = .1;
        const double small = probe * MotionYaw::kPi / 180.;
        const auto response = [&](int axis) {
            const auto moved = turned(ray, axis, applied.roll, small);
            return (std::atan2(moved[1], moved[2]) - phi) / (stepRadians * probe);
        };
        const double roll = response(0), pitch = response(1), yaw = response(2);
        return {float(roll), float(pitch), float(yaw),
                float(-rowOffset + roll * applied.roll + pitch * applied.pitch + yaw * applied.yaw)};
    }

    // The ray after turning the correction about one axis (0 roll, 1 pitch, 2 yaw) by angle.
    static std::array<double, 3> turned(const std::array<double, 3>& ray, int axis, double rollDegrees,
                                        double angle) {
        const double r = rollDegrees * MotionYaw::kPi / 180.;
        auto about = [](std::array<double, 3> v, int a, int b, double t) {
            const double c = std::cos(t), s = std::sin(t), p = v[a], q = v[b];
            v[a] = c * p - s * q;
            v[b] = s * p + c * q;
            return v;
        };
        if (axis == 0) return about(ray, 0, 1, -angle);
        auto v = about(ray, 0, 1, r);
        v = axis == 1 ? about(v, 1, 2, -angle) : about(v, 2, 0, -angle);
        return about(v, 0, 1, -r);
    }

    // Moves applied one small step and returns true when it changed, so the pair needs a new
    // rectification map. With a field the goal is the fit itself, kept near start (the angles
    // chosen at startup). Without one it is start plus the change in the fit since its first
    // value, because the absolute yaw then depends on which features are in view.
    bool update(IrRightAngles& applied, const IrRightAngles& start) {
        const auto fit = solve(anchor_ || field_ ? 2000 : 4000);
        if (!fit) return false;
        if (!anchor_) anchor_ = field_ ? start : *fit;
        constexpr double kStep = .01, kIgnore = .004, kLimit = .2;
        const double move[3] = {start.roll + std::clamp(fit->roll - anchor_->roll, -kLimit, kLimit) - applied.roll,
                                start.pitch + std::clamp(fit->pitch - anchor_->pitch, -kLimit, kLimit) - applied.pitch,
                                start.yaw + std::clamp(fit->yaw - anchor_->yaw, -kLimit, kLimit) - applied.yaw};
        if (std::max({std::abs(move[0]), std::abs(move[1]), std::abs(move[2])}) < kIgnore) return false;
        applied.roll += std::clamp(move[0], -kStep, kStep);
        applied.pitch += std::clamp(move[1], -kStep, kStep);
        applied.yaw += std::clamp(move[2], -kStep, kStep);
        return true;
    }

    size_t matches() const {
        size_t count = 0;
        for (const auto& frame : frames_) count += frame.size();
        return count;
    }

    // Robust fit over the window; empty until there is enough to go on. yaw includes the
    // measured offset between this row estimate and the motion-stereo yaw.
    std::optional<IrRightAngles> solve(size_t minimumMatches = 2000) const {
        if (matches() < minimumMatches) return std::nullopt;
        std::vector<const Match*> all;
        for (const auto& frame : frames_)
            for (const auto& m : frame) all.push_back(&m);
        std::vector<double> weight(all.size(), 1.), error(all.size()), sorted;
        std::array<double, 3> fit{};
        for (int iteration = 0; iteration < 10; ++iteration) {
            double n[3][4]{};
            for (size_t i = 0; i < all.size(); ++i) {
                const double x[3] = {all[i]->roll, all[i]->pitch, all[i]->yaw};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) n[r][c] += weight[i] * x[r] * x[c];
                    n[r][3] += weight[i] * x[r] * all[i]->target;
                }
            }
            for (int c = 0; c < 3; ++c) {  // symmetric positive definite: no pivoting needed
                if (!(n[c][c] > 1e-9)) return std::nullopt;
                for (int r = 0; r < 3; ++r) {
                    if (r == c) continue;
                    const double factor = n[r][c] / n[c][c];
                    for (int k = c; k < 4; ++k) n[r][k] -= factor * n[c][k];
                }
            }
            for (int c = 0; c < 3; ++c) fit[c] = n[c][3] / n[c][c];
            for (size_t i = 0; i < all.size(); ++i)
                error[i] = std::abs(all[i]->target - fit[0] * all[i]->roll - fit[1] * all[i]->pitch -
                                    fit[2] * all[i]->yaw);
            sorted = error;
            std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
            const double cutoff = std::max(.02, 1.345 * 1.4826 * sorted[sorted.size() / 2]);
            for (size_t i = 0; i < all.size(); ++i) weight[i] = cutoff / std::max(cutoff, error[i]);
        }
        return IrRightAngles{fit[0], fit[1], fit[2] + (field_ ? field_->yawOffset : kYawScanRowYawOffsetDegrees)};
    }

private:
    size_t window_;
    std::optional<IrRightAngles> anchor_;
    std::optional<IrRowField> field_;
    std::deque<std::vector<Match>> frames_;
};

}  // namespace FrameSpatial
