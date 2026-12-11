#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace hand_prediction {

struct Vec3 {
    double x = 0, y = 0, z = 0;

    Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    double dot(Vec3 b) const { return x * b.x + y * b.y + z * b.z; }
    double norm() const { return std::sqrt(dot(*this)); }
    Vec3 cross(Vec3 b) const {
        return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x};
    }
};

// Rotation matrices are stored by column.
struct Rotation {
    Vec3 x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};

    Vec3 apply(Vec3 v) const { return x * v.x + y * v.y + z * v.z; }
    Rotation transpose() const {
        return {{x.x, y.x, z.x}, {x.y, y.y, z.y}, {x.z, y.z, z.z}};
    }
    Rotation operator*(const Rotation& r) const {
        return {apply(r.x), apply(r.y), apply(r.z)};
    }
};

inline Vec3 rotationLog(const Rotation& r) {
    const double cosine = std::clamp((r.x.x + r.y.y + r.z.z - 1) * 0.5, -1.0, 1.0);
    const double angle = std::acos(cosine);
    const Vec3 skew{r.y.z - r.z.y, r.z.x - r.x.z, r.x.y - r.y.x};
    if (angle < 1e-6) return skew * 0.5;
    const double twice_sine = 2 * std::sin(angle);
    // The benchmark discards the ambiguous axis at a half-turn.
    return std::abs(twice_sine) < 1e-6 ? Vec3{} : skew * (angle / twice_sine);
}

inline Rotation rotationExp(Vec3 w) {
    const double angle = w.norm();
    if (angle < 1e-8) return {};
    const Vec3 axis = w * (1 / angle);
    const double sine = std::sin(angle), cosine = std::cos(angle);
    const auto rotate = [&](Vec3 v) {
        return v * cosine + axis.cross(v) * sine + axis * (axis.dot(v) * (1 - cosine));
    };
    return {rotate({1, 0, 0}), rotate({0, 1, 0}), rotate({0, 0, 1})};
}

class AdaptiveRigidPredictor {
public:
    using Joints = std::array<Vec3, 21>;
    // Horizons are measured from capture. At 120 Hz a 30 Hz result is shown 55-100 ms after capture, so the cap
    // and the stale fade sit above that range: a lower cap froze the hand for the last frames of each result,
    // and a fade starting at 80 ms pulled it backwards.
    static constexpr double kMaxHorizon = 0.100;
    static constexpr double kStaleStart = 0.120, kStaleFade = 0.080;
    static constexpr int64_t kResetGapNs = 80000000;

    // capture_ns is the OpenXR time used to locate the capture-time head pose.
    bool update(int64_t capture_ns, const Joints& raw) {
        for (const auto& j : raw) {
            if (!std::isfinite(j.x) || !std::isfinite(j.y) || !std::isfinite(j.z)) return false;
        }
        if (initialized_ && capture_ns == capture_ns_) return false;

        const Vec3 palm = (raw[0] + raw[5] + raw[9] + raw[13] + raw[17]) * 0.2;
        const Rotation rotation = palmRotation(raw);
        const Rotation inverse = rotation.transpose();
        Joints local;
        for (std::size_t i = 0; i < raw.size(); ++i) local[i] = inverse.apply(raw[i] - palm);

        const int64_t gap = capture_ns - capture_ns_;
        const bool reset = !initialized_ || gap < 0 || gap > kResetGapNs;
        if (reset) {
            palm_ = palm;
            rotation_ = rotation;
            local_ = local;
            palm_velocity_ = angular_velocity_ = {};
            local_velocity_ = {};
        } else {
            const double dt = std::max(double(gap) * 1e-9, 1e-4);
            // Guard short alternating-exposure intervals (<25 ms) from amplifying depth jitter into huge velocities.
            const double dt_v = std::max(dt, 0.025);
            correct(palm_, palm_velocity_, palm, dt, dt_v, 9.0, 1.5, 18.0, 2.5);

            const Vec3 dlog = rotationLog(rotation * rotation_.transpose());
            Vec3 w = dlog * (1 / dt_v);
            const double wn = w.norm();
            if (dlog.norm() > 1.2) {
                w = {};  // ignore single-frame >69 deg palm flip in angular velocity
            } else if (wn > 8.0) {
                w = w * (8.0 / wn);
            }
            angular_velocity_ = mix(angular_velocity_, w, alpha(7.0, dt));
            const double awn = angular_velocity_.norm();
            if (awn > 8.0) angular_velocity_ = angular_velocity_ * (8.0 / awn);
            const Rotation predicted = rotationExp(angular_velocity_ * dt) * rotation_;
            const Vec3 error = rotationLog(rotation * predicted.transpose());
            rotation_ = rotationExp(error * alpha(1.5 + 3.0 * angular_velocity_.norm(), dt)) * predicted;

            for (std::size_t i = 0; i < local.size(); ++i)
                correct(local_[i], local_velocity_[i], local[i], dt, dt_v, 7.0, 2.0, 14.0, 1.5);
        }

        for (std::size_t child = 1; child < raw.size(); ++child) {
            const double length = (raw[child] - raw[parent(child)]).norm();
            double& filtered = lengths_[child - 1];
            filtered = reset ? length : 0.85 * filtered + 0.15 * length;
        }
        capture_ns_ = capture_ns;
        initialized_ = true;
        return true;
    }

    int64_t captureTime() const { return capture_ns_; }

    Joints predict(double dt, double max_dt = kMaxHorizon) const {
        // Fade the extrapolation back to the filtered pose if updates stop.
        const double stale = std::clamp((dt - kStaleStart) / kStaleFade, 0.0, 1.0);
        const double decay = 1 - stale * stale * (3 - 2 * stale);
        const double horizon = std::clamp(dt, 0.0, max_dt) * decay;
        Vec3 dpalm = gated(palm_velocity_, 0.035) * (0.90 * horizon);
        const double dpn = dpalm.norm();
        if (dpn > 0.055) dpalm = dpalm * (0.055 / dpn);
        const Vec3 palm = palm_ + dpalm;
        Vec3 drot = gated(angular_velocity_, 0.35) * (0.75 * horizon);
        const double drn = drot.norm();
        if (drn > 0.45) drot = drot * (0.45 / drn);
        const Rotation rotation = rotationExp(drot) * rotation_;

        Joints out;
        for (std::size_t i = 0; i < out.size(); ++i) {
            Vec3 dloc = gated(local_velocity_[i], 0.05) * (0.60 * horizon);
            const double dln = dloc.norm();
            if (dln > 0.025) dloc = dloc * (0.025 / dln);
            const Vec3 local = local_[i] + dloc;
            out[i] = palm + rotation.apply(local);
        }
        for (std::size_t child = 1; child < out.size(); ++child) {
            const Vec3 origin = out[parent(child)];
            const Vec3 bone = out[child] - origin;
            const double length = bone.norm();
            if (length > 1e-6) out[child] = origin + bone * (lengths_[child - 1] / length);
        }
        return out;
    }

private:
    static std::size_t parent(std::size_t child) { return child % 4 == 1 ? 0 : child - 1; }

    static Rotation palmRotation(const Joints& raw) {
        Vec3 y = raw[9] - raw[0];
        const double y_norm = y.norm();
        if (y_norm < 1e-6) return {};
        y = y * (1 / y_norm);
        Vec3 z = (raw[5] - raw[17]).cross(y);
        const double z_norm = z.norm();
        if (z_norm < 1e-6) return {};
        z = z * (1 / z_norm);
        return {y.cross(z), y, z};
    }

    static double alpha(double cutoff, double dt) {
        constexpr double two_pi = 6.283185307179586;
        return 1 / (1 + 1 / (two_pi * cutoff * dt));
    }

    static Vec3 mix(Vec3 from, Vec3 to, double amount) {
        return from * (1 - amount) + to * amount;
    }

    static void correct(Vec3& position, Vec3& velocity, Vec3 measured, double dt, double dt_vel,
                        double velocity_cutoff, double min_cutoff, double beta, double max_speed) {
        // Use the innovation against the last filtered position, as in the benchmark.
        Vec3 meas_v = (measured - position) * (1 / dt_vel);
        const double mvn = meas_v.norm();
        if (mvn > max_speed * 1.2) meas_v = meas_v * ((max_speed * 1.2) / mvn);
        velocity = mix(velocity, meas_v, alpha(velocity_cutoff, dt));
        const double vn = velocity.norm();
        if (vn > max_speed) velocity = velocity * (max_speed / vn);
        position = mix(position + velocity * dt, measured, alpha(min_cutoff + beta * velocity.norm(), dt));
    }

    static Vec3 gated(Vec3 velocity, double threshold) {
        const double speed = velocity.norm();
        const double gate = speed / (speed + threshold);
        return velocity * (gate * gate);
    }

    bool initialized_ = false;
    int64_t capture_ns_ = 0;
    Vec3 palm_{}, palm_velocity_{}, angular_velocity_{};
    Rotation rotation_{};
    Joints local_{}, local_velocity_{};
    std::array<double, 20> lengths_{};
};

// Shows one track's predictions at display rate. A new predictor arrives at 30 Hz and predicts a slightly
// different pose for the same display time. Drawing that jump in one frame was the reprojection jitter.
// The jump is instead kept as an offset that decays with time constant tau.
class DisplaySmoother {
public:
    using Predictor = std::shared_ptr<const AdaptiveRigidPredictor>;
    using Joints = AdaptiveRigidPredictor::Joints;

    Joints evaluate(const Predictor& predictor, int64_t display_ns, double max_dt, double tau) {
        const auto at = [&](const AdaptiveRigidPredictor& p) {
            return p.predict(double(display_ns - p.captureTime()) * 1e-9, max_dt);
        };
        Joints out = at(*predictor);
        if (!(tau > 0)) {
            shown_ = predictor;
            offset_ = {};
            return out;
        }
        if (predictor != shown_) {
            const double keep = shown_ ? remaining(display_ns, tau) : 0.0;
            const Joints old = shown_ ? at(*shown_) : out;
            for (std::size_t i = 0; i < out.size(); ++i) offset_[i] = old[i] + offset_[i] * keep - out[i];
            shown_ = predictor;
            switched_ns_ = display_ns;
        }
        const double keep = remaining(display_ns, tau);
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = out[i] + offset_[i] * keep;
        return out;
    }

private:
    double remaining(int64_t display_ns, double tau) const {
        return std::exp(-std::max(double(display_ns - switched_ns_) * 1e-9, 0.0) / tau);
    }

    Predictor shown_;
    int64_t switched_ns_ = 0;
    Joints offset_{};
};

} // namespace hand_prediction
