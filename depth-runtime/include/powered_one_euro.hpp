#pragma once
#include "hand_pose_predictor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>
#include <string>

namespace ume_processing {

using Joints = hand_prediction::AdaptiveRigidPredictor::Joints;
using hand_prediction::Rotation;
using hand_prediction::Vec3;

struct Quat {
    double w = 1, x = 0, y = 0, z = 0;

    Quat conjugate() const { return {w, -x, -y, -z}; }
    Quat operator*(const Quat& b) const {
        return {w * b.w - x * b.x - y * b.y - z * b.z,
                w * b.x + x * b.w + y * b.z - z * b.y,
                w * b.y - x * b.z + y * b.w + z * b.x,
                w * b.z + x * b.y - y * b.x + z * b.w};
    }
    Quat normalized() const {
        const double n = std::sqrt(w * w + x * x + y * y + z * z);
        if (n < 1e-12) return {1, 0, 0, 0};
        return {w / n, x / n, y / n, z / n};
    }
    Vec3 rotate(Vec3 v) const {
        const Vec3 u{x, y, z};
        const Vec3 t = u.cross(v) * 2.0;
        return v + t * w + u.cross(t);
    }
};

inline Quat sameHemisphere(Quat q, Quat ref) {
    return (q.w * ref.w + q.x * ref.x + q.y * ref.y + q.z * ref.z) < 0.0
               ? Quat{-q.w, -q.x, -q.y, -q.z}
               : q;
}

inline Quat slerp(Quat a, Quat b, double t) {
    b = sameHemisphere(b, a);
    const double d = std::clamp(a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z, -1.0, 1.0);
    if (d > 0.9995) {
        return Quat{a.w + t * (b.w - a.w), a.x + t * (b.x - a.x),
                    a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)}
            .normalized();
    }
    const double th = std::acos(d);
    const double s = std::sin(th);
    const double wa = std::sin((1.0 - t) * th) / s;
    const double wb = std::sin(t * th) / s;
    return Quat{wa * a.w + wb * b.w, wa * a.x + wb * b.x,
                wa * a.y + wb * b.y, wa * a.z + wb * b.z}
        .normalized();
}

inline Vec3 rotvec(Quat a, Quat b) {
    Quat d = b * a.conjugate();
    if (d.w < 0.0) d = {-d.w, -d.x, -d.y, -d.z};
    const Vec3 v{d.x, d.y, d.z};
    const double s = v.norm();
    if (s < 1e-9) return {};
    const double angle = 2.0 * std::atan2(s, d.w);
    return v * (angle / s);
}

inline Quat quatFromAxisAngle(Vec3 rot) {
    const double angle = rot.norm();
    if (angle < 1e-9) return {1, 0, 0, 0};
    const Vec3 axis = rot * (1.0 / angle);
    const double half = 0.5 * angle;
    const double s = std::sin(half);
    return {std::cos(half), axis.x * s, axis.y * s, axis.z * s};
}

inline Quat quatFromRotation(const Rotation& m) {
    const double m00 = m.x.x, m11 = m.y.y, m22 = m.z.z;
    const double m01 = m.y.x, m02 = m.z.x, m10 = m.x.y, m12 = m.z.y, m20 = m.x.z, m21 = m.y.z;
    Quat q;
    const double tr = m00 + m11 + m22;
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        q = {0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s};
    } else if (m00 > m11 && m00 > m22) {
        const double s = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
        q = {(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s};
    } else if (m11 > m22) {
        const double s = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
        q = {(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s};
    } else {
        const double s = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
        q = {(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s};
    }
    return q.normalized();
}

// Minimum-arc quaternion rotating unit vector `from` to unit vector `to`.
inline Quat quatFromTo(Vec3 from, Vec3 to) {
    const double fn = from.norm(), tn = to.norm();
    if (fn < 1e-9 || tn < 1e-9) return {1, 0, 0, 0};
    from = from * (1.0 / fn);
    to = to * (1.0 / tn);
    const double d = std::clamp(from.dot(to), -1.0, 1.0);
    if (d > 0.999999) return {1, 0, 0, 0};
    if (d < -0.999999) {
        Vec3 ortho = std::abs(from.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        Vec3 axis = from.cross(ortho);
        const double an = axis.norm();
        if (an < 1e-9) return {0, 1, 0, 0};
        axis = axis * (1.0 / an);
        return {0.0, axis.x, axis.y, axis.z};
    }
    const Vec3 c = from.cross(to);
    return Quat{1.0 + d, c.x, c.y, c.z}.normalized();
}

inline Quat palmQuat(const Joints& raw) {
    Vec3 y = raw[9] - raw[0];
    const double yn = y.norm();
    if (yn < 1e-6) return {1, 0, 0, 0};
    y = y * (1.0 / yn);
    Vec3 z = (raw[5] - raw[17]).cross(y);
    const double zn = z.norm();
    if (zn < 1e-6) return {1, 0, 0, 0};
    z = z * (1.0 / zn);
    return quatFromRotation({y.cross(z), y, z});
}

// ------------------------------------------------------------------ PoweredOneEuroFilterV3

struct PoweredParams {
    double min_cutoff_hz = 0.6;
    double d_cutoff_hz = 5.0;
    double beta = 7.5;
    double power = 3.5;
    double gain = 1.0;
    double speed_offset = 0.88;
    double jitter_ratio = 3.0;

    double cutoff(double speed) const {
        const double c = min_cutoff_hz +
                         beta * (std::pow(speed + speed_offset, power) - std::pow(speed_offset, power));
        return std::max(c, 1e-3);
    }
};

struct FilterPreset {
    PoweredParams root_pos;
    PoweredParams root_rot;
    PoweredParams joint_rot;
    double max_speed = 3.5;
};

inline FilterPreset filterPreset(const std::string& name) {
    if (name == "mr") {
        // Meta HandsMR30hzUpsamplingV204
        return {{0.6, 6.0, 8.0, 3.5, 1.0, 0.88, 3.0},
                {0.3, 6.0, 0.5, 2.25, 0.95, 0.5, 3.0},
                {0.3, 6.0, 0.5, 2.25, 0.95, 0.45, 3.0},
                3.5};
    }
    if (name == "fmm") {
        // Meta HandsFMM60hzUpsamplingV204 (fast motion)
        return {{0.55, 3.5, 5.33, 3.5, 1.0, 0.87, 3.0},
                {0.2, 6.0, 0.4, 2.0, 1.0, 0.5, 3.0},
                {0.25, 6.0, 0.5, 2.0, 0.95, 0.45, 3.0},
                5.0};
    }
    // Default: Meta HandsVR30hzUpsamplingV204
    return {{0.6, 5.0, 7.5, 3.5, 1.0, 0.88, 3.0},
            {0.25, 6.0, 0.5, 2.0, 0.95, 0.5, 3.0},
            {0.25, 6.0, 0.5, 2.0, 0.95, 0.45, 3.0},
            3.5};
}

namespace detail {
inline double lowpassAlpha(double cutoff, double dt) {
    constexpr double two_pi = 6.283185307179586;
    return dt / (dt + 1.0 / (two_pi * cutoff));
}
inline double smoothingAlpha(const PoweredParams& p, double speed, double dt) {
    return std::clamp(p.gain * lowpassAlpha(p.cutoff(speed), dt), 0.0, 1.0);
}
inline double jitterWeight(double raw_speed, double dev_speed, double ratio) {
    if (dev_speed <= 1e-9 || ratio <= 0.0) return 1.0;
    return std::min(1.0, raw_speed / (ratio * dev_speed));
}
}  // namespace detail

class PoweredOneEuroVec3 {
public:
    explicit PoweredOneEuroVec3(PoweredParams p = {}) : p_(p) {}
    void setParams(PoweredParams p) { p_ = p; }
    void reset() { init_ = false; }
    double speed() const { return speed_; }

    Vec3 filter(Vec3 x, int64_t t_ns) {
        if (!init_) {
            init_ = true;
            y_ = last_ = x;
            v_ = {};
            speed_ = 0.0;
            t_ = t_ns;
            return x;
        }
        const double dt = double(t_ns - t_) * 1e-9;
        if (dt <= 0.0) return y_;
        t_ = t_ns;
        const Vec3 raw = x - last_;
        const Vec3 dev = x - y_;
        const double w = detail::jitterWeight(raw.norm() / dt, dev.norm() / dt, p_.jitter_ratio);
        const Vec3 d = raw * w + dev * (1.0 - w);
        v_ = v_ + (d * (1.0 / dt) - v_) * detail::lowpassAlpha(p_.d_cutoff_hz, dt);
        speed_ = v_.norm();
        y_ = y_ + (x - y_) * detail::smoothingAlpha(p_, speed_, dt);
        last_ = x;
        return y_;
    }

private:
    PoweredParams p_;
    bool init_ = false;
    Vec3 y_{}, last_{}, v_{};
    double speed_ = 0.0;
    int64_t t_ = 0;
};

class PoweredOneEuroQuat {
public:
    explicit PoweredOneEuroQuat(PoweredParams p = {}) : p_(p) {}
    void setParams(PoweredParams p) { p_ = p; }
    void reset() { init_ = false; }
    double speed() const { return speed_; }

    Quat filter(Quat x, int64_t t_ns) {
        if (!init_) {
            init_ = true;
            y_ = last_ = x.normalized();
            v_ = {};
            speed_ = 0.0;
            t_ = t_ns;
            return y_;
        }
        const double dt = double(t_ns - t_) * 1e-9;
        if (dt <= 0.0) return y_;
        t_ = t_ns;
        x = sameHemisphere(x.normalized(), y_);
        const Vec3 raw = rotvec(last_, x);
        const Vec3 dev = rotvec(y_, x);
        const double w = detail::jitterWeight(raw.norm() / dt, dev.norm() / dt, p_.jitter_ratio);
        const Vec3 d = raw * w + dev * (1.0 - w);
        v_ = v_ + (d * (1.0 / dt) - v_) * detail::lowpassAlpha(p_.d_cutoff_hz, dt);
        speed_ = v_.norm();
        y_ = slerp(y_, x, detail::smoothingAlpha(p_, speed_, dt));
        last_ = x;
        return y_;
    }

private:
    PoweredParams p_;
    bool init_ = false;
    Quat y_{}, last_{};
    Vec3 v_{};
    double speed_ = 0.0;
    int64_t t_ = 0;
};

// ------------------------------------------------------------------ Kinematic Hand Filter

// Filters a 21-joint MediaPipe-order hand in world space the Meta/UmeFrame way:
//   - Wrist position with PoweredOneEuroVec3 (root_pos)
//   - Palm orientation with PoweredOneEuroQuat (root_rot)
//   - Each finger bone's direction in palm-local space as a rotation from +Y, filtered with
//     PoweredOneEuroQuat (joint_rot), then rebuilt via forward kinematics using EMA bone lengths.
//   - Knuckle bases (MCPs 1, 5, 9, 13, 17) are lightly filtered in palm-local space so the palm
//     stays rigid.
class PoweredHandFilter {
public:
    explicit PoweredHandFilter(const FilterPreset& preset = filterPreset("vr")) { setPreset(preset); }

    void setPreset(const FilterPreset& preset) {
        wrist_pos_.setParams(preset.root_pos);
        wrist_rot_.setParams(preset.root_rot);
        for (auto& f : bone_rot_) f.setParams(preset.joint_rot);
        for (auto& f : base_pos_) f.setParams(preset.root_pos);
    }

    void reset() {
        init_ = false;
        wrist_pos_.reset();
        wrist_rot_.reset();
        for (auto& f : bone_rot_) f.reset();
        for (auto& f : base_pos_) f.reset();
    }

    Joints filter(const Joints& raw, int64_t t_ns) {
        const Vec3 wpos = raw[0];
        const Quat wrot = palmQuat(raw);
        const Quat winv = wrot.conjugate();

        // Update EMA bone lengths (same 0.85/0.15 stability as AdaptiveRigidPredictor).
        for (size_t child = 1; child < 21; ++child) {
            const double len = (raw[child] - raw[parent(child)]).norm();
            if (len > 1e-5) {
                lengths_[child - 1] = init_ ? (0.85 * lengths_[child - 1] + 0.15 * len) : len;
            }
        }

        // Convert to wrist-local space.
        Joints local{};
        for (size_t j = 0; j < 21; ++j) local[j] = winv.rotate(raw[j] - wpos);

        // Filter knuckle bases (1, 5, 9, 13, 17) in wrist-local space.
        static constexpr size_t kBases[5] = {1, 5, 9, 13, 17};
        Joints filt_local{};
        filt_local[0] = {0, 0, 0};
        for (int f = 0; f < 5; ++f) {
            const size_t b = kBases[f];
            filt_local[b] = base_pos_[f].filter(local[b], t_ns);
            // Enforce wrist -> base bone length.
            const double bn = filt_local[b].norm();
            if (bn > 1e-6 && lengths_[b - 1] > 1e-6)
                filt_local[b] = filt_local[b] * (lengths_[b - 1] / bn);
        }

        // Filter each phalanx bone direction as a quaternion in wrist-local space, then FK rebuild.
        static constexpr Vec3 kRefDir{0.0, 1.0, 0.0};
        for (int f = 0; f < 5; ++f) {
            const size_t base = kBases[f];
            for (int k = 1; k <= 3; ++k) {
                const size_t idx = base + size_t(k);
                const size_t par = idx - 1;
                const Vec3 seg = local[idx] - local[par];
                const double sn = seg.norm();
                Quat q = sn > 1e-6 ? quatFromTo(kRefDir, seg * (1.0 / sn)) : Quat{1, 0, 0, 0};
                q = bone_rot_[idx].filter(q, t_ns);
                const Vec3 dir = q.rotate(kRefDir);
                const double len = lengths_[idx - 1] > 1e-6 ? lengths_[idx - 1] : sn;
                filt_local[idx] = filt_local[par] + dir * len;
            }
        }

        const Vec3 fpos = wrist_pos_.filter(wpos, t_ns);
        const Quat frot = wrist_rot_.filter(wrot, t_ns);
        init_ = true;

        Joints out{};
        for (size_t j = 0; j < 21; ++j) out[j] = fpos + frot.rotate(filt_local[j]);
        return out;
    }

private:
    static size_t parent(size_t child) { return child % 4 == 1 ? 0 : child - 1; }

    bool init_ = false;
    PoweredOneEuroVec3 wrist_pos_;
    PoweredOneEuroQuat wrist_rot_;
    std::array<PoweredOneEuroVec3, 5> base_pos_;
    std::array<PoweredOneEuroQuat, 21> bone_rot_;
    std::array<double, 20> lengths_{};
};

// ------------------------------------------------------------------ Stereo <-> Mono View-Change Easer

// Eases small (< 6 cm) depth/position jumps when tracking switches between 2 cameras (stereo)
// and 1 camera (mono), using a quadratic fade over `ease_ms` (UmeFrame default: 250 ms).
class ViewChangeEaser {
public:
    explicit ViewChangeEaser(double ease_ms = 250.0) : ease_ms_(ease_ms) {}
    void setEaseMs(double ms) { ease_ms_ = ms; }
    void reset() {
        last_views_ = 0;
        out_ts_ = 0;
        off_ts_ = 0;
        off_ = {};
        out_c_ = {};
        vel_ = {};
    }

    Joints apply(const Joints& in, bool stereo, int64_t ts_ns) {
        const int views = stereo ? 2 : 1;
        const Vec3 c = centroid(in);
        if (ease_ms_ > 0.0) {
            if (last_views_ > 0 && views != last_views_ && out_ts_ > 0 && ts_ns > out_ts_) {
                const double dt = double(ts_ns - out_ts_) * 1e-9;
                const Vec3 predicted = dt < 0.1 ? (out_c_ + vel_ * dt) : out_c_;
                const Vec3 jump = predicted - c;
                if (jump.norm() < 0.06) {
                    off_ = jump;
                    off_ts_ = ts_ns;
                } else {
                    off_ts_ = 0;
                }
            }
            last_views_ = views;
        }
        Vec3 active_off{};
        if (off_ts_ > 0) {
            const double k = 1.0 - double(ts_ns - off_ts_) * 1e-6 / ease_ms_;
            if (k > 0.0) active_off = off_ * (k * k);
            else off_ts_ = 0;
        }
        Joints out{};
        for (size_t j = 0; j < 21; ++j) out[j] = in[j] + active_off;

        const Vec3 new_c = c + active_off;
        if (out_ts_ > 0 && ts_ns > out_ts_) {
            const double dt = double(ts_ns - out_ts_) * 1e-9;
            if (dt > 0.004 && dt < 0.2) {
                Vec3 v = (new_c - out_c_) * (1.0 / dt);
                const double vn = v.norm();
                if (vn > 3.5) v = v * (3.5 / vn);
                vel_ = vel_ + (v - vel_) * 0.5;
            } else {
                vel_ = {};
            }
        }
        out_c_ = new_c;
        out_ts_ = ts_ns;
        return out;
    }

private:
    static Vec3 centroid(const Joints& j) {
        Vec3 c{};
        for (const auto& p : j) c = c + p;
        return c * (1.0 / 21.0);
    }

    double ease_ms_ = 250.0;
    int last_views_ = 0;
    int64_t out_ts_ = 0;
    int64_t off_ts_ = 0;
    Vec3 off_{}, out_c_{}, vel_{};
};

// ------------------------------------------------------------------ Buffered Interpolator + Braking

// UmeFrame-style buffered time-domain interpolation between smoothed 30 Hz frames, with:
//   - Smoothly slewed clock mapping (max 2% rate) so show-time never steps
//   - Auto delay = usual lateness + one camera interval + 2 ms (or fixed override)
//   - Bounded late-frame extrapolation (default 20 ms) with deceleration braking
//     (85% of 150 ms fading peak speed) so stopping a fast hand never overshoots.
class HandInterpolator {
public:
    struct Config {
        double delay_ms = 0.0;         // 0 = auto (late_ms + gap_ms + 2 ms)
        double extrapolate_ms = 20.0;  // max carry-on when newest frame is late
        double brake_strength = 2.0;   // deceleration braking exponent (0 = off)
    };

    HandInterpolator() = default;
    explicit HandInterpolator(Config cfg) : cfg_(cfg) {}
    void setConfig(Config cfg) { cfg_ = cfg; }

    void reset() {
        buf_.clear();
        off_set_ = false;
        off_show_set_ = false;
        off_min_ = 0.0;
        off_show_ = 0.0;
        late_ms_ = 0.0;
        gap_ms_ = 33.3;
        delay_eased_ = 0.0;
        last_show_ns_ = 0;
        brake_have_ = false;
        brake_t_ns_ = 0;
        brake_peak_v_ = 0.0;
        lengths_init_ = false;
    }

    // Add a new smoothed world-space camera frame.
    void addFrame(const Joints& joints, int64_t capture_ns, int64_t arrived_ns) {
        if (!buf_.empty() && capture_ns <= buf_.back().ts) return;

        // Update EMA bone lengths for FK enforcement during interpolation.
        for (size_t child = 1; child < 21; ++child) {
            const double len = (joints[child] - joints[parent(child)]).norm();
            if (len > 1e-5) {
                lengths_[child - 1] = lengths_init_ ? (0.85 * lengths_[child - 1] + 0.15 * len) : len;
            }
        }
        lengths_init_ = true;

        const double off = double(arrived_ns - capture_ns) * 1e-6;
        if (!off_set_) {
            off_min_ = off;
            off_set_ = true;
            late_ms_ = 2.0;
        } else {
            if (off < off_min_) {
                off_min_ = off;
            } else {
                // Slow upward drift tracking (handles clock drift or rising latency).
                off_min_ += 0.002 * (off - off_min_);
            }
            const double late = std::max(0.0, off - off_min_);
            late_ms_ += (late > late_ms_ ? 0.25 : 0.03) * (late - late_ms_);
            late_ms_ = std::clamp(late_ms_, 0.0, 25.0);
        }

        if (!buf_.empty()) {
            const double gap = double(capture_ns - buf_.back().ts) * 1e-6;
            if (gap > 5.0 && gap < 120.0) {
                gap_ms_ += 0.1 * (gap - gap_ms_);
            }
        }

        buf_.push_back({capture_ns, arrived_ns, joints});
        constexpr int64_t kKeepNs = 400'000'000;
        while (buf_.size() > 6 || (buf_.size() > 2 && buf_.back().ts - buf_[1].ts > kKeepNs)) {
            buf_.pop_front();
        }
    }

    // Evaluate smoothly at current monotonic time `now_ns`.
    bool evaluate(int64_t now_ns, Joints& out) {
        if (buf_.empty()) return false;
        if (buf_.size() == 1) {
            out = buf_.back().joints;
            return true;
        }

        // Smoothly slew off_show_ toward off_min_ at max 2% rate (no jumps).
        if (!off_show_set_ || std::abs(off_min_ - off_show_) > 100.0) {
            off_show_ = off_min_;
            off_show_set_ = true;
        } else if (last_show_ns_ > 0 && now_ns > last_show_ns_) {
            const double dt_ms = std::min(double(now_ns - last_show_ns_) * 1e-6, 50.0);
            const double step = 0.02 * dt_ms;
            off_show_ += std::clamp(off_min_ - off_show_, -step, step);
        }

        const double target_delay = cfg_.delay_ms > 0.0 ? cfg_.delay_ms : (late_ms_ + gap_ms_ + 2.0);
        if (delay_eased_ <= 0.0) delay_eased_ = target_delay;
        else delay_eased_ += (target_delay > delay_eased_ ? 0.3 : 0.05) * (target_delay - delay_eased_);

        const double show = double(now_ns) - (off_show_ + delay_eased_) * 1e6;

        // Track hand speed for deceleration braking when extrapolating past newest frame.
        const Sample& prev = buf_[buf_.size() - 2];
        const Sample& curr = buf_.back();
        const double step_dt = std::max(double(curr.ts - prev.ts) * 1e-9, 1e-4);
        const double cur_speed = (curr.joints[0] - prev.joints[0]).norm() / step_dt;
        double brake_k = 1.0;
        if (cfg_.brake_strength > 0.0) {
            const double dt_s = brake_have_ && now_ns > brake_t_ns_
                                    ? std::clamp(double(now_ns - brake_t_ns_) * 1e-9, 0.0, 0.1)
                                    : 0.0;
            brake_t_ns_ = now_ns;
            brake_have_ = true;
            const double fade = std::exp(-dt_s / 0.15);
            brake_peak_v_ = std::max(cur_speed, brake_peak_v_ * fade);
            const double knee = 0.85 * brake_peak_v_;
            if (brake_peak_v_ > 1e-4 && cur_speed < knee) {
                brake_k = std::pow(cur_speed / knee, cfg_.brake_strength);
            }
        }
        last_show_ns_ = now_ns;

        // Find bracketing pair [ia, ia+1].
        if (show <= double(buf_.front().ts)) {
            out = buf_.front().joints;
            return true;
        }
        for (size_t i = 0; i + 1 < buf_.size(); ++i) {
            if (double(buf_[i].ts) <= show && show <= double(buf_[i + 1].ts)) {
                const double span = double(buf_[i + 1].ts - buf_[i].ts);
                const double t = span > 1.0 ? std::clamp((show - double(buf_[i].ts)) / span, 0.0, 1.0) : 1.0;
                out = blendJoints(buf_[i].joints, buf_[i + 1].joints, t);
                return true;
            }
        }

        // Past newest frame: bounded extrapolation with deceleration braking.
        const double over_ms = std::min((show - double(curr.ts)) * 1e-6, std::max(0.0, cfg_.extrapolate_ms));
        const double t = 1.0 + (over_ms * 1e-3 / step_dt) * brake_k;
        out = blendJoints(prev.joints, curr.joints, t);
        return true;
    }

private:
    struct Sample {
        int64_t ts = 0;
        int64_t arrived = 0;
        Joints joints{};
    };

    static size_t parent(size_t child) { return child % 4 == 1 ? 0 : child - 1; }

    Joints blendJoints(const Joints& a, const Joints& b, double t) const {
        Joints out{};
        for (size_t j = 0; j < 21; ++j) out[j] = a[j] + (b[j] - a[j]) * t;
        // Preserve bone lengths through linear/extrapolated blend.
        if (lengths_init_) {
            for (size_t child = 1; child < 21; ++child) {
                const Vec3 origin = out[parent(child)];
                const Vec3 bone = out[child] - origin;
                const double len = bone.norm();
                if (len > 1e-6 && lengths_[child - 1] > 1e-6) {
                    out[child] = origin + bone * (lengths_[child - 1] / len);
                }
            }
        }
        return out;
    }

    Config cfg_;
    std::deque<Sample> buf_;
    bool off_set_ = false, off_show_set_ = false;
    double off_min_ = 0.0, off_show_ = 0.0;
    double late_ms_ = 0.0, gap_ms_ = 33.3, delay_eased_ = 0.0;
    int64_t last_show_ns_ = 0;
    bool brake_have_ = false;
    int64_t brake_t_ns_ = 0;
    double brake_peak_v_ = 0.0;
    bool lengths_init_ = false;
    std::array<double, 20> lengths_{};
};


// ------------------------------------------------------------------ Braked Rigid Palm Predictor

// Low-latency display-time predictor on top of PoweredHandFilter + ViewChangeEaser:
//   - Keeps finger poses cleanly in the PoweredHandFilter palm-local frame (zero finger overshoot)
//   - Predicts ONLY rigid palm position & rotation forward to display time (now + ahead),
//     capped at max_horizon_s (default 65 ms)
//   - Uses UmeFrame's adaptive velocity window (160 ms calm vs 35 ms reactive) + deceleration
//     braking (85% of 150 ms fading peak speed) + quadratic still-hand gate
//   - Exponentially decays any 30-90 Hz arrival snap over snap_tau_s (default 20 ms)
class BrakedRigidPredictor {
public:
    struct Config {
        double max_horizon_s = 0.065;
        double snap_tau_s = 0.020;
        double brake_strength = 2.0;
        double max_lin_speed = 3.5;
        double max_ang_speed = 8.0;
        // lsq_frames > 0 selects the fitted predictor: velocity = least-squares slope over the last
        // lsq_frames filtered results (no brake), extrapolated on a saturating curve
        // gain * tau * (1 - exp(-h / tau)) instead of a straight line. Tuned offline on live logs
        // (2026-12-13): same lag as the braked mode with far less turnaround overshoot.
        int lsq_frames = 0;
        double sat_gain = 2.0;
        double sat_tau_s = 0.045;
        // keep_lag_s > 0: predict to (display - keep_lag_s) instead of capping the horizon, so the shown hand
        // keeps moving between results (a capped horizon freezes it and steps at each new result).
        double keep_lag_s = 0.0;
    };

    BrakedRigidPredictor() = default;
    explicit BrakedRigidPredictor(Config cfg) : cfg_(cfg) {}
    void setConfig(Config cfg) { cfg_ = cfg; }

    void reset() {
        hist_.clear();
        have_shown_ = false;
        switched_ns_ = 0;
        snap_off_ = {};
        brake_have_ = false;
        brake_t_ns_ = 0;
        brake_peak_v_ = 0.0;
        brake_peak_w_ = 0.0;
        lin_vel_ = {};
        ang_vel_ = {};
    }

    void addFrame(const Joints& smoothed, int64_t capture_ns, int64_t now_ns) {
        if (!hist_.empty() && capture_ns <= hist_.back().ts) return;

        // Capture what was being shown right before switching to the new frame, for snap easing.
        Joints prev_shown{};
        const bool had = have_shown_ && evaluateRaw(now_ns, prev_shown);
        if (had) {
            const double keep = remaining(now_ns);
            for (size_t i = 0; i < 21; ++i) prev_shown[i] = prev_shown[i] + snap_off_[i] * keep;
        }

        const Vec3 palm = (smoothed[0] + smoothed[5] + smoothed[9] + smoothed[13] + smoothed[17]) * 0.2;
        const Quat rot = palmQuat(smoothed);
        const Quat inv = rot.conjugate();
        Joints local{};
        for (size_t i = 0; i < 21; ++i) local[i] = inv.rotate(smoothed[i] - palm);

        hist_.push_back({capture_ns, palm, rot, local});
        constexpr int64_t kKeepNs = 260'000'000;
        while (hist_.size() > 16 || (hist_.size() > 2 && hist_.back().ts - hist_[1].ts > kKeepNs)) {
            hist_.pop_front();
        }
        updateVelocity(capture_ns);

        if (had && cfg_.snap_tau_s > 0.0) {
            Joints next_raw{};
            if (evaluateRaw(now_ns, next_raw)) {
                for (size_t i = 0; i < 21; ++i) snap_off_[i] = prev_shown[i] - next_raw[i];
                switched_ns_ = now_ns;
            }
        } else {
            snap_off_ = {};
            switched_ns_ = now_ns;
        }
        have_shown_ = true;
    }

    bool evaluate(int64_t display_ns, Joints& out) const {
        if (!evaluateRaw(display_ns, out)) return false;
        if (cfg_.snap_tau_s > 0.0 && switched_ns_ > 0) {
            const double keep = remaining(display_ns);
            if (keep > 1e-4) {
                for (size_t i = 0; i < 21; ++i) out[i] = out[i] + snap_off_[i] * keep;
            }
        }
        return true;
    }

private:
    struct Sample {
        int64_t ts = 0;
        Vec3 palm{};
        Quat rot{};
        Joints local{};
    };

    static Vec3 gated(Vec3 v, double thresh) {
        const double sp = v.norm();
        const double g = sp / (sp + thresh);
        return v * (g * g);
    }

    void velOver(int64_t window_ns, Vec3& v, Vec3& w) const {
        v = w = {};
        if (hist_.size() < 2) return;
        const Sample& b = hist_.back();
        size_t j = hist_.size() - 2;
        while (j > 0 && b.ts - hist_[j].ts < window_ns) --j;
        const Sample& a = hist_[j];
        const double dt = double(b.ts - a.ts) * 1e-9;
        if (dt <= 1e-4) return;
        v = (b.palm - a.palm) * (1.0 / dt);
        w = rotvec(a.rot, b.rot) * (1.0 / dt);
    }

    void fitVelocity() {
        const size_t n = std::min<size_t>(hist_.size(), size_t(cfg_.lsq_frames));
        const Sample& b = hist_.back();
        const size_t first = hist_.size() - n;
        double mt = 0.0;
        for (size_t i = first; i < hist_.size(); ++i) mt += double(hist_[i].ts - b.ts) * 1e-9;
        mt /= double(n);
        Vec3 mp{}, mr{};
        std::vector<Vec3> rv(n);
        for (size_t i = first; i < hist_.size(); ++i) {
            rv[i - first] = rotvec(b.rot, hist_[i].rot);
            mp = mp + hist_[i].palm * (1.0 / double(n));
            mr = mr + rv[i - first] * (1.0 / double(n));
        }
        double stt = 0.0;
        Vec3 stp{}, str{};
        for (size_t i = first; i < hist_.size(); ++i) {
            const double t = double(hist_[i].ts - b.ts) * 1e-9 - mt;
            stt += t * t;
            stp = stp + (hist_[i].palm - mp) * t;
            str = str + (rv[i - first] - mr) * t;
        }
        Vec3 v{}, w{};
        if (stt > 1e-8) {
            v = stp * (1.0 / stt);
            w = str * (1.0 / stt);
        }
        const double vn = v.norm();
        if (vn > cfg_.max_lin_speed) v = v * (cfg_.max_lin_speed / vn);
        const double wn = w.norm();
        if (wn > cfg_.max_ang_speed) w = w * (cfg_.max_ang_speed / wn);
        lin_vel_ = v;
        ang_vel_ = w;
    }

    void updateVelocity(int64_t now_ns) {
        if (hist_.size() < 2) {
            lin_vel_ = ang_vel_ = {};
            return;
        }
        if (cfg_.lsq_frames > 0) {
            fitVelocity();
            return;
        }
        // Adaptive window: 160 ms calm when steady, 35 ms quick when starting/stopping/turning.
        Vec3 vs{}, ws{}, vl{}, wl{};
        velOver(35'000'000, vs, ws);
        velOver(160'000'000, vl, wl);
        double k = std::clamp(((vs - vl).norm() - 0.04) / 0.16, 0.0, 1.0);
        k = k * k * (3.0 - 2.0 * k);
        Vec3 v = vl + (vs - vl) * k;
        double kw = std::clamp(((ws - wl).norm() - 0.30) / 1.20, 0.0, 1.0);
        kw = kw * kw * (3.0 - 2.0 * kw);
        Vec3 w = wl + (ws - wl) * kw;

        const double vn = v.norm();
        if (vn > cfg_.max_lin_speed) v = v * (cfg_.max_lin_speed / vn);
        const double wn = w.norm();
        if (wn > cfg_.max_ang_speed) w = w * (cfg_.max_ang_speed / wn);

        // Deceleration braking (UmeFrame: 85% of 150 ms fading peak).
        if (cfg_.brake_strength > 0.0) {
            const double dt_s = brake_have_ && now_ns > brake_t_ns_
                                    ? std::clamp(double(now_ns - brake_t_ns_) * 1e-9, 0.0, 0.1)
                                    : 0.0;
            brake_t_ns_ = now_ns;
            brake_have_ = true;
            const double fade = std::exp(-dt_s / 0.15);
            auto brake = [&](Vec3& vec, double& peak) {
                const double sp = vec.norm();
                peak = std::max(sp, peak * fade);
                const double knee = 0.85 * peak;
                if (peak > 1e-4 && sp < knee) {
                    vec = vec * std::pow(sp / knee, cfg_.brake_strength);
                }
            };
            brake(v, brake_peak_v_);
            brake(w, brake_peak_w_);
        }
        lin_vel_ = v;
        ang_vel_ = w;
    }

    bool evaluateRaw(int64_t display_ns, Joints& out) const {
        if (hist_.empty()) return false;
        const Sample& cur = hist_.back();
        const double dt = double(display_ns - cur.ts) * 1e-9;
        // Fade prediction gently if updates stall past 120 ms.
        const double stale = std::clamp((dt - 0.120) / 0.080, 0.0, 1.0);
        const double decay = 1.0 - stale * stale * (3.0 - 2.0 * stale);
        const double h = std::clamp(dt - cfg_.keep_lag_s, 0.0, cfg_.max_horizon_s) * decay;

        Vec3 dp{}, dr{};
        if (cfg_.lsq_frames > 0) {
            const double tau = std::max(cfg_.sat_tau_s, 1e-3);
            const double g = cfg_.sat_gain * tau * (1.0 - std::exp(-h / tau));
            dp = gated(lin_vel_, 0.030) * g;
            if (dp.norm() > 0.10) dp = dp * (0.10 / dp.norm());
            // Rotation: same fitted velocity, half the gain (not tuned offline; kept conservative).
            dr = gated(ang_vel_, 0.25) * (0.5 * g);
            if (dr.norm() > 0.50) dr = dr * (0.50 / dr.norm());
        } else {
            dp = gated(lin_vel_, 0.030) * (0.95 * h);
            if (dp.norm() > 0.065) dp = dp * (0.065 / dp.norm());
            dr = gated(ang_vel_, 0.25) * (0.85 * h);
            if (dr.norm() > 0.50) dr = dr * (0.50 / dr.norm());
        }

        const Vec3 palm = cur.palm + dp;
        const Quat rot = (quatFromAxisAngle(dr) * cur.rot).normalized();
        for (size_t i = 0; i < 21; ++i) out[i] = palm + rot.rotate(cur.local[i]);
        return true;
    }

    double remaining(int64_t t_ns) const {
        if (!(cfg_.snap_tau_s > 0.0)) return 0.0;
        return std::exp(-std::max(double(t_ns - switched_ns_) * 1e-9, 0.0) / cfg_.snap_tau_s);
    }

    Config cfg_;
    std::deque<Sample> hist_;
    Vec3 lin_vel_{}, ang_vel_{};
    bool brake_have_ = false;
    int64_t brake_t_ns_ = 0;
    double brake_peak_v_ = 0.0, brake_peak_w_ = 0.0;
    bool have_shown_ = false;
    int64_t switched_ns_ = 0;
    Joints snap_off_{};
};

}  // namespace ume_processing
