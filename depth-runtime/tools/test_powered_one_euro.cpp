#include "powered_one_euro.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>

using namespace ume_processing;

namespace {

Joints makeHand(Vec3 wrist, double finger_bend = 0.0) {
    Joints j{};
    j[0] = wrist;
    // 5 fingers: thumb (1..4), index (5..8), middle (9..12), ring (13..16), pinky (17..20)
    const double xs[5] = {-0.035, -0.025, 0.0, 0.022, 0.042};
    const double base_y[5] = {0.035, 0.085, 0.092, 0.085, 0.072};
    const double seg_len[5][3] = {
        {0.030, 0.028, 0.024},
        {0.038, 0.024, 0.020},
        {0.042, 0.026, 0.021},
        {0.038, 0.024, 0.020},
        {0.030, 0.020, 0.018},
    };
    for (int f = 0; f < 5; ++f) {
        const size_t b = size_t(1 + f * 4);
        j[b] = wrist + Vec3{xs[f], base_y[f], 0.0};
        Vec3 cur = j[b];
        double ang = 0.0;
        for (int k = 0; k < 3; ++k) {
            ang += finger_bend;
            Vec3 dir{0.0, std::cos(ang), std::sin(ang)};
            cur = cur + dir * seg_len[f][k];
            j[b + size_t(k + 1)] = cur;
        }
    }
    return j;
}

void testStillJitterSuppression() {
    PoweredHandFilter filt(filterPreset("vr"));
    const int64_t dt_ns = 33'333'333;
    double raw_rms = 0.0, filt_rms = 0.0;
    const int N = 90;
    for (int i = 0; i < N; ++i) {
        const double s = (i % 2 == 0) ? 1.0 : -1.0;
        Joints raw = makeHand({0.0, 0.0, -0.4});
        // Add +/- 3 mm alternating jitter on all joints.
        for (auto& p : raw) p = p + Vec3{0.003 * s, -0.002 * s, 0.003 * s};
        const Joints out = filt.filter(raw, int64_t(i) * dt_ns);
        if (i >= 15) {
            const Vec3 truth = makeHand({0.0, 0.0, -0.4})[8];
            raw_rms += (raw[8] - truth).dot(raw[8] - truth);
            filt_rms += (out[8] - truth).dot(out[8] - truth);
        }
    }
    raw_rms = std::sqrt(raw_rms / (N - 15));
    filt_rms = std::sqrt(filt_rms / (N - 15));
    std::printf("still jitter RMS (index tip): raw=%.2f mm -> filtered=%.2f mm\n", raw_rms * 1000.0, filt_rms * 1000.0);
    assert(filt_rms < raw_rms * 0.25);
}

void testBoneLengthPreservation() {
    PoweredHandFilter filt(filterPreset("vr"));
    const int64_t dt_ns = 33'333'333;
    const Joints ref = makeHand({0.0, 0.0, -0.4}, 0.0);
    const double expected_len = (ref[8] - ref[7]).norm();
    for (int i = 0; i < 40; ++i) {
        const double bend = 0.02 * i;
        const Joints raw = makeHand({0.01 * i, 0.0, -0.4}, bend);
        const Joints out = filt.filter(raw, int64_t(i) * dt_ns);
        const double got_len = (out[8] - out[7]).norm();
        assert(std::abs(got_len - expected_len) < 1e-4);
    }
    std::printf("bone length preservation: OK (%.2f mm)\n", expected_len * 1000.0);
}

void testViewChangeEasing() {
    ViewChangeEaser easer(250.0);
    const int64_t dt_ns = 33'333'333;
    // Steady stereo at z = -0.40
    for (int i = 0; i < 5; ++i) {
        auto out = easer.apply(makeHand({0, 0, -0.40}), true, int64_t(i) * dt_ns);
        assert(std::abs(out[0].z - (-0.40)) < 1e-6);
    }
    // Switch to mono with a 3 cm depth jump -> should be eased near -0.40 on the transition frame!
    auto at_switch = easer.apply(makeHand({0, 0, -0.43}), false, 5 * dt_ns);
    assert(std::abs(at_switch[0].z - (-0.40)) < 0.002);
    // After 300 ms (> 250 ms), offset should have fully decayed to -0.43.
    auto after = easer.apply(makeHand({0, 0, -0.43}), false, 5 * dt_ns + 300'000'000);
    assert(std::abs(after[0].z - (-0.43)) < 1e-6);
    std::printf("view change easing: OK (at switch z=%.4f -> after z=%.4f)\n", at_switch[0].z, after[0].z);
}

void testInterpolationAndBraking() {
    HandInterpolator::Config cfg;
    cfg.delay_ms = 35.0;
    cfg.extrapolate_ms = 20.0;
    cfg.brake_strength = 2.0;
    HandInterpolator interp(cfg);

    const int64_t dt_ns = 33'333'333;
    const int64_t lat_ns = 25'000'000;
    for (int i = 0; i < 5; ++i) {
        const int64_t cap = int64_t(i) * dt_ns;
        interp.addFrame(makeHand({0.02 * i, 0.0, -0.40}), cap, cap + lat_ns);
    }
    // Evaluate mid-interval between frame 3 (cap=100ms, x=0.06) and frame 4 (cap=133.33ms, x=0.08):
    // show = now - (25ms + 35ms) = now - 60ms -> want show = 116.67ms => now = 176.67ms
    Joints mid{};
    assert(interp.evaluate(176'666'666, mid));
    std::printf("midpoint interpolation: x=%.4f (expected ~0.0700)\n", mid[0].x);
    assert(std::abs(mid[0].x - 0.070) < 0.002);

    // Late frame: now = 300ms -> show = 240ms (> 133.33ms), capped to +20ms extrapolation (<= 0.08 + 0.012 = 0.092).
    Joints late{};
    assert(interp.evaluate(300'000'000, late));
    std::printf("bounded late extrapolation: x=%.4f (<= 0.093)\n", late[0].x);
    assert(late[0].x <= 0.093 && late[0].x >= 0.080);
}

}  // namespace

int main() {
    testStillJitterSuppression();
    testBoneLengthPreservation();
    testViewChangeEasing();
    testInterpolationAndBraking();
    std::printf("ALL PASSED\n");
    return 0;
}
