#include "hand_pose_predictor.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>

using hand_prediction::AdaptiveRigidPredictor;
using hand_prediction::DisplaySmoother;
using hand_prediction::Vec3;
using Joints = AdaptiveRigidPredictor::Joints;

void require(bool ok, const char* message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::exit(1);
}

Joints sample(int frame) {
    const double angle = frame * .17;
    const double s = std::sin(angle), c = std::cos(angle);
    Joints raw{};
    for (int joint = 0; joint < 21; ++joint) {
        const int finger = (joint - 1) / 4, level = (joint - 1) % 4;
        Vec3 p{};
        if (joint > 0) {
            p = {(2 - finger) * .023 + level * .001,
                 .037 + finger * .004 + level * (.022 - .0005 * frame),
                 .003 * finger + level * .006 * std::sin(.30 * frame + finger)};
        }
        raw[joint] = {c * p.x + s * p.z + angle * .14, p.y + .12 - angle * .035,
                      -s * p.x + c * p.z - .4 + angle * angle * .017};
    }
    return raw;
}

void samePose(const Joints& a, const Joints& b, const char* message) {
    for (std::size_t i = 0; i < a.size(); ++i)
        require((a[i] - b[i]).norm() < 1e-11, message);
}

int main() {
    AdaptiveRigidPredictor predictor;
    constexpr std::array<int64_t, 7> offsets{0, 33000000, 66000000, 100000000, 134000000, 167000000, 223000000};
    constexpr int64_t origin = 123456789000000;
    std::array<double, 20> lengths{};
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        const auto raw = sample(int(i));
        require(predictor.update(origin + offsets[i], raw), "fresh sample rejected");
        for (std::size_t child = 1; child < raw.size(); ++child) {
            const std::size_t parent = child % 4 == 1 ? 0 : child - 1;
            const double length = (raw[child] - raw[parent]).norm();
            lengths[child - 1] = i == 0 ? length : .85 * lengths[child - 1] + .15 * length;
        }
    }
    require(predictor.captureTime() == origin + offsets.back(), "capture timestamp changed");
    require(!predictor.update(predictor.captureTime(), sample(99)), "duplicate sample accepted");
    auto invalid = sample(7);
    invalid[1].x = std::numeric_limits<double>::quiet_NaN();
    require(!predictor.update(predictor.captureTime() + 33000000, invalid), "nonfinite sample accepted");

    // Synthetic motion above, evaluated with bench_reproject.py's adapt_rigid_bal preset.
    constexpr std::array<std::size_t, 5> joints{0, 5, 8, 12, 20};
    const struct {
        double horizon;
        std::array<Vec3, 5> expected;
    } oracle[] = {
        {0.000, {{
            {0.14355349064999, 0.08410765447711, -0.38221279831082},
            {0.15803474410529, 0.12510765447711, -0.40033166412420},
            {0.16548020342242, 0.18860655408647, -0.39973890201931},
            {0.13957800451525, 0.19123244699295, -0.38845226694884},
            {0.12372744959363, 0.20027635959870, -0.34433795890702},
        }}},
        {0.034, {{
            {0.15716561928524, 0.08075269267408, -0.37919862637801},
            {0.17020617980997, 0.12175269267408, -0.39838048711155},
            {0.17675743326905, 0.18534915884243, -0.39885368713492},
            {0.15163621641800, 0.18761555826219, -0.38566585485144},
            {0.14108897346885, 0.19703836969486, -0.33954587310597},
        }}},
        {0.067, {{
            {0.17038424814121, 0.07749640621820, -0.37621089782267},
            {0.18195210027670, 0.11849640621820, -0.39631524553583},
            {0.18750355243785, 0.18216894968129, -0.39769360010482},
            {0.16329737305393, 0.18407610183937, -0.38270039980380},
            {0.15811058259904, 0.19388408733385, -0.33516382730163},
        }}},
        {0.075, {{
            {0.17359030388588, 0.07670700344102, -0.37547744140561},
            {0.18479103481200, 0.11770700344102, -0.39578861140443},
            {0.19008215764635, 0.18139506163591, -0.39736542371194},
            {0.16612122056542, 0.18321378810574, -0.38194207698641},
            {0.16225970472790, 0.19311758819724, -0.33414332738782},
        }}},
    };
    for (const auto& check : oracle) {
        const auto predicted = predictor.predict(check.horizon);
        for (std::size_t i = 0; i < joints.size(); ++i)
            require((predicted[joints[i]] - check.expected[i]).norm() < 1e-11,
                    "prediction differs from Python benchmark");
        for (std::size_t child = 1; child < predicted.size(); ++child) {
            const std::size_t parent = child % 4 == 1 ? 0 : child - 1;
            require(std::abs((predicted[child] - predicted[parent]).norm() - lengths[child - 1]) < 1e-11,
                    "predicted bone length differs from EMA");
        }
    }

    const auto anchor = predictor.predict(0);
    samePose(predictor.predict(-.01), anchor, "negative horizon was not clamped");
    samePose(predictor.predict(.11), predictor.predict(.1), "horizon cap mismatch");
    samePose(predictor.predict(.067, .034), predictor.predict(.034), "custom horizon cap mismatch");
    require((predictor.predict(.080)[0] - anchor[0]).norm() > 1e-3, "motion was not extrapolated");
    // Normal display ages (55-100 ms after capture) are not faded.
    require((predictor.predict(.1)[0] - anchor[0]).norm() > (predictor.predict(.075)[0] - anchor[0]).norm(),
            "extrapolation stalled inside the normal display age");
    samePose(predictor.predict(.160), predictor.predict(.05), "stale velocity did not decay");
    samePose(predictor.predict(.210), anchor, "stale velocity did not decay to zero");

    // A new predictor's jump is shown as an offset that decays from the old prediction.
    {
        const auto old_state = std::make_shared<const AdaptiveRigidPredictor>(predictor);
        auto updated = std::make_shared<AdaptiveRigidPredictor>(predictor);
        require(updated->update(predictor.captureTime() + 33000000, sample(7)), "next sample rejected");
        const std::shared_ptr<const AdaptiveRigidPredictor> new_state = updated;
        const auto at = [](const AdaptiveRigidPredictor& p, int64_t display) {
            return p.predict(double(display - p.captureTime()) * 1e-9);
        };
        constexpr double tau = .02;
        const int64_t first = predictor.captureTime() + 60000000, frame = 8333333;
        DisplaySmoother off;
        samePose(off.evaluate(new_state, first, AdaptiveRigidPredictor::kMaxHorizon, 0), at(*new_state, first),
                 "smoothing off changed the prediction");
        DisplaySmoother smoother;
        samePose(smoother.evaluate(old_state, first, AdaptiveRigidPredictor::kMaxHorizon, tau), at(*old_state, first),
                 "first prediction was offset");
        const int64_t swap = first + frame;
        samePose(smoother.evaluate(new_state, swap, AdaptiveRigidPredictor::kMaxHorizon, tau), at(*old_state, swap),
                 "new prediction jumped");
        const auto jump_old = at(*old_state, swap), jump_new = at(*new_state, swap);
        require((jump_old[8] - jump_new[8]).norm() > 1e-3, "test predictions do not differ");
        const int64_t later = swap + 2 * frame;
        const auto shown = smoother.evaluate(new_state, later, AdaptiveRigidPredictor::kMaxHorizon, tau);
        const auto target = at(*new_state, later);
        const double keep = std::exp(-2 * frame * 1e-9 / tau);
        for (std::size_t i = 0; i < shown.size(); ++i)
            require((shown[i] - (target[i] + (jump_old[i] - jump_new[i]) * keep)).norm() < 1e-11,
                    "offset did not decay exponentially");
        samePose(smoother.evaluate(old_state, later, AdaptiveRigidPredictor::kMaxHorizon, tau), shown,
                 "switch during a decay jumped");
    }

    const auto after_gap = sample(7);
    require(predictor.update(predictor.captureTime() + AdaptiveRigidPredictor::kResetGapNs + 1, after_gap),
            "sample after gap rejected");
    samePose(predictor.predict(.067), after_gap, "velocity or bone history survived track gap");
}
