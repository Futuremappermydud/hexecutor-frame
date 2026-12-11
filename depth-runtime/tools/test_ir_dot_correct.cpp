// A fronto-parallel dot pattern with a biased model estimate: the correction
// must recover the surface and leave an unlit (featureless) pair untouched.
#include "ir_dot_background.hpp"
#include "ir_dot_correct.hpp"
#include "ir_dot_memory.hpp"
#include "ir_row_alignment.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

namespace {
constexpr int HW = 512, HH = 640;
constexpr float kTruth = 14.f, kOffset = 0.75f;  // model pixels

// Gaussian dots on a jittered 7-pixel grid, sampled at x + shift.
std::vector<uint8_t> pattern(float shift, bool dots) {
    std::mt19937 random(7);
    std::uniform_real_distribution<float> jitter(-1.5f, 1.5f);
    std::vector<float> image(size_t(HW) * HH, 60.f);
    for (int cy = 3; cy < HH; cy += 7)
        for (int cx = 3; cx < HW + 64; cx += 7) {
            const float x0 = cx + jitter(random) - shift, y0 = cy + jitter(random);
            for (int y = std::max(0, int(y0) - 3); y <= std::min(HH - 1, int(y0) + 3); ++y)
                for (int x = std::max(0, int(x0) - 3); x <= std::min(HW - 1, int(x0) + 3); ++x)
                    if (dots)
                        image[size_t(y) * HW + x] += 90.f * std::exp(-((x - x0) * (x - x0) + (y - y0) * (y - y0)) / 3.f);
        }
    std::vector<uint8_t> out(image.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = uint8_t(std::lround(std::min(255.f, image[i])));
    return out;
}
}  // namespace

int main() {
    FrameSpatial::IrDotCorrectConfig config;
    config.stepRadians = 0.29f * 3.14159265f / 180.f;
    config.offsetPx = kOffset;
    // A plane facing the camera is not constant in spherical disparity.
    std::vector<float> truth(256 * 320);
    for (int y = 0; y < 320; ++y)
        for (int x = 0; x < 256; ++x) {
            const float az = (x - 127.5f) * config.stepRadians, el = (y - 159.5f) * config.stepRadians;
            const float w = std::sin(kTruth * config.stepRadians) * std::cos(el);
            truth[size_t(y) * 256 + x] =
                std::atan(w * std::cos(az) * std::cos(az) / (1 - w * std::sin(az) * std::cos(az))) / config.stepRadians;
        }
    // Right image: the left one seen at the dot disparity (surface + offset), per column.
    const auto left = pattern(0, true);
    std::vector<uint8_t> right(left.size(), 60);
    for (int y = 0; y < HH; ++y)
        for (int x = 0; x < HW; ++x) {
            // Disparity belongs to the left column, so solve at = x + disparity(at).
            float at = float(x);
            for (int i = 0; i < 4; ++i)
                at = x + 2 * (truth[size_t(y / 2) * 256 + std::min(255, int(at) / 2)] + kOffset);
            const int x0 = int(at);
            if (x0 + 1 >= HW) continue;
            const float a = at - x0;
            right[size_t(y) * HW + x] = uint8_t(std::lround((1 - a) * left[size_t(y) * HW + x0] + a * left[size_t(y) * HW + x0 + 1]));
        }
    auto model = truth;
    for (auto& d : model) d += 1.f;
    FrameSpatial::IrDotCorrectResult result;
    FrameSpatial::irDotCorrect(left, right, model, config, result);
    std::vector<float> error;
    for (size_t i = 0; i < model.size(); ++i)
        if (result.corrected[i]) error.push_back(std::abs(model[i] - truth[i]));
    std::sort(error.begin(), error.end());
    const float median = error.empty() ? 99.f : error[error.size() / 2];
    const double coverage = double(result.replaced) / double(model.size());

    const auto flat = pattern(0, false);
    auto untouched = truth;
    FrameSpatial::IrDotCorrectResult none;
    FrameSpatial::irDotCorrect(flat, flat, untouched, config, none);

    // A model several dot repeats off is recovered from a remembered surface, which
    // the memory reproduces from the same pose.
    FrameSpatial::IrDotMemory memory(config.stepRadians, 0.105718f);
    const float identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, origin[3] = {};
    memory.add(truth, std::vector<uint8_t>(truth.size(), 1), identity, origin);
    std::vector<float> known;
    memory.render(identity, origin, known);
    auto wrong = truth;
    for (auto& d : wrong) d += 5.f;
    FrameSpatial::IrDotCorrectResult recalled;
    FrameSpatial::irDotCorrect(left, right, wrong, config, recalled, &known);
    std::vector<float> after;
    for (size_t i = 0; i < wrong.size(); ++i)
        if (recalled.corrected[i]) after.push_back(std::abs(wrong[i] - truth[i]));
    std::sort(after.begin(), after.end());
    const bool memoryWorks = recalled.replaced > wrong.size() / 2 && after[after.size() / 2] < .15f;
    std::printf("from memory: coverage %.2f, median error %.3f px\n", double(recalled.replaced) / wrong.size(),
                after.empty() ? 99.f : after[after.size() / 2]);

    // A head that pitched between the exposures: the room moves down the image, and
    // subtracting the reprojected unlit view must still leave only the dots.
    auto room = [](float x, float y) { return 90.f + 50.f * std::sin(x * .11f) * std::sin(y * .07f); };
    const float shift = 6.5f, pitch = shift * config.stepRadians * .5f;
    const float c = std::cos(pitch), sn = std::sin(pitch);
    const float tilted[9] = {1, 0, 0, 0, c, -sn, 0, sn, c};
    std::vector<uint8_t> unlit(left.size()), lit(left.size()), clean;
    for (int y = 0; y < HH; ++y)
        for (int x = 0; x < HW; ++x) {
            const size_t i = size_t(y) * HW + x;
            unlit[i] = uint8_t(std::lround(room(float(x), float(y))));
            lit[i] = uint8_t(std::lround(std::min(255.f, room(float(x), y - shift) + (left[i] - 60.f))));
        }
    float moved = 0, still = 0;
    for (const bool useMotion : {true, false}) {
        FrameSpatial::irDotSubtractBackground(lit, unlit, truth, config.stepRadians, 0.105718f, false,
                                              useMotion ? tilted : identity, origin, identity, origin, clean);
        float sum = 0;
        int count = 0;
        for (int y = 20; y < HH - 20; ++y)
            for (int x = 20; x < HW - 20; ++x, ++count) {
                const size_t i = size_t(y) * HW + x;
                sum += std::abs(float(clean[i]) - 64.f - (left[i] - 60.f));
            }
        (useMotion ? moved : still) = sum / count;
    }
    const bool subtractionWorks = moved < 1.5f && still > 5.f * moved;
    std::printf("room left after subtraction: %.2f grey with the head motion, %.2f without\n", moved, still);

    // A right camera turned slightly from where it was rectified: the row fit must say how much.
    using FrameSpatial::IrRowAlignment;
    auto blotches = [](double theta, double phi) {
        const double u = theta / .0025307 / 5., v = phi / .0025307 / 5.;
        const int x = int(std::floor(u)), y = int(std::floor(v));
        auto cell = [](int a, int b) {
            uint32_t h = uint32_t(a) * 374761393u + uint32_t(b) * 668265263u;
            h = (h ^ (h >> 13)) * 1274126177u;
            return double((h ^ (h >> 16)) & 255u);
        };
        const double fx = u - x, fy = v - y;
        return float((1 - fy) * ((1 - fx) * cell(x, y) + fx * cell(x + 1, y)) +
                     fy * ((1 - fx) * cell(x, y + 1) + fx * cell(x + 1, y + 1)));
    };
    const double highStep = .0025307, turn[3] = {.05, -.08, .12}, shiftColumns = 30;
    const FrameSpatial::IrRightAngles applied{.4, 0, 0};
    FrameSpatial::MotionYaw::detail::Remapped flatLeft, flatRight;
    flatLeft.image.resize(size_t(HW) * HH);
    flatLeft.ok.assign(size_t(HW) * HH, 1);
    flatRight = flatLeft;
    for (int y = 0; y < HH; ++y)
        for (int x = 0; x < HW; ++x) {
            const double theta = (x - 255.5) * highStep, phi = (y - 319.5) * highStep;
            flatLeft.image[size_t(y) * HW + x] = blotches(theta, phi);
            std::array<double, 3> ray{std::tan(theta), std::sin(phi), std::cos(phi)};
            for (int axis = 0; axis < 3; ++axis)
                ray = IrRowAlignment::turned(ray, axis, applied.roll, turn[axis] * 3.14159265358979 / 180.);
            flatRight.image[size_t(y) * HW + x] = blotches(
                std::atan2(ray[0], std::hypot(ray[1], ray[2])) + shiftColumns * highStep, std::atan2(ray[1], ray[2]));
        }
    IrRowAlignment rows;
    rows.add(flatLeft, flatRight, std::vector<float>(truth.size(), float(shiftColumns / 2)), applied, highStep);
    const auto solved = rows.solve(60);
    const bool rowsWork = solved && std::abs(solved->roll - applied.roll - turn[0]) < .01 &&
        std::abs(solved->pitch - turn[1]) < .01 &&
        std::abs(solved->yaw - FrameSpatial::kYawScanRowYawOffsetDegrees - turn[2]) < .03;
    if (solved)
        std::printf("row fit from %zu matches: roll %+.3f pitch %+.3f yaw %+.3f deg (turned %+.3f %+.3f %+.3f)\n",
                    rows.matches(), solved->roll - applied.roll, solved->pitch,
                    solved->yaw - FrameSpatial::kYawScanRowYawOffsetDegrees, turn[0], turn[1], turn[2]);

    std::printf("coverage %.2f, median error %.3f px, replaced without dots %zu\n", coverage, median, none.replaced);
    return rowsWork && subtractionWorks && memoryWorks && coverage > .6 && median < .15f && !none.replaced && untouched == truth ? 0 : 1;
}
