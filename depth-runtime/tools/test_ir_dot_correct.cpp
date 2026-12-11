// A fronto-parallel dot pattern with a biased model estimate: the correction
// must recover the surface and leave an unlit (featureless) pair untouched.
#include "ir_dot_correct.hpp"
#include "ir_dot_memory.hpp"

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

    std::printf("coverage %.2f, median error %.3f px, replaced without dots %zu\n", coverage, median, none.replaced);
    return memoryWorks && coverage > .6 && median < .15f && !none.replaced && untouched == truth ? 0 : 1;
}
