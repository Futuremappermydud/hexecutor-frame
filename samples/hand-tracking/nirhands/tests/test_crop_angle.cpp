// Crop-angle input (off_axis_map) and the projected temporal memory in the native host.
//
//   test_crop_angle FRAME_DIR TEMPORAL_DIR
//
// FRAME_DIR / TEMPORAL_DIR: export_nirhands_onnx.py packages of crop_angle checkpoints (umetrack trunk; temporal
// with memory_channels 32), each with expected_vis.json: ONNX Runtime's visibility_logit for the crops below,
// off-axis angles (0.31, 0.47), a new track (zero memory and prior, running-scale c0 = 1, c1 = 0.25).
// Checks:
//  - build_sample sets Geometry::off_axis per slot (synthetic stereo rig, both hands);
//  - the ORT path feeds the angles: visibility logits match the Python reference (a wrong layout mixes the two
//    angles, and the reference moves by ~3e-4 when they're swapped);
//  - the NPU path appends an NHWC off_axis_map input and accepts 4 x memory GRU means.
#undef NDEBUG
#include "nirhands/pipeline.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

using nirhands::operator-;  // Vec3 is a std::array alias: ADL can't find the nirhands operators
using Buffer = nirhands::Models::Buffer;
using Bytes = nirhands::Models::Bytes;
constexpr int K = 96, G = 6;

std::vector<float> expected_vis(const std::string& dir) {
    std::ifstream f(dir + "/expected_vis.json");
    assert(f && "missing expected_vis.json");
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    const std::string list = text.substr(text.find('[') + 1, text.find(']') - text.find('[') - 1);
    const std::regex real("[-+]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)([eE][-+]?[0-9]+)?");
    std::vector<float> v;
    for (std::sregex_iterator i(list.begin(), list.end(), real), end; i != end; ++i) v.push_back(std::stof(i->str()));
    assert(v.size() == 21);
    return v;
}

std::vector<float> test_crops() {
    std::vector<float> c(size_t(2) * K * K);
    for (size_t i = 0; i < c.size(); ++i) c[i] = float(double(i % 97) / 97.0 - 0.3);
    return c;
}

nirhands::Geometry test_geometry() {
    nirhands::Geometry g;
    g.camera.size = K;
    g.camera.f = 120.0;
    g.camera.offset = {-K / 2.0, -K / 2.0};
    g.camera.center = {0, 0, 0};
    g.camera.R = nirhands::Mat3{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    g.baseline_m = 0.064;
    g.center_depth_m = 0.4;
    g.stereo = true;
    g.off_axis[0] = 0.31;
    g.off_axis[1] = 0.47;
    return g;
}

Bytes to_bytes(const std::vector<float>& v) {
    Bytes out(v.size() * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

void check_vis(const char* what, const float* got, const std::vector<float>& want) {
    double worst = 0;
    for (int j = 0; j < 21; ++j) worst = std::max(worst, double(std::fabs(got[j] - want[j])));
    std::printf("%s: max |vis - python| = %.2e\n", what, worst);
    assert(worst < 2e-5);
}

void check_angle_map(const Buffer& b) {
    assert(b.bytes == size_t(G) * G * 2 * sizeof(float));
    const auto* v = static_cast<const float*>(b.data);
    for (int i = 0; i < G * G; ++i) assert(v[2 * i] == 0.31f && v[2 * i + 1] == 0.47f);  // NHWC: interleaved
}

void test_build_sample_off_axis() {
    // Two pinhole-like KB cameras (k = 0) looking down +z, 6 cm apart; the hand is seen by both (stereo).
    nirhands::Rig rig;
    const double xs[2] = {-0.03, 0.03};
    nirhands::KbCamera* cams[2] = {&rig.left, &rig.right};
    for (int i = 0; i < 2; ++i) {
        cams[i]->fx = cams[i]->fy = 300;
        cams[i]->cx = 528;
        cams[i]->cy = 512;
        cams[i]->t_cw = {-xs[i], 0, 0};  // identity rotation: centre = -t
    }
    std::vector<uint8_t> pixels(size_t(1056) * 1024);
    for (size_t i = 0; i < pixels.size(); ++i)
        pixels[i] = uint8_t(i + 3 * (i / 1056));
    const nirhands::Image image{pixels.data(), 1056, 1024};
    const nirhands::Vec3 hand{0.05, 0.02, 0.40};
    auto expected = [&](int cam) {
        const nirhands::Vec3 ray = nirhands::unit(hand - nirhands::Vec3{xs[cam], 0, 0});
        return std::acos(ray[2]) / (0.5 * 3.14159265358979323846);
    };
    for (bool right : {false, true}) {
        const nirhands::Sample s = nirhands::build_sample({image, image}, rig, hand, right, K);
        assert(s.second_valid && s.geometry.stereo);
        const int first = s.geometry.primary_view;
        assert(first == (right ? 1 : 0));
        std::printf("build_sample %s hand: off_axis %.6f %.6f\n", right ? "right" : "left", s.geometry.off_axis[0],
                    s.geometry.off_axis[1]);
        assert(std::fabs(s.geometry.off_axis[0] - expected(first)) < 1e-9);
        assert(std::fabs(s.geometry.off_axis[1] - expected(1 - first)) < 1e-9);
    }
    const nirhands::Vec3 near_baseline{0.28, 0.0, 0.02};
    assert(!nirhands::build_sample({image, image}, rig, near_baseline, false, K).second_valid);
    for (const auto& center : {hand, near_baseline}) {
        for (const bool right : {false, true}) {
            const auto standalone = nirhands::build_sample({image, image}, rig, center, !right, K);
            nirhands::Sample opposite;
            nirhands::build_sample({image, image}, rig, center, right, K, 0.10, 0.8, &opposite);
            assert(opposite.input == standalone.input);
            assert(opposite.second_valid == standalone.second_valid);
            assert(opposite.geometry.primary_view == standalone.geometry.primary_view);
            assert(opposite.geometry.mirrored == standalone.geometry.mirrored);
            assert(opposite.geometry.center_depth_m == standalone.geometry.center_depth_m);
            assert(opposite.geometry.camera.R.m == standalone.geometry.camera.R.m);
            assert(opposite.geometry.camera.offset == standalone.geometry.camera.offset);
            for (int view = 0; view < 2; ++view)
                assert(opposite.geometry.off_axis[view] == standalone.geometry.off_axis[view]);
        }
    }
}

void test_frame(const std::string& dir) {
    const auto want = expected_vis(dir);
    const auto crops = test_crops();
    const nirhands::Geometry geo = test_geometry();
    float kp[42], disp[21], vis[21];
    nirhands::Models ort(dir, 1);
    ort.keypoints(0, crops.data(), true, geo, kp, disp, vis);
    check_vis("frame ORT", vis, want);

    bool called = false;
    nirhands::Models npu(dir, [&](size_t program, const std::vector<Buffer>& in, const nirhands::Geometry*) {
        assert(program == 1 && in.size() == 3);
        check_angle_map(in[2]);
        called = true;
        std::vector<float> palm(18, 0.0f), angles(30, 0.0f);
        palm[9] = 0.09f;
        return std::vector<Bytes>{to_bytes(std::vector<float>(42)), to_bytes(std::vector<float>(21)),
                                  to_bytes(want), to_bytes({1.0f}), to_bytes(palm), to_bytes(angles)};
    });
    npu.keypoints(0, crops.data(), true, geo, kp, disp, vis);
    assert(called);
}

void test_temporal(const std::string& dir) {
    const auto want = expected_vis(dir);
    const auto crops = test_crops();
    const nirhands::Geometry geo = test_geometry();
    float kp[42], disp[21], vis[21];
    nirhands::Models ort(dir, 1);
    assert(ort.is_temporal());
    nirhands::TemporalState state;
    ort.keypoints(0, crops.data(), true, geo, kp, disp, vis, nullptr, nullptr, &state, 0.0);
    check_vis("temporal ORT step 1", vis, want);
    assert(state.hidden.size() == size_t(32) * G * G);
    ort.keypoints(0, crops.data(), true, geo, kp, disp, vis, nullptr, nullptr, &state, 1.0 / 30.0);  // with state
    for (float v : kp) assert(std::isfinite(v));

    int calls = 0;
    nirhands::Models npu(dir, [&](size_t program, const std::vector<Buffer>& in, const nirhands::Geometry*) {
        assert(program == 1 && in.size() == 7);  // crops, sv, hidden, prior_map, c0, c1, off_axis_map
        assert(in[2].bytes == size_t(G) * G * 32 * sizeof(float));
        check_angle_map(in[6]);
        ++calls;
        std::vector<float> palm(18, 0.0f), angles(30, 0.0f);
        palm[9] = 0.09f;
        // Outputs by size: GRU means (4 x 32), kp, disp, vis, scale, angles, palm, one 32-channel hidden piece.
        return std::vector<Bytes>{to_bytes(std::vector<float>(128)), to_bytes(std::vector<float>(42)),
                                  to_bytes(std::vector<float>(21)), to_bytes(want), to_bytes({1.0f}),
                                  to_bytes(angles), to_bytes(palm), to_bytes(std::vector<float>(size_t(G) * G * 32, 0.5f))};
    });
    nirhands::TemporalState npu_state;
    npu.keypoints(0, crops.data(), true, geo, kp, disp, vis, nullptr, nullptr, &npu_state, 0.0);
    npu.keypoints(0, crops.data(), true, geo, kp, disp, vis, nullptr, nullptr, &npu_state, 1.0 / 30.0);
    assert(calls == 2 && npu_state.hidden[0] == 0.5f);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s FRAME_DIR TEMPORAL_DIR\n", argv[0]);
        return 2;
    }
    test_build_sample_off_axis();
    test_frame(argv[1]);
    test_temporal(argv[2]);
    std::puts("crop angle: ok");
    return 0;
}
