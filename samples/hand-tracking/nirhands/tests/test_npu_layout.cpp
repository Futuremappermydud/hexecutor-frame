#undef NDEBUG
#include "nirhands/pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Buffer = nirhands::Models::Buffer;
using Bytes = nirhands::Models::Bytes;

// First 18 values of the skeleton manifest mean profile: six palm points, x y z each.
constexpr float kPalmProfile[18] = {
    0.0f, 0.0f, 0.0f,
    0.023721564561128616f, -0.02210545726120472f, -0.018676256760954857f,
    0.08587229996919632f, -0.022199932485818863f, -0.00661707716062665f,
    0.09277191013097763f, 0.0f, 0.0f,
    0.08069457858800888f, 0.022870788350701332f, -0.0002967443724628538f,
    0.06928838044404984f, 0.0398334264755249f, -0.00533724669367075f,
};

Bytes to_bytes(const std::vector<float>& values) {
    Bytes out(values.size() * sizeof(float));
    std::memcpy(out.data(), values.data(), out.size());
    return out;
}

nirhands::Geometry test_geometry(int size = 128) {
    nirhands::Geometry g;
    g.camera.size = size;
    g.camera.f = 300.0;
    g.camera.offset = {-double(size) / 2.0, -double(size) / 2.0};
    g.camera.center = {0, 0, 0};
    g.baseline_m = 0.064;
    g.center_depth_m = 0.4;
    g.mirrored = false;
    g.stereo = true;
    g.primary_view = 0;
    return g;
}

// Six skeleton outputs: kp, disp, vis, then scale (1), palm (18) and angles (30) in whatever order
// QNN compiled them; the host picks those three by size. order 0: scale, palm, angles; 1: scale,
// angles, palm; 2: palm, angles, scale; 3: invalid (two scales, no angles).
std::vector<Bytes> skeleton_outputs(int order) {
    std::vector<float> kp(42, 0.0f), disp(21, 0.0f), vis(21), scale{1.0f}, angles(30, 0.0f);
    std::vector<float> palm(kPalmProfile, kPalmProfile + 18);
    for (int j = 0; j < 21; ++j) vis[j] = float(j);
    if (order == 0)
        return {to_bytes(kp), to_bytes(disp), to_bytes(vis), to_bytes(scale), to_bytes(palm), to_bytes(angles)};
    if (order == 1)
        return {to_bytes(kp), to_bytes(disp), to_bytes(vis), to_bytes(scale), to_bytes(angles), to_bytes(palm)};
    if (order == 2)
        return {to_bytes(kp), to_bytes(disp), to_bytes(vis), to_bytes(palm), to_bytes(angles), to_bytes(scale)};
    return {to_bytes(kp), to_bytes(disp), to_bytes(vis), to_bytes(scale), to_bytes(palm), to_bytes(scale)};
}

void test_skeleton(const std::string& dir) {
    int kp_size = 128;
    {
        nirhands::Models probe(dir, [](size_t, const std::vector<Buffer>&, const nirhands::Geometry*) {
            return skeleton_outputs(0);
        });
        kp_size = probe.keypoint_size();
    }
    const nirhands::Geometry geometry = test_geometry(kp_size);
    const size_t K = size_t(kp_size);
    const std::vector<float> crops(2u * K * K, 0.0f);
    float kp[42]{}, disp[21]{}, vis[21]{};

    for (int order = 0; order < 3; ++order) {
        std::fill(kp, kp + 42, 0.0f);
        nirhands::Models models(dir, [order, K](size_t program, const std::vector<Buffer>& inputs, const nirhands::Geometry* geo) {
            assert(program == 1);
            assert(geo != nullptr);
            assert(inputs.size() == 2);
            assert(inputs[0].bytes == 2u * K * K * sizeof(float));
            assert(inputs[1].bytes == sizeof(float));
            assert(*static_cast<const float*>(inputs[1].data) == 1.0f);
            return skeleton_outputs(order);
        });
        models.keypoints(0, crops.data(), true, geometry, kp, disp, vis);
        for (int j = 0; j < 21; ++j) assert(vis[j] == float(j));
        for (float v : kp) assert(std::isfinite(v));
        for (float v : disp) assert(std::isfinite(v));
        // Aux keypoint (0,0) and zero disparity put the root on the optical axis at center_depth_m.
        assert(std::fabs(kp[18]) < 1e-4f && std::fabs(kp[19]) < 1e-4f && std::fabs(disp[9]) < 1e-4f);
        // The wrist must not sit at the root: proves palm/scale were decoded, not swapped.
        assert(std::fabs(kp[0]) > 0.05f);
    }

    {
        nirhands::Models models(dir, [](size_t program, const std::vector<Buffer>&, const nirhands::Geometry* geo) {
            assert(program == 1);
            assert(geo != nullptr);
            return skeleton_outputs(3);
        });
        bool threw = false;
        try {
            models.keypoints(0, crops.data(), true, geometry, kp, disp, vis);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
    }
}

// npu_graph split_v1 (export_nirhands_onnx.py --npu-split-hands): two hands in one NPU call, hand 0 stereo and
// hand 1 mono. Checks the trunk input packing (mono maps, view-major crops, off-axis map) and that the trunk outputs
// are unpacked per hand for heads.onnx: each hand's heatmaps peak at a different cell and its disparity maps are a
// different constant, so the decoded auxiliary keypoints and disparity show which hand's data each slot got.
void test_split(const std::string& dir) {
    int K = 96;
    bool crop_angle = false;
    {
        nirhands::Models probe(dir, [](size_t, const std::vector<Buffer>&, const nirhands::Geometry*) {
            return std::vector<Bytes>{};
        });
        assert(probe.npu_split());
        K = probe.keypoint_size();
    }
    const int G = K / 16, H = K / 8, B = 2, J2 = 42;
    const size_t KK = size_t(K) * K;
    const int peak[2][2] = {{2, 3}, {7, 5}};  // (row, column) of the heatmap peak per hand
    const float disparity[2] = {0.25f, -0.5f};
    nirhands::Models models(dir, [&](size_t program, const std::vector<Buffer>& inputs, const nirhands::Geometry* geo) {
        assert(program == 1 && geo != nullptr);
        assert(inputs.size() == 3 || inputs.size() == 4);
        crop_angle = inputs.size() == 4;
        assert(inputs[0].bytes == size_t(B) * G * G * sizeof(float));
        assert(inputs[1].bytes == 2 * size_t(B) * KK * sizeof(float));
        assert(inputs[2].bytes == size_t(B) * H * H * sizeof(float));
        const auto* mono16 = static_cast<const float*>(inputs[0].data);
        const auto* mono8 = static_cast<const float*>(inputs[2].data);
        assert(mono16[0] == 0.0f && mono16[G * G] == 1.0f && mono8[0] == 0.0f && mono8[H * H] == 1.0f);
        // View-major: hand 0 slot 0, hand 1 slot 0, hand 0 slot 1, hand 1 slot 1 (crop values 10 * hand + slot).
        const auto* crops = static_cast<const float*>(inputs[1].data);
        assert(crops[0] == 0.0f && crops[KK] == 10.0f && crops[2 * KK] == 1.0f && crops[3 * KK] == 11.0f);
        if (crop_angle) {
            const auto* angle = static_cast<const float*>(inputs[3].data);
            assert(inputs[3].bytes == size_t(B) * G * G * 2 * sizeof(float));
            assert(std::fabs(angle[0] - 0.3f) < 1e-6f && std::fabs(angle[1] - 0.4f) < 1e-6f);
            assert(std::fabs(angle[G * G * 2] - 0.5f) < 1e-6f && angle[G * G * 2 + 1] == 0.0f);  // mono: slot 1 is 0
        }
        // maps [1,H,B*H,42] NHWC, vis_feat [B,128], pose_feat [1,3,B*3,64] (sizes from the manifest-free layout).
        std::vector<float> maps(size_t(H) * B * H * J2, 0.0f), vis(size_t(B) * 128, 0.0f), pose(3u * B * 3 * 64, 0.0f);
        for (int h = 0; h < B; ++h)
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < H; ++x)
                    for (int c = 0; c < J2; ++c)
                        maps[((size_t(y) * B * H) + h * H + x) * J2 + c] =
                            c < 21 ? (y == peak[h][0] && x == peak[h][1] ? 60.0f : 0.0f) : disparity[h];
        return std::vector<Bytes>{to_bytes(pose), to_bytes(maps), to_bytes(vis)};  // any order: matched by size
    });
    models.set_npu_batch(B);
    nirhands::Geometry g0 = test_geometry(K), g1 = test_geometry(K);
    g0.off_axis[0] = 0.3; g0.off_axis[1] = 0.4;
    g1.off_axis[0] = 0.5; g1.off_axis[1] = 0.0; g1.stereo = false;
    std::vector<float> c0(2 * KK), c1(2 * KK);
    std::fill(c0.begin(), c0.begin() + KK, 0.0f); std::fill(c0.begin() + KK, c0.end(), 1.0f);
    std::fill(c1.begin(), c1.begin() + KK, 10.0f); std::fill(c1.begin() + KK, c1.end(), 11.0f);
    float kp[2][42]{}, disp[2][21]{}, vis[2][21]{}, kp_hm[2][42]{}, disp_hm[2][21]{};
    nirhands::Models::KeypointCall calls[2];
    calls[0] = {c0.data(), true, &g0, kp[0], disp[0], vis[0], kp_hm[0], disp_hm[0]};
    calls[1] = {c1.data(), false, &g1, kp[1], disp[1], vis[1], kp_hm[1], disp_hm[1]};
    models.keypoints_batch(calls, 2);
    for (int h = 0; h < B; ++h) {
        const float u = ((peak[h][1] + 0.5f) * K / H - 0.5f - K / 2.0f) / (K / 2.0f);
        const float v = ((peak[h][0] + 0.5f) * K / H - 0.5f - K / 2.0f) / (K / 2.0f);
        for (int j = 0; j < 21; ++j) {
            assert(std::fabs(kp_hm[h][2 * j] - u) < 1e-3f && std::fabs(kp_hm[h][2 * j + 1] - v) < 1e-3f);
            assert(std::fabs(disp_hm[h][j] - disparity[h]) < 1e-4f);
            assert(std::isfinite(vis[h][j]) && std::isfinite(kp[h][2 * j]) && std::isfinite(disp[h][j]));
        }
    }
}

void test_repdet_layout() {
    constexpr int size = 256, grid = size / 4, width = 1056, height = 1024;
    constexpr size_t plane = grid * grid;
    constexpr int channels = nirhands::kRepDetInChannels;
    std::vector<uint8_t> pixels(width * height);
    uint32_t state = 7;
    for (auto& pixel : pixels) {
        state = state * 1664525u + 1013904223u;
        pixel = uint8_t(state >> 24);
    }
    const nirhands::Image image{pixels.data(), width, height};
    nirhands::KbCamera camera;
    camera.fx = camera.fy = 410.0;
    camera.cx = width / 2.0;
    camera.cy = height / 2.0;
    const auto planar_geo = nirhands::detector_geometry(camera, width, height, grid);
    const auto interleaved_geo = nirhands::detector_geometry(camera, width, height, grid, true);
    std::vector<float> planar(channels * plane), interleaved(channels * plane, 99.0f);
    for (const bool geometry : {false, true}) {
        nirhands::detector_input_repdet(image, size, geometry ? planar_geo.data() : nullptr, planar.data());
        nirhands::detector_input_repdet(image, size, geometry ? interleaved_geo.data() : nullptr, interleaved.data(), true);
        for (size_t i = 0; i < plane; ++i)
            for (int c = 0; c < channels; ++c)
                assert(interleaved[i * channels + c] == planar[c * plane + i]);
    }
}

void test_deferred_detector(const std::string& dir) {
    std::atomic<int> calls{0};
    const std::vector<float> maps(2u * 56 * 56 * 10, -100.0f);
    auto models = std::make_shared<nirhands::Models>(dir, [&](size_t program, const std::vector<Buffer>&, const nirhands::Geometry*) {
        assert(program == 0);
        ++calls;
        return std::vector<Bytes>{to_bytes(maps)};
    });
    nirhands::TrackerConfig config;
    config.async_detect = true;
    nirhands::Pipeline pipeline(nirhands::Rig{}, models, config);
    const std::vector<uint8_t> pixels(224u * 224, 0);
    const nirhands::Image image{pixels.data(), 224, 224};
    {
        std::promise<void> first;
        assert(!pipeline.step({image, image}, 1.0, nullptr, first.get_future().share()).detected);
        assert(calls == 0);
        first.set_value();

        std::promise<void> second;
        assert(pipeline.step({image, image}, 1.01, nullptr, second.get_future().share()).detected);
        assert(calls == 1);
    }
    // An abandoned frame releases the waiting worker without launching another DSP command.
    pipeline.reset();
    assert(calls == 1);
}

// split_v9_opt_v2 with a 2-hand package (manifest npu_hands 2, npu_out_hm/s/f16 0/1/2) plus mixed programs
// (stereo pairs S, mono slots M). The fake trunk gives each slot outputs that depend only on that slot's own crop
// and mask row, as the real trunk does once a mono hand's mask is 0, so every mono/stereo combination must decode
// exactly as through the padded 2-hand program, whichever program and slot it lands in.
void test_v9_mixed(const std::string& dir) {
    constexpr int K = 160, R4 = 32, W4 = 40, IC = 32, HH = 16, HW = 20, HC = 74, SH = 32, SW = 40, SC = 16, FH = 8,
                  FW = 10, FC = 256, MC = 32;
    std::map<size_t, std::pair<int, int>> layout{{1, {2, 0}}};  // Run index -> (S, M)
    std::vector<size_t> calls;
    int mask_rows_used = 0;  // stereo pairs with non-zero masks, over all calls
    auto runner = [&](size_t program, const std::vector<Buffer>& inputs, const nirhands::Geometry* geo) {
        assert(geo != nullptr && layout.count(program));
        calls.push_back(program);
        const auto [S, M] = layout[program];
        const int SL = 2 * S + M;
        assert(inputs.size() == (S ? 2u : 1u));
        assert(inputs[0].bytes == size_t(SL) * R4 * W4 * IC * sizeof(float));
        if (S) assert(inputs[1].bytes == size_t(2 * S) * HH * HW * MC * sizeof(float));
        const auto* crop = static_cast<const float*>(inputs[0].data);
        const auto* mask = S ? static_cast<const float*>(inputs[1].data) : nullptr;
        // Independent mask check: pair p's rows are all 0 (no stereo hand) or 1 - (pixels > 0.92) / 64 per 8x8 block of
        // the partner slot's crop, read back from its 4x4 pixel-unshuffled channels; channels 16..31 stay zero.
        for (int slot = 0; slot < SL; ++slot)
            for (size_t i = 0; i < size_t(R4) * W4; ++i)
                for (int ch = 16; ch < IC; ++ch) assert(crop[(size_t(slot) * R4 * W4 + i) * IC + ch] == 0.0f);
        for (int row = 0; row < 2 * S; ++row) {
            const int partner = row < S ? row + S : row - S;
            const float* m = mask + size_t(row) * HH * HW * MC;
            const bool used = std::any_of(m, m + size_t(HH) * HW * MC, [](float v) { return v != 0.0f; });
            for (int y = 0; y < HH && used; ++y)
                for (int x = 0; x < HW; ++x) {
                    int sat = 0;
                    for (int yy = 2 * y; yy < 2 * y + 2; ++yy)
                        for (int xx = 2 * x; xx < 2 * x + 2; ++xx)
                            for (int ch = 0; ch < 16; ++ch)
                                sat += crop[((size_t(partner) * R4 + yy) * W4 + xx) * IC + ch] > 0.92f ? 1 : 0;
                    for (int ch = 0; ch < MC; ++ch)
                        assert(m[(size_t(y) * HW + x) * MC + ch] == 1.0f - float(sat) * (1.0f / 64.0f));
                }
            if (row < S) mask_rows_used += used ? 1 : 0;
        }
        std::vector<float> hm(size_t(HH) * SL * HW * HC), sf(size_t(SH) * SL * SW * SC), f(size_t(SL) * FH * FW * FC);
        for (int slot = 0; slot < SL; ++slot) {
            double seed = 0;
            const float* c = crop + size_t(slot) * R4 * W4 * IC;
            for (size_t i = 0; i < size_t(R4) * W4 * IC; ++i) seed += c[i] * double(1 + i % 7);
            if (slot < 2 * S) {
                const float* m = mask + size_t(slot) * HH * HW * MC;
                for (size_t i = 0; i < size_t(HH) * HW * MC; ++i) seed += 0.5 * m[i];
            }
            const float sd = float(std::fmod(seed, 97.0));
            auto value = [&](int y, int x, int ch, int kind) {
                return 0.25f * std::sin(0.37f * sd + 0.11f * y + 0.07f * x + 0.013f * ch + 1.7f * kind);
            };
            for (int y = 0; y < HH; ++y) for (int x = 0; x < HW; ++x) for (int ch = 0; ch < HC; ++ch)
                hm[((size_t(y) * SL + slot) * HW + x) * HC + ch] = value(y, x, ch, 0);
            for (int y = 0; y < SH; ++y) for (int x = 0; x < SW; ++x) for (int ch = 0; ch < SC; ++ch)
                sf[((size_t(y) * SL + slot) * SW + x) * SC + ch] = value(y, x, ch, 1);
            for (int y = 0; y < FH; ++y) for (int x = 0; x < FW; ++x) for (int ch = 0; ch < FC; ++ch)
                f[((size_t(slot) * FH + y) * FW + x) * FC + ch] = value(y, x, ch, 2);
        }
        // Mixed programs return QNN's (f16, hm, s) order; the manifest program the manifest's (hm, s, f16).
        if (program != 1) return std::vector<Bytes>{to_bytes(f), to_bytes(hm), to_bytes(sf)};
        return std::vector<Bytes>{to_bytes(hm), to_bytes(sf), to_bytes(f)};
    };
    auto shapes = [&](int S, int M) {
        const size_t SL = size_t(2 * S + M);
        std::vector<std::vector<size_t>> in{{SL, R4, W4, IC}};
        if (S) in.push_back({size_t(2 * S), HH, HW, MC});
        std::vector<std::vector<size_t>> out{{1, SL * FH, FW, FC}, {1, HH, SL * HW, HC}, {1, SH, SL * SW, SC}};
        return std::make_pair(in, out);
    };
    nirhands::Models padded(dir, runner), mixed(dir, runner), pairs(dir, runner);
    for (auto* m : {&padded, &mixed, &pairs}) m->set_npu_batch(4);
    // mixed: s0m1 (Run 2), s1m0 (3), s1m1 (4), s0m2 (5); pairs: s1m0 only (Run 3), so mono hands use pair sides.
    for (const auto& [run, sm] : std::map<size_t, std::pair<int, int>>{{2, {0, 1}}, {3, {1, 0}}, {4, {1, 1}}, {5, {0, 2}}}) {
        layout[run] = sm;
        const auto [in, out] = shapes(sm.first, sm.second);
        mixed.add_npu_keypoint_program(run, sm.first, sm.second, in, out);
        if (run == 3) pairs.add_npu_keypoint_program(run, sm.first, sm.second, in, out);
    }
    bool rejected = false;
    try {
        auto [in, out] = shapes(1, 1);
        out[2][2] += 1;  // wrong s_feat width
        padded.add_npu_keypoint_program(6, 1, 1, in, out);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    assert(rejected);
    assert(mixed.npu_keypoint_program_for(0, 1) == 2 && mixed.npu_keypoint_program_for(1, 0) == 3);
    assert(mixed.npu_keypoint_program_for(1, 1) == 4 && mixed.npu_keypoint_program_for(0, 2) == 5);
    assert(mixed.npu_keypoint_program_for(2, 0) == 1 && padded.npu_keypoint_program_for(0, 1) == 1);
    assert(pairs.npu_keypoint_program_for(0, 1) == 3 && pairs.npu_keypoint_program_for(0, 2) == 3);
    assert(pairs.npu_keypoint_program_for(1, 1) == 1);

    // Two different crop pairs (some pixels > 0.92, so glare masks are not all 1).
    std::vector<float> crops[2];
    for (int h = 0; h < 2; ++h) {
        crops[h].resize(2u * K * K);
        for (size_t i = 0; i < crops[h].size(); ++i)
            crops[h][i] = float(((i + 7919u * h) * 2654435761u) % 1000u) / 1000.0f;
    }
    const nirhands::Geometry geometry = test_geometry(K);
    const std::vector<std::vector<bool>> combos{{false}, {true}, {false, false}, {true, false}, {false, true}, {true, true}};
    for (const auto& combo : combos) {
        const size_t n = combo.size();
        float kp[3][2][42], disp[3][2][21], vis[3][2][21], kph[3][2][42], disph[3][2][21];
        nirhands::Models* models[3] = {&padded, &mixed, &pairs};
        const int st = int(std::count(combo.begin(), combo.end(), true)), mo = int(n) - st;
        for (int k = 0; k < 3; ++k) {
            nirhands::Models::KeypointCall call[2];
            for (size_t h = 0; h < n; ++h) {
                call[h].input = crops[h].data();
                call[h].second_valid = combo[h];
                call[h].geometry = &geometry;
                call[h].kp = kp[k][h]; call[h].disp = disp[k][h]; call[h].vis_logit = vis[k][h];
                call[h].kp_hm = kph[k][h]; call[h].disp_hm = disph[k][h];
            }
            calls.clear();
            models[k]->keypoints_batch(call, n);
            assert(calls.size() == 1 && int(calls[0]) == models[k]->npu_keypoint_program_for(st, mo));
        }
        for (int k = 1; k < 3; ++k)
            for (size_t h = 0; h < n; ++h)
                assert(!std::memcmp(kp[0][h], kp[k][h], sizeof kp[0][h]) &&
                       !std::memcmp(disp[0][h], disp[k][h], sizeof disp[0][h]) &&
                       !std::memcmp(vis[0][h], vis[k][h], sizeof vis[0][h]) &&
                       !std::memcmp(kph[0][h], kph[k][h], sizeof kph[0][h]) &&
                       !std::memcmp(disph[0][h], disph[k][h], sizeof disph[0][h]));
    }
    assert(mask_rows_used == 3 * (1 + 1 + 1 + 2));  // stereo hands in {T}, {T,F}, {F,T}, {T,T}, all three model sets
    std::printf("split_v9 mixed mono/stereo dispatch ok\n");
}

}  // namespace

int main(int argc, char** argv) {
    // NPU_LAYOUT_V9_DIR: a 2-hand split_v9_opt_v2 package (heads.onnx + manifest with npu_out_* indices).
    if (const char* v9 = std::getenv("NPU_LAYOUT_V9_DIR")) test_v9_mixed(v9);
    test_repdet_layout();
    // argv[3] (optional): a split_v1 package (export_nirhands_onnx.py --npu-split-hands 2) for test_split.
    if (argc == 4) {
        test_split(argv[3]);
        argc = 3;
    }
    assert(argc == 2 || argc == 3);
    test_deferred_detector(argv[1]);
    const nirhands::Geometry geometry = test_geometry();

    nirhands::Models models(argv[1], [](size_t program, const std::vector<Buffer>& inputs, const nirhands::Geometry* geo) {
        if (program == 0) {
            assert(geo == nullptr);
            assert(inputs.size() == 1);
            assert(inputs[0].bytes == 2u * 224 * 224 * sizeof(float));
            std::vector<float> nhwc(2u * 56 * 56 * 10);
            for (int b = 0; b < 2; ++b) for (int y = 0; y < 56; ++y) for (int x = 0; x < 56; ++x) for (int c = 0; c < 10; ++c)
                nhwc[((b * 56 + y) * 56 + x) * 10 + c] = float(((b * 10 + c) * 56 + y) * 56 + x);
            return std::vector<Bytes>{to_bytes(nhwc)};
        }
        assert(program == 1 && geo != nullptr);
        assert(inputs.size() == 2 && inputs[0].bytes == 2u * 128 * 128 * sizeof(float));
        const auto* crop = static_cast<const float*>(inputs[0].data);
        assert(crop[0] == 0 && crop[1] == 100 && crop[2] == 1 && crop[3] == 101);
        assert(*static_cast<const float*>(inputs[1].data) == 1.0f);
        std::vector<float> kp(42), disp(21), vis(21);
        for (int j = 0; j < 21; ++j) {
            kp[2 * j] = float(j);
            disp[j] = float(j);
            vis[j] = float(j);
        }
        return std::vector<Bytes>{to_bytes(kp), to_bytes(disp), to_bytes(vis)};
    });
    std::vector<float> detector(2u * 224 * 224), maps;
    models.detect(detector.data(), maps);
    assert(maps.size() == 2u * 10 * 56 * 56);
    for (size_t i = 0; i < maps.size(); ++i) assert(maps[i] == float(i));

    std::vector<float> crops(2u * 128 * 128);
    for (int i = 0; i < 128 * 128; ++i) {
        crops[i] = float(i);
        crops[128 * 128 + i] = float(100 + i);
    }
    float kp[42]{}, disp[21]{}, vis[21]{};
    models.keypoints(0, crops.data(), true, geometry, kp, disp, vis);
    for (int j = 0; j < 21; ++j) assert(kp[2 * j] == j && disp[j] == j && vis[j] == j);

    if (argc == 3) test_skeleton(argv[2]);
    return 0;
}
