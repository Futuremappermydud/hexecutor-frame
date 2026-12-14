// Run the native NIR hand pipeline over a recorded raw pair stream (FRNIR001, as stream_nir_pairs --raw
// writes it) and print one JSON object per pair. Used to compare against nirhands_pipeline.py and to
// time the pipeline on the Frame.
//
//   nirhands_replay --models DIR --xrservice /persist/xrservice.json --device-config /persist/device_config.json
//                   --input pairs.raw [--max-pairs N] [--threads 2] [--quiet]
//                   [--qnn16-dir DIR --loader ELF --engine ELF --bootstrap ELF --chunk-probe ELF [--check-cpu]]
// --qnn16-dir runs both networks on the CDSP through Hexecutor (built with NIRHANDS_QNN16). --check-cpu also
// runs ONNX Runtime on every NPU input and reports per-output maximum differences on stderr.
#include "nirhands/pipeline.hpp"
#ifdef NIRHANDS_QNN16
#include "hexecutor/executor.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <memory>
#include <mutex>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Header {
    char magic[8];
    int64_t left_ns, right_ns;
    uint32_t left_seq, right_seq;
};
static_assert(sizeof(Header) == 32, "FRNIR header is 32 bytes");

void print_vec(std::ostream& o, const nirhands::Vec3& v) {
    o << '[' << v[0] << ',' << v[1] << ',' << v[2] << ']';
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string models_dir, xrservice = "/persist/xrservice.json", device = "/persist/device_config.json", input;
        int max_pairs = 0, threads = 2;
        bool quiet = false, check_cpu = false, hybrid = false, async_detect = false;
        double npu_budget = 0;
        bool no_tentative_full = false, no_gate = false;
        std::string tracker_overrides;
        int fallback_threads = 2;
        double max_wake_seconds = 1.0;
        std::string qnn16_dir;
#ifdef NIRHANDS_QNN16
        hexecutor::Artifacts artifacts;
#endif
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
            if (a == "--models") models_dir = next();
            else if (a == "--xrservice") xrservice = next();
            else if (a == "--device-config") device = next();
            else if (a == "--input") input = next();
            else if (a == "--max-pairs") max_pairs = std::stoi(next());
            else if (a == "--threads") threads = std::stoi(next());
            else if (a == "--quiet") quiet = true;
            else if (a == "--no-gate") no_gate = true;  // TrackerConfig::plausibility_gate = false
            else if (a == "--tracker") tracker_overrides = next();  // diagnostics: "max_speed_mps=0,associate_m=0.2,..."
            else if (a == "--qnn16-dir") qnn16_dir = next();
            else if (a == "--check-cpu") check_cpu = true;
            else if (a == "--hybrid") hybrid = true;
            else if (a == "--async-detect") async_detect = true;  // TrackerConfig::async_detect
            else if (a == "--no-tentative-when-full") no_tentative_full = true;  // TrackerConfig::tentative_when_full
            else if (a == "--npu-budget") npu_budget = std::stod(next());  // Models::set_npu_fallback (--hybrid)
            else if (a == "--fallback-threads") fallback_threads = std::stoi(next());  // ORT session 2 (--hybrid)  // second hand and detector on ORT (Models hybrid constructor)
#ifdef NIRHANDS_QNN16
            else if (a == "--loader") artifacts.loader = next();
            else if (a == "--engine") artifacts.engine = next();
            else if (a == "--bootstrap") artifacts.bootstrap = next();
            else if (a == "--chunk-probe") artifacts.chunk_probe = next();
            else if (a == "--max-wake-seconds") max_wake_seconds = std::stod(next());  // Artifacts::max_wake_seconds
#endif
            else throw std::runtime_error("unknown argument " + a);
        }
        if (models_dir.empty() || input.empty()) throw std::runtime_error("--models and --input are required");
        const nirhands::Rig rig = nirhands::load_rig(xrservice, device);
        std::shared_ptr<nirhands::Models> models;
        // Per-output worst |npu - cpu|: detector maps, keypoints, disparity, visibility logits.
        std::array<double, 4> worst{};
        std::array<double, 4> sum{};
        std::array<size_t, 4> calls{};
        // Per-Run DSP call count and wall time (detector, main keypoint program, mixed programs).
        std::vector<size_t> run_calls;
        std::vector<double> run_ms;
        std::vector<std::string> run_names{"detector", "keypoints"};
#ifdef NIRHANDS_QNN16
        std::unique_ptr<hexecutor::Session> session;
        std::shared_ptr<nirhands::Models> cpu, decoder;
        const std::vector<nirhands::Models::Bytes>* pending = nullptr;
        std::mutex session_mutex;
        // Function scope: the runner lambda below outlives the block that creates it.
        auto note = [&](int k, const float* a, const float* b, size_t n) {
            double m = 0;
            for (size_t i = 0; i < n; ++i) m = std::max(m, double(std::fabs(a[i] - b[i])));
            worst[k] = std::max(worst[k], m); sum[k] += m; ++calls[k];
        };
#endif
        if (qnn16_dir.empty()) {
            if (check_cpu) throw std::runtime_error("--check-cpu needs --qnn16-dir");
            models = std::make_shared<nirhands::Models>(models_dir, threads);
        } else {
#ifdef NIRHANDS_QNN16
            if (artifacts.loader.empty() || artifacts.engine.empty() || artifacts.bootstrap.empty() || artifacts.chunk_probe.empty())
                throw std::runtime_error("--qnn16-dir needs --loader, --engine, --bootstrap and --chunk-probe");
            std::vector<hexecutor::Program> programs;
            for (const char* name : {"nirhands_detector", "nirhands_keypoints"}) {
                const auto prefix = (std::filesystem::path(qnn16_dir) / name).string();
                programs.push_back(hexecutor::load_qnn16_program(prefix + ".q16p", prefix + ".q16c"));
            }
            // Optional mixed split_v9_opt_v2 keypoint programs nirhands_keypoints_s<S>m<M> (S stereo pairs, M mono
            // slots), Run index 2 onwards; NIRHANDS_NO_MIXED_PROGRAMS=1 leaves them unloaded for A/B runs.
            struct Mixed { size_t run; int stereo, mono; std::vector<std::vector<size_t>> in, out; };
            std::vector<Mixed> mixed;
            for (int st = 0; st <= 2 && !std::getenv("NIRHANDS_NO_MIXED_PROGRAMS"); ++st)
                for (int mo = 0; st + mo <= 2; ++mo) {
                    const auto prefix = (std::filesystem::path(qnn16_dir) /
                        ("nirhands_keypoints_s" + std::to_string(st) + "m" + std::to_string(mo))).string();
                    if (st + mo == 0 || (st == 2 && mo == 0) || !std::filesystem::exists(prefix + ".q16p")) continue;
                    programs.push_back(hexecutor::load_qnn16_program(prefix + ".q16p", prefix + ".q16c"));
                    Mixed x{programs.size() - 1, st, mo, {}, {}};
                    for (const auto& t : programs.back().inputs) x.in.push_back(t.shape);
                    for (const auto& t : programs.back().outputs) x.out.push_back(t.shape);
                    mixed.push_back(std::move(x));
                }
            const int kp_batch = (!programs[1].inputs.empty() && !programs[1].inputs[0].shape.empty())
                                     ? int(programs[1].inputs[0].shape[0]) : 1;
            // Raw U16 outputs (hexecutor Q16_IO_RAW_U16): dequantized on the CPU by the zero-copy consumer.
            std::vector<std::vector<std::pair<float, int32_t>>> encodings;
            for (const auto& p : programs) {
                encodings.emplace_back();
                for (const auto& t : p.outputs)
                    encodings.back().push_back(t.type == hexecutor::ScalarType::u16
                                                   ? std::make_pair(t.scale, t.zero_point)
                                               : t.type == hexecutor::ScalarType::f16
                                                   ? std::make_pair(nirhands::Models::kHalfOutput, 0)
                                                   : std::make_pair(0.0f, 0));
            }
            artifacts.max_wake_seconds = max_wake_seconds;
            session = std::make_unique<hexecutor::Session>(std::move(programs), artifacts);
            if (check_cpu) {
                cpu = std::make_shared<nirhands::Models>(models_dir, threads);
                decoder = std::make_shared<nirhands::Models>(
                    models_dir, [&](size_t, const std::vector<nirhands::Models::Buffer>&, const nirhands::Geometry*) {
                        if (!pending) throw std::runtime_error("no NPU outputs to decode");
                        return *pending;
                    });
            }
            nirhands::Models::Run runner = [&](size_t index, const std::vector<nirhands::Models::Buffer>& inputs,
                                                                       const nirhands::Geometry* geometry) {
                // The pipeline runs two hands concurrently; one DSP session, one ORT slot and the
                // difference counters are shared, so serialize the whole call.
                std::lock_guard<std::mutex> lock(session_mutex);
                std::vector<hexecutor::Buffer> request;
                for (const auto& input : inputs) request.push_back({input.data, input.bytes});
                const auto t0 = std::chrono::steady_clock::now();
                auto out = session->run(request, index);
                if (run_calls.size() <= index) { run_calls.resize(index + 1); run_ms.resize(index + 1); }
                ++run_calls[index];
                run_ms[index] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (!cpu) return out;
                if (index == 0) {
                    // NHWC [2,M,M,10] from the NPU vs NCHW [2,10,M,M] from ORT; the input is [2,1,S,S] either way.
                    std::vector<float> maps;
                    cpu->detect(static_cast<const float*>(inputs[0].data), maps);
                    const int C = 10, M = int(std::lround(std::sqrt(double(maps.size() / (2 * C)))));
                    std::vector<float> nhwc(maps.size());
                    for (int b = 0; b < 2; ++b) for (int y = 0; y < M; ++y) for (int x = 0; x < M; ++x) for (int c = 0; c < C; ++c)
                        nhwc[((b * M + y) * M + x) * C + c] = maps[((b * C + c) * M + y) * M + x];
                    if (out.size() == 1 && out[0].size() == nhwc.size() * sizeof(float))
                        note(0, reinterpret_cast<const float*>(out[0].data()), nhwc.data(), nhwc.size());
                } else {
                    const int K = cpu->keypoint_size();
                    std::vector<float> nchw(size_t(2) * K * K);
                    bool second_valid = false;
                    if (cpu->npu_split()) {
                        // split_v1 trunk inputs (mono16, crops_vm, mono8[, off_axis_map]); --check-cpu runs one hand
                        // per call, so crops_vm [2,K,K,1] is already the [2,K,K] crop pair.
                        if (inputs.size() < 3 || inputs[1].bytes != nchw.size() * sizeof(float))
                            throw std::runtime_error("--check-cpu supports split programs with one hand per call");
                        std::memcpy(nchw.data(), inputs[1].data, inputs[1].bytes);
                        second_valid = *static_cast<const float*>(inputs[0].data) == 0;
                    } else {
                        const auto* nhwc = static_cast<const float*>(inputs[0].data);
                        for (int y = 0; y < K; ++y) for (int x = 0; x < K; ++x) for (int c = 0; c < 2; ++c)
                            nchw[(c * K + y) * K + x] = nhwc[(y * K + x) * 2 + c];
                        second_valid = *static_cast<const float*>(inputs[1].data) != 0;
                    }
                    float kp[2 * nirhands::kJoints], disp[nirhands::kJoints], vis[nirhands::kJoints];
                    if (!geometry) throw std::runtime_error("keypoint callback has no crop geometry");
                    cpu->keypoints(0, nchw.data(), second_valid, *geometry, kp, disp, vis);
                    // Decode the NPU outputs exactly as the pipeline will (a skeleton model's six raw
                    // outputs go through the host FK), then compare final values with the CPU's.
                    float nkp[2 * nirhands::kJoints], ndisp[nirhands::kJoints], nvis[nirhands::kJoints];
                    pending = &out;
                    decoder->keypoints(0, nchw.data(), second_valid, *geometry, nkp, ndisp, nvis);
                    pending = nullptr;
                    note(1, nkp, kp, 2 * nirhands::kJoints);
                    note(2, ndisp, disp, nirhands::kJoints);
                    note(3, nvis, vis, nirhands::kJoints);
                }
                return out;
            };
            if (hybrid && check_cpu) throw std::runtime_error("--hybrid and --check-cpu are exclusive");
            models = hybrid ? std::make_shared<nirhands::Models>(models_dir, runner, threads, true, 2, fallback_threads)
                            : std::make_shared<nirhands::Models>(models_dir, runner);
            // Zero-copy keypoint outputs as in the driver (needed for raw U16 programs); NIRHANDS_REPLAY_COPY=1 keeps
            // the copying Run path.
            if (!hybrid && !check_cpu && !std::getenv("NIRHANDS_REPLAY_COPY"))
                models->set_run_view([&, encodings](size_t index, const std::vector<nirhands::Models::Buffer>& inputs,
                                                    const nirhands::Geometry*, const nirhands::Models::Consume& consume) {
                    std::lock_guard<std::mutex> lock(session_mutex);
                    std::vector<hexecutor::Buffer> request;
                    for (const auto& input : inputs) request.push_back({input.data, input.bytes});
                    const auto t0 = std::chrono::steady_clock::now();
                    session->run_view(request, index, [&](const std::vector<hexecutor::Buffer>& out) {
                        std::vector<nirhands::Models::Buffer> views;
                        for (size_t i = 0; i < out.size(); ++i)
                            views.push_back({out[i].data, out[i].bytes, encodings[index][i].first, encodings[index][i].second});
                        consume(views);
                    });
                    if (run_calls.size() <= index) { run_calls.resize(index + 1); run_ms.resize(index + 1); }
                    ++run_calls[index];
                    run_ms[index] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                });
            if (kp_batch > 1) models->set_npu_batch(kp_batch);
            for (const auto& x : mixed) {
                models->add_npu_keypoint_program(x.run, x.stereo, x.mono, x.in, x.out);
                std::fprintf(stderr, "keypoint program s%dm%d loaded (Run %zu)\n", x.stereo, x.mono, x.run);
                run_names.resize(std::max(run_names.size(), x.run + 1));
                run_names[x.run] = "keypoints_s" + std::to_string(x.stereo) + "m" + std::to_string(x.mono);
            }
#else
            throw std::runtime_error("built without NIRHANDS_QNN16");
#endif
        }
        if (npu_budget > 0) models->set_npu_fallback(npu_budget, max_wake_seconds);
        nirhands::TrackerConfig tracker;
        tracker.async_detect = async_detect;
        tracker.tentative_when_full = !no_tentative_full;
        tracker.plausibility_gate = !no_gate;
        for (size_t pos = 0; pos < tracker_overrides.size();) {
            const size_t end = std::min(tracker_overrides.find(',', pos), tracker_overrides.size());
            const std::string kv = tracker_overrides.substr(pos, end - pos);
            pos = end + 1;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) throw std::runtime_error("bad --tracker entry " + kv);
            const std::string k = kv.substr(0, eq);
            const double v = std::stod(kv.substr(eq + 1));
            if (k == "max_speed_mps") tracker.max_speed_mps = v;
            else if (k == "associate_m") tracker.associate_m = v;
            else if (k == "associate_radius") tracker.associate_radius = v;
            else if (k == "max_jump_m") tracker.max_jump_m = v;
            else if (k == "min_visibility") tracker.min_visibility = v;
            else if (k == "max_unseen_visible_s") tracker.max_unseen_visible_s = v;
            else if (k == "max_unmatched_detections") tracker.max_unmatched_detections = int(v);
            else if (k == "reanchor_m") tracker.reanchor_m = v;
            else if (k == "start_stereo_score") tracker.start_stereo_score = v;
            else if (k == "min_forward_m") tracker.min_forward_m = v;
            else if (k == "start_mono_score") tracker.start_mono_score = v;
            else if (k == "confirm_visibility") tracker.confirm_visibility = v;
            else if (k == "detect_every") tracker.detect_every = int(v);
            else if (k == "tentative_when_full") tracker.tentative_when_full = v != 0;
            else throw std::runtime_error("unknown --tracker key " + k);
        }
        nirhands::Pipeline pipe(rig, models, tracker);
        std::cout.precision(9);
        std::ifstream in(input, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read " + input);
        const int W = 1056, H = 1024;
        std::vector<uint8_t> left(size_t(W) * H), right(size_t(W) * H);
        std::cout.precision(7);
        double total = 0;
        int n = 0;
        Header h;
        while (in.read(reinterpret_cast<char*>(&h), sizeof h)) {
            if (std::memcmp(h.magic, "FRNIR001", 8) != 0) throw std::runtime_error("expected raw FRNIR001 pairs");
            if (!in.read(reinterpret_cast<char*>(left.data()), left.size()) ||
                !in.read(reinterpret_cast<char*>(right.data()), right.size()))
                break;  // a recording cut mid-pair ends cleanly
            const auto r = pipe.step({nirhands::Image{left.data(), W, H}, nirhands::Image{right.data(), W, H}},
                                     double(h.left_ns) * 1e-9);
            total += r.total_ms;
            ++n;
            if (!quiet) {
                std::cout << "{\"pair\":" << n - 1 << ",\"seq\":" << h.left_seq << ",\"detected\":" << r.detected
                          << ",\"detect_ms\":" << r.detect_ms << ",\"keypoints_ms\":" << r.keypoints_ms
                          << ",\"total_ms\":" << r.total_ms << ",\"seeds\":[";
                for (size_t k = 0; k < r.seeds.size(); ++k) {
                    const auto& s = r.seeds[k];
                    std::cout << (k ? "," : "") << "{\"center\":";
                    print_vec(std::cout, s.center);
                    std::cout << ",\"right\":" << s.is_right << ",\"score\":" << s.score << ",\"views\":" << s.views.size() << '}';
                }
                std::cout << "],\"hands\":[";
                for (size_t k = 0; k < r.hands.size(); ++k) {
                    const auto& hand = r.hands[k];
                    std::cout << (k ? "," : "") << "{\"id\":" << hand.id << ",\"right\":" << hand.is_right
                              << ",\"stereo\":" << hand.stereo << ",\"raw\":[";
                    for (int j = 0; j < nirhands::kJoints; ++j) { if (j) std::cout << ','; print_vec(std::cout, hand.raw[j]); }
                    std::cout << "],\"joints\":[";
                    for (int j = 0; j < nirhands::kJoints; ++j) { if (j) std::cout << ','; print_vec(std::cout, hand.joints[j]); }
                    std::cout << "]}";
                }
                std::cout << "]}\n";
            }
            if (max_pairs && n >= max_pairs) break;
        }
        std::cerr << "pairs " << n << " mean total_ms " << (n ? total / n : 0.0) << '\n';
        if (npu_budget > 0) {
            const auto f = models->fallback_stats();
            std::cerr << "npu hand calls: npu " << f.npu << ", ORT after budget " << f.budget << ", ORT while busy "
                      << f.busy << ", ORT predicted rotation " << f.predicted << '\n';
        }
        for (size_t k = 0; k < run_calls.size(); ++k)
            if (run_calls[k])
                std::cerr << "run " << k << ' ' << (k < run_names.size() ? run_names[k] : "?") << ": calls " << run_calls[k]
                          << " mean ms " << run_ms[k] / run_calls[k] << '\n';
        const char* names[] = {"detector maps", "keypoints", "disparity", "visibility_logit"};
        for (int k = 0; k < 4; ++k)
            if (calls[k])
                std::cerr << "npu vs cpu " << names[k] << ": calls " << calls[k] << " max " << worst[k]
                          << " mean-of-max " << sum[k] / calls[k] << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "nirhands_replay: " << e.what() << '\n';
        return 1;
    }
}
