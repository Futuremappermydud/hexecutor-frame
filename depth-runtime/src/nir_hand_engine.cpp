// Stereo NIR hand tracking engine; see nir_hand_engine.hpp. Moved from tools/frame_nir_hand_viewer.cpp (2026-11-30),
// which now reads the hands back through XR_EXT_hand_tracking.
#include "nir_hand_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <optional>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>

namespace nir_hand_engine {
namespace {
constexpr int W = 1056, H = 1024;
constexpr size_t Pixels = size_t(W) * H;

uint64_t clock_ns(clockid_t id) {
    timespec t{};
    clock_gettime(id, &t);
    return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}
int64_t monotonic_minus_raw() {
    int64_t offset = 0, best = INT64_MAX;
    for (int i = 0; i < 3; ++i) {
        const auto a = clock_ns(CLOCK_MONOTONIC), r = clock_ns(CLOCK_MONOTONIC_RAW);
        const auto b = clock_ns(CLOCK_MONOTONIC);
        if (int64_t(b - a) < best) { best = int64_t(b - a); offset = int64_t((a + b) / 2) - int64_t(r); }
    }
    return offset;
}
double percentile(std::vector<double>& v, double q) {
    if (v.empty()) return 0;
    const size_t k = std::min(v.size() - 1, size_t(q * double(v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(k), v.end());
    return v[k];
}

struct Header { char magic[8]; int64_t left_ns, right_ns; uint32_t left_seq, right_seq; };
static_assert(sizeof(Header) == 32, "FRNIR001 header size");
struct Pair {
    Header header{};
    uint64_t arrived_ns = 0;  // CLOCK_MONOTONIC when the last byte was read
    std::array<std::vector<uint8_t>, 2> image{{std::vector<uint8_t>(Pixels), std::vector<uint8_t>(Pixels)}};
};

enum class ReadStatus { Ok, End, Stopped, Error };

using hand_prediction::AdaptiveRigidPredictor;
struct PredictionTrack {
    std::shared_ptr<const AdaptiveRigidPredictor> predictor;
    int age = -1;
    int64_t last_seen = 0;
};

hand_prediction::Vec3 to_vec(const nirhands::Vec3& v) { return {v[0], v[1], v[2]}; }

void pin_to_inference_cpus() {
    // CPUs 2-7, as in the former viewer: ORT worker threads inherit the creating thread's affinity.
    cpu_set_t inference;
    CPU_ZERO(&inference);
    for (int cpu = 2; cpu < 8; ++cpu) CPU_SET(cpu, &inference);
    pthread_setaffinity_np(pthread_self(), sizeof(inference), &inference);
}
}  // namespace

uint64_t monotonic_ns() { return clock_ns(CLOCK_MONOTONIC); }

std::string usage() {
    return "  --models DIR [--qnn16-dir DIR --loader ELF --engine ELF --bootstrap ELF --chunk-probe ELF]\n"
           "  [--threads N (2)] [--cpu-detector-threads N (0)]\n"
           "  [--hybrid [--npu-budget MS] [--fallback-threads N]] [--max-wake-seconds S (1)]\n"
           "  [--async-detect] [--no-defer-detector] [--no-tentative-when-full] [--no-gate] [--old-tracker]\n"
           "  [--head-frame-smoothing] [--output skeleton|heatmap|combined] [--heatmap-weight W (0.5)]\n"
           "  [--xrservice PATH] [--device-config PATH] [--fifo PATH (/tmp/frame-nir-hands/pairs.fifo)]\n"
           "  [--exposure-offset-ms MS (12)] [--predict-reproj (default) | --no-predict-reproj]\n"
           "  [--idle-close-seconds S (3)] [--timing-every N (300, 0 = off)] [--prefer-fresh-pairs] [--detect-every N (15)] [--search-every N (12)]\n";
}

Options parse_options(const std::vector<std::string>& args,
                      const std::function<bool(const std::string&, const std::function<std::string()>&)>& extra) {
    Options o;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        const std::function<std::string()> value = [&]() -> std::string {
            if (++i >= args.size()) throw std::runtime_error("missing value for " + a);
            return args[i];
        };
        auto number = [&]() {
            const std::string text = value();
            size_t parsed = 0;
            const double v = std::stod(text, &parsed);
            if (parsed != text.size() || !std::isfinite(v)) throw std::runtime_error("invalid value for " + a + ": " + text);
            return v;
        };
        if (a == "--models") o.models = value();
        else if (a == "--qnn16-dir") o.qnn16_dir = value();
        else if (a == "--hybrid") o.hybrid = true;
        else if (a == "--async-detect") o.tracker.async_detect = true;
        else if (a == "--no-tentative-when-full") o.tracker.tentative_when_full = false;
        else if (a == "--head-frame-smoothing") o.head_frame_smoothing = true;
        else if (a == "--no-gate") o.tracker.plausibility_gate = false;
        else if (a == "--old-tracker") {
            o.tracker.plausibility_gate = false; o.tracker.max_speed_mps = 3.0; o.tracker.reanchor_m = 0.0;
            o.tracker.start_stereo_score = 0.35; o.tracker.start_mono_score = 0.5; o.tracker.min_forward_m = 0.0;
        }
        else if (a == "--npu-budget") o.npu_budget_ms = number();
        else if (a == "--fallback-threads") o.fallback_threads = int(number());
        else if (a == "--loader") o.artifacts.loader = value();
        else if (a == "--engine") o.artifacts.engine = value();
        else if (a == "--bootstrap") o.artifacts.bootstrap = value();
        else if (a == "--chunk-probe") o.artifacts.chunk_probe = value();
        else if (a == "--max-wake-seconds") o.max_wake_seconds = number();
        else if (a == "--xrservice") o.xrservice = value();
        else if (a == "--device-config") o.device = value();
        else if (a == "--fifo") o.fifo = value();
        else if (a == "--threads") o.threads = int(number());
        else if (a == "--cpu-detector-threads") {
            const double threads = number();
            if (threads < 0 || threads > 8 || std::floor(threads) != threads)
                throw std::runtime_error("--cpu-detector-threads must be an integer from 0 to 8");
            o.cpu_detector_threads = int(threads);
        }
        else if (a == "--predict-reproj") o.predict = true;
        else if (a == "--no-predict-reproj") o.predict = false;
        else if (a == "--output") {
            const std::string m = value();
            if (m == "skeleton") o.tracker.output = nirhands::TrackerConfig::Output::Skeleton;
            else if (m == "heatmap") o.tracker.output = nirhands::TrackerConfig::Output::Heatmap;
            else if (m == "combined") o.tracker.output = nirhands::TrackerConfig::Output::Combined;
            else throw std::runtime_error("--output must be skeleton, heatmap or combined");
        }
        else if (a == "--heatmap-weight") o.tracker.heatmap_angle_weight = number();
        else if (a == "--exposure-offset-ms") o.exposure_offset_ms = number();
        else if (a == "--no-defer-detector") o.defer_detector = false;
        else if (a == "--prefer-fresh-pairs") o.prefer_fresh_pairs = true;
        else if (a == "--detect-every") o.tracker.detect_every = std::max(0, std::stoi(value()));
        else if (a == "--search-every") o.tracker.search_every = std::max(1, std::stoi(value()));
        else if (a == "--idle-close-seconds") o.idle_close_seconds = number();
        else if (a == "--timing-every") o.timing_every = int(number());
        else if (!(extra && extra(a, value))) throw std::runtime_error("unknown option " + a);
    }
    if (o.models.empty()) throw std::runtime_error("--models is required");
    if (o.threads < 1 || o.threads > 8) throw std::runtime_error("--threads must be 1-8");
    if (o.cpu_detector_threads && (o.qnn16_dir.empty() || o.hybrid || !o.tracker.async_detect))
        throw std::runtime_error("--cpu-detector-threads needs QNN16 keypoints and --async-detect");
    if (!(o.exposure_offset_ms >= 0 && o.exposure_offset_ms <= 100)) throw std::runtime_error("--exposure-offset-ms must be 0-100");
    if (!(o.idle_close_seconds >= 0.5 && o.idle_close_seconds <= 600)) throw std::runtime_error("--idle-close-seconds must be 0.5-600");
    if (o.timing_every < 0) throw std::runtime_error("--timing-every must be >= 0");
    if (!o.qnn16_dir.empty() && (o.artifacts.loader.empty() || o.artifacts.engine.empty() ||
                                 o.artifacts.bootstrap.empty() || o.artifacts.chunk_probe.empty()))
        throw std::runtime_error("NIR QNN16 requires --loader, --engine, --bootstrap and --chunk-probe");
    return o;
}

Options parse_options(const std::vector<std::string>& args) { return parse_options(args, nullptr); }

// One open inference session. Members are destroyed pipeline first, then the models, then the DSP session.
struct Inference {
    std::unique_ptr<hexecutor::Session> session;
    std::mutex session_mutex;
    // Deferred async detector (pure-DSP --async-detect): the detector (program 0) waits until the step that launched
    // it has published, so the frame's keypoints do not queue behind it (replay at 120 Hz: step p50 21 ms, p90 32 ms
    // before). Its seeds are still used by the next step.
    bool defer = false;
    std::shared_ptr<nirhands::Models> nets;
    std::unique_ptr<nirhands::Pipeline> pipeline;

    ~Inference() {
        pipeline.reset();  // joins a pending async detector
        nets.reset();
        session.reset();   // closes the DSP session
    }
};

struct Engine::Impl {
    Options options;
    HeadPoseFn head_pose;
    LogFn log;

    mutable std::mutex mutex;
    std::condition_variable pair_ready;
    mutable std::condition_variable result_ready;  // notified on every published snapshot
    std::unique_ptr<Pair> newest, spare;
    std::shared_ptr<const Snapshot> snapshot;
    uint64_t pairs = 0, replaced = 0, camera_gaps = 0, results = 0;
    std::string error;
    uint64_t last_arrival_ns = 0;  // under mutex
    std::atomic<bool> stopping{false}, failed{false}, session_open{false};
    std::thread reader, worker;
    nirhands::Rig rig;

    void say(const std::string& line) const { if (log) log(line); }

    ReadStatus read_exact(int fd, void* dst, size_t n, bool wait_for_writer = false) {
        auto* p = static_cast<uint8_t*>(dst);
        bool wait = wait_for_writer;
        while (n) {
            if (stopping) return ReadStatus::Stopped;
            if (wait) {
                pollfd pfd{fd, POLLIN, 0};
                const int ready = poll(&pfd, 1, 100);
                if (ready < 0) { if (errno == EINTR) continue; return ReadStatus::Error; }
                if (!ready) continue;
                wait = false;
            }
            const auto got = ::read(fd, p, n);
            if (got < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN) { wait = true; continue; }
                return ReadStatus::Error;
            }
            if (got == 0) return ReadStatus::End;  // the writer closed
            p += got;
            n -= size_t(got);
        }
        return ReadStatus::Ok;
    }

    void read_loop() {
        bool reported_open_error = false;
        while (!stopping) {
            // Non-blocking open: a FIFO reader does not wait for a writer, and poll() only reports a hang-up once a
            // writer has come and gone. Reopening after each writer resynchronises the stream on the next header.
            const int fd = ::open(options.fifo.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0) {
                if (!reported_open_error) say("cannot open " + options.fifo + ": " + std::strerror(errno));
                reported_open_error = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                continue;
            }
            reported_open_error = false;
            // A 1 MB pipe takes a pair in a few writes instead of ~34 round trips through the default 64 KB.
            (void)fcntl(fd, F_SETPIPE_SZ, 1 << 20);
            int64_t last_left = 0;
            uint64_t stream_pairs = 0;
            while (!stopping) {
                std::unique_ptr<Pair> pair;
                { std::lock_guard<std::mutex> lock(mutex); pair = std::move(spare); }
                if (!pair) pair = std::make_unique<Pair>();
                // Poll before the first header so a FIFO with no writer does
                // not report immediate EOF. Drain queued bytes directly thereafter.
                if (read_exact(fd, &pair->header, sizeof(Header), stream_pairs == 0) != ReadStatus::Ok) break;
                if (std::memcmp(pair->header.magic, "FRNIR001", 8)) { say("expected an FRNIR001 stream; waiting for the next writer"); break; }
                if (read_exact(fd, pair->image[0].data(), Pixels) != ReadStatus::Ok ||
                    read_exact(fd, pair->image[1].data(), Pixels) != ReadStatus::Ok) break;
                pair->arrived_ns = monotonic_ns();
                const int64_t left = pair->header.left_ns;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    // Long exposures are 33.3 ms apart; a longer step means pairs never reached the engine.
                    if (last_left && left > last_left)
                        camera_gaps += uint64_t(std::max<int64_t>(0, std::llround(double(left - last_left) / 33.333e6) - 1));
                    ++pairs;
                    if (newest) {
                        ++replaced;  // inference was still busy: that pair is never inferred
                        if (!spare) spare = std::move(newest);
                    }
                    last_arrival_ns = pair->arrived_ns;
                    newest = std::move(pair);
                }
                pair_ready.notify_one();  // inference starts on arrival, not on a polling tick
                last_left = left;
                if (!stream_pairs++) say("pair stream started on " + options.fifo);
            }
            ::close(fd);
            if (stream_pairs) say("pair stream ended after " + std::to_string(stream_pairs) + " pairs");
        }
    }

    std::unique_ptr<Inference> open_inference() {
        auto inf = std::make_unique<Inference>();
        const auto& o = options;
        if (o.qnn16_dir.empty()) {
            pin_to_inference_cpus();
            inf->nets = std::make_shared<nirhands::Models>(o.models, o.threads);
        } else {
            const auto root = std::filesystem::path(o.qnn16_dir);
            const std::array<const char*, 2> names{"nirhands_detector", "nirhands_keypoints"};
            const size_t first_program = o.cpu_detector_threads ? 1 : 0;
            std::vector<hexecutor::Program> programs;
            for (size_t i = first_program; i < names.size(); ++i) {
                const auto prefix = root / names[i];
                programs.push_back(hexecutor::load_qnn16_program(prefix.string() + ".q16p", prefix.string() + ".q16c"));
            }
            const int kp_batch = !programs.back().inputs.empty() && !programs.back().inputs[0].shape.empty()
                                     ? int(programs.back().inputs[0].shape[0]) : 1;
            // Optional mixed split_v9_opt_v2 keypoint programs nirhands_keypoints_s<S>m<M> (S stereo pairs, M mono
            // slots); each call uses the smallest that holds its hands. NIRHANDS_NO_MIXED_PROGRAMS=1 skips them.
            struct Mixed { size_t run; int stereo, mono; std::vector<std::vector<size_t>> in, out; };
            std::vector<Mixed> mixed;
            for (int st = 0; st <= 2 && !std::getenv("NIRHANDS_NO_MIXED_PROGRAMS"); ++st)
                for (int mo = 0; st + mo <= 2; ++mo) {
                    const auto prefix = root / ("nirhands_keypoints_s" + std::to_string(st) + "m" + std::to_string(mo));
                    if (st + mo == 0 || (st == 2 && mo == 0) || !std::filesystem::exists(prefix.string() + ".q16p")) continue;
                    programs.push_back(hexecutor::load_qnn16_program(prefix.string() + ".q16p", prefix.string() + ".q16c"));
                    Mixed x{programs.size() - 1 + first_program, st, mo, {}, {}};
                    for (const auto& t : programs.back().inputs) x.in.push_back(t.shape);
                    for (const auto& t : programs.back().outputs) x.out.push_back(t.shape);
                    mixed.push_back(std::move(x));
                }
            // Raw U16 outputs (hexecutor Q16_IO_RAW_U16): the zero-copy consumer dequantizes them on the CPU.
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
            hexecutor::Artifacts artifacts = o.artifacts;
            artifacts.max_wake_seconds = o.max_wake_seconds;
            inf->session = std::make_unique<hexecutor::Session>(std::move(programs), artifacts);
            inf->defer = o.defer_detector && o.tracker.async_detect && !o.hybrid && !o.cpu_detector_threads;
            Inference* self = inf.get();
            nirhands::Models::Run runner = [self, first_program](size_t index,
                const std::vector<nirhands::Models::Buffer>& inputs, const nirhands::Geometry*) {
                if (index < first_program) throw std::logic_error("CPU detector requested a DSP program");
                std::vector<hexecutor::Buffer> request;
                for (const auto& input : inputs) request.push_back({input.data, input.bytes});
                std::lock_guard<std::mutex> lock(self->session_mutex);
                return self->session->run(request, index - first_program);
            };
            if (o.hybrid) {
                pin_to_inference_cpus();
                inf->nets = std::make_shared<nirhands::Models>(o.models, runner, o.threads, true, 2, o.fallback_threads);
                if (o.npu_budget_ms > 0) inf->nets->set_npu_fallback(o.npu_budget_ms, o.max_wake_seconds);
            } else {
                // Always pin to fast CPUs 2-7: crop warp, packing, native V12Heads and Causal Pillar 2 run on CPU.
                pin_to_inference_cpus();
                inf->nets = std::make_shared<nirhands::Models>(o.models, runner, o.cpu_detector_threads);
                // Zero-copy keypoint outputs: unpack straight from the DSP exchange memory under the session lock.
                inf->nets->set_run_view([self, first_program, encodings](size_t index,
                    const std::vector<nirhands::Models::Buffer>& inputs, const nirhands::Geometry*,
                    const nirhands::Models::Consume& consume) {
                    if (index < first_program) throw std::logic_error("CPU detector requested a DSP program");
                    std::vector<hexecutor::Buffer> request;
                    for (const auto& input : inputs) request.push_back({input.data, input.bytes});
                    // NIRHANDS_NPU_TIMING=1: split the keypoint DSP call into lock wait / submit+DSP+return / consume.
                    static const bool npu_timing = std::getenv("NIRHANDS_NPU_TIMING") != nullptr;
                    using C = std::chrono::steady_clock;
                    const auto t0 = C::now();
                    std::lock_guard<std::mutex> lock(self->session_mutex);
                    const auto t1 = C::now();
                    C::time_point t2{};
                    self->session->run_view(request, index - first_program, [&](const std::vector<hexecutor::Buffer>& out) {
                        t2 = C::now();
                        const auto& enc = encodings[index - first_program];
                        std::vector<nirhands::Models::Buffer> views;
                        for (size_t i = 0; i < out.size(); ++i)
                            views.push_back({out[i].data, out[i].bytes, enc[i].first, enc[i].second});
                        consume(views);
                    });
                    if (npu_timing) {
                        const auto t3 = C::now();
                        static std::vector<double> lk, call, dsp, use;
                        auto ms = [](C::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
                        lk.push_back(ms(t1 - t0));
                        call.push_back(ms(t2 - t1));
                        dsp.push_back(double(self->session->profile().timer_ticks) / 19200.0);
                        use.push_back(ms(t3 - t2));
                        if (lk.size() == 300) {
                            auto p50 = [](std::vector<double> v) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
                            std::fprintf(stderr, "[npu timing] ms p50: lock wait %.2f, submit->outputs %.2f (DSP timer %.2f), consume %.2f\n",
                                         p50(lk), p50(call), p50(dsp), p50(use));
                            lk.clear(); call.clear(); dsp.clear(); use.clear();
                        }
                    }
                });
            }
            if (kp_batch > 1) inf->nets->set_npu_batch(kp_batch);
            for (const auto& x : mixed) {
                inf->nets->add_npu_keypoint_program(x.run, x.stereo, x.mono, x.in, x.out);
                say("keypoint program s" + std::to_string(x.stereo) + "m" + std::to_string(x.mono) + " loaded");
            }
        }
        inf->pipeline = std::make_unique<nirhands::Pipeline>(rig, inf->nets, o.tracker);
        return inf;
    }

    void fail(const std::string& what) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            error = what;
        }
        failed = true;
        say("inference stopped: " + what + " (restart SteamVR after checking the DSP state)");
    }

    void work_loop() {
        std::unique_ptr<Inference> inf;
        std::unordered_map<int, PredictionTrack> tracks;
        struct Window {
            std::vector<double> queue, step, pose, pipeline, ready_to_publish, publish;
            uint64_t results = 0, hands = 0, first_ns = 0, pairs = 0, replaced = 0, gaps = 0;
            uint64_t stale = 0;
        } window;
        const size_t timing_every = size_t(options.timing_every);
        const auto idle_ns = uint64_t(options.idle_close_seconds * 1e9);
        // At 90 Hz a long inference can leave a queued pair several milliseconds old. Let the next pair reset
        // cadence instead of carrying that delay across otherwise fast steps.
        constexpr uint64_t kStallNs = 14'000'000, kStaleQueueNs = 500'000;
        bool stalled = false;
        auto close = [&](const char* why) {
            if (!inf) return;
            inf.reset();
            tracks.clear();
            session_open = false;
            stalled = false;
            if (timing_every) {
                std::lock_guard<std::mutex> lock(mutex);
                window = Window{};
                window.pairs = pairs;
                window.replaced = replaced;
                window.gaps = camera_gaps;
            }
            say(std::string("inference session closed (") + why + ")");
        };
        while (!stopping) {
            std::unique_ptr<Pair> pair;
            uint64_t start_ns = 0;
            {
                std::unique_lock<std::mutex> lock(mutex);
                const auto ready = [&] { return stopping || newest; };
                if (inf) {
                    const uint64_t elapsed = monotonic_ns() - last_arrival_ns;
                    if (elapsed < idle_ns)
                        pair_ready.wait_for(lock, std::chrono::nanoseconds(idle_ns - elapsed), ready);
                } else {
                    pair_ready.wait(lock, ready);
                }
                if (stopping) break;
                if (newest) { pair = std::move(newest); start_ns = monotonic_ns(); }
            }
            if (!pair) {
                // The timed wait expired with no pair queued. A new arrival
                // during close will be available to reopen the session.
                if (inf) close("no pairs");
                continue;
            }
            auto recycle = [&] { std::lock_guard<std::mutex> lock(mutex); if (!spare) spare = std::move(pair); };
            if (failed) { recycle(); continue; }
            if (std::exchange(stalled, false) && start_ns - pair->arrived_ns > kStaleQueueNs) {
                if (timing_every) ++window.stale;
                recycle();
                continue;
            }
            if (!inf) {
                const uint64_t t0 = monotonic_ns();
                window.first_ns = pair->arrived_ns;
                try { inf = open_inference(); }
                catch (const std::exception& e) { inf.reset(); fail(std::string("opening the session: ") + e.what()); recycle(); continue; }
                session_open = true;
                char line[128];
                std::snprintf(line, sizeof line, "inference session open (%s) in %.2f s",
                              options.qnn16_dir.empty() ? "ONNX Runtime" : options.hybrid ? "CDSP hybrid" :
                                  options.cpu_detector_threads ? "CPU detector, CDSP keypoints" : "CDSP",
                              double(monotonic_ns() - t0) * 1e-9);
                say(line);
                recycle();  // stale by now; take the next pair
                continue;
            }
            try {
                // V4L2 end-of-readout time on CLOCK_MONOTONIC, and the mid-exposure the head pose is taken at.
                const int64_t stamp = int64_t((pair->header.left_ns + pair->header.right_ns) / 2) + monotonic_minus_raw();
                const int64_t captured = stamp - int64_t(options.exposure_offset_ms * 1e6);
                nirhands::Pose world_from_head;
                const bool locked = pair->header.left_ns > 0 && captured > 0 && head_pose &&
                                    head_pose(uint64_t(captured), world_from_head);
                const uint64_t posed_ns = timing_every ? monotonic_ns() : 0;
                // Tie the detector to this result even if its worker only starts during the next step.
                // Destroying the promise on error also releases the wait before we close the pipeline.
                std::optional<std::promise<void>> release_detector;
                std::shared_future<void> detector_ready;
                if (inf->defer) detector_ready = release_detector.emplace().get_future().share();
                // Smooth joints in world space so head motion is not filtered as hand motion.
                const auto result = inf->pipeline->step({nirhands::Image{pair->image[0].data(), W, H},
                                                         nirhands::Image{pair->image[1].data(), W, H}},
                                                        double(pair->header.left_ns) * 1e-9,
                                                        locked && !options.head_frame_smoothing ? &world_from_head : nullptr,
                                                        std::move(detector_ready));
                const uint64_t stepped_ns = timing_every ? monotonic_ns() : 0;
                const bool predict = options.predict && locked;
                if (!predict) tracks.clear();
                auto snap = std::make_shared<Snapshot>();
                for (const auto& hand : result.hands) {
                    Hand out;
                    out.track = hand.id;
                    out.right = hand.is_right;
                    out.world_locked = locked;
                    out.stereo = hand.stereo;
                    out.age = hand.age;
                    for (size_t j = 0; j < out.joints.size(); ++j) {
                        out.joints[j] = to_vec(locked ? world_from_head * hand.joints[j] : hand.joints[j]);
                        out.raw_joints[j] = to_vec(locked ? world_from_head * hand.raw[j] : hand.raw[j]);
                    }
                    if (predict) {
                        auto& track = tracks[hand.id];
                        track.last_seen = captured;
                        // The pipeline can return a held track after rejecting a measurement. Its age advances only
                        // when it accepts fresh joints.
                        if (track.age != hand.age) {
                            AdaptiveRigidPredictor::Joints filt;
                            // Feed Soft 1-Euro world-filtered joints (not raw single-frame jitter) into predictor.
                            for (size_t j = 0; j < filt.size(); ++j) filt[j] = to_vec(world_from_head * hand.joints[j]);
                            auto next = track.predictor ? std::make_shared<AdaptiveRigidPredictor>(*track.predictor)
                                                        : std::make_shared<AdaptiveRigidPredictor>();
                            if (next->update(captured, filt)) track.predictor = std::move(next);
                        }
                        track.age = hand.age;
                        out.predictor = track.predictor;
                    }
                    snap->hands.push_back(std::move(out));
                }
                for (auto it = tracks.begin(); it != tracks.end();) {
                    if (captured - it->second.last_seen > AdaptiveRigidPredictor::kResetGapNs) it = tracks.erase(it);
                    else ++it;
                }
                const uint64_t publish_ns = monotonic_ns();
                stalled = options.prefer_fresh_pairs && publish_ns - start_ns > kStallNs;
                snap->exposure_ns = captured > 0 ? uint64_t(captured) : 0;
                snap->arrived_ns = pair->arrived_ns;
                snap->start_ns = start_ns;
                snap->publish_ns = publish_ns;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    snap->seq = ++results;
                    snapshot = snap;
                    if (!spare) spare = std::move(pair);
                }
                result_ready.notify_all();
                if (release_detector) release_detector->set_value();
                if (!timing_every) continue;
                const auto ms = [](uint64_t from, uint64_t to) { return double(int64_t(to - from)) * 1e-6; };
                ++window.results;
                window.hands += snap->hands.size();
                window.queue.push_back(ms(snap->arrived_ns, start_ns));
                window.step.push_back(ms(start_ns, publish_ns));
                window.pose.push_back(ms(start_ns, posed_ns));
                window.pipeline.push_back(ms(posed_ns, stepped_ns));
                window.ready_to_publish.push_back(ms(snap->arrived_ns, publish_ns));
                if (snap->exposure_ns) window.publish.push_back(ms(snap->exposure_ns, publish_ns));
                if (window.results >= timing_every) {
                    uint64_t p, r, g;
                    { std::lock_guard<std::mutex> lock(mutex); p = pairs; r = replaced; g = camera_gaps; }
                    auto pq = [](std::vector<double>& v, bool include_p99 = false) {
                        const double p50 = percentile(v, .5);
                        const double p90 = percentile(v, .9);
                        char t[48];
                        if (include_p99) std::snprintf(t, sizeof t, "%.1f/%.1f/%.1f", p50, p90, percentile(v, .99));
                        else std::snprintf(t, sizeof t, "%.1f/%.1f", p50, p90);
                        v.clear();
                        return std::string(t);
                    };
                    const double span = double(publish_ns - window.first_ns) * 1e-9;
                    char head[200];
                    std::snprintf(head, sizeof head, "[timing] %llu results %.1f Hz, %.2f hands/result, pairs %llu (camera gaps %llu, not inferred %llu, stale %llu)",
                                  (unsigned long long)window.results, span > 0 ? double(window.results) / span : 0.0,
                                  double(window.hands) / double(window.results), (unsigned long long)(p - window.pairs),
                                  (unsigned long long)(g - window.gaps), (unsigned long long)(r - window.replaced + window.stale),
                                  (unsigned long long)window.stale);
                    say(std::string(head) + " | ms p50/p90: queue " + pq(window.queue) + ", step " + pq(window.step) +
                        " (pose " + pq(window.pose) + ", pipeline " + pq(window.pipeline) + "), exposure->publish " +
                        pq(window.publish) + ", ready->publish p50/p90/p99 " + pq(window.ready_to_publish, true));
                    window.results = window.hands = window.stale = 0;
                    window.first_ns = publish_ns; window.pairs = p; window.replaced = r; window.gaps = g;
                }
            } catch (const std::exception& e) {
                fail(e.what());
                close("inference error");
                recycle();
            }
        }
        close("stopping");
    }
};

Engine::Engine(Options options, HeadPoseFn head_pose, LogFn log) : impl_(std::make_unique<Impl>()) {
    impl_->options = std::move(options);
    impl_->head_pose = std::move(head_pose);
    impl_->log = std::move(log);
}

Engine::~Engine() { stop(); }

void Engine::start() {
    auto& m = *impl_;
    if (m.reader.joinable() || m.worker.joinable()) return;
    m.rig = nirhands::load_rig(m.options.xrservice, m.options.device);
    const auto fifo = std::filesystem::path(m.options.fifo);
    if (fifo.has_parent_path()) std::filesystem::create_directories(fifo.parent_path());
    struct stat st{};
    if (::stat(fifo.c_str(), &st) == 0) {
        if (!S_ISFIFO(st.st_mode)) throw std::runtime_error(m.options.fifo + " exists and is not a FIFO");
    } else if (::mkfifo(fifo.c_str(), 0660) != 0 && errno != EEXIST) {
        throw std::runtime_error("cannot create FIFO " + m.options.fifo + ": " + std::strerror(errno));
    }
    m.stopping = false;
    m.reader = std::thread([&m] { m.read_loop(); });
    m.worker = std::thread([&m] {
        try { m.work_loop(); }
        catch (const std::exception& e) { m.fail(e.what()); }
    });
}

void Engine::stop() {
    if (!impl_) return;
    auto& m = *impl_;
    {
        std::lock_guard<std::mutex> lock(m.mutex);
        m.stopping = true;
    }
    m.pair_ready.notify_all();
    if (m.reader.joinable()) m.reader.join();
    if (m.worker.joinable()) m.worker.join();
}

std::shared_ptr<const Snapshot> Engine::latest() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->snapshot;
}

bool Engine::wait_newer(uint64_t seq, uint64_t deadline_ns) const {
    std::unique_lock<std::mutex> lock(impl_->mutex);
    const auto newer = [&] { return impl_->snapshot && impl_->snapshot->seq > seq; };
    if (newer()) return true;
    const uint64_t now = monotonic_ns();
    if (deadline_ns <= now) return false;
    return impl_->result_ready.wait_for(lock, std::chrono::nanoseconds(deadline_ns - now), newer);
}

Stats Engine::stats() const {
    const auto& m = *impl_;
    Stats s;
    uint64_t last;
    {
        std::lock_guard<std::mutex> lock(m.mutex);
        s.pairs = m.pairs; s.replaced = m.replaced; s.camera_gaps = m.camera_gaps; s.results = m.results; s.error = m.error;
        last = m.last_arrival_ns;
    }
    s.streaming = last && monotonic_ns() - last < uint64_t(m.options.idle_close_seconds * 1e9);
    s.session_open = m.session_open;
    s.failed = m.failed;
    return s;
}

const Options& Engine::options() const { return impl_->options; }

}  // namespace nir_hand_engine
