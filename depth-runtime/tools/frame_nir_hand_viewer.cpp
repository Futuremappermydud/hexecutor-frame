// Native stereo NIR capture stream -> hand tracker -> transparent OpenXR layer.
#include "hand_viewer_xr.hpp"
#include "hand_pose_predictor.hpp"
#include "nirhands/pipeline.hpp"
#include "hexecutor/executor.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <thread>
#include <time.h>
#include <unordered_map>
#include <unistd.h>
#include <vector>

namespace {
constexpr int W = 1056, H = 1024;
constexpr size_t Pixels = size_t(W) * H;
volatile std::sig_atomic_t interrupted = 0;
std::atomic<bool> stop{false};
void interrupt(int) { interrupted = 1; }
uint64_t clock_ns(clockid_t id) {
    timespec t{};
    clock_gettime(id, &t);
    return uint64_t(t.tv_sec) * 1000000000ull + t.tv_nsec;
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
struct Header { char magic[8]; int64_t left_ns, right_ns; uint32_t left_seq, right_seq; };
static_assert(sizeof(Header) == 32, "FRNIR001 header size");
struct Pair {
    Header header{};
    uint64_t arrived_ns = 0;  // CLOCK_MONOTONIC when the last byte was read
    std::array<std::vector<uint8_t>, 2> image{{std::vector<uint8_t>(Pixels), std::vector<uint8_t>(Pixels)}};
};
// One published inference result. Times are CLOCK_MONOTONIC ns.
struct Result {
    std::shared_ptr<const HandScene> scene;
    uint64_t seq = 0;          // publish counter
    uint64_t exposure_ns = 0;  // estimated mid-exposure (0: unknown)
    uint64_t arrived_ns = 0, start_ns = 0, publish_ns = 0;
    double pose_ms = 0, pipeline_ms = 0;  // head pose lookup and Pipeline::step inside the step
};
struct Shared {
    std::mutex mutex;
    std::condition_variable pair_ready;  // reader -> worker: a new pair is in `newest`
    std::condition_variable published;   // worker -> render: `result` changed
    std::shared_ptr<Pair> newest;        // complete pair the worker has not taken yet
    std::shared_ptr<Pair> spare;         // buffer the worker has finished with, reused by the reader
    Result result;
    bool busy = false;                   // the worker is inside Pipeline::step
    uint64_t step_start_ns = 0;
    double step_ns_ema = 0;              // running step duration, for the render latch wait
    uint64_t pairs = 0, replaced = 0, camera_gaps = 0;  // pairs read, pairs replaced before inference took them, missing 30 Hz camera pairs
    std::atomic<bool> eof{false}, failed{false};
};
double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    const size_t k = std::min(v.size() - 1, size_t(q * double(v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(k), v.end());
    return v[k];
}
using hand_prediction::AdaptiveRigidPredictor;
struct ReprojectionTrack {
    std::shared_ptr<const AdaptiveRigidPredictor> predictor;
    int age = -1;
    int64_t last_seen = 0;
};
bool read_bytes(void* dst, size_t n) {
    auto* p=static_cast<uint8_t*>(dst);
    while (n && !stop) {
        pollfd fd{STDIN_FILENO,POLLIN,0};
        if (poll(&fd,1,100)<0) { if (errno == EINTR) continue; return false; }
        if (!fd.revents) continue;
        const auto got=read(STDIN_FILENO,p,n);
        if (got<0 && errno == EINTR) continue;
        if (got<=0) return false;
        p+=got; n-=size_t(got);
    }
    return n==0;
}
std::array<float,3> rotate(const std::array<float,4>& q, std::array<float,3> v) {
    const std::array<float,3> u{q[0], q[1], q[2]};
    const std::array<float,3> t{2*(u[1]*v[2]-u[2]*v[1]), 2*(u[2]*v[0]-u[0]*v[2]), 2*(u[0]*v[1]-u[1]*v[0])};
    for (int k=0;k<3;++k) v[k]+=q[3]*t[k]+u[(k+1)%3]*t[(k+2)%3]-u[(k+2)%3]*t[(k+1)%3];
    return v;
}
std::array<float,3> place_joint(const nirhands::Vec3& joint, const HeadPose* head) {
    std::array<float,3> p{float(joint[0]),float(joint[1]),float(joint[2])};
    if (head) {
        p=rotate(head->orientation,p);
        for (int k=0;k<3;++k) p[k]+=head->position[k];
    }
    return p;
}
}
// Head pose (unit quaternion x,y,z,w + position) as a rigid transform: p_world = R p_head + t.
nirhands::Pose pose_from(const HeadPose& h) {
    const double x=h.orientation[0], y=h.orientation[1], z=h.orientation[2], w=h.orientation[3];
    nirhands::Pose p;
    p.R.m={1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w),
           2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w),
           2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)};
    p.t={h.position[0],h.position[1],h.position[2]};
    return p;
}

bool head_frame_smoothing=false;  // --head-frame-smoothing: old behaviour (filter in head frame), for A/B

// Capture -> inference -> display alignment (2026-11-22):
//  --exposure-offset-ms MS  the FRNIR001 timestamps are V4L2 end-of-readout times; mid-exposure is MS earlier (12:
//                           the IR yaw viewer's pose-offset sweep was best near 12.5 ms on the same cameras). The head
//                           pose for world locking and the latency figures use mid-exposure.
//  --refresh-rate HZ        display rate to request (XR_FB_display_refresh_rate). SteamVR gives this app 72 Hz, which
//                           holds 30 Hz results for 2 or 3 frames in turn; 120 Hz (4 per camera frame) also halves the
//                           wait for the next frame. 0 keeps the runtime's rate.
//  --latch-wait-ms MS       the render thread waits up to MS for a result that is due, instead of showing it one display
//                           frame later. 0 turns it off.
//  --timing-every N         print a [timing] line every N results (0: never).
//  --early-latch            A/B only: take the scene before xrWaitFrame, as before 2026-11-22 (implies no latch wait).
//  --render-hidden          test aid: render while the session is not visible (nobody wearing the headset).
//  --no-defer-detector      A/B only: let the async DSP detector run alongside the frame's keypoints (see runner).
double exposure_offset_ms=12, refresh_hz=120, latch_wait_ms=2;
int timing_every=60;
bool early_latch=false, render_hidden=false, defer_detector=true;

int main(int argc, char** argv) {
    std::string models, qnn16_dir, xrservice="/persist/xrservice.json", device="/persist/device_config.json";
    hexecutor::Artifacts artifacts;
    int threads=2, seconds=0;
    bool hybrid=false;
    double npu_budget=0;  // --npu-budget MS: Models::set_npu_fallback (hybrid)
    int fallback_threads=2;
    double max_wake_seconds=1.0;  // --max-wake-seconds S: Artifacts::max_wake_seconds (long wakes need XRService off the CDSP)  // --fallback-threads N: hybrid ORT session 2 (DSP-busy fallback, third track)  // --hybrid: with --qnn16-dir, the second hand and the detector run on ORT (--threads each)
    bool predict_reproj=true;
    double predict_max_seconds=AdaptiveRigidPredictor::kMaxHorizon;
    nirhands::TrackerConfig tracker;
    try {
        for (int i=1;i<argc;++i) {
            const std::string a=argv[i];
            auto value=[&]() -> std::string { if (++i>=argc) throw std::runtime_error("missing value for " + a); return argv[i]; };
            if (a=="--models") models=value();
            else if (a=="--qnn16-dir") qnn16_dir=value();
            else if (a=="--hybrid") hybrid=true;
            else if (a=="--async-detect") tracker.async_detect=true;
            else if (a=="--no-tentative-when-full") tracker.tentative_when_full=false;
            else if (a=="--head-frame-smoothing") head_frame_smoothing=true;
            else if (a=="--no-gate") tracker.plausibility_gate=false;  // A/B: no tracker plausibility gate
            else if (a=="--old-tracker") { tracker.plausibility_gate=false; tracker.max_speed_mps=3.0; tracker.reanchor_m=0.0; tracker.start_stereo_score=0.35; tracker.start_mono_score=0.5; tracker.min_forward_m=0.0; }  // A/B: tracker before 2026-11-22
            else if (a=="--npu-budget") npu_budget=std::stod(value());
            else if (a=="--fallback-threads") fallback_threads=std::stoi(value());
            else if (a=="--loader") artifacts.loader=value();
            else if (a=="--engine") artifacts.engine=value();
            else if (a=="--bootstrap") artifacts.bootstrap=value();
            else if (a=="--chunk-probe") artifacts.chunk_probe=value();
            else if (a=="--max-wake-seconds") max_wake_seconds=std::stod(value());
            else if (a=="--xrservice") xrservice=value();
            else if (a=="--device-config") device=value();
            else if (a=="--threads") threads=std::stoi(value());
            else if (a=="--seconds") seconds=std::stoi(value());
            else if (a=="--predict-reproj") predict_reproj=true;
            else if (a=="--no-predict-reproj") predict_reproj=false;
            else if (a=="--predict-max-ms") {
                const auto arg=value();
                size_t parsed=0;
                const double ms=std::stod(arg,&parsed);
                if (parsed!=arg.size() || !std::isfinite(ms) || ms<0 || ms>75)
                    throw std::runtime_error("--predict-max-ms must be between 0 and 75");
                predict_max_seconds=ms/1000;
            }
            else if (a=="--output") {
                const std::string o=value();
                if (o=="skeleton") tracker.output=nirhands::TrackerConfig::Output::Skeleton;
                else if (o=="heatmap") tracker.output=nirhands::TrackerConfig::Output::Heatmap;
                else if (o=="combined") tracker.output=nirhands::TrackerConfig::Output::Combined;
                else throw std::runtime_error("--output must be skeleton, heatmap or combined");
            }
            else if (a=="--heatmap-weight") tracker.heatmap_angle_weight=std::stod(value());
            else if (a=="--exposure-offset-ms") exposure_offset_ms=std::stod(value());
            else if (a=="--refresh-rate") refresh_hz=std::stod(value());
            else if (a=="--latch-wait-ms") latch_wait_ms=std::stod(value());
            else if (a=="--timing-every") timing_every=std::stoi(value());
            else if (a=="--early-latch") early_latch=true;
            else if (a=="--render-hidden") render_hidden=true;
            else if (a=="--no-defer-detector") defer_detector=false;
            else if (a=="--help") { std::cout << "frame_nir_hand_viewer --models DIR [--qnn16-dir DIR --loader ELF --engine ELF --bootstrap ELF --chunk-probe ELF] [--threads N] [--seconds N] [--hybrid [--npu-budget MS] [--fallback-threads N]] [--async-detect] [--no-tentative-when-full] [--head-frame-smoothing] [--no-gate] [--old-tracker] [--max-wake-seconds S]\n"
                                                 "  [--output skeleton|heatmap|combined] [--heatmap-weight W]\n"
                                                 "  [--exposure-offset-ms MS (12)] [--refresh-rate HZ (120, 0 = runtime's)] [--latch-wait-ms MS (2, 0 = off)] [--timing-every N (60)] [--early-latch] [--render-hidden] [--no-defer-detector]\n"
                                                 "  [--predict-reproj (default) | --no-predict-reproj] [--predict-max-ms 0..75]\n"
                                                 "  skeleton models only; combined = wearer's bones, finger angles (1-W) skeleton + W heatmap (W=0.5)\n"; return 0; }
            else throw std::runtime_error("unknown option " + a);
        }
        if (models.empty() || threads<1 || threads>8 || seconds<0) throw std::runtime_error("invalid --models, --threads or --seconds");
        if (!(exposure_offset_ms>=0 && exposure_offset_ms<=100) || !(refresh_hz>=0 && refresh_hz<=240) ||
            !(latch_wait_ms>=0 && latch_wait_ms<=10) || timing_every<0)
            throw std::runtime_error("invalid --exposure-offset-ms (0-100), --refresh-rate (0-240), --latch-wait-ms (0-10) or --timing-every");
        if (!qnn16_dir.empty() && (artifacts.loader.empty() || artifacts.engine.empty() ||
            artifacts.bootstrap.empty() || artifacts.chunk_probe.empty()))
            throw std::runtime_error("NIR QNN16 requires --loader, --engine, --bootstrap and --chunk-probe");
        std::signal(SIGINT, interrupt); std::signal(SIGTERM, interrupt);
        auto rig=nirhands::load_rig(xrservice,device);
        // ORT creates its thread pools during session construction. Restore the main
        // thread afterward; ORT workers retain the inherited affinity mask.
        cpu_set_t original, inference;
        const bool have_affinity = pthread_getaffinity_np(pthread_self(), sizeof(original), &original) == 0;
        CPU_ZERO(&inference);
        if (have_affinity) for (int cpu=2; cpu<8; ++cpu) if (CPU_ISSET(cpu, &original)) CPU_SET(cpu, &inference);
        const bool pinned = qnn16_dir.empty() && have_affinity && CPU_COUNT(&inference) && pthread_setaffinity_np(pthread_self(), sizeof(inference), &inference) == 0;
        std::shared_ptr<nirhands::Models> nets;
        try { if (qnn16_dir.empty()) nets=std::make_shared<nirhands::Models>(models,threads); }
        catch (...) { if (pinned) pthread_setaffinity_np(pthread_self(), sizeof(original), &original); throw; }
        if (pinned) pthread_setaffinity_np(pthread_self(), sizeof(original), &original);
        else if (qnn16_dir.empty()) std::cerr << "Warning: could not pin ORT threads to CPUs 2–7\n";
        HandViewerXr viewer; viewer.requestRefreshRate(float(refresh_hz)); viewer.renderWhenHidden(render_hidden); viewer.initialize();
        Shared shared;
        // A 1 MB pipe takes a pair in a few writes instead of ~34 round trips through the default 64 KB (no-op when
        // stdin is a file).
        (void)fcntl(STDIN_FILENO, F_SETPIPE_SZ, 1<<20);
        std::thread reader([&] {
            int64_t last_left=0;
            while (!stop) {
                std::shared_ptr<Pair> pair;
                { std::lock_guard<std::mutex> lock(shared.mutex); pair=std::move(shared.spare); }
                if (!pair) pair=std::make_shared<Pair>();
                if (!read_bytes(&pair->header,sizeof(Header))) break;
                if (std::memcmp(pair->header.magic,"FRNIR001",8)) { std::cerr << "expected FRNIR001 stream\n"; shared.failed=true; break; }
                if (!read_bytes(pair->image[0].data(),Pixels) || !read_bytes(pair->image[1].data(),Pixels)) break;
                pair->arrived_ns=clock_ns(CLOCK_MONOTONIC);
                const int64_t left=pair->header.left_ns;
                {
                    std::lock_guard<std::mutex> lock(shared.mutex);
                    // Long exposures are 33.3 ms apart; a longer step means pairs never reached the viewer.
                    if (last_left && left>last_left) shared.camera_gaps+=uint64_t(std::max<int64_t>(0,std::llround(double(left-last_left)/33.333e6)-1));
                    ++shared.pairs;
                    if (shared.newest) ++shared.replaced;  // the worker was still busy: that pair is never inferred
                    shared.newest=std::move(pair);
                }
                last_left=left;
                shared.pair_ready.notify_one();  // inference starts on arrival, not on a polling tick
            }
            shared.eof=true;
            shared.pair_ready.notify_one();
        });
        std::thread worker([&] {
            try {
                std::unique_ptr<hexecutor::Session> session;
                std::mutex session_mutex;
                // One DSP session runs both programs. With --async-detect the pipeline launches the detector (program
                // 0) before the frame's keypoints (program 1), so on detector frames the keypoints queued behind it
                // (replay at 120 Hz: step p50 21 ms, p90 32 ms). The detector now waits until the step has published:
                // it runs in the DSP's idle time before the next pair, and its seeds are used by the next step as
                // before. Only for the pure-DSP async path (a synchronous detector runs inside the step).
                const bool defer=defer_detector && tracker.async_detect && !hybrid && !qnn16_dir.empty();
                std::mutex order_mutex;
                std::condition_variable order_cv;
                uint64_t step_index=0, steps_done=0;  // under order_mutex
                if (!qnn16_dir.empty()) {
                    const auto root=std::filesystem::path(qnn16_dir);
                    std::vector<hexecutor::Program> programs;
                    for (const char* name : {"nirhands_detector", "nirhands_keypoints"}) {
                        const auto prefix=root/name;
                        programs.push_back(hexecutor::load_qnn16_program(prefix.string()+".q16p",prefix.string()+".q16c"));
                    }
                    const int kp_batch = (!programs[1].inputs.empty() && !programs[1].inputs[0].shape.empty())
                                             ? int(programs[1].inputs[0].shape[0]) : 1;
                    artifacts.max_wake_seconds=max_wake_seconds;
                    session=std::make_unique<hexecutor::Session>(std::move(programs),artifacts);
                    nirhands::Models::Run runner=[&](size_t index,const std::vector<nirhands::Models::Buffer>& inputs,const nirhands::Geometry*) {
                        std::vector<hexecutor::Buffer> request;
                        for (const auto& input : inputs) request.push_back({input.data,input.bytes});
                        if (defer && index==0) {
                            // Wait for the step that launched this call, not a later one: the next step collects
                            // this result first thing. Bounded, so a stuck step cannot hold detection back.
                            std::unique_lock<std::mutex> order(order_mutex);
                            const uint64_t launched_by=step_index;
                            order_cv.wait_for(order,std::chrono::milliseconds(60),[&] { return steps_done>=launched_by || stop.load(); });
                        }
                        std::lock_guard<std::mutex> lock(session_mutex);
                        return session->run(request,index);
                    };
                    if (hybrid) {
                        // ORT worker threads inherit this thread's affinity at session construction: CPUs 2-7.
                        cpu_set_t ort; CPU_ZERO(&ort);
                        for (int cpu=2; cpu<8; ++cpu) CPU_SET(cpu, &ort);
                        pthread_setaffinity_np(pthread_self(), sizeof(ort), &ort);
                        nets=std::make_shared<nirhands::Models>(models,runner,threads,true,2,fallback_threads);
                        if (npu_budget>0) nets->set_npu_fallback(npu_budget,max_wake_seconds);
                    } else {
                        nets=std::make_shared<nirhands::Models>(models,runner);
                    }
                    if (kp_batch>1) nets->set_npu_batch(kp_batch);
                }
                nirhands::Pipeline pipeline(rig,nets,tracker);
                std::unordered_map<int, ReprojectionTrack> reprojection_tracks;
                uint64_t reprojection_space=0;
                cpu_set_t inference; CPU_ZERO(&inference);
                for (int cpu=2; cpu<8; ++cpu) CPU_SET(cpu, &inference);
                if (qnn16_dir.empty() || hybrid) pthread_setaffinity_np(pthread_self(), sizeof(inference), &inference);
                while (!stop) {
                    std::shared_ptr<Pair> pair;
                    uint64_t start_ns=0;
                    {
                        std::unique_lock<std::mutex> lock(shared.mutex);
                        shared.pair_ready.wait_for(lock,std::chrono::milliseconds(100),[&] { return stop || shared.eof || shared.newest; });
                        if (!shared.newest) { if (shared.eof) break; continue; }
                        pair=std::move(shared.newest);
                        start_ns=clock_ns(CLOCK_MONOTONIC);
                        shared.busy=true; shared.step_start_ns=start_ns;
                    }
                    auto scene=std::make_shared<HandScene>();
                    HeadPose head;
                    // V4L2 end-of-readout time on CLOCK_MONOTONIC, and the mid-exposure the head pose must be taken at.
                    const int64_t stamp=int64_t((pair->header.left_ns+pair->header.right_ns)/2)+monotonic_minus_raw();
                    const int64_t captured=stamp-int64_t(exposure_offset_ms*1e6);
                    scene->local_space=pair->header.left_ns>0 && captured>0 && viewer.headPoseAt(uint64_t(captured),head);
                    const uint64_t posed_ns=clock_ns(CLOCK_MONOTONIC);
                    if (defer) { std::lock_guard<std::mutex> order(order_mutex); ++step_index; }
                    // Smooth joints in LOCAL (world) space so head motion is not filtered as hand motion.
                    const nirhands::Pose world_from_head=pose_from(head);
                    const auto result=pipeline.step({nirhands::Image{pair->image[0].data(),W,H},nirhands::Image{pair->image[1].data(),W,H}}, double(pair->header.left_ns)*1e-9,
                                                    scene->local_space && !head_frame_smoothing ? &world_from_head : nullptr);
                    const uint64_t stepped_ns=clock_ns(CLOCK_MONOTONIC);
                    const bool reproject=predict_reproj && scene->local_space && head.xr_time!=0;
                    if (!reproject || reprojection_space!=head.space_generation)
                        for (auto& entry:reprojection_tracks) entry.second.predictor.reset();
                    reprojection_space=head.space_generation;
                    scene->reprojection_space=reprojection_space;
                    scene->reprojection_max_seconds=predict_max_seconds;
                    for (const auto& hand:result.hands) {
                        HandSkeleton skeleton; skeleton.right=hand.is_right; skeleton.joint_count=21;
                        for (int j=0;j<21;++j)
                            skeleton.joints[j]=place_joint(hand.joints[j],scene->local_space ? &head : nullptr);
                        if (predict_reproj) {
                            auto& track=reprojection_tracks[hand.id];
                            track.last_seen=captured;
                            // The pipeline can return a held track after rejecting a measurement.
                            // Its age advances only when it accepts fresh joints.
                            if (reproject && track.age!=hand.age) {
                                AdaptiveRigidPredictor::Joints raw;
                                for (size_t j=0;j<raw.size();++j) {
                                    const auto p=world_from_head*hand.raw[j];
                                    raw[j]={p[0],p[1],p[2]};
                                }
                                auto next=track.predictor ? std::make_shared<AdaptiveRigidPredictor>(*track.predictor)
                                                          : std::make_shared<AdaptiveRigidPredictor>();
                                if (next->update(head.xr_time,raw)) track.predictor=std::move(next);
                            }
                            track.age=hand.age;
                            skeleton.reprojection=track.predictor;
                        }
                        scene->hands.push_back(skeleton);
                    }
                    for (auto it=reprojection_tracks.begin();it!=reprojection_tracks.end();) {
                        if (captured-it->second.last_seen>AdaptiveRigidPredictor::kResetGapNs)
                            it=reprojection_tracks.erase(it);
                        else ++it;
                    }
                    static uint64_t step_count = 0;
                    const uint64_t now_mono = clock_ns(CLOCK_MONOTONIC);
                    if (++step_count % 30 == 1) {
                        // Unchanged since 2026-11-13 for comparison with older logs: V4L2 timestamp to publish.
                        const double latency_ms = stamp > 0 ? double(int64_t(now_mono) - stamp) * 1e-6 : 0.0;
                        int combined=0;
                        for (const auto& hand:result.hands) combined+=hand.combined;
                        std::cout << "[viewer] step " << step_count << ": hands=" << result.hands.size()
                                  << " combined=" << combined
                                  << " local_space=" << scene->local_space << " latency=" << latency_ms << "ms\n" << std::flush;
                    }
                    {
                        std::lock_guard<std::mutex> lock(shared.mutex);
                        Result& r=shared.result;
                        r.scene=scene; ++r.seq;
                        r.exposure_ns=captured>0 ? uint64_t(captured) : 0;
                        r.arrived_ns=pair->arrived_ns; r.start_ns=start_ns; r.publish_ns=now_mono;
                        r.pose_ms=double(posed_ns-start_ns)*1e-6; r.pipeline_ms=double(stepped_ns-posed_ns)*1e-6;
                        const double took=double(now_mono-start_ns);
                        shared.step_ns_ema=shared.step_ns_ema>0 ? 0.9*shared.step_ns_ema+0.1*took : took;
                        shared.busy=false;
                        if (!shared.spare) shared.spare=std::move(pair);
                    }
                    shared.published.notify_all();
                    if (defer) { { std::lock_guard<std::mutex> order(order_mutex); steps_done=step_index; } order_cv.notify_all(); }
                }
            } catch (const std::exception& e) { std::cerr << "NIR inference: " << e.what() << '\n'; shared.failed=true; stop=true; }
        });
        const uint64_t started=clock_ns(CLOCK_MONOTONIC);
        const HandScene empty;
        const uint64_t latch_wait_ns=uint64_t(latch_wait_ms*1e6);
        // Each result's path to the display, collected when a display frame first carries it.
        struct Window {
            std::vector<double> arrive, queue, step, pose, pipeline, latch, display, total;
            uint64_t results=0, late=0, held=0, held_missed=0, unshown=0, first_ns=0;
            uint64_t pairs=0, replaced=0, gaps=0;  // Shared counters at the window start
        } window;
        uint64_t shown_seq=0, last_display=0, last_period=0, latched_at=0;
        std::shared_ptr<const HandScene> latched;
        Result latched_info;
        // Runs inside render() after xrWaitFrame and the swapchain waits, so the frame takes the newest result.
        auto take=[&] {  // under shared.mutex
            latched_at=clock_ns(CLOCK_MONOTONIC);
            latched.reset();
            if (shared.result.scene && latched_at-shared.result.publish_ns<500000000ull) { latched=shared.result.scene; latched_info=shared.result; }
        };
        const HandViewerXr::SceneSource source=[&](const XrFrameTiming&) -> const HandScene& {
            if (early_latch) return latched ? *latched : empty;
            std::unique_lock<std::mutex> lock(shared.mutex);
            // Inference-locked latch: when the running step is due within latch_wait, hold this frame for it, so the
            // result goes out on this display frame instead of one period later.
            if (latch_wait_ns && shared.busy && shared.step_ns_ema>0) {
                const double elapsed=double(clock_ns(CLOCK_MONOTONIC)-shared.step_start_ns), wait=double(latch_wait_ns);
                if (elapsed+wait>=shared.step_ns_ema && elapsed<=shared.step_ns_ema+wait) {
                    const uint64_t seq=shared.result.seq;
                    if (shared.published.wait_for(lock,std::chrono::nanoseconds(latch_wait_ns),[&] { return shared.result.seq!=seq || stop.load(); }))
                        ++window.held;
                    else ++window.held_missed;
                }
            }
            take();
            return latched ? *latched : empty;
        };
        auto report=[&](uint64_t now) {
            uint64_t pairs, replaced, gaps;
            { std::lock_guard<std::mutex> lock(shared.mutex); pairs=shared.pairs; replaced=shared.replaced; gaps=shared.camera_gaps; }
            auto pq=[](const std::vector<double>& v) {
                char text[32]; std::snprintf(text,sizeof text,"%.1f/%.1f",percentile(v,.5),percentile(v,.9)); return std::string(text);
            };
            const double span=double(now-window.first_ns)*1e-9;
            double hz=viewer.refreshRate();
            if (!(hz>0) && last_period) hz=1e9/double(last_period);
            char head[160];
            std::snprintf(head,sizeof head,"[timing] %llu results %.1f Hz, pairs %llu (camera gaps %llu, not inferred %llu) | display %.0f Hz, %llu late",
                          (unsigned long long)window.results, span>0 ? double(window.results)/span : 0.0,
                          (unsigned long long)(pairs-window.pairs), (unsigned long long)(gaps-window.gaps),
                          (unsigned long long)(replaced-window.replaced), hz, (unsigned long long)window.late);
            std::cout << head << " | ms p50/p90: stamp->arrive " << pq(window.arrive) << ", queue " << pq(window.queue)
                      << ", step " << pq(window.step) << " (pose " << pq(window.pose) << ", pipeline " << pq(window.pipeline)
                      << "), publish->latch " << pq(window.latch)
                      << " (held " << window.held << ", gave up " << window.held_missed << ", unshown " << window.unshown << ")"
                      << ", latch->display " << pq(window.display) << ", exposure->display " << pq(window.total) << '\n' << std::flush;
            window=Window{}; window.first_ns=now; window.pairs=pairs; window.replaced=replaced; window.gaps=gaps;
        };
        window.first_ns=started;
        const auto ms=[](uint64_t from, uint64_t to) { return double(int64_t(to-from))*1e-6; };
        try {
        while (!stop && !interrupted && !shared.eof && viewer.pollEvents()) {
            if (seconds && clock_ns(CLOCK_MONOTONIC)-started>=uint64_t(seconds)*1000000000ull) break;
            if (early_latch) { std::lock_guard<std::mutex> lock(shared.mutex); take(); }
            const XrFrameTiming frame=viewer.render(source);
            if (frame.display_ns && frame.period_ns) {
                last_period=frame.period_ns;
                // Consecutive predicted display times more than a period apart: frames the runtime dropped.
                if (last_display && frame.display_ns>last_display+frame.period_ns*3/2)
                    window.late+=(frame.display_ns-last_display+frame.period_ns/2)/frame.period_ns-1;
                last_display=frame.display_ns;
            }
            if (!frame.latch_ns || !latched || latched_info.seq==shown_seq) continue;
            // First display frame of a new result.
            if (shown_seq && latched_info.seq>shown_seq+1) window.unshown+=latched_info.seq-shown_seq-1;
            shown_seq=latched_info.seq;
            ++window.results;
            if (latched_info.exposure_ns) window.arrive.push_back(ms(latched_info.exposure_ns,latched_info.arrived_ns)-exposure_offset_ms);
            window.queue.push_back(ms(latched_info.arrived_ns,latched_info.start_ns));
            window.step.push_back(ms(latched_info.start_ns,latched_info.publish_ns));
            window.pose.push_back(latched_info.pose_ms); window.pipeline.push_back(latched_info.pipeline_ms);
            window.latch.push_back(ms(latched_info.publish_ns,latched_at));
            if (frame.display_ns) {
                window.display.push_back(ms(latched_at,frame.display_ns));
                if (latched_info.exposure_ns) window.total.push_back(ms(latched_info.exposure_ns,frame.display_ns));
            }
            if (timing_every && window.results>=uint64_t(timing_every)) report(clock_ns(CLOCK_MONOTONIC));
        }
        } catch (...) { stop=true; shared.pair_ready.notify_all(); reader.join(); worker.join(); throw; }
        stop=true;
        shared.pair_ready.notify_all();
        reader.join(); worker.join();
        return shared.failed ? 1 : 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
