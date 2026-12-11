// Offline replay of the tag-free RGB/IR rig calibration on a room-dataset session.
//
//   replay_rig_calibration SESSION XRSERVICE.json DEVICE_CONFIG.json OUT_DIR
//       [--start-s 0] [--seconds 40] [--keyframes 40] [--ir-offset-ms 12] [--rgb-offset-ms 8]
//       [--max-dot-score 0]
//
// SESSION needs head_pose.csv, ir/pairs.jsonl with ir/ir-{left,right}.ffv1.mkv (decoded with ffmpeg)
// or ir/pair-N-{left,right}.u8, rgb/frame-N.json + rgb/frame-N-rect-{left,right}.u8, and
// rgb/calibration-history-at-init.json. Writes observations.csv, result.json and calibration.json.

#include "depth_pipeline.hpp"
#include "rig_calibration.hpp"
#include "yaw_scan.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace FrameSpatial;

namespace {

double number(const std::string& line, const std::string& key, bool* found = nullptr) {
    const auto at = line.find("\"" + key + "\"");
    if (at == std::string::npos) {
        if (found) *found = false;
        return 0;
    }
    const auto colon = line.find(':', at);
    if (found) *found = true;
    return std::strtod(line.c_str() + colon + 1, nullptr);
}

std::string text(const fs::path& p) {
    std::ifstream in(p);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

struct PoseRow {
    std::int64_t ns;
    RigCal::RigidPose pose;
};

std::vector<PoseRow> loadPoses(const fs::path& csv) {
    std::ifstream in(csv);
    std::string line;
    std::getline(in, line);
    std::vector<PoseRow> rows;
    while (std::getline(in, line)) {
        std::vector<double> v;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) v.push_back(std::strtod(cell.c_str(), nullptr));
        if (v.size() < 16 || v[2] != 1) continue;
        PoseRow r;
        r.ns = std::int64_t(v[0]);
        r.pose.R = {v[4], v[5], v[6], v[8], v[9], v[10], v[12], v[13], v[14]};
        r.pose.t = {v[7], v[11], v[15]};
        rows.push_back(r);
    }
    return rows;
}

RigCal::RigidPose interpolate(const std::vector<PoseRow>& rows, std::int64_t ns, bool& ok) {
    ok = false;
    auto it = std::lower_bound(rows.begin(), rows.end(), ns, [](const PoseRow& r, std::int64_t t) { return r.ns < t; });
    if (it == rows.begin() || it == rows.end()) return {};
    const auto& b = *it;
    const auto& a = *(it - 1);
    if (b.ns - a.ns > 20'000'000) return {};
    const double f = double(ns - a.ns) / double(b.ns - a.ns);
    auto qa = RigCal::matrixToQuaternion(a.pose.R), qb = RigCal::matrixToQuaternion(b.pose.R);
    double d = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    if (d < 0)
        for (double& x : qb) x = -x;
    std::array<double, 4> q;
    for (int k = 0; k < 4; ++k) q[k] = qa[k] * (1 - f) + qb[k] * f;  // nlerp over ~1 ms
    RigCal::RigidPose out;
    out.R = RigCal::quaternionToMatrix(q);
    for (int k = 0; k < 3; ++k) out.t[k] = a.pose.t[k] * (1 - f) + b.pose.t[k] * f;
    ok = true;
    return out;
}

double angularSpeed(const std::vector<PoseRow>& rows, std::int64_t ns) {
    bool a = false, b = false;
    const auto p0 = interpolate(rows, ns - 20'000'000, a), p1 = interpolate(rows, ns + 20'000'000, b);
    if (!a || !b) return 1e9;
    double trace = 0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) trace += p0.R[r * 3 + c] * p1.R[r * 3 + c];
    return std::acos(std::clamp((trace - 1) / 2, -1.0, 1.0)) * 180.0 / M_PI / 0.04;
}

// Frames of one FFV1 stream in file order.
std::vector<std::vector<std::uint8_t>> decode(const fs::path& video, const std::vector<int>& wanted, int total) {
    const size_t bytes = size_t(MotionYaw::kRawWidth) * MotionYaw::kRawHeight;
    const std::string cmd = "ffmpeg -v error -i '" + video.string() + "' -f rawvideo -pix_fmt gray -";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) throw std::runtime_error("cannot run ffmpeg");
    std::vector<bool> keep(size_t(total), false);
    for (int w : wanted) keep[size_t(w)] = true;
    std::vector<std::vector<std::uint8_t>> out(static_cast<size_t>(total));
    std::vector<std::uint8_t> buffer(bytes);
    for (int i = 0; i < total; ++i) {
        if (std::fread(buffer.data(), 1, bytes, pipe) != bytes) break;
        if (keep[size_t(i)]) out[size_t(i)] = buffer;
    }
    pclose(pipe);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 5) throw std::invalid_argument("usage: replay_rig_calibration SESSION XRSERVICE DEVICE OUT [options]");
        const fs::path session = argv[1], out = argv[4];
        double startS = 0, seconds = 40, irOffsetMs = 12, rgbOffsetMs = 8, maxDot = 0;
        int keyframes = 40;
        for (int i = 5; i + 1 < argc; i += 2) {
            const std::string a = argv[i];
            const double v = std::atof(argv[i + 1]);
            if (a == "--start-s") startS = v;
            else if (a == "--seconds") seconds = v;
            else if (a == "--keyframes") keyframes = int(v);
            else if (a == "--ir-offset-ms") irOffsetMs = v;
            else if (a == "--rgb-offset-ms") rgbOffsetMs = v;
            else if (a == "--max-dot-score") maxDot = v;
            else throw std::invalid_argument("unknown option " + a);
        }
        fs::create_directories(out);
        const auto poses = loadPoses(session / "head_pose.csv");
        if (poses.empty()) throw std::runtime_error("no poses");

        // RGB geometry exactly as the live DepthPipeline builds it from the session's history.
        setenv("FRAME_STEREO_CALIBRATION", (session / "rgb/calibration-history-at-init.json").c_str(), 1);
        DepthPipeline depth;
        depth.initialize();
        RigCal::RgbRectGeometry geometry;
        geometry.baseline = depth.rectifiedBaseline();
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) geometry.headFromLeft.R[r * 3 + c] = depth.headFromRectified()[r][c];
            geometry.headFromLeft.t[r] = depth.leftOriginInHead()[r];
        }
        RigCal::Mat3d headFromFront{};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) headFromFront[r * 3 + c] = depth.headFromFront()[r][c];
        {
            // Sanity check against the extrinsic the session recorded.
            const std::string e = text(session / "rgb/rectified-camera-in-head.json");
            std::cout << "recorded rectified-camera-in-head: " << e << "\nrebuilt rotation:";
            for (double v : geometry.headFromLeft.R) std::cout << ' ' << v;
            std::cout << "\nrebuilt origin: " << geometry.headFromLeft.t[0] << ' ' << geometry.headFromLeft.t[1] << ' '
                      << geometry.headFromLeft.t[2] << "  baseline " << geometry.baseline << '\n';
        }

        // IR pairs in the window.
        auto calibration = loadYawScanCalibration(argv[2], argv[3]);
        auto& problem = calibration.problem;
        problem.keyframes = keyframes;
        struct Pair { int index; std::int64_t when; double dot; };
        std::vector<Pair> pairs;
        {
            std::ifstream in(session / "ir/pairs.jsonl");
            std::string line;
            int fileIndex = 0;
            while (std::getline(in, line)) {
                const std::int64_t mono = std::int64_t(number(line, "left_monotonic_ns"));
                pairs.push_back({fileIndex++, mono - std::int64_t(irOffsetMs * 1e6), number(line, "dot_score")});
            }
        }
        const std::int64_t t0 = pairs.front().when + std::int64_t(startS * 1e9);
        const std::int64_t t1 = t0 + std::int64_t(seconds * 1e9);
        std::vector<int> chosen;
        std::vector<std::int64_t> chosenWhen;
        for (const auto& p : pairs) {
            if (p.when < t0 || p.when > t1) continue;
            if (maxDot > 0 && p.dot > maxDot) continue;
            bool ok = false;
            const auto head = interpolate(poses, p.when, ok);
            if (!ok) continue;
            MotionYaw::Reference ref;
            ref.when = p.when;
            const RigCal::Mat3d hfr = calibration.headFromRectified;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    double s = 0;
                    for (int k = 0; k < 3; ++k) s += head.R[r * 3 + k] * hfr[k * 3 + c];
                    ref.R[r * 3 + c] = s;
                }
            for (int r = 0; r < 3; ++r) {
                double s = head.t[r];
                for (int k = 0; k < 3; ++k) s += head.R[r * 3 + k] * calibration.leftOriginInHead[k];
                ref.t[r] = s;
            }
            problem.references.push_back(ref);
            chosen.push_back(p.index);
            chosenWhen.push_back(p.when);
        }
        std::cout << "IR pairs in window: " << chosen.size() << '\n';
        if (chosen.size() < 20) throw std::runtime_error("too few IR pairs in the window");
        std::vector<std::vector<std::uint8_t>> rawL, rawR;
        if (fs::exists(session / "ir/ir-left.ffv1.mkv")) {
            rawL = decode(session / "ir/ir-left.ffv1.mkv", chosen, int(pairs.size()));
            rawR = decode(session / "ir/ir-right.ffv1.mkv", chosen, int(pairs.size()));
        } else {
            rawL.resize(pairs.size());
            rawR.resize(pairs.size());
            for (int c : chosen) {
                const auto l = text(session / ("ir/pair-" + std::to_string(c + 1) + "-left.u8"));
                const auto r = text(session / ("ir/pair-" + std::to_string(c + 1) + "-right.u8"));
                rawL[size_t(c)].assign(l.begin(), l.end());
                rawR[size_t(c)].assign(r.begin(), r.end());
            }
        }
        const MotionYaw::RawLoader loader = [&](std::size_t index, bool right) {
            const auto& v = (right ? rawR : rawL)[size_t(chosen[index])];
            if (v.empty()) throw std::runtime_error("missing IR frame");
            return v;
        };

        const auto began = std::chrono::steady_clock::now();
        const auto run = MotionYaw::runMotionYaw(problem, loader);
        const double runS = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        double midpoint = 0;
        if (!run.samples.empty()) midpoint = run.samples[run.samples.size() / 2].tS;
        const auto irFit = fitYawScan(run.samples, problem.kHi, midpoint);
        std::cout << "motion stereo: " << run.samples.size() << " samples, " << run.summary.keyframes
                  << " keyframes in " << runS << " s; IR yaw " << irFit.yawDegrees << " deg (state "
                  << int(irFit.state) << ")\n";

        // Remapped left IR images for the keyframes that produced samples.
        const IrKBSplineProjector lens(problem.leftIntr);
        const auto map = MotionYaw::detail::buildLensMap(lens, problem.leftIntr, problem.rect0RL, problem.kHi);
        std::vector<RigCal::IrKeyframe> irKeys;
        {
            std::vector<int> used;
            for (const auto& s : run.samples) used.push_back(s.i);
            std::sort(used.begin(), used.end());
            used.erase(std::unique(used.begin(), used.end()), used.end());
            for (int i : used) {
                RigCal::IrKeyframe k;
                k.index = i;
                k.exposureNs = chosenWhen[size_t(i)];
                k.reference = problem.references[size_t(i)];
                k.image = MotionYaw::detail::remapRaw(loader(size_t(i), false), map).image;
                irKeys.push_back(std::move(k));
            }
        }

        // RGB frames near the keyframes.
        std::vector<std::vector<std::uint8_t>> rgbStore;
        std::vector<RigCal::RgbFrame> frames;
        std::vector<int> frameNumbers;
        {
            std::vector<std::pair<std::int64_t, int>> meta;
            for (const auto& entry : fs::directory_iterator(session / "rgb")) {
                const std::string name = entry.path().filename().string();
                if (name.rfind("frame-", 0) != 0 || entry.path().extension() != ".json") continue;
                const std::string j = text(entry.path());
                const int n = std::atoi(name.c_str() + 6);
                meta.push_back({std::int64_t(number(j, "left_end_of_readout_ns")) - std::int64_t(rgbOffsetMs * 1e6), n});
            }
            std::sort(meta.begin(), meta.end());
            rgbStore.reserve(meta.size() * 2);
            for (const auto& [when, n] : meta) {
                bool near = false;
                for (const auto& k : irKeys) near |= std::llabs(when - k.exposureNs) < 60'000'000;
                if (!near) continue;
                bool ok = false;
                const auto head = interpolate(poses, when, ok);
                if (!ok) continue;
                const std::string base = "rgb/frame-" + std::to_string(n) + "-rect-";
                const std::string l = text(session / (base + "left.u8")), r = text(session / (base + "right.u8"));
                if (l.size() != 616u * 616u || r.size() != 616u * 616u) continue;
                rgbStore.emplace_back(l.begin(), l.end());
                rgbStore.emplace_back(r.begin(), r.end());
                RigCal::RgbFrame f;
                f.exposureNs = when;
                f.worldFromHead = head;
                f.angularSpeedDegPerS = angularSpeed(poses, when);
                frames.push_back(f);
                frameNumbers.push_back(n);
            }
            for (size_t i = 0; i < frames.size(); ++i) {
                frames[i].left = rgbStore[2 * i].data();
                frames[i].right = rgbStore[2 * i + 1].data();
            }
        }
        std::cout << "RGB frames near keyframes: " << frames.size() << '\n';

        const auto result = RigCal::calibrate(run.samples, irKeys, frames, geometry, problem.kHi);
        {
            std::ofstream csv(out / "observations.csv");
            csv << "keyframe,frame,rgb_frame,t_s,distance,world_x,world_y,world_z,left_u,left_v,right_u,right_v,cross_score,stereo_score\n";
            for (const auto& o : result.observations)
                csv << o.keyframe << ',' << o.frame << ',' << frameNumbers[size_t(o.frame)] << ',' << o.tS << ','
                    << o.distance << ',' << o.world[0] << ',' << o.world[1] << ',' << o.world[2] << ',' << o.left[0] << ','
                    << o.left[1] << ',' << (o.hasRight ? o.right[0] : NAN) << ',' << (o.hasRight ? o.right[1] : NAN)
                    << ',' << o.crossScore << ',' << o.stereoScore << '\n';
        }
        auto vec = [](const std::optional<RigCal::Vec3d>& v) {
            std::ostringstream s;
            if (!v) return std::string("null");
            s << std::setprecision(6) << '[' << (*v)[0] << ", " << (*v)[1] << ", " << (*v)[2] << ']';
            return s.str();
        };
        std::ostringstream summary;
        summary << std::setprecision(6) << "{\"state\": " << int(result.state) << ", \"message\": \"" << result.message
                << "\", \"ir_samples\": " << run.samples.size() << ", \"ir_yaw_deg\": " << irFit.yawDegrees
                << ", \"candidates\": " << result.candidates << ", \"cross_matches\": " << result.crossMatches
                << ", \"stereo_matches\": " << result.stereoMatches;
        for (bool right : {false, true}) {
            const auto& f = right ? result.right : result.left;
            summary << ", \"" << (right ? "right" : "left") << "\": ";
            if (!f) summary << "null";
            else
                summary << "{\"omega_deg\": " << vec(f->omegaDeg) << ", \"residual_px\": " << f->residualPx
                        << ", \"used\": " << f->used << ", \"first_half_deg\": " << vec(f->firstHalfDeg)
                        << ", \"second_half_deg\": " << vec(f->secondHalfDeg) << '}';
        }
        summary << ", \"stereo_deg\": " << vec(result.stereoDeg) << "}";
        std::ofstream(out / "result.json") << summary.str() << '\n';
        std::cout << summary.str() << '\n';

        RigCal::Extrinsics nominal;
        const auto& q = depth.stereoQuaternion();
        const auto& t = depth.stereoTranslation();
        nominal.rightFromLeft = {t[0], t[1], t[2], q[0], q[1], q[2], q[3]};
        const auto& fq = depth.frontFromRightQuaternion();
        const auto& ft = depth.frontFromRightTranslation();
        nominal.frontFromRight = {ft[0], ft[1], ft[2], fq[0], fq[1], fq[2], fq[3]};
        const auto corrected = RigCal::correctedExtrinsics(nominal, headFromFront, result);
        std::ofstream(out / "calibration.json") << RigCal::extrinsicsJson(corrected, summary.str());
        return result.state == RigCal::Result::State::Ready ? 0 : 3;
    } catch (const std::exception& e) {
        std::cerr << "replay_rig_calibration: " << e.what() << '\n';
        return 1;
    }
}
