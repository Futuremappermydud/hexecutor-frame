// Parity check and latency benchmark of the native V12 heads (nirhands/v12_heads.hpp).
//
//   v12_heads_bench WEIGHTS CASES_DIR [--threads T] [--gemm f32|f16] [--hands N] [--iters I] [--warmup W]
//                   [--cpus 2,3] [--no-check] [--no-bench]
//
// CASES_DIR comes from samples/hand-tracking/tools/v12_heads_parity.py (heads.onnx inputs + ONNX Runtime
// outputs). The check runs every case in batches of N hands (default 2) and reports, per output, the max
// absolute difference, plus the model-frame joint error in mm of (keypoints, disparity) decoded as
// export_v9_split.model_frame_mm does. The benchmark times run() on the first N hands.
#include "nirhands/v12_heads.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace {

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    const auto bytes = size_t(f.tellg());
    std::vector<float> v(bytes / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(bytes));
    return v;
}

// sk.decode_model_frame (float32, as export_v9_split.model_frame_mm)
void decode(const float* g, int size, float u, float v, float disp, float* p) {
    const float half = float(size) / 2.f;
    float pu = u * half + half;
    const float pv = v * half + half;
    if (g[5] > 0.5f) pu = float(size - 1) - pu;
    const float dc = disp * (float(size) / 8.f);
    const float inv_z = std::min(std::max(dc / (g[0] * g[3]) + 1.f / g[4], 1.f / 5.f), 1.f / 0.1f);
    const float z = 1.f / inv_z;
    float x = (pu + g[1]) * z / g[0];
    const float y = (pv + g[2]) * z / g[0];
    if (g[5] > 0.5f) x = -x;
    p[0] = x, p[1] = y, p[2] = z;
}

double pct(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    const double pos = q * double(v.size() - 1);
    const size_t i = size_t(pos);
    const double f = pos - double(i);
    return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

void pin_to(const std::vector<int>& cpus) {
#if defined(__linux__)
    if (cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus) CPU_SET(c, &set);
    sched_setaffinity(0, sizeof set, &set);
#else
    (void)cpus;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s WEIGHTS CASES_DIR [--threads T] [--gemm f32|f16] [--hands N] [--iters I] "
                             "[--warmup W] [--cpus a,b] [--no-check] [--no-bench]\n", argv[0]);
        return 2;
    }
    const std::string weights = argv[1], dir = argv[2];
    int threads = 1, hands = 2, iters = 500, warmup = 50;
    bool check = true, bench = true;
    nirhands::V12Heads::Gemm gemm = nirhands::V12Heads::Gemm::F32;
    std::vector<int> cpus;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--threads") threads = std::stoi(next());
        else if (a == "--hands") hands = std::stoi(next());
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--gemm") gemm = next() == "f16" ? nirhands::V12Heads::Gemm::F16 : nirhands::V12Heads::Gemm::F32;
        else if (a == "--cpus") {
            std::stringstream ss(next());
            std::string t;
            while (std::getline(ss, t, ',')) cpus.push_back(std::stoi(t));
        } else if (a == "--no-check") check = false;
        else if (a == "--no-bench") bench = false;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    pin_to(cpus);  // before the pool starts: workers inherit the mask

    nirhands::V12Heads heads(weights, threads, gemm);
    const auto& c = heads.config();
    const auto hm = read_f32(dir + "/hm_disp.f32"), sf = read_f32(dir + "/s_feat.f32"), po = read_f32(dir + "/pose8.f32");
    const auto fp = read_f32(dir + "/f16_pool.f32"), sat = read_f32(dir + "/sat4.f32"), geo = read_f32(dir + "/geometry.f32");
    const auto sv = read_f32(dir + "/second_valid.f32");
    const int n = int(sv.size());
    const size_t hw = size_t(c.hm_h) * c.hm_w, phw = size_t(c.pose_h) * c.pose_w;
    if (hm.size() != size_t(n) * 2 * 42 * hw || po.size() != size_t(n) * 2 * 32 * phw || fp.size() != size_t(n) * 2 * c.c4) {
        std::fprintf(stderr, "input sizes do not match the weights' configuration (%dx%d)\n", c.rows, c.size);
        return 2;
    }
    std::printf("config %dx%d window %d nms %d rerank %d bone %d norm_refine %d vis %d seed %d peakvec %d ik_sel %d "
                "kin %d bounded %d chain %d | threads %d gemm %s\n",
                c.rows, c.size, c.window, c.nms_radius, c.cand_rerank, c.bone_gate, c.norm_refine, c.vis_decode,
                c.ikhm_seed, c.refine_peakvec, c.ik_selected, c.kin_fuse, c.bounded_angles, c.chain_decode, threads,
                gemm == nirhands::V12Heads::Gemm::F16 ? "f16" : "f32");

    auto inputs_at = [&](int start) {
        nirhands::V12HeadsInputs in;
        in.hm_disp = hm.data() + size_t(start) * 2 * 42 * hw;
        in.s_feat = sf.data() + size_t(start) * 2 * c.s_ch * hw;
        in.pose8 = po.data() + size_t(start) * 2 * 32 * phw;
        in.f16_pool = fp.data() + size_t(start) * 2 * c.c4;
        in.sat4 = sat.data() + size_t(start) * 2 * hw;
        in.geometry = geo.data() + size_t(start) * 8;
        in.second_valid = sv.data() + start;
        return in;
    };

    int rc = 0;
    if (check) {
        std::vector<float> kp(size_t(n) * 42), disp(size_t(n) * 21), vis(size_t(n) * 21), kph(size_t(n) * 42),
            dh(size_t(n) * 21), ex(n), side(n);
        for (int s = 0; s < n; s += hands) {
            const int cnt = std::min(hands, n - s);
            nirhands::V12HeadsOutputs o;
            o.keypoints = kp.data() + size_t(s) * 42, o.disparity = disp.data() + size_t(s) * 21;
            o.visibility_logit = vis.data() + size_t(s) * 21, o.keypoints_hm = kph.data() + size_t(s) * 42;
            o.disparity_hm = dh.data() + size_t(s) * 21, o.hand_existence_logit = ex.data() + s;
            o.correct_side_logit = side.data() + s;
            heads.run(cnt, inputs_at(s), o);
        }
        struct Cmp { const char* name; const std::vector<float>* got; };
        const Cmp cmps[] = {{"keypoints", &kp}, {"disparity", &disp}, {"visibility_logit", &vis},
                            {"keypoints_hm", &kph}, {"disparity_hm", &dh}, {"hand_existence_logit", &ex},
                            {"correct_side_logit", &side}};
        for (const Cmp& cm : cmps) {
            const auto ref = read_f32(dir + "/ref_" + cm.name + ".f32");
            double mx = 0;
            for (size_t i = 0; i < ref.size(); ++i) mx = std::max(mx, double(std::fabs(ref[i] - (*cm.got)[i])));
            std::printf("  %-22s max|diff| %.3g\n", cm.name, mx);
        }
        const auto rk = read_f32(dir + "/ref_keypoints.f32"), rd = read_f32(dir + "/ref_disparity.f32");
        const auto rkh = read_f32(dir + "/ref_keypoints_hm.f32"), rdh = read_f32(dir + "/ref_disparity_hm.f32");
        auto joint_mm = [&](const std::vector<float>& rkp, const std::vector<float>& rdp, const std::vector<float>& gk,
                            const std::vector<float>& gd, const char* label) {
            std::vector<double> err;
            int over = 0, hands_over = 0, worst_h = 0, worst_j = 0;
            double worst = -1, worst_z = 0;
            for (int h = 0; h < n; ++h) {
                bool bad = false;
                for (int j = 0; j < 21; ++j) {
                    const size_t q = size_t(h) * 21 + j;
                    float a[3], b[3];
                    decode(geo.data() + size_t(h) * 8, c.size, rkp[2 * q], rkp[2 * q + 1], rdp[q], a);
                    decode(geo.data() + size_t(h) * 8, c.size, gk[2 * q], gk[2 * q + 1], gd[q], b);
                    const double e = 1000.0 * std::sqrt(double(a[0] - b[0]) * (a[0] - b[0]) + double(a[1] - b[1]) * (a[1] - b[1]) +
                                                         double(a[2] - b[2]) * (a[2] - b[2]));
                    err.push_back(e);
                    if (e >= 0.01) ++over, bad = true;
                    if (e > worst) worst = e, worst_h = h, worst_j = j, worst_z = a[2];
                }
                hands_over += bad;
            }
            double mean = 0;
            for (double e : err) mean += e;
            mean /= double(err.size());
            const double mx = *std::max_element(err.begin(), err.end());
            std::printf("  %-14s joint mm vs heads.onnx: mean %.6f p99 %.6f max %.6f (hand %d joint %d, z %.3f m) | "
                        "joints >= 0.01 mm: %d/%zu (hands %d/%d)\n", label, mean, pct(err, 0.99), mx, worst_h, worst_j,
                        worst_z, over, err.size(), hands_over, n);
            return mx;
        };
        const double worst = joint_mm(rk, rd, kp, disp, "keypoints");
        joint_mm(rkh, rdh, kph, dh, "keypoints_hm");
        std::printf("PARITY %s n=%d max_joint_mm=%.6f\n", worst < 0.01 ? "PASS" : "FAIL", n, worst);
        if (worst >= 0.01) rc = 1;
    }
    if (bench) {
        const int cnt = std::min(hands, n);
        std::vector<float> kp(size_t(cnt) * 42), disp(size_t(cnt) * 21), vis(size_t(cnt) * 21), kph(size_t(cnt) * 42),
            dh(size_t(cnt) * 21), ex(cnt), side(cnt);
        nirhands::V12HeadsOutputs o;
        o.keypoints = kp.data(), o.disparity = disp.data(), o.visibility_logit = vis.data();
        o.keypoints_hm = kph.data(), o.disparity_hm = dh.data(), o.hand_existence_logit = ex.data();
        o.correct_side_logit = side.data();
        const auto in = inputs_at(0);
        for (int i = 0; i < warmup; ++i) heads.run(cnt, in, o);
        std::vector<double> ms;
        ms.reserve(size_t(iters));
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            heads.run(cnt, in, o);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        double mean = 0;
        for (double v : ms) mean += v;
        mean /= double(ms.size());
        std::printf("BENCH hands=%d threads=%d gemm=%s: p50 %.3f ms p90 %.3f ms mean %.3f ms min %.3f ms (%d iters)\n",
                    cnt, threads, gemm == nirhands::V12Heads::Gemm::F16 ? "f16" : "f32", pct(ms, 0.5), pct(ms, 0.9),
                    mean, *std::min_element(ms.begin(), ms.end()), iters);
    }
    return rc;
}
