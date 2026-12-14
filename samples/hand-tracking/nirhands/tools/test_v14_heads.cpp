// Parity test + benchmark for nirhands::V14Heads against heads.onnx outputs recorded from the live pipeline.
//
//   test_v14_heads WEIGHTS.v14w HEADS_IO.bin [--threads T] [--iters K] [--ort heads.onnx] [--ort-only]
//
// HEADS_IO.bin: records until EOF, each int32 hdr[14] = {N, HC=42, HH, HW, SC, PC, PH, PW, FC, J, have_exist,
// have_side, 0, 0} then float32 hm_disp, s_feat, pose8, f16_pool, sat4, geometry, second_valid (inputs) and
// keypoints, disparity, visibility_logit, keypoints_hm, disparity_hm, [hand_existence_logit], [correct_side_logit]
// (the ORT outputs).
//
// Parity on every record (max / mean abs diff per output; keypoints also in crop pixels = normalized * size/2).
// Exit code 1 when a tolerance is missed: keypoints/keypoints_hm 1e-3 px, disparity outputs 1e-4, logits 1e-3.
// Timing: K warm calls on each N=2 record (or the largest N present), p50/p90 per call. Pin with taskset.
// Build with -DV14_WITH_ORT (+ ORT include/lib) for --ort: the same timing for ONNX Runtime with intra_op threads T.
#include "nirhands/v14_heads.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef V14_WITH_ORT
#include <onnxruntime_cxx_api.h>
#endif

namespace {

struct Record {
    int n = 0, hc = 0, hh = 0, hw = 0, sc = 0, pc = 0, ph = 0, pw = 0, fc = 0, j = 0;
    bool have_exist = false, have_side = false;
    std::vector<float> hm, sf, pose, f16, sat, geo, sv;
    std::vector<float> kp, disp, vis, kp_hm, disp_hm, exist, side;
};

bool read_floats(FILE* f, std::vector<float>& v, size_t n) {
    v.resize(n);
    return std::fread(v.data(), 4, n, f) == n;
}

std::vector<Record> read_records(const char* path) {
    std::vector<Record> out;
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path);
        std::exit(2);
    }
    for (;;) {
        int32_t h[14];
        if (std::fread(h, 4, 14, f) != 14) break;
        Record r;
        r.n = h[0], r.hc = h[1], r.hh = h[2], r.hw = h[3], r.sc = h[4], r.pc = h[5], r.ph = h[6], r.pw = h[7];
        r.fc = h[8], r.j = h[9], r.have_exist = h[10] != 0, r.have_side = h[11] != 0;
        const size_t n = size_t(r.n), hw4 = size_t(r.hh) * r.hw, hw8 = size_t(r.ph) * r.pw;
        bool ok = read_floats(f, r.hm, n * 2 * r.hc * hw4) && read_floats(f, r.sf, n * 2 * r.sc * hw4) &&
                  read_floats(f, r.pose, n * 2 * r.pc * hw8) && read_floats(f, r.f16, n * 2 * r.fc) &&
                  read_floats(f, r.sat, n * 2 * hw4) && read_floats(f, r.geo, n * 8) && read_floats(f, r.sv, n) &&
                  read_floats(f, r.kp, n * r.j * 2) && read_floats(f, r.disp, n * r.j) &&
                  read_floats(f, r.vis, n * r.j) && read_floats(f, r.kp_hm, n * r.j * 2) &&
                  read_floats(f, r.disp_hm, n * r.j);
        if (ok && r.have_exist) ok = read_floats(f, r.exist, n);
        if (ok && r.have_side) ok = read_floats(f, r.side, n);
        if (!ok) {
            std::fprintf(stderr, "warning: truncated record %zu ignored\n", out.size());
            break;
        }
        out.push_back(std::move(r));
    }
    std::fclose(f);
    return out;
}

struct Diff {
    const char* name;
    double scale;  // reported units per output unit
    double tol;    // in reported units
    double max = 0, sum = 0;
    size_t count = 0, worst_rec = 0;
    void add(const float* a, const float* b, size_t n, size_t rec) {
        for (size_t i = 0; i < n; ++i) {
            const double d = std::fabs(double(a[i]) - double(b[i])) * scale;
            if (!(d <= max)) max = d, worst_rec = rec;  // NaN counts as worst
            sum += std::isfinite(d) ? d : 1e30;
            ++count;
        }
    }
};

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, size_t(p * double(v.size() - 1) + 0.5));
    return v[i];
}

using Clock = std::chrono::steady_clock;

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s WEIGHTS.v14w HEADS_IO.bin [--threads T] [--iters K] [--ort heads.onnx] [--ort-only]\n",
                     argv[0]);
        return 2;
    }
    int threads = 1, iters = 20;
    std::string ort_path;
    bool ort_only = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--ort" && i + 1 < argc) ort_path = argv[++i];
        else if (a == "--ort-only") ort_only = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    const auto recs = read_records(argv[2]);
    if (recs.empty()) {
        std::fprintf(stderr, "no records in %s\n", argv[2]);
        return 2;
    }
    nirhands::V14Heads heads(argv[1], threads);
    int n_max = 0, n1 = 0, n2 = 0, mono = 0;
    for (const auto& r : recs) {
        n_max = std::max(n_max, r.n);
        n1 += r.n == 1, n2 += r.n == 2;
        for (float v : r.sv) mono += v < 0.5f;
        if (r.hh != heads.hm_h() || r.hw != heads.hm_w()) {
            std::fprintf(stderr, "record map %dx%d != weights %dx%d\n", r.hh, r.hw, heads.hm_h(), heads.hm_w());
            return 2;
        }
    }
    std::printf("%zu records (N=1: %d, N=2: %d, mono hands: %d), threads %d\n", recs.size(), n1, n2, mono, threads);

    // ------------------------------------------------------------------ parity
    const double px = 192.0 / 2.0;  // normalized keypoints -> crop pixels (size 192)
    Diff d_kp{"keypoints [px]", px, 1e-3}, d_disp{"disparity", 1, 1e-4}, d_vis{"visibility_logit", 1, 1e-3},
        d_kph{"keypoints_hm [px]", px, 1e-3}, d_dh{"disparity_hm", 1, 1e-4}, d_ex{"hand_existence_logit", 1, 1e-3},
        d_side{"correct_side_logit", 1, 1e-3};
    if (!ort_only) {
        for (size_t ri = 0; ri < recs.size(); ++ri) {
            const auto& r = recs[ri];
            const size_t n = size_t(r.n);
            std::vector<float> kp(n * 42), disp(n * 21), vis(n * 21), kph(n * 42), dh(n * 21), ex(n), side(n);
            nirhands::V14HeadsInputs in{r.hm.data(), r.sf.data(), r.pose.data(), r.f16.data(), r.sat.data(),
                                        r.geo.data(), r.sv.data()};
            nirhands::V14HeadsOutputs out{kp.data(), disp.data(), vis.data(), kph.data(), dh.data(), ex.data(),
                                          side.data()};
            heads.run(r.n, in, out);
            d_kp.add(kp.data(), r.kp.data(), kp.size(), ri);
            d_disp.add(disp.data(), r.disp.data(), disp.size(), ri);
            d_vis.add(vis.data(), r.vis.data(), vis.size(), ri);
            d_kph.add(kph.data(), r.kp_hm.data(), kph.size(), ri);
            d_dh.add(dh.data(), r.disp_hm.data(), dh.size(), ri);
            if (r.have_exist) d_ex.add(ex.data(), r.exist.data(), n, ri);
            if (r.have_side) d_side.add(side.data(), r.side.data(), n, ri);
        }
    }
    bool pass = true;
    if (!ort_only) {
        std::printf("\n%-24s %12s %12s %10s %6s  %s\n", "output", "max_abs", "mean_abs", "tol", "rec", "");
        for (const Diff* d : {&d_kp, &d_disp, &d_vis, &d_kph, &d_dh, &d_ex, &d_side}) {
            if (!d->count) continue;
            const bool ok = d->max <= d->tol;
            pass &= ok;
            std::printf("%-24s %12.3e %12.3e %10.1e %6zu  %s\n", d->name, d->max, d->sum / double(d->count), d->tol,
                        d->worst_rec, ok ? "ok" : "FAIL");
        }
        std::printf("parity: %s\n", pass ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------ timing
    std::vector<const Record*> bench;
    for (const auto& r : recs)
        if (r.n == n_max) bench.push_back(&r);
    if (iters > 0 && !ort_only) {
        const auto& r0 = *bench.front();
        const size_t n = size_t(r0.n);
        std::vector<float> kp(n * 42), disp(n * 21), vis(n * 21), kph(n * 42), dh(n * 21), ex(n), side(n);
        nirhands::V14HeadsOutputs out{kp.data(), disp.data(), vis.data(), kph.data(), dh.data(), ex.data(), side.data()};
        std::vector<double> ms;
        for (int warm = 0; warm < 20; ++warm) {
            nirhands::V14HeadsInputs in{r0.hm.data(), r0.sf.data(), r0.pose.data(), r0.f16.data(), r0.sat.data(),
                                        r0.geo.data(), r0.sv.data()};
            heads.run(r0.n, in, out);
        }
        for (const Record* r : bench)
            for (int it = 0; it < iters; ++it) {
                nirhands::V14HeadsInputs in{r->hm.data(), r->sf.data(), r->pose.data(), r->f16.data(), r->sat.data(),
                                            r->geo.data(), r->sv.data()};
                const auto t0 = Clock::now();
                heads.run(r->n, in, out);
                ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        std::printf("\nnative N=%d threads=%d: p50 %.3f ms  p90 %.3f ms  (%zu calls)\n", n_max, threads, pct(ms, 0.5),
                    pct(ms, 0.9), ms.size());
    }
#ifdef V14_WITH_ORT
    if (!ort_path.empty() && iters > 0) {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "v14bench");
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(threads);
        so.SetInterOpNumThreads(1);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::Session sess(env, ort_path.c_str(), so);
        Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const char* in_names[] = {"hm_disp", "s_feat", "pose8", "f16_pool", "sat4", "geometry", "second_valid"};
        const char* out_names[] = {"keypoints", "disparity", "visibility_logit", "keypoints_hm", "disparity_hm",
                                   "hand_existence_logit", "correct_side_logit"};
        auto run_ort = [&](const Record& r, std::vector<Ort::Value>* res) {
            const int64_t n = r.n;
            std::vector<int64_t> s_hm{n, 2, r.hc, r.hh, r.hw}, s_sf{n, 2, r.sc, r.hh, r.hw}, s_po{n, 2, r.pc, r.ph, r.pw},
                s_f16{n, 2, r.fc}, s_sat{n, 2, r.hh, r.hw}, s_geo{n, 8}, s_sv{n};
            auto mk = [&](const std::vector<float>& v, const std::vector<int64_t>& s) {
                return Ort::Value::CreateTensor<float>(mi, const_cast<float*>(v.data()), v.size(), s.data(), s.size());
            };
            std::vector<Ort::Value> ins;
            ins.push_back(mk(r.hm, s_hm));
            ins.push_back(mk(r.sf, s_sf));
            ins.push_back(mk(r.pose, s_po));
            ins.push_back(mk(r.f16, s_f16));
            ins.push_back(mk(r.sat, s_sat));
            ins.push_back(mk(r.geo, s_geo));
            ins.push_back(mk(r.sv, s_sv));
            auto o = sess.Run(Ort::RunOptions{nullptr}, in_names, ins.data(), ins.size(), out_names, 7);
            if (res) *res = std::move(o);
        };
        // ORT re-run vs the stored outputs (sanity: same graph, same inputs).
        double kp_dev = 0;
        for (const auto& r : recs) {
            std::vector<Ort::Value> o;
            run_ort(r, &o);
            const float* k = o[0].GetTensorData<float>();
            for (size_t i = 0; i < r.kp.size(); ++i) kp_dev = std::max(kp_dev, std::fabs(double(k[i]) - r.kp[i]) * px);
        }
        std::printf("ORT re-run vs stored keypoints: max %.3e px\n", kp_dev);
        for (int warm = 0; warm < 20; ++warm) run_ort(*bench.front(), nullptr);
        std::vector<double> ms;
        for (const Record* r : bench)
            for (int it = 0; it < iters; ++it) {
                const auto t0 = Clock::now();
                run_ort(*r, nullptr);
                ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        std::printf("ORT    N=%d threads=%d: p50 %.3f ms  p90 %.3f ms  (%zu calls)\n", n_max, threads, pct(ms, 0.5),
                    pct(ms, 0.9), ms.size());
    }
#else
    if (!ort_path.empty()) std::printf("(built without V14_WITH_ORT: --ort ignored)\n");
#endif
    return pass ? 0 : 1;
}
