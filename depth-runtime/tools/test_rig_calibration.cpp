// Checks for rig_calibration: quaternion round trips and that corrected extrinsics, composed the
// way DepthPipeline composes them, give the intended camera rotations with unchanged centres.
#include "rig_calibration.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using namespace FrameSpatial::RigCal;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
Mat3d mul(const Mat3d& a, const Mat3d& b) {
    Mat3d o{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 3; ++k) o[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
    return o;
}
Mat3d tr(const Mat3d& m) { return {m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]}; }
Vec3d mv(const Mat3d& m, const Vec3d& v) {
    return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
}
double maxDiff(const Mat3d& a, const Mat3d& b) {
    double d = 0;
    for (int i = 0; i < 9; ++i) d = std::max(d, std::abs(a[i] - b[i]));
    return d;
}
Vec3d unit(Vec3d v) {
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return {v[0] / n, v[1] / n, v[2] / n};
}
Vec3d cross(const Vec3d& a, const Vec3d& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
// DepthPipeline's rectified basis (columns in RGB-left coordinates).
Mat3d leftFromRect(const Mat3d& RL, const Vec3d& t) {
    const Vec3d x = unit(mv(tr(RL), {-t[0], -t[1], -t[2]}));
    Vec3d z = unit({RL[6], RL[7], RL[8] + 1});
    const double a = z[0] * x[0] + z[1] * x[1] + z[2] * x[2];
    z = unit({z[0] - a * x[0], z[1] - a * x[1], z[2] - a * x[2]});
    const Vec3d y = unit(cross(z, x));
    return {x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]};
}
}  // namespace

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<double> n(0, 1);
    for (int i = 0; i < 200; ++i) {
        std::array<double, 4> q{n(rng), n(rng), n(rng), n(rng)};
        const Mat3d m = quaternionToMatrix(q);
        check(maxDiff(quaternionToMatrix(matrixToQuaternion(m)), m) < 1e-12, "quaternion round trip");
    }
    {
        const Mat3d r = rotationFromVector({0.01, -0.02, 0.005});
        check(maxDiff(mul(r, tr(r)), {1, 0, 0, 0, 1, 0, 0, 0, 1}) < 1e-14, "rotation is orthonormal");
    }

    // This unit's factory values, as in DepthPipeline's fallback.
    Extrinsics nominal;
    nominal.rightFromLeft = {0.00228127, 0.06266509, -0.01230039, -0.00618799, 0.18649586, 0.98183560, 0.03434955};
    nominal.frontFromRight = {0.003687401, 0.032272208, 0.001879808, -0.163944200, -0.019652419, -0.357536495,
                              0.919186473};
    const Mat3d HF = quaternionToMatrix({0.1, -0.7, 0.2, 0.6});
    Result result;
    const double d = 3.14159265358979323846 / 180.0;
    result.left = RotationFit{};
    result.left->omegaDeg = {-0.18, -0.28, -0.13};
    result.right = RotationFit{};
    result.right->omegaDeg = {-0.16, -0.12, -0.09};
    const Extrinsics out = correctedExtrinsics(nominal, HF, result);

    const auto& a = nominal.rightFromLeft;
    const auto& b = out.rightFromLeft;
    const Mat3d RL = quaternionToMatrix({a[3], a[4], a[5], a[6]}), FR = quaternionToMatrix({nominal.frontFromRight[3],
        nominal.frontFromRight[4], nominal.frontFromRight[5], nominal.frontFromRight[6]});
    const Mat3d RL2 = quaternionToMatrix({b[3], b[4], b[5], b[6]}), FR2 = quaternionToMatrix({out.frontFromRight[3],
        out.frontFromRight[4], out.frontFromRight[5], out.frontFromRight[6]});
    const Vec3d tRL{a[0], a[1], a[2]}, tRL2{b[0], b[1], b[2]};
    const Mat3d B = leftFromRect(RL, tRL);
    const Mat3d headFromRect = mul(mul(mul(HF, FR), RL), B);
    const Mat3d wantLeft = mul(mul(headFromRect, rotationFromVector({-0.18 * d, -0.28 * d, -0.13 * d})), tr(B));
    const Mat3d wantRight =
        mul(mul(headFromRect, rotationFromVector({-0.16 * d, -0.12 * d, -0.09 * d})), tr(mul(RL, B)));
    check(maxDiff(mul(mul(HF, FR2), RL2), wantLeft) < 1e-10, "corrected left camera rotation");
    check(maxDiff(mul(HF, FR2), wantRight) < 1e-10, "corrected right camera rotation");
    // Left centre relative to the right centre, in head coordinates, is unchanged.
    const Vec3d before = mv(mul(HF, FR), tRL), after = mv(mul(HF, FR2), tRL2);
    for (int k = 0; k < 3; ++k) check(std::abs(before[k] - after[k]) < 1e-12, "left centre unchanged");
    for (int k = 0; k < 3; ++k)
        check(out.frontFromRight[k] == nominal.frontFromRight[k], "right centre unchanged");
    // No correction leaves the extrinsics as they were.
    Result zero;
    zero.left = RotationFit{};
    zero.right = RotationFit{};
    const Extrinsics same = correctedExtrinsics(nominal, HF, zero);
    const Mat3d RL3 = quaternionToMatrix({same.rightFromLeft[3], same.rightFromLeft[4], same.rightFromLeft[5],
                                          same.rightFromLeft[6]});
    check(maxDiff(RL3, RL) < 1e-12, "zero correction is identity");
    // The written form parses back through the same key/[ scan DepthPipeline uses.
    const std::string json = extrinsicsJson(out, "{}");
    check(json.find("\"passthroughCam0FromPassthroughCam1Extrinsics\": [") != std::string::npos, "json stereo key");
    check(json.find("\"frontCam0FromPassthroughCam0Extrinsics\": [") != std::string::npos, "json front key");
    std::printf("%s\n", failures ? "test_rig_calibration: FAILED" : "test_rig_calibration: ok");
    return failures ? 1 : 0;
}
