#include "rig_calibration.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>

namespace FrameSpatial {
namespace RigCal {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;

Vec3d mul(const Mat3d& m, const Vec3d& v) {
    return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
}
Vec3d mulT(const Mat3d& m, const Vec3d& v) {  // transpose(m) * v
    return {m[0] * v[0] + m[3] * v[1] + m[6] * v[2], m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
            m[2] * v[0] + m[5] * v[1] + m[8] * v[2]};
}
Mat3d mul(const Mat3d& a, const Mat3d& b) {
    Mat3d out{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    return out;
}
Mat3d transpose(const Mat3d& m) { return {m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]}; }
Vec3d add(const Vec3d& a, const Vec3d& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3d sub(const Vec3d& a, const Vec3d& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3d scale(const Vec3d& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double dot(const Vec3d& a, const Vec3d& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec3d cross(const Vec3d& a, const Vec3d& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Vec3d unit(const Vec3d& a) { return scale(a, 1.0 / std::sqrt(dot(a, a))); }

RigidPose compose(const RigidPose& a, const RigidPose& b) { return {mul(a.R, b.R), add(mul(a.R, b.t), a.t)}; }
Vec3d inverseApply(const RigidPose& p, const Vec3d& x) { return mulT(p.R, sub(x, p.t)); }

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    const size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(mid), v.end());
    return v[mid];
}

// Bilinear sample of a float image; false outside.
bool sample(const std::vector<float>& image, int width, int height, double x, double y, double& out) {
    if (!(x >= 0 && y >= 0 && x <= width - 1.001 && y <= height - 1.001)) return false;
    const int x0 = int(x), y0 = int(y);
    const double fx = x - x0, fy = y - y0;
    const float* p = image.data() + size_t(y0) * width + x0;
    out = (p[0] * (1 - fx) + p[1] * fx) * (1 - fy) + (p[width] * (1 - fx) + p[width + 1] * fx) * fy;
    return true;
}

struct Patch {
    std::vector<double> values;
    double mean = 0, norm = 0;
    bool ok = false;
};

void finish(Patch& p) {
    if (p.values.empty()) return;
    double sum = 0;
    for (double v : p.values) sum += v;
    p.mean = sum / double(p.values.size());
    double sq = 0;
    for (double& v : p.values) {
        v -= p.mean;
        sq += v * v;
    }
    p.norm = std::sqrt(sq);
    // Flat patches carry no position information.
    p.ok = p.norm > 4.0 * std::sqrt(double(p.values.size()));
}

double ncc(const Patch& a, const Patch& b) {
    if (!a.ok || !b.ok) return -1;
    double s = 0;
    for (size_t i = 0; i < a.values.size(); ++i) s += a.values[i] * b.values[i];
    return s / (a.norm * b.norm);
}

Patch rgbPatch(const std::vector<float>& image, int width, int height, double cx, double cy, int half) {
    Patch p;
    p.values.reserve(size_t(2 * half + 1) * (2 * half + 1));
    for (int dy = -half; dy <= half; ++dy)
        for (int dx = -half; dx <= half; ++dx) {
            double v;
            if (!sample(image, width, height, cx + dx, cy + dy, v)) return {};
            p.values.push_back(v);
        }
    finish(p);
    return p;
}

double parabola(double a, double b, double c) {
    const double d = a - 2 * b + c;
    return std::abs(d) > 1e-12 ? 0.5 * (a - c) / d : 0.0;
}

struct Peak {
    bool ok = false;
    double x = 0, y = 0, score = -1, margin = 0;
};

// Exhaustive integer search with parabolic refinement per axis. The margin is the best score
// more than 2 px from the peak, so repeated texture is rejected.
template <class Score>
Peak searchPeak(int halfX, int halfY, Score score) {
    const int w = 2 * halfX + 1, h = 2 * halfY + 1;
    std::vector<double> s(size_t(w) * h);
    for (int j = 0; j < h; ++j)
        for (int i = 0; i < w; ++i) s[size_t(j) * w + i] = score(i - halfX, j - halfY);
    size_t best = 0;
    for (size_t k = 1; k < s.size(); ++k)
        if (s[k] > s[best]) best = k;
    const int bi = int(best % w), bj = int(best / w);
    Peak out;
    out.score = s[best];
    if (bi == 0 || bi == w - 1 || (h > 1 && (bj == 0 || bj == h - 1))) return out;
    double side = -1;
    for (int j = 0; j < h; ++j)
        for (int i = 0; i < w; ++i)
            if (std::abs(i - bi) > 2 || std::abs(j - bj) > 2) side = std::max(side, s[size_t(j) * w + i]);
    out.margin = out.score - side;
    out.x = bi - halfX + parabola(s[best - 1], s[best], s[best + 1]);
    out.y = bj - halfY + (h > 1 ? parabola(s[best - w], s[best], s[best + w]) : 0.0);
    out.ok = true;
    return out;
}

std::array<double, 2> project(const RgbRectGeometry& g, const Vec3d& p) {
    return {g.cx + g.focal * p[0] / p[2], g.cy + g.focal * p[1] / p[2]};
}

// Robust Gauss-Newton fit of a small rotation correction. headFromCam_true = headFromCam * Exp(w),
// so a point P in the nominal camera appears at Exp(w)^T P.
std::optional<RotationFit> fitRotation(const std::vector<Vec3d>& points, const std::vector<std::array<double, 2>>& observed,
                                       const std::vector<double>& weights, const RgbRectGeometry& g) {
    if (points.size() < 12) return std::nullopt;
    Vec3d w{};
    std::vector<double> robust(points.size(), 1.0), errors(points.size());
    double sigma = 1;
    for (int iteration = 0; iteration < 15; ++iteration) {
        const Mat3d Rt = transpose(rotationFromVector(w));
        double A[3][3]{}, b[3]{};
        for (size_t i = 0; i < points.size(); ++i) {
            const Vec3d p = mul(Rt, points[i]);
            if (p[2] < 0.05) continue;
            const auto uv = project(g, p);
            const double rx = observed[i][0] - uv[0], ry = observed[i][1] - uv[1];
            errors[i] = std::hypot(rx, ry);
            // d(Exp(w)^T P)/dw at w = current: approximately P x dw (first order).
            double J[2][3];
            for (int k = 0; k < 3; ++k) {
                Vec3d e{};
                e[k] = 1;
                const Vec3d dp = cross(p, e);
                J[0][k] = g.focal * (dp[0] * p[2] - p[0] * dp[2]) / (p[2] * p[2]);
                J[1][k] = g.focal * (dp[1] * p[2] - p[1] * dp[2]) / (p[2] * p[2]);
            }
            const double wt = weights[i] * robust[i];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) A[r][c] += wt * (J[0][r] * J[0][c] + J[1][r] * J[1][c]);
                b[r] += wt * (J[0][r] * rx + J[1][r] * ry);
            }
        }
        // Solve the 3x3 normal equations (Cramer's rule is enough at this size).
        const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                           A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                           A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        if (!(std::abs(det) > 1e-9)) return std::nullopt;
        double x[3];
        for (int k = 0; k < 3; ++k) {
            double M[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) M[r][c] = c == k ? b[r] : A[r][c];
            x[k] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                    M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / det;
        }
        for (int k = 0; k < 3; ++k) w[k] += x[k];
        sigma = std::max(0.05, 1.4826 * median(errors));
        const double cutoff = 1.345 * sigma;
        for (size_t i = 0; i < errors.size(); ++i) robust[i] = errors[i] > cutoff ? cutoff / errors[i] : 1.0;
        if (std::abs(x[0]) + std::abs(x[1]) + std::abs(x[2]) < 1e-9) break;
    }
    RotationFit fit;
    fit.omegaDeg = {w[0] / kDeg, w[1] / kDeg, w[2] / kDeg};
    fit.residualPx = sigma;
    for (size_t i = 0; i < errors.size(); ++i) fit.used += errors[i] < 3 * sigma;
    return fit;
}

}  // namespace

Mat3d quaternionToMatrix(const std::array<double, 4>& q) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const double x = q[0] / n, y = q[1] / n, z = q[2] / n, w = q[3] / n;
    return {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
}

std::array<double, 4> matrixToQuaternion(const Mat3d& m) {
    const double trace = m[0] + m[4] + m[8];
    std::array<double, 4> q{};
    if (trace > 0) {
        const double s = 0.5 / std::sqrt(trace + 1.0);
        q = {(m[7] - m[5]) * s, (m[2] - m[6]) * s, (m[3] - m[1]) * s, 0.25 / s};
    } else if (m[0] > m[4] && m[0] > m[8]) {
        const double s = 2.0 * std::sqrt(1.0 + m[0] - m[4] - m[8]);
        q = {0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s, (m[7] - m[5]) / s};
    } else if (m[4] > m[8]) {
        const double s = 2.0 * std::sqrt(1.0 + m[4] - m[0] - m[8]);
        q = {(m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s, (m[2] - m[6]) / s};
    } else {
        const double s = 2.0 * std::sqrt(1.0 + m[8] - m[0] - m[4]);
        q = {(m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s, (m[3] - m[1]) / s};
    }
    if (q[3] < 0)
        for (double& v : q) v = -v;
    return q;
}

Mat3d rotationFromVector(const Vec3d& w) {
    const double angle = std::sqrt(dot(w, w));
    if (angle < 1e-15) return {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const Vec3d a = scale(w, 1.0 / angle);
    const double c = std::cos(angle), s = std::sin(angle), C = 1 - c;
    return {c + a[0] * a[0] * C, a[0] * a[1] * C - a[2] * s, a[0] * a[2] * C + a[1] * s,
            a[1] * a[0] * C + a[2] * s, c + a[1] * a[1] * C, a[1] * a[2] * C - a[0] * s,
            a[2] * a[0] * C - a[1] * s, a[2] * a[1] * C + a[0] * s, c + a[2] * a[2] * C};
}

Result calibrate(const std::vector<MotionYaw::Sample>& samples, const std::vector<IrKeyframe>& keyframes,
                 const std::vector<RgbFrame>& frames, const RgbRectGeometry& g, double step, const Options& o) {
    Result result;
    std::map<int, const IrKeyframe*> byIndex;
    for (const auto& k : keyframes) byIndex[k.index] = &k;
    // RGB frames as float images, converted once.
    std::vector<std::vector<float>> leftImages(frames.size()), rightImages(frames.size());
    std::vector<bool> converted(frames.size(), false);
    auto ensure = [&](size_t f) {
        if (converted[f]) return;
        const size_t n = size_t(g.width) * g.height;
        leftImages[f].assign(frames[f].left, frames[f].left + n);
        rightImages[f].assign(frames[f].right, frames[f].right + n);
        converted[f] = true;
    };
    const RigidPose rightInLeft{{1, 0, 0, 0, 1, 0, 0, 0, 1}, {g.baseline, 0, 0}};
    std::int64_t start = keyframes.empty() ? 0 : keyframes.front().exposureNs;
    for (const auto& k : keyframes) start = std::min(start, k.exposureNs);

    for (const auto& s : samples) {
        if (!(s.distance >= o.minDistance && s.distance <= o.maxDistance)) continue;
        const auto found = byIndex.find(s.i);
        if (found == byIndex.end()) continue;
        const IrKeyframe& key = *found->second;
        // Nearest slow RGB frame.
        size_t frame = frames.size();
        double gap = o.maxFrameGapMs;
        for (size_t f = 0; f < frames.size(); ++f) {
            const double ms = std::abs(double(frames[f].exposureNs - key.exposureNs)) / 1e6;
            if (ms < gap && frames[f].angularSpeedDegPerS <= o.maxAngularSpeedDegPerS) {
                gap = ms;
                frame = f;
            }
        }
        if (frame == frames.size()) continue;
        ++result.candidates;

        double ray[3];
        MotionYaw::detail::rayOf(s.u, s.v, step, ray);
        const Vec3d irPoint{ray[0] * s.distance, ray[1] * s.distance, ray[2] * s.distance};
        const RigidPose worldFromIr{key.reference.R, key.reference.t};
        const Vec3d world = add(mul(worldFromIr.R, irPoint), worldFromIr.t);
        const RigidPose worldFromLeft = compose(frames[frame].worldFromHead, g.headFromLeft);
        const Vec3d inLeft = inverseApply(worldFromLeft, world);
        if (inLeft[2] < 0.2) continue;
        const auto predicted = project(g, inLeft);
        const int margin = o.searchHalf + o.templateHalf + 2;
        if (predicted[0] < margin || predicted[1] < margin || predicted[0] > g.width - 1 - margin ||
            predicted[1] > g.height - 1 - margin)
            continue;

        // IR template warped into the RGB-left view through the plane at the point, facing the camera.
        const Vec3d normal = unit(inLeft);
        const double planeDistance = dot(normal, inLeft);
        Patch tpl;
        const int half = o.templateHalf;
        for (int dy = -half; dy <= half && (tpl.values.size() || dy == -half); ++dy) {
            for (int dx = -half; dx <= half; ++dx) {
                const Vec3d dir{(predicted[0] + dx - g.cx) / g.focal, (predicted[1] + dy - g.cy) / g.focal, 1.0};
                const Vec3d onPlane = scale(dir, planeDistance / dot(normal, dir));
                const Vec3d w = add(mul(worldFromLeft.R, onPlane), worldFromLeft.t);
                const Vec3d ir = inverseApply(worldFromIr, w);
                const double u = std::atan2(ir[0], std::hypot(ir[1], ir[2])) / step + MotionYaw::kCenterU;
                const double v = std::atan2(ir[1], ir[2]) / step + MotionYaw::kCenterV;
                double value;
                if (!sample(key.image, MotionYaw::kWidth, MotionYaw::kHeight, u, v, value)) {
                    tpl.values.clear();
                    break;
                }
                tpl.values.push_back(value);
            }
        }
        if (tpl.values.size() != size_t(2 * half + 1) * (2 * half + 1)) continue;
        finish(tpl);
        if (!tpl.ok) continue;
        ensure(frame);
        const auto& L = leftImages[frame];
        const Peak cross = searchPeak(o.searchHalf, o.searchHalf, [&](int ox, int oy) {
            return ncc(tpl, rgbPatch(L, g.width, g.height, predicted[0] + ox, predicted[1] + oy, half));
        });
        if (!cross.ok || cross.score < o.minCrossScore || cross.margin < o.minCrossMargin) continue;
        ++result.crossMatches;

        Observation obs;
        obs.keyframe = s.i;
        obs.frame = int(frame);
        obs.tS = double(key.exposureNs - start) / 1e9;
        obs.distance = s.distance;
        obs.world = world;
        obs.left = {predicted[0] + cross.x, predicted[1] + cross.y};
        obs.crossScore = cross.score;

        // Same-modality right match: RGB-left patch at the observation against RGB-right.
        const Vec3d inRight = inverseApply(rightInLeft, inLeft);
        const auto predictedRight = project(g, inRight);
        const Patch leftPatch = rgbPatch(L, g.width, g.height, obs.left[0], obs.left[1], half);
        const auto& R = rightImages[frame];
        // Search around the left observation's row, shifted by the predicted disparity.
        const double baseX = obs.left[0] - (predicted[0] - predictedRight[0]);
        const double baseY = obs.left[1];
        const Peak stereo = searchPeak(o.stereoSearchX, o.stereoSearchY, [&](int ox, int oy) {
            return ncc(leftPatch, rgbPatch(R, g.width, g.height, baseX + ox, baseY + oy, half));
        });
        if (stereo.ok && stereo.score >= o.minStereoScore && stereo.margin >= o.minStereoMargin) {
            obs.right = {baseX + stereo.x, baseY + stereo.y};
            obs.stereoScore = stereo.score;
            obs.hasRight = true;
            ++result.stereoMatches;
        }
        result.observations.push_back(obs);
    }

    if (result.observations.size() < o.minObservations) {
        result.message = "need more matched points (" + std::to_string(result.observations.size()) + " of " +
                         std::to_string(o.minObservations) + ")";
        return result;
    }

    // Each keyframe gets equal total weight so one textured view cannot dominate.
    std::map<int, size_t> perKeyframe;
    for (const auto& ob : result.observations) ++perKeyframe[ob.keyframe];
    const double midpoint = [&] {
        std::vector<double> t;
        for (const auto& ob : result.observations) t.push_back(ob.tS);
        return median(t);
    }();
    auto fitEye = [&](bool right, int half) -> std::optional<RotationFit> {
        std::vector<Vec3d> points;
        std::vector<std::array<double, 2>> observed;
        std::vector<double> weights;
        for (const auto& ob : result.observations) {
            if (right && !ob.hasRight) continue;
            if (half == 1 && ob.tS >= midpoint) continue;
            if (half == 2 && ob.tS < midpoint) continue;
            const RigidPose worldFromLeft = compose(frames[size_t(ob.frame)].worldFromHead, g.headFromLeft);
            Vec3d p = inverseApply(worldFromLeft, ob.world);
            if (right) p = inverseApply(rightInLeft, p);
            points.push_back(p);
            observed.push_back(right ? ob.right : ob.left);
            weights.push_back(1.0 / double(perKeyframe[ob.keyframe]));
        }
        return fitRotation(points, observed, weights, g);
    };
    result.left = fitEye(false, 0);
    result.right = fitEye(true, 0);
    if (!result.left || !result.right) {
        result.message = "rotation fit is degenerate";
        return result;
    }
    for (bool right : {false, true}) {
        auto& fit = right ? *result.right : *result.left;
        if (const auto a = fitEye(right, 1)) fit.firstHalfDeg = a->omegaDeg;
        if (const auto b = fitEye(right, 2)) fit.secondHalfDeg = b->omegaDeg;
    }
    result.stereoDeg = sub(result.right->omegaDeg, result.left->omegaDeg);

    // Ready when both eyes' time halves agree; the stereo difference is the main deliverable.
    auto agrees = [](const RotationFit& f) {
        if (!f.firstHalfDeg || !f.secondHalfDeg) return false;
        for (int k = 0; k < 3; ++k)
            if (std::abs((*f.firstHalfDeg)[k] - (*f.secondHalfDeg)[k]) > kAgreementDegrees) return false;
        return true;
    };
    result.state = agrees(*result.left) && agrees(*result.right) ? Result::State::Ready : Result::State::Unstable;
    if (result.state == Result::State::Unstable) result.message = "time halves disagree; keep scanning slowly";
    return result;
}

Extrinsics correctedExtrinsics(const Extrinsics& nominal, const Mat3d& headFromFront, const Result& result) {
    if (!result.left || !result.right) return nominal;
    const auto& rl = nominal.rightFromLeft;
    const auto& fr = nominal.frontFromRight;
    const Mat3d RL = quaternionToMatrix({rl[3], rl[4], rl[5], rl[6]});
    const Vec3d tRL{rl[0], rl[1], rl[2]};
    const Mat3d FR = quaternionToMatrix({fr[3], fr[4], fr[5], fr[6]});
    // DepthPipeline's rectified basis in RGB-left coordinates.
    const Vec3d baselineLeft = scale(mulT(RL, tRL), -1.0);
    const Vec3d rectX = unit(baselineLeft);
    Vec3d rectZ = unit(Vec3d{RL[6], RL[7], RL[8] + 1.0});
    rectZ = unit(sub(rectZ, scale(rectX, dot(rectZ, rectX))));
    const Vec3d rectY = unit(cross(rectZ, rectX));
    const Mat3d leftFromRect{rectX[0], rectY[0], rectZ[0], rectX[1], rectY[1], rectZ[1], rectX[2], rectY[2], rectZ[2]};
    const Mat3d headFromRect = mul(mul(mul(headFromFront, FR), RL), leftFromRect);
    const auto rad = [](const Vec3d& d) { return Vec3d{d[0] * kDeg, d[1] * kDeg, d[2] * kDeg}; };
    const Mat3d headFromLeftCam = mul(mul(headFromRect, rotationFromVector(rad(result.left->omegaDeg))), transpose(leftFromRect));
    const Mat3d headFromRightCam =
        mul(mul(headFromRect, rotationFromVector(rad(result.right->omegaDeg))), transpose(mul(RL, leftFromRect)));
    Extrinsics out = nominal;
    const Mat3d FRnew = mul(transpose(headFromFront), headFromRightCam);
    const Mat3d RLnew = mul(transpose(headFromRightCam), headFromLeftCam);
    // Camera centres stay where the factory put them in the head.
    const Vec3d leftMinusRightInHead = mul(mul(headFromFront, FR), tRL);
    const Vec3d tRLnew = mulT(headFromRightCam, leftMinusRightInHead);
    const auto qRL = matrixToQuaternion(RLnew), qFR = matrixToQuaternion(FRnew);
    out.rightFromLeft = {tRLnew[0], tRLnew[1], tRLnew[2], qRL[0], qRL[1], qRL[2], qRL[3]};
    out.frontFromRight = {fr[0], fr[1], fr[2], qFR[0], qFR[1], qFR[2], qFR[3]};
    return out;
}

std::string extrinsicsJson(const Extrinsics& e, const std::string& provenanceJson) {
    std::ostringstream s;
    s << std::setprecision(10);
    auto list = [&](const std::array<double, 7>& v) {
        s << '[';
        for (size_t i = 0; i < v.size(); ++i) s << (i ? ", " : "") << v[i];
        s << ']';
    };
    s << "{\n  \"format\": \"frame-rig-calibration-v1\",\n  \"passthroughCam0FromPassthroughCam1Extrinsics\": ";
    list(e.rightFromLeft);
    s << ",\n  \"frontCam0FromPassthroughCam0Extrinsics\": ";
    list(e.frontFromRight);
    s << ",\n  \"provenance\": " << (provenanceJson.empty() ? "{}" : provenanceJson) << "\n}\n";
    return s.str();
}

}  // namespace RigCal
}  // namespace FrameSpatial
