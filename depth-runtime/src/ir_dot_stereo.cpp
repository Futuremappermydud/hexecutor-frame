#include "ir_dot_stereo.hpp"

#include "calibration.hpp"
#include "depth_pipeline.hpp"
#include "ir_pair_capture.hpp"
#include "nirhands/geometry.hpp"
#include "plane_patches.hpp"
#include "tsdf_volume.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>

namespace FrameSpatial {
namespace {

using namespace nirhands;
constexpr int kWidth = DepthPipeline::SPHERICAL_WIDTH;
constexpr int kHeight = DepthPipeline::SPHERICAL_HEIGHT;
constexpr int kPixels = kWidth * kHeight;
constexpr int kMaxDisparity = 72;
constexpr int kWindowRadius = 5;
constexpr int kBlock = 16;
constexpr double kDotPeriod = 3.45;
constexpr double kSearchRadius = 1.7;
constexpr double kInlierDistance = .04;
constexpr double kPi = 3.14159265358979323846;
constexpr double kStep = .29 * kPi / 180.;
constexpr double kCenterX = (kWidth - 1) / 2.;
constexpr double kCenterY = (kHeight - 1) / 2.;
constexpr double kMissing = std::numeric_limits<double>::quiet_NaN();

std::string setting(const char* name, const char* fallback) {
    const char* value = std::getenv(name);
    return value && *value ? value : fallback;
}

double number(const char* name, const char* fallback) {
    const auto value = setting(name, fallback);
    size_t end = 0;
    const double result = std::stod(value, &end);
    if (end != value.size() || !std::isfinite(result)) throw std::invalid_argument(name);
    return result;
}

Vec3 vec(const std::array<float, 3>& v) { return {v[0], v[1], v[2]}; }

Mat3 quaternion(const std::array<float, 4>& q) {
    const double scale = 1. / std::sqrt(double(q[0])*q[0] + double(q[1])*q[1] +
                                        double(q[2])*q[2] + double(q[3])*q[3]);
    const double x = q[0]*scale, y = q[1]*scale, z = q[2]*scale, w = q[3]*scale;
    return {{1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
             2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
             2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)}};
}

Pose pose(const TsdfPose& p) {
    return {Mat3{{p.rotation[0][0], p.rotation[0][1], p.rotation[0][2],
                  p.rotation[1][0], p.rotation[1][1], p.rotation[1][2],
                  p.rotation[2][0], p.rotation[2][1], p.rotation[2][2]}},
            {p.translation[0], p.translation[1], p.translation[2]}};
}

Vec3 sphericalPoint(double u, double v, double disparity, double baseline) {
    const double theta = (u - kCenterX) * kStep, phi = (v - kCenterY) * kStep;
    const double x = std::tan(theta);
    const double range = baseline / (x - std::tan(theta - disparity * kStep));
    return range * Vec3{x, std::sin(phi), std::cos(phi)};
}

using Map = std::vector<Vec2>;

Map makeMap(const KbCamera& camera, const Mat3& cameraFromRect) {
    Map map;
    map.reserve(kPixels);
    for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x) {
            const double phi = (y - kCenterY) * kStep;
            map.push_back(camera.project_camera(cameraFromRect *
                Vec3{std::tan((x - kCenterX) * kStep), std::sin(phi), std::cos(phi)}));
        }
    return map;
}

std::vector<double> rectify(const uint8_t* raw, const Map& map, int width, int height) {
    std::vector<double> result(kPixels, kMissing);
    for (int i = 0; i < kPixels; ++i) {
        const auto [u, v] = map[i];
        if (!(u >= 0 && v >= 0 && u < width - 1 && v < height - 1)) continue;
        const int x = int(u), y = int(v);
        const double a = u - x, b = v - y;
        const auto* p = raw + y * width + x;
        result[i] = (1-b)*((1-a)*p[0] + a*p[1]) + b*((1-a)*p[width] + a*p[width+1]);
    }
    return result;
}

std::vector<double> priorMap(const float* disparity, const uint8_t* uncertainty,
                             const Pose& irFromRgb, double rgbBaseline, double irBaseline, int maxUnc) {
    std::vector<double> prior(kPixels, kMissing);
    for (int sy = 0; sy < 2*kHeight; ++sy) {
        const double v = sy*.5 - .25;
        const int y = std::clamp(int(std::floor(v)), 0, kHeight-2);
        const double b = std::clamp(v-y, 0., 1.);
        for (int sx = 0; sx < 2*kWidth; ++sx) {
            const double u = sx*.5 - .25;
            const int x = std::clamp(int(std::floor(u)), 0, kWidth-2);
            const int p = y*kWidth + x;
            const std::array<int, 4> indices{p, p+1, p+kWidth, p+kWidth+1};
            if (!std::all_of(indices.begin(), indices.end(), [&](int i) {
                return uncertainty[i] < maxUnc && std::isfinite(disparity[i]) && disparity[i] > .05f;
            })) continue;
            const auto limits = std::minmax({disparity[p], disparity[p+1], disparity[p+kWidth], disparity[p+kWidth+1]});
            if (limits.second - limits.first >= 1.5f) continue;
            const double a = std::clamp(u-x, 0., 1.);
            const double d = (1-b)*((1-a)*disparity[p] + a*disparity[p+1]) +
                             b*((1-a)*disparity[p+kWidth] + a*disparity[p+kWidth+1]);
            const auto q = irFromRgb * sphericalPoint(u, v, d, rgbBaseline);
            if (!(q[2] > 0)) continue;
            const double range = std::hypot(q[1], q[2]);
            const double theta = std::atan2(q[0], range);
            const int ix = int(std::nearbyint(theta/kStep + kCenterX));
            const int iy = int(std::nearbyint(std::atan2(q[1], q[2])/kStep + kCenterY));
            if (ix < 0 || ix >= kWidth || iy < 0 || iy >= kHeight) continue;
            const double projected = (theta - std::atan((q[0]-irBaseline)/range)) / kStep;
            auto& cell = prior[iy*kWidth + ix];
            if (!std::isfinite(cell) || projected > cell) cell = projected;
        }
    }
    return prior;
}

// Five moments plus a valid-sample count. Each disparity has an independent
// summed-area table, so each 11x11 correlation takes four table reads.
using Moments = std::array<double, 6>;

std::vector<float> scoreVolume(const std::vector<double>& left, const std::vector<double>& right) {
    std::vector<float> scores((kMaxDisparity+1)*kPixels, -1.f);
    constexpr int stride = kWidth+1;
    constexpr int side = 2*kWindowRadius+1;
    constexpr int area = side*side;
    #pragma omp parallel for schedule(static) num_threads(4)
    for (int d = 0; d <= kMaxDisparity; ++d) {
        std::vector<Moments> sums((kHeight+1)*stride);
        for (int y = 0; y < kHeight; ++y) {
            Moments row{};
            for (int x = 0; x < kWidth; ++x) {
                const double a = left[y*kWidth+x];
                const double b = x >= d ? right[y*kWidth+x-d] : kMissing;
                if (std::isfinite(a) && std::isfinite(b)) {
                    row[0] += a; row[1] += b; row[2] += a*a;
                    row[3] += b*b; row[4] += a*b; row[5] += 1;
                }
                const int index = (y+1)*stride+x+1;
                for (int j = 0; j < 6; ++j) sums[index][j] = sums[index-stride][j] + row[j];
            }
        }
        for (int y = kWindowRadius; y < kHeight-kWindowRadius; ++y)
            for (int x = kWindowRadius+d; x < kWidth-kWindowRadius; ++x) {
                const int first = (y-kWindowRadius)*stride+x-kWindowRadius;
                const int last = first+side*stride;
                const auto mean = [&](int j) {
                    return (sums[last+side][j]-sums[last][j]-sums[first+side][j]+sums[first][j])/area;
                };
                if (mean(5) < .999) continue;
                const double a = mean(0), b = mean(1);
                const double varianceA = std::max(mean(2)-a*a, 1e-6);
                const double varianceB = std::max(mean(3)-b*b, 1e-6);
                scores[d*kPixels+y*kWidth+x] = float((mean(4)-a*b)/std::sqrt(varianceA*varianceB));
            }
    }
    return scores;
}

std::vector<double> search(const std::vector<float>& scores, const std::vector<double>& prior,
                           double minScore) {
    std::vector<double> match(kPixels, kMissing);
    for (int i = 0; i < kPixels; ++i) {
        if (!std::isfinite(prior[i]) || prior[i] < -kSearchRadius ||
            prior[i] > kMaxDisparity+kSearchRadius) continue;
        const auto score = [&](int d) { return scores[d*kPixels+i]; };
        const int first = std::max(0, int(std::ceil(prior[i]-kSearchRadius)));
        const int last = std::min(kMaxDisparity, int(std::floor(prior[i]+kSearchRadius)));
        int best = first;
        for (int d = first+1; d <= last; ++d)
            if (score(d) > score(best)) best = d;
        if (first > last || best == 0 || best == kMaxDisparity || score(best) < minScore) continue;
        const float below = score(best-1), peak = score(best), above = score(best+1);
        if (peak < below || peak < above) continue;
        const double curvature = below - 2*peak + above;
        match[i] = best + (std::abs(curvature) > 1e-6 ? .5*(below-above)/curvature : 0.);
    }
    return match;
}

void unwrap(const std::vector<double>& match, std::vector<double>& prior) {
    constexpr int width = kWidth/kBlock, height = kHeight/kBlock, cells = width*height;
    constexpr double radiansPerPixel = 2*kPi/kDotPeriod;
    std::array<int, cells> count{};
    std::array<double, cells> re{}, im{}, phase{}, value;
    value.fill(kMissing);
    for (int i = 0; i < kPixels; ++i) {
        if (!std::isfinite(match[i])) continue;
        const int cell = (i/kWidth/kBlock)*width + (i%kWidth)/kBlock;
        const double angle = (match[i]-prior[i])*radiansPerPixel;
        ++count[cell];
        re[cell] += std::cos(angle);
        im[cell] += std::sin(angle);
    }
    int start = -1;
    for (int i = 0; i < cells; ++i) {
        if (count[i] < 8 || std::hypot(re[i], im[i]) < .4*count[i]) {
            count[i] = 0;
            continue;
        }
        phase[i] = std::atan2(im[i], re[i])/radiansPerPixel;
        if (start < 0 || count[i] > count[start]) start = i;
    }
    if (start < 0) return;
    const auto neighbors = [](int i) {
        return std::array<int, 4>{i+width < cells ? i+width : -1, i >= width ? i-width : -1,
                                  i%width+1 < width ? i+1 : -1, i%width ? i-1 : -1};
    };
    std::queue<int> frontier;
    frontier.push(start);
    value[start] = phase[start];
    while (!frontier.empty()) {
        const int i = frontier.front();
        frontier.pop();
        for (int j : neighbors(i)) {
            if (j < 0 || !count[j] || std::isfinite(value[j])) continue;
            const double delta = phase[j]-value[i];
            value[j] = value[i]+delta-kDotPeriod*std::floor(delta/kDotPeriod+.5);
            frontier.push(j);
        }
    }
    bool missing = true;
    while (missing) {
        const auto previous = value;
        missing = false;
        for (int i = 0; i < cells; ++i) {
            if (std::isfinite(previous[i])) continue;
            double sum = 0;
            int have = 0;
            for (int j : neighbors(i))
                if (j >= 0 && std::isfinite(previous[j])) { sum += previous[j]; ++have; }
            if (have) value[i] = sum/have;
            else missing = true;
        }
    }
    for (int i = 0; i < kPixels; ++i) {
        if (!std::isfinite(prior[i])) continue;
        const double u = (i%kWidth+.5)/kBlock-.5, v = (i/kWidth+.5)/kBlock-.5;
        const int x = std::clamp(int(std::floor(u)), 0, width-2);
        const int y = std::clamp(int(std::floor(v)), 0, height-2);
        const double a = std::clamp(u-x, 0., 1.), b = std::clamp(v-y, 0., 1.);
        const int cell = y*width+x;
        prior[i] += (1-b)*((1-a)*value[cell]+a*value[cell+1]) +
                     b*((1-a)*value[cell+width]+a*value[cell+width+1]);
    }
}

struct Dot { Vec3 point; int x, y; };

struct Plane {
    Vec3 n{}, center{}, u{}, v{};
    double c = 0, rms = 0, radius = 0;
    std::vector<size_t> inliers;
};

Plane fitPlane(const std::vector<Dot>& dots, size_t minInliers) {
    Plane fit;
    if (dots.size() < minInliers) return fit;
    const auto collect = [&](const Vec3& n, double c, std::vector<size_t>& out) {
        out.clear();
        for (size_t i = 0; i < dots.size(); ++i)
            if (std::abs(dot(dots[i].point, n)-c) < kInlierDistance) out.push_back(i);
    };
    std::mt19937 rng(0);
    std::uniform_int_distribution<size_t> index(0, dots.size()-1);
    std::vector<size_t> candidate;
    for (int i = 0; i < 150; ++i) {
        const Vec3 a = dots[index(rng)].point;
        const Vec3 b = dots[index(rng)].point;
        const Vec3 c = dots[index(rng)].point;
        const Vec3 n = cross(b-a, c-a);
        const double length = norm(n);
        if (length <= 1e-6) continue;
        const Vec3 unitNormal = (1/length)*n;
        collect(unitNormal, dot(a, unitNormal), candidate);
        if (candidate.size() > fit.inliers.size()) candidate.swap(fit.inliers);
    }
    if (fit.inliers.size() < minInliers) return {};
    double minorVariance = 0;
    for (int iteration = 0; iteration < 3; ++iteration) {
        fit.center = {};
        for (size_t i : fit.inliers) fit.center = fit.center+dots[i].point;
        fit.center = (1./fit.inliers.size())*fit.center;
        double cov[3][3]{};
        for (size_t i : fit.inliers) {
            const Vec3 q = dots[i].point-fit.center;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) cov[r][c] += q[r]*q[c];
        }
        const double minimum = smallestEigen(cov, fit.n.data());
        fit.c = dot(fit.n, fit.center);
        if (fit.c < 0) { fit.n = -1.*fit.n; fit.c = -fit.c; }
        if (iteration < 2) {
            collect(fit.n, fit.c, candidate);
            if (candidate.size() >= minInliers) { fit.inliers.swap(candidate); continue; }
        }
        // Reduce to the plane's symmetric 2x2 covariance for its principal axes.
        const Vec3 reference = std::abs(fit.n[0]) < .8 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        const Vec3 a = unit(cross(fit.n, reference)), b = cross(fit.n, a);
        const Mat3 covariance = Mat3::rows({cov[0][0], cov[0][1], cov[0][2]},
                                           {cov[1][0], cov[1][1], cov[1][2]},
                                           {cov[2][0], cov[2][1], cov[2][2]});
        const double aa = dot(a, covariance*a), ab = dot(a, covariance*b), bb = dot(b, covariance*b);
        const double angle = .5*std::atan2(2*ab, aa-bb);
        fit.u = std::cos(angle)*a+std::sin(angle)*b;
        fit.v = cross(fit.n, fit.u);
        minorVariance = (.5*(aa+bb-std::hypot(aa-bb, 2*ab)))/fit.inliers.size();
        fit.rms = std::sqrt(std::max(0., minimum)/fit.inliers.size());
        break;
    }
    if (fit.c <= .25 || minorVariance < .06*.06) return {};
    std::vector<double> distances;
    distances.reserve(fit.inliers.size());
    for (size_t i : fit.inliers) distances.push_back(norm(dots[i].point-fit.center));
    std::sort(distances.begin(), distances.end());
    const double location = .95*(distances.size()-1);
    const size_t low = size_t(location), high = size_t(std::ceil(location));
    fit.radius = distances[low]+(location-low)*(distances[high]-distances[low]);
    return fit;
}

int footprintIndex(const Plane& plane, const Vec3& point) {
    const Vec3 delta = point-plane.center;
    const double u = dot(delta, plane.u)/kIrFootprintCell+kIrFootprintSize/2;
    const double v = dot(delta, plane.v)/kIrFootprintCell+kIrFootprintSize/2;
    if (!(u >= 0 && v >= 0 && u < kIrFootprintSize && v < kIrFootprintSize)) return -1;
    return int(v)*kIrFootprintSize+int(u);
}

void depthAndFootprint(const std::vector<Dot>& dots, const Plane& plane, IrDotResult& reply) {
    constexpr int width = kIrFootprintSize;
    constexpr int cells = width*width;
    reply.depth.assign(RECT_WIDTH*RECT_HEIGHT, 0);
    reply.footprint.assign(cells, kIrCellUnobserved);
    std::vector<uint8_t> used(dots.size());
    if (!plane.inliers.empty()) {
        reply.hasPlane = true;
        reply.inliers = uint32_t(plane.inliers.size());
        reply.c = float(plane.c);
        reply.radius = float(plane.radius);
        reply.rms = float(plane.rms);
        std::copy(plane.n.begin(), plane.n.end(), reply.n);
        std::copy(plane.center.begin(), plane.center.end(), reply.centroid);
        std::copy(plane.u.begin(), plane.u.end(), reply.axisU);
        std::copy(plane.v.begin(), plane.v.end(), reply.axisV);
        std::array<int, cells> on{}, front{};
        for (size_t i : plane.inliers) used[i] = 1;
        for (size_t i = 0; i < dots.size(); ++i) {
            const auto& p = dots[i].point;
            const double along = dot(p, plane.n);
            if (used[i]) {
                const int cell = footprintIndex(plane, p);
                if (cell >= 0) ++on[cell];
            } else if (along > .1 && along < plane.c-.06) {
                const int cell = footprintIndex(plane, (plane.c/along)*p);
                if (cell >= 0) ++front[cell];
            }
        }
        for (int i = 0; i < cells; ++i) {
            if (front[i] >= 3 && front[i] > on[i]) reply.footprint[i] = kIrCellBlocked;
            else if (on[i] >= 3 ||
                (i >= width && i+width < cells && on[i-width] >= 3 && on[i+width] >= 3) ||
                (i%width > 0 && i%width+1 < width && on[i-1] >= 3 && on[i+1] >= 3))
                reply.footprint[i] = kIrCellSupported;
        }
        for (int y = 0; y < RECT_HEIGHT; ++y)
            for (int x = 0; x < RECT_WIDTH; ++x) {
                const Vec3 ray{(double(x)-RECT_CX)/RECT_FOCAL, (double(y)-RECT_CY)/RECT_FOCAL, 1};
                const double denom = dot(plane.n, ray);
                if (denom <= .05) continue;
                const double depth = plane.c/denom;
                const int cell = footprintIndex(plane, depth*ray);
                if (cell >= 0 && reply.footprint[cell] == kIrCellSupported)
                    reply.depth[y*RECT_WIDTH+x] = float(depth);
            }
    }
    // Centres have priority over adjacent hole fills. In both passes the
    // closest dot wins when several returns land in the same empty cell.
    std::vector<const Dot*> unmatched;
    for (size_t i = 0; i < dots.size(); ++i)
        if (!used[i]) unmatched.push_back(&dots[i]);
    std::sort(unmatched.begin(), unmatched.end(), [](const Dot* a, const Dot* b) {
        return a->point[2] < b->point[2];
    });
    for (const auto* dot : unmatched) {
        auto& depth = reply.depth[dot->y*RECT_WIDTH+dot->x];
        if (depth == 0 || dot->point[2] < depth) depth = float(dot->point[2]);
    }
    for (const auto* dot : unmatched)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int x = std::clamp(dot->x+dx, 0, RECT_WIDTH-1);
                const int y = std::clamp(dot->y+dy, 0, RECT_HEIGHT-1);
                auto& depth = reply.depth[y*RECT_WIDTH+x];
                if (depth == 0) depth = float(dot->point[2]);
            }
}

}  // namespace

struct IrDotStereo::Calibration {
    Map left, right;
    Pose irFromRgb;
    int rawWidth = 0, rawHeight = 0;
    double rgbBaseline = 0, irBaseline = 0, minScore = .35;
    int maxUnc = 200;
    size_t minInliers = 80;
};

IrDotStereo::IrDotStereo() = default;
IrDotStereo::~IrDotStereo() = default;

void IrDotStereo::initialize(const DepthPipeline& rgb) {
    auto cal = std::make_unique<Calibration>();
    const Rig rig = load_rig(setting("IR_CALIB", "/persist/xrservice.json"),
                             setting("IR_DEVICE_CONFIG", "/persist/device_config.json"));
    cal->rawWidth = rig.left.width;
    cal->rawHeight = rig.left.height;
    if (rig.left.width != IrPairCapture::Width || rig.right.width != rig.left.width ||
        rig.left.height != IrPairCapture::Height || rig.right.height != rig.left.height)
        throw std::runtime_error("IR calibration dimensions do not match the capture");
    const Vec3 baseline = rig.right.center()-rig.left.center();
    cal->irBaseline = norm(baseline);
    cal->rgbBaseline = rgb.rectifiedBaseline();
    if (!(cal->irBaseline > .001 && cal->rgbBaseline > .001))
        throw std::runtime_error("invalid stereo baselines");
    const Vec3 x = unit(baseline);
    const Vec3 forward = rig.left.R_cw.row(2)+rig.right.R_cw.row(2);
    const Vec3 forwardNormal = forward-dot(forward, x)*x;
    if (!(norm(forwardNormal) > .001)) throw std::runtime_error("invalid IR rectification axes");
    const Vec3 z = unit(forwardNormal);
    const Mat3 headFromIr = Mat3::rows(x, cross(z, x), z).transposed();
    const double p = number("IR_PITCH", "0.25")*kPi/180;
    const double y = number("IR_YAW_DEG", "0")*kPi/180;
    const double r = number("IR_ROLL_DEG", "0.4")*kPi/180;
    const Mat3 pitch{{1, 0, 0, 0, std::cos(p), -std::sin(p), 0, std::sin(p), std::cos(p)}};
    const Mat3 yaw{{std::cos(y), 0, std::sin(y), 0, 1, 0, -std::sin(y), 0, std::cos(y)}};
    const Mat3 roll{{std::cos(r), -std::sin(r), 0, std::sin(r), std::cos(r), 0, 0, 0, 1}};
    cal->left = makeMap(rig.left, rig.left.R_cw*headFromIr);
    cal->right = makeMap(rig.right, rig.right.R_cw*headFromIr*pitch*yaw*roll);

    // Compose with exactly the RGB stereo and front-camera records selected by
    // the active rectifier. The IR maps and the prior use the same baseline.
    const auto& rect = rgb.headFromRectified();
    const auto& front = rgb.headFromFront();
    const Mat3 headFromRgb = Mat3::rows(vec(rect[0]), vec(rect[1]), vec(rect[2]));
    const Mat3 headFromFront = Mat3::rows(vec(front[0]), vec(front[1]), vec(front[2]));
    const Pose irFromFront{headFromIr.transposed()*rig.right.R_cw.transposed(),
                           headFromIr.tmul(baseline)};
    const Vec3 originInFront = quaternion(rgb.frontFromRightQuaternion())*vec(rgb.stereoTranslation())
                               + vec(rgb.frontFromRightTranslation());
    cal->irFromRgb = irFromFront*Pose{headFromFront.transposed()*headFromRgb, originInFront};
    cal->minScore = number("IR_MIN_SCORE", "0.35");
    const double minInliers = number("IR_MIN_INLIERS", "80");
    const double maxUnc = number("IR_MAX_UNC", "200");
    if (minInliers < 3 || minInliers > kPixels || maxUnc < 0 || maxUnc > 256 ||
        std::floor(minInliers) != minInliers || std::floor(maxUnc) != maxUnc ||
        cal->minScore < -1 || cal->minScore > 1) throw std::invalid_argument("invalid IR stereo thresholds");
    cal->minInliers = size_t(minInliers);
    cal->maxUnc = int(maxUnc);
    calibration_ = std::move(cal);
}

void IrDotStereo::refine(const float* disparity, const uint8_t* uncertainty, const uint8_t* left,
                        const uint8_t* right, const TsdfPose& rgbPose, const TsdfPose& irPose,
                        IrDotResult& reply) const {
    const auto start = std::chrono::steady_clock::now();
    const auto& cal = *calibration_;
    const Pose irFromPriorRgb = cal.irFromRgb*pose(irPose).inverse()*pose(rgbPose);
    auto prior = priorMap(disparity, uncertainty, irFromPriorRgb, cal.rgbBaseline, cal.irBaseline, cal.maxUnc);
    const auto scores = scoreVolume(rectify(left, cal.left, cal.rawWidth, cal.rawHeight),
                                    rectify(right, cal.right, cal.rawWidth, cal.rawHeight));
    unwrap(search(scores, prior, cal.minScore), prior);
    const auto match = search(scores, prior, cal.minScore);
    const Pose rgbFromIr = cal.irFromRgb.inverse();
    std::vector<Dot> dots;
    reply = {};
    for (int i = 0; i < kPixels; ++i) {
        if (!std::isfinite(match[i])) continue;
        ++reply.kept;
        const Vec3 p = rgbFromIr*sphericalPoint(i%kWidth, i/kWidth, match[i], cal.irBaseline);
        if (!(p[2] > .25 && p[2] < 5.)) continue;
        const double x = std::nearbyint(RECT_FOCAL*p[0]/p[2]+RECT_CX);
        const double y = std::nearbyint(RECT_FOCAL*p[1]/p[2]+RECT_CY);
        if (x >= 0 && x < RECT_WIDTH && y >= 0 && y < RECT_HEIGHT)
            dots.push_back({p, int(x), int(y)});
    }
    depthAndFootprint(dots, fitPlane(dots, cal.minInliers), reply);
    reply.milliseconds = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now()-start).count();
}

}  // namespace FrameSpatial
