// Host checks for openxr_hand_joints.hpp: OpenXR joint frames from the 21 tracker joints, the SteamVR skeleton
// against a literal port of ALVR's quaternion conversion, and round trips.
#include "openxr_hand_joints.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace openxr_hand_joints;

namespace {
int failures = 0;
void expect(bool ok, const char* what, double value = 0) {
    if (!ok) {
        std::printf("FAIL %s (%g)\n", what, value);
        ++failures;
    }
}

// ---- Literal port of ALVR's to_openvr_ffi_hand_skeleton (glam quaternions, identity hand offsets) ----
struct Q { double x, y, z, w; };
Q mul(Q a, Q b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
Q conj(Q q) { return {-q.x, -q.y, -q.z, q.w}; }
Vec3 rot(Q q, Vec3 v) {
    const Q r = mul(mul(q, {v[0], v[1], v[2], 0}), conj(q));
    return {r.x, r.y, r.z};
}
Q axis(int k, double a) {
    Q q{0, 0, 0, std::cos(a / 2)};
    (k == 0 ? q.x : k == 1 ? q.y : q.z) = std::sin(a / 2);
    return q;
}
// glam's from_euler for intrinsic orders: YXZ = Ry(a) Rx(b) Rz(c), XZY = Rx(a) Rz(b) Ry(c).
Q yxz(double a, double b, double c) { return mul(mul(axis(1, a), axis(0, b)), axis(2, c)); }
Q xzy(double a, double b, double c) { return mul(mul(axis(0, a), axis(2, b)), axis(1, c)); }
struct P { Q o; Vec3 p; };
Q toQ(const Mat3& m) { const Quat q = quatFromMat(m); return {q.x, q.y, q.z, q.w}; }

std::array<P, 31> alvrSkeleton(const std::array<Pose, 26>& xr, bool right) {
    constexpr double pi = 3.141592653589793, half = pi / 2;
    std::array<P, 26> gj;
    for (int i = 0; i < 26; ++i) gj[size_t(i)] = {toQ(xr[size_t(i)].rotation), xr[size_t(i)].position};
    auto aux_orientation = [&](P pose) {
        return P{mul(pose.o, right ? yxz(half, -half, 0) : yxz(-half, half, 0)), pose.p};
    };
    auto local_pose = [&](P parent, P current) {
        const Q o = mul(conj(parent.o), current.o);
        const Vec3 p = rot(conj(parent.o), sub(current.p, parent.p));
        if (!right) return P{{-o.z, -o.y, -o.x, o.w}, {-p[2], -p[1], -p[0]}};
        return P{{o.z, o.y, -o.x, o.w}, {p[2], p[1], -p[0]}};
    };
    auto root_parented_pose = [&](P pose) {
        const double sign = right ? 1.0 : -1.0;
        return P{mul(mul(conj(gj[0].o), pose.o), xzy(pi, sign * half, 0)), rot(conj(gj[0].o), sub(pose.p, gj[0].p))};
    };
    const P fixed_g_wrist{mul(gj[1].o, yxz(-half, half, 0)), gj[1].p};
    std::array<P, 31> s;
    s[0] = {{0, 0, 0, 1}, {0, 0, 0}};  // ALVR's C++ side forces bone 0 to identity
    s[1] = root_parented_pose(gj[1]);
    for (int chain = 0; chain < 5; ++chain) {
        const int first = chain == 0 ? 2 : 6 + 5 * (chain - 1), count = chain == 0 ? 4 : 5;
        s[size_t(first)] = local_pose(fixed_g_wrist, gj[size_t(first)]);
        for (int k = 1; k < count; ++k) s[size_t(first + k)] = local_pose(gj[size_t(first + k - 1)], gj[size_t(first + k)]);
    }
    const int aux[5] = {4, 9, 14, 19, 24};
    for (int a = 0; a < 5; ++a) s[size_t(26 + a)] = aux_orientation(root_parented_pose(gj[size_t(aux[a])]));
    return s;
}

double quatDistance(Q a, Q b) {
    const double d = std::abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
    return 1 - std::min(1.0, d);
}

// A right hand in head coordinates (+x right, +y up, -z forward), palm down, fingers curled by `curl` radians per
// joint. The left hand mirrors x.
Joints21 syntheticHand(bool right, double curl, Vec3 offset) {
    Joints21 j{};
    const double side = right ? 1 : -1;
    j[0] = {0, 0, 0};
    // Thumb toward the thumb side (-x for a right hand, palm down) and forward.
    Vec3 thumb{-0.025 * side, -0.005, -0.03};
    j[1] = thumb;
    for (int k = 2; k <= 4; ++k) {
        const double a = 0.6 + curl * 0.5 * (k - 1);
        thumb = add(thumb, {-0.012 * side * std::cos(a), -0.004 * k, -0.03 * std::cos(a * 0.4)});
        j[size_t(k)] = thumb;
    }
    const double xs[4] = {-0.022, -0.002, 0.016, 0.032}, lengths[4] = {0.042, 0.046, 0.043, 0.034};
    for (int f = 0; f < 4; ++f) {
        Vec3 p{xs[f] * side, 0, -0.09 + 0.004 * f * f};
        j[size_t(5 + 4 * f)] = p;
        double pitch = 0;
        for (int k = 1; k < 4; ++k) {
            pitch += curl;
            const double len = lengths[f] * (k == 1 ? 1.0 : k == 2 ? 0.62 : 0.5);
            p = add(p, {0, -len * std::sin(pitch), -len * std::cos(pitch)});
            j[size_t(5 + 4 * f + k)] = p;
        }
    }
    for (auto& p : j) p = add(p, offset);
    return j;
}

Pose randomRigid(unsigned seed) {
    std::srand(seed);
    auto r = [] { return double(std::rand()) / RAND_MAX * 2 - 1; };
    Quat q{r(), r(), r(), r()};
    const double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    q = {q.x / n, q.y / n, q.z / n, q.w / n};
    return {matFromQuat(q), {r(), r() + 1.5, r()}};
}

void checkFrames(const std::array<Pose, 26>& xr, bool right, Vec3 dorsal_expected) {
    for (int j = 0; j < 26; ++j) {
        const Mat3& m = xr[size_t(j)].rotation;
        const double det = dot(cross(m.x, m.y), m.z);
        expect(std::abs(det - 1) < 1e-9, "joint frame is a rotation", det);
        expect(std::abs(dot(m.x, m.y)) < 1e-9 && std::abs(dot(m.y, m.z)) < 1e-9, "joint frame orthogonal");
    }
    // -Z points from each non-tip joint to its child.
    for (int j = 2; j < 26; ++j) {
        const bool tip = j == 5 || (j >= 10 && (j - 10) % 5 == 0);
        if (tip) continue;
        const Vec3 bone = normalized(sub(xr[size_t(j + 1)].position, xr[size_t(j)].position), {0, 0, 0});
        const double along = dot(scale(xr[size_t(j)].rotation.z, -1), bone);
        expect(std::abs(along - 1) < 1e-9, "-Z points at the child joint", along);
    }
    const double dorsal = dot(xr[0].rotation.y, dorsal_expected);
    expect(dorsal > 0.95, right ? "right palm +Y is dorsal" : "left palm +Y is dorsal", dorsal);
    // Fingers keep +X on the palm's lateral axis, projected off the bone.
    for (int j = 6; j < 26; ++j) {
        const Mat3& m = xr[size_t(j)].rotation;
        const Vec3 lateral = xr[0].rotation.x;
        const Vec3 projected = normalized(sub(lateral, scale(m.z, dot(lateral, m.z))), {0, 0, 0});
        const double along = dot(m.x, projected);
        expect(along > 1 - 1e-9, "finger +X is the palm lateral axis off the bone", along);
    }
}
}  // namespace

int main() {
    for (const bool right : {true, false}) {
        for (const double curl : {0.0, 0.35, 0.8, 1.4}) {
            for (unsigned seed : {1u, 2u, 3u}) {
                const Pose world = randomRigid(seed + (right ? 10 : 20));
                Joints21 local = syntheticHand(right, curl, {0, 0, 0}), mp{};
                for (size_t i = 0; i < mp.size(); ++i) mp[i] = world.apply(local[i]);
                const auto xr = xrJointsFrom21(mp, right);
                // Palm down in the hand's own frame: dorsal is +y there.
                checkFrames(xr, right, world.rotation.apply({0, 1, 0}));

                // Positions survive 21 -> 26 -> 21.
                std::array<Vec3, 26> positions{};
                for (size_t i = 0; i < positions.size(); ++i) positions[i] = xr[i].position;
                const Joints21 back = joints21FromXr(positions);
                double worst = 0;
                for (size_t i = 0; i < mp.size(); ++i) worst = std::max(worst, norm(sub(back[i], mp[i])));
                expect(worst < 1e-12, "21 -> 26 -> 21 positions", worst);

                // SteamVR bones match ALVR's quaternion conversion.
                const SteamVrSkeleton skeleton = steamVrSkeletonFromXr(xr, right);
                const auto alvr = alvrSkeleton(xr, right);
                double worst_q = 0, worst_p = 0;
                for (int b = 0; b < kSteamVrBones; ++b) {
                    worst_q = std::max(worst_q, quatDistance(toQ(skeleton.bones[size_t(b)].rotation), alvr[size_t(b)].o));
                    worst_p = std::max(worst_p, norm(sub(skeleton.bones[size_t(b)].position, alvr[size_t(b)].p)));
                }
                expect(worst_q < 1e-12, "bone rotations match ALVR", worst_q);
                expect(worst_p < 1e-12, "bone positions match ALVR", worst_p);
                expect(norm(sub(skeleton.device.position, xr[0].position)) < 1e-12, "device pose is the palm");

                // And the skeleton composes back to the same OpenXR joints.
                const auto again = xrFromSteamVrSkeleton(skeleton, right);
                double worst_r = 0, worst_t = 0;
                for (int j = 0; j < kXrJoints; ++j) {
                    worst_t = std::max(worst_t, norm(sub(again[size_t(j)].position, xr[size_t(j)].position)));
                    worst_r = std::max(worst_r, quatDistance(toQ(again[size_t(j)].rotation), toQ(xr[size_t(j)].rotation)));
                }
                expect(worst_t < 1e-12, "skeleton -> OpenXR positions", worst_t);
                expect(worst_r < 1e-12, "skeleton -> OpenXR rotations", worst_r);
            }
        }
    }
    // A mirrored left hand gives mirrored positions.
    {
        const auto r = xrJointsFrom21(syntheticHand(true, 0.5, {0.1, 0, -0.4}), true);
        const auto l = xrJointsFrom21(syntheticHand(false, 0.5, {-0.1, 0, -0.4}), false);
        double worst = 0;
        for (int j = 0; j < kXrJoints; ++j) {
            const Vec3 a = r[size_t(j)].position, b = l[size_t(j)].position;
            worst = std::max(worst, norm(sub(a, {-b[0], b[1], b[2]})));
        }
        expect(worst < 1e-12, "left hand mirrors right", worst);
    }
    // Quaternion helpers round-trip.
    for (unsigned seed = 0; seed < 20; ++seed) {
        const Mat3 m = randomRigid(seed).rotation;
        const Mat3 back = matFromQuat(quatFromMat(m));
        const double d = norm(sub(back.x, m.x)) + norm(sub(back.y, m.y)) + norm(sub(back.z, m.z));
        expect(d < 1e-12, "quaternion round trip", d);
    }
    if (failures) {
        std::printf("%d failures\n", failures);
        return 1;
    }
    std::printf("openxr_hand_joints: all checks passed\n");
    return 0;
}
