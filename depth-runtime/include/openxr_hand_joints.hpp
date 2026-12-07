#pragma once
// Hand joint conversions between the NIR tracker's 21 MediaPipe-order joints, the 26 XR_EXT_hand_tracking joints
// and SteamVR's 31-bone hand skeleton. Header-only and free of OpenXR/OpenVR includes, so host tests can check it.
//
// SteamVR's OpenXR runtime builds XR_EXT_hand_tracking joints from a hand-role controller's /input/skeleton
// component. The bone frames follow ALVR's OpenXR -> SteamVR conversion (alvr/server_openvr/src/tracking.rs,
// https://github.com/alvr-org/ALVR, MIT): the device pose is the palm, bone 0 is identity, and every SteamVR bone
// frame is the OpenXR joint frame times a fixed per-hand rotation (the wrist bone has one more fixed rotation).
// Written here as rotation matrices rather than ALVR's quaternion swizzles; test_openxr_hand_joints checks that the
// two agree.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace openxr_hand_joints {

using Vec3 = std::array<double, 3>;
using Joints21 = std::array<Vec3, 21>;

inline Vec3 add(Vec3 a, Vec3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline Vec3 sub(Vec3 a, Vec3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 scale(Vec3 a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline double dot(Vec3 a, Vec3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double norm(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 lerp(Vec3 a, Vec3 b, double t) { return add(a, scale(sub(b, a), t)); }

// Rotation matrix stored by column: x, y, z are the rotated basis vectors.
struct Mat3 {
    Vec3 x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
    Vec3 apply(Vec3 v) const { return add(add(scale(x, v[0]), scale(y, v[1])), scale(z, v[2])); }
    Mat3 operator*(const Mat3& o) const { return {apply(o.x), apply(o.y), apply(o.z)}; }
    Mat3 transpose() const { return {{x[0], y[0], z[0]}, {x[1], y[1], z[1]}, {x[2], y[2], z[2]}}; }
};

// Unit quaternion, x y z w.
struct Quat {
    double x = 0, y = 0, z = 0, w = 1;
};

inline Quat quatFromMat(const Mat3& m) {
    // m(r,c): row r of column c.
    const double m00 = m.x[0], m11 = m.y[1], m22 = m.z[2];
    const double m01 = m.y[0], m02 = m.z[0], m10 = m.x[1], m12 = m.z[1], m20 = m.x[2], m21 = m.y[2];
    Quat q;
    const double trace = m00 + m11 + m22;
    if (trace > 0) {
        const double s = std::sqrt(trace + 1.0) * 2;
        q = {(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s};
    } else if (m00 > m11 && m00 > m22) {
        const double s = std::sqrt(1.0 + m00 - m11 - m22) * 2;
        q = {0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s};
    } else if (m11 > m22) {
        const double s = std::sqrt(1.0 + m11 - m00 - m22) * 2;
        q = {(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s};
    } else {
        const double s = std::sqrt(1.0 + m22 - m00 - m11) * 2;
        q = {(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s};
    }
    const double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    q = {q.x / n, q.y / n, q.z / n, q.w / n};
    if (q.w < 0) q = {-q.x, -q.y, -q.z, -q.w};
    return q;
}

inline Mat3 matFromQuat(const Quat& q) {
    const double x = q.x, y = q.y, z = q.z, w = q.w;
    return {{1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)},
            {2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)},
            {2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)}};
}

struct Pose {
    Mat3 rotation;
    Vec3 position{};
    Vec3 apply(Vec3 v) const { return add(rotation.apply(v), position); }
    Pose operator*(const Pose& o) const { return {rotation * o.rotation, apply(o.position)}; }
    Pose inverse() const {
        const Mat3 t = rotation.transpose();
        return {t, scale(t.apply(position), -1)};
    }
};

// XR_EXT_hand_tracking joint indices.
enum XrJoint : int {
    Palm = 0, Wrist = 1,
    ThumbMetacarpal = 2, ThumbProximal = 3, ThumbDistal = 4, ThumbTip = 5,
    IndexMetacarpal = 6, IndexProximal = 7, IndexIntermediate = 8, IndexDistal = 9, IndexTip = 10,
    MiddleMetacarpal = 11, LittleMetacarpal = 21, LittleTip = 25,
};
constexpr int kXrJoints = 26;
constexpr int kSteamVrBones = 31;

// Where the index/middle/ring/little metacarpal (carpometacarpal) joint sits on the wrist -> MCP segment. The tracker
// has no carpometacarpal joints; these are anatomical estimates (metacarpal length over wrist-to-knuckle distance).
constexpr std::array<double, 4> kMetacarpalBase{0.30, 0.30, 0.33, 0.36};

// Joint radii in metres (XR_EXT_hand_tracking reports one per joint; SteamVR keeps its own).
inline double defaultRadius(int joint) {
    if (joint == Palm || joint == Wrist) return 0.016;
    const bool tip = joint == ThumbTip || (joint >= IndexTip && (joint - IndexTip) % 5 == 0);
    return tip ? 0.0065 : 0.0085;
}

inline Vec3 normalized(Vec3 v, Vec3 fallback) {
    const double n = norm(v);
    return n > 1e-9 ? scale(v, 1 / n) : fallback;
}

// Some unit vector perpendicular to unit z.
inline Vec3 perpendicular(Vec3 z) {
    return normalized(cross(z, std::abs(z[0]) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0}), {1, 0, 0});
}

// Frame with -Z along `forward` and the given reference: either +X (lateral) or +Y (dorsal) is kept as close to it as
// possible. Right-handed, X = Y x Z.
inline Mat3 frameFromForwardLateral(Vec3 forward, Vec3 lateral) {
    const Vec3 z = normalized(scale(forward, -1), {0, 0, 1});
    Vec3 x = sub(lateral, scale(z, dot(lateral, z)));
    x = normalized(x, perpendicular(z));
    return {x, cross(z, x), z};
}
inline Mat3 frameFromForwardDorsal(Vec3 forward, Vec3 dorsal) {
    const Vec3 z = normalized(scale(forward, -1), {0, 0, 1});
    Vec3 y = sub(dorsal, scale(z, dot(dorsal, z)));
    y = normalized(y, perpendicular(z));
    return {cross(y, z), y, z};
}

// 21 MediaPipe-order joints (wrist, thumb CMC/MCP/IP/tip, then MCP/PIP/DIP/tip per finger) in any right-handed metric
// frame -> 26 OpenXR joint poses in the same frame. OpenXR's convention: -Z points from a joint to its child (tips
// use their parent's direction), +Y out of the back of the hand, X = Y x Z.
inline std::array<Pose, kXrJoints> xrJointsFrom21(const Joints21& mp, bool right) {
    std::array<Pose, kXrJoints> xr{};
    xr[Wrist].position = mp[0];
    for (int k = 0; k < 4; ++k) xr[ThumbMetacarpal + k].position = mp[1 + k];
    for (int f = 0; f < 4; ++f) {
        const int base = IndexMetacarpal + 5 * f, knuckle = 5 + 4 * f;
        xr[base].position = lerp(mp[0], mp[knuckle], kMetacarpalBase[size_t(f)]);
        for (int k = 0; k < 4; ++k) xr[base + 1 + k].position = mp[knuckle + k];
    }
    // The palm joint is the centre of the middle metacarpal.
    xr[Palm].position = lerp(xr[MiddleMetacarpal].position, mp[9], 0.5);

    // Palm frame: forward along wrist -> middle MCP, dorsal from the index and little knuckles.
    const Vec3 forward = normalized(sub(mp[9], mp[0]), {0, 0, -1});
    const Vec3 to_index = sub(mp[5], mp[0]), to_little = sub(mp[17], mp[0]);
    const Vec3 dorsal = normalized(right ? cross(to_little, to_index) : cross(to_index, to_little), {0, 1, 0});
    const Mat3 palm = frameFromForwardDorsal(forward, dorsal);
    xr[Palm].rotation = palm;
    xr[Wrist].rotation = palm;
    // Fingers flex about the palm's lateral axis, so keep +X on it: a curled finger stays well defined.
    const Vec3 lateral = palm.x;
    // The thumb nail faces roughly between the back of the hand and the thumb side.
    const Vec3 thumb_side = right ? scale(palm.x, -1) : palm.x;
    const Vec3 thumb_dorsal = normalized(add(palm.y, thumb_side), palm.y);
    for (int j = ThumbMetacarpal; j < kXrJoints; ++j) {
        const bool tip = j == ThumbTip || (j >= IndexTip && (j - IndexTip) % 5 == 0);
        const int from = tip ? j - 1 : j, to = tip ? j : j + 1;
        const Vec3 bone = sub(xr[size_t(to)].position, xr[size_t(from)].position);
        xr[size_t(j)].rotation = j <= ThumbTip ? frameFromForwardDorsal(bone, thumb_dorsal)
                                               : frameFromForwardLateral(bone, lateral);
    }
    return xr;
}

// ---- SteamVR skeleton ----
// Bone order: 0 root, 1 wrist, 2-5 thumb (metacarpal..tip), 6-10 index, 11-15 middle, 16-20 ring, 21-25 little,
// 26-30 aux (one per finger, parented to the root). Bones 1-25 match OpenXR joints 1-25.

struct SkeletonBasis {
    Mat3 finger;  // SteamVR bone frame = OpenXR joint frame * finger
    Mat3 wrist;   // SteamVR wrist bone frame = OpenXR wrist frame * wrist
    Mat3 aux;     // aux bone frame = OpenXR distal joint frame * wrist * aux
};

inline Mat3 rotX(double a) { const double c = std::cos(a), s = std::sin(a); return {{1, 0, 0}, {0, c, s}, {0, -s, c}}; }
inline Mat3 rotY(double a) { const double c = std::cos(a), s = std::sin(a); return {{c, 0, -s}, {0, 1, 0}, {s, 0, c}}; }
inline Mat3 rotZ(double a) { const double c = std::cos(a), s = std::sin(a); return {{c, s, 0}, {-s, c, 0}, {0, 0, 1}}; }

inline SkeletonBasis skeletonBasis(bool right) {
    constexpr double half_pi = 1.5707963267948966;
    // ALVR's local_pose swizzles are conjugation by C: right (x,y,z) -> (z,y,-x), left (x,y,z) -> (-z,-y,-x).
    // SteamVR bone = OpenXR joint * C^T.
    const Mat3 c = right ? Mat3{{0, 0, -1}, {0, 1, 0}, {1, 0, 0}} : Mat3{{0, 0, -1}, {0, -1, 0}, {-1, 0, 0}};
    // ALVR's wrist correction, XZY(pi, +-pi/2, 0) = Rx(pi) Rz(+-pi/2); equals YXZ(-pi/2, pi/2, 0) * C^T.
    const Mat3 wrist = rotX(2 * half_pi) * rotZ(right ? half_pi : -half_pi);
    // ALVR's aux correction: YXZ(-pi/2, pi/2, 0) left, YXZ(pi/2, -pi/2, 0) right.
    const Mat3 aux = right ? rotY(half_pi) * rotX(-half_pi) : rotY(-half_pi) * rotX(half_pi);
    return {c.transpose(), wrist, aux};
}

inline int steamVrParent(int bone) {
    if (bone <= 0) return -1;
    if (bone == 1 || bone >= 26) return 0;  // wrist and aux bones hang off the root
    // First bone of each chain hangs off the wrist.
    if (bone == ThumbMetacarpal || (bone >= IndexMetacarpal && (bone - IndexMetacarpal) % 5 == 0)) return 1;
    return bone - 1;
}
constexpr std::array<int, 5> kAuxJoint{ThumbDistal, 9, 14, 19, 24};

struct SteamVrSkeleton {
    Pose device;                              // palm pose for DriverPose_t
    std::array<Pose, kSteamVrBones> bones{};  // parent-relative, bone 0 identity
};

// World-space OpenXR joints -> device pose and parent-relative SteamVR bones.
inline SteamVrSkeleton steamVrSkeletonFromXr(const std::array<Pose, kXrJoints>& xr, bool right) {
    const SkeletonBasis basis = skeletonBasis(right);
    std::array<Pose, kSteamVrBones> world{};
    world[0] = xr[Palm];
    world[1] = {xr[Wrist].rotation * basis.wrist, xr[Wrist].position};
    for (int j = ThumbMetacarpal; j < kXrJoints; ++j)
        world[size_t(j)] = {xr[size_t(j)].rotation * basis.finger, xr[size_t(j)].position};
    for (int a = 0; a < 5; ++a) {
        const Pose& joint = xr[size_t(kAuxJoint[size_t(a)])];
        world[size_t(26 + a)] = {joint.rotation * basis.wrist * basis.aux, joint.position};
    }
    SteamVrSkeleton out;
    out.device = world[0];
    out.bones[0] = Pose{};
    for (int b = 1; b < kSteamVrBones; ++b)
        out.bones[size_t(b)] = world[size_t(steamVrParent(b))].inverse() * world[size_t(b)];
    return out;
}

// Inverse of steamVrSkeletonFromXr for joints 0-25: what an OpenXR runtime using the same convention reports.
inline std::array<Pose, kXrJoints> xrFromSteamVrSkeleton(const SteamVrSkeleton& s, bool right) {
    const SkeletonBasis basis = skeletonBasis(right);
    std::array<Pose, kSteamVrBones> world{};
    world[0] = s.device * s.bones[0];
    for (int b = 1; b < kSteamVrBones; ++b) world[size_t(b)] = world[size_t(steamVrParent(b))] * s.bones[size_t(b)];
    std::array<Pose, kXrJoints> xr{};
    xr[Palm] = world[0];
    xr[Wrist] = {world[1].rotation * basis.wrist.transpose(), world[1].position};
    for (int j = ThumbMetacarpal; j < kXrJoints; ++j)
        xr[size_t(j)] = {world[size_t(j)].rotation * basis.finger.transpose(), world[size_t(j)].position};
    return xr;
}

// 26 OpenXR joints -> 21 MediaPipe-order joints (drops the palm and the four finger metacarpals).
inline Joints21 joints21FromXr(const std::array<Vec3, kXrJoints>& xr) {
    Joints21 out{};
    out[0] = xr[Wrist];
    for (int k = 0; k < 4; ++k) out[size_t(1 + k)] = xr[size_t(ThumbMetacarpal + k)];
    for (int f = 0; f < 4; ++f)
        for (int k = 0; k < 4; ++k) out[size_t(5 + 4 * f + k)] = xr[size_t(IndexMetacarpal + 5 * f + 1 + k)];
    return out;
}

}  // namespace openxr_hand_joints
