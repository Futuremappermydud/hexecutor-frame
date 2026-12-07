#pragma once

#include "hand_collision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hand_mesh {

using Vec3 = std::array<float, 3>;
using Joints21 = std::array<Vec3, 21>;

// 16-bone hand hierarchy matching MediaPipe/NIR 21 joints (and MANO's 16 skinning joints
// after standard joint-index remapping):
//   0: Palm (root at Wrist 0)
//   1..3:   Thumb  (1->2, 2->3, 3->4)
//   4..6:   Index  (5->6, 6->7, 7->8)
//   7..9:   Middle (9->10, 10->11, 11->12)
//   10..12: Ring   (13->14, 14->15, 15->16)
//   13..15: Pinky  (17->18, 18->19, 19->20)
inline constexpr int kBoneCount = 16;
inline constexpr int kBoneJoints[kBoneCount][2] = {
    {0, 9},
    {1, 2}, {2, 3}, {3, 4},
    {5, 6}, {6, 7}, {7, 8},
    {9, 10}, {10, 11}, {11, 12},
    {13, 14}, {14, 15}, {15, 16},
    {17, 18}, {18, 19}, {19, 20},
};

struct HandMeshTemplate {
    bool is_right = false;
    bool from_mano = false;
    Joints21 rest_joints{};
    std::vector<Vec3> rest_vertices;
    std::vector<std::array<uint8_t, 4>> bone_indices;
    std::vector<std::array<float, 4>> bone_weights;
    std::vector<uint32_t> indices;  // CCW outward triangles
    // Optional MANO pose blendshapes: num_verts * 3 * 135 floats, indexed as
    // ((v * 3 + axis) * 135 + feat), where feat = (bone-1)*9 + row*3 + col for bones 1..15.
    std::vector<float> posedirs;
};

struct SkinnedHandMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
};

namespace detail {

inline Vec3 add(Vec3 a, Vec3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline Vec3 sub(Vec3 a, Vec3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 mul(Vec3 a, float s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline float dot(Vec3 a, Vec3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline float length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 lerp(Vec3 a, Vec3 b, float t) { return add(mul(a, 1.0f - t), mul(b, t)); }
inline Vec3 normalize(Vec3 a, Vec3 fallback = {1, 0, 0}) {
    const float n = length(a);
    return (n > 1e-7f && std::isfinite(n)) ? mul(a, 1.0f / n) : fallback;
}

// Column-major 3x3 rotation matrix.
struct Mat3 {
    Vec3 c0{1, 0, 0}, c1{0, 1, 0}, c2{0, 0, 1};

    Vec3 apply(Vec3 v) const {
        return add(add(mul(c0, v[0]), mul(c1, v[1])), mul(c2, v[2]));
    }
    Vec3 applyT(Vec3 v) const {
        return {dot(c0, v), dot(c1, v), dot(c2, v)};
    }
    Mat3 transpose() const {
        return {{c0[0], c1[0], c2[0]}, {c0[1], c1[1], c2[1]}, {c0[2], c1[2], c2[2]}};
    }
    Mat3 operator*(const Mat3& o) const {
        return {apply(o.c0), apply(o.c1), apply(o.c2)};
    }
};

struct Quat {
    float x = 0, y = 0, z = 0, w = 1;
};

inline Quat quatFromMat3(const Mat3& m) {
    const float tr = m.c0[0] + m.c1[1] + m.c2[2];
    Quat q;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m.c1[2] - m.c2[1]) / s;
        q.y = (m.c2[0] - m.c0[2]) / s;
        q.z = (m.c0[1] - m.c1[0]) / s;
    } else if (m.c0[0] > m.c1[1] && m.c0[0] > m.c2[2]) {
        const float s = std::sqrt(1.0f + m.c0[0] - m.c1[1] - m.c2[2]) * 2.0f;
        q.w = (m.c1[2] - m.c2[1]) / s;
        q.x = 0.25f * s;
        q.y = (m.c1[0] + m.c0[1]) / s;
        q.z = (m.c2[0] + m.c0[2]) / s;
    } else if (m.c1[1] > m.c2[2]) {
        const float s = std::sqrt(1.0f + m.c1[1] - m.c0[0] - m.c2[2]) * 2.0f;
        q.w = (m.c2[0] - m.c0[2]) / s;
        q.x = (m.c1[0] + m.c0[1]) / s;
        q.y = 0.25f * s;
        q.z = (m.c2[1] + m.c1[2]) / s;
    } else {
        const float s = std::sqrt(1.0f + m.c2[2] - m.c0[0] - m.c1[1]) * 2.0f;
        q.w = (m.c0[1] - m.c1[0]) / s;
        q.x = (m.c2[0] + m.c0[2]) / s;
        q.y = (m.c2[1] + m.c1[2]) / s;
        q.z = 0.25f * s;
    }
    const float n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (n > 1e-7f) {
        q.x /= n; q.y /= n; q.z /= n; q.w /= n;
    } else {
        q = {0, 0, 0, 1};
    }
    return q;
}

inline Mat3 mat3FromAxisAngle(Vec3 axis, float angle) {
    const Vec3 a = normalize(axis, {0, 1, 0});
    const float c = std::cos(angle), s = std::sin(angle), t = 1.0f - c;
    const float x = a[0], y = a[1], z = a[2];
    return {
        {c + x * x * t, y * x * t + z * s, z * x * t - y * s},
        {x * y * t - z * s, c + y * y * t, z * y * t + x * s},
        {x * z * t + y * s, y * z * t - x * s, c + z * z * t},
    };
}

// Shortest-arc rotation taking unit vector `from` to unit vector `to` (twist-free).
inline Mat3 rotationFromTo(Vec3 from, Vec3 to, Vec3 fallback_axis) {
    const Vec3 a = normalize(from, {1, 0, 0});
    const Vec3 b = normalize(to, a);
    const float d = std::clamp(dot(a, b), -1.0f, 1.0f);
    if (d > 0.99999f) return {};
    if (d < -0.99999f) {
        Vec3 ax = sub(fallback_axis, mul(a, dot(fallback_axis, a)));
        if (length(ax) < 1e-4f) {
            const Vec3 h = std::abs(a[0]) < 0.9f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
            ax = cross(a, h);
        }
        return mat3FromAxisAngle(ax, 3.14159265358979323846f);
    }
    const Vec3 v = cross(a, b);
    const float s = length(v);
    if (s < 1e-7f) return {};
    return mat3FromAxisAngle(mul(v, 1.0f / s), std::atan2(s, d));
}

inline Vec3 quatRotate(const Quat& q, Vec3 v) {
    const Vec3 u{q.x, q.y, q.z};
    const Vec3 t = mul(cross(u, v), 2.0f);
    return add(add(v, mul(t, q.w)), cross(u, t));
}

struct DualQuat {
    Quat r{0, 0, 0, 1};
    Quat d{0, 0, 0, 0};
};

inline DualQuat dualQuatFromRigid(const Quat& q, Vec3 t) {
    // qd = 0.5 * (t, 0) * q
    const Vec3 qv{q.x, q.y, q.z};
    const Vec3 dxyz = mul(add(mul(t, q.w), cross(t, qv)), 0.5f);
    const float dw = -0.5f * dot(t, qv);
    return {q, {dxyz[0], dxyz[1], dxyz[2], dw}};
}

inline Vec3 dualQuatTransformPoint(const DualQuat& dq, Vec3 p) {
    // t = 2 * (d * conj(r)).xyz
    const Vec3 rv{dq.r.x, dq.r.y, dq.r.z};
    const Vec3 dv{dq.d.x, dq.d.y, dq.d.z};
    const Vec3 t = mul(add(add(mul(rv, -dq.d.w), mul(dv, dq.r.w)), cross(rv, dv)), 2.0f);
    return add(quatRotate(dq.r, p), t);
}

// Right-handed canonical palm basis (det = +1) for both left and right hands:
//   c0 = distal (wrist -> middle MCP)
//   c1 = ulnar (left hand) or radial (right hand)
//   c2 = dorsal (back of hand outward normal)
inline Mat3 canonicalPalmBasis(const Joints21& j, bool is_right) {
    const Vec3 c0 = normalize(sub(j[9], j[0]), {1, 0, 0});
    const Vec3 raw_u = sub(j[17], j[5]);
    const Vec3 ortho_u = sub(raw_u, mul(c0, dot(raw_u, c0)));
    const Vec3 h = std::abs(c0[0]) < 0.9f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    const Vec3 ulnar = normalize(ortho_u, normalize(cross(c0, h), {0, 1, 0}));
    const Vec3 c1 = is_right ? mul(ulnar, -1.0f) : ulnar;
    const Vec3 c2 = normalize(cross(c0, c1), {0, 0, 1});
    return {c0, c1, c2};
}

// Dense 16-bone weight vector used during Catmull-Clark cage construction & subdivision.
using WeightVec = std::array<float, kBoneCount>;

inline WeightVec makeWeights(std::initializer_list<std::pair<int, float>> pairs) {
    WeightVec w{};
    float sum = 0.0f;
    for (const auto& kv : pairs) {
        if (kv.first >= 0 && kv.first < kBoneCount && kv.second > 0.0f) {
            w[kv.first] += kv.second;
            sum += kv.second;
        }
    }
    if (sum > 0.0f) {
        for (float& v : w) v /= sum;
    } else {
        w[0] = 1.0f;
    }
    return w;
}

inline WeightVec addW(const WeightVec& a, const WeightVec& b) {
    WeightVec out{};
    for (int i = 0; i < kBoneCount; ++i) out[i] = a[i] + b[i];
    return out;
}

inline WeightVec mulW(const WeightVec& a, float s) {
    WeightVec out{};
    for (int i = 0; i < kBoneCount; ++i) out[i] = a[i] * s;
    return out;
}

struct QuadCage {
    std::vector<Vec3> verts;
    std::vector<WeightVec> weights;
    std::vector<std::array<uint32_t, 4>> quads;

    uint32_t addVertex(Vec3 p, const WeightVec& w) {
        const uint32_t idx = uint32_t(verts.size());
        verts.push_back(p);
        weights.push_back(w);
        return idx;
    }
    void addQuad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        quads.push_back({a, b, c, d});
    }
};

// One pass of standard closed-manifold Catmull-Clark subdivision, interpolating
// both 3D positions and 16-bone skinning weights with identical stencils.
inline QuadCage subdivideCatmullClark(const QuadCage& in) {
    const size_t nv = in.verts.size();
    const size_t nf = in.quads.size();

    // 1. Face points.
    std::vector<Vec3> f_pos(nf);
    std::vector<WeightVec> f_w(nf);
    for (size_t fi = 0; fi < nf; ++fi) {
        Vec3 p{};
        WeightVec w{};
        for (int k = 0; k < 4; ++k) {
            p = add(p, in.verts[in.quads[fi][k]]);
            w = addW(w, in.weights[in.quads[fi][k]]);
        }
        f_pos[fi] = mul(p, 0.25f);
        f_w[fi] = mulW(w, 0.25f);
    }

    // 2. Undirected edges -> adjacent faces and edge points.
    struct EdgeRec {
        uint32_t v0 = 0, v1 = 0;
        uint32_t f0 = UINT32_MAX, f1 = UINT32_MAX;
        uint32_t edge_vert = UINT32_MAX;
    };
    std::map<std::pair<uint32_t, uint32_t>, size_t> edge_map;
    std::vector<EdgeRec> edges;
    edges.reserve(nf * 2);

    auto get_edge = [&](uint32_t a, uint32_t b, uint32_t fi) -> size_t {
        const auto key = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
        auto it = edge_map.find(key);
        if (it == edge_map.end()) {
            const size_t idx = edges.size();
            edge_map.emplace(key, idx);
            edges.push_back({key.first, key.second, fi, UINT32_MAX, UINT32_MAX});
            return idx;
        }
        if (edges[it->second].f1 == UINT32_MAX) edges[it->second].f1 = fi;
        return it->second;
    };

    std::vector<std::array<size_t, 4>> quad_edges(nf);
    std::vector<std::vector<uint32_t>> vert_faces(nv);
    std::vector<std::vector<size_t>> vert_edges(nv);

    for (size_t fi = 0; fi < nf; ++fi) {
        const auto& q = in.quads[fi];
        for (int k = 0; k < 4; ++k) {
            vert_faces[q[k]].push_back(uint32_t(fi));
            quad_edges[fi][k] = get_edge(q[k], q[(k + 1) % 4], uint32_t(fi));
        }
    }
    for (size_t ei = 0; ei < edges.size(); ++ei) {
        vert_edges[edges[ei].v0].push_back(ei);
        vert_edges[edges[ei].v1].push_back(ei);
    }

    QuadCage out;
    out.verts.resize(nv + nf + edges.size());
    out.weights.resize(nv + nf + edges.size());

    // 3. Updated original vertices: (F_avg + 2 * R_avg + (n - 3) * V) / n.
    for (size_t vi = 0; vi < nv; ++vi) {
        const size_t n = vert_faces[vi].size();
        if (n < 3 || vert_edges[vi].size() != n) {
            out.verts[vi] = in.verts[vi];
            out.weights[vi] = in.weights[vi];
            continue;
        }
        Vec3 f_avg{};
        WeightVec fw_avg{};
        for (uint32_t fi : vert_faces[vi]) {
            f_avg = add(f_avg, f_pos[fi]);
            fw_avg = addW(fw_avg, f_w[fi]);
        }
        f_avg = mul(f_avg, 1.0f / float(n));
        fw_avg = mulW(fw_avg, 1.0f / float(n));

        Vec3 r_avg{};
        WeightVec rw_avg{};
        for (size_t ei : vert_edges[vi]) {
            const auto& e = edges[ei];
            r_avg = add(r_avg, mul(add(in.verts[e.v0], in.verts[e.v1]), 0.5f));
            rw_avg = addW(rw_avg, mulW(addW(in.weights[e.v0], in.weights[e.v1]), 0.5f));
        }
        r_avg = mul(r_avg, 1.0f / float(n));
        rw_avg = mulW(rw_avg, 1.0f / float(n));

        const float inv_n = 1.0f / float(n);
        out.verts[vi] = mul(add(add(f_avg, mul(r_avg, 2.0f)), mul(in.verts[vi], float(n) - 3.0f)), inv_n);
        out.weights[vi] = mulW(addW(addW(fw_avg, mulW(rw_avg, 2.0f)), mulW(in.weights[vi], float(n) - 3.0f)), inv_n);
    }

    // 4. Face vertices.
    for (size_t fi = 0; fi < nf; ++fi) {
        out.verts[nv + fi] = f_pos[fi];
        out.weights[nv + fi] = f_w[fi];
    }

    // 5. Edge vertices.
    for (size_t ei = 0; ei < edges.size(); ++ei) {
        auto& e = edges[ei];
        e.edge_vert = uint32_t(nv + nf + ei);
        if (e.f1 != UINT32_MAX) {
            out.verts[e.edge_vert] =
                mul(add(add(in.verts[e.v0], in.verts[e.v1]), add(f_pos[e.f0], f_pos[e.f1])), 0.25f);
            out.weights[e.edge_vert] =
                mulW(addW(addW(in.weights[e.v0], in.weights[e.v1]), addW(f_w[e.f0], f_w[e.f1])), 0.25f);
        } else {
            out.verts[e.edge_vert] = mul(add(in.verts[e.v0], in.verts[e.v1]), 0.5f);
            out.weights[e.edge_vert] = mulW(addW(in.weights[e.v0], in.weights[e.v1]), 0.5f);
        }
    }

    // 6. Four child quads per parent quad, preserving exact CCW winding.
    out.quads.reserve(nf * 4);
    for (size_t fi = 0; fi < nf; ++fi) {
        const auto& q = in.quads[fi];
        const uint32_t fv = uint32_t(nv + fi);
        const uint32_t e0 = edges[quad_edges[fi][0]].edge_vert;
        const uint32_t e1 = edges[quad_edges[fi][1]].edge_vert;
        const uint32_t e2 = edges[quad_edges[fi][2]].edge_vert;
        const uint32_t e3 = edges[quad_edges[fi][3]].edge_vert;
        out.addQuad(q[0], e0, fv, e3);
        out.addQuad(e0, q[1], e1, fv);
        out.addQuad(fv, e1, q[2], e2);
        out.addQuad(e3, fv, e2, q[3]);
    }
    return out;
}

inline void compressTop4Weights(const WeightVec& w, std::array<uint8_t, 4>& out_idx,
                                std::array<float, 4>& out_w) {
    std::array<std::pair<float, uint8_t>, kBoneCount> pairs{};
    for (int i = 0; i < kBoneCount; ++i) pairs[i] = {std::max(0.0f, w[i]), uint8_t(i)};
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float sum = 0.0f;
    for (int k = 0; k < 4; ++k) {
        out_idx[k] = pairs[k].second;
        out_w[k] = pairs[k].first;
        sum += pairs[k].first;
    }
    if (sum > 1e-7f) {
        for (int k = 0; k < 4; ++k) out_w[k] /= sum;
    } else {
        out_idx = {0, 0, 0, 0};
        out_w = {1.0f, 0.0f, 0.0f, 0.0f};
    }
}

// Canonical unit-scale LEFT hand rest joints (+X distal, +Y ulnar/pinky, +Z dorsal).
inline Joints21 canonicalLeftRestJoints() {
    return {{
        {0.000f,  0.000f,  0.000f},  // 0  Wrist
        {0.020f, -0.024f, -0.011f},  // 1  Thumb CMC
        {0.044f, -0.044f, -0.015f},  // 2  Thumb MCP
        {0.068f, -0.060f, -0.018f},  // 3  Thumb IP
        {0.088f, -0.072f, -0.020f},  // 4  Thumb TIP
        {0.086f, -0.023f, -0.002f},  // 5  Index MCP
        {0.124f, -0.025f, -0.002f},  // 6  Index PIP
        {0.148f, -0.026f, -0.002f},  // 7  Index DIP
        {0.168f, -0.027f, -0.002f},  // 8  Index TIP
        {0.090f,  0.000f,  0.000f},  // 9  Middle MCP
        {0.132f,  0.000f,  0.000f},  // 10 Middle PIP
        {0.158f,  0.000f,  0.000f},  // 11 Middle DIP
        {0.179f,  0.000f,  0.000f},  // 12 Middle TIP
        {0.085f,  0.021f, -0.001f},  // 13 Ring MCP
        {0.123f,  0.022f, -0.001f},  // 14 Ring PIP
        {0.147f,  0.023f, -0.001f},  // 15 Ring DIP
        {0.167f,  0.024f, -0.001f},  // 16 Ring TIP
        {0.076f,  0.041f, -0.005f},  // 17 Pinky MCP
        {0.106f,  0.043f, -0.005f},  // 18 Pinky PIP
        {0.125f,  0.044f, -0.005f},  // 19 Pinky DIP
        {0.142f,  0.045f, -0.005f},  // 20 Pinky TIP
    }};
}

}  // namespace detail

// Builds a closed, watertight, genus-0 procedural anatomical hand mesh via Catmull-Clark
// subdivision of a clean quad control cage. Right hands are mirrored with flipped winding
// so both hands have consistent outward CCW normals.
inline HandMeshTemplate buildProceduralHandTemplate(bool is_right, int subdiv_levels = 2) {
    using namespace detail;
    const Joints21 rest_left = canonicalLeftRestJoints();
    QuadCage cage;

    // 8 columns across palm width (columns 0..6 are: Index, Web1, Middle, Web2, Ring, Web3, Pinky).
    // 5 rows along palm length: r=0 cuff back, r=1 wrist crease, r=2 lower palm/thenar,
    // r=3 upper palm, r=4 knuckle/web line.
    // Square control-cage corners at half-width c subdivide to a smooth circle of radius ~0.93*c,
    // so multiplying target radius by kCageRadiusScale = 1.075 matches the collision capsule radii.
    constexpr float kCageRadiusScale = 1.075f;

    // Distal knuckle-row Y boundaries for the 8 column vertices c = 0..7 (Index..Pinky + webs).
    const float r_idx = hand_collision::kFingerJointRadii[1][0] * kCageRadiusScale;
    const float r_mid = hand_collision::kFingerJointRadii[2][0] * kCageRadiusScale;
    const float r_rng = hand_collision::kFingerJointRadii[3][0] * kCageRadiusScale;
    const float r_pnk = hand_collision::kFingerJointRadii[4][0] * kCageRadiusScale;

    const float distal_y[8] = {
        rest_left[5][1] - r_idx,   // c=0 radial side of Index
        rest_left[5][1] + r_idx,   // c=1 ulnar side of Index / Web1 radial
        rest_left[9][1] - r_mid,   // c=2 radial side of Middle / Web1 ulnar
        rest_left[9][1] + r_mid,   // c=3 ulnar side of Middle / Web2 radial
        rest_left[13][1] - r_rng,  // c=4 radial side of Ring / Web2 ulnar
        rest_left[13][1] + r_rng,  // c=5 ulnar side of Ring / Web3 radial
        rest_left[17][1] - r_pnk,  // c=6 radial side of Pinky / Web3 ulnar
        rest_left[17][1] + r_pnk,  // c=7 ulnar side of Pinky
    };
    const float distal_x[8] = {
        rest_left[5][0] - 0.002f,  rest_left[5][0] + 0.001f,
        rest_left[9][0] - 0.001f,  rest_left[9][0] - 0.001f,
        rest_left[13][0] + 0.000f, rest_left[13][0] - 0.002f,
        rest_left[17][0] + 0.000f, rest_left[17][0] - 0.004f,
    };
    const float distal_zc[8] = {
        rest_left[5][2],  rest_left[5][2],
        rest_left[9][2],  rest_left[9][2],
        rest_left[13][2], rest_left[13][2],
        rest_left[17][2], rest_left[17][2],
    };
    const float distal_hz[8] = {
        r_idx * 1.04f, r_idx * 1.04f,
        r_mid * 1.04f, r_mid * 1.04f,
        r_rng * 1.04f, r_rng * 1.04f,
        r_pnk * 1.04f, r_pnk * 1.04f,
    };

    // Wrist row (r=1) spans a narrower oval around J[0], tapered further at cuff r=0.
    const float wrist_y_min = -0.025f, wrist_y_max = 0.030f;
    const float row_t[5] = {0.0f, 0.22f, 0.50f, 0.78f, 1.0f};
    const float row_x_base[5] = {-0.020f, 0.000f, 0.028f, 0.058f, 0.086f};
    const float row_w_scale[5] = {0.86f, 0.94f, 1.00f, 1.00f, 1.0f};
    const float row_hz[5] = {0.0108f, 0.0114f, 0.0118f, 0.0108f, 0.0096f};

    uint32_t D[5][8]{};
    uint32_t P[5][8]{};

    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 8; ++c) {
            const float u = float(c) / 7.0f;  // 0 = radial, 1 = ulnar
            const float wy = (wrist_y_min + u * (wrist_y_max - wrist_y_min)) * row_w_scale[r];
            float y = (r == 4) ? distal_y[c] : (wy + row_t[r] * (distal_y[c] - wy));
            float x = (r == 4) ? distal_x[c] : (row_x_base[r] + (distal_x[c] - 0.086f) * row_t[r] * row_t[r]);
            // Slight anatomical shaping on the palm:
            // - Thenar eminence (radial palmar pad around r=2, c=0..1) swells slightly palmar
            // - Hypothenar pad (ulnar palmar side around r=2..3, c=6..7)
            // - Transverse metacarpal arch (dorsal center slightly convex)
            const float arch = 0.0024f * std::sin(3.14159265f * u) * (r >= 2 ? 1.0f : 0.6f);
            float zc = (r == 4) ? distal_zc[c] : (distal_zc[c] * row_t[r] + arch);
            float hz = (r == 4) ? distal_hz[c] : row_hz[r];
            if (r < 4) {
                // Rounded lateral sides so the palm cross-section is oval rather than boxy.
                const float side_taper = (c == 0 || c == 7) ? 0.80f : ((c == 1 || c == 6) ? 0.95f : 1.0f);
                hz *= side_taper;
            }
            float z_dorsal = zc + hz;
            float z_palmar = zc - hz;
            if ((r == 1 || r == 2) && c == 0) {
                // Keep the radial thumb socket smoothly aligned with the radial palm edge so the
                // thumb tube extrudes cleanly outward without any crease or foldback.
                z_palmar -= 0.0032f;
                z_dorsal -= 0.0018f;
            } else if (r == 2 && c == 1) {
                // Soft thenar muscle fullness on the palm face.
                z_palmar -= 0.0028f;
            } else if ((r == 2 || r == 3) && (c == 6 || c == 7)) {
                // Soft hypothenar fullness along the ulnar edge.
                z_palmar -= 0.0015f;
            }

            // Skinning weights for palm cage vertices.
            WeightVec w = makeWeights({{0, 1.0f}});
            if (r == 1 && c == 0) {
                w = makeWeights({{0, 0.82f}, {1, 0.18f}});
            } else if (r == 2 && c == 0) {
                w = makeWeights({{0, 0.58f}, {1, 0.42f}});
            } else if (r == 4) {
                // Slight blend into the corresponding finger's proximal bone at the knuckle web.
                const int finger_bone[8] = {4, 4, 7, 7, 10, 10, 13, 13};
                w = makeWeights({{0, 0.75f}, {finger_bone[c], 0.25f}});
            }
            D[r][c] = cage.addVertex({x, y, z_dorsal}, w);
            P[r][c] = cage.addVertex({x, y, z_palmar}, w);
        }
    }

    // Emit palm body quads (proven outward CCW winding).
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 7; ++c) {
            cage.addQuad(D[r][c], D[r + 1][c], D[r + 1][c + 1], D[r][c + 1]);  // Dorsal (+Z)
            cage.addQuad(P[r][c], P[r][c + 1], P[r + 1][c + 1], P[r + 1][c]);  // Palmar (-Z)
        }
        cage.addQuad(D[r][7], D[r + 1][7], P[r + 1][7], P[r][7]);              // Ulnar (+Y)
        if (r != 1) {
            // Leave r==1 radial quad open as the seamless socket for the Thumb!
            cage.addQuad(P[r][0], P[r + 1][0], D[r + 1][0], D[r][0]);          // Radial (-Y)
        }
    }

    // Wrist proximal cap at r=0 (outward -X).
    for (int c = 0; c < 7; ++c) {
        cage.addQuad(D[0][c], D[0][c + 1], P[0][c + 1], P[0][c]);
    }

    // Interdigital webs at r=4 (columns 1, 3, 5; outward +X).
    for (int c : {1, 3, 5}) {
        cage.addQuad(D[4][c + 1], D[4][c], P[4][c], P[4][c + 1]);
    }

    // Helper: extrudes a smooth 4-sided finger tube + rounded tip dome from an open 4-vertex loop.
    // `loop` must be ordered so (loop[k], loop[(k+1)%4], next[(k+1)%4], next[k]) faces outward.
    auto extrude_tube = [&](std::array<uint32_t, 4> loop,
                            const std::vector<std::array<Vec3, 4>>& rings,
                            const std::vector<WeightVec>& ring_weights) {
        for (size_t ri = 0; ri < rings.size(); ++ri) {
            std::array<uint32_t, 4> next{};
            for (int k = 0; k < 4; ++k) next[k] = cage.addVertex(rings[ri][k], ring_weights[ri]);
            for (int k = 0; k < 4; ++k) {
                const int kn = (k + 1) % 4;
                cage.addQuad(loop[k], loop[kn], next[kn], next[k]);
            }
            loop = next;
        }
        // Cap fingertip quad (outward along finger tip).
        cage.addQuad(loop[0], loop[1], loop[2], loop[3]);
    };

    // Extrude the 4 fingers (Index f=1, Middle f=2, Ring f=3, Pinky f=4).
    const int finger_col[4] = {0, 2, 4, 6};
    for (int idx = 0; idx < 4; ++idx) {
        const int f = idx + 1;
        const int c = finger_col[idx];
        const int b0 = 1 + 3 * f;  // 4, 7, 10, 13
        const Vec3 j0 = rest_left[hand_collision::kChains[f][0]];
        const Vec3 j1 = rest_left[hand_collision::kChains[f][1]];
        const Vec3 j2 = rest_left[hand_collision::kChains[f][2]];
        const Vec3 j3 = rest_left[hand_collision::kChains[f][3]];
        const float r0 = hand_collision::kFingerJointRadii[f][0] * kCageRadiusScale;
        const float r1 = hand_collision::kFingerJointRadii[f][1] * kCageRadiusScale;
        const float r2 = hand_collision::kFingerJointRadii[f][2] * kCageRadiusScale;
        const float r3 = hand_collision::kFingerJointRadii[f][3] * kCageRadiusScale;

        const Vec3 ax = normalize(sub(j3, j0), {1, 0, 0});
        const Vec3 up = {0, 0, 1};
        const Vec3 side = normalize(cross(up, ax), {0, 1, 0});  // +Y (ulnar)
        const Vec3 dors = normalize(cross(ax, side), {0, 0, 1});  // +Z (dorsal)

        auto make_ring = [&](Vec3 center, float ry, float rz) -> std::array<Vec3, 4> {
            // Order matches socket {D[4][c+1], D[4][c], P[4][c], P[4][c+1]}:
            //   0: (+side, +dors) dorsal-ulnar
            //   1: (-side, +dors) dorsal-radial
            //   2: (-side, -dors) palmar-radial
            //   3: (+side, -dors) palmar-ulnar
            return {{
                add(center, add(mul(side, +ry), mul(dors, +rz))),
                add(center, add(mul(side, -ry), mul(dors, +rz))),
                add(center, add(mul(side, -ry), mul(dors, -rz))),
                add(center, add(mul(side, +ry), mul(dors, -rz))),
            }};
        };

        std::vector<std::array<Vec3, 4>> rings;
        std::vector<WeightVec> weights;
        // 0: proximal base just past knuckle web
        rings.push_back(make_ring(lerp(j0, j1, 0.18f), r0 * 0.96f, r0 * 0.98f));
        weights.push_back(makeWeights({{0, 0.25f}, {b0, 0.75f}}));
        // 1: proximal phalanx mid
        rings.push_back(make_ring(lerp(j0, j1, 0.56f), (r0 + r1) * 0.48f, (r0 + r1) * 0.49f));
        weights.push_back(makeWeights({{b0, 1.0f}}));
        // 2: PIP joint
        rings.push_back(make_ring(j1, r1 * 1.02f, r1 * 1.03f));
        weights.push_back(makeWeights({{b0, 0.50f}, {b0 + 1, 0.50f}}));
        // 3: middle phalanx mid
        rings.push_back(make_ring(lerp(j1, j2, 0.52f), (r1 + r2) * 0.49f, (r1 + r2) * 0.49f));
        weights.push_back(makeWeights({{b0 + 1, 1.0f}}));
        // 4: DIP joint
        rings.push_back(make_ring(j2, r2 * 1.00f, r2 * 0.98f));
        weights.push_back(makeWeights({{b0 + 1, 0.50f}, {b0 + 2, 0.50f}}));
        // 5: distal pad before tip dome
        rings.push_back(make_ring(lerp(j2, j3, 0.76f), r3 * 1.02f, r3 * 0.94f));
        weights.push_back(makeWeights({{b0 + 2, 1.0f}}));
        // 6: fingertip dome cap (slightly past j3 so Catmull-Clark dome surface meets fingertip)
        rings.push_back(make_ring(add(j3, mul(ax, r3 * 0.35f)), r3 * 0.52f, r3 * 0.46f));
        weights.push_back(makeWeights({{b0 + 2, 1.0f}}));

        extrude_tube({D[4][c + 1], D[4][c], P[4][c], P[4][c + 1]}, rings, weights);
    }

    // Extrude Thumb (f = 0, bones 1, 2, 3) seamlessly from the open r=1 radial socket:
    // loop = {P[1][0], P[2][0], D[2][0], D[1][0]}:
    //   0: palmar-proximal, 1: palmar-distal, 2: dorsal-distal, 3: dorsal-proximal.
    {
        const Vec3 j0 = rest_left[1], j1 = rest_left[2], j2 = rest_left[3], j3 = rest_left[4];
        const float r1 = hand_collision::kFingerJointRadii[0][1] * kCageRadiusScale;
        const float r2 = hand_collision::kFingerJointRadii[0][2] * kCageRadiusScale;
        const float r3 = hand_collision::kFingerJointRadii[0][3] * kCageRadiusScale;

        // Thumb frame: ax along CMC->TIP; dist roughly +X (toward index web); dors roughly +Z.
        const Vec3 ax = normalize(sub(j3, j0), {0.7f, -0.7f, 0.0f});
        const Vec3 dors = normalize(sub(Vec3{0, 0, 1}, mul(ax, dot({0, 0, 1}, ax))), {0, 0, 1});
        // Check: cross(dors, ax) points roughly (+X, +Y, 0) (distal/web direction along socket 0->1!).
        const Vec3 dist = normalize(cross(dors, ax), {1, 0, 0});

        auto make_thumb_ring = [&](Vec3 center, float r_dist, float r_dors) -> std::array<Vec3, 4> {
            // Order matches socket {P[1][0], P[2][0], D[2][0], D[1][0]}:
            //   0: (-dist, -dors) palmar-proximal
            //   1: (+dist, -dors) palmar-distal
            //   2: (+dist, +dors) dorsal-distal
            //   3: (-dist, +dors) dorsal-proximal
            return {{
                add(center, add(mul(dist, -r_dist), mul(dors, -r_dors))),
                add(center, add(mul(dist, +r_dist), mul(dors, -r_dors))),
                add(center, add(mul(dist, +r_dist), mul(dors, +r_dors))),
                add(center, add(mul(dist, -r_dist), mul(dors, +r_dors))),
            }};
        };

        std::vector<std::array<Vec3, 4>> rings;
        std::vector<WeightVec> weights;
        // 0: smooth thenar base collar emerging radially from the palm socket (prevents hairpin web crease)
        {
            const Vec3 c0{0.025f, -0.036f, -0.011f};
            const float dx = 0.0105f, dz = 0.0095f;
            rings.push_back({{
                {c0[0] - dx, c0[1] - 0.001f, c0[2] - dz},  // palmar-proximal
                {c0[0] + dx, c0[1] + 0.001f, c0[2] - dz},  // palmar-distal (smooth purlicue web)
                {c0[0] + dx, c0[1] + 0.001f, c0[2] + dz},  // dorsal-distal
                {c0[0] - dx, c0[1] - 0.001f, c0[2] + dz},  // dorsal-proximal
            }});
            weights.push_back(makeWeights({{0, 0.25f}, {1, 0.75f}}));
        }
        // 1: Thumb MCP
        rings.push_back(make_thumb_ring(j1, r1 * 1.02f, r1 * 0.98f));
        weights.push_back(makeWeights({{1, 0.50f}, {2, 0.50f}}));
        // 2: proximal phalanx mid
        rings.push_back(make_thumb_ring(lerp(j1, j2, 0.52f), (r1 + r2) * 0.49f, (r1 + r2) * 0.47f));
        weights.push_back(makeWeights({{2, 1.0f}}));
        // 3: Thumb IP
        rings.push_back(make_thumb_ring(j2, r2 * 1.00f, r2 * 0.95f));
        weights.push_back(makeWeights({{2, 0.50f}, {3, 0.50f}}));
        // 4: distal pad before tip dome
        rings.push_back(make_thumb_ring(lerp(j2, j3, 0.76f), r3 * 1.02f, r3 * 0.92f));
        weights.push_back(makeWeights({{3, 1.0f}}));
        // 5: thumb tip dome cap
        rings.push_back(make_thumb_ring(add(j3, mul(ax, r3 * 0.35f)), r3 * 0.52f, r3 * 0.46f));
        weights.push_back(makeWeights({{3, 1.0f}}));

        extrude_tube({P[1][0], P[2][0], D[2][0], D[1][0]}, rings, weights);
    }

    // Apply Catmull-Clark subdivision for a C2-smooth organic hand surface.
    const int levels = std::clamp(subdiv_levels, 0, 3);
    for (int l = 0; l < levels; ++l) cage = subdivideCatmullClark(cage);

    // Build final HandMeshTemplate (mirroring Y + flipping triangle winding for right hands).
    HandMeshTemplate tpl;
    tpl.is_right = is_right;
    tpl.from_mano = false;
    tpl.rest_joints = rest_left;
    if (is_right) {
        for (auto& j : tpl.rest_joints) j[1] = -j[1];
    }

    tpl.rest_vertices.resize(cage.verts.size());
    tpl.bone_indices.resize(cage.verts.size());
    tpl.bone_weights.resize(cage.verts.size());
    for (size_t i = 0; i < cage.verts.size(); ++i) {
        Vec3 v = cage.verts[i];
        if (is_right) v[1] = -v[1];
        tpl.rest_vertices[i] = v;
        compressTop4Weights(cage.weights[i], tpl.bone_indices[i], tpl.bone_weights[i]);
    }

    tpl.indices.reserve(cage.quads.size() * 6);
    for (const auto& q : cage.quads) {
        if (is_right) {
            // Reversed winding compensates for the Y reflection so outward normals remain CCW.
            tpl.indices.push_back(q[0]); tpl.indices.push_back(q[2]); tpl.indices.push_back(q[1]);
            tpl.indices.push_back(q[0]); tpl.indices.push_back(q[3]); tpl.indices.push_back(q[2]);
        } else {
            tpl.indices.push_back(q[0]); tpl.indices.push_back(q[1]); tpl.indices.push_back(q[2]);
            tpl.indices.push_back(q[0]); tpl.indices.push_back(q[2]); tpl.indices.push_back(q[3]);
        }
    }
    return tpl;
}

// Loads a converted runtime hand mesh ("FRHMESH1", e.g. exported from official MPI-IS MANO
// via samples/hand-tracking/tools/export_mano_mesh.py). Throws std::runtime_error on invalid data.
inline HandMeshTemplate loadHandMeshTemplate(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open hand mesh: " + path);

    struct Header {
        char magic[8];
        uint32_t version;
        uint32_t is_right;
        uint32_t num_verts;
        uint32_t num_tris;
        uint32_t has_posedirs;
    } hdr{};
    static_assert(sizeof(Header) == 28, "FRHMESH1 header size");

    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || std::memcmp(hdr.magic, "FRHMESH1", 8) != 0 || hdr.version != 1)
        throw std::runtime_error("invalid FRHMESH1 header in " + path);
    if (hdr.num_verts < 16 || hdr.num_verts > 16384 || hdr.num_tris < 16 || hdr.num_tris > 32768)
        throw std::runtime_error("hand mesh dimensions out of range in " + path);

    HandMeshTemplate tpl;
    tpl.is_right = (hdr.is_right != 0);
    tpl.from_mano = true;

    f.read(reinterpret_cast<char*>(tpl.rest_joints.data()), sizeof(Joints21));
    tpl.rest_vertices.resize(hdr.num_verts);
    f.read(reinterpret_cast<char*>(tpl.rest_vertices.data()),
           std::streamsize(hdr.num_verts * sizeof(Vec3)));
    tpl.indices.resize(size_t(hdr.num_tris) * 3);
    f.read(reinterpret_cast<char*>(tpl.indices.data()),
           std::streamsize(tpl.indices.size() * sizeof(uint32_t)));
    tpl.bone_indices.resize(hdr.num_verts);
    f.read(reinterpret_cast<char*>(tpl.bone_indices.data()),
           std::streamsize(hdr.num_verts * 4));
    tpl.bone_weights.resize(hdr.num_verts);
    f.read(reinterpret_cast<char*>(tpl.bone_weights.data()),
           std::streamsize(hdr.num_verts * 4 * sizeof(float)));
    if (hdr.has_posedirs) {
        tpl.posedirs.resize(size_t(hdr.num_verts) * 3 * 135);
        f.read(reinterpret_cast<char*>(tpl.posedirs.data()),
               std::streamsize(tpl.posedirs.size() * sizeof(float)));
    }
    if (!f) throw std::runtime_error("truncated FRHMESH1 hand mesh: " + path);

    for (const auto& j : tpl.rest_joints) {
        if (!std::isfinite(j[0] + j[1] + j[2]))
            throw std::runtime_error("non-finite rest joint in " + path);
    }
    for (const auto& v : tpl.rest_vertices) {
        if (!std::isfinite(v[0] + v[1] + v[2]))
            throw std::runtime_error("non-finite rest vertex in " + path);
    }
    for (uint32_t idx : tpl.indices) {
        if (idx >= hdr.num_verts) throw std::runtime_error("triangle index out of range in " + path);
    }
    for (size_t i = 0; i < hdr.num_verts; ++i) {
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            if (tpl.bone_indices[i][k] >= kBoneCount)
                throw std::runtime_error("bone index out of range in " + path);
            if (!std::isfinite(tpl.bone_weights[i][k]) || tpl.bone_weights[i][k] < 0.0f)
                throw std::runtime_error("invalid bone weight in " + path);
            sum += tpl.bone_weights[i][k];
        }
        if (sum > 1e-6f) {
            for (int k = 0; k < 4; ++k) tpl.bone_weights[i][k] /= sum;
        } else {
            tpl.bone_indices[i] = {0, 0, 0, 0};
            tpl.bone_weights[i] = {1.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    return tpl;
}

// Writes a HandMeshTemplate in FRHMESH1 binary format (used by tests and offline tooling).
inline void saveHandMeshTemplate(const std::string& path, const HandMeshTemplate& tpl) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write hand mesh: " + path);

    struct Header {
        char magic[8];
        uint32_t version;
        uint32_t is_right;
        uint32_t num_verts;
        uint32_t num_tris;
        uint32_t has_posedirs;
    } hdr{};
    std::memcpy(hdr.magic, "FRHMESH1", 8);
    hdr.version = 1;
    hdr.is_right = tpl.is_right ? 1u : 0u;
    hdr.num_verts = uint32_t(tpl.rest_vertices.size());
    hdr.num_tris = uint32_t(tpl.indices.size() / 3);
    hdr.has_posedirs = tpl.posedirs.empty() ? 0u : 1u;

    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(tpl.rest_joints.data()), sizeof(Joints21));
    f.write(reinterpret_cast<const char*>(tpl.rest_vertices.data()),
            std::streamsize(tpl.rest_vertices.size() * sizeof(Vec3)));
    f.write(reinterpret_cast<const char*>(tpl.indices.data()),
            std::streamsize(tpl.indices.size() * sizeof(uint32_t)));
    f.write(reinterpret_cast<const char*>(tpl.bone_indices.data()),
            std::streamsize(tpl.bone_indices.size() * 4));
    f.write(reinterpret_cast<const char*>(tpl.bone_weights.data()),
            std::streamsize(tpl.bone_weights.size() * 4 * sizeof(float)));
    if (!tpl.posedirs.empty()) {
        f.write(reinterpret_cast<const char*>(tpl.posedirs.data()),
                std::streamsize(tpl.posedirs.size() * sizeof(float)));
    }
    if (!f) throw std::runtime_error("failed writing hand mesh: " + path);
}

// Two-step scale-aware Dual-Quaternion Skinning:
//   1. Adapts the straight rest mesh to the wearer's exact live palm proportions and bone lengths
//      (plus optional MANO pose blendshapes), avoiding any angular shrinkage.
//   2. Applies pure-rigid twist-free Dual-Quaternion Skinning (Kavan et al.) from the adapted
//      rest pose to the live 21 joints, preserving smooth volume even in tight finger bends.
//   3. Recomputes smooth area-weighted outward vertex normals.
inline void skinHandMesh(const HandMeshTemplate& tpl, const Joints21& live_joints,
                         SkinnedHandMesh& out) {
    using namespace detail;
    const size_t nv = tpl.rest_vertices.size();
    out.positions.resize(nv);
    out.normals.assign(nv, {0.0f, 0.0f, 0.0f});
    if (nv == 0) return;

    const Joints21& jr = tpl.rest_joints;
    const Mat3 rest_palm = canonicalPalmBasis(jr, tpl.is_right);
    const Mat3 live_palm = canonicalPalmBasis(live_joints, tpl.is_right);
    const Mat3 R_palm = live_palm * rest_palm.transpose();

    // Palm proportions in rest-palm canonical coordinates.
    const float rest_len = std::max(length(sub(jr[9], jr[0])), 1e-4f);
    const float rest_wid = std::max(length(sub(jr[17], jr[5])), 1e-4f);
    const float live_len = length(sub(live_joints[9], live_joints[0]));
    const float live_wid = length(sub(live_joints[17], live_joints[5]));
    const float sx = std::clamp(live_len / rest_len, 0.45f, 2.0f);
    const float sy = std::clamp(live_wid / rest_wid, 0.45f, 2.0f);
    const float sz = 0.5f * (sx + sy);

    // Parallel-transport twist-free bone rotations R_bone[0..15] and relative rotations for posedirs.
    std::array<Mat3, kBoneCount> R_bone{};
    std::array<Mat3, kBoneCount> R_rel{};
    std::array<Vec3, kBoneCount> d_rest{};
    std::array<float, kBoneCount> s_axial{};
    std::array<float, kBoneCount> s_rad{};

    R_bone[0] = R_palm;
    R_rel[0] = {};
    s_axial[0] = sx;
    s_rad[0] = sz;

    // Adapted rest joints: palm landmarks sit at exact live palm coordinates brought into
    // rest-palm orientation, and each finger bone extends along its rest direction with exact live length.
    Joints21 j_scaled{};
    j_scaled[0] = jr[0];
    for (int k : {1, 5, 9, 13, 17}) {
        j_scaled[k] = add(jr[0], R_palm.applyT(sub(live_joints[k], live_joints[0])));
    }

    for (int f = 0; f < 5; ++f) {
        Mat3 R_parent = R_palm;
        for (int s = 0; s < 3; ++s) {
            const int bone = 1 + 3 * f + s;
            const int a = kBoneJoints[bone][0];
            const int b = kBoneJoints[bone][1];
            const Vec3 rest_seg = sub(jr[b], jr[a]);
            const Vec3 live_seg = sub(live_joints[b], live_joints[a]);
            const float L_rest = std::max(length(rest_seg), 1e-5f);
            const float L_live = length(live_seg);
            d_rest[bone] = normalize(rest_seg, rest_palm.c0);
            const Vec3 d_expected = R_parent.apply(d_rest[bone]);
            const Vec3 d_live = L_live > 1e-6f ? mul(live_seg, 1.0f / L_live) : d_expected;
            const Mat3 R_swing = rotationFromTo(d_expected, d_live, R_parent.c1);
            R_bone[bone] = R_swing * R_parent;
            // Relative rotation expressed in rest-pose orientation (matches MANO posedir convention).
            R_rel[bone] = R_parent.transpose() * R_bone[bone];
            R_parent = R_bone[bone];

            s_axial[bone] = std::clamp(L_live / L_rest, 0.40f, 2.2f);
            s_rad[bone] = std::clamp(0.65f * sz + 0.35f * s_axial[bone], 0.50f, 1.75f);
            j_scaled[b] = add(j_scaled[a], mul(d_rest[bone], L_live));
        }
    }

    // Optional MANO pose blendshape feature vector (15 relative rotation matrices minus identity).
    std::array<float, 135> pose_feat{};
    const bool use_posedirs = (tpl.posedirs.size() == nv * 3 * 135);
    if (use_posedirs) {
        for (int b = 1; b < kBoneCount; ++b) {
            const Mat3& R = R_rel[b];
            const int base = (b - 1) * 9;
            // Row-major R - I matching MANO's PyTorch/Chumpy posedir layout.
            pose_feat[base + 0] = R.c0[0] - 1.0f; pose_feat[base + 1] = R.c1[0];        pose_feat[base + 2] = R.c2[0];
            pose_feat[base + 3] = R.c0[1];        pose_feat[base + 4] = R.c1[1] - 1.0f; pose_feat[base + 5] = R.c2[1];
            pose_feat[base + 6] = R.c0[2];        pose_feat[base + 7] = R.c1[2];        pose_feat[base + 8] = R.c2[2] - 1.0f;
        }
    }

    // Build pure-rigid dual quaternions mapping j_scaled -> live_joints for every bone.
    std::array<DualQuat, kBoneCount> dqs{};
    for (int b = 0; b < kBoneCount; ++b) {
        const int anchor = kBoneJoints[b][0];
        const Quat qr = quatFromMat3(R_bone[b]);
        const Vec3 t = sub(live_joints[anchor], R_bone[b].apply(j_scaled[anchor]));
        dqs[b] = dualQuatFromRigid(qr, t);
    }

    auto adapt_rest_vertex = [&](int b, Vec3 v) -> Vec3 {
        if (b == 0) {
            const Vec3 local = rest_palm.applyT(sub(v, jr[0]));
            return add(jr[0], rest_palm.apply({local[0] * sx, local[1] * sy, local[2] * sz}));
        }
        const int a = kBoneJoints[b][0];
        const Vec3 u = sub(v, jr[a]);
        const float ax_proj = dot(u, d_rest[b]);
        const Vec3 u_ax = mul(d_rest[b], ax_proj);
        const Vec3 u_perp = sub(u, u_ax);
        return add(j_scaled[a], add(mul(u_ax, s_axial[b]), mul(u_perp, s_rad[b])));
    };

    // Skin every vertex.
    for (size_t i = 0; i < nv; ++i) {
        Vec3 v_rest = tpl.rest_vertices[i];
        if (use_posedirs) {
            const float* pd = tpl.posedirs.data() + i * (3 * 135);
            for (int axis = 0; axis < 3; ++axis) {
                float delta = 0.0f;
                const float* row = pd + axis * 135;
                for (int k = 0; k < 135; ++k) delta += row[k] * pose_feat[k];
                v_rest[axis] += delta;
            }
        }

        const auto& bi = tpl.bone_indices[i];
        const auto& bw = tpl.bone_weights[i];

        // Step 1: rest-pose bone-length adaptation.
        Vec3 v_scaled{};
        for (int k = 0; k < 4; ++k) {
            if (bw[k] <= 0.0f) continue;
            v_scaled = add(v_scaled, mul(adapt_rest_vertex(bi[k], v_rest), bw[k]));
        }

        // Step 2: hemisphere-aligned Dual-Quaternion Skinning.
        const Quat& ref = dqs[bi[0]].r;
        DualQuat blend{{0, 0, 0, 0}, {0, 0, 0, 0}};
        for (int k = 0; k < 4; ++k) {
            const float w = bw[k];
            if (w <= 0.0f) continue;
            const auto& dq = dqs[bi[k]];
            const float qdot = ref.x * dq.r.x + ref.y * dq.r.y + ref.z * dq.r.z + ref.w * dq.r.w;
            const float sw = (qdot < 0.0f) ? -w : w;
            blend.r.x += sw * dq.r.x; blend.r.y += sw * dq.r.y;
            blend.r.z += sw * dq.r.z; blend.r.w += sw * dq.r.w;
            blend.d.x += sw * dq.d.x; blend.d.y += sw * dq.d.y;
            blend.d.z += sw * dq.d.z; blend.d.w += sw * dq.d.w;
        }

        const float rn = std::sqrt(blend.r.x * blend.r.x + blend.r.y * blend.r.y +
                                   blend.r.z * blend.r.z + blend.r.w * blend.r.w);
        if (rn > 1e-7f) {
            const float inv = 1.0f / rn;
            blend.r.x *= inv; blend.r.y *= inv; blend.r.z *= inv; blend.r.w *= inv;
            blend.d.x *= inv; blend.d.y *= inv; blend.d.z *= inv; blend.d.w *= inv;
            // Enforce exact orthogonality dot(r, d) == 0.
            const float rd = blend.r.x * blend.d.x + blend.r.y * blend.d.y +
                             blend.r.z * blend.d.z + blend.r.w * blend.d.w;
            blend.d.x -= rd * blend.r.x; blend.d.y -= rd * blend.r.y;
            blend.d.z -= rd * blend.r.z; blend.d.w -= rd * blend.r.w;
        } else {
            blend = dqs[bi[0]];
        }
        out.positions[i] = dualQuatTransformPoint(blend, v_scaled);
    }

    // Step 3: smooth area-weighted vertex normals.
    const size_t n_indices = tpl.indices.size();
    for (size_t t = 0; t + 2 < n_indices; t += 3) {
        const uint32_t i0 = tpl.indices[t];
        const uint32_t i1 = tpl.indices[t + 1];
        const uint32_t i2 = tpl.indices[t + 2];
        const Vec3 fn = cross(sub(out.positions[i1], out.positions[i0]),
                              sub(out.positions[i2], out.positions[i0]));
        out.normals[i0] = add(out.normals[i0], fn);
        out.normals[i1] = add(out.normals[i1], fn);
        out.normals[i2] = add(out.normals[i2], fn);
    }
    for (size_t i = 0; i < nv; ++i) {
        out.normals[i] = normalize(out.normals[i], live_palm.c2);
    }
}

// Helper to map OpenXR/Mercury 26-joint skeleton to MediaPipe/NIR 21-joint order.
inline Joints21 map26To21(const std::array<Vec3, 26>& joints26) {
    // OpenXR/Mercury: 0=Palm, 1=Wrist, 2..5=Thumb, 6..10=Index, 11..15=Middle, 16..20=Ring, 21..25=Little.
    constexpr int kMap[21] = {
        1,
        2, 3, 4, 5,
        7, 8, 9, 10,
        12, 13, 14, 15,
        17, 18, 19, 20,
        22, 23, 24, 25,
    };
    Joints21 out{};
    for (int i = 0; i < 21; ++i) out[i] = joints26[kMap[i]];
    return out;
}

}  // namespace hand_mesh
