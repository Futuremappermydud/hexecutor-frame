#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace hand_collision {

using Vec3 = std::array<float, 3>;
using Joints21 = std::array<Vec3, 21>;

// Five finger chains in MediaPipe / NIR 21-joint order:
// 0: Wrist, 1-4: Thumb, 5-8: Index, 9-12: Middle, 13-16: Ring, 17-20: Pinky.
inline constexpr int kChains[5][4] = {
    {1, 2, 3, 4},
    {5, 6, 7, 8},
    {9, 10, 11, 12},
    {13, 14, 15, 16},
    {17, 18, 19, 20},
};

// Nominal anatomical finger joint radii (metres, at unit hand scale: 90 mm wrist->middle MCP).
// Shared with hand_mesh.hpp so collision capsules match the rendered smooth hand mesh surface.
inline constexpr float kFingerJointRadii[5][4] = {
    {0.0128f, 0.0102f, 0.0088f, 0.0076f},  // Thumb (CMC, MCP, IP, TIP)
    {0.0090f, 0.0080f, 0.0070f, 0.0060f},  // Index (MCP, PIP, DIP, TIP)
    {0.0092f, 0.0082f, 0.0072f, 0.0062f},  // Middle
    {0.0086f, 0.0076f, 0.0067f, 0.0057f},  // Ring
    {0.0076f, 0.0067f, 0.0059f, 0.0050f},  // Pinky
};

inline constexpr float kPalmHalfThickness = 0.0112f;

struct HandCollisionConfig {
    float margin_m = 0.0006f;      // Extra surface clearance beyond mesh radius (0.6 mm)
    int iterations = 8;            // Core PBD iterations
    int polish_iterations = 4;     // Extra zero-pull convergence passes when needed
    bool palm_collision = true;    // Prevent curled fingers/thumb from piercing the palm
    bool inter_hand = true;        // Prevent left/right hand fingers from penetrating each other
};

namespace detail {

inline Vec3 add(Vec3 a, Vec3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline Vec3 sub(Vec3 a, Vec3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 mul(Vec3 a, float s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline float dot(Vec3 a, Vec3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline float lengthSq(Vec3 a) { return dot(a, a); }
inline float length(Vec3 a) { return std::sqrt(lengthSq(a)); }
inline Vec3 lerp(Vec3 a, Vec3 b, float t) { return add(mul(a, 1.0f - t), mul(b, t)); }

inline Vec3 safeNormalize(Vec3 v, Vec3 fallback) {
    const float n = length(v);
    if (n > 1e-6f && std::isfinite(n)) return mul(v, 1.0f / n);
    return fallback;
}

// Orthonormal palm axes in world space:
//   distal: wrist -> middle MCP
//   ulnar:  index MCP -> pinky MCP (orthogonalized)
//   dorsal: back-of-hand outward normal (right-hand rule accounts for handedness)
struct PalmFrame {
    Vec3 distal{1, 0, 0};
    Vec3 ulnar{0, 1, 0};
    Vec3 dorsal{0, 0, 1};
};

inline PalmFrame computePalmFrame(const Joints21& j, bool is_right) {
    PalmFrame f;
    f.distal = safeNormalize(sub(j[9], j[0]), {1, 0, 0});
    const Vec3 raw_ulnar = sub(j[17], j[5]);
    const Vec3 ortho_ulnar = sub(raw_ulnar, mul(f.distal, dot(raw_ulnar, f.distal)));
    const Vec3 fallback_u = std::abs(f.distal[0]) < 0.9f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    f.ulnar = safeNormalize(ortho_ulnar, safeNormalize(cross(f.distal, fallback_u), {0, 1, 0}));
    const Vec3 raw_dorsal = cross(f.distal, f.ulnar);
    // Left hand: distal x ulnar points dorsal; right hand: -(distal x ulnar) points dorsal.
    f.dorsal = safeNormalize(is_right ? mul(raw_dorsal, -1.0f) : raw_dorsal, {0, 0, 1});
    return f;
}

// Ericson, "Real-Time Collision Detection" Section 5.1.9:
// Closest points between segments (p1 -> q1) and (p2 -> q2).
inline void closestSegmentPoints(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2,
                                 float& s, float& t, Vec3& c1, Vec3& c2) {
    const Vec3 d1 = sub(q1, p1);
    const Vec3 d2 = sub(q2, p2);
    const Vec3 r = sub(p1, p2);
    const float a = dot(d1, d1);
    const float e = dot(d2, d2);
    const float f = dot(d2, r);
    constexpr float kEps = 1e-10f;

    if (a <= kEps && e <= kEps) {
        s = t = 0.0f;
    } else if (a <= kEps) {
        s = 0.0f;
        t = std::clamp(f / e, 0.0f, 1.0f);
    } else {
        const float c = dot(d1, r);
        if (e <= kEps) {
            t = 0.0f;
            s = std::clamp(-c / a, 0.0f, 1.0f);
        } else {
            const float b = dot(d1, d2);
            const float denom = a * e - b * b;
            if (denom > kEps) {
                s = std::clamp((b * f - c * e) / denom, 0.0f, 1.0f);
            } else {
                s = 0.0f;
            }
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = std::clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = std::clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    c1 = add(p1, mul(d1, s));
    c2 = add(p2, mul(d2, t));
}

struct PalmCapsule {
    Vec3 a, b;
    float ra, rb;
    int owner_finger;  // 1..4 for metacarpals, -1 for shared center/arch
};

inline std::array<PalmCapsule, 5> buildPalmCapsules(const Joints21& j, float scale) {
    const float r_base = kPalmHalfThickness * scale;
    const float r_dist = kPalmHalfThickness * 0.90f * scale;
    return {{
        {lerp(j[0], j[5], 0.22f), lerp(j[0], j[5], 0.78f), r_base, r_dist, 1},
        {lerp(j[0], j[9], 0.20f), lerp(j[0], j[9], 0.80f), r_base * 1.04f, r_dist, 2},
        {lerp(j[0], j[13], 0.20f), lerp(j[0], j[13], 0.80f), r_base * 1.02f, r_dist, 3},
        {lerp(j[0], j[17], 0.22f), lerp(j[0], j[17], 0.78f), r_base * 0.95f, r_dist * 0.92f, 4},
        {lerp(j[5], j[0], 0.35f), lerp(j[17], j[0], 0.35f), r_base * 0.95f, r_base * 0.92f, -1},
    }};
}

// Inverse masses along a finger chain: palm/MCP anchored, tips most movable.
inline constexpr float kChainInvMass[4] = {0.0f, 0.55f, 0.85f, 1.0f};

struct HandState {
    Joints21 orig{};
    Joints21* cur = nullptr;
    bool is_right = false;
    float scale = 1.0f;
    PalmFrame frame{};
    std::array<std::array<float, 4>, 5> radii{};
    std::array<std::array<float, 3>, 5> lengths{};
    std::array<PalmCapsule, 5> palm{};
    Vec3 bound_center{};
    float bound_radius = 0.0f;
};

inline void projectBoneLengths(HandState& h) {
    auto& j = *h.cur;
    for (int f = 0; f < 5; ++f) {
        for (int s = 0; s < 3; ++s) {
            const int a = kChains[f][s];
            const int b = kChains[f][s + 1];
            const float L = h.lengths[f][s];
            if (L <= 1e-6f) continue;
            const Vec3 delta = sub(j[b], j[a]);
            const float cur_len = length(delta);
            if (cur_len > 1e-6f) {
                j[b] = add(j[a], mul(delta, L / cur_len));
            } else {
                const Vec3 orig_dir = safeNormalize(sub(h.orig[b], h.orig[a]), h.frame.distal);
                j[b] = add(j[a], mul(orig_dir, L));
            }
        }
    }
}

inline float resolveSegmentPair(Vec3& a0, Vec3& a1, float wa0, float wa1, float ra0, float ra1,
                                Vec3& b0, Vec3& b1, float wb0, float wb1, float rb0, float rb1,
                                float margin, Vec3 fallback_normal) {
    float s = 0.0f, t = 0.0f;
    Vec3 c1{}, c2{};
    closestSegmentPoints(a0, a1, b0, b1, s, t, c1, c2);
    const float ra = ra0 + s * (ra1 - ra0);
    const float rb = rb0 + t * (rb1 - rb0);
    const float min_dist = ra + rb + margin;
    const Vec3 diff = sub(c1, c2);
    const float dist = length(diff);
    if (dist >= min_dist) return 0.0f;

    const float pen = min_dist - dist;
    const Vec3 n = dist > 1e-6f ? mul(diff, 1.0f / dist) : fallback_normal;
    const float u0 = 1.0f - s, u1 = s;
    const float v0 = 1.0f - t, v1 = t;
    const float w = u0 * u0 * wa0 + u1 * u1 * wa1 + v0 * v0 * wb0 + v1 * v1 * wb1;
    if (w > 1e-8f) {
        const float lambda = pen / w;
        if (wa0 > 0.0f) a0 = add(a0, mul(n, u0 * wa0 * lambda));
        if (wa1 > 0.0f) a1 = add(a1, mul(n, u1 * wa1 * lambda));
        if (wb0 > 0.0f) b0 = sub(b0, mul(n, v0 * wb0 * lambda));
        if (wb1 > 0.0f) b1 = sub(b1, mul(n, v1 * wb1 * lambda));
    }
    return pen;
}

}  // namespace detail

// Estimates a dimensionless hand scale (~1.0 for an average adult hand).
inline float estimateHandScale(const Joints21& j) {
    const float len = detail::length(detail::sub(j[9], j[0]));
    const float wid = detail::length(detail::sub(j[17], j[5]));
    float s = 1.0f;
    if (len > 1e-4f && wid > 1e-4f) {
        s = 0.5f * (len / 0.090f + wid / 0.061f);
    } else if (len > 1e-4f) {
        s = len / 0.090f;
    } else if (wid > 1e-4f) {
        s = wid / 0.061f;
    }
    return std::clamp(s, 0.5f, 1.8f);
}

// Per-finger joint collision radii, clamped at adjacent MCP bases so naturally close
// relaxed fingers are never artificially spread apart.
inline std::array<std::array<float, 4>, 5> computeFingerRadii(const Joints21& j, float margin_m = 0.0006f) {
    const float scale = estimateHandScale(j);
    std::array<std::array<float, 4>, 5> r{};
    for (int f = 0; f < 5; ++f)
        for (int k = 0; k < 4; ++k) r[f][k] = kFingerJointRadii[f][k] * scale;

    // Ensure adjacent finger MCP bases (Index-Middle, Middle-Ring, Ring-Pinky) do not
    // force stationary relaxed fingers apart.
    for (int f = 1; f <= 3; ++f) {
        const float mcp_dist = detail::length(detail::sub(j[kChains[f][0]], j[kChains[f + 1][0]]));
        const float budget = std::max(0.002f, 0.95f * mcp_dist - margin_m);
        const float sum0 = r[f][0] + r[f + 1][0];
        if (sum0 > budget) {
            const float shrink = budget / sum0;
            r[f][0] *= shrink;
            r[f + 1][0] *= shrink;
        }
    }
    return r;
}

// Measures the maximum intra-hand and (optionally) inter-hand finger capsule penetration (metres).
// Useful for diagnostics and automated tests.
inline float maxFingerPenetration(const std::vector<Joints21>& hands, const std::vector<bool>& is_right,
                                  const HandCollisionConfig& cfg = {}) {
    float max_pen = 0.0f;
    const size_t n_hands = std::min(hands.size(), is_right.size());
    std::vector<std::array<std::array<float, 4>, 5>> all_radii(n_hands);
    std::vector<std::array<detail::PalmCapsule, 5>> all_palms(n_hands);
    for (size_t h = 0; h < n_hands; ++h) {
        all_radii[h] = computeFingerRadii(hands[h], cfg.margin_m);
        all_palms[h] = detail::buildPalmCapsules(hands[h], estimateHandScale(hands[h]));
    }

    auto measure_pair = [&](Vec3 a0, Vec3 a1, float ra0, float ra1, Vec3 b0, Vec3 b1, float rb0, float rb1) {
        float s = 0.0f, t = 0.0f;
        Vec3 c1{}, c2{};
        detail::closestSegmentPoints(a0, a1, b0, b1, s, t, c1, c2);
        const float min_d = (ra0 + s * (ra1 - ra0)) + (rb0 + t * (rb1 - rb0)) + cfg.margin_m;
        const float d = detail::length(detail::sub(c1, c2));
        if (d < min_d) max_pen = std::max(max_pen, min_d - d);
    };

    for (size_t h = 0; h < n_hands; ++h) {
        const auto& j = hands[h];
        const auto& r = all_radii[h];
        for (int f1 = 0; f1 < 5; ++f1) {
            for (int f2 = f1 + 1; f2 < 5; ++f2) {
                for (int s1 = 0; s1 < 3; ++s1) {
                    for (int s2 = 0; s2 < 3; ++s2) {
                        // Thumb CMC->MCP sits inside the thenar web next to Index MCP->PIP base.
                        if (f1 == 0 && s1 == 0 && f2 == 1 && s2 == 0) continue;
                        measure_pair(j[kChains[f1][s1]], j[kChains[f1][s1 + 1]], r[f1][s1], r[f1][s1 + 1],
                                     j[kChains[f2][s2]], j[kChains[f2][s2 + 1]], r[f2][s2], r[f2][s2 + 1]);
                    }
                }
            }
        }
        if (cfg.palm_collision) {
            for (int f = 0; f < 5; ++f) {
                const int first_seg = (f == 0) ? 2 : 1;
                for (int s = first_seg; s < 3; ++s) {
                    for (const auto& pc : all_palms[h]) {
                        if (f == 0 && pc.owner_finger == 1) continue;
                        if (s == 1 && pc.owner_finger == f) continue;
                        measure_pair(j[kChains[f][s]], j[kChains[f][s + 1]], r[f][s], r[f][s + 1],
                                     pc.a, pc.b, pc.ra, pc.rb);
                    }
                }
            }
        }
    }

    if (cfg.inter_hand && n_hands >= 2) {
        for (size_t h1 = 0; h1 < n_hands; ++h1) {
            for (size_t h2 = h1 + 1; h2 < n_hands; ++h2) {
                for (int f1 = 0; f1 < 5; ++f1) {
                    for (int f2 = 0; f2 < 5; ++f2) {
                        for (int s1 = 0; s1 < 3; ++s1) {
                            for (int s2 = 0; s2 < 3; ++s2) {
                                measure_pair(hands[h1][kChains[f1][s1]], hands[h1][kChains[f1][s1 + 1]],
                                             all_radii[h1][f1][s1], all_radii[h1][f1][s1 + 1],
                                             hands[h2][kChains[f2][s2]], hands[h2][kChains[f2][s2 + 1]],
                                             all_radii[h2][f2][s2], all_radii[h2][f2][s2 + 1]);
                            }
                        }
                    }
                }
            }
        }
    }
    return max_pen;
}

// Resolves intra-hand and inter-hand finger collisions in place while preserving original
// bone lengths and palm anchors. Returns true if any collision was resolved.
inline bool resolveHandCollisions(std::vector<Joints21>& hands, const std::vector<bool>& is_right,
                                  const HandCollisionConfig& cfg = {}) {
    const size_t n_hands = std::min(hands.size(), is_right.size());
    if (n_hands == 0) return false;

    std::vector<detail::HandState> states(n_hands);
    for (size_t h = 0; h < n_hands; ++h) {
        auto& st = states[h];
        st.orig = hands[h];
        st.cur = &hands[h];
        st.is_right = is_right[h];
        st.scale = estimateHandScale(st.orig);
        st.frame = detail::computePalmFrame(st.orig, st.is_right);
        st.radii = computeFingerRadii(st.orig, cfg.margin_m);
        st.palm = detail::buildPalmCapsules(st.orig, st.scale);

        Vec3 center{};
        for (const auto& p : st.orig) center = detail::add(center, p);
        st.bound_center = detail::mul(center, 1.0f / 21.0f);
        float max_r2 = 0.0f;
        for (const auto& p : st.orig) max_r2 = std::max(max_r2, detail::lengthSq(detail::sub(p, st.bound_center)));
        st.bound_radius = std::sqrt(max_r2) + 0.025f * st.scale + cfg.margin_m;

        for (int f = 0; f < 5; ++f) {
            for (int s = 0; s < 3; ++s) {
                st.lengths[f][s] = detail::length(detail::sub(st.orig[kChains[f][s + 1]], st.orig[kChains[f][s]]));
            }
        }
    }

    bool any_collision = false;
    const int total_iters = std::max(1, cfg.iterations) + std::max(0, cfg.polish_iterations);

    for (int iter = 0; iter < total_iters; ++iter) {
        // Gentle pose anchor pull on early iterations only; disabled during final passes
        // so collision constraints converge cleanly without spring-back.
        if (any_collision && iter > 0 && iter < std::max(1, cfg.iterations - 2)) {
            constexpr float kPull = 0.06f;
            for (auto& st : states) {
                auto& j = *st.cur;
                for (int f = 0; f < 5; ++f) {
                    for (int k = 1; k < 4; ++k) {
                        const int idx = kChains[f][k];
                        j[idx] = detail::lerp(j[idx], st.orig[idx], kPull);
                    }
                }
            }
        }

        float max_pen = 0.0f;

        // 1. Intra-hand finger-vs-finger and finger-vs-palm collisions.
        for (auto& st : states) {
            auto& j = *st.cur;
            for (int f1 = 0; f1 < 5; ++f1) {
                for (int f2 = f1 + 1; f2 < 5; ++f2) {
                    // Deterministic separation axis if two finger centerlines coincide exactly:
                    // f1 < f2 means f1 is more radial and f2 is more ulnar.
                    const Vec3 fallback = detail::mul(st.frame.ulnar, -1.0f);
                    for (int s1 = 0; s1 < 3; ++s1) {
                        for (int s2 = 0; s2 < 3; ++s2) {
                            if (f1 == 0 && s1 == 0 && f2 == 1 && s2 == 0) continue;
                            const int a0 = kChains[f1][s1], a1 = kChains[f1][s1 + 1];
                            const int b0 = kChains[f2][s2], b1 = kChains[f2][s2 + 1];
                            const float pen = detail::resolveSegmentPair(
                                j[a0], j[a1], detail::kChainInvMass[s1], detail::kChainInvMass[s1 + 1],
                                st.radii[f1][s1], st.radii[f1][s1 + 1],
                                j[b0], j[b1], detail::kChainInvMass[s2], detail::kChainInvMass[s2 + 1],
                                st.radii[f2][s2], st.radii[f2][s2 + 1],
                                cfg.margin_m, fallback);
                            max_pen = std::max(max_pen, pen);
                        }
                    }
                }
            }

            if (cfg.palm_collision) {
                const Vec3 palmar = detail::mul(st.frame.dorsal, -1.0f);
                for (int f = 0; f < 5; ++f) {
                    const int first_seg = (f == 0) ? 2 : 1;
                    // Detect whether this finger is curled toward the palmar side so a deeply
                    // penetrating fingertip is always pushed back onto the palm rather than
                    // popping through the dorsal back of the hand.
                    const Vec3 prox = detail::sub(j[kChains[f][1]], j[kChains[f][0]]);
                    const bool curled_palmar = detail::dot(prox, st.frame.dorsal) <= 0.015f * st.scale;
                    for (int s = first_seg; s < 3; ++s) {
                        const int a0 = kChains[f][s], a1 = kChains[f][s + 1];
                        for (const auto& pc : st.palm) {
                            if (f == 0 && pc.owner_finger == 1) continue;
                            if (s == 1 && pc.owner_finger == f) continue;

                            float u = 0.0f, v = 0.0f;
                            Vec3 c1{}, c2{};
                            detail::closestSegmentPoints(j[a0], j[a1], pc.a, pc.b, u, v, c1, c2);
                            const float ra = st.radii[f][s] + u * (st.radii[f][s + 1] - st.radii[f][s]);
                            const float rb = pc.ra + v * (pc.rb - pc.ra);
                            const float min_dist = ra + rb + cfg.margin_m;
                            const Vec3 diff = detail::sub(c1, c2);
                            const float dist = detail::length(diff);
                            if (dist >= min_dist) continue;

                            Vec3 n = dist > 1e-6f ? detail::mul(diff, 1.0f / dist) : palmar;
                            float pen = min_dist - dist;
                            if (curled_palmar && detail::dot(n, st.frame.dorsal) > 0.25f) {
                                // Contact point crossed past the palm midplane toward the dorsal side:
                                // push all the way back out onto the palmar surface.
                                const float dorsal_depth = detail::dot(diff, st.frame.dorsal);
                                n = palmar;
                                pen = min_dist + std::max(0.0f, dorsal_depth);
                            }
                            const float wa0 = detail::kChainInvMass[s];
                            const float wa1 = detail::kChainInvMass[s + 1];
                            const float u0 = 1.0f - u, u1 = u;
                            const float w = u0 * u0 * wa0 + u1 * u1 * wa1;
                            if (w > 1e-8f) {
                                const float lambda = pen / w;
                                if (wa0 > 0.0f) j[a0] = detail::add(j[a0], detail::mul(n, u0 * wa0 * lambda));
                                if (wa1 > 0.0f) j[a1] = detail::add(j[a1], detail::mul(n, u1 * wa1 * lambda));
                            }
                            max_pen = std::max(max_pen, pen);
                        }
                    }
                }
            }
        }

        // 2. Inter-hand finger-vs-finger and finger-vs-palm collisions.
        if (cfg.inter_hand && n_hands >= 2) {
            for (size_t h1 = 0; h1 < n_hands; ++h1) {
                for (size_t h2 = h1 + 1; h2 < n_hands; ++h2) {
                    auto& s1_hand = states[h1];
                    auto& s2_hand = states[h2];
                    const Vec3 between = detail::sub(s1_hand.bound_center, s2_hand.bound_center);
                    const float sum_r = s1_hand.bound_radius + s2_hand.bound_radius;
                    if (detail::lengthSq(between) > sum_r * sum_r) continue;
                    const Vec3 fallback = detail::safeNormalize(between, {1, 0, 0});
                    auto& j1 = *s1_hand.cur;
                    auto& j2 = *s2_hand.cur;
                    for (int f1 = 0; f1 < 5; ++f1) {
                        for (int f2 = 0; f2 < 5; ++f2) {
                            for (int seg1 = 0; seg1 < 3; ++seg1) {
                                for (int seg2 = 0; seg2 < 3; ++seg2) {
                                    const int a0 = kChains[f1][seg1], a1 = kChains[f1][seg1 + 1];
                                    const int b0 = kChains[f2][seg2], b1 = kChains[f2][seg2 + 1];
                                    const float pen = detail::resolveSegmentPair(
                                        j1[a0], j1[a1], detail::kChainInvMass[seg1], detail::kChainInvMass[seg1 + 1],
                                        s1_hand.radii[f1][seg1], s1_hand.radii[f1][seg1 + 1],
                                        j2[b0], j2[b1], detail::kChainInvMass[seg2], detail::kChainInvMass[seg2 + 1],
                                        s2_hand.radii[f2][seg2], s2_hand.radii[f2][seg2 + 1],
                                        cfg.margin_m, fallback);
                                    max_pen = std::max(max_pen, pen);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (max_pen <= 0.0f) {
            break;  // Early exit: zero penetration!
        }
        any_collision = true;

        // 3. Enforce exact original bone lengths along every finger chain.
        for (auto& st : states) detail::projectBoneLengths(st);

        // Stop early once polished below 0.05 mm.
        if (iter >= cfg.iterations - 1 && max_pen < 5e-5f) break;
    }

    return any_collision;
}

}  // namespace hand_collision
