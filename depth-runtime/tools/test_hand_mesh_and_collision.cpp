#include "aux_button.hpp"
#include "hand_collision.hpp"
#include "hand_mesh.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace {

using Vec3 = hand_mesh::Vec3;
using Joints21 = hand_mesh::Joints21;

void require(bool cond, const char* msg) {
    if (cond) return;
    std::cerr << "FAIL: " << msg << '\n';
    std::exit(1);
}

Vec3 sub(Vec3 a, Vec3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 add(Vec3 a, Vec3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 mul(Vec3 a, float s) { return {a[0] * s, a[1] * s, a[2] * s}; }
float dot(Vec3 a, Vec3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec3 cross(Vec3 a, Vec3 b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
float length(Vec3 a) { return std::sqrt(dot(a, a)); }

double signedVolume(const std::vector<Vec3>& verts, const std::vector<uint32_t>& indices) {
    double vol = 0.0;
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        const Vec3 a = verts[indices[i]];
        const Vec3 b = verts[indices[i + 1]];
        const Vec3 c = verts[indices[i + 2]];
        vol += double(dot(a, cross(b, c))) / 6.0;
    }
    return vol;
}

void verifyManifoldAndWinding(const hand_mesh::HandMeshTemplate& tpl, const char* label) {
    const size_t nv = tpl.rest_vertices.size();
    const size_t nf = tpl.indices.size() / 3;
    require(nv > 100 && nf > 200, label);
    require(tpl.indices.size() % 3 == 0, "indices not multiple of 3");

    std::map<std::pair<uint32_t, uint32_t>, int> half_edges;
    std::set<std::pair<uint32_t, uint32_t>> undirected_edges;
    for (size_t t = 0; t < nf; ++t) {
        const uint32_t i0 = tpl.indices[3 * t];
        const uint32_t i1 = tpl.indices[3 * t + 1];
        const uint32_t i2 = tpl.indices[3 * t + 2];
        require(i0 < nv && i1 < nv && i2 < nv, "triangle index out of bounds");
        require(i0 != i1 && i1 != i2 && i2 != i0, "degenerate triangle vertex repeat");
        const std::pair<uint32_t, uint32_t> es[3] = {{i0, i1}, {i1, i2}, {i2, i0}};
        for (const auto& e : es) {
            half_edges[e]++;
            undirected_edges.insert(e.first < e.second ? e : std::make_pair(e.second, e.first));
        }
    }
    // Every directed half-edge must appear once and have an exact opposite half-edge.
    for (const auto& kv : half_edges) {
        require(kv.second == 1, "duplicate directed half-edge (non-manifold or flipped face)");
        const auto twin = std::make_pair(kv.first.second, kv.first.first);
        require(half_edges.count(twin) == 1, "missing opposite half-edge (hole or inconsistent winding)");
    }
    // Closed genus-0 Euler characteristic: V - E + F == 2.
    const int64_t chi = int64_t(nv) - int64_t(undirected_edges.size()) + int64_t(nf);
    require(chi == 2, "Euler characteristic V - E + F != 2");

    // Outward CCW winding: positive signed volume (~150-500 cm^3 for a unit adult hand).
    const double vol = signedVolume(tpl.rest_vertices, tpl.indices);
    require(vol > 1.0e-4 && vol < 8.0e-4, "signed volume out of expected positive adult-hand range");

    // Valid normalized skinning weights on every vertex.
    for (size_t i = 0; i < nv; ++i) {
        require(std::isfinite(tpl.rest_vertices[i][0] + tpl.rest_vertices[i][1] + tpl.rest_vertices[i][2]),
                "non-finite rest vertex");
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            require(tpl.bone_indices[i][k] < hand_mesh::kBoneCount, "bone index out of range");
            require(std::isfinite(tpl.bone_weights[i][k]) && tpl.bone_weights[i][k] >= 0.0f,
                    "invalid bone weight");
            sum += tpl.bone_weights[i][k];
        }
        require(std::abs(sum - 1.0f) < 1e-4f, "bone weights do not sum to 1");
    }
}

void verifyBoneLengths(const Joints21& before, const Joints21& after, float tol, const char* msg) {
    for (int f = 0; f < 5; ++f) {
        for (int s = 0; s < 3; ++s) {
            const int a = hand_collision::kChains[f][s];
            const int b = hand_collision::kChains[f][s + 1];
            const float lb = length(sub(before[b], before[a]));
            const float la = length(sub(after[b], after[a]));
            require(std::abs(la - lb) < tol, msg);
        }
    }
}

void testProceduralHandMesh() {
    for (int level = 0; level <= 2; ++level) {
        const auto left = hand_mesh::buildProceduralHandTemplate(false, level);
        const auto right = hand_mesh::buildProceduralHandTemplate(true, level);
        verifyManifoldAndWinding(left, "left procedural mesh");
        verifyManifoldAndWinding(right, "right procedural mesh");
        require(left.rest_vertices.size() == right.rest_vertices.size(), "L/R vertex count mismatch");
        require(left.indices.size() == right.indices.size(), "L/R index count mismatch");
    }

    const auto left = hand_mesh::buildProceduralHandTemplate(false, 2);
    const auto right = hand_mesh::buildProceduralHandTemplate(true, 2);

    // Check middle-finger proximal cross-section radius matches collision capsule radius closely.
    {
        const Vec3 mcp = left.rest_joints[9], pip = left.rest_joints[10];
        const float mid_x = 0.5f * (mcp[0] + pip[0]);
        float r_sum = 0.0f;
        int r_count = 0;
        for (const auto& v : left.rest_vertices) {
            if (std::abs(v[0] - mid_x) < 0.004f && std::abs(v[1] - mcp[1]) < 0.011f) {
                const float dy = v[1] - mcp[1];
                const float dz = v[2] - mcp[2];
                r_sum += std::sqrt(dy * dy + dz * dz);
                ++r_count;
            }
        }
        require(r_count >= 12, "missing middle-finger vertices near proximal mid");
        const float measured_r = r_sum / float(r_count);
        const float expected_r = 0.5f * (hand_collision::kFingerJointRadii[2][0] + hand_collision::kFingerJointRadii[2][1]);
        require(std::abs(measured_r - expected_r) < 0.0015f,
                "subdivided finger radius drifted from collision capsule radius");
    }

    // 1. Rest-pose skinning reproduces rest vertices and smooth non-inverted outward normals.
    hand_mesh::SkinnedHandMesh skinned;
    hand_mesh::skinHandMesh(left, left.rest_joints, skinned);
    require(skinned.positions.size() == left.rest_vertices.size(), "skinned position count mismatch");
    for (size_t i = 0; i < left.rest_vertices.size(); ++i) {
        require(length(sub(skinned.positions[i], left.rest_vertices[i])) < 1e-4f,
                "rest-pose skinning altered rest vertex");
        const float nn = length(skinned.normals[i]);
        require(std::abs(nn - 1.0f) < 1e-4f, "non-unit vertex normal");
    }
    require(signedVolume(skinned.positions, left.indices) > 1.0e-4, "rest skinned volume flipped");
    for (size_t t = 0; t + 2 < left.indices.size(); t += 3) {
        const Vec3 a = skinned.positions[left.indices[t]];
        const Vec3 b = skinned.positions[left.indices[t + 1]];
        const Vec3 c = skinned.positions[left.indices[t + 2]];
        const Vec3 fn = hand_mesh::detail::normalize(cross(sub(b, a), sub(c, a)));
        for (int k = 0; k < 3; ++k) {
            require(dot(fn, skinned.normals[left.indices[t + k]]) > 0.3f,
                    "inverted or folded corner normal on smooth rest mesh");
        }
    }

    // 2. Rigid world rotation + translation moves the skinned mesh rigidly.
    {
        const auto R = hand_mesh::detail::mat3FromAxisAngle({0.3f, 0.8f, -0.5f}, 1.25f);
        const Vec3 T{0.25f, -0.15f, -0.42f};
        Joints21 moved{};
        for (int i = 0; i < 21; ++i) moved[i] = add(R.apply(left.rest_joints[i]), T);
        hand_mesh::skinHandMesh(left, moved, skinned);
        for (size_t i = 0; i < left.rest_vertices.size(); ++i) {
            const Vec3 expected = add(R.apply(left.rest_vertices[i]), T);
            require(length(sub(skinned.positions[i], expected)) < 2e-4f,
                    "rigid transform skinning mismatch");
        }
        // Check right hand mirrors cleanly under Y-reflection.
        Joints21 moved_r{};
        for (int i = 0; i < 21; ++i) {
            Vec3 jr = left.rest_joints[i];
            jr[1] = -jr[1];
            moved_r[i] = add(R.apply(jr), T);
        }
        hand_mesh::SkinnedHandMesh skinned_r;
        hand_mesh::skinHandMesh(right, moved_r, skinned_r);
        require(signedVolume(skinned_r.positions, right.indices) > 1.0e-4,
                "right-hand skinned signed volume negative");
    }

    // 3. Curled fist (90 deg at MCP, 85 deg at PIP, 60 deg at DIP) + 1.3x longer fingers:
    //    must stay finite, preserve positive volume, and place fingertip mesh right at tracked tips.
    {
        Joints21 curled = left.rest_joints;
        for (int f = 1; f <= 4; ++f) {
            const int j0 = hand_collision::kChains[f][0];
            const int j1 = hand_collision::kChains[f][1];
            const int j2 = hand_collision::kChains[f][2];
            const int j3 = hand_collision::kChains[f][3];
            const float l0 = length(sub(left.rest_joints[j1], left.rest_joints[j0])) * 1.30f;
            const float l1 = length(sub(left.rest_joints[j2], left.rest_joints[j1])) * 1.30f;
            const float l2 = length(sub(left.rest_joints[j3], left.rest_joints[j2])) * 1.30f;
            // Flex toward palmar (-Z) around +Y (ulnar) axis.
            const Vec3 d0 = {std::cos(0.95f), 0.0f, -std::sin(0.95f)};
            const Vec3 d1 = {std::cos(2.05f), 0.0f, -std::sin(2.05f)};
            const Vec3 d2 = {std::cos(2.85f), 0.0f, -std::sin(2.85f)};
            curled[j1] = add(curled[j0], mul(d0, l0));
            curled[j2] = add(curled[j1], mul(d1, l1));
            curled[j3] = add(curled[j2], mul(d2, l2));
        }
        hand_mesh::skinHandMesh(left, curled, skinned);
        for (size_t i = 0; i < skinned.positions.size(); ++i) {
            require(std::isfinite(skinned.positions[i][0] + skinned.positions[i][1] + skinned.positions[i][2]),
                    "non-finite curled mesh vertex");
            require(std::abs(length(skinned.normals[i]) - 1.0f) < 1e-3f,
                    "non-unit curled mesh normal");
        }
        require(signedVolume(skinned.positions, left.indices) > 1.0e-4,
                "curled fist mesh collapsed or inverted");
        // Verify each fingertip joint is closely enveloped by skinned fingertip vertices.
        for (int tip : {8, 12, 16, 20}) {
            float nearest = 1e9f;
            for (const auto& p : skinned.positions) nearest = std::min(nearest, length(sub(p, curled[tip])));
            require(nearest < 0.0085f, "skinned fingertip surface did not track scaled curled tip");
        }
    }

    // 4. FRHMESH1 binary round-trip + MANO posedirs activation check.
    {
        auto with_pd = hand_mesh::buildProceduralHandTemplate(true, 1);
        with_pd.posedirs.assign(with_pd.rest_vertices.size() * 3 * 135, 0.0f);
        // Set a deterministic non-zero posedir on vertex 0 for bone 4 (Index MCP) entry (0,0).
        // Feature index for bone b=4 is (b - 1) * 9 = 27.
        with_pd.posedirs[0 * (3 * 135) + 2 * 135 + 27] = 0.015f;

        const auto tmp = std::filesystem::temp_directory_path() / "test_frame_hand_mesh.hmesh";
        hand_mesh::saveHandMeshTemplate(tmp.string(), with_pd);
        const auto loaded = hand_mesh::loadHandMeshTemplate(tmp.string());
        std::filesystem::remove(tmp);

        require(loaded.from_mano && loaded.is_right, "loaded MANO metadata mismatch");
        require(loaded.rest_vertices.size() == with_pd.rest_vertices.size(), "loaded vert count mismatch");
        require(loaded.indices == with_pd.indices, "loaded triangle indices mismatch");
        require(loaded.posedirs.size() == with_pd.posedirs.size(), "loaded posedirs size mismatch");

        // At rest pose, R_rel - I == 0 -> posedir contributes 0.
        hand_mesh::SkinnedHandMesh rest_s, bent_s, no_pd_bent;
        hand_mesh::skinHandMesh(loaded, loaded.rest_joints, rest_s);
        require(length(sub(rest_s.positions[0], loaded.rest_vertices[0])) < 1e-4f,
                "posedir altered rest vertex at zero pose");

        // Bend Index MCP by 60 deg -> R_rel(0,0) - 1 = cos(60) - 1 = -0.5 -> vertex 0 shifts in Z!
        Joints21 bent = loaded.rest_joints;
        const auto rot = hand_mesh::detail::mat3FromAxisAngle({0, -1, 0}, 1.0472f);
        for (int k : {6, 7, 8}) {
            bent[k] = add(bent[5], rot.apply(sub(loaded.rest_joints[k], loaded.rest_joints[5])));
        }
        auto without_pd = loaded;
        without_pd.posedirs.clear();
        hand_mesh::skinHandMesh(loaded, bent, bent_s);
        hand_mesh::skinHandMesh(without_pd, bent, no_pd_bent);
        const float pd_shift = length(sub(bent_s.positions[0], no_pd_bent.positions[0]));
        require(pd_shift > 0.003f && pd_shift < 0.015f, "MANO posedirs did not activate on bent joint");
    }

    // 5. 26-joint Mercury mapping check.
    {
        std::array<Vec3, 26> j26{};
        for (int i = 0; i < 26; ++i) j26[i] = {float(i), 0.0f, 0.0f};
        const Joints21 j21 = hand_mesh::map26To21(j26);
        require(j21[0][0] == 1.0f && j21[4][0] == 5.0f && j21[5][0] == 7.0f && j21[20][0] == 25.0f,
                "map26To21 index mapping wrong");
    }
}

void testFingerCollision() {
    const Joints21 open_left = hand_mesh::detail::canonicalLeftRestJoints();

    // 1. Clean open hand: zero penetration -> zero modification to joints!
    {
        std::vector<Joints21> hands{open_left};
        std::vector<bool> rights{false};
        require(hand_collision::maxFingerPenetration(hands, rights) == 0.0f,
                "canonical open hand unexpectedly colliding");
        const bool moved = hand_collision::resolveHandCollisions(hands, rights);
        require(!moved, "clean open hand should not be modified");
        for (int i = 0; i < 21; ++i) {
            require(length(sub(hands[0][i], open_left[i])) == 0.0f, "clean open hand joint shifted");
        }
    }

    // 2. Adjacent finger crossing: swing Index finger right across Middle finger!
    {
        Joints21 crossed = open_left;
        // Swing Index (+Y ulnar) by +25 degrees around Z so Index slices straight through Middle.
        const auto swing = hand_mesh::detail::mat3FromAxisAngle({0, 0, 1}, 0.45f);
        for (int k : {6, 7, 8}) {
            crossed[k] = add(crossed[5], swing.apply(sub(open_left[k], open_left[5])));
        }
        std::vector<Joints21> hands{crossed};
        std::vector<bool> rights{false};
        const float pen_before = hand_collision::maxFingerPenetration(hands, rights);
        require(pen_before > 0.012f, "test setup failed to produce Index-Middle collision");

        const bool resolved = hand_collision::resolveHandCollisions(hands, rights);
        require(resolved, "resolver failed to report collision");
        const float pen_after = hand_collision::maxFingerPenetration(hands, rights);
        require(pen_after < 0.0004f, "Index-Middle penetration not resolved");
        verifyBoneLengths(crossed, hands[0], 1e-5f, "Index-Middle collision altered bone lengths");
        // Palm / MCP anchors must stay fixed.
        for (int anchor : {0, 1, 5, 9, 13, 17}) {
            require(length(sub(hands[0][anchor], crossed[anchor])) == 0.0f, "palm anchor drifted");
        }
    }

    // 3. Thumb-Index pinch over-penetration (thumb tip pushed right into index tip).
    {
        Joints21 pinch = open_left;
        // Curl Index and Thumb so their fingertips overlap tightly in space.
        auto aim_chain = [&](int f, Vec3 target_dir_0, Vec3 target_dir_1, Vec3 target_dir_2) {
            const int j0 = hand_collision::kChains[f][0];
            const int j1 = hand_collision::kChains[f][1];
            const int j2 = hand_collision::kChains[f][2];
            const int j3 = hand_collision::kChains[f][3];
            const float l0 = length(sub(open_left[j1], open_left[j0]));
            const float l1 = length(sub(open_left[j2], open_left[j1]));
            const float l2 = length(sub(open_left[j3], open_left[j2]));
            pinch[j1] = add(pinch[j0], mul(hand_mesh::detail::normalize(target_dir_0), l0));
            pinch[j2] = add(pinch[j1], mul(hand_mesh::detail::normalize(target_dir_1), l1));
            pinch[j3] = add(pinch[j2], mul(hand_mesh::detail::normalize(target_dir_2), l2));
        };
        aim_chain(0, {0.72f, -0.05f, -0.69f}, {0.75f, 0.04f, -0.66f}, {0.78f, 0.08f, -0.62f});
        aim_chain(1, {0.55f, -0.05f, -0.83f}, {-0.15f, -0.05f, -0.98f}, {-0.75f, 0.00f, -0.66f});
        std::vector<Joints21> hands{pinch};
        std::vector<bool> rights{false};
        const float pen_before = hand_collision::maxFingerPenetration(hands, rights);
        require(pen_before > 0.004f, "pinch test setup did not collide");
        require(hand_collision::resolveHandCollisions(hands, rights), "pinch collision not resolved");
        require(hand_collision::maxFingerPenetration(hands, rights) < 0.0005f,
                "pinch penetration remained after solve");
        verifyBoneLengths(pinch, hands[0], 1e-5f, "pinch solve altered bone lengths");
    }

    // 4. Curled fingertip piercing through palm: must exit on PALMAR (-Z) side, never dorsal (+Z)!
    {
        Joints21 fist = open_left;
        const int j0 = 9, j1 = 10, j2 = 11, j3 = 12;
        const float l0 = length(sub(open_left[j1], open_left[j0]));
        const float l1 = length(sub(open_left[j2], open_left[j1]));
        const float l2 = length(sub(open_left[j3], open_left[j2]));
        // Curl middle finger sharply back so the distal tip punches past z=0 into dorsal side (+Z)
        // directly over the center of the palm (x ~ 45 mm).
        fist[j1] = add(fist[j0], mul(hand_mesh::detail::normalize({-0.65f, 0.0f, -0.76f}), l0));
        fist[j2] = add(fist[j1], mul(hand_mesh::detail::normalize({-0.55f, 0.0f, 0.83f}), l1));
        fist[j3] = add(fist[j2], mul(hand_mesh::detail::normalize({-0.20f, 0.0f, 0.98f}), l2));
        require(fist[j3][2] > 0.0f, "fist test setup tip did not pierce past palm midplane");

        std::vector<Joints21> hands{fist};
        std::vector<bool> rights{false};
        require(hand_collision::resolveHandCollisions(hands, rights), "palm collision not detected");
        require(hand_collision::maxFingerPenetration(hands, rights) < 0.0005f,
                "palm penetration remained after solve");
        require(hands[0][j3][2] < -0.010f,
                "curled fingertip popped out dorsal side instead of palmar surface");
        verifyBoneLengths(fist, hands[0], 1e-5f, "palm collision altered bone lengths");
    }

    // 5. Degenerate exact centerline overlap (zero distance): no NaNs, clean separation!
    {
        Joints21 overlap = open_left;
        // Force Index proximal/middle/distal onto exact Middle finger line.
        overlap[6] = add(overlap[5], sub(open_left[10], open_left[5]));
        // Re-enforce Index's exact lengths pointing directly onto Middle's joints.
        const float l0 = length(sub(open_left[6], open_left[5]));
        const float l1 = length(sub(open_left[7], open_left[6]));
        const float l2 = length(sub(open_left[8], open_left[7]));
        overlap[6] = add(overlap[5], mul(hand_mesh::detail::normalize(sub(open_left[10], open_left[5])), l0));
        overlap[7] = add(overlap[6], mul(hand_mesh::detail::normalize(sub(open_left[11], open_left[10])), l1));
        overlap[8] = add(overlap[7], mul(hand_mesh::detail::normalize(sub(open_left[12], open_left[11])), l2));

        std::vector<Joints21> hands{overlap};
        std::vector<bool> rights{false};
        require(hand_collision::resolveHandCollisions(hands, rights), "overlap not resolved");
        for (const auto& p : hands[0]) {
            require(std::isfinite(p[0] + p[1] + p[2]), "NaN in degenerate overlap solve");
        }
        require(hand_collision::maxFingerPenetration(hands, rights) < 0.0005f,
                "degenerate overlap penetration remained");
        verifyBoneLengths(overlap, hands[0], 1e-5f, "degenerate overlap altered bone lengths");
    }

    // 6. Two-hand inter-hand collision: left and right fingertips pushed through each other.
    {
        Joints21 left_h = open_left;
        Joints21 right_h = open_left;
        // Mirror right hand and point its fingers straight into the left hand's fingertips.
        for (int i = 0; i < 21; ++i) {
            right_h[i] = {0.32f - open_left[i][0], -open_left[i][1], open_left[i][2]};
        }
        std::vector<Joints21> hands{left_h, right_h};
        std::vector<bool> rights{false, true};
        const float pen_before = hand_collision::maxFingerPenetration(hands, rights);
        require(pen_before > 0.010f, "inter-hand test setup did not collide");
        require(hand_collision::resolveHandCollisions(hands, rights), "inter-hand collision not resolved");
        const float pen_after = hand_collision::maxFingerPenetration(hands, rights);
        require(pen_after < 0.0005f, "inter-hand penetration remained after solve");
        verifyBoneLengths(left_h, hands[0], 1e-5f, "inter-hand solve altered left bone lengths");
        verifyBoneLengths(right_h, hands[1], 1e-5f, "inter-hand solve altered right bone lengths");
    }
}

void testAuxButtonDebouncer() {
    frame_input::AuxButtonDebouncer db(frame_input::kDefaultAuxKeyCode, 250000000ull);
    const uint64_t t0 = 1000000000ull;

    // Wrong event type or wrong key code must be ignored.
    require(!db.feed(0, frame_input::kDefaultAuxKeyCode, 1, t0), "non-EV_KEY triggered");
    require(!db.feed(frame_input::kEventTypeKey, 115, 1, t0), "wrong keycode triggered");
    // Release and auto-repeat must be ignored.
    require(!db.feed(frame_input::kEventTypeKey, frame_input::kDefaultAuxKeyCode, 0, t0), "release triggered");
    require(!db.feed(frame_input::kEventTypeKey, frame_input::kDefaultAuxKeyCode, 2, t0), "repeat triggered");

    // Genuine press edge triggers once.
    require(db.feed(frame_input::kEventTypeKey, frame_input::kDefaultAuxKeyCode, 1, t0),
            "valid aux press did not trigger");
    // Hardware bounce within 250 ms is suppressed.
    require(!db.feed(frame_input::kEventTypeKey, frame_input::kDefaultAuxKeyCode, 1, t0 + 50000000ull),
            "bounce 50 ms after press was not suppressed");
    require(!db.feed(frame_input::kEventTypeKey, frame_input::kDefaultAuxKeyCode, 1, t0 + 249999999ull),
            "bounce just inside debounce window was not suppressed");
    // Release followed by fresh press after debounce window triggers again.
    require(!db.feed(frame_input::kEventTypeKey, frame_input::kDefaultAuxKeyCode, 0, t0 + 260000000ull),
            "release triggered second toggle");
    require(db.feed(frame_input::kEventTypeKey, frame_input::kDefaultAuxKeyCode, 1, t0 + 300000000ull),
            "second press after debounce window did not trigger");
}

void benchmarkRuntimeCost() {
    const auto left_tpl = hand_mesh::buildProceduralHandTemplate(false, 2);
    const auto right_tpl = hand_mesh::buildProceduralHandTemplate(true, 2);
    const Joints21 base_l = left_tpl.rest_joints;
    const Joints21 base_r = right_tpl.rest_joints;

    // Slight Index-Middle overlap to exercise active collision solve + skinning.
    Joints21 col_l = base_l;
    const auto swing = hand_mesh::detail::mat3FromAxisAngle({0, 0, 1}, 0.35f);
    for (int k : {6, 7, 8}) col_l[k] = add(col_l[5], swing.apply(sub(base_l[k], base_l[5])));
    Joints21 col_r = base_r;
    for (int i = 0; i < 21; ++i) col_r[i][0] += 0.35f;

    hand_mesh::SkinnedHandMesh out;
    constexpr int kIters = 500;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        std::vector<Joints21> hands{col_l, col_r};
        std::vector<bool> rights{false, true};
        hand_collision::resolveHandCollisions(hands, rights);
        hand_mesh::skinHandMesh(left_tpl, hands[0], out);
        hand_mesh::skinHandMesh(right_tpl, hands[1], out);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    std::printf("Hand mesh (%zu verts, %zu tris/hand) + 2-hand collision + DQS skinning: %.1f us/frame (host)\n",
                left_tpl.rest_vertices.size(), left_tpl.indices.size() / 3, us);
}

}  // namespace

int main() {
    testProceduralHandMesh();
    testFingerCollision();
    testAuxButtonDebouncer();
    benchmarkRuntimeCost();
    std::cout << "Hand mesh, finger collision, MANO loader and aux button tests: PASS\n";
    return 0;
}
