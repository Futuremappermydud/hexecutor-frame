#pragma once

// Tag-free RGB stereo and IR-to-RGB rotation calibration.
//
// The IR motion-stereo yaw scan (ir_motion_stereo_yaw.hpp) gives IR points whose distance comes
// from tracked head motion, not from the IR stereo yaw. Those points are lifted to world
// coordinates with the exposure-time head pose and projected into RGB frames captured during the
// same scan. Each point is found in the RGB-left rectified image by a cross-modal patch match (the
// IR patch is warped through a plane at the point's depth) and in the RGB-right image by a
// same-modality match against RGB-left. Small rotation corrections of the two rectified RGB
// cameras then minimize the reprojection error, with translations held at their factory values.
//
// The RGB stereo correction depends only on the left and right observations of one frame, so it is
// insensitive to RGB exposure-time error (both eyes share the readout). The IR-to-RGB correction
// also absorbs RGB pose-timing error, so it is fitted from slow-motion frames only and reported
// with its time-split agreement.

#include "ir_motion_stereo_yaw.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace FrameSpatial {
namespace RigCal {

using Mat3d = std::array<double, 9>;  // row-major
using Vec3d = std::array<double, 3>;

struct RigidPose {
    Mat3d R{1, 0, 0, 0, 1, 0, 0, 0, 1};  // parent from child
    Vec3d t{};                           // child origin in parent
};

// Rectified RGB pinhole pair (DepthPipeline's 616 x 616 rectified images).
struct RgbRectGeometry {
    int width = 616, height = 616;
    double focal = 380.0, cx = 308.0, cy = 308.0;
    double baseline = 0.0639;  // metres, right camera at +X of the left rectified frame
    RigidPose headFromLeft;    // rectified-left camera in head coordinates
};

struct RgbFrame {
    std::int64_t exposureNs = 0;         // estimated mid-exposure, CLOCK_MONOTONIC
    RigidPose worldFromHead;             // head pose at exposureNs
    double angularSpeedDegPerS = 0;      // head angular speed around exposureNs
    const std::uint8_t* left = nullptr;  // width * height, row-major
    const std::uint8_t* right = nullptr;
};

// One IR motion-stereo keyframe: its remapped left IR image on the motion-yaw grid and pose.
struct IrKeyframe {
    int index = 0;                    // MotionYaw::Sample::i
    std::int64_t exposureNs = 0;
    MotionYaw::Reference reference;   // world from rectified IR-left
    std::vector<float> image;         // MotionYaw::kWidth * kHeight
};

struct Options {
    int templateHalf = 7;             // 15 x 15 patches
    int searchHalf = 16;              // +-16 px in RGB-left (about +-2.4 deg)
    int stereoSearchX = 10, stereoSearchY = 4;
    double maxFrameGapMs = 45;        // IR keyframe to RGB frame
    double maxAngularSpeedDegPerS = 25;
    double minCrossScore = 0.6, minCrossMargin = 0.08;
    double minStereoScore = 0.85, minStereoMargin = 0.08;
    double minDistance = 0.4, maxDistance = 8.0;
    std::size_t minObservations = 60;
};

struct Observation {
    int keyframe = 0, frame = 0;
    double tS = 0, distance = 0;
    Vec3d world{};
    std::array<double, 2> left{}, right{};  // observed rectified pixels
    double crossScore = 0, stereoScore = 0;
    bool hasRight = false;
};

struct RotationFit {
    Vec3d omegaDeg{};          // small-angle correction in the rectified-left frame (x = pitch, y = yaw, z = roll)
    double residualPx = 0;     // robust sigma
    std::size_t used = 0;
    std::optional<Vec3d> firstHalfDeg, secondHalfDeg;
};

struct Result {
    enum class State { MoreSupport, Unstable, Ready };
    State state = State::MoreSupport;
    std::size_t candidates = 0, crossMatches = 0, stereoMatches = 0;
    std::optional<RotationFit> left;    // IR -> RGB-left (rectified-left camera in head)
    std::optional<RotationFit> right;   // IR -> RGB-right
    std::optional<Vec3d> stereoDeg;     // right minus left: the RGB stereo correction
    std::vector<Observation> observations;
    std::string message;
};

// Agreement limit between time halves for a Ready result.
constexpr double kAgreementDegrees = 0.1;

Result calibrate(const std::vector<MotionYaw::Sample>& samples, const std::vector<IrKeyframe>& keyframes,
                 const std::vector<RgbFrame>& frames, const RgbRectGeometry& geometry, double gridStep,
                 const Options& options = {});

// Applies a result to the XRService extrinsics DepthPipeline reads and writes them in the
// colorPassthroughCalibrationHistory form (one entry per key), for FRAME_STEREO_CALIBRATION.
struct Extrinsics {
    std::array<double, 7> rightFromLeft{};   // passthroughCam0FromPassthroughCam1: t xyz, q xyzw
    std::array<double, 7> frontFromRight{};  // frontCam0FromPassthroughCam0 (IR slam_right from RGB right)
};

// headFromFront: IR slam_right (frontCam0) camera in head coordinates, as DepthPipeline composes it.
Extrinsics correctedExtrinsics(const Extrinsics& nominal, const Mat3d& headFromFront, const Result& result);
std::string extrinsicsJson(const Extrinsics& extrinsics, const std::string& provenanceJson);

// Exposed for tests.
Mat3d quaternionToMatrix(const std::array<double, 4>& xyzw);
std::array<double, 4> matrixToQuaternion(const Mat3d& m);
Mat3d rotationFromVector(const Vec3d& omegaRadians);

}  // namespace RigCal
}  // namespace FrameSpatial
