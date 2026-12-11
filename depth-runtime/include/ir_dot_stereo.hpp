#pragma once

#include "ir_dot_result.hpp"

#include <memory>

namespace FrameSpatial {

class DepthPipeline;
struct TsdfPose;

// CPU stereo refinement with a cached IR rectification map.
class IrDotStereo {
public:
    IrDotStereo();
    ~IrDotStereo();

    void initialize(const DepthPipeline& rgb);
    void refine(const float* disparity, const uint8_t* uncertainty, const uint8_t* left,
                const uint8_t* right, const TsdfPose& rgbPose, const TsdfPose& irPose,
                IrDotResult& reply) const;

private:
    struct Calibration;
    std::unique_ptr<Calibration> calibration_;
};

}  // namespace FrameSpatial
