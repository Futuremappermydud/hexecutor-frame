#pragma once
#include <cstdint>
#include <vector>

namespace FrameSpatial {

// Plane-aligned footprint of the fitted surface: kIrFootprintSize^2 cells of
// kIrFootprintCell metres, centred on the plane centroid.
constexpr int kIrFootprintSize = 64;
constexpr float kIrFootprintCell = 0.10f;
enum IrFootprintState : uint8_t {
    kIrCellUnobserved = 0,
    kIrCellSupported = 1,  // dots lie on the plane here
    kIrCellBlocked = 2,    // dots lie in front of the plane here: foreground
};

struct IrDotResult {
    uint32_t kept = 0;
    uint32_t inliers = 0;
    bool hasPlane = false;
    float milliseconds = 0.f;
    // Plane n.X = c, c > 0, in the rectified RGB left camera at IR capture time.
    float n[3]{}, c = 0.f, centroid[3]{}, axisU[3]{}, axisV[3]{};
    float radius = 0.f, rms = 0.f;
    std::vector<uint8_t> footprint;  // kIrFootprintSize^2, row = v, column = u
    std::vector<float> depth;        // RECT_WIDTH * RECT_HEIGHT, 0 = no observation
};

}  // namespace FrameSpatial
