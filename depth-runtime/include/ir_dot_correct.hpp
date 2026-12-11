#pragma once
#include <cstdint>
#include <vector>

namespace FrameSpatial {

// Corrects the IR depth model's disparity on dot-lit flat surfaces. The model's
// disparity seeds a narrow dot match on the 2x rectified pair, flat patches are
// fitted to the matches, and only pixels whose matches agree with a patch change.
struct IrDotCorrectConfig {
    float stepRadians = 0.f;   // model grid angle per pixel
    float offsetPx = 0.75f;    // dot disparity minus surface disparity, model pixels
    // The model bulges flat surfaces toward the camera by a roughly constant distance,
    // so its disparity error grows as the square of disparity: bulge * d^2 pixels. The
    // dot search starts with that removed, or it locks a dot repeat (~3.5 px) off up close.
    float bulge = 0.0043f;
    // Correction allowed beyond the expected bulge, away from and toward the camera.
    float maxFartherPx = 1.7f;
    float maxNearerPx = 1.2f;
    // Where the image has real structure (standard deviation of the dot-free image, in
    // grey levels) the model is usually right, so no bulge is allowed for there.
    float textureLimit = 6.f;
    // How far a result may differ from a remembered surface (see IrDotMemory).
    float maxFromKnownPx = 1.5f;
};

struct IrDotCorrectResult {
    std::vector<uint8_t> corrected;  // model grid, 1 where disparity was replaced
    size_t matched = 0, replaced = 0;
};

// highLeft/highRight are 512 x 640 rectified IR images (0 = outside the lens);
// disparity is the 256 x 320 model output and is edited in place.
// known: expected disparity on the model grid, 0 where unknown; may be null.
// textureLeft: where highLeft has had the room subtracted from it, the lit left image,
// which says where the surface has real structure; null means highLeft says that.
void irDotCorrect(const std::vector<uint8_t>& highLeft, const std::vector<uint8_t>& highRight,
                  std::vector<float>& disparity, const IrDotCorrectConfig& config, IrDotCorrectResult& result,
                  const std::vector<float>* known = nullptr,
                  const std::vector<uint8_t>* textureLeft = nullptr);

}  // namespace FrameSpatial
