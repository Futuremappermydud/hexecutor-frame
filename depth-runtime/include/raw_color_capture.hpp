#pragma once
// CPU-only capture of the colour passthrough pair straight from the camera driver's V4L2 buffers
// (/dev/video0 left, /dev/video3 right), as delivered by the ISP: NV12, 2464x2464, full range, before the
// Arcturus provider's GPU look/denoise pass. Read-only: duplicates the owner's FDs via pidfd_getfd, never
// queues/dequeues, never touches the GPU. (Reading vrcompositor's processed ring on the GPU instead got
// vrcompositor killed with SIGXCPU, 2026-12-03.)
//
// Buffer layout (measured 2026-12-03): one 12,353,536-byte plane = 3712 rows x 3328-byte stride;
// Y rows 0..2463, interleaved UV rows 2464..3695, then padding. The driver reports bytesperline 2464,
// which is the payload width, not the stride. The second V4L2 plane (1 MB) is ISP metadata and unused.
//
// The driver cycles 16 buffers per eye, so a completed frame stays intact for ~13 frames (~220 ms at
// 60 Hz) even after the owner re-queues it. nearest() can therefore pick any recent frame.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace FrameSpatial {

struct RawColorPair {
    uint32_t leftSeq = 0, rightSeq = 0;
    int64_t leftRawNs = 0, rightRawNs = 0;  // V4L2 end of readout, CLOCK_MONOTONIC_RAW
    uint32_t skippedSequences = 0;          // left-eye camera frames since the previous returned pair, minus one
};

class RawColorCapture {
public:
    static constexpr int Width = 2464, Height = 2464;
    RawColorCapture();
    ~RawColorCapture();
    bool initialize();
    // Blocks until the newest completed pair is newer than the last one returned, copies it.
    bool newest(RawColorPair& out, int timeoutMs);
    // The completed pair whose left end of readout is closest to targetRawNs. Waits until a pair at or
    // after the target exists (no later one can be closer) or the clock passes target + settleNs.
    bool nearest(RawColorPair& out, int64_t targetRawNs, int64_t settleNs, int timeoutMs);
    // Pixels of the last returned pair, tightly packed NV12 (Y then interleaved UV, width 2464).
    const std::vector<uint8_t>& leftY() const;
    const std::vector<uint8_t>& leftUV() const;
    const std::vector<uint8_t>& rightY() const;
    const std::vector<uint8_t>& rightUV() const;
    int ownerPid() const;
    const std::string& lastError() const;
    uint64_t tornCopies() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace FrameSpatial
