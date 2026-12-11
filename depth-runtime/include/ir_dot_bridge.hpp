#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>
#include "ir_dot_result.hpp"
#include "ir_dot_pulse.hpp"

namespace FrameSpatial {

using IrBridgeReply = IrDotResult;

// Owns the Python refine process. Any failed exchange kills the process, because
// a partial transfer leaves the stream unframed. The next exchange respawns it
// after a growing backoff, so the protocol can never run desynchronised.
class IrBridgeClient {
public:
    explicit IrBridgeClient(const std::atomic<bool>* keepRunning) : keepRunning_(keepRunning) {}
    ~IrBridgeClient() { stop(); }
    IrBridgeClient(const IrBridgeClient&) = delete;
    IrBridgeClient& operator=(const IrBridgeClient&) = delete;

    bool start();
    void stop();
    bool exchange(const float* disparity, const uint8_t* uncertainty, const uint8_t* left,
                  const uint8_t* right, IrBridgeReply& reply);
    bool connected() const { return fd_ >= 0; }
    const std::string& lastError() const { return error_; }
    int transferTimeoutMs = 8000;
    int spawnCount() const { return spawns_; }

private:
    bool transfer(void* data, size_t bytes, bool sending);
    bool sendRequest(const float* disparity, const uint8_t* uncertainty, const uint8_t* left,
                     const uint8_t* right, uint32_t sequence);
    bool receiveReply(IrBridgeReply& reply, uint32_t sequence);
    void fail();

    const std::atomic<bool>* keepRunning_;
    int fd_ = -1, pid_ = -1, spawns_ = 0;
    uint32_t sequence_ = 0;
    int backoffMs_ = 0;
    std::chrono::steady_clock::time_point retryAfter_{};
    std::string error_;
};

}  // namespace FrameSpatial
