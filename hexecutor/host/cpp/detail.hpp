// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <chrono>
#include "hexecutor/executor.hpp"
#include <array>
#include <atomic>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace hexecutor::detail {
inline void require(bool yes, const std::string &message) {
    if (!yes)
        throw std::runtime_error(message);
}
template <class T> T get(const void *base, size_t offset) {
    T value;
    std::memcpy(&value, static_cast<const uint8_t *>(base) + offset, sizeof(value));
    return value;
}
template <class T> void put(void *base, size_t offset, T value) {
    std::memcpy(static_cast<uint8_t *>(base) + offset, &value, sizeof(value));
}
constexpr uint32_t ctrl = 0xa91000, work = 0xb12000, arena_offset = 0x1800000;
constexpr uint32_t arena_bytes = 0x800000, dma_bytes = 0x2000000;
// Safe tail of the dsp_service DMA buffer past FeatureNN worker 2 (0x1522000..0x1a22000)
// and eye tracking (0x1522000..0x1648000). 5.867 MiB available with no kernel module.
constexpr uint32_t guest_arena_offset = 0x1a22000, guest_arena_bytes = dma_bytes - guest_arena_offset;
// Host-only cache line between the guest stage counters (3844/3848) and session config (4096).
constexpr uint32_t guest_lock_offset = guest_arena_offset + 3968, guest_lock_cookie = 0x4c475848;
constexpr uint32_t featurenn_loaded_flag = work + 0x14; // 0xf0b12014 on DSP
constexpr uint32_t code_base = 0x87606000, payload_base = 0x87610000;
constexpr uint32_t code_offset = code_base - 0x87000000, payload_offset = payload_base - 0x87000000;
constexpr uint32_t code_bytes = 4096, payload_bytes = 0x8000, exited = 0x54495845;
class Transport {
  public:
    Transport(const Artifacts &, const std::filesystem::path &payload, bool fourth_worker = false);
    ~Transport();
    uint8_t *arena() const;
    uint32_t sequence() const;
    /* expected: the command's DSP time, or zero when unknown. It must come from
     * the DSP timer: a duration observed here would include the predicted sleep. */
    void submit(const std::function<void(uint32_t)> &prepare,
                std::chrono::microseconds expected = std::chrono::microseconds(0));
    void invoke(const std::function<void(uint32_t)> &prepare, const std::function<void()> &collect);
    void prepare_inference_after_probe(const Artifacts &, bool fourth_worker);
    void stop();
    /* Held by the session while it prepares inputs and reads results, so the
     * wake watchdog cannot end a wake in between. Recursive with submit. */
    std::unique_lock<std::recursive_mutex> lock() const;
    // Counts wakes; a new generation means the engine re-staged its VTCM state.
    uint32_t generation() const;
    uint32_t rotations() const;
    // Runs after every exit the transport starts or observes mid-session.
    void set_exit_check(std::function<void()> check);
    // Stop the watchdog thread; required before the session's final checks.
    void quiesce();
    void retain(const std::string &reason);
    void close();
    bool has_run() const;
    bool worker_errors() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// Notes in `record` that the DSP runs this loader. Throws if it has run another one since the headset
// started: the loader's page is entered before its own code can drop stale instructions.
void record_loader(const std::filesystem::path &record, const std::string &firmware_sha256,
                   const std::string &loader_sha256, const std::string &boot_id);
void verify_chunk_map(const Artifacts &, bool *restored = nullptr);
std::unique_ptr<Transport> open_verified_qnn16_transport(const Artifacts &, bool fourth_worker,
                                                        bool &restored);

struct GuestTurnTiming {
    double wait_busy_ms = 0;
    double turn_ms = 0;
    bool busy = false;
};
struct GuestLimits {
    double wait_ms = 2;    // for Valve's own jobs to finish; after that the turn reports busy
    double job_ms = 40;    // for the job; after that it is told to stop
    double stop_ms = 5000; // for it to stop; after that the DSP counts as lost
};

// Short-turn guest transport: shares the CDSP with Valve's eye and controller
// tracking without pausing eyetracking or requiring cdsp_mem.
class GuestTransport {
  public:
    GuestTransport(const Artifacts &, const std::filesystem::path &payload);
    ~GuestTransport();
    // If the last guest session was killed, frees the DSP and clears what it left there. Opening a
    // session does the same; this is for when none is about to start.
    static void recover(const Artifacts &);
    uint8_t *arena() const;
    size_t arena_size() const { return guest_arena_bytes; }
    uint32_t sequence() const;
    // Runs one job. `cancel`, if given, asks the payload to finish early. Throws DeviceLost when the
    // DSP did not come back; after any other exception it is idle again and the next turn can run.
    GuestTurnTiming run_turn(const std::function<void(uint32_t)> &prepare,
                             const std::function<void()> &collect,
                             const std::function<void()> &cancel = {},
                             bool clear_featurenn_flag = true, const GuestLimits &limits = {});
    void close();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace hexecutor::detail
