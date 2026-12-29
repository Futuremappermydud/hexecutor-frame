// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// The daemon's Backend: keeps clients' models in the slots of one device session.
#include "hexecutor/broker.hpp"
#include <atomic>
#include <functional>
#include <mutex>

namespace hexecutor {
struct NamedProgram {
    std::string name;
    Program program;
};

// The parts of Session the backend uses, so tests can stand in for the device.
class DeviceSession {
  public:
    virtual ~DeviceSession() = default;
    virtual std::vector<Bytes> run(const std::vector<Buffer> &, size_t index, double &dsp_ms) = 0;
    virtual void reset_state() = 0;
    virtual size_t state_bytes() const = 0;
    virtual void close() = 0; // throws DeviceLost unless the DSP is verifiably restored
};
using SessionFactory = std::function<std::unique_ptr<DeviceSession>(const std::vector<Program> &,
                                                                    const Artifacts &)>;
std::unique_ptr<DeviceSession> open_device_session(const std::vector<Program> &, const Artifacts &);
// Runs every program on the portable CPU reference and never opens the device.
std::unique_ptr<DeviceSession> open_reference_session(const std::vector<Program> &,
                                                      const Artifacts &);

// A failed job closes the session, which checks the DSP. If it is in order, the next job opens a new
// session. If not, the backend refuses all further work: that needs recovery by hand
// (docs/hexecutor/operations.md), never an automatic reopen. A job that finds the DSP busy (guest
// mode) did not run, so it changes nothing.
class SessionBackend : public broker::Backend {
  public:
    static constexpr size_t max_slots = 8;
    static constexpr unsigned max_failures = 3; // in a row, before a model must be loaded again

    // Guest mode's limits apply when artifacts.guest_mode is set, on the CPU reference too, and
    // startup graphs that break them throw. `mode` is what clients are told.
    SessionBackend(std::vector<NamedProgram> startup, Artifacts artifacts,
                   SessionFactory open = open_device_session,
                   broker::Mode mode = broker::Mode::exclusive);
    ~SessionBackend() override;

    std::vector<broker::GraphInfo> graphs() const override;
    std::vector<Bytes> run(size_t slot, const std::vector<Buffer> &inputs, double &dsp_ms) override;
    std::vector<Bytes> run_timed(size_t slot, const std::vector<Buffer> &inputs, double &dsp_ms,
                                 double &setup_ms) override;
    bool holds_device() const override { return bool(session_); }
    bool idle(const std::vector<broker::Use> &use) override;
    void release() override;
    void reset_state() override;
    size_t state_bytes() const override;
    Registered register_graph(const Bytes &image, const Bytes &constants,
                              const std::vector<broker::Use> &use) override;
    broker::Mode mode() const override { return mode_; }
    bool available(std::string &reason) const override;

    // These two may be called from other threads. After trip(), the executor thread closes any open
    // session (through Server::release_device()) and goes back to the one-second wake rotation.
    void trip() { tripped_ = true; }
    void hold_session(bool hold) { hold_ = hold; }

  private:
    struct Slot {
        std::string name; // empty: the slot is free to fill
        Program program;
        std::string identity;
        std::filesystem::path files; // empty for startup graphs
        size_t state_bytes = 0;
        size_t pool_bytes = 0; // guest mode: its part of guest_pool_bytes
        unsigned failures = 0;
        uint64_t last_used = 0;
        size_t index = 0; // in the open session
    };
    broker::GraphInfo info(const Slot &) const;
    void measure(Slot &) const;
    std::string capacity_problem(const std::vector<const Slot *> &) const;
    void require_device() const;
    void open_session();
    void close_session(const char *reason);
    void lose_device(const std::string &what);
    void clear(Slot &);

    std::vector<Slot> slots_;
    Artifacts artifacts_;
    SessionFactory open_;
    const broker::Mode mode_;
    std::unique_ptr<DeviceSession> session_;
    mutable std::mutex lost_mutex_;
    std::string lost_; // why the device cannot be used any more
    std::atomic<bool> tripped_{false}, hold_{false};
    // state_live_: a graph has written saved state since the session opened or was reset.
    bool state_live_ = false, state_lost_ = false;
    uint64_t clock_ = 0, next_name_ = 0;
};
} // namespace hexecutor
