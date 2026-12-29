// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// CDSP broker, phase 1 (docs/hexecutor/broker.md): one process owns the device
// session and schedules every client's tensor-graph jobs through one queue.
#include "hexecutor/executor.hpp"
#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hexecutor::broker {
using Clock = std::chrono::steady_clock;

constexpr uint32_t protocol_version = 1;

// Lower value runs first when deadlines tie.
enum class Class : uint32_t { tracking = 0, interactive = 1, bulk = 2 };
enum class Status : uint32_t { ok = 0, replaced, expired, error, busy };
const char *to_string(Status);

enum class Mode : uint32_t { exclusive = 0, guest = 1, reference = 2 };
const char *to_string(Mode);

// Thrown by a Backend when the device is temporarily busy (e.g. guest mode).
using BusyError = hexecutor::BusyError;

struct ServerStatus {
    uint32_t protocol_version = hexecutor::broker::protocol_version;
    bool available = true;
    Mode mode = Mode::exclusive;
    bool device_held = false;
    uint32_t active_clients = 0;
    uint32_t active_streams = 0;
    uint32_t queued_jobs = 0;
    double utilization = 0;
    double utilization_limit = 0.7;
    std::vector<std::string> graphs;
    std::string error; // non-empty when unavailable / failed
};

struct StreamSpec {
    std::string graph;        // graph name registered with the broker
    Class cls = Class::interactive;
    double period_ms = 0;     // expected arrival period; 0 = sporadic (not admitted by rate)
    double deadline_ms = 100; // relative to submit; a job not started by then is expired
    double cost_hint_ms = 0;  // required (> 0) for periodic streams until the graph is measured
    bool latest_only = true;  // a newer submit replaces this stream's queued job
};

struct Result {
    Status status = Status::error;
    std::vector<Bytes> outputs;
    double queue_ms = 0, run_ms = 0, dsp_ms = 0;
    std::string error;
};

// What the broker runs. The daemon wraps a hexecutor::Session; tests inject fakes.
struct GraphInfo {
    std::string name;
    std::vector<size_t> input_bytes, output_bytes;
    size_t state_bytes = 0;
};
class Backend {
  public:
    virtual ~Backend() = default;
    virtual std::vector<GraphInfo> graphs() const = 0;
    // Runs one graph. dsp_ms is the device's own time when known, else 0.
    virtual std::vector<Bytes> run(size_t graph, const std::vector<Buffer> &inputs,
                                   double &dsp_ms) = 0;
    // Like run(), also reporting one-off setup/session-open overhead in setup_ms so
    // admission cost averages reflect steady-state job execution time.
    virtual std::vector<Bytes> run_timed(size_t graph, const std::vector<Buffer> &inputs,
                                         double &dsp_ms, double &setup_ms) {
        setup_ms = 0;
        return run(graph, inputs, dsp_ms);
    }
    // Called after the queue has been empty for the idle timeout: release the device.
    virtual void idle() {}
    // Forced release for a stock firmware job; unlike idle(), cannot be pinned.
    virtual void release() { idle(); }
    // Reset any persistent state held by the backend (e.g. KV caches or accumulators).
    // When supports_per_client_state() is false, the broker refuses reset_state() while
    // another client holds an active stream on the backend.
    virtual void reset_state() {}
    virtual bool supports_per_client_state() const { return false; }
    virtual void reset_client_state(uint64_t /*client*/) { reset_state(); }
    virtual size_t state_bytes() const { return 0; }
    // Register an embedded tensor graph. Called on the executor thread, between jobs.
    // Backends may deduplicate identical graphs and return the existing GraphInfo.
    virtual GraphInfo register_graph(const Bytes &, const Bytes &) {
        throw std::runtime_error("dynamic graph registration is unsupported");
    }
    // Release a dynamically registered graph once no client owns or streams it.
    // Returns true if the graph slot was freed.
    virtual bool unregister_graph(const std::string &) { return false; }
    virtual Mode mode() const { return Mode::exclusive; }
    virtual bool available(std::string &reason) const {
        reason.clear();
        return true;
    }
};

// Portable scheduling core: earliest deadline first; ties go to the more urgent
// class, then to the graph that ran last (a graph switch re-stages weights).
struct Job {
    uint64_t client = 0, ticket = 0;
    uint32_t stream = 0;
    size_t graph = 0;
    Class cls = Class::interactive;
    bool latest_only = true;
    Clock::time_point submitted, deadline;
    std::vector<Bytes> inputs;
};
class Scheduler {
  public:
    // Returns a job this submit displaced (latest_only), so it can be answered.
    std::optional<Job> submit(Job job);
    // Next job to run at `now`; jobs whose deadline passed are moved to `expired`.
    std::optional<Job> next(Clock::time_point now, std::vector<Job> &expired);
    // Remove every queued job of a client (disconnect) or of one of its streams.
    std::vector<Job> drop(uint64_t client, std::optional<uint32_t> stream = std::nullopt);
    size_t size() const { return queue_.size(); }
    // Jobs of one client (or one stream) still queued (not yet running).
    size_t queued(uint64_t client) const {
        size_t n = 0;
        for (const auto &j : queue_)
            n += j.client == client;
        return n;
    }
    size_t queued(uint64_t client, uint32_t stream) const {
        size_t n = 0;
        for (const auto &j : queue_)
            n += (j.client == client && j.stream == stream);
        return n;
    }
    size_t queued_for_graph(size_t graph) const {
        size_t n = 0;
        for (const auto &j : queue_)
            n += j.graph == graph;
        return n;
    }
    void ran(size_t graph) { last_graph_ = graph; have_last_ = true; }

  private:
    std::deque<Job> queue_;
    size_t last_graph_ = 0;
    bool have_last_ = false;
};

// Utilization-based admission over periodic streams.
class Admission {
  public:
    explicit Admission(double limit = 0.7) : limit_(limit) {}
    // cost_ms: measured cost of the graph if known, else the stream's hint (> 0 required).
    bool admit(uint64_t key, double period_ms, double cost_ms);
    void release(uint64_t key);
    double utilization() const;

  private:
    double limit_;
    std::map<uint64_t, double> load_;
};

struct ServerOptions {
    std::filesystem::path socket;
    double idle_close_ms = 2000;        // release the device after this long with nothing queued
    double utilization_limit = 0.7;
    double client_io_timeout_ms = 5000; // drop clients stalled mid-read or mid-write
    size_t max_queue_depth = 64;        // global queued job cap across all clients
    size_t max_client_queue = 32;       // queued job cap per client
    size_t max_stream_queue = 8;        // queued job cap per non-latest_only stream
    size_t max_client_outbox_frames = 64;
    size_t max_client_outbox_bytes = 64u << 20;
};

// Unix-socket server: one I/O thread, one executor thread, one Backend.
class Server {
  public:
    Server(std::unique_ptr<Backend>, ServerOptions);
    ~Server();
    void start();
    void stop(); // drains nothing: queued jobs are answered with Status::error
    // Ask the executor to call Backend::release() before its next job, even if
    // work is queued. Safe from any thread; used when the device must be let go.
    void release_device();
    struct GraphStats {
        uint64_t runs = 0;
        double mean_run_ms = 0, mean_dsp_ms = 0;
        size_t state_bytes = 0;
    };
    std::vector<GraphStats> stats() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Client {
  public:
    explicit Client(const std::filesystem::path &socket);
    ~Client();
    Client(const Client &) = delete;
    Client &operator=(const Client &) = delete;
    struct Stream {
        uint32_t id = 0;
        std::vector<size_t> input_bytes, output_bytes;
    };
    // Verify wire protocol compatibility with the broker; returns server protocol_version.
    uint32_t hello(const std::string &client_name = {});
    // Query broker availability, mode, active load and registered graphs without blocking on DSP runs.
    ServerStatus status();
    Stream open(const StreamSpec &);
    std::string register_graph(const Bytes &image, const Bytes &constants);
    void close(const Stream &);
    uint64_t submit(const Stream &, const std::vector<Buffer> &inputs);
    Result wait(uint64_t ticket);
    // Bounded wait: returns std::nullopt if no reply for ticket arrives within timeout.
    std::optional<Result> wait_for(uint64_t ticket, std::chrono::milliseconds timeout);
    // submit + wait; throws unless the result is ok. Drop-in for Session::run.
    std::vector<Bytes> run(const Stream &, const std::vector<Buffer> &inputs);
    // Request that the broker server reset persistent state in the backend.
    // Refused when another client holds an active stream on a shared-state backend.
    void reset_state();

  private:
    int fd_ = -1;
    uint64_t next_ticket_ = 1;
    std::map<uint64_t, Result> pending_;
};
} // namespace hexecutor::broker
