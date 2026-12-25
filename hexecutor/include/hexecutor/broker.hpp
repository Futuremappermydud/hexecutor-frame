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

// Lower value runs first when deadlines tie.
enum class Class : uint32_t { tracking = 0, interactive = 1, bulk = 2 };
enum class Status : uint32_t { ok = 0, replaced, expired, error };
const char *to_string(Status);

struct StreamSpec {
    std::string graph;        // graph name registered with the broker
    Class cls = Class::interactive;
    double period_ms = 0;     // expected arrival period; 0 = sporadic (not admitted by rate)
    double deadline_ms = 100; // relative to submit; a job not started by then is expired
    double cost_hint_ms = 0;  // used for admission until the broker has measured the graph
    bool latest_only = true;  // a newer submit replaces this stream's queued job
};

// Why a request failed, where a client can act on the difference. Sent beside the message.
enum class ErrorCode : uint32_t {
    general = 0,
    model,        // this daemon cannot run the model
    capacity,     // other clients' models leave no room; may work once they unload
    device,       // the job failed, and the DSP was put back in order; later jobs may work
    device_lost,  // the DSP needs recovery, usually a reboot; nothing runs until then
    state_lost,   // the model's saved state is gone; reset_state() starts it afresh
    disconnected, // set by Client: the connection has ended; connect again
};
struct Error : std::runtime_error {
    Error(ErrorCode c, const std::string &what) : std::runtime_error(what), code(c) {}
    ErrorCode code;
};

struct Result {
    Status status = Status::error;
    std::vector<Bytes> outputs;
    double queue_ms = 0, run_ms = 0, dsp_ms = 0;
    std::string error;
    ErrorCode code = ErrorCode::general;
};

// What the broker runs. The daemon wraps a hexecutor::Session; tests inject fakes.
struct GraphInfo {
    std::string name;
    std::vector<size_t> input_bytes, output_bytes;
    size_t state_bytes = 0; // saved between runs; 0 for most models
};
// Who still uses a slot. A graph given at startup is always in use by `others`.
enum class Use : uint8_t { none, caller, others };
// All calls come from the executor thread. Throw Error to give clients a code.
class Backend {
  public:
    virtual ~Backend() = default;
    // The startup graphs, in slots 0, 1, ...
    virtual std::vector<GraphInfo> graphs() const = 0;
    // Runs the graph in a slot. dsp_ms is the device's own time when known, else 0.
    virtual std::vector<Bytes> run(size_t slot, const std::vector<Buffer> &inputs,
                                   double &dsp_ms) = 0;
    // Called after the queue has been empty for the idle timeout: release the device, or return
    // false to keep it and be asked again after another timeout.
    virtual bool idle(const std::vector<Use> &) { return true; }
    // Forced release for a stock firmware job; unlike idle(), cannot be refused.
    virtual void release() { idle({}); }
    // Reset any persistent state held by the backend (e.g. KV caches or accumulators).
    // Every graph with state is reset; only clients that use such a graph can ask for it.
    virtual void reset_state() {}
    virtual size_t state_bytes() const { return 0; }
    // Add a tensor graph sent by a client and say which slot it is in: a slot that already holds
    // the same graph, a slot whose use is `none`, or the next new one.
    struct Registered {
        size_t slot;
        GraphInfo info;
    };
    virtual Registered register_graph(const Bytes &, const Bytes &, const std::vector<Use> &) {
        throw std::runtime_error("dynamic graph registration is unsupported");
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
    // Jobs of one client still queued (not yet running).
    size_t queued(uint64_t client) const {
        size_t n = 0;
        for (const auto &j : queue_)
            n += j.client == client;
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
    // cost_ms: measured cost of the graph if known, else the stream's hint.
    bool admit(uint64_t key, double period_ms, double cost_ms);
    void release(uint64_t key);
    double utilization() const;

  private:
    double limit_;
    std::map<uint64_t, double> load_;
};

struct ServerOptions {
    std::filesystem::path socket;
    double idle_close_ms = 2000;  // release the device after this long with nothing queued
    double utilization_limit = 0.7;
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
        std::string name;
        uint64_t runs = 0;
        double mean_run_ms = 0, mean_dsp_ms = 0;
        size_t state_bytes = 0;
    };
    std::vector<GraphStats> stats() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Raised when an old client and a new daemon, or the reverse, could misread each other.
constexpr uint32_t protocol_version = 1;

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
    struct Daemon {
        uint32_t protocol = 0;
        std::string version;
    };
    // Ask which protocol and version the daemon speaks. A daemon from before this message existed
    // closes the connection instead, so the call throws and the client cannot be used afterwards.
    Daemon hello();
    Stream open(const StreamSpec &);
    // Send a graph and get the name to open streams with. The daemon keeps one copy of identical
    // stateless graphs. The graph stays available until this client unregisters or disconnects.
    std::string register_graph(const Bytes &image, const Bytes &constants);
    void unregister_graph(const std::string &name);
    void close(const Stream &);
    uint64_t submit(const Stream &, const std::vector<Buffer> &inputs);
    Result wait(uint64_t ticket);
    // submit + wait; throws unless the result is ok. Drop-in for Session::run.
    std::vector<Bytes> run(const Stream &, const std::vector<Buffer> &inputs);
    // Reset the saved state of every graph on the broker. Does nothing when this client uses no
    // graph that saves state.
    void reset_state();

  private:
    struct Reply {
        uint32_t stream;
        uint64_t value;
        std::vector<Bytes> parts;
    };
    Reply ask(uint32_t type, uint64_t value, const std::vector<Buffer> &parts, uint32_t expected);
    int fd_ = -1;
    uint64_t next_ticket_ = 1;
    std::map<uint64_t, Result> pending_;
};
} // namespace hexecutor::broker
