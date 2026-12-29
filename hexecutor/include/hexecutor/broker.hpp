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

// Raised when an old client and a new daemon, or the reverse, could misread each other.
constexpr uint32_t protocol_version = 1;

// Lower value runs first when deadlines tie.
enum class Class : uint32_t { tracking = 0, interactive = 1, bulk = 2 };
// `busy`: the job did not run, because a queue was full or Valve's firmware held the DSP. Try again.
enum class Status : uint32_t { ok = 0, replaced, expired, error, busy };
const char *to_string(Status);

// How the daemon runs jobs: with the DSP to itself, in short turns beside Valve's own DSP work, or
// on the CPU for development.
enum class Mode : uint32_t { exclusive = 0, guest = 1, reference = 2 };
const char *to_string(Mode);

struct StreamSpec {
    std::string graph;        // graph name registered with the broker
    Class cls = Class::interactive;
    double period_ms = 0;     // expected arrival period; 0 = sporadic (not admitted by rate)
    double deadline_ms = 100; // relative to submit; a job not started by then is expired
    double cost_hint_ms = 0;  // needed with period_ms until the broker has measured the graph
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

struct ServerStatus {
    uint32_t protocol_version = broker::protocol_version;
    bool available = true; // false once the DSP needs recovery; `error` then says why
    Mode mode = Mode::exclusive;
    bool device_held = false; // a DSP session is open
    uint32_t active_clients = 0, active_streams = 0, queued_jobs = 0;
    double utilization = 0, utilization_limit = 0;
    std::vector<std::string> graphs; // names a client can open
    std::string error;
};

// What the broker runs. The daemon wraps a hexecutor::Session; tests inject fakes.
struct GraphInfo {
    std::string name;
    std::vector<size_t> input_bytes, output_bytes;
    size_t state_bytes = 0; // saved between runs; 0 for most models
};
// Who still uses a slot. A graph given at startup is always in use by `others`.
enum class Use : uint8_t { none, caller, others };
// Calls come from the executor thread, except mode() and available(). Throw Error to give clients a
// code, or BusyError when the job did not run and can be tried again.
class Backend {
  public:
    virtual ~Backend() = default;
    // The startup graphs, in slots 0, 1, ...
    virtual std::vector<GraphInfo> graphs() const = 0;
    // Runs the graph in a slot. dsp_ms is the device's own time when known, else 0.
    virtual std::vector<Bytes> run(size_t slot, const std::vector<Buffer> &inputs,
                                   double &dsp_ms) = 0;
    // As run(). setup_ms is the part of the time spent opening a session, which says nothing about
    // what the next job will cost.
    virtual std::vector<Bytes> run_timed(size_t slot, const std::vector<Buffer> &inputs,
                                         double &dsp_ms, double &setup_ms) {
        setup_ms = 0;
        return run(slot, inputs, dsp_ms);
    }
    // Whether a session is open, asked after each job: one that failed may have left it either way.
    virtual bool holds_device() const { return true; }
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
    // These two are also called from the I/O thread, while a job may be running.
    virtual Mode mode() const { return Mode::exclusive; }
    // False once nothing can run until the DSP is recovered; `reason` says why.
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
    // Jobs of one client, or of one of its streams, still queued (not yet running).
    size_t queued(uint64_t client, std::optional<uint32_t> stream = std::nullopt) const {
        size_t n = 0;
        for (const auto &j : queue_)
            n += j.client == client && (!stream || j.stream == *stream);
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
    // cost_ms: measured cost of the graph if known, else the stream's hint. Must be above zero for
    // a stream with a period.
    bool admit(uint64_t key, double period_ms, double cost_ms);
    void release(uint64_t key);
    double utilization() const;

  private:
    double limit_;
    std::map<uint64_t, double> load_;
};

struct ServerOptions {
    std::filesystem::path socket;
    double idle_close_ms = 2000; // release the device after this long with nothing queued
    double utilization_limit = 0.7;
    // Queued jobs, beyond which a submit is answered with Status::busy. 0: no limit.
    size_t max_queue_depth = 64;  // all clients together
    size_t max_client_queue = 32; // one client
    size_t max_stream_queue = 8;  // one stream without latest_only
    // A client that does not read its replies is dropped once this much is waiting for it.
    size_t max_client_outbox_bytes = 256u << 20;
    // Drop a client that makes no progress for this long half way through a message, in either
    // direction. 0: never, so an app stopped in a debugger keeps its connection.
    double client_io_timeout_ms = 0;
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
        Mode mode = Mode::exclusive;
        uint32_t features = 0;
        std::string version;
    };
    // Ask which protocol and version the daemon speaks, optionally naming this app. Throws if the
    // daemon does not support this client's protocol. A daemon from before this message existed
    // closes the connection instead, and the client cannot be used afterwards.
    Daemon hello(const std::string &client_name = {});
    // The daemon's mode, load and registered graphs. Answered at once, even while a job is running.
    ServerStatus status();
    Stream open(const StreamSpec &);
    // Send a graph and get the name to open streams with. The daemon keeps one copy of identical
    // stateless graphs. The graph stays available until this client unregisters or disconnects.
    std::string register_graph(const Bytes &image, const Bytes &constants);
    void unregister_graph(const std::string &name);
    void close(const Stream &);
    uint64_t submit(const Stream &, const std::vector<Buffer> &inputs);
    Result wait(uint64_t ticket);
    // As wait(), but gives up after `timeout`. The ticket can be waited for again.
    std::optional<Result> wait_for(uint64_t ticket, std::chrono::milliseconds timeout);
    // submit + wait; throws unless the result is ok. Drop-in for Session::run.
    std::vector<Bytes> run(const Stream &, const std::vector<Buffer> &inputs);
    // Reset the saved state of every graph on the broker. Does nothing when this client uses no
    // graph that saves state; refused while another client has a stream on one.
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
