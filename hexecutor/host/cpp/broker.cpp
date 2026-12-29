// SPDX-License-Identifier: LGPL-3.0-or-later
// CDSP broker phase 1: scheduler, admission, Unix-socket server and client.
#include "hexecutor/broker.hpp"
#include "hexecutor/version.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

namespace hexecutor::broker {
const char *to_string(Status s) {
    switch (s) {
    case Status::ok:
        return "ok";
    case Status::replaced:
        return "replaced";
    case Status::expired:
        return "expired";
    case Status::error:
        return "error";
    case Status::busy:
        return "busy";
    }
    return "unknown";
}
const char *to_string(Mode m) {
    switch (m) {
    case Mode::exclusive:
        return "exclusive";
    case Mode::guest:
        return "guest";
    case Mode::reference:
        return "reference";
    }
    return "unknown";
}

// ---------------------------------------------------------------- scheduling
std::optional<Job> Scheduler::submit(Job job) {
    std::optional<Job> displaced;
    if (job.latest_only && !queue_.empty())
        for (auto it = queue_.begin(); it != queue_.end(); ++it)
            if (it->client == job.client && it->stream == job.stream) {
                displaced = std::move(*it);
                queue_.erase(it);
                break;
            }
    queue_.push_back(std::move(job));
    return displaced;
}
std::optional<Job> Scheduler::next(Clock::time_point now, std::vector<Job> &expired) {
    if (queue_.empty())
        return std::nullopt;
    for (auto it = queue_.begin(); it != queue_.end();)
        if (it->deadline < now) {
            expired.push_back(std::move(*it));
            it = queue_.erase(it);
        } else
            ++it;
    if (queue_.empty())
        return std::nullopt;
    if (queue_.size() == 1) {
        Job job = std::move(queue_.front());
        queue_.pop_front();
        return job;
    }
    auto key = [&](const Job &j) {
        return std::make_tuple(j.deadline, uint32_t(j.cls), !(have_last_ && j.graph == last_graph_),
                               j.submitted);
    };
    auto best = std::min_element(queue_.begin(), queue_.end(),
                                 [&](const Job &a, const Job &b) { return key(a) < key(b); });
    Job job = std::move(*best);
    queue_.erase(best);
    return job;
}
std::vector<Job> Scheduler::drop(uint64_t client, std::optional<uint32_t> stream) {
    std::vector<Job> out;
    for (auto it = queue_.begin(); it != queue_.end();)
        if (it->client == client && (!stream || it->stream == *stream)) {
            out.push_back(std::move(*it));
            it = queue_.erase(it);
        } else
            ++it;
    return out;
}

bool Admission::admit(uint64_t key, double period_ms, double cost_ms) {
    if (period_ms <= 0) // sporadic: not rate-admitted
        return true;
    if (!(cost_ms > 0) || !(period_ms > 0))
        return false;
    double load = cost_ms / period_ms;
    if (utilization() + load > limit_)
        return false;
    load_[key] = load;
    return true;
}
void Admission::release(uint64_t key) { load_.erase(key); }
double Admission::utilization() const {
    double sum = 0;
    for (auto &[_, v] : load_)
        sum += v;
    return sum;
}

// ---------------------------------------------------------------- wire format
namespace {
constexpr uint32_t magic = 0x31425848; // "HXB1"
// A graph has at most 16 inputs and 16 outputs; a result adds its timing and message.
constexpr size_t max_payload = 64u << 20, max_frame_payload = 128u << 20, max_count = 18;
constexpr size_t max_connections = 64;
constexpr size_t read_budget = 1u << 20; // bytes taken from one client before the next has a turn
enum Type : uint32_t { OPEN = 1, OPENED, ERROR, SUBMIT, RESULT, CLOSE, RESET, RESET_DONE,
                       REGISTER, REGISTERED, HELLO, WELCOME, STATUS, STATUS_REPLY, UNREGISTER };
// What this daemon understands beyond the first ten messages, as told in WELCOME.
constexpr uint32_t feature_status = 1u << 0, feature_busy = 1u << 1, feature_unregister = 1u << 2;
constexpr uint32_t status_available = 1u << 0, status_device_held = 1u << 1;
struct Header {
    uint32_t magic, type, stream, count;
    uint64_t ticket, value;
};
static_assert(sizeof(Header) == 32);
struct Frame {
    Header h{};
    std::vector<Bytes> parts;
};

// One frame as an iovec list. Points at itself and the caller's buffers: do not copy.
struct Message {
    Header h;
    uint64_t lengths[max_count];
    iovec iov[1 + max_count * 2];
    iovec *next = iov;
    int left = 0;

    Message(Type type, uint32_t stream, uint64_t ticket, uint64_t value,
            const std::vector<Buffer> &parts)
        : h{magic, type, stream, uint32_t(parts.size()), ticket, value} {
        if (parts.size() > max_count)
            throw std::runtime_error("too many frame parts");
        iov[left++] = {&h, sizeof h};
        size_t total = 0;
        for (size_t i = 0; i < parts.size(); i++) {
            if (parts[i].bytes > max_payload || (total += parts[i].bytes) > max_frame_payload)
                throw std::runtime_error("message too large");
            lengths[i] = parts[i].bytes;
            iov[left++] = {&lengths[i], sizeof(uint64_t)};
            if (parts[i].bytes)
                iov[left++] = {const_cast<void *>(parts[i].data), parts[i].bytes};
        }
    }
    Message(const Message &) = delete;
    Message &operator=(const Message &) = delete;
    // False when a non-blocking socket is full; `next` and `left` then describe what remains.
    bool send(int fd) {
        while (left > 0) {
            msghdr msg{};
            msg.msg_iov = next;
            msg.msg_iovlen = decltype(msg.msg_iovlen)(left);
            auto k = ::sendmsg(fd, &msg, no_signal);
            if (k < 0 && errno == EINTR)
                continue;
            if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
                return false;
            if (k <= 0)
                throw Error(ErrorCode::disconnected, "broker connection closed while sending");
            size_t written = size_t(k);
            while (left > 0 && written >= next->iov_len) {
                written -= next->iov_len;
                next++;
                left--;
            }
            if (written) {
                next->iov_base = static_cast<char *>(next->iov_base) + written;
                next->iov_len -= written;
            }
        }
        return true;
    }
#ifdef MSG_NOSIGNAL
    static constexpr int no_signal = MSG_NOSIGNAL;
#else
    static constexpr int no_signal = 0; // SO_NOSIGPIPE is set on the socket instead
#endif
};

// Assembles frames from a socket. On a non-blocking socket it takes what has arrived and returns,
// so a client that stops half way through a frame holds up nobody else.
class FrameReader {
  public:
    enum class Progress { waiting, complete, closed };
    Progress read(int fd, size_t budget) {
        for (;;) {
            char *to = reinterpret_cast<char *>(&frame_.h);
            size_t want = sizeof frame_.h;
            if (stage_ == Stage::length) {
                to = reinterpret_cast<char *>(&length_);
                want = sizeof length_;
            } else if (stage_ == Stage::body) {
                to = reinterpret_cast<char *>(frame_.parts[part_].data());
                want = frame_.parts[part_].size();
            }
            while (got_ < want) {
                if (!budget)
                    return Progress::waiting;
                auto k = ::recv(fd, to + got_, std::min(want - got_, budget), 0);
                if (k < 0 && errno == EINTR)
                    continue;
                if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
                    return Progress::waiting;
                if (k == 0 && stage_ == Stage::header && got_ == 0)
                    return Progress::closed;
                if (k <= 0)
                    throw Error(ErrorCode::disconnected, "broker connection closed mid-frame");
                got_ += size_t(k);
                budget -= size_t(k);
                progress_ = Clock::now();
            }
            got_ = 0;
            if (stage_ == Stage::header) {
                if (frame_.h.magic != magic || frame_.h.count > max_count)
                    throw std::runtime_error("malformed broker frame");
                frame_.parts.assign(frame_.h.count, {});
                part_ = total_ = 0;
            } else if (stage_ == Stage::length) {
                if (length_ > max_payload || (total_ += size_t(length_)) > max_frame_payload)
                    throw std::runtime_error("malformed broker frame part");
                frame_.parts[part_].resize(size_t(length_));
                stage_ = Stage::body;
                continue;
            } else {
                part_++;
            }
            if (part_ == frame_.parts.size()) {
                stage_ = Stage::header;
                return Progress::complete;
            }
            stage_ = Stage::length;
        }
    }
    Frame take() { return std::move(frame_); }
    // Whether part of a frame has arrived, and when its latest bytes did.
    bool partial() const { return stage_ != Stage::header || got_; }
    Clock::time_point progress() const { return progress_; }

  private:
    enum class Stage { header, length, body };
    Frame frame_;
    Stage stage_ = Stage::header;
    uint64_t length_ = 0;
    size_t got_ = 0, part_ = 0, total_ = 0;
    Clock::time_point progress_{};
};
void send_frame(int fd, Type type, uint32_t stream, uint64_t ticket, uint64_t value,
                const std::vector<Buffer> &parts) {
    Message(type, stream, ticket, value, parts).send(fd);
}
Frame read_frame(int fd) {
    FrameReader reader;
    if (reader.read(fd, SIZE_MAX) != FrameReader::Progress::complete)
        throw Error(ErrorCode::disconnected, "broker closed the connection");
    return reader.take();
}
Buffer view(const Bytes &b) { return {b.data(), b.size()}; }
Buffer view(const std::string &s) { return {s.data(), s.size()}; }
template <class T> void put(Bytes &b, T v) {
    auto *p = reinterpret_cast<const uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof v);
}
template <class T> T take(const Bytes &b, size_t &at) {
    if (at + sizeof(T) > b.size())
        throw std::runtime_error("truncated broker record");
    T v;
    std::memcpy(&v, b.data() + at, sizeof v);
    at += sizeof v;
    return v;
}
void no_sigpipe(int fd) {
#ifdef SO_NOSIGPIPE
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#else
    (void)fd;
#endif
}
sockaddr_un address(const std::filesystem::path &path) {
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    auto s = path.string();
    if (s.empty() || s.size() >= sizeof a.sun_path)
        throw std::runtime_error("broker socket path is empty or too long");
    std::memcpy(a.sun_path, s.c_str(), s.size() + 1);
    return a;
}
void nonblocking(int fd) { ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK); }
double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
Clock::duration from_ms(double v) {
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(v));
}
const char *const reset_refused =
    "cannot reset saved state while another client has a stream on a graph that uses it";
} // namespace

// ---------------------------------------------------------------- server
struct Server::Impl {
    struct Stream {
        StreamSpec spec;
        size_t graph = 0;
    };
    struct Conn {
        int fd = -1;
        FrameReader reader; // I/O thread only
        // Under Impl::mutex. `graphs` has one entry per registration, so a slot can repeat.
        std::map<uint32_t, Stream> streams;
        std::vector<size_t> graphs;
        uint32_t next_stream = 1;
        // Under `send`: what the socket would not take yet, for the I/O thread to finish.
        std::mutex send;
        std::deque<Bytes> unsent;
        size_t unsent_at = 0, unsent_bytes = 0;
        Clock::time_point write_progress{};
        bool dead = false;
    };
    struct Graph {
        GraphInfo info;
        GraphStats stats;
        bool registered = false; // sent by a client; its slot can be reused once holds is 0
        unsigned holds = 0;      // registrations and open streams
        // A registered graph nobody holds is waiting to be replaced.
        bool usable() const { return !registered || holds; }
    };
    std::unique_ptr<Backend> backend;
    ServerOptions options;
    std::vector<Graph> graphs; // by slot
    int listen_fd = -1, wake[2] = {-1, -1};
    std::thread io, exec;
    mutable std::mutex mutex;
    std::condition_variable changed;
    bool stopping = false, started = false, release = false;
    bool device_held = false; // set by the executor thread
    Scheduler scheduler;
    Admission admission;
    struct ResetRequest {
        std::shared_ptr<Conn> conn;
        uint64_t client, ticket;
    };
    std::vector<ResetRequest> pending_resets;
    struct Registration {
        std::shared_ptr<Conn> conn;
        uint64_t client, ticket;
        Bytes image, constants;
    };
    std::deque<Registration> registrations;
    std::map<uint64_t, std::shared_ptr<Conn>> conns;
    uint64_t next_conn = 1;

    Impl(std::unique_ptr<Backend> b, ServerOptions o)
        : backend(std::move(b)), options(std::move(o)), admission(options.utilization_limit) {
        if (!backend)
            throw std::runtime_error("broker needs a backend");
        for (auto &info : backend->graphs()) {
            Graph g;
            g.info = std::move(info);
            if (!g.info.state_bytes)
                g.info.state_bytes = backend->state_bytes();
            g.stats.name = g.info.name;
            g.stats.state_bytes = g.info.state_bytes;
            graphs.push_back(std::move(g));
        }
    }
    void wake_io() {
        char x = 0;
        (void)!::write(wake[1], &x, 1); // a full pipe already means a wake is pending
    }
    // Under c.send. The I/O thread then sees the end of the stream and cleans up.
    static void drop_client(Conn &c) {
        c.dead = true;
        ::shutdown(c.fd, SHUT_RDWR);
    }
    // Send without waiting for the client. What its socket cannot take now is finished by the I/O
    // thread, so a client that reads slowly, or sits in a debugger, delays only itself.
    void post(const std::shared_ptr<Conn> &c, Type type, uint32_t stream, uint64_t ticket,
              uint64_t value, const std::vector<Buffer> &parts = {}) {
        std::lock_guard<std::mutex> g(c->send);
        if (c->dead)
            return;
        try {
            Message message(type, stream, ticket, value, parts);
            if (c->unsent.empty() && message.send(c->fd))
                return;
            Bytes rest;
            for (int i = 0; i < message.left; i++) {
                auto *p = static_cast<const uint8_t *>(message.next[i].iov_base);
                rest.insert(rest.end(), p, p + message.next[i].iov_len);
            }
            if (c->unsent_bytes + rest.size() > options.max_client_outbox_bytes)
                return drop_client(*c);
            if (c->unsent.empty())
                c->write_progress = Clock::now();
            c->unsent_bytes += rest.size();
            c->unsent.push_back(std::move(rest));
            wake_io();
        } catch (const std::exception &) {
            drop_client(*c);
        }
    }
    void send_rest(Conn &c) {
        std::lock_guard<std::mutex> g(c.send);
        while (!c.dead && !c.unsent.empty()) {
            const auto &front = c.unsent.front();
            auto k = ::send(c.fd, front.data() + c.unsent_at, front.size() - c.unsent_at,
                            Message::no_signal);
            if (k < 0 && errno == EINTR)
                continue;
            if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
                return;
            if (k <= 0)
                return drop_client(c);
            c.write_progress = Clock::now();
            c.unsent_at += size_t(k);
            c.unsent_bytes -= size_t(k);
            if (c.unsent_at == front.size()) {
                c.unsent.pop_front();
                c.unsent_at = 0;
            }
        }
    }
    // I/O thread: when to give up on a client that stopped half way through a message.
    Clock::time_point stalled_at(Conn &c) const {
        auto at = Clock::time_point::max();
        if (!(options.client_io_timeout_ms > 0))
            return at;
        const auto limit = from_ms(options.client_io_timeout_ms);
        if (c.reader.partial())
            at = c.reader.progress() + limit;
        std::lock_guard<std::mutex> g(c.send);
        return c.unsent.empty() ? at : std::min(at, c.write_progress + limit);
    }
    // Under mutex: how each slot is used, as seen by one client (or by none).
    std::vector<Use> uses(const Conn *client) const {
        std::vector<Use> out;
        for (size_t i = 0; i < graphs.size(); i++) {
            unsigned own = 0;
            if (client) {
                own = unsigned(std::count(client->graphs.begin(), client->graphs.end(), i));
                for (auto &[_, s] : client->streams)
                    own += s.graph == i;
            }
            const auto &g = graphs[i];
            out.push_back(!g.registered       ? Use::others
                          : !g.holds          ? Use::none
                          : own == g.holds    ? Use::caller
                                              : Use::others);
        }
        return out;
    }
    // Under mutex: whether a client other than this one has a stream on a graph with saved state.
    bool others_use_state(uint64_t client) const {
        for (auto &[id, c] : conns)
            for (auto &[_, s] : c->streams)
                if (id != client && graphs[s.graph].info.state_bytes)
                    return true;
        return false;
    }
    // Under mutex: which queue has no room for a job of this stream, if any. On a latest_only stream
    // a newer job takes the place of the queued one.
    const char *full_queue(uint64_t client, uint32_t stream, const StreamSpec &spec) const {
        const auto full = [](size_t queued, size_t limit) { return limit && queued >= limit; };
        const size_t queued = scheduler.queued(client, stream);
        if (spec.latest_only && queued)
            return nullptr;
        if (!spec.latest_only && full(queued, options.max_stream_queue))
            return "stream queue full";
        if (full(scheduler.queued(client), options.max_client_queue))
            return "client queue full";
        if (full(scheduler.size(), options.max_queue_depth))
            return "broker queue full";
        return nullptr;
    }
    void reply(const std::shared_ptr<Conn> &c, const Job &job, const Result &r) {
        struct {
            double queue_ms, run_ms, dsp_ms;
            uint32_t code, reserved;
        } head{r.queue_ms, r.run_ms, r.dsp_ms, uint32_t(r.code), 0};
        std::vector<Buffer> parts{{&head, sizeof head}, view(r.error)};
        for (auto &o : r.outputs)
            parts.push_back(view(o));
        post(c, RESULT, job.stream, job.ticket, uint64_t(r.status), parts);
    }
    void reply_status(const Job &job, Status status, const std::string &error = {}) {
        std::shared_ptr<Conn> c;
        {
            std::lock_guard<std::mutex> g(mutex);
            auto it = conns.find(job.client);
            if (it == conns.end())
                return;
            c = it->second;
        }
        Result r;
        r.status = status;
        r.error = error;
        r.queue_ms = ms(Clock::now() - job.submitted);
        reply(c, job, r);
    }
    void send_error(const std::shared_ptr<Conn> &c, uint64_t ticket, const std::string &text,
                    ErrorCode code = ErrorCode::general) {
        post(c, ERROR, 0, ticket, uint64_t(code), {view(text)});
    }
    // Empty while the device can be used.
    std::string unavailable() const {
        std::string reason;
        if (backend->available(reason))
            return {};
        return "broker unavailable: " + reason;
    }
    void send_status(const std::shared_ptr<Conn> &c, uint64_t ticket) {
        std::string reason;
        const bool available = backend->available(reason);
        Bytes head, names;
        {
            std::lock_guard<std::mutex> lock(mutex);
            uint32_t streams = 0, count = 0;
            for (auto &[_, conn] : conns)
                streams += uint32_t(conn->streams.size());
            for (auto &g : graphs)
                if (g.usable()) {
                    count++;
                    put(names, uint32_t(g.info.name.size()));
                    names.insert(names.end(), g.info.name.begin(), g.info.name.end());
                }
            put(head, protocol_version);
            put(head, uint32_t(backend->mode()));
            put(head, (available ? status_available : 0u) | (device_held ? status_device_held : 0u));
            put(head, uint32_t(conns.size()));
            put(head, streams);
            put(head, uint32_t(scheduler.size()));
            put(head, admission.utilization());
            put(head, options.utilization_limit);
            put(head, count);
        }
        post(c, STATUS_REPLY, 0, ticket, available, {view(head), view(reason), view(names)});
    }
    void handle(uint64_t id, const std::shared_ptr<Conn> &c, Frame &f) {
        if (f.h.type == OPEN) {
            if (f.parts.size() != 2)
                throw std::runtime_error("malformed OPEN");
            if (const auto why = unavailable(); !why.empty())
                return send_error(c, f.h.ticket, why, ErrorCode::device_lost);
            StreamSpec spec;
            spec.graph.assign(f.parts[0].begin(), f.parts[0].end());
            size_t at = 0;
            auto cls = take<uint32_t>(f.parts[1], at);
            spec.latest_only = take<uint32_t>(f.parts[1], at) != 0;
            spec.period_ms = take<double>(f.parts[1], at);
            spec.deadline_ms = take<double>(f.parts[1], at);
            spec.cost_hint_ms = take<double>(f.parts[1], at);
            if (cls > uint32_t(Class::bulk) || !(spec.deadline_ms > 0) || !(spec.period_ms >= 0))
                return send_error(c, f.h.ticket, "invalid stream specification");
            spec.cls = Class(cls);
            uint32_t sid = 0;
            Bytes sizes;
            std::string error;
            {
                std::lock_guard<std::mutex> lock(mutex);
                auto g = std::find_if(graphs.begin(), graphs.end(), [&](const Graph &x) {
                    return x.info.name == spec.graph && x.usable();
                });
                if (g == graphs.end()) {
                    error = "unknown graph " + spec.graph;
                } else {
                    sid = c->next_stream++;
                    const double cost =
                        g->stats.runs ? std::max(g->stats.mean_run_ms, 0.01) : spec.cost_hint_ms;
                    if (spec.period_ms > 0 && !(cost > 0)) {
                        error = "admission refused: a stream with a period needs a positive "
                                "cost_hint_ms until its graph has been measured";
                    } else if (!admission.admit((id << 32) | sid, spec.period_ms, cost)) {
                        error = "admission refused: utilization would exceed the limit";
                    } else {
                        c->streams[sid] = {spec, size_t(g - graphs.begin())};
                        g->holds++;
                        put(sizes, uint32_t(g->info.input_bytes.size()));
                        put(sizes, uint32_t(g->info.output_bytes.size()));
                        for (auto n : g->info.input_bytes)
                            put(sizes, uint64_t(n));
                        for (auto n : g->info.output_bytes)
                            put(sizes, uint64_t(n));
                    }
                }
            }
            if (!error.empty())
                return send_error(c, f.h.ticket, error);
            post(c, OPENED, sid, f.h.ticket, 0, {view(sizes)});
        } else if (f.h.type == HELLO) {
            if (f.h.value != protocol_version)
                return send_error(c, f.h.ticket,
                                  "unsupported broker protocol version " +
                                      std::to_string(f.h.value) + "; this daemon speaks version " +
                                      std::to_string(protocol_version));
            const std::string version = HX_VERSION_STRING;
            Bytes head;
            put(head, protocol_version);
            put(head, uint32_t(backend->mode()));
            put(head, feature_status | feature_busy | feature_unregister);
            post(c, WELCOME, 0, f.h.ticket, protocol_version, {view(head), view(version)});
        } else if (f.h.type == STATUS) {
            send_status(c, f.h.ticket);
        } else if (f.h.type == REGISTER) {
            if (f.parts.size() != 2)
                return send_error(c, f.h.ticket, "REGISTER needs image and constants");
            {
                std::lock_guard<std::mutex> lock(mutex);
                registrations.push_back({c, id, f.h.ticket, std::move(f.parts[0]),
                                         std::move(f.parts[1])});
            }
            changed.notify_one();
        } else if (f.h.type == UNREGISTER) {
            const std::string name = f.parts.empty()
                                         ? std::string()
                                         : std::string(f.parts[0].begin(), f.parts[0].end());
            std::lock_guard<std::mutex> lock(mutex);
            auto held = std::find_if(c->graphs.begin(), c->graphs.end(), [&](size_t slot) {
                return graphs[slot].info.name == name;
            });
            if (held != c->graphs.end()) {
                graphs[*held].holds--;
                c->graphs.erase(held);
            }
        } else if (f.h.type == SUBMIT) {
            Job job;
            job.client = id;
            job.stream = f.h.stream;
            job.ticket = f.h.ticket;
            job.submitted = Clock::now();
            std::optional<Job> displaced;
            Result refusal;
            auto &error = refusal.error;
            if (error = unavailable(); !error.empty()) {
                refusal.code = ErrorCode::device_lost;
            } else {
                std::lock_guard<std::mutex> lock(mutex);
                auto s = (c->streams.size() == 1 && c->streams.begin()->first == f.h.stream)
                             ? c->streams.begin()
                             : c->streams.find(f.h.stream);
                if (s == c->streams.end())
                    error = "unknown stream";
                else {
                    auto &info = graphs[s->second.graph].info;
                    bool ok = f.parts.size() == info.input_bytes.size();
                    for (size_t i = 0; ok && i < f.parts.size(); i++)
                        ok = f.parts[i].size() == info.input_bytes[i];
                    auto &spec = s->second.spec;
                    if (!ok) {
                        error = "inputs do not match the graph contract";
                    } else if (const char *full = full_queue(id, f.h.stream, spec)) {
                        error = full;
                        refusal.status = Status::busy;
                    } else {
                        job.graph = s->second.graph;
                        job.cls = spec.cls;
                        job.latest_only = spec.latest_only;
                        job.deadline = job.submitted + from_ms(spec.deadline_ms);
                        job.inputs = std::move(f.parts);
                        displaced = scheduler.submit(std::move(job));
                    }
                }
            }
            if (!error.empty())
                return reply(c, job, refusal);
            changed.notify_one();
            if (displaced)
                reply_status(*displaced, Status::replaced);
        } else if (f.h.type == CLOSE) {
            std::vector<Job> dropped;
            {
                std::lock_guard<std::mutex> lock(mutex);
                auto s = c->streams.find(f.h.stream);
                if (s != c->streams.end()) {
                    graphs[s->second.graph].holds--;
                    c->streams.erase(s);
                }
                admission.release((id << 32) | f.h.stream);
                dropped = scheduler.drop(id, f.h.stream);
            }
            for (auto &j : dropped)
                reply_status(j, Status::error, "stream closed");
        } else if (f.h.type == RESET) {
            bool uses_state = false, refused = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                const auto use = uses(c.get());
                for (size_t i = 0; i < graphs.size(); i++)
                    uses_state = uses_state || (graphs[i].info.state_bytes &&
                                                (use[i] == Use::caller || streams_on(*c, i)));
                refused = uses_state && others_use_state(id);
                if (uses_state && !refused)
                    pending_resets.push_back({c, id, f.h.ticket});
            }
            if (refused)
                return send_error(c, f.h.ticket, reset_refused);
            if (!uses_state) // nothing of this client's to reset, and other clients keep theirs
                return post(c, RESET_DONE, 0, f.h.ticket, 0);
            changed.notify_one();
        } else
            throw std::runtime_error("unexpected frame type from client");
    }
    static bool streams_on(const Conn &c, size_t slot) {
        return std::any_of(c.streams.begin(), c.streams.end(),
                           [&](const auto &s) { return s.second.graph == slot; });
    }
    void disconnect(uint64_t id) {
        std::vector<Job> dropped;
        std::shared_ptr<Conn> c;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = conns.find(id);
            if (it == conns.end())
                return;
            c = it->second;
            for (auto &[sid, s] : c->streams) {
                admission.release((id << 32) | sid);
                graphs[s.graph].holds--;
            }
            for (size_t slot : c->graphs)
                graphs[slot].holds--;
            dropped = scheduler.drop(id);
            registrations.erase(std::remove_if(registrations.begin(), registrations.end(),
                                               [&](const Registration &r) { return r.conn == c; }),
                                registrations.end());
            pending_resets.erase(std::remove_if(pending_resets.begin(), pending_resets.end(),
                                                [&](const ResetRequest &r) { return r.conn == c; }),
                                 pending_resets.end());
            conns.erase(it);
        }
        {
            std::lock_guard<std::mutex> g(c->send);
            c->dead = true;
            ::close(c->fd);
        }
    }
    void accept_clients() {
        for (;;) {
            const int fd = ::accept(listen_fd, nullptr, nullptr);
            if (fd < 0) {
                if (errno == EINTR)
                    continue;
                return;
            }
            no_sigpipe(fd);
            nonblocking(fd);
            auto c = std::make_shared<Conn>();
            c->fd = fd;
            std::lock_guard<std::mutex> lock(mutex);
            if (conns.size() < max_connections)
                conns[next_conn++] = std::move(c);
            else
                ::close(fd);
        }
    }
    void io_loop() {
        std::vector<pollfd> fds;
        std::vector<std::pair<uint64_t, std::shared_ptr<Conn>>> order;
        fds.reserve(8);
        order.reserve(8);
        for (;;) {
            fds.clear();
            order.clear();
            fds.push_back({wake[0], POLLIN, 0});
            fds.push_back({listen_fd, POLLIN, 0});
            auto check_at = Clock::time_point::max();
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (stopping)
                    return;
                for (auto &[id, c] : conns) {
                    check_at = std::min(check_at, stalled_at(*c));
                    std::lock_guard<std::mutex> g(c->send);
                    fds.push_back({c->fd, short(c->unsent.empty() ? POLLIN : POLLIN | POLLOUT), 0});
                    order.emplace_back(id, c);
                }
            }
            int timeout = -1;
            if (check_at != Clock::time_point::max())
                timeout = int(std::ceil(std::clamp(ms(check_at - Clock::now()), 0.0, 60000.0)));
            if (::poll(fds.data(), fds.size(), timeout) < 0) {
                if (errno == EINTR)
                    continue;
                return;
            }
            char ignored[64];
            if (fds[0].revents)
                while (::read(wake[0], ignored, sizeof ignored) > 0) {
                }
            if (fds[1].revents & POLLIN)
                accept_clients();
            for (size_t i = 2; i < fds.size(); i++) {
                auto [id, c] = order[i - 2];
                if (!fds[i].revents) {
                    if (stalled_at(*c) <= Clock::now())
                        disconnect(id);
                    continue;
                }
                if (fds[i].revents & POLLOUT)
                    send_rest(*c);
                if (!(fds[i].revents & ~POLLOUT))
                    continue;
                try {
                    const auto progress = c->reader.read(c->fd, read_budget);
                    if (progress == FrameReader::Progress::closed) {
                        disconnect(id);
                    } else if (progress == FrameReader::Progress::complete) {
                        auto f = c->reader.take();
                        handle(id, c, f);
                    }
                } catch (const std::exception &) {
                    disconnect(id);
                }
            }
        }
    }
    void reply_reset(const ResetRequest &r, const std::string &err,
                     ErrorCode code = ErrorCode::general) {
        if (err.empty())
            post(r.conn, RESET_DONE, 0, r.ticket, 0);
        else
            send_error(r.conn, r.ticket, err, code);
    }
    void add_graph(const Registration &r) {
        std::vector<Use> use;
        {
            std::lock_guard<std::mutex> lock(mutex);
            use = uses(r.conn.get());
        }
        std::string name;
        try {
            // Only this thread fills slots, and a slot nobody holds cannot be opened, so `use` can
            // only change from held to free while the backend works.
            auto added = backend->register_graph(r.image, r.constants, use);
            name = added.info.name;
            std::lock_guard<std::mutex> lock(mutex);
            if (added.slot > graphs.size())
                throw std::logic_error("backend skipped a graph slot");
            if (added.slot == graphs.size())
                graphs.emplace_back();
            auto &g = graphs[added.slot];
            if (g.info.name != name) {
                g = {};
                g.registered = true;
                g.stats.name = name;
                g.stats.state_bytes = added.info.state_bytes;
                g.info = std::move(added.info);
            }
            if (conns.count(r.client)) { // it may have left in the meantime
                r.conn->graphs.push_back(added.slot);
                g.holds++;
            }
        } catch (const Error &e) {
            return send_error(r.conn, r.ticket, e.what(), e.code);
        } catch (const std::exception &e) {
            return send_error(r.conn, r.ticket, e.what());
        }
        post(r.conn, REGISTERED, 0, r.ticket, 0, {view(name)});
    }
    void exec_loop() {
        auto last_work = Clock::now();
        const auto idle_after = from_ms(options.idle_close_ms);
        std::vector<Buffer> in;
        in.reserve(16);
        std::vector<Job> expired;
        expired.reserve(4);
        for (;;) {
            std::optional<Job> job;
            std::optional<ResetRequest> reset_req;
            std::optional<Registration> registration;
            expired.clear();
            {
                std::unique_lock<std::mutex> lock(mutex);
                for (;;) {
                    if (stopping || release)
                        break;
                    // A RESET runs after every job its client submitted earlier.
                    for (auto it = pending_resets.begin(); it != pending_resets.end(); ++it) {
                        if (scheduler.queued(it->client) == 0) {
                            reset_req = std::move(*it);
                            pending_resets.erase(it);
                            break;
                        }
                    }
                    if (reset_req)
                        break;
                    if (!registrations.empty()) {
                        registration = std::move(registrations.front());
                        registrations.pop_front();
                        break;
                    }
                    job = scheduler.next(Clock::now(), expired);
                    if (job || !expired.empty())
                        break;
                    if (device_held) {
                        if (changed.wait_until(lock, last_work + idle_after) ==
                                std::cv_status::timeout &&
                            scheduler.size() == 0 && pending_resets.empty())
                            break;
                    } else
                        changed.wait(lock);
                }
            }
            for (auto &e : expired)
                reply_status(e, Status::expired);
            if (stopping_now()) {
                if (reset_req)
                    pending_resets.push_back(std::move(*reset_req));
                std::vector<ResetRequest> orphans;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    orphans.swap(pending_resets);
                }
                for (auto &r : orphans)
                    reply_reset(r, "broker stopping");
                break;
            }
            if (take_release()) {
                try {
                    backend->release();
                } catch (const std::exception &) {
                }
                set_held(false);
                continue;
            }
            if (reset_req) {
                std::string err;
                ErrorCode code = ErrorCode::general;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (others_use_state(reset_req->client)) // since the request was accepted
                        err = reset_refused;
                }
                try {
                    if (err.empty())
                        backend->reset_state();
                } catch (const Error &e) {
                    err = e.what();
                    code = e.code;
                } catch (const std::exception &e) {
                    err = e.what();
                }
                reply_reset(*reset_req, err, code);
                continue;
            }
            if (registration) {
                add_graph(*registration);
                set_held(device_held && backend->holds_device());
                continue;
            }
            if (!job) {
                if (device_held && Clock::now() - last_work >= idle_after) {
                    std::vector<Use> use;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        use = uses(nullptr);
                    }
                    bool kept = false;
                    try {
                        kept = !backend->idle(use);
                    } catch (const std::exception &) {
                    }
                    set_held(kept);
                    last_work = Clock::now();
                }
                continue;
            }
            Result r;
            double setup_ms = 0;
            auto t0 = Clock::now();
            r.queue_ms = ms(t0 - job->submitted);
            in.clear();
            for (auto &b : job->inputs)
                in.push_back(view(b));
            try {
                r.outputs = backend->run_timed(job->graph, in, r.dsp_ms, setup_ms);
                r.status = Status::ok;
            } catch (const BusyError &e) {
                r.error = e.what();
                r.status = Status::busy;
            } catch (const Error &e) {
                r.error = e.what();
                r.code = e.code;
            } catch (const std::exception &e) {
                r.error = e.what();
            }
            auto t1 = Clock::now();
            r.run_ms = ms(t1 - t0);
            last_work = t1;
            // A session can stay open after a job that failed or found the DSP busy, too.
            const bool held = backend->holds_device();
            std::shared_ptr<Conn> c;
            {
                std::lock_guard<std::mutex> lock(mutex);
                device_held = held;
                scheduler.ran(job->graph);
                if (r.status == Status::ok) {
                    auto &s = graphs[job->graph].stats;
                    double a = s.runs ? 0.1 : 1.0;
                    // What a job costs once a session is open; admission counts on this.
                    s.mean_run_ms += a * (std::max(0.0, r.run_ms - setup_ms) - s.mean_run_ms);
                    s.mean_dsp_ms += a * (r.dsp_ms - s.mean_dsp_ms);
                    s.runs++;
                }
                if (conns.size() == 1 && conns.begin()->first == job->client)
                    c = conns.begin()->second;
                else {
                    auto it = conns.find(job->client);
                    if (it != conns.end())
                        c = it->second;
                }
            }
            if (c)
                reply(c, *job, r);
        }
    }
    void set_held(bool held) {
        std::lock_guard<std::mutex> lock(mutex);
        device_held = held;
    }
    bool stopping_now() {
        std::lock_guard<std::mutex> lock(mutex);
        return stopping;
    }
    bool take_release() {
        std::lock_guard<std::mutex> lock(mutex);
        bool r = release;
        release = false;
        return r;
    }
};

Server::Server(std::unique_ptr<Backend> b, ServerOptions o)
    : impl_(std::make_unique<Impl>(std::move(b), std::move(o))) {}
Server::~Server() { stop(); }
void Server::start() {
    auto &m = *impl_;
    if (m.started)
        throw std::runtime_error("broker already started");
    auto a = address(m.options.socket);
    std::error_code ec;
    if (std::filesystem::is_socket(m.options.socket, ec)) {
        // Left behind by a daemon that was killed, unless something still answers on it.
        int probe = ::socket(AF_UNIX, SOCK_STREAM, 0);
        const bool answered = ::connect(probe, reinterpret_cast<sockaddr *>(&a), sizeof a) == 0;
        ::close(probe);
        if (answered)
            throw std::runtime_error("another daemon is already serving " +
                                     m.options.socket.string());
        std::filesystem::remove(m.options.socket, ec);
    }
    m.listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (m.listen_fd < 0)
        throw std::runtime_error("cannot create broker socket");
    nonblocking(m.listen_fd);
    auto old = ::umask(0077); // owner-only socket
    int bound = ::bind(m.listen_fd, reinterpret_cast<sockaddr *>(&a), sizeof a);
    ::umask(old);
    if (bound < 0 || ::listen(m.listen_fd, int(max_connections)) < 0) {
        ::close(m.listen_fd);
        m.listen_fd = -1;
        throw std::runtime_error("cannot listen on " + m.options.socket.string() + ": " +
                                 std::strerror(errno));
    }
    if (::pipe(m.wake) < 0) {
        ::close(m.listen_fd);
        m.listen_fd = -1;
        throw std::runtime_error("cannot create broker wake pipe");
    }
    nonblocking(m.wake[0]);
    nonblocking(m.wake[1]);
    m.started = true;
    m.io = std::thread([&m] { m.io_loop(); });
    m.exec = std::thread([&m] { m.exec_loop(); });
}
void Server::stop() {
    if (!impl_ || !impl_->started)
        return;
    auto &m = *impl_;
    std::vector<Job> pending;
    {
        std::lock_guard<std::mutex> lock(m.mutex);
        if (m.stopping)
            return;
        m.stopping = true;
        for (auto &[id, _] : m.conns) {
            auto d = m.scheduler.drop(id);
            pending.insert(pending.end(), std::make_move_iterator(d.begin()),
                           std::make_move_iterator(d.end()));
        }
    }
    for (auto &j : pending)
        m.reply_status(j, Status::error, "broker stopping");
    m.changed.notify_all();
    m.wake_io();
    if (m.io.joinable())
        m.io.join();
    if (m.exec.joinable())
        m.exec.join();
    try {
        m.backend->release();
    } catch (const std::exception &) {
    }
    for (auto &[_, c] : m.conns)
        ::close(c->fd);
    m.conns.clear();
    ::close(m.listen_fd);
    ::close(m.wake[0]);
    ::close(m.wake[1]);
    std::error_code ec;
    std::filesystem::remove(m.options.socket, ec);
}
void Server::release_device() {
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->release = true;
    }
    impl_->changed.notify_all();
}
std::vector<Server::GraphStats> Server::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<GraphStats> out;
    for (auto &g : impl_->graphs)
        out.push_back(g.stats);
    return out;
}

// ---------------------------------------------------------------- client
Client::Client(const std::filesystem::path &socket) {
    auto a = address(socket);
    fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd_ < 0)
        throw std::runtime_error("cannot create broker client socket");
    no_sigpipe(fd_);
    if (::connect(fd_, reinterpret_cast<sockaddr *>(&a), sizeof a) < 0) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("cannot connect to broker at " + socket.string());
    }
}
Client::~Client() {
    if (fd_ >= 0)
        ::close(fd_);
}
namespace {
Result decode_result(Frame &f) {
    if (f.parts.size() < 2)
        throw std::runtime_error("malformed broker result");
    Result r;
    r.status = Status(f.h.value);
    size_t at = 0;
    r.queue_ms = take<double>(f.parts[0], at);
    r.run_ms = take<double>(f.parts[0], at);
    r.dsp_ms = take<double>(f.parts[0], at);
    if (at + sizeof(uint32_t) <= f.parts[0].size()) // absent from daemons before v0.1
        r.code = ErrorCode(take<uint32_t>(f.parts[0], at));
    r.error.assign(f.parts[1].begin(), f.parts[1].end());
    r.outputs.reserve(f.parts.size() - 2);
    for (size_t i = 2; i < f.parts.size(); i++)
        r.outputs.push_back(std::move(f.parts[i]));
    return r;
}
} // namespace
Client::Reply Client::ask(uint32_t type, uint64_t value, const std::vector<Buffer> &parts,
                          uint32_t expected) {
    const uint64_t request = next_ticket_++;
    send_frame(fd_, Type(type), 0, request, value, parts);
    for (;;) {
        auto f = read_frame(fd_);
        if (f.h.type == RESULT) { // a job submitted earlier has finished
            pending_[f.h.ticket] = decode_result(f);
            continue;
        }
        if (f.h.ticket != request)
            throw std::runtime_error("unexpected broker reply");
        if (f.h.type == ERROR)
            throw Error(ErrorCode(uint32_t(f.h.value)),
                        "broker: " + (f.parts.empty() ? std::string()
                                                      : std::string(f.parts[0].begin(),
                                                                    f.parts[0].end())));
        if (f.h.type != expected)
            throw std::runtime_error("unexpected broker reply type");
        return {f.h.stream, f.h.value, std::move(f.parts)};
    }
}
Client::Daemon Client::hello(const std::string &client_name) {
    std::vector<Buffer> parts;
    if (!client_name.empty())
        parts.push_back(view(client_name));
    const auto r = ask(HELLO, protocol_version, parts, WELCOME);
    if (r.parts.size() < 2)
        throw std::runtime_error("malformed broker WELCOME");
    Daemon d;
    size_t at = 0;
    d.protocol = take<uint32_t>(r.parts[0], at);
    d.mode = Mode(take<uint32_t>(r.parts[0], at));
    d.features = take<uint32_t>(r.parts[0], at);
    d.version.assign(r.parts[1].begin(), r.parts[1].end());
    return d;
}
ServerStatus Client::status() {
    const auto r = ask(STATUS, 0, {}, STATUS_REPLY);
    if (r.parts.size() < 3)
        throw std::runtime_error("malformed broker STATUS_REPLY");
    ServerStatus st;
    size_t at = 0;
    st.protocol_version = take<uint32_t>(r.parts[0], at);
    st.mode = Mode(take<uint32_t>(r.parts[0], at));
    const auto flags = take<uint32_t>(r.parts[0], at);
    st.available = flags & status_available;
    st.device_held = flags & status_device_held;
    st.active_clients = take<uint32_t>(r.parts[0], at);
    st.active_streams = take<uint32_t>(r.parts[0], at);
    st.queued_jobs = take<uint32_t>(r.parts[0], at);
    st.utilization = take<double>(r.parts[0], at);
    st.utilization_limit = take<double>(r.parts[0], at);
    const auto count = take<uint32_t>(r.parts[0], at);
    st.error.assign(r.parts[1].begin(), r.parts[1].end());
    const auto &names = r.parts[2];
    at = 0;
    for (uint32_t i = 0; i < count; i++) {
        const auto length = take<uint32_t>(names, at);
        if (length > names.size() - at)
            throw std::runtime_error("truncated broker graph list");
        st.graphs.emplace_back(names.begin() + std::ptrdiff_t(at),
                               names.begin() + std::ptrdiff_t(at + length));
        at += length;
    }
    return st;
}
Client::Stream Client::open(const StreamSpec &spec) {
    Bytes record;
    put(record, uint32_t(spec.cls));
    put(record, uint32_t(spec.latest_only));
    put(record, spec.period_ms);
    put(record, spec.deadline_ms);
    put(record, spec.cost_hint_ms);
    const auto r = ask(OPEN, 0, {view(spec.graph), view(record)}, OPENED);
    if (r.parts.size() != 1)
        throw std::runtime_error("malformed broker OPENED");
    Stream s;
    s.id = r.stream;
    size_t at = 0;
    auto nin = take<uint32_t>(r.parts[0], at), nout = take<uint32_t>(r.parts[0], at);
    for (uint32_t i = 0; i < nin; i++)
        s.input_bytes.push_back(size_t(take<uint64_t>(r.parts[0], at)));
    for (uint32_t i = 0; i < nout; i++)
        s.output_bytes.push_back(size_t(take<uint64_t>(r.parts[0], at)));
    return s;
}
std::string Client::register_graph(const Bytes &image, const Bytes &constants) {
    const auto r = ask(REGISTER, 0, {view(image), view(constants)}, REGISTERED);
    if (r.parts.size() != 1)
        throw std::runtime_error("malformed broker registration reply");
    return {r.parts[0].begin(), r.parts[0].end()};
}
void Client::unregister_graph(const std::string &name) {
    send_frame(fd_, UNREGISTER, 0, 0, 0, {view(name)});
}
void Client::close(const Stream &s) { send_frame(fd_, CLOSE, s.id, 0, 0, {}); }
uint64_t Client::submit(const Stream &s, const std::vector<Buffer> &inputs) {
    uint64_t t = next_ticket_++;
    send_frame(fd_, SUBMIT, s.id, t, 0, inputs);
    return t;
}
std::optional<Result> Client::wait_for(uint64_t ticket, std::chrono::milliseconds timeout) {
    const auto until = Clock::now() + timeout;
    while (!pending_.count(ticket)) {
        pollfd p{fd_, POLLIN, 0};
        const double left = std::clamp(ms(until - Clock::now()), 0.0, 60000.0);
        const int ready = ::poll(&p, 1, int(std::ceil(left)));
        if (ready < 0 && errno != EINTR)
            throw std::runtime_error("cannot wait for the broker");
        if (ready <= 0) {
            if (Clock::now() >= until)
                return std::nullopt;
            continue;
        }
        auto f = read_frame(fd_);
        if (f.h.type != RESULT)
            throw std::runtime_error("unexpected broker frame while waiting");
        pending_[f.h.ticket] = decode_result(f);
    }
    return wait(ticket);
}
Result Client::wait(uint64_t ticket) {
    auto it = pending_.find(ticket);
    if (it != pending_.end()) {
        Result r = std::move(it->second);
        pending_.erase(it);
        return r;
    }
    for (;;) {
        auto f = read_frame(fd_);
        if (f.h.type != RESULT)
            throw std::runtime_error("unexpected broker frame while waiting");
        if (f.h.ticket == ticket)
            return decode_result(f);
        pending_[f.h.ticket] = decode_result(f);
    }
}
std::vector<Bytes> Client::run(const Stream &s, const std::vector<Buffer> &inputs) {
    auto r = wait(submit(s, inputs));
    if (r.status != Status::ok)
        throw Error(r.code, std::string("broker job ") + to_string(r.status) +
                                (r.error.empty() ? "" : ": " + r.error));
    return std::move(r.outputs);
}
void Client::reset_state() { ask(RESET, 0, {}, RESET_DONE); }
} // namespace hexecutor::broker
