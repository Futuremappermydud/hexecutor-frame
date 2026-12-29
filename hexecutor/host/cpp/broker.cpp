// SPDX-License-Identifier: LGPL-3.0-or-later
// CDSP broker: scheduler, admission, non-blocking Unix-socket server and client.
#include "hexecutor/broker.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <poll.h>
#include <set>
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
constexpr size_t max_payload = 64u << 20, max_count = 16, max_frame_payload = 128u << 20;
constexpr uint32_t feature_status = 1u << 0;
constexpr uint32_t feature_busy = 1u << 1;
constexpr uint32_t status_flag_available = 1u << 0;
constexpr uint32_t status_flag_device_held = 1u << 1;

enum Type : uint32_t {
    OPEN = 1,
    OPENED,
    ERROR,
    SUBMIT,
    RESULT,
    CLOSE,
    RESET,
    RESET_DONE,
    REGISTER,
    REGISTERED,
    HELLO,
    WELCOME,
    STATUS,
    STATUS_REPLY,
};
struct Header {
    uint32_t magic, type, stream, count;
    uint64_t ticket, value;
};
static_assert(sizeof(Header) == 32);
struct Frame {
    Header h{};
    std::vector<Bytes> parts;
};

int send_flags(bool nonblock) {
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    if (nonblock)
        flags |= MSG_DONTWAIT;
    return flags;
}

bool set_nonblocking(int fd) {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0)
        return false;
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

Bytes serialize_frame(Type type, uint32_t stream, uint64_t ticket, uint64_t value,
                      const Buffer *parts, size_t num_parts) {
    if (num_parts > max_count)
        throw std::runtime_error("too many frame parts");
    size_t total = sizeof(Header);
    size_t payload_sum = 0;
    for (size_t i = 0; i < num_parts; i++) {
        if (parts[i].bytes > max_payload)
            throw std::runtime_error("frame part too large");
        payload_sum += parts[i].bytes;
        if (payload_sum > max_frame_payload)
            throw std::runtime_error("frame total payload too large");
        total += sizeof(uint64_t) + parts[i].bytes;
    }
    Bytes buf(total);
    Header h{magic, type, stream, uint32_t(num_parts), ticket, value};
    size_t at = 0;
    std::memcpy(buf.data() + at, &h, sizeof h);
    at += sizeof h;
    for (size_t i = 0; i < num_parts; i++) {
        uint64_t n = parts[i].bytes;
        std::memcpy(buf.data() + at, &n, sizeof n);
        at += sizeof n;
        if (n) {
            std::memcpy(buf.data() + at, parts[i].data, size_t(n));
            at += size_t(n);
        }
    }
    return buf;
}

bool read_all(int fd, void *p, size_t n) {
    auto *b = static_cast<uint8_t *>(p);
    size_t got = 0;
    while (got < n) {
        auto k = ::recv(fd, b + got, n - got, 0);
        if (k < 0 && errno == EINTR)
            continue;
        if (k == 0 && got == 0)
            return false;
        if (k <= 0)
            throw std::runtime_error("broker connection closed mid-frame");
        got += size_t(k);
    }
    return true;
}
void send_all_iov(int fd, struct iovec *iov, int iovcnt) {
    while (iovcnt > 0) {
        struct msghdr msg{};
        msg.msg_iov = iov;
        msg.msg_iovlen = iovcnt;
        auto k = ::sendmsg(fd, &msg, send_flags(false));
        if (k < 0 && errno == EINTR)
            continue;
        if (k <= 0)
            throw std::runtime_error("broker connection closed while sending");
        size_t written = size_t(k);
        while (iovcnt > 0 && written >= iov[0].iov_len) {
            written -= iov[0].iov_len;
            iov++;
            iovcnt--;
        }
        if (written > 0 && iovcnt > 0) {
            iov[0].iov_base = static_cast<char *>(iov[0].iov_base) + written;
            iov[0].iov_len -= written;
        }
    }
}
void send_frame(int fd, Type type, uint32_t stream, uint64_t ticket, uint64_t value,
                const Buffer *parts, size_t num_parts) {
    if (num_parts > max_count)
        throw std::runtime_error("too many frame parts");
    Header h{magic, type, stream, uint32_t(num_parts), ticket, value};
    struct iovec iov[1 + max_count * 2];
    uint64_t lengths[max_count];
    int iovcnt = 0;
    iov[iovcnt++] = {&h, sizeof h};
    for (size_t i = 0; i < num_parts; i++) {
        if (parts[i].bytes > max_payload)
            throw std::runtime_error("frame part too large");
        lengths[i] = parts[i].bytes;
        iov[iovcnt++] = {&lengths[i], sizeof(uint64_t)};
        if (parts[i].bytes)
            iov[iovcnt++] = {const_cast<void *>(parts[i].data), parts[i].bytes};
    }
    send_all_iov(fd, iov, iovcnt);
}
void send_frame(int fd, Type type, uint32_t stream, uint64_t ticket, uint64_t value,
                const std::vector<Buffer> &parts) {
    send_frame(fd, type, stream, ticket, value, parts.data(), parts.size());
}
std::optional<Frame> read_frame(int fd) {
    Frame f;
    if (!read_all(fd, &f.h, sizeof f.h))
        return std::nullopt;
    if (f.h.magic != magic || f.h.count > max_count)
        throw std::runtime_error("malformed broker frame");
    f.parts.resize(f.h.count);
    size_t payload_sum = 0;
    for (auto &p : f.parts) {
        uint64_t n = 0;
        if (!read_all(fd, &n, sizeof n) || n > max_payload ||
            payload_sum + size_t(n) > max_frame_payload)
            throw std::runtime_error("malformed broker frame part");
        payload_sum += size_t(n);
        p.resize(size_t(n));
        if (n && !read_all(fd, p.data(), p.size()))
            throw std::runtime_error("broker connection closed mid-frame");
    }
    return f;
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
double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
Clock::duration from_ms(double v) {
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(v));
}
} // namespace

// ---------------------------------------------------------------- server
struct Server::Impl {
    struct Stream {
        StreamSpec spec;
        size_t graph = 0;
    };
    enum class ReadStage { header, part_len, part_data };
    enum class ReadResult { frame, again, eof, error };
    struct Inbound {
        ReadStage stage = ReadStage::header;
        Frame frame;
        size_t header_got = 0;
        size_t part_idx = 0;
        uint64_t part_len = 0;
        size_t part_got = 0;
        size_t total_payload = 0;
        bool active = false;
        Clock::time_point last_progress{};
        void reset() {
            stage = ReadStage::header;
            frame = Frame{};
            header_got = 0;
            part_idx = 0;
            part_len = 0;
            part_got = 0;
            total_payload = 0;
            active = false;
        }
    };
    struct Conn {
        int fd = -1;
        std::string name;
        // Outbox fields are protected by `send`. Never acquire Server::Impl::mutex while holding `send`.
        std::mutex send;
        std::deque<Bytes> outbox;
        size_t outbox_bytes = 0;
        size_t outbox_offset = 0;
        Clock::time_point write_stalled_since{};
        bool dead = false;
        // Inbound state is owned exclusively by io_loop().
        Inbound inbound;
        // Streams are protected by Server::Impl::mutex.
        std::map<uint32_t, Stream> streams;
        uint32_t next_stream = 1;
    };
    std::unique_ptr<Backend> backend;
    ServerOptions options;
    std::vector<GraphInfo> graphs;
    std::set<std::string> startup_graphs;
    std::map<std::string, std::set<uint64_t>> dynamic_owners;
    std::deque<std::string> pending_unregisters;
    int listen_fd = -1, wake[2] = {-1, -1};
    std::thread io, exec;
    mutable std::mutex mutex;
    std::condition_variable changed;
    bool stopping = false, started = false, release = false, device_held = false;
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
    std::vector<GraphStats> stats;

    Impl(std::unique_ptr<Backend> b, ServerOptions o)
        : backend(std::move(b)), options(std::move(o)), admission(options.utilization_limit) {
        if (!backend)
            throw std::runtime_error("broker needs a backend");
        graphs = backend->graphs();
        stats.resize(graphs.size());
        for (size_t i = 0; i < graphs.size(); i++) {
            if (!graphs[i].name.empty())
                startup_graphs.insert(graphs[i].name);
            stats[i].state_bytes =
                graphs[i].state_bytes ? graphs[i].state_bytes : backend->state_bytes();
        }
    }

    void notify_io() {
        if (wake[1] < 0)
            return;
        char x = 1;
        while (::write(wake[1], &x, 1) < 0 && errno == EINTR) {
        }
    }

    // Flush queued outbound frames without blocking. Returns false if the connection died.
    bool flush_outbox(const std::shared_ptr<Conn> &c) {
        std::lock_guard<std::mutex> g(c->send);
        if (c->dead || c->fd < 0)
            return false;
        while (!c->outbox.empty()) {
            const Bytes &front = c->outbox.front();
            const uint8_t *p = front.data() + c->outbox_offset;
            size_t rem = front.size() - c->outbox_offset;
            auto k = ::send(c->fd, p, rem, send_flags(true));
            if (k > 0) {
                c->outbox_offset += size_t(k);
                c->outbox_bytes -= size_t(k);
                c->write_stalled_since = Clock::now();
                if (c->outbox_offset == front.size()) {
                    c->outbox.pop_front();
                    c->outbox_offset = 0;
                }
            } else if (k < 0 && errno == EINTR) {
                continue;
            } else if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                return true;
            } else {
                c->dead = true;
                c->outbox.clear();
                c->outbox_bytes = 0;
                c->outbox_offset = 0;
                return false;
            }
        }
        return true;
    }

    void enqueue_frame(const std::shared_ptr<Conn> &c, Bytes raw, bool on_io_thread) {
        bool overflowed = false;
        bool need_wake = false;
        {
            std::lock_guard<std::mutex> g(c->send);
            if (c->dead)
                return;
            const bool frame_cap = options.max_client_outbox_frames > 0 &&
                                   c->outbox.size() >= options.max_client_outbox_frames;
            const bool byte_cap = options.max_client_outbox_bytes > 0 &&
                                  c->outbox_bytes + raw.size() > options.max_client_outbox_bytes;
            if (frame_cap || byte_cap) {
                c->dead = true;
                c->outbox.clear();
                c->outbox_bytes = 0;
                c->outbox_offset = 0;
                overflowed = true;
            } else {
                const bool was_empty = c->outbox.empty();
                if (was_empty)
                    c->write_stalled_since = Clock::now();
                c->outbox_bytes += raw.size();
                c->outbox.push_back(std::move(raw));
                need_wake = !on_io_thread && was_empty;
            }
        }
        if (overflowed) {
            if (!on_io_thread)
                notify_io();
            return;
        }
        if (on_io_thread)
            flush_outbox(c);
        else if (need_wake)
            notify_io();
    }

    void send_frame_async(const std::shared_ptr<Conn> &c, Type type, uint32_t stream,
                          uint64_t ticket, uint64_t value, const Buffer *parts, size_t num_parts,
                          bool on_io_thread) {
        try {
            enqueue_frame(c, serialize_frame(type, stream, ticket, value, parts, num_parts),
                          on_io_thread);
        } catch (const std::exception &) {
            std::lock_guard<std::mutex> g(c->send);
            c->dead = true;
            c->outbox.clear();
            c->outbox_bytes = 0;
            c->outbox_offset = 0;
            if (!on_io_thread)
                notify_io();
        }
    }

    void reply(const std::shared_ptr<Conn> &c, const Job &job, Status status, const Result &r,
               bool on_io_thread = false) {
        struct {
            double queue_ms, run_ms, dsp_ms;
        } timing{r.queue_ms, r.run_ms, r.dsp_ms};
        Buffer parts[max_count];
        parts[0] = {&timing, sizeof timing};
        parts[1] = view(r.error);
        size_t count = 2;
        for (auto &o : r.outputs) {
            if (count >= max_count) {
                std::lock_guard<std::mutex> g(c->send);
                c->dead = true;
                if (!on_io_thread)
                    notify_io();
                return;
            }
            parts[count++] = view(o);
        }
        send_frame_async(c, RESULT, job.stream, job.ticket, uint64_t(status), parts, count,
                         on_io_thread);
    }

    void reply_status(const Job &job, Status status, const std::string &error = {},
                      bool on_io_thread = false) {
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
        reply(c, job, status, r, on_io_thread);
    }

    void send_error(const std::shared_ptr<Conn> &c, uint32_t stream, uint64_t ticket,
                    const std::string &text, bool on_io_thread = true) {
        Buffer part = view(text);
        send_frame_async(c, ERROR, stream, ticket, 0, &part, 1, on_io_thread);
    }

    double graph_cost(size_t graph) const {
        if (graph >= stats.size() || !stats[graph].runs)
            return -1;
        return std::max(stats[graph].mean_run_ms, 0.01);
    }

    bool graph_in_use_locked(size_t idx) const {
        if (scheduler.queued_for_graph(idx) > 0)
            return true;
        for (const auto &[_, c] : conns)
            for (const auto &[__, s] : c->streams)
                if (s.graph == idx)
                    return true;
        return false;
    }

    void maybe_schedule_unregister_locked(const std::string &name) {
        if (name.empty() || startup_graphs.count(name))
            return;
        auto oit = dynamic_owners.find(name);
        if (oit != dynamic_owners.end() && !oit->second.empty())
            return;
        auto git = std::find_if(graphs.begin(), graphs.end(),
                                [&](const GraphInfo &g) { return g.name == name; });
        if (git == graphs.end())
            return;
        size_t idx = size_t(git - graphs.begin());
        if (graph_in_use_locked(idx))
            return;
        if (std::find(pending_unregisters.begin(), pending_unregisters.end(), name) ==
            pending_unregisters.end())
            pending_unregisters.push_back(name);
    }

    bool other_client_has_active_stream_locked(uint64_t requester) const {
        const bool backend_stateful = backend->state_bytes() > 0;
        for (const auto &[cid, c] : conns) {
            if (cid == requester)
                continue;
            for (const auto &[_, s] : c->streams) {
                const bool graph_stateful =
                    s.graph < stats.size() && stats[s.graph].state_bytes > 0;
                if (backend_stateful || graph_stateful)
                    return true;
            }
        }
        return false;
    }

    ReadResult read_step(Conn &c, std::optional<Frame> &out) {
        auto &in = c.inbound;
        for (;;) {
            uint8_t *dst = nullptr;
            size_t rem = 0;
            if (in.stage == ReadStage::header) {
                dst = reinterpret_cast<uint8_t *>(&in.frame.h) + in.header_got;
                rem = sizeof(Header) - in.header_got;
            } else if (in.stage == ReadStage::part_len) {
                dst = reinterpret_cast<uint8_t *>(&in.part_len) + in.part_got;
                rem = sizeof(uint64_t) - in.part_got;
            } else {
                dst = in.frame.parts[in.part_idx].data() + in.part_got;
                rem = size_t(in.part_len) - in.part_got;
            }
            auto k = ::recv(c.fd, dst, rem, MSG_DONTWAIT);
            if (k < 0) {
                if (errno == EINTR)
                    continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK)
                    return ReadResult::again;
                return ReadResult::error;
            }
            if (k == 0)
                return ReadResult::eof;
            in.active = true;
            in.last_progress = Clock::now();
            if (in.stage == ReadStage::header) {
                in.header_got += size_t(k);
                if (in.header_got < sizeof(Header))
                    continue;
                if (in.frame.h.magic != magic || in.frame.h.count > max_count)
                    return ReadResult::error;
                if (in.frame.h.count == 0) {
                    out = std::move(in.frame);
                    in.reset();
                    return ReadResult::frame;
                }
                in.frame.parts.resize(in.frame.h.count);
                in.stage = ReadStage::part_len;
                in.part_idx = 0;
                in.part_got = 0;
            } else if (in.stage == ReadStage::part_len) {
                in.part_got += size_t(k);
                if (in.part_got < sizeof(uint64_t))
                    continue;
                if (in.part_len > max_payload ||
                    in.total_payload + size_t(in.part_len) > max_frame_payload)
                    return ReadResult::error;
                in.total_payload += size_t(in.part_len);
                in.frame.parts[in.part_idx].resize(size_t(in.part_len));
                in.part_got = 0;
                if (in.part_len == 0) {
                    in.part_idx++;
                    if (in.part_idx == in.frame.parts.size()) {
                        out = std::move(in.frame);
                        in.reset();
                        return ReadResult::frame;
                    }
                } else {
                    in.stage = ReadStage::part_data;
                }
            } else {
                in.part_got += size_t(k);
                if (in.part_got < size_t(in.part_len))
                    continue;
                in.part_idx++;
                in.part_got = 0;
                if (in.part_idx == in.frame.parts.size()) {
                    out = std::move(in.frame);
                    in.reset();
                    return ReadResult::frame;
                }
                in.stage = ReadStage::part_len;
            }
        }
    }

    void handle(uint64_t id, const std::shared_ptr<Conn> &c, Frame &f) {
        if (f.h.type == HELLO) {
            if (f.h.value != protocol_version) {
                send_error(c, 0, f.h.ticket,
                           "unsupported broker protocol version " + std::to_string(f.h.value) +
                               "; server supports " + std::to_string(protocol_version),
                           true);
                return;
            }
            if (!f.parts.empty()) {
                size_t n = std::min<size_t>(f.parts[0].size(), 128);
                c->name.assign(reinterpret_cast<const char *>(f.parts[0].data()), n);
            }
            Bytes rec;
            put(rec, uint32_t(protocol_version));
            put(rec, uint32_t(backend->mode()));
            put(rec, uint32_t(feature_status | feature_busy));
            Buffer part = view(rec);
            send_frame_async(c, WELCOME, 0, f.h.ticket, protocol_version, &part, 1, true);
        } else if (f.h.type == STATUS) {
            std::string reason;
            bool avail = backend->available(reason);
            Mode m = backend->mode();
            Bytes rec, packed_graphs;
            {
                std::lock_guard<std::mutex> lock(mutex);
                uint32_t active_streams = 0;
                for (const auto &[_, conn] : conns)
                    active_streams += uint32_t(conn->streams.size());
                std::vector<std::string> names;
                for (const auto &g : graphs)
                    if (!g.name.empty())
                        names.push_back(g.name);
                uint32_t flags = (avail ? status_flag_available : 0u) |
                                 (device_held ? status_flag_device_held : 0u);
                put(rec, uint32_t(protocol_version));
                put(rec, uint32_t(m));
                put(rec, flags);
                put(rec, uint32_t(conns.size()));
                put(rec, active_streams);
                put(rec, uint32_t(scheduler.size()));
                put(rec, admission.utilization());
                put(rec, options.utilization_limit);
                put(rec, uint32_t(names.size()));
                for (const auto &n : names) {
                    put(packed_graphs, uint32_t(n.size()));
                    packed_graphs.insert(packed_graphs.end(), n.begin(), n.end());
                }
            }
            Buffer parts[3] = {view(rec), view(reason), view(packed_graphs)};
            send_frame_async(c, STATUS_REPLY, 0, f.h.ticket, avail ? 1u : 0u, parts, 3, true);
        } else if (f.h.type == OPEN) {
            if (f.parts.size() != 2)
                throw std::runtime_error("malformed OPEN");
            std::string unavail;
            if (!backend->available(unavail))
                return send_error(c, 0, f.h.ticket,
                                  "broker unavailable: " +
                                      (unavail.empty() ? std::string("backend unavailable") : unavail),
                                  true);
            StreamSpec spec;
            spec.graph.assign(f.parts[0].begin(), f.parts[0].end());
            size_t at = 0;
            auto cls = take<uint32_t>(f.parts[1], at);
            spec.latest_only = take<uint32_t>(f.parts[1], at) != 0;
            spec.period_ms = take<double>(f.parts[1], at);
            spec.deadline_ms = take<double>(f.parts[1], at);
            spec.cost_hint_ms = take<double>(f.parts[1], at);
            if (spec.graph.empty() || cls > uint32_t(Class::bulk) || !(spec.deadline_ms > 0) ||
                !(spec.period_ms >= 0))
                return send_error(c, 0, f.h.ticket, "invalid stream specification", true);
            spec.cls = Class(cls);
            size_t graph;
            uint32_t sid;
            Bytes sizes;
            {
                std::lock_guard<std::mutex> lock(mutex);
                auto g = std::find_if(graphs.begin(), graphs.end(), [&](const GraphInfo &x) {
                    return !x.name.empty() && x.name == spec.graph;
                });
                if (g == graphs.end())
                    return send_error(c, 0, f.h.ticket, "unknown graph " + spec.graph, true);
                graph = size_t(g - graphs.begin());
                sid = c->next_stream++;
                double cost = graph_cost(graph);
                if (cost < 0)
                    cost = spec.cost_hint_ms;
                if (spec.period_ms > 0 && !(cost > 0))
                    return send_error(
                        c, 0, f.h.ticket,
                        "admission refused: periodic stream requires a positive cost_hint_ms until "
                        "the graph has been measured",
                        true);
                if (!admission.admit((id << 32) | sid, spec.period_ms, cost))
                    return send_error(c, 0, f.h.ticket,
                                      "admission refused: utilization would exceed the limit", true);
                c->streams[sid] = {spec, graph};
                put(sizes, uint32_t(g->input_bytes.size()));
                put(sizes, uint32_t(g->output_bytes.size()));
                for (auto n : g->input_bytes)
                    put(sizes, uint64_t(n));
                for (auto n : g->output_bytes)
                    put(sizes, uint64_t(n));
            }
            Buffer part = view(sizes);
            send_frame_async(c, OPENED, sid, f.h.ticket, 0, &part, 1, true);
        } else if (f.h.type == REGISTER) {
            if (f.parts.size() != 2)
                return send_error(c, 0, f.h.ticket, "REGISTER needs image and constants", true);
            {
                std::lock_guard<std::mutex> lock(mutex);
                registrations.push_back(
                    {c, id, f.h.ticket, std::move(f.parts[0]), std::move(f.parts[1])});
            }
            changed.notify_one();
        } else if (f.h.type == SUBMIT) {
            Job job;
            job.client = id;
            job.stream = f.h.stream;
            job.ticket = f.h.ticket;
            job.submitted = Clock::now();
            std::optional<Job> displaced;
            Status fail_status = Status::ok;
            std::string error;
            std::string unavail;
            if (!backend->available(unavail)) {
                fail_status = Status::error;
                error = "broker unavailable: " +
                        (unavail.empty() ? std::string("backend unavailable") : unavail);
            } else {
                std::lock_guard<std::mutex> lock(mutex);
                auto s = (c->streams.size() == 1 && c->streams.begin()->first == f.h.stream)
                             ? c->streams.begin()
                             : c->streams.find(f.h.stream);
                if (s == c->streams.end()) {
                    fail_status = Status::error;
                    error = "unknown stream";
                } else {
                    auto &info = graphs[s->second.graph];
                    bool ok = !info.name.empty() && f.parts.size() == info.input_bytes.size();
                    for (size_t i = 0; ok && i < f.parts.size(); i++)
                        ok = f.parts[i].size() == info.input_bytes[i];
                    if (!ok) {
                        fail_status = Status::error;
                        error = "inputs do not match the graph contract";
                    } else {
                        auto &spec = s->second.spec;
                        const bool replacing =
                            spec.latest_only && scheduler.queued(id, f.h.stream) > 0;
                        if (!replacing) {
                            if (!spec.latest_only && options.max_stream_queue > 0 &&
                                scheduler.queued(id, f.h.stream) >= options.max_stream_queue) {
                                fail_status = Status::busy;
                                error = "stream queue full";
                            } else if (options.max_client_queue > 0 &&
                                       scheduler.queued(id) >= options.max_client_queue) {
                                fail_status = Status::busy;
                                error = "client queue full";
                            } else if (options.max_queue_depth > 0 &&
                                       scheduler.size() >= options.max_queue_depth) {
                                fail_status = Status::busy;
                                error = "broker queue full";
                            }
                        }
                        if (fail_status == Status::ok) {
                            job.graph = s->second.graph;
                            job.cls = spec.cls;
                            job.latest_only = spec.latest_only;
                            job.deadline = job.submitted + from_ms(spec.deadline_ms);
                            job.inputs = std::move(f.parts);
                            displaced = scheduler.submit(std::move(job));
                        }
                    }
                }
            }
            if (fail_status != Status::ok) {
                Result r;
                r.status = fail_status;
                r.error = error;
                reply(c, job, fail_status, r, true);
                return;
            }
            changed.notify_one();
            if (displaced)
                reply_status(*displaced, Status::replaced, {}, true);
        } else if (f.h.type == CLOSE) {
            std::vector<Job> dropped;
            bool notify_exec = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                std::string closed_graph;
                auto sit = c->streams.find(f.h.stream);
                if (sit != c->streams.end()) {
                    if (sit->second.graph < graphs.size())
                        closed_graph = graphs[sit->second.graph].name;
                    c->streams.erase(sit);
                }
                admission.release((id << 32) | f.h.stream);
                dropped = scheduler.drop(id, f.h.stream);
                size_t before = pending_unregisters.size();
                if (!closed_graph.empty())
                    maybe_schedule_unregister_locked(closed_graph);
                notify_exec = pending_unregisters.size() != before;
            }
            if (notify_exec)
                changed.notify_one();
            for (auto &j : dropped)
                reply_status(j, Status::error, "stream closed", true);
        } else if (f.h.type == RESET) {
            bool refused = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!backend->supports_per_client_state() &&
                    other_client_has_active_stream_locked(id)) {
                    refused = true;
                } else {
                    pending_resets.push_back({c, id, f.h.ticket});
                }
            }
            if (refused) {
                send_error(
                    c, 0, f.h.ticket,
                    "cannot reset shared backend state while another client holds an active stream",
                    true);
                return;
            }
            changed.notify_one();
        } else {
            throw std::runtime_error("unexpected frame type from client");
        }
    }

    void disconnect(uint64_t id) {
        std::shared_ptr<Conn> c;
        bool notify_exec = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = conns.find(id);
            if (it == conns.end())
                return;
            c = it->second;
            std::set<std::string> candidate_graphs;
            for (auto &[sid, s] : c->streams) {
                admission.release((id << 32) | sid);
                if (s.graph < graphs.size() && !graphs[s.graph].name.empty())
                    candidate_graphs.insert(graphs[s.graph].name);
            }
            c->streams.clear();
            (void)scheduler.drop(id);
            registrations.erase(std::remove_if(registrations.begin(), registrations.end(),
                                               [&](const Registration &r) { return r.conn == c; }),
                                registrations.end());
            pending_resets.erase(
                std::remove_if(pending_resets.begin(), pending_resets.end(),
                               [&](const ResetRequest &r) { return r.conn == c; }),
                pending_resets.end());
            conns.erase(it);
            for (auto &[name, owners] : dynamic_owners)
                if (owners.erase(id))
                    candidate_graphs.insert(name);
            size_t before = pending_unregisters.size();
            for (const auto &name : candidate_graphs)
                maybe_schedule_unregister_locked(name);
            notify_exec = pending_unregisters.size() != before;
        }
        if (notify_exec)
            changed.notify_one();
        {
            std::lock_guard<std::mutex> g(c->send);
            c->dead = true;
            c->outbox.clear();
            c->outbox_bytes = 0;
            c->outbox_offset = 0;
            if (c->fd >= 0) {
                ::close(c->fd);
                c->fd = -1;
            }
        }
    }

    void io_loop() {
        std::vector<pollfd> fds;
        std::vector<std::pair<uint64_t, std::shared_ptr<Conn>>> order;
        std::vector<uint64_t> to_drop;
        fds.reserve(16);
        order.reserve(16);
        to_drop.reserve(8);
        const auto io_timeout = from_ms(options.client_io_timeout_ms);
        for (;;) {
            fds.clear();
            order.clear();
            to_drop.clear();
            fds.push_back({wake[0], POLLIN, 0});
            fds.push_back({listen_fd, POLLIN, 0});
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (stopping)
                    return;
                for (auto &[id, c] : conns)
                    order.emplace_back(id, c);
            }
            const auto now = Clock::now();
            int timeout_ms = -1;
            auto clamp_timeout = [&](Clock::duration rem) {
                int r = int(std::ceil(ms(rem)));
                if (r < 1)
                    r = 1;
                if (timeout_ms < 0 || r < timeout_ms)
                    timeout_ms = r;
            };
            std::vector<std::pair<uint64_t, std::shared_ptr<Conn>>> live;
            live.reserve(order.size());
            for (auto &[id, c] : order) {
                bool is_dead = false;
                bool has_out = false;
                Clock::time_point stalled_since{};
                {
                    std::lock_guard<std::mutex> g(c->send);
                    is_dead = c->dead || c->fd < 0;
                    has_out = !c->outbox.empty();
                    stalled_since = c->write_stalled_since;
                }
                if (is_dead) {
                    to_drop.push_back(id);
                    continue;
                }
                if (options.client_io_timeout_ms > 0) {
                    if (c->inbound.active) {
                        auto elapsed = now - c->inbound.last_progress;
                        if (elapsed >= io_timeout) {
                            to_drop.push_back(id);
                            continue;
                        }
                        clamp_timeout(io_timeout - elapsed);
                    }
                    if (has_out) {
                        auto elapsed = now - stalled_since;
                        if (elapsed >= io_timeout) {
                            to_drop.push_back(id);
                            continue;
                        }
                        clamp_timeout(io_timeout - elapsed);
                    }
                }
                short ev = POLLIN;
                if (has_out)
                    ev |= POLLOUT;
                fds.push_back({c->fd, ev, 0});
                live.emplace_back(id, c);
            }
            for (uint64_t id : to_drop)
                disconnect(id);
            if (!to_drop.empty())
                continue;

            int ready = ::poll(fds.data(), fds.size(), timeout_ms);
            if (ready < 0) {
                if (errno == EINTR)
                    continue;
                return;
            }
            if (fds[0].revents & POLLIN) {
                char buf[64];
                while (::read(wake[0], buf, sizeof buf) > 0) {
                }
                std::lock_guard<std::mutex> lock(mutex);
                if (stopping)
                    return;
            }
            if (fds[1].revents & POLLIN) {
                for (;;) {
                    int fd = ::accept(listen_fd, nullptr, nullptr);
                    if (fd < 0) {
                        if (errno == EINTR)
                            continue;
                        break;
                    }
                    no_sigpipe(fd);
                    if (!set_nonblocking(fd)) {
                        ::close(fd);
                        continue;
                    }
                    auto c = std::make_shared<Conn>();
                    c->fd = fd;
                    std::lock_guard<std::mutex> lock(mutex);
                    conns[next_conn++] = std::move(c);
                }
            }
            for (size_t i = 2; i < fds.size(); i++) {
                short rev = fds[i].revents;
                if (!rev)
                    continue;
                auto [id, c] = live[i - 2];
                if (rev & POLLNVAL) {
                    disconnect(id);
                    continue;
                }
                if (rev & POLLOUT) {
                    if (!flush_outbox(c)) {
                        disconnect(id);
                        continue;
                    }
                }
                bool disconnected = false;
                if (rev & (POLLIN | POLLHUP | POLLERR)) {
                    constexpr int max_frames_per_turn = 64;
                    for (int n = 0; n < max_frames_per_turn; n++) {
                        std::optional<Frame> frame;
                        auto st = read_step(*c, frame);
                        if (st == ReadResult::again)
                            break;
                        if (st == ReadResult::eof || st == ReadResult::error) {
                            disconnect(id);
                            disconnected = true;
                            break;
                        }
                        try {
                            handle(id, c, *frame);
                        } catch (const std::exception &) {
                            disconnect(id);
                            disconnected = true;
                            break;
                        }
                        bool became_dead = false;
                        {
                            std::lock_guard<std::mutex> g(c->send);
                            became_dead = c->dead;
                        }
                        if (became_dead) {
                            disconnect(id);
                            disconnected = true;
                            break;
                        }
                    }
                }
                if (!disconnected && (rev & (POLLERR | POLLHUP)) && !(rev & POLLIN))
                    disconnect(id);
            }
        }
    }

    void reply_reset(const ResetRequest &r, const std::string &err) {
        if (!err.empty())
            send_error(r.conn, 0, r.ticket, err, false);
        else
            send_frame_async(r.conn, RESET_DONE, 0, r.ticket, 0, nullptr, 0, false);
    }

    void set_device_held(bool held) {
        std::lock_guard<std::mutex> lock(mutex);
        device_held = held;
    }

    void exec_loop() {
        auto last_work = Clock::now();
        bool held = false;
        std::vector<Buffer> in;
        in.reserve(16);
        std::vector<Job> expired;
        expired.reserve(4);
        for (;;) {
            std::optional<Job> job;
            std::optional<ResetRequest> reset_req;
            std::optional<Registration> registration;
            std::string unregister_name;
            expired.clear();
            {
                std::unique_lock<std::mutex> lock(mutex);
                auto idle_after = from_ms(options.idle_close_ms);
                for (;;) {
                    if (stopping || release)
                        break;
                    if (!pending_unregisters.empty()) {
                        unregister_name = std::move(pending_unregisters.front());
                        pending_unregisters.pop_front();
                        break;
                    }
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
                    if (held) {
                        if (changed.wait_until(lock, last_work + idle_after) ==
                                std::cv_status::timeout &&
                            scheduler.size() == 0 && pending_resets.empty() &&
                            registrations.empty() && pending_unregisters.empty())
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
                held = false;
                set_device_held(false);
                continue;
            }
            if (!unregister_name.empty()) {
                bool still_unused = false;
                size_t idx = 0;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    auto oit = dynamic_owners.find(unregister_name);
                    bool owned = oit != dynamic_owners.end() && !oit->second.empty();
                    auto git = std::find_if(graphs.begin(), graphs.end(), [&](const GraphInfo &g) {
                        return g.name == unregister_name;
                    });
                    if (!startup_graphs.count(unregister_name) && !owned && git != graphs.end()) {
                        idx = size_t(git - graphs.begin());
                        still_unused = !graph_in_use_locked(idx);
                    }
                }
                if (still_unused) {
                    bool freed = false;
                    try {
                        freed = backend->unregister_graph(unregister_name);
                    } catch (const std::exception &) {
                    }
                    if (freed) {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (idx < graphs.size() && graphs[idx].name == unregister_name) {
                            graphs[idx] = GraphInfo{};
                            stats[idx] = GraphStats{};
                        }
                        dynamic_owners.erase(unregister_name);
                    }
                }
                continue;
            }
            if (reset_req) {
                std::string err;
                bool multi_client_blocked = false;
                if (!backend->supports_per_client_state()) {
                    std::lock_guard<std::mutex> lock(mutex);
                    multi_client_blocked = other_client_has_active_stream_locked(reset_req->client);
                }
                if (multi_client_blocked) {
                    err = "cannot reset shared backend state while another client holds an active "
                          "stream";
                } else {
                    try {
                        if (backend->supports_per_client_state())
                            backend->reset_client_state(reset_req->client);
                        else
                            backend->reset_state();
                    } catch (const std::exception &e) {
                        err = e.what();
                    }
                }
                reply_reset(*reset_req, err);
                continue;
            }
            if (registration) {
                std::string error, name;
                try {
                    GraphInfo info =
                        backend->register_graph(registration->image, registration->constants);
                    auto backend_graphs = backend->graphs();
                    name = info.name;
                    std::lock_guard<std::mutex> lock(mutex);
                    auto existing = std::find_if(
                        graphs.begin(), graphs.end(),
                        [&](const GraphInfo &g) { return !g.name.empty() && g.name == info.name; });
                    if (existing != graphs.end()) {
                        // Deduplicated existing graph: preserve slot and stats.
                    } else {
                        auto bg = std::find_if(backend_graphs.begin(), backend_graphs.end(),
                                               [&](const GraphInfo &g) { return g.name == info.name; });
                        if (bg != backend_graphs.end()) {
                            size_t slot = size_t(bg - backend_graphs.begin());
                            if (slot >= graphs.size()) {
                                graphs.resize(slot + 1);
                                stats.resize(slot + 1);
                            }
                            graphs[slot] = std::move(info);
                            stats[slot] = GraphStats{};
                            stats[slot].state_bytes = graphs[slot].state_bytes;
                        } else {
                            graphs.push_back(std::move(info));
                            stats.emplace_back();
                            stats.back().state_bytes = graphs.back().state_bytes;
                        }
                    }
                    if (!startup_graphs.count(name)) {
                        if (conns.count(registration->client))
                            dynamic_owners[name].insert(registration->client);
                        else
                            maybe_schedule_unregister_locked(name);
                    }
                } catch (const std::exception &e) {
                    error = e.what();
                }
                Buffer part = view(error.empty() ? name : error);
                send_frame_async(registration->conn, error.empty() ? REGISTERED : ERROR, 0,
                                 registration->ticket, 0, &part, 1, false);
                continue;
            }
            if (!job) {
                if (held && Clock::now() - last_work >= from_ms(options.idle_close_ms)) {
                    try {
                        backend->idle();
                    } catch (const std::exception &) {
                    }
                    held = false;
                    set_device_held(false);
                }
                continue;
            }
            Result r;
            auto t0 = Clock::now();
            r.queue_ms = ms(t0 - job->submitted);
            in.clear();
            for (auto &b : job->inputs)
                in.push_back(view(b));
            double setup_ms = 0;
            try {
                r.outputs = backend->run_timed(job->graph, in, r.dsp_ms, setup_ms);
                r.status = Status::ok;
                if (!held) {
                    held = true;
                    set_device_held(true);
                }
            } catch (const BusyError &e) {
                r.status = Status::busy;
                r.error = e.what();
            } catch (const std::exception &e) {
                r.status = Status::error;
                r.error = e.what();
            }
            auto t1 = Clock::now();
            r.run_ms = ms(t1 - t0);
            const double steady_run_ms = std::max(0.0, r.run_ms - std::max(0.0, setup_ms));
            last_work = t1;
            std::shared_ptr<Conn> c;
            {
                std::lock_guard<std::mutex> lock(mutex);
                scheduler.ran(job->graph);
                if (r.status == Status::ok && job->graph < stats.size()) {
                    auto &s = stats[job->graph];
                    double a = s.runs ? 0.1 : 1.0;
                    s.mean_run_ms += a * (steady_run_ms - s.mean_run_ms);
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
                reply(c, *job, r.status, r, false);
        }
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
    if (std::filesystem::is_socket(m.options.socket, ec))
        std::filesystem::remove(m.options.socket, ec);
    m.listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (m.listen_fd < 0)
        throw std::runtime_error("cannot create broker socket");
    set_nonblocking(m.listen_fd);
    auto old = ::umask(0077); // owner-only socket
    int bound = ::bind(m.listen_fd, reinterpret_cast<sockaddr *>(&a), sizeof a);
    ::umask(old);
    if (bound < 0 || ::listen(m.listen_fd, 64) < 0) {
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
    set_nonblocking(m.wake[0]);
    set_nonblocking(m.wake[1]);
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
        m.reply_status(j, Status::error, "broker stopping", false);
    m.changed.notify_all();
    m.notify_io();
    if (m.io.joinable())
        m.io.join();
    if (m.exec.joinable())
        m.exec.join();
    try {
        m.backend->idle();
    } catch (const std::exception &) {
    }
    for (auto &[_, c] : m.conns) {
        // Best-effort non-blocking flush of queued error replies before close.
        m.flush_outbox(c);
        std::lock_guard<std::mutex> g(c->send);
        if (c->fd >= 0) {
            ::close(c->fd);
            c->fd = -1;
        }
    }
    m.conns.clear();
    if (m.listen_fd >= 0) {
        ::close(m.listen_fd);
        m.listen_fd = -1;
    }
    if (m.wake[0] >= 0) {
        ::close(m.wake[0]);
        m.wake[0] = -1;
    }
    if (m.wake[1] >= 0) {
        ::close(m.wake[1]);
        m.wake[1] = -1;
    }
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
    return impl_->stats;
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
    r.error.assign(f.parts[1].begin(), f.parts[1].end());
    r.outputs.reserve(f.parts.size() - 2);
    for (size_t i = 2; i < f.parts.size(); i++)
        r.outputs.push_back(std::move(f.parts[i]));
    return r;
}
} // namespace

uint32_t Client::hello(const std::string &client_name) {
    uint64_t request = next_ticket_++;
    if (client_name.empty()) {
        send_frame(fd_, HELLO, 0, request, protocol_version, nullptr, 0);
    } else {
        Buffer part = view(client_name);
        send_frame(fd_, HELLO, 0, request, protocol_version, &part, 1);
    }
    for (;;) {
        auto f = read_frame(fd_);
        if (!f)
            throw std::runtime_error("broker closed the connection");
        if (f->h.type == RESULT) {
            pending_[f->h.ticket] = decode_result(*f);
            continue;
        }
        if (f->h.ticket != request)
            throw std::runtime_error("unexpected broker reply");
        if (f->h.type == ERROR)
            throw std::runtime_error(
                "broker: " + std::string(f->parts.empty()
                                             ? ""
                                             : std::string(f->parts[0].begin(), f->parts[0].end())));
        if (f->h.type != WELCOME)
            throw std::runtime_error("malformed broker WELCOME");
        return uint32_t(f->h.value);
    }
}

ServerStatus Client::status() {
    uint64_t request = next_ticket_++;
    send_frame(fd_, STATUS, 0, request, 0, nullptr, 0);
    for (;;) {
        auto f = read_frame(fd_);
        if (!f)
            throw std::runtime_error("broker closed the connection");
        if (f->h.type == RESULT) {
            pending_[f->h.ticket] = decode_result(*f);
            continue;
        }
        if (f->h.ticket != request)
            throw std::runtime_error("unexpected broker reply");
        if (f->h.type == ERROR)
            throw std::runtime_error(
                "broker: " + std::string(f->parts.empty()
                                             ? ""
                                             : std::string(f->parts[0].begin(), f->parts[0].end())));
        if (f->h.type != STATUS_REPLY || f->parts.size() != 3)
            throw std::runtime_error("malformed broker STATUS_REPLY");
        ServerStatus st;
        size_t at = 0;
        st.protocol_version = take<uint32_t>(f->parts[0], at);
        st.mode = Mode(take<uint32_t>(f->parts[0], at));
        uint32_t flags = take<uint32_t>(f->parts[0], at);
        st.available = (flags & status_flag_available) != 0;
        st.device_held = (flags & status_flag_device_held) != 0;
        st.active_clients = take<uint32_t>(f->parts[0], at);
        st.active_streams = take<uint32_t>(f->parts[0], at);
        st.queued_jobs = take<uint32_t>(f->parts[0], at);
        st.utilization = take<double>(f->parts[0], at);
        st.utilization_limit = take<double>(f->parts[0], at);
        uint32_t ng = take<uint32_t>(f->parts[0], at);
        st.error.assign(f->parts[1].begin(), f->parts[1].end());
        size_t gat = 0;
        st.graphs.reserve(ng);
        for (uint32_t i = 0; i < ng; i++) {
            uint32_t len = take<uint32_t>(f->parts[2], gat);
            if (gat + len > f->parts[2].size())
                throw std::runtime_error("truncated broker STATUS graph list");
            st.graphs.emplace_back(reinterpret_cast<const char *>(f->parts[2].data() + gat), len);
            gat += len;
        }
        return st;
    }
}

Client::Stream Client::open(const StreamSpec &spec) {
    Bytes record;
    record.reserve(sizeof(uint32_t) * 2 + sizeof(double) * 3);
    put(record, uint32_t(spec.cls));
    put(record, uint32_t(spec.latest_only));
    put(record, spec.period_ms);
    put(record, spec.deadline_ms);
    put(record, spec.cost_hint_ms);
    uint64_t request = next_ticket_++;
    Buffer parts[2] = {view(spec.graph), view(record)};
    send_frame(fd_, OPEN, 0, request, 0, parts, 2);
    for (;;) {
        auto f = read_frame(fd_);
        if (!f)
            throw std::runtime_error("broker closed the connection");
        if (f->h.type == RESULT) {
            pending_[f->h.ticket] = decode_result(*f);
            continue;
        }
        if (f->h.ticket != request)
            throw std::runtime_error("unexpected broker reply");
        if (f->h.type == ERROR)
            throw std::runtime_error(
                "broker: " + std::string(f->parts.empty()
                                             ? ""
                                             : std::string(f->parts[0].begin(), f->parts[0].end())));
        if (f->h.type != OPENED || f->parts.size() != 1)
            throw std::runtime_error("malformed broker OPENED");
        Stream s;
        s.id = f->h.stream;
        size_t at = 0;
        auto nin = take<uint32_t>(f->parts[0], at), nout = take<uint32_t>(f->parts[0], at);
        s.input_bytes.reserve(nin);
        s.output_bytes.reserve(nout);
        for (uint32_t i = 0; i < nin; i++)
            s.input_bytes.push_back(size_t(take<uint64_t>(f->parts[0], at)));
        for (uint32_t i = 0; i < nout; i++)
            s.output_bytes.push_back(size_t(take<uint64_t>(f->parts[0], at)));
        return s;
    }
}
std::string Client::register_graph(const Bytes &image, const Bytes &constants) {
    uint64_t request = next_ticket_++;
    Buffer parts[2] = {view(image), view(constants)};
    send_frame(fd_, REGISTER, 0, request, 0, parts, 2);
    for (;;) {
        auto f = read_frame(fd_);
        if (!f)
            throw std::runtime_error("broker closed the connection");
        if (f->h.type == RESULT) {
            pending_[f->h.ticket] = decode_result(*f);
            continue;
        }
        if (f->h.ticket != request || f->parts.size() != 1)
            throw std::runtime_error("unexpected broker registration reply");
        std::string value(f->parts[0].begin(), f->parts[0].end());
        if (f->h.type == ERROR)
            throw std::runtime_error("broker: " + value);
        if (f->h.type != REGISTERED)
            throw std::runtime_error("malformed broker registration reply");
        return value;
    }
}
void Client::close(const Stream &s) { send_frame(fd_, CLOSE, s.id, 0, 0, {}); }
uint64_t Client::submit(const Stream &s, const std::vector<Buffer> &inputs) {
    uint64_t t = next_ticket_++;
    send_frame(fd_, SUBMIT, s.id, t, 0, inputs.data(), inputs.size());
    return t;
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
        if (!f)
            throw std::runtime_error("broker closed the connection");
        if (f->h.type != RESULT)
            throw std::runtime_error("unexpected broker frame while waiting");
        if (f->h.ticket == ticket)
            return decode_result(*f);
        pending_[f->h.ticket] = decode_result(*f);
    }
}
std::optional<Result> Client::wait_for(uint64_t ticket, std::chrono::milliseconds timeout) {
    auto it = pending_.find(ticket);
    if (it != pending_.end()) {
        Result r = std::move(it->second);
        pending_.erase(it);
        return r;
    }
    const auto deadline = Clock::now() + timeout;
    for (;;) {
        auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
        int wait_ms = rem.count() > 0 ? int(std::min<int64_t>(rem.count(), std::numeric_limits<int>::max())) : 0;
        pollfd p{fd_, POLLIN, 0};
        int ready = ::poll(&p, 1, wait_ms);
        if (ready < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error("broker wait_for poll failed");
        }
        if (ready == 0)
            return std::nullopt;
        auto f = read_frame(fd_);
        if (!f)
            throw std::runtime_error("broker closed the connection");
        if (f->h.type != RESULT)
            throw std::runtime_error("unexpected broker frame while waiting");
        if (f->h.ticket == ticket)
            return decode_result(*f);
        pending_[f->h.ticket] = decode_result(*f);
    }
}
std::vector<Bytes> Client::run(const Stream &s, const std::vector<Buffer> &inputs) {
    auto r = wait(submit(s, inputs));
    if (r.status != Status::ok)
        throw std::runtime_error(std::string("broker job ") + to_string(r.status) +
                                 (r.error.empty() ? "" : ": " + r.error));
    return std::move(r.outputs);
}
void Client::reset_state() {
    uint64_t request = next_ticket_++;
    send_frame(fd_, RESET, 0, request, 0, nullptr, 0);
    for (;;) {
        auto f = read_frame(fd_);
        if (!f)
            throw std::runtime_error("broker closed the connection");
        if (f->h.type == RESULT) {
            pending_[f->h.ticket] = decode_result(*f);
            continue;
        }
        if (f->h.ticket != request)
            throw std::runtime_error("unexpected broker reply");
        if (f->h.type == ERROR)
            throw std::runtime_error(
                "broker: " + std::string(f->parts.empty()
                                             ? ""
                                             : std::string(f->parts[0].begin(), f->parts[0].end())));
        if (f->h.type == RESET_DONE)
            return;
        throw std::runtime_error("unexpected broker reply to reset_state");
    }
}
} // namespace hexecutor::broker
