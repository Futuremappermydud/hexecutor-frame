// SPDX-License-Identifier: LGPL-3.0-or-later
// Portable broker tests: scheduling order, admission, and client/server over a
// real Unix socket with an injected backend (no device).
#include "hexecutor/broker.hpp"
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

using namespace hexecutor;
using namespace hexecutor::broker;
using namespace std::chrono_literals;

static void require(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(what);
}

static Job job(uint64_t client, uint32_t stream, size_t graph, Class cls, Clock::time_point deadline,
               uint64_t ticket, bool latest = true) {
    Job j;
    j.client = client;
    j.stream = stream;
    j.graph = graph;
    j.cls = cls;
    j.deadline = deadline;
    j.ticket = ticket;
    j.latest_only = latest;
    j.submitted = Clock::now();
    return j;
}

static void scheduler_tests() {
    auto now = Clock::now();
    std::vector<Job> expired;
    {
        Scheduler s; // earliest deadline first
        s.submit(job(1, 1, 0, Class::tracking, now + 30ms, 1));
        s.submit(job(1, 2, 0, Class::bulk, now + 10ms, 2));
        s.submit(job(2, 1, 0, Class::interactive, now + 20ms, 3));
        require(s.next(now, expired)->ticket == 2, "EDF first");
        require(s.next(now, expired)->ticket == 3, "EDF second");
        require(s.next(now, expired)->ticket == 1, "EDF third");
        require(!s.next(now, expired), "EDF empty");
    }
    {
        Scheduler s; // equal deadlines: class, then the graph that ran last
        auto d = now + 10ms;
        s.submit(job(1, 1, 0, Class::bulk, d, 1));
        s.submit(job(1, 2, 1, Class::tracking, d, 2));
        s.submit(job(1, 3, 2, Class::tracking, d, 3));
        s.ran(2);
        require(s.next(now, expired)->ticket == 3, "same graph preferred among equal class");
        require(s.next(now, expired)->ticket == 2, "tracking before bulk");
        require(s.next(now, expired)->ticket == 1, "bulk last");
    }
    {
        Scheduler s; // latest_only replaces the stream's queued job
        require(!s.submit(job(1, 1, 0, Class::tracking, now + 10ms, 1)), "first submit");
        auto displaced = s.submit(job(1, 1, 0, Class::tracking, now + 10ms, 2));
        require(displaced && displaced->ticket == 1, "displaced job returned");
        require(!s.submit(job(1, 2, 0, Class::tracking, now + 10ms, 3)), "other stream kept");
        require(!s.submit(job(1, 3, 0, Class::tracking, now + 10ms, 4, false)), "queue mode a");
        require(!s.submit(job(1, 3, 0, Class::tracking, now + 10ms, 5, false)), "queue mode b");
        require(s.size() == 4, "replacement count");
        auto dropped = s.drop(1, 3u);
        require(dropped.size() == 2 && s.size() == 2, "drop one stream");
        require(s.drop(1).size() == 2 && s.size() == 0, "drop client");
    }
    {
        Scheduler s; // expired jobs are reported, not run
        s.submit(job(1, 1, 0, Class::tracking, now - 1ms, 1));
        s.submit(job(1, 2, 0, Class::tracking, now + 10ms, 2));
        expired.clear();
        auto j = s.next(now, expired);
        require(j && j->ticket == 2 && expired.size() == 1 && expired[0].ticket == 1, "expiry");
    }
    {
        Admission a(0.5);
        require(a.admit(1, 10, 2), "20% admitted");
        require(a.admit(2, 10, 2.5), "45% admitted");
        require(!a.admit(3, 10, 1), "55% refused");
        require(!a.admit(5, 10, 0), "zero-cost periodic stream refused");
        require(a.admit(4, 0, 100), "sporadic not rate-admitted");
        a.release(2);
        require(a.admit(3, 10, 1), "30% after release");
    }
}

// Graph 0 "twice": f32[2] -> f32[2] doubled. Graph 1 "sum": f32[2] -> f32[1].
// Runs block while `hold` is set, so tests can build a queue.
struct Fake : broker::Backend {
    std::mutex m;
    std::condition_variable cv;
    bool hold = false;
    std::atomic<int> runs{0}, idles{0}, entered{0};
    std::vector<GraphInfo> graphs() const override {
        return {{"twice", {8}, {8}}, {"sum", {8}, {4}}};
    }
    GraphInfo register_graph(const Bytes &image, const Bytes &constants) override {
        if (image != Bytes{1, 2} || constants != Bytes{3})
            throw std::runtime_error("bad graph payload");
        return {"registered", {8}, {4}};
    }
    std::vector<Bytes> run(size_t graph, const std::vector<Buffer> &in, double &dsp_ms) override {
        entered++;
        {
            std::unique_lock<std::mutex> l(m);
            cv.wait(l, [&] { return !hold; });
        }
        float x[2];
        std::memcpy(x, in[0].data, 8);
        runs++;
        dsp_ms = 0.25;
        if (graph == 0) {
            float y[2] = {2 * x[0], 2 * x[1]};
            return {Bytes(reinterpret_cast<uint8_t *>(y), reinterpret_cast<uint8_t *>(y) + 8)};
        }
        float y = x[0] + x[1];
        return {Bytes(reinterpret_cast<uint8_t *>(&y), reinterpret_cast<uint8_t *>(&y) + 4)};
    }
    void idle() override { idles++; }
    void set_hold(bool h) {
        {
            std::lock_guard<std::mutex> l(m);
            hold = h;
        }
        cv.notify_all();
    }
};

// Bounded spin: a broken broker must fail the test, not hang it.
template <class F> static void wait_for(F done, const char *what) {
    auto until = Clock::now() + 10s;
    while (!done()) {
        if (Clock::now() > until)
            throw std::runtime_error(what);
        std::this_thread::sleep_for(100us);
    }
}

static float first(const Bytes &b) {
    float v;
    std::memcpy(&v, b.data(), 4);
    return v;
}

static void server_tests() {
    char dir[] = "/tmp/hxbrokerXXXXXX";
    require(::mkdtemp(dir) != nullptr, "temp dir");
    std::filesystem::path sock = std::string(dir) + "/b.sock";
    auto fake_owner = std::make_unique<Fake>();
    Fake &fake = *fake_owner;
    ServerOptions o;
    o.socket = sock;
    o.idle_close_ms = 50;
    o.utilization_limit = 0.5;
    Server server(std::move(fake_owner), o);
    server.start();
    {
        Client c(sock);
        require(c.register_graph({1, 2}, {3}) == "registered", "register graph");
        StreamSpec registered_spec;
        registered_spec.graph = "registered";
        auto registered = c.open(registered_spec);
        require(registered.input_bytes == std::vector<size_t>{8} &&
                    registered.output_bytes == std::vector<size_t>{4},
                "registered graph contract");
        c.close(registered);
        // Admission: limit 0.5, so 30% + 30% is refused.
        StreamSpec rate;
        rate.graph = "sum";
        rate.period_ms = 10;
        rate.cost_hint_ms = 3; // no graph has run yet, so the hint is used
        bool threw = false;
        std::vector<Client::Stream> admitted;
        try {
            for (int i = 0; i < 1000; i++)
                admitted.push_back(c.open(rate));
        } catch (const std::runtime_error &e) {
            threw = std::string(e.what()).find("admission") != std::string::npos;
        }
        require(threw && !admitted.empty(), "admission limit");
        for (auto &a : admitted)
            c.close(a);

        StreamSpec spec;
        spec.graph = "twice";
        auto s = c.open(spec);
        require(s.input_bytes == std::vector<size_t>{8} && s.output_bytes == std::vector<size_t>{8},
                "stream contract");
        float x[2] = {1.5f, -3};
        auto out = c.run(s, {{x, 8}});
        require(out.size() == 1 && first(out[0]) == 3.0f, "run result");

        spec.graph = "sum";
        auto sum = c.open(spec);
        auto t = c.submit(sum, {{x, 8}});
        auto r = c.wait(t);
        require(r.status == Status::ok && first(r.outputs[0]) == -1.5f && r.dsp_ms == 0.25,
                "second graph");

        r = c.wait(c.submit(sum, {{x, 4}}));
        require(r.status == Status::error && r.error.find("contract") != std::string::npos,
                "contract checked");

        threw = false;
        try {
            spec.graph = "missing";
            c.open(spec);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, "unknown graph refused");

        // latest_only: while the backend is held, a second submit replaces the first.
        fake.set_hold(true);
        int before = fake.entered.load();
        auto t0 = c.submit(s, {{x, 8}}); // starts running and blocks
        wait_for([&] { return fake.entered.load() != before; }, "held run never started");
        auto t1 = c.submit(s, {{x, 8}});
        auto t2 = c.submit(s, {{x, 8}});
        auto r1 = c.wait(t1);
        require(r1.status == Status::replaced, "replaced by newer submit");
        fake.set_hold(false);
        require(c.wait(t0).status == Status::ok && c.wait(t2).status == Status::ok,
                "running and newest complete");

        // Expiry: a job whose deadline passes while queued is not run.
        StreamSpec quick;
        quick.graph = "twice";
        quick.deadline_ms = 5;
        auto q = c.open(quick);
        fake.set_hold(true);
        before = fake.entered.load();
        auto blocker = c.submit(s, {{x, 8}});
        wait_for([&] { return fake.entered.load() != before; }, "blocker never started");
        auto late = c.submit(q, {{x, 8}});
        std::this_thread::sleep_for(20ms);
        fake.set_hold(false);
        require(c.wait(blocker).status == Status::ok, "blocker ran");
        require(c.wait(late).status == Status::expired, "late job expired");
    }
    // Idle release: the backend is told to let go of the device.
    wait_for([&] { return fake.idles.load() >= 1; }, "idle release");
    auto st = server.stats();
    require(st.size() == 3 && st[0].runs >= 4 && st[1].runs >= 1, "graph stats");
    server.stop();
    require(!std::filesystem::exists(sock), "socket removed");
    ::rmdir(dir);
}

struct PinnedFake : Fake {
    std::atomic<int> releases{0};
    void idle() override {}
    void release() override { releases++; }
};

static void release_test() {
    char dir[] = "/tmp/hxbrokerXXXXXX";
    require(::mkdtemp(dir) != nullptr, "temp dir");
    std::filesystem::path sock = std::string(dir) + "/r.sock";
    auto owner = std::make_unique<PinnedFake>();
    PinnedFake &fake = *owner;
    ServerOptions o;
    o.socket = sock;
    o.idle_close_ms = 60000; // the idle timeout alone would not release it
    Server server(std::move(owner), o);
    server.start();
    {
        Client c(sock);
        StreamSpec spec;
        spec.graph = "twice";
        auto s = c.open(spec);
        float x[2] = {1, 2};
        c.run(s, {{x, 8}});
        require(fake.releases.load() == 0, "no release before request");
        server.release_device();
        wait_for([&] { return fake.releases.load() >= 1; }, "release_device did not release");
        require(first(c.run(s, {{x, 8}})[0]) == 2.0f, "runs again after release");
    }
    server.stop();
    ::rmdir(dir);
}

static void single_context_benchmark_test() {
    char dir[] = "/tmp/hxbrokerXXXXXX";
    require(::mkdtemp(dir) != nullptr, "temp dir");
    std::filesystem::path sock = std::string(dir) + "/sc.sock";
    auto owner = std::make_unique<Fake>();
    Fake &fake = *owner;
    ServerOptions o;
    o.socket = sock;
    o.idle_close_ms = 60000;
    Server server(std::move(owner), o);
    server.start();
    {
        Client c(sock);
        StreamSpec spec;
        spec.graph = "twice";
        auto s = c.open(spec);
        float x[2] = {2.0f, 3.0f};
        const int rounds = 500;
        for (int i = 0; i < rounds; i++) {
            auto out = c.run(s, {{x, 8}});
            require(out.size() == 1 && first(out[0]) == 4.0f, "single context output");
        }
        require(fake.runs.load() == rounds, "all single context runs executed");
    }
    server.stop();
    ::rmdir(dir);
}

struct StatefulFake : broker::Backend {
    std::mutex m;
    float state_val = 0.0f;
    bool lost = false;
    size_t state_size = 1024;
    std::thread::id run_thread_id;
    std::thread::id reset_thread_id;
    bool reject_reset = false;

    std::vector<GraphInfo> graphs() const override {
        return {{"accum", {4}, {4}, state_size}, {"scale", {4}, {4}, state_size}};
    }
    std::vector<Bytes> run(size_t graph, const std::vector<Buffer> &in, double &dsp_ms) override {
        std::lock_guard<std::mutex> l(m);
        run_thread_id = std::this_thread::get_id();
        if (lost)
            throw std::runtime_error("persistent state was lost: session was released/failed; reset required");
        float arg = 0.0f;
        std::memcpy(&arg, in[0].data, 4);
        dsp_ms = 0.1;
        if (graph == 0) {
            state_val += arg;
            float out = state_val;
            return {Bytes(reinterpret_cast<uint8_t *>(&out), reinterpret_cast<uint8_t *>(&out) + 4)};
        } else {
            float out = arg * state_val;
            return {Bytes(reinterpret_cast<uint8_t *>(&out), reinterpret_cast<uint8_t *>(&out) + 4)};
        }
    }
    void reset_state() override {
        std::lock_guard<std::mutex> l(m);
        reset_thread_id = std::this_thread::get_id();
        if (reject_reset)
            throw std::runtime_error("no active session to reset");
        state_val = 0.0f;
        lost = false;
    }
    size_t state_bytes() const override {
        return state_size;
    }
    void set_lost(bool l) {
        std::lock_guard<std::mutex> lock(m);
        lost = l;
    }
};

static void persistent_state_broker_test() {
    char dir[] = "/tmp/hxbrokerXXXXXX";
    require(::mkdtemp(dir) != nullptr, "temp dir");
    std::filesystem::path sock = std::string(dir) + "/ps.sock";
    auto owner = std::make_unique<StatefulFake>();
    StatefulFake &fake = *owner;
    ServerOptions o;
    o.socket = sock;
    o.idle_close_ms = 60000;
    Server server(std::move(owner), o);
    server.start();
    {
        Client c(sock);
        StreamSpec accum_spec;
        accum_spec.graph = "accum";
        auto accum = c.open(accum_spec);

        StreamSpec scale_spec;
        scale_spec.graph = "scale";
        auto scale = c.open(scale_spec);

        // 1. State survives across run() of the same graph (accumulate 2.0 then 3.0 then 10.0)
        float x1 = 2.0f;
        auto r1 = c.run(accum, {{&x1, 4}});
        require(first(r1[0]) == 2.0f, "step 1 accum");

        float x2 = 3.0f;
        auto r2 = c.run(accum, {{&x2, 4}});
        require(first(r2[0]) == 5.0f, "step 2 accum (2.0 + 3.0)");

        float x3 = 10.0f;
        auto r3 = c.run(accum, {{&x3, 4}});
        require(first(r3[0]) == 15.0f, "step 3 accum (5.0 + 10.0)");

        // 2. Running graph B (scale) after graph A (accum) while keeping persistent state
        float s1 = 2.0f;
        auto out_scaled = c.run(scale, {{&s1, 4}});
        require(first(out_scaled[0]) == 30.0f, "graph B reads shared state from graph A (15.0 * 2.0)");

        float s2 = 0.5f;
        out_scaled = c.run(scale, {{&s2, 4}});
        require(first(out_scaled[0]) == 7.5f, "graph B reads shared state (15.0 * 0.5)");

        // 3. Reset state request
        c.reset_state();
        float s_after_reset = 1.0f;
        auto out_reset = c.run(scale, {{&s_after_reset, 4}});
        require(first(out_reset[0]) == 0.0f, "state reset to 0");

        float x_new = 4.0f;
        auto r_new = c.run(accum, {{&x_new, 4}});
        require(first(r_new[0]) == 4.0f, "accum after reset starts from 0");

        // 4. Error handling / state loss refusal
        fake.set_lost(true);
        bool failed_as_expected = false;
        try {
            c.run(accum, {{&x_new, 4}});
        } catch (const std::exception &e) {
            failed_as_expected = std::string(e.what()).find("persistent state was lost") != std::string::npos;
        }
        require(failed_as_expected, "refuse further work after state lost");

        // Recover by resetting state
        c.reset_state();
        require(fake.reset_thread_id == fake.run_thread_id, "reset_state executed on executor thread");
        auto r_recovered = c.run(accum, {{&x_new, 4}});
        require(first(r_recovered[0]) == 4.0f, "recovered after reset_state");

        // Reject reset when no session / backend rejects
        fake.reject_reset = true;
        bool reject_as_expected = false;
        try {
            c.reset_state();
        } catch (const std::exception &e) {
            reject_as_expected = std::string(e.what()).find("no active session to reset") != std::string::npos;
        }
        require(reject_as_expected, "reset_state forwards backend error when rejected");
        fake.reject_reset = false;
    }

    // 5. Check stats report state_bytes
    auto stats = server.stats();
    require(stats.size() == 2, "2 graph stats");
    require(stats[0].state_bytes == 1024, "graph 0 state_bytes in stats");
    require(stats[1].state_bytes == 1024, "graph 1 state_bytes in stats");

    server.stop();
    ::rmdir(dir);
}

static int raw_connect(const std::filesystem::path &sock) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    require(fd >= 0, "raw socket");
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    auto s = sock.string();
    std::memcpy(a.sun_path, s.c_str(), s.size() + 1);
    require(::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) == 0, "raw connect");
    return fd;
}

// 1. A client that sends 4 bytes and stops must never freeze other clients,
//    and must be dropped after client_io_timeout_ms.
static void slow_reader_isolation_test() {
    char dir[] = "/tmp/hxbrokerXXXXXX";
    require(::mkdtemp(dir) != nullptr, "temp dir");
    std::filesystem::path sock = std::string(dir) + "/slowread.sock";
    ServerOptions o;
    o.socket = sock;
    o.client_io_timeout_ms = 150;
    Server server(std::make_unique<Fake>(), o);
    server.start();

    int bad_fd = raw_connect(sock);
    const uint32_t partial_magic = 0x31425848;
    require(::send(bad_fd, &partial_magic, 4, 0) == 4, "send 4 partial bytes");

    {
        Client good(sock);
        require(good.hello("good-client") == protocol_version, "hello while bad client stalled");
        StreamSpec spec;
        spec.graph = "twice";
        auto s = good.open(spec);
        float x[2] = {3.0f, 4.0f};
        auto out = good.run(s, {{x, 8}});
        require(out.size() == 1 && first(out[0]) == 6.0f, "good client ran without blocking");

        // Stalled client should be dropped promptly after client_io_timeout_ms.
        wait_for([&] { return good.status().active_clients == 1; },
                 "stalled partial-frame client was not dropped");
    }

    ::close(bad_fd);
    server.stop();
    ::rmdir(dir);
}

// 2. A client that never reads large results must never freeze other clients
//    or stall Server::release_device().
struct BigOutputFake : broker::Backend {
    static constexpr size_t big_bytes = 2u << 20; // 2 MiB reply
    std::atomic<int> releases{0};
    std::vector<GraphInfo> graphs() const override {
        return {{"big", {4}, {big_bytes}}, {"small", {4}, {4}}};
    }
    std::vector<Bytes> run(size_t graph, const std::vector<Buffer> &in, double &dsp_ms) override {
        dsp_ms = 0.2;
        if (graph == 0)
            return {Bytes(big_bytes, 0x5a)};
        Bytes out(4);
        std::memcpy(out.data(), in[0].data, 4);
        return {std::move(out)};
    }
    void idle() override {}
    void release() override { releases++; }
};

static void unread_reply_isolation_test() {
    char dir[] = "/tmp/hxbrokerXXXXXX";
    require(::mkdtemp(dir) != nullptr, "temp dir");
    std::filesystem::path sock = std::string(dir) + "/unread.sock";
    auto owner = std::make_unique<BigOutputFake>();
    BigOutputFake &fake = *owner;
    ServerOptions o;
    o.socket = sock;
    o.idle_close_ms = 60000;
    o.client_io_timeout_ms = 200;
    o.max_client_outbox_bytes = 4u << 20;
    Server server(std::move(owner), o);
    server.start();

    {
        Client hog(sock);
        StreamSpec big_spec;
        big_spec.graph = "big";
        big_spec.latest_only = false;
        auto big_stream = hog.open(big_spec);
        uint32_t v = 1;
        // Submit several 2 MiB jobs without ever reading replies (exceeds socket buf + outbox cap).
        for (int i = 0; i < 6; i++)
            hog.submit(big_stream, {{&v, 4}});

        // Another client must still be served immediately and release_device() must not block.
        Client good(sock);
        StreamSpec small_spec;
        small_spec.graph = "small";
        auto small_stream = good.open(small_spec);
        float f = 42.0f;
        auto out = good.run(small_stream, {{&f, 4}});
        require(out.size() == 1 && first(out[0]) == 42.0f, "good client unaffected by unreading hog");

        server.release_device();
        wait_for([&] { return fake.releases.load() >= 1; },
                 "release_device stalled behind unreading client");

        // Hog client must be dropped (outbox cap or write timeout).
        wait_for([&] { return good.status().active_clients == 1; },
                 "unreading hog client was not dropped");
    }

    server.stop();
    ::rmdir(dir);
}

// 3. Cold-start session open time must not poison admission cost estimates.
struct ColdStartFake : broker::Backend {
    bool open = false;
    std::vector<GraphInfo> graphs() const override { return {{"hand", {4}, {4}}}; }
    std::vector<Bytes> run(size_t g, const std::vector<Buffer> &in, double &dsp_ms) override {
        double ignored = 0;
        return run_timed(g, in, dsp_ms, ignored);
    }
    std::vector<Bytes> run_timed(size_t, const std::vector<Buffer> &in, double &dsp_ms,
                                 double &setup_ms) override {
        setup_ms = 0;
        if (!open) {
            auto t0 = Clock::now();
            std::this_thread::sleep_for(60ms); // simulated session open
            setup_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            open = true;
        }
        std::this_thread::sleep_for(2ms); // actual job cost
        dsp_ms = 1.5;
        Bytes out(4);
        std::memcpy(out.data(), in[0].data, 4);
        return {std::move(out)};
    }
    void idle() override { open = false; }
};

static void cold_start_admission_test() {
    char dir[] = "/tmp/hxbrokerXXXXXX";
    require(::mkdtemp(dir) != nullptr, "temp dir");
    std::filesystem::path sock = std::string(dir) + "/cold.sock";
    ServerOptions o;
    o.socket = sock;
    o.idle_close_ms = 40;
    o.utilization_limit = 0.7;
    Server server(std::make_unique<ColdStartFake>(), o);
    server.start();

    {
        Client c(sock);
        StreamSpec sporadic;
        sporadic.graph = "hand";
        auto s0 = c.open(sporadic);
        float x = 1.0f;
        c.run(s0, {{&x, 4}}); // triggers 60 ms cold start + 2 ms run

        // 30 Hz stream (period 33.3 ms) must be admitted immediately (cost ~2 ms, not 62 ms).
        StreamSpec hz30;
        hz30.graph = "hand";
        hz30.period_ms = 33.3;
        auto s1 = c.open(hz30);
        c.close(s1);

        // Wait for idle close, trigger another cold start, and verify 30 Hz is still admitted.
        std::this_thread::sleep_for(80ms);
        c.run(s0, {{&x, 4}});
        auto s2 = c.open(hz30);
        c.close(s2);
        c.close(s0);
    }

    auto st = server.stats();
    require(st.size() == 1 && st[0].runs == 2 && st[0].mean_run_ms < 20.0,
            "mean_run_ms excluded cold-start setup");

    server.stop();
    ::rmdir(dir);
}

// 4. Unhinted periodic streams must be refused before measurement, and queue depth must be capped.
static void admission_hint_and_queue_cap_test() {
    char dir[] = "/tmp/hxbrokerXXXXXX";
    require(::mkdtemp(dir) != nullptr, "temp dir");
    std::filesystem::path sock = std::string(dir) + "/caps.sock";
    auto owner = std::make_unique<Fake>();
    Fake &fake = *owner;
    ServerOptions o;
    o.socket = sock;
    o.max_stream_queue = 3;
    o.max_client_queue = 5;
    o.max_queue_depth = 6;
    Server server(std::move(owner), o);
    server.start();

    {
        Client c(sock);
        // Periodic stream with no cost_hint_ms on unmeasured graph must be refused.
        StreamSpec no_hint;
        no_hint.graph = "twice";
        no_hint.period_ms = 11.1; // 90 Hz
        no_hint.cost_hint_ms = 0;
        bool refused = false;
        try {
            c.open(no_hint);
        } catch (const std::runtime_error &e) {
            refused = std::string(e.what()).find("cost_hint_ms") != std::string::npos;
        }
        require(refused, "periodic stream with zero cost_hint_ms must be refused");

        // Queue cap enforcement for non-latest_only stream.
        StreamSpec qspec;
        qspec.graph = "twice";
        qspec.latest_only = false;
        qspec.deadline_ms = 5000;
        auto qs = c.open(qspec);

        StreamSpec lspec;
        lspec.graph = "twice";
        lspec.latest_only = true;
        lspec.deadline_ms = 5000;
        auto ls = c.open(lspec);

        float x[2] = {1.0f, 2.0f};
        fake.set_hold(true);
        int before = fake.entered.load();
        auto running = c.submit(qs, {{x, 8}}); // enters executor and blocks
        wait_for([&] { return fake.entered.load() != before; }, "running job never started");

        // Fill max_stream_queue (3)
        std::vector<uint64_t> accepted;
        for (int i = 0; i < 3; i++)
            accepted.push_back(c.submit(qs, {{x, 8}}));
        // 4th queued job on same stream must immediately fail with Status::busy
        auto overflow_ticket = c.submit(qs, {{x, 8}});
        auto overflow_res = c.wait(overflow_ticket);
        require(overflow_res.status == Status::busy, "stream queue overflow returns Status::busy");

        // latest_only replacement still works when a queued job already exists on ls
        auto l1 = c.submit(ls, {{x, 8}});
        auto l2 = c.submit(ls, {{x, 8}});
        require(c.wait(l1).status == Status::replaced, "latest_only replaces cleanly");

        fake.set_hold(false);
        require(c.wait(running).status == Status::ok, "running job completed");
        for (auto t : accepted)
            require(c.wait(t).status == Status::ok, "queued job completed");
        require(c.wait(l2).status == Status::ok, "latest_only job completed");
    }

    server.stop();
    ::rmdir(dir);
}

// 5. Dynamic graph deduplication & slot reclamation on disconnect (no 8-slot leak).
struct SlottedFake : broker::Backend {
    struct Slot {
        bool occupied = false;
        std::string name;
        Bytes key;
    };
    std::vector<Slot> slots;
    std::atomic<int> registers{0}, unregisters{0};

    std::vector<GraphInfo> graphs() const override {
        std::vector<GraphInfo> out;
        for (const auto &s : slots) {
            if (!s.occupied)
                out.emplace_back();
            else
                out.push_back({s.name, {4}, {4}});
        }
        return out;
    }
    GraphInfo register_graph(const Bytes &image, const Bytes &constants) override {
        Bytes key = image;
        key.push_back(0xff);
        key.insert(key.end(), constants.begin(), constants.end());
        for (const auto &s : slots)
            if (s.occupied && s.key == key)
                return {s.name, {4}, {4}};
        size_t idx = slots.size();
        for (size_t i = 0; i < slots.size(); i++) {
            if (!slots[i].occupied) {
                idx = i;
                break;
            }
        }
        if (idx >= 8)
            throw std::runtime_error("at most eight graphs share one tensor session");
        if (idx == slots.size())
            slots.emplace_back();
        slots[idx] = {true, "app-" + std::to_string(idx), std::move(key)};
        registers++;
        return {slots[idx].name, {4}, {4}};
    }
    bool unregister_graph(const std::string &name) override {
        for (auto &s : slots) {
            if (s.occupied && s.name == name) {
                s = Slot{};
                unregisters++;
                return true;
            }
        }
        return false;
    }
    std::vector<Bytes> run(size_t graph, const std::vector<Buffer> &in, double &dsp_ms) override {
        require(graph < slots.size() && slots[graph].occupied, "slot active");
        dsp_ms = 0.1;
        Bytes out(4);
        std::memcpy(out.data(), in[0].data, 4);
        return {std::move(out)};
    }
};

static void dynamic_graph_dedup_and_reclaim_test() {
    char dir[] = "/tmp/hxbrokerXXXXXX";
    require(::mkdtemp(dir) != nullptr, "temp dir");
    std::filesystem::path sock = std::string(dir) + "/slots.sock";
    auto owner = std::make_unique<SlottedFake>();
    SlottedFake &fake = *owner;
    ServerOptions o;
    o.socket = sock;
    Server server(std::move(owner), o);
    server.start();

    // Concurrent clients registering identical graph share one slot; disconnecting one keeps it.
    {
        Client c1(sock), c2(sock);
        std::string n1 = c1.register_graph({1, 2, 3}, {4});
        std::string n2 = c2.register_graph({1, 2, 3}, {4});
        require(n1 == n2 && fake.registers.load() == 1, "identical graph deduplicated");
        StreamSpec sp;
        sp.graph = n2;
        auto s2 = c2.open(sp);
        float x = 7.0f;
        require(first(c2.run(s2, {{&x, 4}})[0]) == 7.0f, "shared dynamic graph runs");
    }
    wait_for([&] { return fake.unregisters.load() == 1; },
             "dynamic graph slot reclaimed after all owners disconnected");

    // 16 sequential distinct app starts must never hit the 8-slot limit.
    for (uint8_t i = 0; i < 16; i++) {
        Client c(sock);
        std::string name = c.register_graph({i, uint8_t(i + 1)}, {i});
        StreamSpec sp;
        sp.graph = name;
        auto s = c.open(sp);
        float x = float(i);
        require(first(c.run(s, {{&x, 4}})[0]) == x, "reclaimed slot runs");
    }
    wait_for([&] { return fake.unregisters.load() == 17; },
             "all sequential dynamic graph slots reclaimed");

    server.stop();
    ::rmdir(dir);
}

// 6. Multi-client reset_state guard, protocol HELLO/STATUS/wait_for, BusyError, and unavailable state.
struct ProtocolFake : StatefulFake {
    std::atomic<bool> fail_busy{false};
    std::atomic<bool> is_avail{true};
    std::atomic<bool> hold{false};
    std::condition_variable hold_cv;
    std::atomic<int> entered{0};

    Mode mode() const override { return Mode::guest; }
    bool available(std::string &reason) const override {
        if (!is_avail.load()) {
            reason = "device faulted";
            return false;
        }
        reason.clear();
        return true;
    }
    std::vector<Bytes> run(size_t graph, const std::vector<Buffer> &in, double &dsp_ms) override {
        entered++;
        {
            std::unique_lock<std::mutex> l(m);
            hold_cv.wait(l, [&] { return !hold.load(); });
        }
        if (fail_busy.load())
            throw BusyError("NPU held by Valve firmware");
        return StatefulFake::run(graph, in, dsp_ms);
    }
    void set_hold(bool h) {
        {
            std::lock_guard<std::mutex> l(m);
            hold = h;
        }
        hold_cv.notify_all();
    }
};

static void protocol_and_multiclient_tests() {
    char dir[] = "/tmp/hxbrokerXXXXXX";
    require(::mkdtemp(dir) != nullptr, "temp dir");
    std::filesystem::path sock = std::string(dir) + "/proto.sock";
    auto owner = std::make_unique<ProtocolFake>();
    ProtocolFake &fake = *owner;
    ServerOptions o;
    o.socket = sock;
    Server server(std::move(owner), o);
    server.start();

    // Unsupported protocol version in HELLO yields an explicit ERROR frame.
    {
        int fd = raw_connect(sock);
        struct {
            uint32_t magic, type, stream, count;
            uint64_t ticket, value;
        } hdr{0x31425848u, 11u /*HELLO*/, 0u, 0u, 1u, 99u /*bad version*/};
        require(::send(fd, &hdr, sizeof hdr, 0) == sizeof hdr, "send bad HELLO");
        decltype(hdr) rep{};
        require(::recv(fd, &rep, sizeof rep, MSG_WAITALL) == sizeof rep, "recv bad HELLO reply");
        require(rep.magic == 0x31425848u && rep.type == 3u /*ERROR*/,
                "version mismatch returns ERROR frame");
        ::close(fd);
    }

    {
        Client c1(sock), c2(sock);
        require(c1.hello("umeframe") == protocol_version, "hello returns version 1");
        auto st = c1.status();
        require(st.available && st.mode == Mode::guest && st.active_clients == 2 &&
                    st.graphs.size() == 2,
                "status reports mode, clients, graphs");

        StreamSpec sp;
        sp.graph = "accum";
        auto s1 = c1.open(sp);
        auto s2 = c2.open(sp);

        // Multi-client reset_state must be refused while c2 holds an active stream.
        bool blocked = false;
        try {
            c1.reset_state();
        } catch (const std::runtime_error &e) {
            blocked = std::string(e.what()).find("another client") != std::string::npos;
        }
        require(blocked, "reset_state refused when another client has an active stream");

        c2.close(s2);
        // Synchronize on c2 so the server processes CLOSE before c1 sends RESET.
        require(c2.status().active_streams == 1, "c2 stream closed");
        c1.reset_state(); // succeeds once c2 closes its stream

        // Backend BusyError -> Status::busy
        fake.fail_busy = true;
        float x = 2.0f;
        auto busy_res = c1.wait(c1.submit(s1, {{&x, 4}}));
        require(busy_res.status == Status::busy &&
                    busy_res.error.find("Valve firmware") != std::string::npos,
                "BusyError surfaces as Status::busy");
        fake.fail_busy = false;

        // wait_for times out cleanly while job is held, and STATUS stays responsive mid-job.
        fake.set_hold(true);
        int before = fake.entered.load();
        auto t = c1.submit(s1, {{&x, 4}});
        wait_for([&] { return fake.entered.load() != before; }, "held job never started");
        require(!c1.wait_for(t, 25ms).has_value(), "wait_for returns nullopt on timeout");
        auto mid_st = c2.status();
        require(mid_st.available && mid_st.active_streams == 1,
                "status answers immediately while executor is busy");
        fake.set_hold(false);
        auto done_res = c1.wait_for(t, 1000ms);
        require(done_res && done_res->status == Status::ok && first(done_res->outputs[0]) == 2.0f,
                "wait_for receives result once unblocked");

        // Unavailable backend reports clearly in STATUS and refuses OPEN/SUBMIT.
        fake.is_avail = false;
        auto down_st = c2.status();
        require(!down_st.available && down_st.error == "device faulted",
                "status reflects unavailable backend");
        auto down_res = c1.wait(c1.submit(s1, {{&x, 4}}));
        require(down_res.status == Status::error &&
                    down_res.error.find("unavailable") != std::string::npos,
                "submit reports unavailable backend");
    }

    server.stop();
    ::rmdir(dir);
}

int main() {
    try {
        scheduler_tests();
        server_tests();
        release_test();
        single_context_benchmark_test();
        persistent_state_broker_test();
        slow_reader_isolation_test();
        unread_reply_isolation_test();
        cold_start_admission_test();
        admission_hint_and_queue_cap_test();
        dynamic_graph_dedup_and_reclaim_test();
        protocol_and_multiclient_tests();
    } catch (const std::exception &e) {
        std::cerr << "test_broker: " << e.what() << '\n';
        return 1;
    }
    std::cout << "test_broker: ok\n";
    return 0;
}
