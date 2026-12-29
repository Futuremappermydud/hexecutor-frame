// SPDX-License-Identifier: LGPL-3.0-or-later
// Guest sessions against a stand-in for Valve's dsp_service and firmware: one bad job may cost its
// own app a result, but must never stop the DSP for the others. Linux only, because the real service
// is an abstract socket that hands out a shared buffer; skipped where that socket is taken, as on a
// headset.
#include "detail.hpp"
#include "session_backend.hpp"
#include "small_models.hpp"
#include <atomic>
#include <csignal>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

using namespace hexecutor;
using namespace hexecutor::detail;
using broker::ErrorCode;
using test::model;
using Clock = std::chrono::steady_clock;

// The service's buffer is mapped at device offset 2 GiB; the stand-in's starts at zero.
// Interpose only the transport's calls so sanitizers still see the real mappings.
extern "C" void *__real_mmap(void *, size_t, int, int, int, off_t);
extern "C" void *__wrap_mmap(void *at, size_t size, int prot, int flags, int fd, off_t offset) {
    return __real_mmap(at, size, prot, flags, fd, offset == 0x80000000 ? 0 : offset);
}

namespace {
void sleep_ms(double ms) {
    std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms));
}

// What the DSP does with the next jobs.
struct Behaviour {
    double run_ms = 1;       // how long a job takes
    double stop_ms = 0;      // how long it goes on after being told to stop
    uint32_t error = HX_OK;  // what its engine reports
    double idle_ms = 0;      // how long the firmware needs to go idle after a job
    bool hang_up = false;    // dsp_service drops its clients when it gets the job
    bool wakes = true;       // whether it passes the job on to the DSP
};
constexpr double never = 1e9;
class FakeDsp {
  public:
    std::atomic<int> sent{0}, jobs{0}, told_to_stop{0};

    bool start() {
        buffer_ = int(::syscall(SYS_memfd_create, "dma", 1u /* close on exec */));
        check(buffer_ >= 0 && ::ftruncate(buffer_, dma_bytes) == 0);
        memory_ = static_cast<uint8_t *>(
            ::mmap(nullptr, dma_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, buffer_, 0));
        put<uint64_t>(memory_, 0xa90000, 0x1614df651d03f542);
        put<uint64_t>(memory_, 0xa90008, 9);
        store(ctrl, 1);
        store(ctrl + 8, 1);
        listen_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        sockaddr_un at{};
        at.sun_family = AF_UNIX;
        std::memcpy(at.sun_path + 1, "dsp_service", 11);
        if (::bind(listen_, reinterpret_cast<sockaddr *>(&at),
                   offsetof(sockaddr_un, sun_path) + 12) != 0)
            return false;
        check(::listen(listen_, 8) == 0);
        std::thread([this] {
            for (int fd; (fd = ::accept4(listen_, nullptr, nullptr, SOCK_CLOEXEC)) >= 0;)
                std::thread([this, fd] { serve(fd); }).detach();
        }).detach();
        return true;
    }
    void next(Behaviour b) {
        std::lock_guard<std::mutex> lock(mutex_);
        behaviour_ = b;
    }
    // One of Valve's own jobs: the lock is held, and the firmware busy, for a while.
    std::thread valve_job(double ms) {
        uint32_t free = 0;
        while (!__atomic_compare_exchange_n(word(ctrl + 4), &free, 1u, false, __ATOMIC_SEQ_CST,
                                            __ATOMIC_SEQ_CST))
            free = 0;
        store(ctrl + 8, 8);
        store(ctrl, 2);
        return std::thread([this, ms] {
            sleep_ms(ms);
            if (load(ctrl) != 2 || load(ctrl + 4) != 1 || load(ctrl + 8) != 8)
                let_go_early_ = true;
            store(ctrl, 1);
            store(ctrl + 8, 1);
            store(ctrl + 4, 0);
        });
    }
    // The DSP is as it was at the start, and was never let go of while a job's workers still ran.
    bool untouched() {
        // The transport observes completion through a second mapping of the same memfd.
        // Synchronize inspection of this mapping with every simulated worker's final writes.
        std::lock_guard<std::mutex> guard(results_);
        const auto zero = [&](size_t at, size_t n) {
            return std::all_of(memory_ + at, memory_ + at + n, [](uint8_t v) { return !v; });
        };
        return !let_go_early_ && load(ctrl) == 1 && load(ctrl + 4) == 0 && load(ctrl + 8) == 1 &&
               load(work + 24) == 0 && zero(code_offset, code_bytes) &&
               zero(payload_offset, payload_bytes) && zero(guest_arena_offset, guest_arena_bytes);
    }
    uint32_t load(size_t at) const { return __atomic_load_n(word(at), __ATOMIC_SEQ_CST); }
    void store(size_t at, uint32_t v) { __atomic_store_n(word(at), v, __ATOMIC_SEQ_CST); }

  private:
    uint32_t *word(size_t at) const { return reinterpret_cast<uint32_t *>(memory_ + at); }
    void serve(int fd) {
        uint32_t request = 0;
        if (::recv(fd, &request, 4, MSG_WAITALL) != 4) {
            ::close(fd);
            return;
        }
        int fds[2] = {::open("/dev/null", O_RDWR), buffer_};
        alignas(cmsghdr) char control[CMSG_SPACE(sizeof fds)]{};
        char text[] = "ADSP";
        iovec iov{text, 4};
        msghdr msg{};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control;
        msg.msg_controllen = sizeof control;
        auto *c = CMSG_FIRSTHDR(&msg);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(sizeof fds);
        std::memcpy(CMSG_DATA(c), fds, sizeof fds);
        ::sendmsg(fd, &msg, MSG_NOSIGNAL);
        ::close(fds[0]);
        while (::recv(fd, text, 4, MSG_WAITALL) == 4)
            if (load(work + 24) == code_base)
                job(fd);
        ::close(fd);
    }
    void job(int fd) {
        Behaviour b;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            b = behaviour_;
        }
        sent++;
        if (b.hang_up)
            ::shutdown(fd, SHUT_RDWR);
        if (!b.wakes)
            return;
        const size_t service = guest_arena_offset, pool = service + 0x6000;
        const uint32_t sequence = load(service + 8), graph = load(service + 16);
        const auto began = Clock::now();
        const auto elapsed = [&] {
            return std::chrono::duration<double, std::milli>(Clock::now() - began).count();
        };
        // The firmware is done long before the workers are. It then waits for the lock to be free,
        // but only for 50 ms.
        store(ctrl, 2);
        std::thread firmware([&] {
            sleep_ms(0.2);
            store(ctrl, 3);
            while (load(ctrl + 4) && elapsed() < 50)
                sleep_ms(0.02);
            sleep_ms(b.idle_ms);
            store(ctrl, 1);
            store(ctrl + 8, 1);
        });
        for (size_t t = 0; t < 3; t++)
            store(service + 3616 + t * 4, sequence); // the workers sign in
        uint32_t error = b.error;
        for (double end = b.run_ms; elapsed() < end; sleep_ms(0.1)) {
            if (load(ctrl + 4) != 1 || load(work + 24) != code_base)
                let_go_early_ = true;
            if (load(service + 3840) && error != HX_CANCELLED) {
                told_to_stop++;
                error = HX_CANCELLED;
                end = std::min(end, elapsed() + b.stop_ms);
            }
        }
        std::lock_guard<std::mutex> guard(results_);
        HxSessionConfig config;
        std::memcpy(&config, memory_ + service + 4096, sizeof config);
        const auto &g = config.graph[graph];
        // The models are ReLU over 32 floats, and the tests' inputs are positive.
        std::memcpy(memory_ + pool + g.arena + 128, memory_ + pool + g.arena, 128);
        store(service + 2048, HXFG_RESULT_MAGIC);
        store(service + 2052, error);
        store(service + 2056, error ? 0 : HXFG_NONE);
        store(service + 2060, load(pool + g.image + offsetof(HxHeader, ops)));
        jobs++;
        for (size_t t = 0; t < 3; t++) {
            store(service + 128 + t * 16 + 4, 0);
            store(service + 128 + t * 16 + 12, exited);
            store(service + 128 + t * 16, sequence);
        }
        firmware.join();
    }

    int buffer_ = -1, listen_ = -1;
    uint8_t *memory_ = nullptr;
    std::atomic<bool> let_go_early_{false};
    std::mutex mutex_, results_;
    Behaviour behaviour_;
};

// The least a file needs for the session to accept it: one segment holding the feature names.
std::filesystem::path elf(const std::filesystem::path &path, uint32_t base, const std::string &text) {
    Bytes b(52 + 32 + text.size());
    std::memcpy(b.data(), "\177ELF\1\1\1", 7);
    put<uint16_t>(b.data(), 18, 164);
    put<uint32_t>(b.data(), 24, base);
    put<uint32_t>(b.data(), 28, 52);
    put<uint16_t>(b.data(), 42, 32);
    put<uint16_t>(b.data(), 44, 1);
    const uint32_t segment[6] = {1, 84, base, base, uint32_t(text.size()), uint32_t(text.size())};
    std::memcpy(b.data() + 52, segment, sizeof segment);
    std::memcpy(b.data() + 84, text.data(), text.size());
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char *>(b.data()), std::streamsize(b.size()));
    return path;
}

// Two apps, each with its own model, on one daemon.
struct App {
    SessionBackend &backend;
    size_t slot;
    // Throws unless the job ran and its output is right.
    void run(float x = 3.f) {
        std::vector<float> in(32, x);
        double dsp_ms = 0;
        const auto out = backend.run(slot, {{in.data(), 128}}, dsp_ms);
        check(out.size() == 1 && out[0].size() == 128 && !std::memcmp(out[0].data(), in.data(), 128));
    }
    ErrorCode fails(const std::string &text) {
        try {
            run();
        } catch (const broker::Error &e) {
            if (std::string(e.what()).find(text) == std::string::npos)
                throw std::runtime_error("message lacks '" + text + "': " + e.what());
            return e.code;
        }
        throw std::runtime_error("expected an error");
    }
};
struct Daemon {
    FakeDsp &dsp;
    SessionBackend backend;
    App good, bad;
    Daemon(FakeDsp &d, const Artifacts &a)
        : dsp(d), backend({}, a, open_device_session, broker::Mode::guest), good{backend, add(1)},
          bad{backend, add(2)} {
        dsp.next({});
        good.run(1.f);
        bad.run(2.f);
    }
    size_t add(uint8_t seed) {
        const auto m = model(seed);
        return backend.register_graph(m.image, m.constants, {broker::Use::others}).slot;
    }
    bool available() const {
        std::string reason;
        return backend.available(reason);
    }
    // Other apps carry on, and the DSP is left as it was found.
    void carries_on() {
        dsp.next({});
        good.run();
        check(available());
        backend.release();
        check(available() && dsp.untouched());
    }
};

// A job past its limit is stopped, and only its own app gets an error.
void slow_job(Daemon &d) {
    d.dsp.next({2000});
    const auto start = Clock::now();
    check(d.bad.fails("20 ms limit") == ErrorCode::device);
    check(d.dsp.told_to_stop == 1 && Clock::now() - start < std::chrono::seconds(1));
    d.dsp.next({});
    d.good.run();
    d.bad.run();
    // One that still runs when the firmware already reports itself idle.
    d.dsp.next({2000, 60});
    check(d.bad.fails("20 ms limit") == ErrorCode::device);
    d.dsp.next({});
    d.good.run();
    d.bad.run();
    // Three in a row, and the model has to be loaded again.
    d.dsp.next({2000});
    for (int i = 0; i < 3; i++)
        check(d.bad.fails("20 ms limit") == ErrorCode::device);
    d.dsp.next({});
    check(d.bad.fails("3 times in a row") == ErrorCode::device);
}
// The engine reports a problem, and the firmware takes its time to go idle.
void failed_job(Daemon &d) {
    Behaviour b;
    b.error = HX_OPERATOR;
    b.idle_ms = 100;
    d.dsp.next(b);
    check(d.bad.fails("error " + std::to_string(HX_OPERATOR) + " at op 0") == ErrorCode::device);
}
// dsp_service goes away while a job runs: the job still has to finish before anything else.
void service_restart(Daemon &d) {
    Behaviour b;
    b.run_ms = 10;
    b.hang_up = true;
    d.dsp.next(b);
    const int before = d.dsp.jobs;
    check(d.bad.fails("disconnected") == ErrorCode::device && d.dsp.jobs == before + 1);
}
// dsp_service goes away before it has woken the DSP. The job never ran, so nothing is lost.
void service_gone(Daemon &d) {
    Behaviour b;
    b.hang_up = true;
    b.wakes = false;
    d.dsp.next(b);
    check(d.bad.fails("never started") == ErrorCode::device);
}
// A job that would have to wait too long for one of Valve's is refused, not broken.
void valve_busy(Daemon &d) {
    auto valve = d.dsp.valve_job(30);
    bool busy = false;
    try {
        d.good.run();
    } catch (const BusyError &) {
        busy = true;
    }
    valve.join();
    check(busy && d.backend.holds_device());
}
// One of Valve's jobs runs just when the daemon lets go of the DSP.
void valve_at_close(Daemon &d) {
    auto valve = d.dsp.valve_job(30);
    d.backend.release();
    valve.join();
    check(d.available() && d.dsp.untouched());
}
// Only a job that cannot be stopped takes the DSP down with it, and only until it does end and the
// daemon is started again.
void stuck_job(Daemon &d) {
    Behaviour b;
    b.run_ms = 400;
    b.stop_ms = never;
    d.dsp.next(b);
    check(d.bad.fails("did not stop") == ErrorCode::device_lost && !d.available());
    check(d.good.fails("reboot") == ErrorCode::device_lost);
    sleep_ms(500);
}
// A daemon in a process of its own, killed when this goes out of scope. It has one app, which runs a
// job when told to.
class Victim {
  public:
    explicit Victim(const std::filesystem::path &dir) {
        int ends[2];
        check(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, ends) == 0);
        pid_ = ::fork();
        if (pid_ == 0) {
            ::dup2(ends[1], 0);
            ::execl("/proc/self/exe", "test_guest_session", "victim", dir.c_str(), nullptr);
            ::_exit(127);
        }
        ::close(ends[1]);
        talk_ = ends[0];
        char ready = 0;
        check(pid_ > 0 && ::read(talk_, &ready, 1) == 1);
    }
    ~Victim() {
        ::kill(pid_, SIGKILL);
        ::waitpid(pid_, nullptr, 0);
        ::close(talk_);
    }
    void send_job() { check(::write(talk_, "j", 1) == 1); }
    static int run(Artifacts a) {
        a.guest_job_timeout_ms = 10000; // whoever comes after it has to stop its job
        SessionBackend backend({}, a, open_device_session, broker::Mode::guest);
        const auto m = model(1);
        App app{backend, backend.register_graph(m.image, m.constants, {broker::Use::others}).slot};
        app.run();
        for (char c = 'r'; ::write(0, &c, 1) == 1 && ::read(0, &c, 1) == 1;)
            app.run();
        return 0;
    }

  private:
    pid_t pid_ = -1;
    int talk_ = -1;
};

Artifacts artifacts(const std::filesystem::path &d) {
    Artifacts a;
    a.guest_mode = true;
    a.guest_job_timeout_ms = 20;
    a.guest_stop_timeout_ms = 100;
    a.loader = a.firmware = d / "loader.elf";
    a.bootstrap = d / "bootstrap.elf";
    a.engine = d / "engine.elf";
    a.firmware_sha256 = sha256(read_file(a.firmware));
    return a;
}

std::vector<std::pair<const char *, std::function<void()>>>
all_cases(FakeDsp &dsp, const Artifacts &a, const std::filesystem::path &dir) {
    const auto daemon = [&](void (*run)(Daemon &)) {
        return [&, run] {
            Daemon d(dsp, a);
            run(d);
            d.carries_on();
        };
    };
    // The daemon is killed while idle, or with a job on the DSP...
    const auto kill_idle = [&] {
        dsp.next({});
        Victim v(dir);
    };
    const auto kill_during = [&](const Behaviour &b) {
        dsp.next({});
        Victim v(dir);
        dsp.next(b);
        const int before = dsp.sent;
        v.send_job();
        for (int i = 0; dsp.sent == before; i++, sleep_ms(0.1))
            check(i < 50000);
    };
    // ...and the next one frees the DSP, cleans up and carries on, or says why it cannot.
    const auto next_works = [&] { Daemon(dsp, a).carries_on(); };
    const auto next_refuses = [&](const std::string &why) {
        try {
            Daemon d(dsp, a);
        } catch (const std::exception &e) {
            if (std::string(e.what()).find(why) == std::string::npos)
                throw;
            return;
        }
        throw std::runtime_error("the next daemon should have refused");
    };
    Behaviour unseen;
    unseen.wakes = false;
    return {
        {"slow_job", daemon(slow_job)},
        {"failed_job", daemon(failed_job)},
        {"service_restart", daemon(service_restart)},
        {"service_gone", daemon(service_gone)},
        {"valve_busy", daemon(valve_busy)},
        {"valve_at_close", daemon(valve_at_close)},
        {"stuck_job",
         [=, &dsp, &a] {
             {
                 Daemon d(dsp, a);
                 stuck_job(d);
             }
             next_works();
         }},
        {"killed_idle", [=] { kill_idle(), next_works(); }},
        {"killed_in_job", [=] { kill_during({300}), next_works(); }},
        {"recover_before_first_client",
         [=, &dsp, &a] {
             kill_during({2000});
             check(dsp.load(guest_lock_offset) == guest_lock_cookie);
             GuestTransport::recover(a);
             check(dsp.untouched());
             GuestTransport::recover(a);
             check(dsp.untouched());
             next_works();
         }},
        // The firmware reports itself idle long before this one has stopped.
        {"killed_in_slow_operator", [=] { kill_during({300, 120}), next_works(); }},
        {"killed_in_stuck_job",
         [=] {
             kill_during({500, never});
             next_refuses("still running");
             sleep_ms(500);
             next_works();
         }},
        {"killed_then_job_ends", [=] { kill_during({1}), sleep_ms(80), next_works(); }},
        {"killed_before_dsp_woke", [=] { kill_during(unseen), next_works(); }},
        {"killed_before_sending",
         [=, &dsp] {
             kill_idle();
             dsp.store(ctrl + 4, 1);
             dsp.store(work + 24, code_base);
             next_works();
         }},
        {"killed_with_lock",
         [=, &dsp] {
             kill_idle();
             dsp.store(ctrl + 4, 1);
             dsp.store(guest_lock_offset, guest_lock_cookie);
             next_works();
         }},
        {"unexpected_command",
         [=, &dsp] {
             kill_idle();
             dsp.store(ctrl + 4, 1);
             dsp.store(ctrl + 8, 8);
             dsp.store(work + 24, code_base);
             next_refuses("unexpected DSP ownership");
             check(dsp.load(ctrl + 4) == 1 && dsp.load(ctrl + 8) == 8 &&
                   dsp.load(work + 24) == code_base && dsp.load(guest_arena_offset + 3840) == 0);
             dsp.store(work + 24, 0);
             dsp.store(ctrl + 8, 1);
             dsp.store(ctrl + 4, 0);
             next_works();
         }},
        {"unknown_lock",
         [=, &dsp] {
             kill_idle();
             dsp.store(ctrl + 4, 1);
             next_refuses("DSP is busy");
             check(dsp.load(ctrl + 4) == 1 && dsp.load(payload_offset) != 0);
             dsp.store(ctrl + 4, 0);
             next_works();
         }},
        {"killed_beside_valve",
         [=, &dsp] {
             kill_idle();
             auto valve = dsp.valve_job(60);
             next_works();
             valve.join();
         }},
        {"other_leftovers", // not a guest session's, so they stay
         [=, &dsp] {
             dsp.store(payload_offset + 64, 1);
             next_refuses("is in use");
             check(dsp.load(payload_offset + 64) == 1);
             dsp.store(payload_offset + 64, 0);
             next_works();
         }},
    };
}
} // namespace

// usage: test_guest_session [CASE]. It starts itself as "test_guest_session victim DIR".
int main(int argc, char **argv) {
    if (argc == 3 && !std::strcmp(argv[1], "victim"))
        return Victim::run(artifacts(argv[2]));
    char dir[] = "/tmp/hxguestXXXXXX";
    std::string current = "start";
    try {
        static FakeDsp dsp; // the service threads live until _exit
        if (!dsp.start()) {
            std::cout << "test_guest_session: skipped, dsp_service is already running\n";
            return 77;
        }
        check(mkdtemp(dir));
        ::setenv("HOME", dir, 1);
        const std::filesystem::path d = dir;
        elf(d / "loader.elf", code_base, "loader");
        elf(d / "bootstrap.elf", payload_base, "HXGBOOT1");
        elf(d / "engine.elf", 0x88a28000, "HXTENG01 HXGUEST1 HXTPART3");
        const auto a = artifacts(d);
        bool ran = false;
        for (auto &[name, run] : all_cases(dsp, a, d)) {
            if (argc > 1 && std::string(argv[1]) != name)
                continue;
            current = name;
            run();
            ran = true;
        }
        require(ran, "unknown guest session test case");
        std::filesystem::remove_all(d);
    } catch (const std::exception &e) {
        std::cerr << "test_guest_session: " << current << ": " << e.what() << '\n';
        _exit(1);
    }
    std::cout << "test_guest_session: ok\n" << std::flush;
    _exit(0); // the stand-in's threads are still waiting for clients
}
