// SPDX-License-Identifier: LGPL-3.0-or-later
#include "detail.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#ifdef __linux__
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace hexecutor::detail {
using Clock = std::chrono::steady_clock;
[[maybe_unused]] static void fence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }

void record_loader(const std::filesystem::path &record, const std::string &firmware_sha256,
                   const std::string &loader_sha256, const std::string &boot_id) {
    // The offline tools share this flat JSON object of strings. A read error must not look like
    // a first boot with an empty history.
    std::string old;
    if (std::filesystem::exists(record)) {
        const auto bytes = read_file(record);
        old.assign(bytes.begin(), bytes.end());
    }
    std::vector<std::string> strings;
    for (size_t at = 0, end = 0; (at = old.find('"', at)) != std::string::npos &&
                                 (end = old.find('"', at + 1)) != std::string::npos;
         at = end + 1)
        strings.push_back(old.substr(at + 1, end - at - 1));
    std::map<std::string, std::string> entries;
    for (size_t i = 0; i + 1 < strings.size(); i += 2)
        entries[strings[i]] = strings[i + 1];

    // Older versions did not note the boot. Theirs counts as this one, so that one restart is enough.
    const std::string page = firmware_sha256 + ":0x87606000";
    auto &loader = entries[page], &boot = entries[page + ":boot"];
    const bool ran_another =
        !loader.empty() && loader != loader_sha256 && (boot.empty() || boot == boot_id);
    if (!ran_another)
        loader = loader_sha256;
    boot = boot_id;
    std::string text;
    for (auto &[key, value] : entries)
        text += (text.empty() ? "{\n  \"" : ",\n  \"") + key + "\": \"" + value + "\"";
    text += "\n}\n";
    if (text != old) {
        std::filesystem::create_directories(record.parent_path());
        const std::filesystem::path next = record.string() + ".new";
        std::ofstream out(next);
        require(bool(out << text << std::flush), "cannot save which loader the DSP runs");
        out.close();
        require(bool(out), "cannot close the loader history file");
        std::filesystem::rename(next, record);
    }
    require(!ran_another, "the DSP has run another version's loader since the headset started. "
                          "Restart the headset to use this version");
}
#ifdef __linux__
// For the loader about to be installed, while the session's lock file is held.
static void check_loader(const Artifacts &artifacts, const std::string &digest) {
    const char *home = std::getenv("HOME");
    require(home, "HOME is needed to note which loader the DSP runs");
    std::string boot_id;
    require(bool(std::ifstream("/proc/sys/kernel/random/boot_id") >> boot_id),
            "cannot read the boot ID");
    record_loader(std::filesystem::path(home) / ".cache/depth-model/code-pages.json",
                  artifacts.firmware_sha256, digest, boot_id);
}
#endif
struct Transport::Impl {
    Artifacts artifacts;
    std::string loader_digest;
    Bytes code, payload, saved_code, saved_payload, saved_work;
    std::vector<unsigned> workers{0, 1, 2};
    uint32_t sequence = 0;
    uint8_t *memory = nullptr;
    int lock = -1, socket = -1;
    std::vector<int> descriptors;
    bool installed = false, registered = false, active = false, persistent = false, closed = false;
    unsigned calls = 0;
    std::string retained;
    /* One firmware wake must not be held for long: see Artifacts::max_wake_seconds.
     * Public entry points lock `mutex`; the watchdog re-wakes during idle gaps. */
    std::recursive_mutex mutex;
    std::condition_variable_any changed;
    std::thread watchdog;
    bool stopping = false;
    Clock::time_point woke_at{};
    uint32_t generation = 0, rotations = 0;
    std::function<void()> exit_check;
    std::exception_ptr watchdog_failure;
    Clock::duration hold() const {
        return std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(artifacts.max_wake_seconds));
    }
#ifdef __linux__
    pid_t eye = 0;
    bool eye_stopped = false;
    std::vector<std::string> eye_command;
    std::vector<std::string> eye_environ;
    std::filesystem::path eye_cwd;
    cpu_set_t eye_affinity{};
#endif
    uint8_t *arena() const { return memory + arena_offset; }
    uint32_t load(size_t offset) const {
        return __atomic_load_n(reinterpret_cast<const volatile uint32_t *>(memory + offset),
                               __ATOMIC_SEQ_CST);
    }
    void store(size_t offset, uint32_t value) {
        __atomic_store_n(reinterpret_cast<volatile uint32_t *>(memory + offset), value,
                         __ATOMIC_SEQ_CST);
    }
    bool cas(size_t offset, uint32_t expected, uint32_t desired) {
        return __atomic_compare_exchange_n(reinterpret_cast<volatile uint32_t *>(memory + offset),
                                           &expected, desired, false, __ATOMIC_SEQ_CST,
                                           __ATOMIC_SEQ_CST);
    }
    bool idle() const { return load(ctrl) == 1 && load(ctrl + 4) == 0 && load(ctrl + 8) == 1; }
    uint32_t marker(unsigned worker, unsigned field) const {
        return *reinterpret_cast<volatile uint32_t *>(arena() + 128 + worker * 16 + field * 4);
    }
    bool done() const {
        for (auto tid : workers)
            if (marker(tid, 0) != sequence)
                return false;
        return true;
    }
    bool exited_all() const {
        for (auto tid : workers)
            if (marker(tid, 3) != exited)
                return false;
        return true;
    }
    bool errors() const {
        if (!memory || workers.size() != 4)
            return false;
        for (auto tid : workers)
            if (marker(tid, 0) == sequence && marker(tid, 1))
                return true;
        return false;
    }
    bool any_worker_errors() const {
        if (!memory)
            return false;
        for (auto tid : workers)
            if (marker(tid, 1))
                return true;
        return false;
    }
    void retain(const std::string &why) {
        if (retained.empty())
            retained = why;
    }
    /* spin_until: until then, poll without sleeping and keep slower checks to an
     * occasional iteration. A completion is otherwise seen up to a sleep late. */
    template <class F>
    void wait(F predicate, double timeout = -1, bool closing = false,
              Clock::time_point spin_until = Clock::time_point::min()) {
#ifndef __linux__
        (void)closing;
#endif
        const auto deadline = Clock::now() + std::chrono::duration<double>(
                                                 timeout < 0 ? artifacts.timeout_seconds : timeout);
        for (unsigned iteration = 0; !predicate(); iteration++) {
            if (Clock::now() < spin_until && (iteration & 255u)) {
#if defined(__aarch64__)
                __asm__ volatile("yield");
#endif
                continue;
            }
#ifdef __linux__
            if (installed && registered && !closing && load(work + 24) != code_base)
                throw std::runtime_error("DSP callback disappeared after reset/suspend");
            if (socket >= 0) {
                pollfd p{socket, POLLIN, 0};
                while (poll(&p, 1, 0) > 0) {
                    char buffer[4096];
                    auto n = recv(socket, buffer, sizeof(buffer), MSG_DONTWAIT);
                    require(n != 0, "dsp_service disconnected");
                    if (n < 0) {
                        require(errno == EAGAIN || errno == EINTR, "dsp_service receive failed");
                        break;
                    }
                    p.revents = 0;
                }
            }
#endif
            require(Clock::now() < deadline,
                    "CDSP request timed out; workers may still own memory");
            if (Clock::now() >= spin_until)
                std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
#ifdef __linux__
    static char state(pid_t pid) {
        try {
            auto b = read_file("/proc/" + std::to_string(pid) + "/stat");
            std::string s(b.begin(), b.end());
            auto at = s.rfind(") ");
            return at == std::string::npos ? '\0' : s.at(at + 2);
        } catch (const std::exception &) {
            return '\0';
        }
    }
    static std::vector<pid_t> eyes() {
        std::vector<pid_t> pids;
        for (const auto &entry : std::filesystem::directory_iterator("/proc")) {
            auto name = entry.path().filename().string();
            if (name.empty() ||
                !std::all_of(name.begin(), name.end(), [](char c) { return c >= '0' && c <= '9'; }))
                continue;
            try {
                auto b = read_file(entry.path() / "comm");
                std::string comm(b.begin(), b.end());
                if (comm == "eyetracking\n") {
                    auto p = pid_t(std::stol(name));
                    if (state(p) != 'Z' && state(p) != '\0')
                        pids.push_back(p);
                }
            } catch (const std::exception &) {
            }
        }
        return pids;
    }
    bool eye_paused() const { return !eye || state(eye) == 'T'; }
    static void send_all(int fd, const void *data, size_t size) {
        auto *p = static_cast<const uint8_t *>(data);
        while (size) {
            auto n = send(fd, p, size, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR)
                continue;
            require(n > 0, "dsp_service send failed");
            p += n;
            size -= size_t(n);
        }
    }
    void restore_eye() {
        if (!eye_stopped)
            return;
        if (state(eye) != '\0' && state(eye) != 'Z') {
            auto existing = eyes();
            require(std::find(existing.begin(), existing.end(), eye) != existing.end(),
                    "paused eye PID no longer identifies the saved client");
            require(kill(eye, SIGTERM) == 0 && kill(eye, SIGCONT) == 0,
                    "cannot stop saved eye client for re-upload");
            wait(
                [&] {
                    auto s = state(eye);
                    return s == '\0' || s == 'Z';
                },
                5, true);
        }
        auto deadline = Clock::now() + std::chrono::milliseconds(350);
        auto live = eyes();
        while (live.empty() && Clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            live = eyes();
        }
        require(live.size() <= 1, "multiple replacement eye clients found");
        if (live.empty()) {
            const char *home = std::getenv("HOME");
            require(home, "HOME is required for the eye restoration log");
            auto logpath = std::filesystem::path(home) / "frame-dsp/depth-model-eye-restored.log";
            std::filesystem::create_directories(logpath.parent_path());
            int log = ::open(logpath.c_str(), O_CREAT | O_WRONLY | O_APPEND | O_CLOEXEC, 0600);
            require(log >= 0, "cannot create eye restoration log");
            int pipefd[2];
            require(pipe(pipefd) == 0, "eye restore pipe failed");
            std::vector<char *> argv;
            for (auto &word : eye_command)
                argv.push_back(word.data());
            argv.push_back(nullptr);
            std::vector<char *> envp;
            for (auto &entry : eye_environ)
                envp.push_back(entry.data());
            envp.push_back(nullptr);
            pid_t child = fork();
            if (child < 0) {
                ::close(log);
                ::close(pipefd[0]);
                ::close(pipefd[1]);
                throw std::runtime_error("eye restore fork failed");
            }
            if (child == 0) {
                ::close(pipefd[0]);
                pid_t grandchild = fork();
                if (grandchild < 0)
                    _exit(126);
                if (grandchild) {
                    (void)!write(pipefd[1], &grandchild, sizeof(grandchild));
                    _exit(0);
                }
                ::close(pipefd[1]);
                setsid();
                if (chdir(eye_cwd.c_str()) ||
                    sched_setaffinity(0, sizeof(eye_affinity), &eye_affinity))
                    _exit(126);
                if (dup2(log, STDOUT_FILENO) < 0 || dup2(log, STDERR_FILENO) < 0)
                    _exit(126);
                // The eye client outlives this process: do not keep the application's stdin (the NIR viewer's
                // capture pipe) open, or the capture writer never sees the reader exit.
                int null_in = ::open("/dev/null", O_RDONLY);
                if (null_in < 0 || dup2(null_in, STDIN_FILENO) < 0)
                    _exit(126);
                // Do not leak the worker's inherited application socket into eye tracking.
                long limit = sysconf(_SC_OPEN_MAX);
                for (int fd = 3; fd < limit; fd++)
                    ::close(fd);
                if (!eye_environ.empty())
                    execve(argv[0], argv.data(), envp.data());
                else
                    execv(argv[0], argv.data());
                _exit(127);
            }
            ::close(log);
            ::close(pipefd[1]);
            pid_t restored = 0;
            auto bytes = read(pipefd[0], &restored, sizeof(restored));
            ::close(pipefd[0]);
            int status;
            while (waitpid(child, &status, 0) < 0 && errno == EINTR) {
            }
            require(bytes == sizeof(restored) && restored > 0, "eye restore child failed");
            std::this_thread::sleep_for(std::chrono::seconds(1));
            deadline = Clock::now() + std::chrono::seconds(2);
            while (eyes().size() != 1 && Clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            require(eyes().size() == 1, "eye client did not stay running; inspect restoration log");
        }
        eye_stopped = false;
    }
    void open() {
        verify_file(artifacts.firmware, artifacts.firmware_sha256);
        lock = ::open("/tmp/depth-model-cdsp.lock", O_CREAT | O_WRONLY | O_CLOEXEC, 0600);
        require(lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) == 0,
                "another CDSP session holds the lock");
        socket = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        require(socket >= 0, "cannot create CDSP socket");
        timeval timeout{2, 0};
        setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        std::memcpy(address.sun_path + 1, "dsp_service", 11);
        require(connect(socket, reinterpret_cast<sockaddr *>(&address),
                        offsetof(sockaddr_un, sun_path) + 12) == 0,
                "cannot connect to dsp_service");
        uint32_t request = 4;
        send_all(socket, &request, 4);
        char response[64];
        alignas(cmsghdr) char control[CMSG_SPACE(16)]{};
        iovec iov{response, sizeof(response)};
        msghdr msg{};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control;
        msg.msg_controllen = sizeof(control);
        auto received = recvmsg(socket, &msg, MSG_CMSG_CLOEXEC);
        if (received >= 0)
            for (auto *c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c))
                if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
                    auto count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                    auto *fds = reinterpret_cast<int *>(CMSG_DATA(c));
                    for (size_t i = 0; i < count; i++)
                        descriptors.push_back(fds[i]);
                }
        require(received == 4 && std::memcmp(response, "ADSP", 4) == 0 && descriptors.size() == 2 &&
                    !(msg.msg_flags & MSG_CTRUNC),
                "unexpected dsp_service handshake");
        struct stat info{};
        require(fstat(descriptors[1], &info) == 0 && info.st_size == dma_bytes,
                "unexpected shared DMA size");
        void *p = mmap(nullptr, dma_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, descriptors[1],
                       0x80000000);
        require(p != MAP_FAILED, "cannot map CDSP DMA buffer");
        memory = static_cast<uint8_t *>(p);
        require(get<uint64_t>(memory, 0xa90000) == 0x1614df651d03f542 &&
                    get<uint64_t>(memory, 0xa90008) == 9,
                "CDSP protocol header mismatch");
        require_idle_at_open();
        auto live = eyes();
        require(live.size() <= 1, "multiple eye clients are running");
        if (!live.empty() && !artifacts.keep_eye_running) {
            eye = live.front();
            auto dir = std::filesystem::path("/proc") / std::to_string(eye);
            auto raw = read_file(dir / "cmdline");
            size_t start = 0;
            for (size_t i = 0; i < raw.size(); i++)
                if (!raw[i]) {
                    if (i > start)
                        eye_command.emplace_back(reinterpret_cast<char *>(raw.data() + start),
                                                 i - start);
                    start = i + 1;
                }
            require(!eye_command.empty(), "missing eye command line");
            eye_command[0] = std::filesystem::read_symlink(dir / "exe").string();
            eye_cwd = std::filesystem::read_symlink(dir / "cwd");
            try {
                auto raw_env = read_file(dir / "environ");
                size_t estart = 0;
                for (size_t i = 0; i < raw_env.size(); i++)
                    if (!raw_env[i]) {
                        if (i > estart)
                            eye_environ.emplace_back(
                                reinterpret_cast<char *>(raw_env.data() + estart), i - estart);
                        estart = i + 1;
                    }
            } catch (const std::exception &) {
                eye_environ.clear();
            }
            require(sched_getaffinity(eye, sizeof(eye_affinity), &eye_affinity) == 0,
                    "cannot preserve eye CPU affinity");
            require(kill(eye, SIGSTOP) == 0, "cannot pause eye tracking");
            eye_stopped = true;
            wait([&] { return state(eye) == 'T'; }, 5);
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        wait([&] { return idle(); }, 5);
        require(load(work + 24) == 0, "DSP callback changed during setup");
        saved_code.assign(memory + code_offset, memory + code_offset + code_bytes);
        saved_payload.assign(memory + payload_offset, memory + payload_offset + payload_bytes);
        auto zero = [](const uint8_t *b, size_t n) {
            return std::all_of(b, b + n, [](uint8_t x) { return x == 0; });
        };
        require(zero(saved_code.data(), saved_code.size()) || saved_code == code,
                "callback code page is occupied");
        require(zero(saved_payload.data(), saved_payload.size()), "payload region is occupied");
        require(zero(arena(), arena_bytes), "dedicated arena is occupied");
        check_loader(artifacts, loader_digest);
        saved_work.assign(memory + work, memory + work + 32);
        std::copy(payload.begin(), payload.end(), memory + payload_offset);
        std::copy(code.begin(), code.end(), memory + code_offset);
        installed = true;
    }
    void register_callback() {
        require(installed && memory, "callback pages not installed");
        require(eye_paused(), "paused eye client changed state");
        require(load(work + 24) == (registered ? code_base : 0), "callback registration changed");
        require(std::equal(code.begin(), code.end(), memory + code_offset),
                "loader page changed before registration");
        if (!registered) {
            store(work + 24, code_base);
            fence();
            registered = true;
        }
    }
    void wake() {
        sigset_t blocked, previous;
        sigemptyset(&blocked);
        sigaddset(&blocked, SIGTERM);
        sigaddset(&blocked, SIGINT);
        require(sigprocmask(SIG_BLOCK, &blocked, &previous) == 0,
                "cannot guard callback publication");
        bool claimed = false;
        try {
            fence();
            require(installed && memory, "callback pages not installed");
            require(load(ctrl) == 1 && load(ctrl + 8) == 1, "DSP not idle before callback dispatch");
            // Claim Valve's active word atomically so a firmware job cannot slip in
            // between the idle check and callback publication.
            require(cas(ctrl + 4, 0, 1), "DSP busy: another client claimed the control word");
            claimed = true;
            require(load(ctrl) == 1 && load(ctrl + 8) == 1,
                    "DSP state changed after claiming control word");
            register_callback();
            store(ctrl + 8, 4);
            fence();
            active = true;
            send_all(socket, "work", 4);
            woke_at = Clock::now();
            ++generation;
        } catch (...) {
            if (claimed && !active)
                store(ctrl + 4, 0);
            sigprocmask(SIG_SETMASK, &previous, nullptr);
            throw;
        }
        sigprocmask(SIG_SETMASK, &previous, nullptr);
        start_watchdog();
        changed.notify_all();
    }
    void start_watchdog() {
        if (watchdog.joinable())
            return;
        /* Signals stay with the application's threads; block them here first so
         * the new thread inherits a fully blocked mask. */
        sigset_t all, previous;
        sigfillset(&all);
        require(pthread_sigmask(SIG_BLOCK, &all, &previous) == 0, "cannot mask watchdog signals");
        try {
            watchdog = std::thread([this] { watch(); });
        } catch (...) {
            pthread_sigmask(SIG_SETMASK, &previous, nullptr);
            throw;
        }
        pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    }
    void watch() {
        std::unique_lock<std::recursive_mutex> guard(mutex);
        while (!stopping) {
            if (!persistent || !retained.empty() || watchdog_failure) {
                changed.wait(guard);
                continue;
            }
            const auto due = woke_at + hold();
            if (Clock::now() < due) {
                changed.wait_until(guard, due);
                continue;
            }
            try {
                rotate();
            } catch (const std::exception &e) {
                retain(std::string("wake rotation failed: ") + e.what());
                watchdog_failure = std::current_exception();
            } catch (...) {
                retain("wake rotation failed");
                watchdog_failure = std::current_exception();
            }
        }
    }
    /* Let the workers exit and hand the wake back to the firmware. The next
     * submit wakes them again; the engine re-stages its VTCM state then. */
    void rotate() {
        const auto t0 = Clock::now();
        stop();
        const auto t1 = Clock::now();
        ++rotations;
        if (exit_check)
            exit_check();
        if (std::getenv("HEXECUTOR_WAKE_TRACE"))
            std::cerr << "[wake] exit_ms "
                      << std::chrono::duration<double, std::milli>(t1 - t0).count()
                      << " check_ms "
                      << std::chrono::duration<double, std::milli>(Clock::now() - t1).count()
                      << " vtcm_save_cycles " << get<uint64_t>(arena(), 3456)
                      << " vtcm_restore_cycles " << get<uint64_t>(arena(), 3464) << '\n';
    }
    void quiesce() {
        {
            std::lock_guard<std::recursive_mutex> guard(mutex);
            stopping = true;
        }
        changed.notify_all();
        if (watchdog.joinable() && watchdog.get_id() != std::this_thread::get_id())
            watchdog.join();
    }
    std::string control_text() const {
        std::ostringstream text;
        text << '(' << load(ctrl) << ',' << load(ctrl + 4) << ',' << load(ctrl + 8)
             << ") callback 0x" << std::hex << load(work + 24);
        return text.str();
    }
    /* Not idle: a firmware job (ours or XRService's) is running, or the firmware
     * never came back from an earlier over-long wake. Wait out a normal job and
     * report the stuck state plainly instead of a generic timeout. */
    void require_idle_at_open() {
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        while (!(idle() && load(work + 24) == 0)) {
            if (Clock::now() >= deadline) {
                if (load(ctrl) == 2 && load(ctrl + 4) == 0)
                    throw DeviceLost("CDSP firmware is stuck at control " + control_text() +
                                     ". An earlier session held one wake too long; only a headset "
                                     "reboot clears this, and XRService's own DSP work (eye "
                                     "tracking, stereo features) is failing until then.");
                throw std::runtime_error("CDSP is not idle at control " + control_text() +
                                         ". Another DSP client may own it; retry after it exits.");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    void release() {
        store(ctrl + 8, 1);
        store(ctrl + 4, 0);
        wait([&] { return load(ctrl) == 1; }, -1, true);
        active = persistent = false;
    }
#endif
    Impl(const Artifacts &a, const std::filesystem::path &image, bool fourth) : artifacts(a) {
        const auto loader = read_file(a.loader);
        loader_digest = sha256(loader);
        code = load_elf(loader, code_base, code_bytes);
        payload = load_elf(read_file(image), payload_base, payload_bytes);
        if (fourth)
            workers.push_back(5);
    }
    void submit(const std::function<void(uint32_t)> &prepare, std::chrono::microseconds expected) {
#ifdef __linux__
        const auto began = Clock::now();
        std::lock_guard<std::recursive_mutex> guard(mutex);
        if (watchdog_failure)
            std::rethrow_exception(watchdog_failure);
        require(retained.empty(), "DSP session retained: " + retained);
        require(eye_paused(), "paused eye client changed state during inference");
        if (persistent && exited_all()) {
            /* The engine ended its own wake (idle exit). */
            wait([&] { return load(ctrl) == 1 || load(ctrl) == 3; });
            release();
            if (exit_check)
                exit_check();
        }
        const auto margin = std::chrono::milliseconds(50);
        if (persistent && Clock::now() + expected + margin >= woke_at + hold())
            rotate();
        if (!persistent)
            expected = std::chrono::microseconds(0); // a fresh wake re-stages first
        require(!persistent || registered, "persistent workers without registered callback");
        require(persistent || (!active && load(ctrl) == 1), "previous DSP job is active");
        require(sequence != UINT32_MAX, "DSP command sequence exhausted");
        prepare(++sequence);
        const bool fresh = !persistent;
        const bool trace = fresh && std::getenv("HEXECUTOR_WAKE_TRACE");
        Clock::time_point arrived{}, setup{};
        if (fresh) {
            persistent = true;
            wake();
        }
        if (trace) {
            /* Bootstrap markers: worker 0's arrival slot (entry guard) and the
             * master's published setup completion, both tagged with sequence. */
            const auto deadline = Clock::now() + std::chrono::seconds(2);
            auto *sync = arena() + 3584;
            while (!done() && Clock::now() < deadline) {
                if (arrived == Clock::time_point{} && get<uint32_t>(sync, 32) == sequence)
                    arrived = Clock::now();
                if (setup == Clock::time_point{} && get<uint32_t>(sync, 0) == sequence)
                    setup = Clock::now();
            }
            auto ms = [&](Clock::time_point t) {
                return t == Clock::time_point{}
                           ? -1.0
                           : std::chrono::duration<double, std::milli>(t - woke_at).count();
            };
            std::cerr << "[wake] arrive_ms " << ms(arrived) << " setup_ms " << ms(setup) << '\n';
        }
        /* Sleep through most of a command of known length, then spin briefly. */
        auto spin_until = Clock::time_point::min();
        if (expected.count()) {
            const auto margin = std::chrono::microseconds(250);
            if (expected > margin * 2)
                std::this_thread::sleep_until(began + expected - margin);
            spin_until = began + expected + margin * 2;
        }
        wait(
            [&] {
                if (done())
                    return true;
                require(!exited_all(), "DSP workers exited before completing the command");
                return false;
            },
            -1, false, spin_until);
        fence();
        if (fresh && std::getenv("HEXECUTOR_WAKE_TRACE"))
            std::cerr << "[wake] wake_to_done_ms "
                      << std::chrono::duration<double, std::milli>(Clock::now() - woke_at).count()
                      << '\n';
        ++calls;
#else
        (void)prepare;
        (void)expected;
        throw std::runtime_error("Frame transport requires Linux");
#endif
    }
    void stop() {
#ifdef __linux__
        if (!persistent)
            return;
        if (errors()) {
            retain("four-worker bootstrap restoration failed");
            throw std::runtime_error(retained);
        }
        if (!exited_all()) {
            require(sequence != UINT32_MAX, "DSP command sequence exhausted during exit");
            ++sequence;
            std::memset(arena() + 128, 0, 48);
            uint32_t fields[20] = {0x32564451, 6, 0, 2};
            fields[9] = ~sequence;
            fields[15] = arena_bytes;
            fields[16] = 20000;
            std::memcpy(arena(), fields, sizeof(fields));
            fence();
            put<uint32_t>(arena(), 8, sequence);
            fence();
            wait([&] { return exited_all(); }, -1, true);
        }
        if (errors()) {
            retain("four-worker bootstrap exit failed");
            throw std::runtime_error(retained);
        }
        wait([&] { return load(ctrl) == 1 || load(ctrl) == 3; }, -1, true);
        release();
#endif
    }
    void close() {
        if (closed)
            return;
#ifdef __linux__
        quiesce();
#endif
        std::lock_guard<std::recursive_mutex> guard(mutex);
#ifdef __linux__
        if (errors())
            retain("four-worker status reports restoration error");
        /* Before install nothing was changed, so a busy DSP is not ours to retain. */
        if (memory && installed && !active && !idle())
            retain("unexpected DSP control state without an owned job");
        if (memory && persistent && retained.empty() && registered &&
            load(work + 24) == code_base) {
            try {
                stop();
            } catch (const std::exception &e) {
                retain(e.what());
            }
        }
        if (memory && registered && load(work + 24) == code_base &&
            (get<uint32_t>(arena(), 256) == 0x41584931 ||
             get<uint32_t>(arena(), 512) == 0x484d5831))
            retain("DSP clock/power restoration incomplete");
        if (memory && installed && !active && !idle())
            retain("DSP is not idle after owned worker shutdown");
        bool reset = false;
        if (memory && registered && load(work + 24) == 0 && retained.empty()) {
            bool clean = std::all_of(memory + code_offset, memory + code_offset + code_bytes,
                                     [](uint8_t x) { return x == 0; });
            reset = get<uint64_t>(memory, 0xa90000) == 0x1614df651d03f542 &&
                    get<uint64_t>(memory, 0xa90008) == 9 && load(ctrl) == 1 &&
                    (clean || std::equal(code.begin(), code.end(), memory + code_offset));
            if (reset) {
                active = registered = installed = false;
            } else
                retain("callback disappeared without a verified reset");
        }
        if (memory && !reset && installed && load(work + 24) != (registered ? code_base : 0))
            retain("unexpected callback pointer during cleanup");
        if (memory && active && retained.empty()) {
            try {
                wait([&] { return (load(ctrl) == 1 || load(ctrl) == 3) && done(); }, -1, true);
                release();
            } catch (const std::exception &e) {
                retain(e.what());
            }
        }
        bool safe = !active && retained.empty();
        if (memory && installed && safe && idle()) {
            if (registered)
                store(work + 24, 0);
            std::copy(saved_work.begin(), saved_work.end(), memory + work);
            std::copy(saved_code.begin(), saved_code.end(), memory + code_offset);
            std::copy(saved_payload.begin(), saved_payload.end(), memory + payload_offset);
            std::memset(arena(), 0, arena_bytes);
            fence();
            registered = installed = false;
        }
        if (memory) {
            munmap(memory, dma_bytes);
            memory = nullptr;
        }
        if (socket >= 0) {
            ::close(socket);
            socket = -1;
        }
        for (int fd : descriptors)
            ::close(fd);
        descriptors.clear();
        try {
            if (safe)
                restore_eye();
        } catch (...) {
            if (lock >= 0) {
                ::close(lock);
                lock = -1;
            }
            closed = true;
            throw;
        }
        if (lock >= 0) {
            ::close(lock);
            lock = -1;
        }
        closed = true;
        require(retained.empty(),
                "DSP session retained for explicit recovery; eye tracking remains paused: " +
                    retained);
#else
        closed = true;
#endif
    }
    ~Impl() {
        try {
            close();
        } catch (const std::exception &e) {
            std::cerr << "[Hexecutor] " << e.what() << '\n';
        }
    }
};
Transport::Transport(const Artifacts &a, const std::filesystem::path &payload, bool fourth)
    : impl_(std::make_unique<Impl>(a, payload, fourth)) {
#ifdef __linux__
    try {
        impl_->open();
    } catch (const DeviceLost &) {
        throw;
    } catch (const std::exception &e) {
        const std::string why = e.what();
        try {
            impl_->close();
        } catch (const std::exception &after) {
            throw DeviceLost(why + "; then " + after.what());
        }
        throw;
    }
#else
    throw std::runtime_error("Frame transport requires Linux");
#endif
}
Transport::~Transport() = default;
uint8_t *Transport::arena() const { return impl_->arena(); }
uint32_t Transport::sequence() const { return impl_->sequence; }
void Transport::submit(const std::function<void(uint32_t)> &prepare,
                       std::chrono::microseconds expected) {
    impl_->submit(prepare, expected);
}
void Transport::invoke(const std::function<void(uint32_t)> &prepare,
                       const std::function<void()> &collect) {
#ifdef __linux__
    std::lock_guard<std::recursive_mutex> guard(impl_->mutex);
    require(!impl_->active && impl_->idle() && impl_->sequence != UINT32_MAX,
            "previous probe job is active");
    prepare(++impl_->sequence);
    impl_->wake();
    impl_->wait(
        [&] { return (impl_->load(ctrl) == 1 || impl_->load(ctrl) == 3) && impl_->done(); });
    fence();
    collect();
    impl_->release();
    ++impl_->calls;
#else
    (void)prepare;
    (void)collect;
    throw std::runtime_error("Frame transport requires Linux");
#endif
}
void Transport::stop() {
    std::lock_guard<std::recursive_mutex> guard(impl_->mutex);
    impl_->stop();
}
std::unique_lock<std::recursive_mutex> Transport::lock() const {
    return std::unique_lock<std::recursive_mutex>(impl_->mutex);
}
uint32_t Transport::generation() const { return impl_->generation; }
uint32_t Transport::rotations() const { return impl_->rotations; }
void Transport::set_exit_check(std::function<void()> check) {
    std::lock_guard<std::recursive_mutex> guard(impl_->mutex);
    impl_->exit_check = std::move(check);
}
void Transport::quiesce() {
#ifdef __linux__
    impl_->quiesce();
#endif
}
void Transport::retain(const std::string &reason) {
    std::lock_guard<std::recursive_mutex> guard(impl_->mutex);
    impl_->retain(reason);
}
void Transport::close() { impl_->close(); }
bool Transport::has_run() const { return impl_->active || impl_->persistent || impl_->calls != 0; }
bool Transport::worker_errors() const { return impl_->any_worker_errors(); }

void Transport::prepare_inference_after_probe(const Artifacts &artifacts, bool fourth) {
#ifdef __linux__
    auto bootstrap = load_elf(read_file(artifacts.bootstrap), payload_base, payload_bytes);
    std::lock_guard<std::recursive_mutex> guard(impl_->mutex);
    auto &p = *impl_;
    require(p.installed && p.registered && p.calls == 1 && !p.active && !p.persistent &&
                p.retained.empty() && p.idle() && p.load(work + 24) == code_base &&
                p.eye_paused() && !p.any_worker_errors() &&
                get<uint32_t>(p.arena(), 256) != 0x41584931 &&
                get<uint32_t>(p.arena(), 512) != 0x484d5831,
            "chunk-map probe did not leave the transport idle for inference");
    if (fourth)
        p.workers.push_back(5);
    p.artifacts.timeout_seconds = artifacts.timeout_seconds;
    // Withdraw the probe callback and clear its work before exposing the
    // bootstrap. The fixed loader invalidates the payload range on dispatch.
    p.store(work + 24, 0);
    fence();
    std::copy(p.saved_work.begin(), p.saved_work.end(), p.memory + work);
    std::memset(p.arena(), 0, arena_bytes);
    std::copy(bootstrap.begin(), bootstrap.end(), p.memory + payload_offset);
    fence();
    p.registered = false;
    p.sequence = p.generation = p.calls = 0;
#else
    (void)artifacts;
    (void)fourth;
    throw std::runtime_error("Frame transport requires Linux");
#endif
}

static std::unique_ptr<Transport> run_chunk_map_probe(const Artifacts &artifacts, bool *restored) {
    if (restored)
        *restored = true;
#ifdef __linux__
    auto text = [](const char *p) {
        auto b = read_file(p);
        return std::string(b.begin(), b.end());
    };
    /* Shipped engines map the first 128 MiB of the lease. HEXECUTOR_CHUNK_WINDOW_MB (probe experiments only)
     * widens the window and needs a probe built with a matching QDO_SLOTS and a cdsp_mem lease
     * of at least that size. */
    size_t window_mb = 128;
    const char *window_env = std::getenv("HEXECUTOR_CHUNK_WINDOW_MB");
    if (window_env)
        window_mb = std::stoul(window_env);
    require(window_mb >= 32 && window_mb % 16 == 0 && window_mb <= 1536, "bad probe window");
    const size_t lease_mb = std::stoul(text("/sys/module/cdsp_mem/parameters/size_mb"));
    /* A lease above the window is fine: the engines map only the first window_mb of it. */
    require(lease_mb >= window_mb, window_env ? "memory lease smaller than the probe window"
                                              : "requires a memory lease of at least 128 MB");
    require(std::stoull(text("/sys/module/cdsp_mem/parameters/iova")) == 0xa0000000,
            "wrong CDSP IOVA");
    const unsigned chunks = unsigned(window_mb / 2);
    const size_t window = window_mb << 20;
    auto probe_options = artifacts;
    probe_options.timeout_seconds = 30;
    auto probe = std::make_unique<Transport>(probe_options, artifacts.chunk_probe);
    int fd = ::open("/dev/cdsp_mem", O_RDWR | O_CLOEXEC);
    require(fd >= 0, "cannot open memory-map probe window");
    void *p = mmap(nullptr, window, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    require(p != MAP_FAILED, "cannot map probe window");
    try {
        /* Keep the chunk-index bits of the nonce clear (7 bits cover 128 chunks, 8 cover 256, 10 cover up to 1024/1536). */
        const uint32_t keep = window_mb > 512 ? ~0x7fe00000u : (window_mb > 256 ? ~0x1fe00000u : ~0x0fe00000u);
        uint32_t nonce = std::random_device{}() & keep;
        for (unsigned i = 0; i < chunks; i++)
            put<uint32_t>(p, size_t(i) << 21, (i << 21) ^ nonce);
        auto *arena = probe->arena();
        if (restored)
            *restored = false;
        probe->invoke(
            [&](uint32_t seq) {
                std::memset(arena, 0, 4096);
                put<uint32_t>(arena, 16, nonce);
                put<uint32_t>(arena, 8, seq);
                fence();
            },
            [&] {
                require(get<uint32_t>(arena, 2048) == 0x31544d51 && !get<uint32_t>(arena, 2052) &&
                            !get<uint32_t>(arena, 2072),
                        "chunk-map probe failed");
                /* A probe that sets word 4 to 2048 keeps its table at arena + 8192; older
                 * probes (128 MiB only) keep it at word 100 of the result block. */
                const size_t table = get<uint32_t>(arena, 2064) == 2048 ? 8192 : 2048 + 100 * 4;
                require(window_mb <= 128 || table == 8192, "probe too old for this window");
                unsigned bad = 0;
                for (unsigned i = 0; i < chunks; i++)
                    if ((get<uint32_t>(arena, table + i * 4) ^ nonce) != (i << 21))
                        bad++;
                require(bad == 0,
                        "CDSP resolves private memory to a wrong chunk; reboot before inference");
            });
    } catch (...) {
        munmap(p, window);
        if (restored) {
            probe->close();
            *restored = true;
        }
        throw;
    }
    munmap(p, window);
    return probe;
#else
    (void)artifacts;
    throw std::runtime_error("Frame memory verification requires Linux");
#endif
}

void verify_chunk_map(const Artifacts &artifacts, bool *restored) {
    run_chunk_map_probe(artifacts, restored)->close();
    if (restored)
        *restored = true;
}

std::unique_ptr<Transport> open_verified_qnn16_transport(const Artifacts &artifacts, bool fourth,
                                                        bool &restored) {
    auto transport = run_chunk_map_probe(artifacts, &restored);
    try {
        transport->prepare_inference_after_probe(artifacts, fourth);
    } catch (...) {
        transport->close();
        restored = true;
        throw;
    }
    restored = true;
    return transport;
}

// ---------------------------------------------------------------- GuestTransport
struct GuestTransport::Impl {
    Artifacts artifacts;
    std::string loader_digest;
    Bytes code, payload, saved_code, saved_payload;
    uint8_t *memory = nullptr;
    int lock_fd = -1, sock_fd = -1;
    std::vector<int> descriptors;
    uint32_t sequence = 0;
    bool installed = false, closed = false;
    std::string retained;

    uint8_t *arena() const { return memory + guest_arena_offset; }
    uint32_t load(size_t offset) const {
        return __atomic_load_n(reinterpret_cast<const volatile uint32_t *>(memory + offset),
                               __ATOMIC_SEQ_CST);
    }
    void store(size_t offset, uint32_t value) {
        __atomic_store_n(reinterpret_cast<volatile uint32_t *>(memory + offset), value,
                         __ATOMIC_SEQ_CST);
    }
    bool cas(size_t offset, uint32_t expected, uint32_t desired) {
        return __atomic_compare_exchange_n(reinterpret_cast<volatile uint32_t *>(memory + offset),
                                           &expected, desired, false, __ATOMIC_SEQ_CST,
                                           __ATOMIC_SEQ_CST);
    }
    uint32_t marker(unsigned worker, unsigned field) const {
        return __atomic_load_n(
            reinterpret_cast<const volatile uint32_t *>(arena() + 128 + worker * 16 + field * 4),
            __ATOMIC_SEQ_CST);
    }
    bool exited_all() const {
        for (unsigned tid = 0; tid < 3; tid++)
            if (marker(tid, 0) != sequence || marker(tid, 3) != exited)
                return false;
        return true;
    }
    // Whether the firmware took the job up: it resets the command word when it is done with it.
    bool started() const { return load(ctrl) != 1 || load(ctrl + 8) != 4; }
    bool any_errors() const {
        for (unsigned tid = 0; tid < 3; tid++)
            if (marker(tid, 1) != 0)
                return true;
        return false;
    }
    static Clock::duration from_ms(double v) {
        return std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double, std::milli>(v));
    }
    static double ms_since(Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    }
    static void yield() {
#if defined(__aarch64__)
        __asm__ volatile("yield");
#endif
    }
    // The DSP may still be using our memory, so nothing is restored and no session may follow.
    [[noreturn]] void lose(const std::string &why) {
        retained = why;
        throw DeviceLost(why);
    }
    // Take Valve's control lock while the firmware is idle; false if there was no chance to by then.
    bool claim(Clock::time_point until) {
        const auto idle = [&] {
            return load(ctrl) == 1 && load(ctrl + 8) == 1 && load(work + 24) == 0;
        };
        for (;;) {
            if (idle() && cas(ctrl + 4, 0, 1)) {
                if (idle()) {
                    store(guest_lock_offset, guest_lock_cookie);
                    return true;
                }
                store(ctrl + 4, 0);
            }
            if (Clock::now() >= until)
                return false;
            yield();
        }
    }
    // Give the DSP back once none of our workers is running. The callback goes first: Valve's next
    // job must never jump into it. The firmware then needs a moment to go idle, unless another
    // client has already taken the lock.
    void hand_back() {
        store(work + 24, 0);
        fence();
        store(ctrl + 8, 1);
        store(guest_lock_offset, 0);
        store(ctrl + 4, 0);
        const auto deadline = Clock::now() + std::chrono::seconds(1);
        while (load(ctrl) != 1 && load(ctrl + 4) == 0) {
            if (Clock::now() >= deadline)
                lose("the DSP firmware did not go idle after a job");
            yield();
        }
    }
#ifdef __linux__
    // Signals wait while a job is on the DSP.
    struct SignalBlock {
        sigset_t previous;
        SignalBlock() {
            sigset_t blocked;
            sigemptyset(&blocked);
            sigaddset(&blocked, SIGTERM);
            sigaddset(&blocked, SIGINT);
            require(pthread_sigmask(SIG_BLOCK, &blocked, &previous) == 0,
                    "cannot mask signals for guest turn");
        }
        ~SignalBlock() { pthread_sigmask(SIG_SETMASK, &previous, nullptr); }
        SignalBlock(const SignalBlock &) = delete;
        SignalBlock &operator=(const SignalBlock &) = delete;
    };
    // dsp_service reports every job to every client. Discard that; false once it has gone away.
    bool drain() {
        pollfd p{sock_fd, POLLIN, 0};
        while (poll(&p, 1, 0) > 0) {
            char ignored[256];
            const auto n = recv(sock_fd, ignored, sizeof ignored, MSG_DONTWAIT);
            if (n == 0 || (n < 0 && errno != EAGAIN && errno != EINTR))
                return false;
            if (n < 0)
                break;
        }
        return true;
    }
    // Wait for the workers of the job just sent. One that passes its limit is told to stop, and
    // then given time to: until its workers leave, the DSP's memory is theirs. Only their exit
    // markers say that they have. The control word does not: the firmware counts a worker as done
    // before it calls our code, and 50 ms later reports itself idle (docs/hexecutor/operations.md).
    // Returns why the job failed, or nothing.
    std::string wait_for_workers(const std::function<void()> &cancel, double limit_ms,
                                 double stop_ms) {
        std::string failure;
        const auto limit = Clock::now() + from_ms(limit_ms), last = limit + from_ms(stop_ms);
        bool stopping = false, connected = true;
        for (unsigned i = 0; !(exited_all() && (load(ctrl) == 3 || load(ctrl) == 1)); i++) {
            const auto now = Clock::now();
            if (!stopping && now >= limit) {
                stopping = true;
                std::ostringstream text;
                text << "the job passed its " << limit_ms << " ms limit and was stopped";
                failure = text.str();
                if (cancel)
                    cancel();
            }
            if (now >= last) {
                if (!started())
                    return "the DSP never started the job";
                lose("a job did not stop when told to");
            }
            if ((i & 255u) == 0 && connected && !drain()) {
                connected = false;
                failure = "dsp_service disconnected during the job";
            }
            yield();
        }
        fence();
        return failure;
    }
    static void send_all(int fd, const void *data, size_t size) {
        auto *p = static_cast<const uint8_t *>(data);
        while (size) {
            auto n = send(fd, p, size, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR)
                continue;
            require(n > 0, "dsp_service send failed");
            p += n;
            size -= size_t(n);
        }
    }
    // Put the buffer back as it was and let go of the lock. The bootstrap goes last, because
    // recover() knows a killed session by it.
    void restore() {
        // Preserve the ownership marker during the multi-megabyte clear.
        std::memset(arena(), 0, guest_lock_offset - guest_arena_offset);
        constexpr size_t after = guest_lock_offset + sizeof(guest_lock_cookie);
        std::memset(memory + after, 0, dma_bytes - after);
        std::copy(saved_code.begin(), saved_code.end(), memory + code_offset);
        fence();
        std::copy(saved_payload.begin(), saved_payload.end(), memory + payload_offset);
        fence();
        store(guest_lock_offset, 0);
        store(ctrl + 4, 0);
    }
    // The last session's process was killed with a job on the DSP. Tell it to stop, and wait until
    // its workers have left or it is clear that none ever started.
    void end_abandoned_job() {
        sequence = load(guest_arena_offset + 8);
        store(guest_arena_offset + 3840, 1);
        if (load(ctrl) == 1 && load(ctrl + 8) == 4)
            store(ctrl + 8, 1); // not picked up yet, so withdraw it
        // Workers sign in as they enter the bootstrap, a few milliseconds after a job is sent.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const auto signed_in = [&] {
            for (unsigned tid = 0; tid < 3; tid++)
                if (load(guest_arena_offset + 3616 + tid * 4) == sequence)
                    return true;
            return false;
        };
        const auto last = Clock::now() + from_ms(artifacts.guest_stop_timeout_ms);
        while (!exited_all() && (load(ctrl) != 1 || signed_in())) {
            require(Clock::now() < last, "a job of a killed DSP session is still running. If this "
                                         "does not pass, restart the headset");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        fence();
    }
    // Clean up after a guest session whose process was killed. Our lock file is free, so nothing
    // more can come from it. Other leftovers are not ours to judge, and open() refuses them.
    void recover() {
        const Bytes left(memory + payload_offset, memory + payload_offset + payload_bytes);
        const std::string bootstrap = "HXGBOOT1";
        if (std::search(left.begin(), left.end(), bootstrap.begin(), bootstrap.end()) == left.end())
            return;
        std::cerr << "[Hexecutor guest] the last session was killed; cleaning up after it\n";
        saved_code.assign(code_bytes, 0);
        saved_payload.assign(payload_bytes, 0);
        if (load(work + 24) == code_base) {
            // Older daemons also installed this callback, before there was a lock marker.
            require(load(ctrl + 4) == 1 && (load(ctrl + 8) == 1 || load(ctrl + 8) == 4),
                    "unexpected DSP ownership with a guest callback. Restart the headset");
            end_abandoned_job();
            hand_back();
        }
        // A crash during prepare or close can leave the lock set without a callback. Only
        // inherit a marked guest lock. An idle mailbox alone cannot identify its owner.
        if (load(guest_lock_offset) == guest_lock_cookie) {
            require(load(ctrl + 4) == 1 && load(ctrl) == 1 && load(work + 24) == 0 &&
                        (load(ctrl + 8) == 1 || load(ctrl + 8) == 4),
                    "unexpected DSP state with a guest lock. Restart the headset");
            store(ctrl + 8, 1);
        } else {
            require(claim(Clock::now() + std::chrono::seconds(2)),
                    "the DSP is busy after a session was killed. If this persists, restart the headset");
        }
        restore();
        sequence = 0;
    }
    // Become the only session of ours, with dsp_service's buffer mapped and free of old leftovers.
    void attach() {
        verify_file(artifacts.firmware, artifacts.firmware_sha256);
        lock_fd = ::open("/tmp/depth-model-cdsp.lock", O_CREAT | O_WRONLY | O_CLOEXEC, 0600);
        require(lock_fd >= 0 && flock(lock_fd, LOCK_EX | LOCK_NB) == 0,
                "another CDSP session holds the lock");
        sock_fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        require(sock_fd >= 0, "cannot create CDSP socket");
        timeval timeout{2, 0};
        setsockopt(sock_fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        setsockopt(sock_fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path + 1, "dsp_service", 11);
        require(connect(sock_fd, reinterpret_cast<sockaddr *>(&addr),
                        offsetof(sockaddr_un, sun_path) + 12) == 0,
                "cannot connect to dsp_service");
        uint32_t request = 4;
        send_all(sock_fd, &request, 4);
        char response[64];
        alignas(cmsghdr) char control[CMSG_SPACE(16)]{};
        iovec iov{response, sizeof(response)};
        msghdr msg{};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control;
        msg.msg_controllen = sizeof(control);
        auto received = recvmsg(sock_fd, &msg, MSG_CMSG_CLOEXEC);
        if (received >= 0)
            for (auto *c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c))
                if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
                    auto count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                    auto *fds = reinterpret_cast<int *>(CMSG_DATA(c));
                    for (size_t i = 0; i < count; i++)
                        descriptors.push_back(fds[i]);
                }
        require(received == 4 && std::memcmp(response, "ADSP", 4) == 0 && descriptors.size() == 2 &&
                    !(msg.msg_flags & MSG_CTRUNC),
                "unexpected dsp_service handshake");
        struct stat info{};
        require(fstat(descriptors[1], &info) == 0 && info.st_size == dma_bytes,
                "unexpected shared DMA size");
        void *p = mmap(nullptr, dma_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, descriptors[1],
                       0x80000000);
        require(p != MAP_FAILED, "cannot map CDSP DMA buffer");
        memory = static_cast<uint8_t *>(p);
        require(get<uint64_t>(memory, 0xa90000) == 0x1614df651d03f542 &&
                    get<uint64_t>(memory, 0xa90008) == 9,
                "CDSP protocol header mismatch");
        const auto unstuck_by = Clock::now() + std::chrono::seconds(5);
        while (load(ctrl) == 2 && load(ctrl + 4) == 0) {
            if (Clock::now() >= unstuck_by)
                throw DeviceLost("the DSP firmware is stuck at control (2,0,*)");
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        recover();
    }
    void open() {
        attach();
        const auto require_unused = [](bool unused, const char *what) {
            require(unused, std::string(what) + " is in use, by another DSP session or one that was "
                                                "killed. If none is running, restart the headset");
        };
        require_unused(load(work + 24) == 0, "the DSP callback");
        saved_code.assign(memory + code_offset, memory + code_offset + code_bytes);
        saved_payload.assign(memory + payload_offset, memory + payload_offset + payload_bytes);
        auto zero = [](const uint8_t *b, size_t n) {
            return std::all_of(b, b + n, [](uint8_t x) { return x == 0; });
        };
        require_unused(zero(saved_code.data(), saved_code.size()) || saved_code == code,
                       "the callback code page");
        require_unused(zero(saved_payload.data(), saved_payload.size()), "the payload region");
        require_unused(zero(arena(), guest_arena_bytes), "the guest memory region");
        check_loader(artifacts, loader_digest);
        std::copy(payload.begin(), payload.end(), memory + payload_offset);
        std::copy(code.begin(), code.end(), memory + code_offset);
        fence();
        installed = true;
    }
    GuestTurnTiming run_turn(const std::function<void(uint32_t)> &prepare,
                             const std::function<void()> &collect,
                             const std::function<void()> &cancel, bool clear_featurenn_flag,
                             const GuestLimits &limits) {
        require(installed && memory && retained.empty(),
                retained.empty() ? "guest transport not open" : "guest retained: " + retained);
        require(sequence != UINT32_MAX, "guest sequence exhausted");
        const SignalBlock uninterrupted;
        GuestTurnTiming timing;
        const auto waiting = Clock::now();
        timing.busy = !claim(waiting + from_ms(limits.wait_ms));
        timing.wait_busy_ms = ms_since(waiting);
        if (timing.busy)
            return timing;

        const auto turn = Clock::now();
        try {
            require(drain(), "dsp_service disconnected");
            std::memset(arena() + 128, 0, 48);
            prepare(++sequence);
            if (clear_featurenn_flag)
                store(featurenn_loaded_flag, 0);
            store(work + 24, code_base);
            fence();
            store(ctrl + 8, 4);
            fence();
            send_all(sock_fd, "work", 4);
        } catch (...) {
            hand_back(); // the job was never sent
            throw;
        }
        const auto failure = wait_for_workers(cancel, limits.job_ms, limits.stop_ms);
        std::exception_ptr bad_result;
        if (failure.empty()) {
            try {
                require(!any_errors(), "guest payload worker reported error");
                collect();
            } catch (...) {
                bad_result = std::current_exception();
            }
        }
        hand_back(); // whatever the job's result: only this job failed
        timing.turn_ms = ms_since(turn);
        require(failure.empty(), failure);
        if (bad_result)
            std::rethrow_exception(bad_result);
        return timing;
    }
    void close() {
        if (closed)
            return;
        if (memory && installed && retained.empty()) {
            // Every job of ours has been handed back, but Valve may be running one of its own.
            if (claim(Clock::now() + std::chrono::seconds(2)))
                restore();
            else
                retained = "CDSP not idle on guest transport close";
            installed = false;
        }
        if (memory) {
            munmap(memory, dma_bytes);
            memory = nullptr;
        }
        if (sock_fd >= 0) {
            ::close(sock_fd);
            sock_fd = -1;
        }
        for (int fd : descriptors)
            ::close(fd);
        descriptors.clear();
        if (lock_fd >= 0) {
            ::close(lock_fd);
            lock_fd = -1;
        }
        closed = true;
        require(retained.empty(), "guest transport retained: " + retained);
    }
#else
    void open() { throw std::runtime_error("Frame guest transport requires Linux"); }
    GuestTurnTiming run_turn(const std::function<void(uint32_t)> &, const std::function<void()> &,
                             const std::function<void()> &, bool, const GuestLimits &) {
        throw std::runtime_error("Frame guest transport requires Linux");
    }
    void close() { closed = true; }
#endif
    Impl(const Artifacts &a, const std::filesystem::path &image) : artifacts(a) {
        const auto loader = read_file(a.loader);
        loader_digest = sha256(loader);
        code = load_elf(loader, code_base, code_bytes);
        payload = load_elf(read_file(image), payload_base, payload_bytes);
    }
    ~Impl() {
        try {
            close();
        } catch (const std::exception &e) {
            std::cerr << "[Hexecutor guest] " << e.what() << '\n';
        }
    }
};

GuestTransport::GuestTransport(const Artifacts &a, const std::filesystem::path &payload)
    : impl_(std::make_unique<Impl>(a, payload)) {
    impl_->open();
}
GuestTransport::~GuestTransport() = default;
void GuestTransport::recover([[maybe_unused]] const Artifacts &a) {
#ifdef __linux__
    Impl session(a, a.bootstrap);
    session.attach();
    session.close();
#endif
}
uint8_t *GuestTransport::arena() const { return impl_->arena(); }
uint32_t GuestTransport::sequence() const { return impl_->sequence; }
GuestTurnTiming GuestTransport::run_turn(const std::function<void(uint32_t)> &prepare,
                                         const std::function<void()> &collect,
                                         const std::function<void()> &cancel,
                                         bool clear_featurenn_flag, const GuestLimits &limits) {
    return impl_->run_turn(prepare, collect, cancel, clear_featurenn_flag, limits);
}
void GuestTransport::close() { impl_->close(); }
} // namespace hexecutor::detail
