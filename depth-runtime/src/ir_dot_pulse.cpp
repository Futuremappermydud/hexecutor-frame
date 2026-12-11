#include "ir_dot_pulse.hpp"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <spawn.h>
#include <sys/wait.h>
#include <thread>

extern char** environ;

namespace FrameSpatial {
namespace {
// Signal, wait up to graceMs, then SIGKILL. Returns true if the grace was enough.
bool reapPulse(pid_t pid, int graceMs) {
    killpg(pid, SIGINT);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(graceMs);
    int status = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        const pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == pid || (done < 0 && errno != EINTR)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    killpg(pid, SIGKILL);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return false;
}
}  // namespace

bool IrPulseProcess::start(const std::string& command) {
    if (pid_ > 0) return false;
    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&attr, 0);
    const char* args[] = {"/bin/sh", "-c", command.c_str(), nullptr};
    pid_t child = -1;
    const int result = posix_spawn(&child, "/bin/sh", nullptr, &attr, const_cast<char* const*>(args), environ);
    posix_spawnattr_destroy(&attr);
    if (result) return false;
    pid_ = child;
    return true;
}

IrPulseProcess::State IrPulseProcess::poll() {
    if (pid_ <= 0) return State::Idle;
    int status = 0;
    const pid_t done = waitpid(pid_, &status, WNOHANG);
    if (done == 0 || (done < 0 && errno == EINTR)) return State::Running;
    pid_ = -1;
    return done == -1 || !WIFEXITED(status) || WEXITSTATUS(status) ? State::Failed : State::Succeeded;
}

bool IrPulseProcess::abort(int graceMs) {
    if (pid_ <= 0) return true;
    const bool clean = reapPulse(pid_, graceMs);
    pid_ = -1;
    return clean;
}

}  // namespace FrameSpatial
