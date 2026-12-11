#pragma once
#include <string>

namespace FrameSpatial {

// One emitter pulse, run asynchronously in its own process group so IR frames can
// be collected while the emitter is on.
class IrPulseProcess {
public:
    enum class State { Idle, Running, Succeeded, Failed };
    ~IrPulseProcess() { abort(); }
    bool start(const std::string& command);
    State poll();
    // SIGINT first: belice_flash.py turns the emitter off in a finally block, which
    // SIGTERM or SIGKILL would skip. Returns false if SIGKILL was needed, in which
    // case the emitter may still be on.
    bool abort(int graceMs = 1000);

private:
    int pid_ = -1;
};

}  // namespace FrameSpatial
