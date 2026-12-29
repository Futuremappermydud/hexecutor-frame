// SPDX-License-Identifier: LGPL-3.0-or-later
#include "session_backend.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <unistd.h>

namespace hexecutor {
using broker::Error;
using broker::ErrorCode;
using broker::Use;

namespace {
class Device final : public DeviceSession {
  public:
    Device(const std::vector<Program> &programs, const Artifacts &artifacts)
        : session_(programs, artifacts) {}
    std::vector<Bytes> run(const std::vector<Buffer> &inputs, size_t index,
                           double &dsp_ms) override {
        auto out = session_.run(inputs, index);
        dsp_ms = double(session_.profile().timer_ticks) / 19200.0;
        return out;
    }
    void reset_state() override { session_.reset_state(); }
    size_t state_bytes() const override { return session_.state_bytes(); }
    void close() override { session_.close(); }

  private:
    Session session_;
};

class Reference final : public DeviceSession {
  public:
    explicit Reference(const std::vector<Program> &programs) {
        for (const auto &p : programs)
            graphs_.push_back(std::make_unique<TensorReference>(p));
    }
    std::vector<Bytes> run(const std::vector<Buffer> &inputs, size_t index,
                           double &dsp_ms) override {
        dsp_ms = 0;
        return graphs_.at(index)->run(inputs);
    }
    void reset_state() override {
        for (auto &g : graphs_)
            g->reset_state();
    }
    size_t state_bytes() const override {
        size_t bytes = 0;
        for (auto &g : graphs_)
            bytes += g->state_bytes();
        return bytes;
    }
    void close() override {}

  private:
    std::vector<std::unique_ptr<TensorReference>> graphs_;
};

std::string identity_of(const Bytes &image, const Bytes &constants) {
    return sha256(image) + sha256(constants);
}
Use use_of(const std::vector<Use> &use, size_t slot) {
    return slot < use.size() ? use[slot] : Use::none;
}
void write_file(const std::filesystem::path &path, const Bytes &bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
    out.close();
    if (!out)
        throw std::runtime_error("cannot write " + path.string());
}
} // namespace

std::unique_ptr<DeviceSession> open_device_session(const std::vector<Program> &programs,
                                                   const Artifacts &artifacts) {
    return std::make_unique<Device>(programs, artifacts);
}
std::unique_ptr<DeviceSession> open_reference_session(const std::vector<Program> &programs,
                                                      const Artifacts &) {
    return std::make_unique<Reference>(programs);
}

SessionBackend::SessionBackend(std::vector<NamedProgram> startup, Artifacts artifacts,
                               SessionFactory open, broker::Mode mode)
    : artifacts_(std::move(artifacts)), open_(std::move(open)), mode_(mode) {
    for (auto &g : startup) {
        Slot s;
        s.name = std::move(g.name);
        s.program = std::move(g.program);
        const auto image = read_file(s.program.image);
        if (s.program.backend == hexecutor::Backend::tensor_f32) {
            s.identity = identity_of(image, read_file(s.program.constants));
            s.state_bytes = persistent_state_extent(image);
        }
        measure(s);
        slots_.push_back(std::move(s));
    }
    std::vector<const Slot *> all;
    for (auto &s : slots_)
        all.push_back(&s);
    if (artifacts_.guest_mode)
        if (const auto why = capacity_problem(all); !why.empty())
            throw std::runtime_error("the startup graphs do not fit together: " + why);
}
SessionBackend::~SessionBackend() {
    close_session("shutdown");
    for (auto &s : slots_)
        clear(s);
}

broker::GraphInfo SessionBackend::info(const Slot &s) const {
    broker::GraphInfo out;
    out.name = s.name;
    for (auto &t : s.program.inputs)
        out.input_bytes.push_back(t.bytes());
    for (auto &t : s.program.outputs)
        out.output_bytes.push_back(t.bytes());
    out.state_bytes = s.state_bytes;
    return out;
}
std::vector<broker::GraphInfo> SessionBackend::graphs() const {
    std::vector<broker::GraphInfo> out;
    for (auto &s : slots_)
        out.push_back(info(s));
    return out;
}
size_t SessionBackend::state_bytes() const { return session_ ? session_->state_bytes() : 0; }

// Guest mode's limits on one model; throws naming the one it breaks.
void SessionBackend::measure(Slot &s) const {
    if (artifacts_.guest_mode)
        s.pool_bytes = check_guest_programs({s.program});
}
// Why these models cannot share a session, or nothing when they can.
std::string SessionBackend::capacity_problem(const std::vector<const Slot *> &set) const {
    if (!artifacts_.guest_mode) {
        std::vector<Program> programs;
        for (auto *s : set)
            programs.push_back(s->program);
        return tensor_capacity_problem(programs);
    }
    if (set.size() > max_slots)
        return "a session holds at most " + std::to_string(max_slots) + " models";
    size_t bytes = 0;
    for (auto *s : set)
        bytes += s->pool_bytes;
    if (bytes <= guest_pool_bytes)
        return {};
    return "programs, weights and packed inputs and outputs would need " + std::to_string(bytes) +
           " bytes, and guest mode has " + std::to_string(guest_pool_bytes);
}

bool SessionBackend::available(std::string &reason) const {
    std::lock_guard<std::mutex> lock(lost_mutex_);
    reason = lost_;
    return lost_.empty();
}
void SessionBackend::require_device() const {
    if (std::string why; !available(why))
        throw Error(ErrorCode::device_lost, why);
}
void SessionBackend::lose_device(const std::string &what) {
    {
        std::lock_guard<std::mutex> lock(lost_mutex_);
        lost_ = "the DSP needs recovery, usually a headset reboot: " + what;
    }
    std::cerr << "[hexecutord] DSP not restored, refusing further work: " << what << '\n';
}
void SessionBackend::open_session() {
    std::vector<Program> programs;
    for (auto &s : slots_)
        if (!s.name.empty()) {
            s.index = programs.size();
            programs.push_back(s.program);
        }
    try {
        session_ = open_(programs, artifacts_);
        std::cerr << "[hexecutord] session opened with " << programs.size() << " model(s)\n";
    } catch (const DeviceLost &e) {
        lose_device(e.what());
        require_device();
    } catch (const std::exception &e) {
        std::cerr << "[hexecutord] cannot open a session: " << e.what() << '\n';
        throw Error(ErrorCode::device, std::string("cannot start a DSP session: ") + e.what());
    }
}
void SessionBackend::close_session(const char *reason) {
    if (!session_)
        return;
    const auto session = std::move(session_);
    state_lost_ = state_lost_ || state_live_;
    state_live_ = false;
    try {
        session->close();
        std::cerr << "[hexecutord] session closed: " << reason << '\n';
    } catch (const std::exception &e) {
        lose_device(e.what());
    }
}
void SessionBackend::clear(Slot &s) {
    if (!s.files.empty()) {
        std::error_code ignored;
        std::filesystem::remove_all(s.files, ignored);
    }
    s = {};
}

std::vector<Bytes> SessionBackend::run(size_t slot, const std::vector<Buffer> &inputs,
                                       double &dsp_ms) {
    double setup_ms = 0;
    return run_timed(slot, inputs, dsp_ms, setup_ms);
}
std::vector<Bytes> SessionBackend::run_timed(size_t slot, const std::vector<Buffer> &inputs,
                                             double &dsp_ms, double &setup_ms) {
    setup_ms = 0;
    require_device();
    Slot &s = slots_.at(slot);
    if (s.name.empty())
        throw Error(ErrorCode::general, "the model was unloaded");
    if (s.failures >= max_failures)
        throw Error(ErrorCode::device, "this model failed " + std::to_string(max_failures) +
                                           " times in a row; load it again to retry");
    if (s.state_bytes && state_lost_)
        throw Error(ErrorCode::state_lost, "persistent state was lost: session was released or "
                                           "failed; reset required");
    if (tripped_ && artifacts_.max_wake_seconds > 1.0) {
        close_session("tripwire");
        require_device();
        artifacts_.max_wake_seconds = 1.0;
        std::cerr << "[hexecutord] tripwire: wake rotation back to 1 s\n";
        if (s.state_bytes && state_lost_)
            throw Error(ErrorCode::state_lost, "persistent state was lost: session was released; "
                                               "reset required");
    }
    s.last_used = ++clock_;
    if (!session_) {
        const auto start = broker::Clock::now();
        open_session();
        setup_ms =
            std::chrono::duration<double, std::milli>(broker::Clock::now() - start).count();
    }
    // A run that fails part way may have written some of its state already.
    state_live_ = state_live_ || s.state_bytes;
    try {
        auto out = session_->run(inputs, s.index, dsp_ms);
        s.failures = 0;
        return out;
    } catch (const BusyError &) {
        throw;
    } catch (const std::exception &e) {
        s.failures++;
        const std::string why = e.what();
        std::cerr << "[hexecutord] " << s.name << " failed: " << why << '\n';
        close_session("a job failed");
        require_device();
        throw Error(ErrorCode::device, why);
    }
}
bool SessionBackend::idle(const std::vector<Use> &use) {
    if (hold_)
        return false;
    for (size_t i = 0; state_live_ && i < slots_.size(); i++)
        if (slots_[i].state_bytes && use_of(use, i) != Use::none)
            return false; // closing would drop state a client still needs
    close_session("idle");
    return true;
}
void SessionBackend::release() { close_session("release"); }
void SessionBackend::reset_state() {
    require_device();
    if (session_) {
        try {
            session_->reset_state();
        } catch (const std::exception &e) {
            // A new session starts from zeroed state, which is what was asked for.
            std::cerr << "[hexecutord] state reset failed: " << e.what() << '\n';
            close_session("state reset failed");
            require_device();
        }
    }
    state_live_ = state_lost_ = false;
}

broker::Backend::Registered SessionBackend::register_graph(const Bytes &image,
                                                           const Bytes &constants,
                                                           const std::vector<Use> &use) {
    require_device();
    for (auto &s : slots_)
        if (!s.name.empty() && s.program.backend != hexecutor::Backend::tensor_f32)
            throw Error(ErrorCode::general,
                        "dynamic HXFG registration is unavailable in a Q16P session");
    Slot fresh;
    fresh.identity = identity_of(image, constants);
    try {
        fresh.state_bytes = persistent_state_extent(image);
    } catch (const std::exception &e) {
        throw Error(ErrorCode::model, e.what());
    }
    if (!fresh.state_bytes) {
        for (size_t i = 0; i < slots_.size(); i++)
            if (!slots_[i].name.empty() && slots_[i].identity == fresh.identity) {
                slots_[i].failures = 0;
                slots_[i].last_used = ++clock_;
                return {i, info(slots_[i])};
            }
    } else {
        // Graphs share saved state by name, so two clients' graphs could overwrite each other's.
        for (size_t i = 0; i < slots_.size(); i++)
            if (slots_[i].state_bytes && use_of(use, i) == Use::others)
                throw Error(ErrorCode::capacity, "another client's model with saved state is "
                                                 "loaded; only one client can use such models at a time");
    }

    struct Cleanup {
        SessionBackend &owner;
        Slot &slot;
        ~Cleanup() { owner.clear(slot); } // does nothing once the slot has been moved out
    } cleanup{*this, fresh};
    std::string dir = (std::filesystem::temp_directory_path() / "hexecutord-graph-XXXXXX").string();
    if (!mkdtemp(dir.data()))
        throw std::runtime_error("cannot create a private directory for the model");
    fresh.files = dir;
    write_file(fresh.files / "program.hxfg", image);
    write_file(fresh.files / "constants.bin", constants);
    try {
        fresh.program =
            load_tensor_program(fresh.files / "program.hxfg", fresh.files / "constants.bin");
        measure(fresh);
        if (mode_ != broker::Mode::reference && !artifacts_.engine.empty())
            Session::preflight({fresh.program}, artifacts_); // or no session could open with it
    } catch (const std::exception &e) {
        throw Error(ErrorCode::model, e.what());
    }

    // Keep every graph in use, then as many of the others as still fit, most recent first: an app
    // that restarts finds its model still loaded.
    std::vector<size_t> keep, spare, drop;
    bool state_kept = false;
    for (size_t i = 0; i < slots_.size(); i++) {
        if (slots_[i].name.empty())
            continue;
        if (use_of(use, i) != Use::none) {
            keep.push_back(i);
            state_kept = state_kept || slots_[i].state_bytes;
        } else {
            (slots_[i].state_bytes ? drop : spare).push_back(i);
        }
    }
    const auto problem = [&](const std::vector<size_t> &beside) {
        std::vector<const Slot *> set{&fresh};
        for (size_t i : beside)
            set.push_back(&slots_[i]);
        return capacity_problem(set);
    };
    if (const auto why = problem({}); !why.empty())
        throw Error(ErrorCode::model, "the model is too large for the DSP: " + why);
    if (const auto why = problem(keep); !why.empty())
        throw Error(ErrorCode::capacity, "no room beside the models already in use: " + why);
    std::sort(spare.begin(), spare.end(),
              [&](size_t a, size_t b) { return slots_[a].last_used > slots_[b].last_used; });
    for (size_t i : spare) {
        auto with = keep;
        with.push_back(i);
        if (problem(with).empty())
            keep = std::move(with);
        else
            drop.push_back(i);
    }

    close_session("a model was added");
    require_device();
    if (fresh.state_bytes && !state_kept)
        state_lost_ = false; // whatever was lost belonged to a client that has gone
    for (size_t i : drop)
        clear(slots_[i]);
    do
        fresh.name = "app-" + std::to_string(next_name_++);
    while (std::any_of(slots_.begin(), slots_.end(),
                       [&](const Slot &s) { return s.name == fresh.name; }));
    fresh.last_used = ++clock_;
    auto slot = std::find_if(slots_.begin(), slots_.end(),
                             [](const Slot &s) { return s.name.empty(); });
    if (slot == slots_.end())
        slot = slots_.insert(slots_.end(), Slot{});
    *slot = std::move(fresh);
    fresh = {};
    return {size_t(slot - slots_.begin()), info(*slot)};
}
} // namespace hexecutor
