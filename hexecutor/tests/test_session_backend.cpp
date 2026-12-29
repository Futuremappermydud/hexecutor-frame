// SPDX-License-Identifier: LGPL-3.0-or-later
// The daemon's model slots and failure policy, with a stand-in for the device.
#include "detail.hpp"
#include "session_backend.hpp"
#include "small_models.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <unistd.h>

using namespace hexecutor;
using broker::ErrorCode;
using broker::Use;
using test::Model;
using test::model;

namespace {
// What the stand-in device does next, and what it has seen.
struct Script {
    int opened = 0, closed = 0, runs = 0, resets = 0;
    size_t programs = 0, last_index = 0;
    std::string open_error, run_error, close_error;
    bool open_lost = false, busy = false;
};
class FakeDevice final : public DeviceSession {
  public:
    FakeDevice(Script &s, size_t programs) : s_(s) {
        s_.programs = programs;
        s_.opened++;
    }
    std::vector<Bytes> run(const std::vector<Buffer> &in, size_t index, double &dsp_ms) override {
        check(index < s_.programs);
        s_.runs++;
        s_.last_index = index;
        dsp_ms = 1;
        if (s_.busy)
            throw BusyError("held by Valve's firmware");
        if (!s_.run_error.empty())
            throw std::runtime_error(s_.run_error);
        auto *p = static_cast<const uint8_t *>(in[0].data);
        return {Bytes(p, p + in[0].bytes)};
    }
    void reset_state() override { s_.resets++; }
    size_t state_bytes() const override { return 0; }
    void close() override {
        s_.closed++;
        if (!s_.close_error.empty())
            throw DeviceLost(s_.close_error);
    }

  private:
    Script &s_;
};
SessionFactory device(Script &s) {
    return [&s](const std::vector<Program> &programs,
                const Artifacts &) -> std::unique_ptr<DeviceSession> {
        if (!s.open_error.empty()) {
            if (s.open_lost)
                throw DeviceLost(s.open_error);
            throw std::runtime_error(s.open_error);
        }
        return std::make_unique<FakeDevice>(s, programs.size());
    };
}
ErrorCode code_of(const std::function<void()> &f, const char *text = "") {
    try {
        f();
    } catch (const broker::Error &e) {
        if (std::string(e.what()).find(text) == std::string::npos)
            throw std::runtime_error(std::string("message lacks '") + text + "': " + e.what());
        return e.code;
    }
    throw std::runtime_error("expected an error");
}
std::vector<Bytes> run(SessionBackend &b, size_t slot, size_t channels = 32, float x = -2.f) {
    std::vector<float> in(channels, x);
    double dsp_ms = 0;
    return b.run(slot, {{in.data(), in.size() * 4}}, dsp_ms);
}
size_t add(SessionBackend &b, const Model &m, std::vector<Use> use = {}) {
    return b.register_graph(m.image, m.constants, use).slot;
}

void slots() {
    Script s;
    SessionBackend b({}, {}, device(s));
    // Models come and go for as long as the daemon runs.
    std::set<std::string> names;
    for (uint8_t i = 0; i < 20; i++) {
        const auto r = b.register_graph(model(i).image, model(i).constants, {});
        check(r.slot < SessionBackend::max_slots && names.insert(r.info.name).second);
        check(r.info.input_bytes == std::vector<size_t>{128} && !r.info.state_bytes);
        run(b, r.slot);
    }
    check(s.programs == 8 && s.opened == 20 && s.closed == 19);
    // An app that starts again finds its model loaded: same slot, and the session stays open.
    for (uint8_t i = 13; i < 20; i++)
        run(b, add(b, model(i)));
    check(s.opened == 20);
    // Without a free slot the newcomer is refused, and nothing else is disturbed.
    const std::vector<Use> busy(8, Use::others);
    check(code_of([&] { add(b, model(50), busy); }, "at most 8") == ErrorCode::capacity);
    check(add(b, model(19), busy) < 8 && s.closed == 19);
    // One slot is free: the newcomer takes it, and the others keep their places.
    const auto kept = add(b, model(19), busy), free = (kept + 1) % 8;
    auto one_free = busy;
    one_free[free] = Use::none;
    check(add(b, model(50), one_free) == free);
    check(add(b, model(19), busy) == kept);
    // Not a model.
    check(code_of([&] { b.register_graph({1, 2, 3}, {}, {}); }) == ErrorCode::model);
    auto wrong = model(60);
    wrong.constants[0]++;
    check(code_of([&] { add(b, wrong); }, "hash") == ErrorCode::model);
}

void capacity() {
    Script s;
    SessionBackend b({}, {}, device(s));
    // Two of these do not fit beside each other in the 16 MiB set aside for working memory.
    const auto wide = model(1, false, 128, 9u << 20), other = model(2, false, 128, 9u << 20);
    const auto slot = add(b, wide);
    run(b, slot);
    check(code_of([&] { add(b, other, {Use::others}); }, "working memory") == ErrorCode::capacity);
    run(b, slot);
    check(s.opened == 1 && s.closed == 0); // the working session was left alone
    check(add(b, other, {Use::none}) == slot); // now the first can make way
    run(b, slot);
    check(s.programs == 1 && s.opened == 2);
    // Making way is for models that can fit at all.
    check(code_of([&] { add(b, model(3, false, 128, 16u << 20)); }, "too large") ==
          ErrorCode::model);
    run(b, slot);
    check(s.opened == 2);

    // The exact edges of the 64 MiB for weights, on sparse files.
    char dir[] = "/tmp/hxcapacityXXXXXX";
    check(mkdtemp(dir));
    const std::filesystem::path d = dir;
    Program p;
    p.backend = hexecutor::Backend::tensor_f32;
    p.image = d / "image";
    p.constants = d / "constants";
    const auto small = model(5);
    std::ofstream(p.image, std::ios::binary)
        .write(reinterpret_cast<const char *>(small.image.data()), std::streamsize(small.image.size()));
    std::ofstream(p.constants, std::ios::binary).put(0);
    const auto fits = [&](size_t bytes, size_t copies) {
        std::filesystem::resize_file(p.constants, bytes);
        const auto why = tensor_capacity_problem(std::vector<Program>(copies, p));
        check(why.empty() || copies > 8 || why.find("more than 64 MiB") != std::string::npos);
        return why.empty();
    };
    const size_t most = (64u << 20) - 4096 - 128;
    check(fits(most, 1) && !fits(most + 1, 1));
    check(fits(1024, 8) && !fits(1024, 9));
    check(fits((most - 128) / 2 - 128, 2) && !fits(most / 2 + 128, 2));
    std::filesystem::remove_all(d);
}

void failures() {
    Script s;
    SessionBackend b({}, {}, device(s));
    const auto bad = add(b, model(1)), good = add(b, model(2), {Use::others});
    const std::vector<Use> busy{Use::others, Use::others};
    // A failed job ends its session, and the next job gets a new one.
    run(b, good);
    s.run_error = "tensor DSP command failed";
    check(code_of([&] { run(b, bad); }, "command failed") == ErrorCode::device);
    s.run_error.clear();
    run(b, good);
    check(s.opened == 2 && s.closed == 1);
    // A model that keeps failing stops costing the others a restart, until it is loaded again.
    s.run_error = "again";
    for (int i = 0; i < 2; i++)
        check(code_of([&] { run(b, bad); }, "again") == ErrorCode::device);
    const int runs = s.runs;
    check(code_of([&] { run(b, bad); }, "3 times") == ErrorCode::device && s.runs == runs);
    s.run_error.clear();
    run(b, good);
    check(add(b, model(1), busy) == bad);
    run(b, bad);
    // A session that cannot start is not fatal either.
    b.release();
    s.open_error = "another CDSP session holds the lock";
    check(code_of([&] { run(b, good); }, "holds the lock") == ErrorCode::device);
    s.open_error.clear();
    run(b, good);
    // Only a DSP that may be in a bad state stops everything, for good.
    s.run_error = "timed out";
    s.close_error = "worker restoration failed";
    check(code_of([&] { run(b, bad); }, "restoration failed") == ErrorCode::device_lost);
    s.run_error.clear();
    s.close_error.clear();
    const int opened = s.opened;
    check(code_of([&] { run(b, good); }, "reboot") == ErrorCode::device_lost);
    check(code_of([&] { add(b, model(9)); }) == ErrorCode::device_lost && s.opened == opened);

    Script stuck;
    SessionBackend c({}, {}, device(stuck));
    const auto slot = add(c, model(1));
    stuck.open_error = "CDSP firmware is stuck";
    stuck.open_lost = true;
    check(code_of([&] { run(c, slot); }, "stuck") == ErrorCode::device_lost);
    stuck.open_error.clear();
    check(code_of([&] { run(c, slot); }, "stuck") == ErrorCode::device_lost);
    std::string reason;
    check(!c.available(reason) && reason.find("reboot") != std::string::npos);
}

void saved_state() {
    Script s;
    SessionBackend b({}, {}, device(s));
    const auto r = b.register_graph(model(1, true).image, model(1, true).constants, {});
    const auto chat = r.slot, plain = add(b, model(2), {Use::others});
    check(r.info.state_bytes == 4 * 128);
    run(b, chat);
    // While a client needs the state, an idle daemon keeps the session.
    check(!b.idle({Use::others, Use::none}) && s.closed == 0);
    // Another client cannot bring a second model with state, but the same client can.
    check(code_of([&] { add(b, model(3, true), {Use::others, Use::none}); }, "saved state") ==
          ErrorCode::capacity);
    // Losing the session loses the state: say so, but only to the model that had some.
    b.release();
    check(code_of([&] { run(b, chat); }, "state was lost") == ErrorCode::state_lost);
    run(b, plain);
    b.reset_state();
    run(b, chat);
    // Adding a model restarts the session too.
    add(b, model(4), {Use::others, Use::others});
    check(code_of([&] { run(b, chat); }) == ErrorCode::state_lost);
    // Once its client has gone, a new one starts clean, and never shares a slot with the old copy.
    const auto next = add(b, model(1, true), {Use::none, Use::others, Use::others});
    run(b, next);
    check(b.idle({Use::none, Use::others, Use::others}) && s.closed == s.opened);
}

// Guest mode: Valve's firmware can hold the DSP, and models share a much smaller pool.
void guest() {
    Script s;
    Artifacts artifacts;
    artifacts.guest_mode = true;
    SessionBackend b({}, artifacts, device(s), broker::Mode::guest);
    std::string reason;
    check(b.mode() == broker::Mode::guest && b.available(reason) && reason.empty());
    const auto slot = add(b, model(1));
    // A busy DSP is nobody's fault: the session stays, and the model is not held to blame.
    check(!b.holds_device());
    s.busy = true;
    for (unsigned i = 0; i < SessionBackend::max_failures + 1; i++) {
        bool busy = false;
        try {
            run(b, slot);
        } catch (const BusyError &) {
            busy = true;
        }
        check(busy);
    }
    check(b.holds_device() && s.opened == 1 && s.closed == 0);
    s.busy = false;
    run(b, slot);
    // Only the job that opens a session is told how long that took.
    std::vector<float> in(32);
    double dsp_ms = 0, setup_ms = -1;
    b.run_timed(slot, {{in.data(), 128}}, dsp_ms, setup_ms);
    check(setup_ms == 0);
    b.release();
    check(!b.holds_device());
    b.run_timed(slot, {{in.data(), 128}}, dsp_ms, setup_ms);
    check(setup_ms > 0);

    // One model against guest mode's limits.
    check(code_of([&] { add(b, model(2, true)); }, "persistent state") == ErrorCode::model);
    check(code_of([&] { add(b, model(3, false, 128, 7u << 20)); }, "6 MiB") == ErrorCode::model);
    check(code_of([&] { add(b, model(4, false, guest_pool_bytes)); }, "5.34 MiB") ==
          ErrorCode::model);
    // Two models of 3 MiB: the second only fits once nobody uses the first.
    const auto one = add(b, model(5, false, 3u << 20), {Use::none});
    check(code_of([&] { add(b, model(6, false, 3u << 20), {Use::others, Use::others}); },
                  "guest mode has 5603328") == ErrorCode::capacity);
    std::vector<Use> free(2, Use::others);
    free[one] = Use::none;
    check(add(b, model(6, false, 3u << 20), free) == one);

    // Startup graphs that cannot work together are refused before the daemon starts to serve.
    char dir[] = "/tmp/hxguestXXXXXX";
    check(mkdtemp(dir));
    std::vector<NamedProgram> startup;
    for (uint8_t i = 0; i < 2; i++) {
        const auto m = model(i, false, 3u << 20);
        const auto base = std::string(dir) + "/" + std::to_string(i);
        std::ofstream(base + ".hxfg", std::ios::binary)
            .write(reinterpret_cast<const char *>(m.image.data()), std::streamsize(m.image.size()));
        std::ofstream(base + ".bin", std::ios::binary)
            .write(reinterpret_cast<const char *>(m.constants.data()),
                   std::streamsize(m.constants.size()));
        startup.push_back({"g" + std::to_string(i),
                           load_tensor_program(base + ".hxfg", base + ".bin")});
    }
    SessionBackend fits({startup[0]}, artifacts, device(s));
    std::string why;
    try {
        SessionBackend(startup, artifacts, device(s));
    } catch (const std::exception &e) {
        why = e.what();
    }
    check(why.find("do not fit together") != std::string::npos);
    std::filesystem::remove_all(dir);
}

// The DSP may run one loader per start of the headset, and a restart always allows another.
void loader_record() {
    char dir[] = "/tmp/hxrecordXXXXXX";
    check(mkdtemp(dir));
    const std::filesystem::path file = std::filesystem::path(dir) / "cache/code-pages.json";
    const std::string firmware(64, 'f'), a(64, 'a'), b(64, 'b');
    const std::string entry = "\"" + firmware + ":0x87606000\": \"";
    const auto refused = [&](const std::string &loader, const std::string &boot,
                             const std::string &on = std::string(64, 'f')) {
        try {
            detail::record_loader(file, on, loader, boot);
        } catch (const std::exception &e) {
            check(std::string(e.what()).find("Restart the headset") != std::string::npos);
            return true;
        }
        return false;
    };
    const auto text = [&] {
        std::ifstream in(file);
        return std::string{std::istreambuf_iterator<char>(in), {}};
    };
    check(!refused(a, "1") && !refused(a, "1") && refused(b, "1") && !refused(a, "1"));
    check(!refused(b, "2") && refused(a, "2") && refused(a, "2") && !refused(a, "3"));
    check(!refused(b, "3", std::string(64, 'e')) && refused(b, "3")); // each firmware has its own
    check(text().find(entry + a + "\"") != std::string::npos);        // as older versions read it
    // An older version's record does not say when it was made.
    std::ofstream(file) << "{\n  " << entry << a << "\"\n}";
    check(refused(b, "4") && refused(b, "4") && !refused(a, "4") && !refused(b, "5"));
    std::ofstream(file) << "{\n  \"" << firmware; // damaged when the power went
    check(!refused(a, "6") && refused(b, "6"));
    std::filesystem::remove_all(dir);
}

void reference() {
    SessionBackend b({}, {}, open_reference_session);
    const auto slot = add(b, model(1, false, 128, 0, 3));
    const auto out = run(b, slot, 3, -2.f);
    const auto pos = run(b, slot, 3, 2.5f);
    float a[3], c[3];
    std::memcpy(a, out.at(0).data(), 12);
    std::memcpy(c, pos.at(0).data(), 12);
    check(out[0].size() == 12 && a[0] == 0 && a[2] == 0 && c[0] == 2.5f && c[2] == 2.5f);
}
} // namespace

int main() {
    try {
        slots();
        capacity();
        failures();
        saved_state();
        guest();
        loader_record();
        reference();
    } catch (const std::exception &e) {
        std::cerr << "test_session_backend: " << e.what() << '\n';
        return 1;
    }
    std::cout << "test_session_backend: ok\n";
}
