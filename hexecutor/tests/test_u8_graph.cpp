// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer HXFG graphs (HX_CONV_U8) on the host: preflight, the CPU reference against an independent
// integer convolution and against real-valued arithmetic, guest-mode limits, and REGISTER, OPEN and
// SUBMIT over the broker socket. The DSP side is tests/test_tensor_u8_sim.c.
// usage: test_u8_graph HEXECUTORD   (the daemon is only started with --reference)
#include "hexecutor/broker.hpp"
#include "hexecutor/executor.hpp"
#include "tensor/graph.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
using namespace hexecutor;
extern "C" void nprg2_sha256(const void *, uint32_t, uint8_t[32]);
namespace {
#define check(b) \
    do { \
        if (!(b)) \
            throw std::runtime_error("check failed at line " + std::to_string(__LINE__)); \
    } while (0)
void refused(const std::function<void()> &f, const char *why, int line) {
    try {
        f();
    } catch (const std::exception &e) {
        if (std::string(e.what()).find(why) != std::string::npos)
            return;
        throw std::runtime_error("line " + std::to_string(line) + ": wrong refusal: " + e.what());
    }
    throw std::runtime_error("line " + std::to_string(line) + ": not refused: " + why);
}
#define check_refused(f, why) refused([&] { f; }, why, __LINE__)

uint32_t seed = 1;
uint32_t rnd(uint32_t n) {
    seed = seed * 1664525u + 1013904223u;
    return (seed >> 8) % n;
}
uint32_t pad32(uint32_t c) { return (c + 31u) & ~31u; }

struct Conv {
    uint32_t in, out, k, s, top, left;
    std::vector<int> w; // [out][in][k * k]
    std::vector<int32_t> bias;
    std::vector<uint32_t> word;
    uint32_t lo, hi, zero;
};
// Builds images the way a client does, from the contract in graph.h.
struct Builder {
    std::vector<HxTensor> tensors;
    std::vector<HxOp> ops;
    std::vector<uint32_t> inputs, outputs;
    Bytes constants;
    uint32_t arena = 0;
    uint32_t tensor(uint32_t h, uint32_t w, uint32_t c) {
        HxTensor t{};
        t.offset = arena;
        t.h = h, t.w = w, t.c = c, t.stride = c == 1 ? 1 : pad32(c);
        t.dtype = HX_DTYPE_UINT8;
        arena += hx_tensor_bytes(&t);
        tensors.push_back(t);
        return uint32_t(tensors.size() - 1);
    }
    uint32_t constant(const void *data, size_t bytes) {
        constants.resize((constants.size() + 127u) & ~size_t(127));
        const auto at = uint32_t(constants.size());
        const auto *p = static_cast<const uint8_t *>(data);
        constants.insert(constants.end(), p, p + bytes);
        return at;
    }
    uint32_t conv(uint32_t x, uint32_t out, const Conv &c) {
        const uint32_t groups = pad32(c.in) / 32, blocks = pad32(c.out) / 32, taps = c.k * c.k;
        Bytes w(size_t(blocks) * groups * taps * 1024);
        std::vector<uint32_t> table(blocks * 64, 15u << 10);
        for (uint32_t i = 0; i < blocks; i++)
            std::fill_n(table.begin() + i * 64 + 32, 32, 0u);
        for (uint32_t o = 0; o < c.out; o++) {
            for (uint32_t i = 0; i < c.in; i++)
                for (uint32_t t = 0; t < taps; t++)
                    w[((o / 32 * groups + i / 32) * taps + t) * 1024 + i % 32 / 4 * 128 + o % 32 * 4 + i % 4] =
                        uint8_t(int8_t(c.w[(o * c.in + i) * taps + t]));
            table[o / 32 * 64 + o % 32] = c.word[o];
            table[o / 32 * 64 + 32 + o % 32] = uint32_t(c.bias[o]);
        }
        HxOp op{};
        op.kind = HX_CONV_U8;
        op.x = x, op.y = op.z = HXFG_NONE, op.out = out;
        const uint32_t p[11] = {c.k, c.k, c.s, c.s, c.top, c.left, constant(w.data(), w.size()),
                                constant(table.data(), table.size() * 4), c.lo | c.hi << 8, c.zero, 0};
        std::memcpy(op.p, p, sizeof p);
        ops.push_back(op);
        return out;
    }
    Bytes image() const {
        HxHeader h{};
        h.magic = HXFG_MAGIC, h.version = 1;
        h.tensors = uint32_t(tensors.size()), h.ops = uint32_t(ops.size());
        h.inputs = uint32_t(inputs.size()), h.outputs = uint32_t(outputs.size());
        h.arena_bytes = arena, h.constant_bytes = uint32_t(constants.size());
        h.tensor_offset = 256, h.op_offset = 256 + h.tensors * 32, h.io_offset = h.op_offset + h.ops * 64;
        h.bytes = h.io_offset + (h.inputs + h.outputs) * 4;
        nprg2_sha256(constants.data(), uint32_t(constants.size()), h.constant_sha256);
        Bytes b(h.bytes);
        std::memcpy(b.data(), &h, 256);
        std::memcpy(b.data() + 256, tensors.data(), h.tensors * 32);
        std::memcpy(b.data() + h.op_offset, ops.data(), h.ops * 64);
        std::memcpy(b.data() + h.io_offset, inputs.data(), h.inputs * 4);
        std::memcpy(b.data() + h.io_offset + h.inputs * 4, outputs.data(), h.outputs * 4);
        return b;
    }
};
struct Directory {
    std::filesystem::path path;
    Directory() {
        char name[] = "/tmp/hexecutor-u8-XXXXXX";
        check(mkdtemp(name));
        path = name;
    }
    ~Directory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};
Program save(const Directory &d, const std::string &name, const Builder &b) {
    const auto write = [&](const char *ext, const Bytes &data) {
        std::ofstream f(d.path / (name + ext), std::ios::binary);
        f.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size()));
    };
    write(".hxfg", b.image());
    write(".bin", b.constants);
    return load_tensor_program(d.path / (name + ".hxfg"), d.path / (name + ".bin"));
}
uint32_t open(const Builder &b) {
    const auto image = b.image();
    Bytes arena(b.arena);
    HxGraph g{};
    uint32_t bad = 0;
    return hx_graph_open(&g, image.data(), uint32_t(image.size()), b.constants.data(),
                         uint32_t(b.constants.size()), arena.data(), uint32_t(arena.size()), &bad);
}

uint16_t half(float v) { // normal, positive
    int e;
    const float f = std::frexp(v, &e); // [0.5, 1)
    uint32_t m = uint32_t(std::lrint(f * 2048.f));
    if (m == 2048u)
        m = 1024u, e++;
    return uint16_t((uint32_t(e + 14) << 10) | (m & 1023u));
}
// A layer as a client has it: real scales and biases, zero points, and int8 weights.
struct Real {
    double s_in, s_w, s_out;
    int zp_in, zp_out;
};
Conv random_conv(uint32_t in, uint32_t out, uint32_t k, uint32_t s, uint32_t pad, bool relu, Real &r,
                 std::vector<double> &bias) {
    Conv c{in, out, k, s, pad, pad, {}, {}, {}, 0, 255, 0};
    r.s_in = 0.01 + rnd(100) / 5000.0, r.s_w = 0.001 + rnd(100) / 10000.0;
    r.zp_in = relu ? 0 : int(rnd(256)), r.zp_out = relu ? int(rnd(40)) : 128;
    r.s_out = r.s_in * r.s_w * std::sqrt(double(in * k * k)) * 80.0;
    if (relu)
        c.lo = uint32_t(r.zp_out);
    c.zero = uint32_t(r.zp_in);
    const uint16_t m = half(float(r.s_in * r.s_w / r.s_out * 512.0));
    const double multiplier = std::ldexp(1024.0 + (m & 1023), int(m >> 10) - 25);
    bias.resize(out);
    for (uint32_t o = 0; o < out; o++) {
        int64_t sum = 0;
        for (uint32_t i = 0; i < in * k * k; i++) {
            c.w.push_back(int(rnd(255)) - 127);
            sum += c.w.back();
        }
        bias[o] = (double(rnd(2000)) / 1000.0 - 1.0) * r.s_out * 60.0;
        c.word.push_back(m);
        c.bias.push_back(int32_t(std::llrint(bias[o] / (r.s_in * r.s_w) - double(r.zp_in) * double(sum) +
                                             r.zp_out * 512.0 / multiplier)));
    }
    return c;
}
void numeric_tests(const Directory &dir) {
    size_t compared = 0, exact = 0;
    for (uint32_t id = 0; id < 48; id++) {
        seed = id * 7919u + 3u;
        const uint32_t k = id % 6 == 5 ? 1 : 3, s = k == 3 ? 1 + id % 2 : 1, pad = k == 3 ? id / 2 % 2 : 0;
        const uint32_t h = 3 + rnd(14), w = 3 + rnd(14), in = id % 4 == 0 ? 1 : 1 + rnd(70), out = 1 + rnd(70);
        const uint32_t oh = (h + 2 * pad - k) / s + 1, ow = (w + 2 * pad - k) / s + 1;
        Real r;
        std::vector<double> bias;
        const Conv c = random_conv(in, out, k, s, pad, id % 3 != 0, r, bias);
        Builder b;
        const uint32_t x = b.tensor(h, w, in), y = b.tensor(oh, ow, out);
        b.conv(x, y, c);
        b.inputs = {x}, b.outputs = {y};
        const Program p = save(dir, "numeric", b);
        check(p.inputs[0].type == ScalarType::u8 && p.outputs[0].type == ScalarType::u8);
        check(p.inputs[0].bytes() == size_t(h) * w * in && p.outputs[0].bytes() == size_t(oh) * ow * out);
        Bytes codes(size_t(h) * w * in);
        for (auto &v : codes)
            v = uint8_t(rnd(256));
        TensorReference reference(p);
        const auto got = reference.run({{codes.data(), codes.size()}})[0];
        check(got.size() == size_t(oh) * ow * out);
        for (uint32_t oy = 0; oy < oh; oy++)
            for (uint32_t ox = 0; ox < ow; ox++)
                for (uint32_t o = 0; o < out; o++) {
                    int64_t acc = c.bias[o];
                    double real = bias[o];
                    for (uint32_t t = 0; t < k * k; t++)
                        for (uint32_t i = 0; i < in; i++) {
                            const int iy = int(oy * s + t / k) - int(pad), ix = int(ox * s + t % k) - int(pad);
                            const bool inside = iy >= 0 && ix >= 0 && iy < int(h) && ix < int(w);
                            const int code = inside ? codes[(size_t(iy) * w + size_t(ix)) * in + i] : r.zp_in;
                            const int weight = c.w[(o * in + i) * k * k + t];
                            acc += int64_t(code) * weight;
                            real += (code - r.zp_in) * r.s_in * weight * r.s_w;
                        }
                    const uint32_t word = c.word[o];
                    // out = clamp(((2q + 1) * M2 + 2^15) >> 16), with floor division spelled out.
                    const int64_t q = int64_t(std::floor(std::ldexp(double(acc), int(word >> 10) - 20)));
                    const int64_t v = int64_t(
                        std::floor((double(2 * q + 1) * double(2 * (1024 + (word & 1023))) + 32768.0) / 65536.0));
                    const int want = int(std::clamp<int64_t>(v, c.lo, c.hi));
                    const int code = got[(size_t(oy) * ow + ox) * out + o];
                    check(code == want);
                    // And within one code of the real-valued layer.
                    const double ideal = std::clamp(real / r.s_out + r.zp_out, double(c.lo), double(c.hi));
                    check(std::abs(code - ideal) <= 1.0);
                    exact += std::abs(code - ideal) <= 0.51;
                    compared++;
                }
    }
    check(exact > compared * 95 / 100);
}

Builder small() {
    Builder b;
    Real r;
    std::vector<double> bias;
    const uint32_t x = b.tensor(10, 12, 1), y = b.tensor(8, 10, 40), z = b.tensor(4, 5, 64);
    b.conv(x, y, random_conv(1, 40, 3, 1, 0, true, r, bias));
    b.conv(y, z, random_conv(40, 64, 3, 2, 1, true, r, bias));
    b.inputs = {x}, b.outputs = {z};
    return b;
}
void preflight_tests() {
    check(open(small()) == HX_OK);
    int number = 0;
    const auto rejects = [&number](const std::function<void(Builder &)> &change, uint32_t error) {
        number++;
        Builder b = small();
        change(b);
        const uint32_t got = open(b);
        if (got != error)
            throw std::runtime_error("preflight case " + std::to_string(number) + " returned " + std::to_string(got) + ", expected " +
                                     std::to_string(error));
    };
    using Change = std::pair<uint32_t, uint32_t>; // parameter, value
    for (const Change &change : std::vector<Change>{
             {0, 2}, {1, 1}, {2, 3}, {3, 1}, {4, 2}, {5, 2}, {8, 0x10000}, {8, 9 | 8 << 8}, {9, 256}, {10, 1}})
        rejects([&](Builder &b) { b.ops[1].p[change.first] = change.second; }, HX_SHAPE);
    // Constants out of range or misaligned.
    for (const uint32_t index : {6u, 7u}) {
        rejects([&](Builder &b) { b.ops[1].p[index] = uint32_t(b.constants.size() + 127) & ~127u; }, HX_SHAPE);
        rejects([&](Builder &b) { b.ops[1].p[index] += 4; }, HX_SHAPE);
    }
    // Multipliers outside the documented fields, and a bias that could overflow the accumulator.
    const auto table = [](Builder &b, uint32_t word, uint32_t value) {
        std::memcpy(b.constants.data() + b.ops[1].p[7] + word * 4, &value, 4);
    };
    for (const uint32_t bad : {0u, 21u << 10, 1u << 15 | 15u << 10, 1u << 23 | 15u << 10})
        rejects([&](Builder &b) { table(b, 31, bad); }, HX_SHAPE);
    const int32_t room = INT32_MAX - 9 * 64 * 32640;
    rejects([&](Builder &b) { table(b, 32, uint32_t(room)); }, HX_OK);
    rejects([&](Builder &b) { table(b, 32, uint32_t(room + 1)); }, HX_SHAPE);
    rejects([&](Builder &b) { table(b, 32, uint32_t(-room - 1)); }, HX_SHAPE);
    // An output whose last window would start past the input.
    rejects([](Builder &b) { b.ops[1].p[4] = 0, b.tensors[2].h = 5; }, HX_SHAPE);
    // Integer graphs are all uint8, stateless, and hold nothing but ConvU8 and channel Concat.
    rejects([](Builder &b) { b.tensors[2].dtype = HX_DTYPE_FLOAT32; }, HX_SHAPE);
    rejects([](Builder &b) { b.tensors[1].flags = HX_TENSOR_PERSISTENT; }, HX_SHAPE);
    rejects([](Builder &b) { b.tensors[0].dtype = b.tensors[1].dtype = b.tensors[2].dtype = HX_DTYPE_INT32; },
            HX_SHAPE);
    rejects(
        [](Builder &b) {
            b.ops[1] = {};
            b.ops[1].kind = HX_ADD;
            b.ops[1].x = b.ops[1].y = 1, b.ops[1].z = HXFG_NONE, b.ops[1].out = 2;
            b.tensors[2] = b.tensors[1];
            b.tensors[2].offset = b.arena;
            b.arena += hx_tensor_bytes(&b.tensors[2]);
        },
        HX_SHAPE);
    // The arena and one operator's workspace share the 7 MiB below eye tracking's VTCM.
    Builder b = small();
    // 9 taps x 2 input groups x 2 output groups of weights, a table, 18 windows, 2 results, completion.
    b.arena = HX_U8_VTCM_BYTES - (36 * 1024 + 2048 + 20 * 2048 + 2048);
    check(open(b) == HX_OK);
    b.arena += 128;
    check(open(b) == HX_RANGE);
}
void concat_test(const Directory &dir) {
    Builder b;
    const uint32_t x = b.tensor(3, 5, 32), y = b.tensor(3, 5, 40), z = b.tensor(3, 5, 72);
    HxOp op{};
    op.kind = HX_CONCAT, op.x = x, op.y = y, op.z = HXFG_NONE, op.out = z, op.p[0] = 2;
    b.ops = {op};
    b.inputs = {x, y}, b.outputs = {z};
    b.constants.resize(128);
    Bytes in0(3 * 5 * 32), in1(3 * 5 * 40);
    for (auto *v : {&in0, &in1})
        for (auto &e : *v)
            e = uint8_t(rnd(256));
    TensorReference reference(save(dir, "concat", b));
    const auto out = reference.run({{in0.data(), in0.size()}, {in1.data(), in1.size()}})[0];
    for (uint32_t i = 0; i < 15; i++)
        check(!std::memcmp(&out[i * 72], &in0[i * 32], 32) && !std::memcmp(&out[i * 72 + 32], &in1[i * 40], 40));
    b.ops[0].p[0] = 0;
    check(open(b) == HX_SHAPE);
}

// EVPR's backbone shapes with random weights: four one-channel views through seven shared convolutions.
Builder backbone() {
    const uint32_t out[7] = {32, 64, 64, 128, 128, 256, 256}, stride[7] = {1, 2, 1, 2, 1, 2, 1};
    Builder b;
    std::vector<Conv> layers;
    for (uint32_t l = 0; l < 7; l++) {
        Real r;
        std::vector<double> bias;
        layers.push_back(random_conv(l ? out[l - 1] : 1, out[l], 3, stride[l], l ? 1 : 0, true, r, bias));
    }
    std::vector<std::pair<uint32_t, uint32_t>> places(7);
    for (uint32_t v = 0; v < 4; v++)
        b.inputs.push_back(b.tensor(130, 162, 1));
    uint32_t peak = 0;
    std::vector<uint32_t> ends;
    for (uint32_t v = 0; v < 4; v++) // outputs first, then the views' activations reuse one region
        ends.push_back(b.tensor(16, 20, 256));
    const uint32_t reuse = b.arena;
    for (uint32_t v = 0; v < 4; v++) {
        uint32_t x = b.inputs[v], h = 130, w = 162;
        b.arena = reuse;
        for (uint32_t l = 0; l < 7; l++) {
            const uint32_t pad = l ? 1 : 0;
            h = (h + 2 * pad - 3) / stride[l] + 1, w = (w + 2 * pad - 3) / stride[l] + 1;
            const uint32_t y = l == 6 ? ends[v] : b.tensor(h, w, out[l]);
            if (v == 0) {
                b.conv(x, y, layers[l]);
                places[l] = {b.ops.back().p[6], b.ops.back().p[7]};
            } else { // every view shares the first one's weights
                HxOp op = b.ops[l];
                op.x = x, op.out = y;
                b.ops.push_back(op);
            }
            x = y;
        }
        peak = std::max(peak, b.arena);
    }
    b.arena = peak;
    b.outputs = ends;
    return b;
}
void guest_limit_tests(const Directory &dir) {
    const Program evpr = save(dir, "evpr", backbone()), tiny = save(dir, "tiny", small());
    const size_t one = check_guest_programs({evpr});
    check(one < guest_pool_bytes / 3 && one > 1u << 20);
    check(check_guest_programs({evpr, tiny}) > one);
    check_refused(check_guest_programs({evpr, evpr, evpr, evpr}), "exceed the 5.34 MiB shared DMA window");
    Builder arena = small();
    arena.arena = guest_vtcm_bytes;
    check_guest_programs({save(dir, "arena", arena)});
    arena.arena += 128;
    check_refused(check_guest_programs({save(dir, "arena", arena)}), "6 MiB eye-safe limit");
    // Just above the pool on constants alone.
    Builder pool = small();
    pool.constants.resize(guest_pool_bytes);
    check_refused(check_guest_programs({save(dir, "pool", pool)}), "5.34 MiB shared DMA window");
}

struct GuestFake : broker::Backend {
    Directory dir;
    std::vector<Program> programs;
    std::vector<std::unique_ptr<TensorReference>> references;
    std::vector<broker::GraphInfo> graphs() const override {
        std::vector<broker::GraphInfo> out;
        for (size_t i = 0; i < programs.size(); i++)
            out.push_back(info(i));
        return out;
    }
    broker::GraphInfo info(size_t i) const {
        broker::GraphInfo g;
        g.name = "app-" + std::to_string(i);
        for (const auto &t : programs[i].inputs)
            g.input_bytes.push_back(t.bytes());
        for (const auto &t : programs[i].outputs)
            g.output_bytes.push_back(t.bytes());
        return g;
    }
    broker::Mode mode() const override { return broker::Mode::guest; }
    broker::GraphInfo register_graph(const Bytes &image, const Bytes &constants) override {
        const auto base = dir.path / std::to_string(programs.size());
        const std::string paths[2] = {base.string() + ".hxfg", base.string() + ".bin"};
        const Bytes *data[2] = {&image, &constants};
        for (int i = 0; i < 2; i++) {
            std::ofstream f(paths[i], std::ios::binary);
            f.write(reinterpret_cast<const char *>(data[i]->data()), std::streamsize(data[i]->size()));
        }
        auto all = programs;
        all.push_back(load_tensor_program(paths[0], paths[1]));
        check_guest_programs(all);
        references.push_back(std::make_unique<TensorReference>(all.back()));
        programs = std::move(all);
        return info(programs.size() - 1);
    }
    std::vector<Bytes> run(size_t graph, const std::vector<Buffer> &in, double &dsp_ms) override {
        dsp_ms = 0;
        return references.at(graph)->run(in);
    }
};
// What a client does, against any server; the graphs' outputs must match a local reference.
void client_test(const std::filesystem::path &socket, broker::Mode mode, bool guest_limits,
                 const Directory &dir) {
    broker::Client client(socket);
    check(client.status().mode == mode);
    const Builder graph = small();
    const std::string name = client.register_graph(graph.image(), graph.constants);
    broker::StreamSpec spec;
    spec.graph = name;
    const auto stream = client.open(spec);
    Bytes in(10 * 12);
    for (int round = 0; round < 3; round++) {
        for (auto &v : in)
            v = uint8_t(rnd(256));
        TensorReference reference(save(dir, "client", graph));
        const auto want = reference.run({{in.data(), in.size()}});
        const auto got = client.run(stream, {{in.data(), in.size()}});
        check(got.size() == 1 && got[0].size() == 4 * 5 * 64 && got == want);
    }
    // One byte per element: a float-sized buffer is refused, and the connection's graph still runs.
    Bytes wide(in.size() * 4);
    bool wrong = false;
    try {
        broker::Client other(socket);
        const auto id = other.register_graph(graph.image(), graph.constants);
        broker::StreamSpec s;
        s.graph = id;
        const auto st = other.open(s);
        other.run(st, {{wide.data(), wide.size()}});
    } catch (const std::exception &) {
        wrong = true;
    }
    check(wrong);
    Builder bad = small();
    bad.ops[1].p[2] = 3;
    check_refused(broker::Client(socket).register_graph(bad.image(), bad.constants), "");
    Builder large = small();
    large.constants.resize(guest_pool_bytes);
    if (guest_limits)
        check_refused(broker::Client(socket).register_graph(large.image(), large.constants), "5.34 MiB");
    else
        broker::Client(socket).register_graph(large.image(), large.constants);
    check(client.run(stream, {{in.data(), in.size()}}).size() == 1);
}
void broker_tests(const Directory &dir) {
    broker::ServerOptions options;
    options.socket = dir.path / "guest.sock";
    broker::Server server(std::make_unique<GuestFake>(), options);
    server.start();
    client_test(options.socket, broker::Mode::guest, true, dir);
    server.stop();
}
void daemon_test(const char *daemon, bool guest, const Directory &dir) {
    const auto socket = dir.path / (guest ? "daemon-guest.sock" : "daemon.sock");
    const pid_t child = fork();
    check(child >= 0);
    if (!child) {
        execl(daemon, daemon, "--socket", socket.c_str(), "--reference", guest ? "--guest" : nullptr, nullptr);
        _exit(127);
    }
    std::string error;
    try {
        for (int i = 0; !std::filesystem::exists(socket); i++) {
            check(i < 500 && waitpid(child, nullptr, WNOHANG) == 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        client_test(socket, broker::Mode::reference, guest, dir);
    } catch (const std::exception &e) {
        error = e.what();
    }
    kill(child, SIGTERM);
    int status = 0;
    waitpid(child, &status, 0);
    if (!error.empty())
        throw std::runtime_error(std::string(daemon) + ": " + error);
}
} // namespace
int main(int argc, char **argv) {
    try {
        Directory dir;
        preflight_tests();
        numeric_tests(dir);
        concat_test(dir);
        guest_limit_tests(dir);
        broker_tests(dir);
        check(argc == 2);
        daemon_test(argv[1], true, dir);
        daemon_test(argv[1], false, dir);
    } catch (const std::exception &e) {
        std::cerr << "test_u8_graph: " << e.what() << '\n';
        return 1;
    }
    std::cout << "uint8 convolution preflight, reference, guest limits and broker passed\n";
}
