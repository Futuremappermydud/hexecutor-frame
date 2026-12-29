// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Small HXFG models for the tests of the daemon's backend.
#include "hexecutor/executor.hpp"
#include "tensor/graph.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace hexecutor::test {
#define check(b)                                                                                   \
    do {                                                                                           \
        if (!(b))                                                                                  \
            throw std::runtime_error("check failed at line " + std::to_string(__LINE__) + ": " #b); \
    } while (0)

struct Model {
    Bytes image, constants;
};
// ReLU over `channels` floats. With `state`, a first operation also writes a saved 4-row cache.
inline Model model(uint8_t seed, bool state = false, size_t constant_bytes = 128, uint32_t arena = 0,
            uint32_t channels = 32) {
    Model m;
    m.constants.assign(constant_bytes, seed);
    const uint32_t row = ((channels + 31) & ~31u) * 4;
    std::vector<HxTensor> tensors{{0, 1, 1, channels, row / 4, {{0, 0, 0}}},
                                  {row, 1, 1, channels, row / 4, {{0, 0, 0}}}};
    std::vector<HxOp> ops;
    HxOp op{};
    op.y = op.z = HXFG_NONE;
    if (state) {
        tensors.push_back({0, 4, 1, channels, row / 4, {{HX_TENSOR_PERSISTENT, 77, 0}}});
        op.kind = HX_KV_WRITE;
        op.x = 0;
        op.out = 2;
        ops.push_back(op);
    }
    op.kind = HX_ACT;
    op.x = 0;
    op.out = 1;
    op.p[0] = HX_ACT_RELU;
    ops.push_back(op);
    HxHeader h{};
    h.magic = HXFG_MAGIC;
    h.version = HXFG_VERSION;
    h.tensors = uint32_t(tensors.size());
    h.ops = uint32_t(ops.size());
    h.inputs = h.outputs = 1;
    h.arena_bytes = std::max(arena, 2 * row);
    h.constant_bytes = uint32_t(constant_bytes);
    h.tensor_offset = 256;
    h.op_offset = h.tensor_offset + h.tensors * uint32_t(sizeof(HxTensor));
    h.io_offset = h.op_offset + h.ops * uint32_t(sizeof(HxOp));
    h.bytes = h.io_offset + 8;
    const auto hex = sha256(m.constants);
    for (size_t i = 0; i < 32; i++)
        h.constant_sha256[i] = uint8_t(std::stoul(hex.substr(i * 2, 2), nullptr, 16));
    m.image.resize(h.bytes);
    std::memcpy(m.image.data(), &h, sizeof h);
    std::memcpy(m.image.data() + h.tensor_offset, tensors.data(), tensors.size() * sizeof(HxTensor));
    std::memcpy(m.image.data() + h.op_offset, ops.data(), ops.size() * sizeof(HxOp));
    const uint32_t io[2] = {0, 1};
    std::memcpy(m.image.data() + h.io_offset, io, sizeof io);
    return m;
}
} // namespace hexecutor::test
