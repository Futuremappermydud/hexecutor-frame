// SPDX-License-Identifier: LGPL-3.0-or-later
// Run N short guest-mode turns on the Frame CDSP using qd_guest_probe.elf
// without pausing eyetracking or opening /dev/cdsp_mem.
// usage: hexecutor_guest_probe LOADER.elf GUEST_PROBE.elf [TURNS=50] [FLOATS=4096] [VTCM=1]
#include "detail.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace hexecutor;
using namespace hexecutor::detail;

int main(int argc, char **argv) {
    try {
        if (argc < 3) {
            std::cerr << "usage: hexecutor_guest_probe LOADER.elf GUEST_PROBE.elf [TURNS] [FLOATS] [VTCM=1]\n";
            return 2;
        }
        Artifacts artifacts;
        artifacts.loader = argv[1];
        const std::filesystem::path payload = argv[2];
        const int turns = argc > 3 ? std::atoi(argv[3]) : 50;
        const uint32_t count = argc > 4 ? uint32_t(std::strtoul(argv[4], nullptr, 10)) : 4096u;
        const bool use_vtcm = argc > 5 ? (std::atoi(argv[5]) != 0) : true;

        GuestTransport guest(artifacts, payload);
        uint8_t *arena = guest.arena();
        std::vector<float> input(count), output(count);
        std::vector<double> turn_ms, dsp_ms;
        int busy_count = 0;

        for (int r = 0; r < turns; r++) {
            for (uint32_t i = 0; i < count; i++)
                input[i] = float((r + 1) * 0.25 + double(i) * 0.125);
            uint32_t res_magic = 0, res_err = 0, res_ticks = 0, res_cycles = 0;
            auto timing = guest.run_turn(
                [&](uint32_t seq) {
                    std::memcpy(arena + 0x1000, input.data(), count * sizeof(float));
                    put<uint32_t>(arena, 0, 0x47535431u);
                    put<uint32_t>(arena, 4, seq);
                    put<uint32_t>(arena, 8, count);
                    put<uint32_t>(arena, 12, use_vtcm ? 1u : 0u);
                    put<uint32_t>(arena, 16, 0u);
                    put<uint32_t>(arena, 20, 0u);
                    __atomic_thread_fence(__ATOMIC_SEQ_CST);
                },
                [&]() {
                    res_magic = get<uint32_t>(arena, 16);
                    res_err = get<uint32_t>(arena, 20);
                    res_ticks = get<uint32_t>(arena, 24);
                    res_cycles = get<uint32_t>(arena, 28);
                    std::memcpy(output.data(), arena + 0x20000, count * sizeof(float));
                },
                {}, use_vtcm /* clear_featurenn_flag */);
            if (timing.busy) {
                busy_count++;
                continue;
            }
            require(res_magic == 0x47535452u && res_err == 0u, "guest result header mismatch");
            for (uint32_t i = 0; i < count; i++) {
                float expected = input[i] * 2.0f + 1.0f;
                if (std::fabs(output[i] - expected) > 1e-5f)
                    throw std::runtime_error("guest output mismatch at index " + std::to_string(i));
            }
            turn_ms.push_back(timing.turn_ms);
            dsp_ms.push_back(double(res_ticks) / 19200.0);
        }
        guest.close();

        auto pct = [](std::vector<double> v, double p) {
            if (v.empty())
                return 0.0;
            std::sort(v.begin(), v.end());
            return v[size_t(p * double(v.size() - 1))];
        };
        std::printf("guest_probe: ok  turns=%zu/%d busy=%d floats=%u vtcm=%d  "
                    "turn_ms p50=%.3f p95=%.3f max=%.3f  dsp_ms p50=%.3f max=%.3f\n",
                    turn_ms.size(), turns, busy_count, count, use_vtcm ? 1 : 0,
                    pct(turn_ms, 0.5), pct(turn_ms, 0.95), pct(turn_ms, 1.0),
                    pct(dsp_ms, 0.5), pct(dsp_ms, 1.0));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "hexecutor_guest_probe: " << e.what() << '\n';
        return 1;
    }
}
