// XR_EXT_hand_tracking -> transparent OpenXR layer (smooth hand mesh or skeleton).
//
// Since 2026-11-30 the stereo NIR capture stream, CDSP/ONNX Runtime inference, tracking and display-time prediction
// run in the SteamVR driver frame_nir_hands (src/steamvr_nir_hands_driver.cpp, src/nir_hand_engine.cpp). This viewer
// reads the hands back through OpenXR like any other application and draws them at the predicted display time.
#include "aux_button.hpp"
#include "hand_viewer_xr.hpp"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>
#include <time.h>
#include <vector>

namespace {
volatile std::sig_atomic_t interrupted = 0;
volatile std::sig_atomic_t mesh_toggle_signal = 0;
void interrupt(int) { interrupted = 1; }
void on_toggle_signal(int) { mesh_toggle_signal = 1; }
uint64_t monotonic_ns() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}
// Former viewer options that now configure the driver.
bool moved_to_driver(const std::string& a) {
    static const char* const moved[] = {
        "--models", "--qnn16-dir", "--hybrid", "--async-detect", "--no-tentative-when-full", "--head-frame-smoothing",
        "--no-gate", "--old-tracker", "--npu-budget", "--fallback-threads", "--loader", "--engine", "--bootstrap",
        "--chunk-probe", "--max-wake-seconds", "--xrservice", "--device-config", "--threads", "--output",
        "--heatmap-weight", "--exposure-offset-ms", "--no-defer-detector", "--predict-reproj", "--no-predict-reproj",
        "--predict-max-ms", "--predict-smooth-ms", "--latch-wait-ms", "--early-latch", "--timing-every",
        "--cpu-detector-threads", "--prefer-fresh-pairs"};
    for (const char* m : moved) if (a == m) return true;
    return false;
}
}  // namespace

int main(int argc, char** argv) {
    int seconds = 0;
    double refresh_hz = 120, report_seconds = 10, latch_delay_ms = 0;
    bool render_hidden = false, finger_collision = true;
    HandRenderMode active_mode = HandRenderMode::SmoothMesh;
    std::string mesh_dir;
    double mesh_alpha = 0.28, outline_alpha = 0.85, outline_width_mm = 1.2;
    frame_input::AuxButtonConfig aux_cfg;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto value = [&]() -> std::string { if (++i >= argc) throw std::runtime_error("missing value for " + a); return argv[i]; };
            if (a == "--seconds") seconds = std::stoi(value());
            else if (a == "--refresh-rate") refresh_hz = std::stod(value());
            else if (a == "--render-hidden") render_hidden = true;
            else if (a == "--report-seconds") report_seconds = std::stod(value());
            else if (a == "--latch-delay-ms") latch_delay_ms = std::stod(value());
            else if (a == "--mesh") {
                const std::string m = value();
                if (m == "smooth") active_mode = HandRenderMode::SmoothMesh;
                else if (m == "skeleton") active_mode = HandRenderMode::Skeleton;
                else throw std::runtime_error("--mesh must be smooth or skeleton");
            }
            else if (a == "--mano-dir" || a == "--hand-mesh-dir") mesh_dir = value();
            else if (a == "--finger-collision") finger_collision = true;
            else if (a == "--no-finger-collision") finger_collision = false;
            else if (a == "--mesh-alpha") mesh_alpha = std::stod(value());
            else if (a == "--outline-alpha") outline_alpha = std::stod(value());
            else if (a == "--outline-width-mm") outline_width_mm = std::stod(value());
            else if (a == "--aux-button-device") aux_cfg.device_path = value();
            else if (a == "--aux-button-code") {
                const int code = std::stoi(value());
                if (code < 0 || code > 0xffff) throw std::runtime_error("--aux-button-code must be 0..65535");
                aux_cfg.key_code = uint16_t(code);
            }
            else if (a == "--no-aux-button") aux_cfg.enabled = false;
            else if (a == "--help") {
                std::cout << "frame_nir_hand_viewer [--seconds N] [--refresh-rate HZ (120, 0 = runtime's)] [--render-hidden] [--report-seconds S (10, 0 = off)]\n"
                             "  [--latch-delay-ms MS (0): sleep after xrWaitFrame before taking views and hands]\n"
                             "  [--mesh smooth|skeleton (smooth)] [--hand-mesh-dir DIR | --mano-dir DIR] [--finger-collision (default) | --no-finger-collision]\n"
                             "  [--mesh-alpha 0..1 (0.28)] [--outline-alpha 0..1 (0.85)] [--outline-width-mm 0..5 (1.2)]\n"
                             "  [--aux-button-device PATH] [--aux-button-code N (353=KEY_SELECT)] [--no-aux-button]\n"
                             "Hands come from XR_EXT_hand_tracking. NIR tracking runs in the SteamVR driver frame_nir_hands; its options\n"
                             "(models, CDSP artifacts, tracker and prediction flags) live in ~/.config/frame-nir-hands/driver.args.\n";
                return 0;
            }
            else if (moved_to_driver(a))
                throw std::runtime_error(a + " now configures the SteamVR driver: put it in ~/.config/frame-nir-hands/driver.args "
                                             "(scripts/install_nir_hand_driver.sh) and restart SteamVR");
            else throw std::runtime_error("unknown option " + a);
        }
        if (seconds < 0 || !(refresh_hz >= 0 && refresh_hz <= 240) || !(report_seconds >= 0))
            throw std::runtime_error("invalid --seconds, --refresh-rate (0-240) or --report-seconds");
        if (!(mesh_alpha >= 0 && mesh_alpha <= 1) || !(outline_alpha >= 0 && outline_alpha <= 1) ||
            !(outline_width_mm >= 0 && outline_width_mm <= 5))
            throw std::runtime_error("invalid --mesh-alpha (0-1), --outline-alpha (0-1) or --outline-width-mm (0-5)");
        std::signal(SIGINT, interrupt); std::signal(SIGTERM, interrupt); std::signal(SIGHUP, interrupt);
        std::signal(SIGUSR1, on_toggle_signal);
        // Ctrl-C also ends a `| tee` reading stdout; the next log line must not kill the viewer.
        std::signal(SIGPIPE, SIG_IGN);

        HandViewerXr viewer;
        viewer.requestRefreshRate(float(refresh_hz));
        viewer.renderWhenHidden(render_hidden);
        if (!(latch_delay_ms >= 0 && latch_delay_ms <= 20)) throw std::runtime_error("invalid --latch-delay-ms (0-20)");
        viewer.setLatchDelay(latch_delay_ms);
        viewer.enableHandTracking(true);
        if (!mesh_dir.empty()) {
            viewer.loadManoMeshes(mesh_dir);
        } else {
            namespace fs = std::filesystem;
            for (const fs::path& candidate : {fs::path("models") / "hand-mesh", fs::path("models") / "mano"}) {
                if (fs::is_regular_file(candidate / "hand_left.hmesh") || fs::is_regular_file(candidate / "hand_right.hmesh") ||
                    fs::is_regular_file(candidate / "mano_left.hmesh") || fs::is_regular_file(candidate / "mano_right.hmesh")) {
                    viewer.loadManoMeshes(candidate.string());
                    break;
                }
            }
        }
        viewer.initialize();
        if (!viewer.handTrackingSupported())
            throw std::runtime_error("the OpenXR runtime offers no hand tracking; install the frame_nir_hands SteamVR driver "
                                     "(scripts/install_nir_hand_driver.sh) and restart SteamVR");
        if (active_mode == HandRenderMode::SmoothMesh && !viewer.smoothMeshAvailable()) {
            std::cerr << "[viewer] smooth mesh shaders missing; starting in skeleton mode\n";
            active_mode = HandRenderMode::Skeleton;
        }
        frame_input::AuxButtonMonitor aux_button(aux_cfg);

        const uint64_t started = monotonic_ns();
        uint64_t hud_until_ns = 0;
        auto poll_mode_toggle = [&](uint64_t now_ns) {
            bool toggled = aux_button.pollToggle(now_ns);
            if (mesh_toggle_signal) { mesh_toggle_signal = 0; toggled = true; }
            if (!toggled) return;
            if (active_mode == HandRenderMode::Skeleton && viewer.smoothMeshAvailable()) active_mode = HandRenderMode::SmoothMesh;
            else active_mode = HandRenderMode::Skeleton;
            hud_until_ns = now_ns + 1500000000ull;
            std::cout << "[viewer] mesh mode -> " << (active_mode == HandRenderMode::SmoothMesh ? "smooth" : "skeleton") << '\n' << std::flush;
        };
        struct Window { uint64_t frames = 0, late = 0, left = 0, right = 0, first_ns = 0; std::vector<double> latch_ms, submit_ms; } window;
        window.first_ns = started;
        HandScene presented;
        int located[2] = {0, 0};
        // Runs inside render() after xrWaitFrame and the swapchain waits: hands are located at this frame's
        // predicted display time, where the driver has already predicted them.
        const HandViewerXr::SceneSource source = [&](const XrFrameTiming& timing) -> const HandScene& {
            const uint64_t now_ns = monotonic_ns();
            poll_mode_toggle(now_ns);
            presented = HandScene{};
            presented.local_space = true;
            viewer.locateHands(timing.display_xr_time, presented.hands);
            located[0] = located[1] = 0;
            for (auto& hand : presented.hands) {
                ++located[hand.right ? 1 : 0];
                hand.radii.fill(0);  // draw with the viewer's joint sizes, not the runtime's radii
            }
            presented.render_mode = active_mode;
            presented.finger_collision = finger_collision;
            presented.mesh_fill_alpha = float(mesh_alpha);
            presented.mesh_outline_alpha = float(outline_alpha);
            presented.mesh_outline_width_m = float(outline_width_mm * 1e-3);
            if (now_ns < hud_until_ns) {
                presented.hud[0] = "HAND MESH";
                presented.hud[1] = active_mode == HandRenderMode::SmoothMesh ? "SMOOTH TRANSLUCENT" : "SKELETAL";
                presented.hud[2] = active_mode == HandRenderMode::SmoothMesh
                                       ? (finger_collision ? "FINGER COLLISION ON" : "FINGER COLLISION OFF")
                                       : "PRESS AUX TO SWITCH";
            }
            return presented;
        };
        uint64_t last_display = 0, last_period = 0;
        while (!interrupted && viewer.pollEvents()) {
            const uint64_t now = monotonic_ns();
            if (seconds && now - started >= uint64_t(seconds) * 1000000000ull) break;
            poll_mode_toggle(now);
            const XrFrameTiming frame = viewer.render(source);
            if (frame.display_ns && frame.period_ns) {
                last_period = frame.period_ns;
                // Consecutive predicted display times more than a period apart: frames the runtime dropped.
                if (last_display && frame.display_ns > last_display + frame.period_ns * 3 / 2)
                    window.late += (frame.display_ns - last_display + frame.period_ns / 2) / frame.period_ns - 1;
                last_display = frame.display_ns;
            }
            if (!frame.latch_ns) continue;
            ++window.frames;
            if (frame.display_ns > frame.latch_ns) window.latch_ms.push_back(double(frame.display_ns - frame.latch_ns) * 1e-6);
            if (frame.submit_ns > frame.wait_ns) window.submit_ms.push_back(double(frame.submit_ns - frame.wait_ns) * 1e-6);
            window.left += located[0] > 0;
            window.right += located[1] > 0;
            if (report_seconds > 0 && double(now - window.first_ns) * 1e-9 >= report_seconds && window.frames) {
                double hz = viewer.refreshRate();
                if (!(hz > 0) && last_period) hz = 1e9 / double(last_period);
                char line[200];
                std::snprintf(line, sizeof line, "[display] %llu frames, %.0f Hz, %llu late | hands located: left %.0f%%, right %.0f%%",
                              (unsigned long long)window.frames, hz, (unsigned long long)window.late,
                              100.0 * double(window.left) / double(window.frames), 100.0 * double(window.right) / double(window.frames));
                auto p50 = [](std::vector<double> v) { if (v.empty()) return 0.0; std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
                std::cout << line << " | latch->display p50 " << p50(window.latch_ms) << " ms, wait->submit p50 "
                          << p50(window.submit_ms) << " ms\n" << std::flush;
                window = Window{};
                window.first_ns = now;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
