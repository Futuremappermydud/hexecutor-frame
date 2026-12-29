// SPDX-License-Identifier: LGPL-3.0-or-later
// hexecutord: the CDSP broker daemon (docs/hexecutor/broker.md, phase 1).
// One process owns the device session; clients submit tensor-graph jobs over a
// Unix socket. The optional stock-job adapter also uses this socket; it keeps
// the session warm and yields to stock firmware for requests it does not serve.
#include "detail.hpp"
#include "hexecutor/version.h"
#include "hexecutor/xrservice_featurenn.hpp"
#include "session_backend.hpp"
#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <pthread.h>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

using namespace hexecutor;

namespace {
// Long wakes are only safe while XRService keeps controller FeatureNN off the
// CDSP (docs/hexecutor/operations.md). Require the setting, and require that
// the running XRService started after the settings file was last written.
const char *const xrservice_settings =
    "/home/steamos/.config/openvr/config/cv/xrservice/XRServiceSettings.json";
bool xrservice_guard(std::string &why) {
    std::ifstream f(xrservice_settings);
    if (!f) {
        why = "cannot read " + std::string(xrservice_settings);
        return false;
    }
    std::stringstream text;
    text << f.rdbuf();
    static const std::regex off(R"re("FeatureNN"\s*:\s*\{[^}]*"enableForLogic"\s*:\s*false)re");
    if (!std::regex_search(text.str(), off)) {
        why = "controller FeatureNN is not disabled (FeatureNN.enableForLogic)";
        return false;
    }
    struct stat settings {};
    stat(xrservice_settings, &settings);
    bool found = false;
    if (DIR *d = opendir("/proc")) {
        while (dirent *e = readdir(d)) {
            std::string pid = e->d_name;
            if (pid.find_first_not_of("0123456789") != std::string::npos)
                continue;
            std::ifstream cmd("/proc/" + pid + "/cmdline");
            std::string arg0;
            std::getline(cmd, arg0, '\0');
            if (arg0 != "XRService" && arg0.size() < 10)
                continue;
            if (arg0.compare(arg0.size() - 9, 9, "XRService") != 0)
                continue;
            found = true;
            struct stat proc {};
            if (stat(("/proc/" + pid).c_str(), &proc) == 0 &&
                proc.st_mtime < settings.st_mtime) {
                why = "XRService started before its settings were last written";
                closedir(d);
                return false;
            }
        }
        closedir(d);
    }
    if (!found) {
        why = "XRService is not running";
        return false;
    }
    return true;
}

// Follows XRService's journal. Any CDSP activity, or an XRService restart (which
// re-reads its settings), trips the broker back to safe behaviour.
void watch_xrservice(std::atomic<bool> &stop, const std::function<void(const std::string &)> &trip) {
    FILE *p = popen("exec journalctl -f -n 0 -o cat -t XRService 2>/dev/null", "r");
    if (!p) {
        trip("cannot follow the XRService journal");
        return;
    }
    char line[4096];
    while (!stop && fgets(line, sizeof line, p)) {
        std::string l(line);
        if (l.find("cDSP") != std::string::npos || l.find("CDSP") != std::string::npos ||
            l.find("XRService logging to") != std::string::npos) {
            while (!l.empty() && (l.back() == '\n' || l.back() == '\r'))
                l.pop_back();
            trip(l);
            break;
        }
    }
    pclose(p);
}

[[noreturn]] void usage(int code) {
    std::cerr
        << "usage: hexecutord --socket PATH --loader ELF --engine ELF --bootstrap ELF\n"
           "         --chunk-probe ELF [--graph NAME=IMAGE.hxfg,CONSTANTS.bin ...]\n"
           "         [--qnn16-graph NAME=PROGRAM.q16p,CONSTANTS.q16c ...] (Q16P-only session)\n"
           "         [--xrservice-featurenn GRAPH]  (serve the built-in XRService stereoFeatureNN job 8)\n"
           "         [--xrservice-stereofeaturenn GRAPH]  (alias for --xrservice-featurenn)\n"
           "         [--xrservice-gazenet GRAPH]  (serve stock Gazenet image evaluation)\n"
           "         [--xrservice-gazenet-vector GRAPH]  (serve stock Gazenet float vectors)\n"
           "         [--idle-close-ms 2000] [--utilization 0.7] [--max-wake-seconds 1]\n"
           "         [--guest]  (short turns beside Valve's own DSP work: eye tracking stays on, no\n"
           "                     kernel module or --chunk-probe; HXFG graphs only)\n"
           "         [--long-wake SECONDS]  (without the adapter, only if XRService keeps\n"
           "                                 FeatureNN off the CDSP; journal tripwire armed)\n"
           "         [--precise] [--f32]\n"
           "   or: hexecutord --socket PATH --reference [--guest] [--graph ...]  (portable CPU reference,\n"
           "         no device; --guest applies guest mode's size limits)\n"
           "   or: hexecutord --version\n";
    std::exit(code);
}
double positive(const std::string &v, const char *what) {
    size_t n = 0;
    double x = std::stod(v, &n);
    if (n != v.size() || !(x > 0))
        throw std::runtime_error(std::string("invalid ") + what + ": " + v);
    return x;
}
} // namespace

int main(int argc, char **argv) {
    try {
        broker::ServerOptions options;
        Artifacts artifacts;
        std::vector<NamedProgram> graphs;
        xrservice::AdapterOptions adapter_options;
        double long_wake = 0;
        bool reference = false;
        for (int i = 1; i < argc; i++) {
            std::string arg = argv[i];
            auto value = [&]() -> std::string {
                if (++i >= argc)
                    throw std::runtime_error("missing value for " + arg);
                return argv[i];
            };
            if (arg == "--socket")
                options.socket = value();
            else if (arg == "--loader")
                artifacts.loader = value();
            else if (arg == "--engine")
                artifacts.engine = value();
            else if (arg == "--bootstrap")
                artifacts.bootstrap = value();
            else if (arg == "--chunk-probe")
                artifacts.chunk_probe = value();
            else if (arg == "--graph" || arg == "--qnn16-graph") {
                auto v = value();
                auto eq = v.find('='), comma = v.find(',', eq);
                if (eq == std::string::npos || comma == std::string::npos || eq == 0)
                    throw std::runtime_error(arg + " expects NAME=IMAGE,CONSTANTS");
                auto name = v.substr(0, eq);
                for (auto &g : graphs)
                    if (g.name == name)
                        throw std::runtime_error("duplicate graph name " + name);
                const auto image = v.substr(eq + 1, comma - eq - 1);
                const auto constants = v.substr(comma + 1);
                const bool qnn16 = arg == "--qnn16-graph";
                const auto backend = qnn16 ? hexecutor::Backend::qnn16_f16 : hexecutor::Backend::tensor_f32;
                if (!graphs.empty() && graphs.front().program.backend != backend)
                    throw std::runtime_error("cannot mix Q16P and HXFG startup graphs");
                auto program = qnn16 ? load_qnn16_program(image, constants)
                                     : load_tensor_program(image, constants);
                graphs.push_back({name, std::move(program)});
            } else if (arg == "--xrservice-featurenn" ||
                       arg == "--xrservice-stereofeaturenn" ||
                       arg == "--xrservice-stereo-featurenn")
                adapter_options.featurenn_graph = value();
            else if (arg == "--xrservice-gazenet")
                adapter_options.gazenet_graph = value();
            else if (arg == "--xrservice-gazenet-vector")
                adapter_options.gazenet_vector_graph = value();
            else if (arg == "--idle-close-ms")
                options.idle_close_ms = positive(value(), "idle close");
            else if (arg == "--utilization")
                options.utilization_limit = positive(value(), "utilization limit");
            else if (arg == "--max-wake-seconds")
                artifacts.max_wake_seconds = positive(value(), "wake limit");
            else if (arg == "--long-wake")
                long_wake = positive(value(), "long wake");
            else if (arg == "--precise")
                artifacts.tensor_hmx = false;
            else if (arg == "--f32")
                artifacts.tensor_fp16 = false;
            else if (arg == "--guest")
                artifacts.guest_mode = true;
            else if (arg == "--reference")
                reference = true;
            else if (arg == "--help")
                usage(0);
            else if (arg == "--version") {
                std::cout << "hexecutord " HX_VERSION_STRING "\n";
                return 0;
            }
            else
                throw std::runtime_error("unknown option " + arg);
        }
        if (options.socket.empty() ||
            (!reference && (artifacts.loader.empty() || artifacts.engine.empty() ||
                            artifacts.bootstrap.empty() ||
                            (artifacts.chunk_probe.empty() && !artifacts.guest_mode))))
            usage(2);
        if (graphs.size() > SessionBackend::max_slots)
            throw std::runtime_error("at most eight graphs share one tensor session");
        auto require_registered = [&](const std::string &name, const char *what) {
            if (!name.empty() && std::none_of(graphs.begin(), graphs.end(),
                                              [&](const NamedProgram &g) { return g.name == name; }))
                throw std::runtime_error(std::string(what) + " graph is not registered");
        };
        require_registered(adapter_options.featurenn_graph, "XRService stereoFeatureNN");
        if (!adapter_options.featurenn_graph.empty())
            throw std::runtime_error("XRService FeatureNN takes CDSP ownership before posting job 8; "
                                     "the stock mailbox adapter cannot serve it. Register the graph "
                                     "and use the version-pinned XRService inline shim instead");
        require_registered(adapter_options.gazenet_graph, "Gazenet image");
        require_registered(adapter_options.gazenet_vector_graph, "Gazenet vector");
        bool adapting = !adapter_options.featurenn_graph.empty() ||
                        !adapter_options.gazenet_graph.empty() ||
                        !adapter_options.gazenet_vector_graph.empty();
        if (adapting && !graphs.empty() &&
            graphs.front().program.backend == hexecutor::Backend::qnn16_f16)
            throw std::runtime_error("XRService adapters require an HXFG session");
        if (artifacts.guest_mode) {
            if (adapting || long_wake > 0)
                throw std::runtime_error("--guest serves no stock jobs and takes no --long-wake");
            for (auto &g : graphs)
                if (g.program.backend != hexecutor::Backend::tensor_f32)
                    throw std::runtime_error("--guest serves HXFG graphs only");
        }
        artifacts.keep_eye_running = artifacts.guest_mode ||
                                     !adapter_options.gazenet_graph.empty() ||
                                     !adapter_options.gazenet_vector_graph.empty();

        // Handle SIGINT/SIGTERM on this thread only; the server threads inherit the mask.
        // A background launch can inherit SIGINT as ignored, and an ignored signal
        // never reaches sigwait, so restore the default disposition first.
        std::signal(SIGINT, SIG_DFL);
        std::signal(SIGTERM, SIG_DFL);
        sigset_t signals;
        sigemptyset(&signals);
        sigaddset(&signals, SIGINT);
        sigaddset(&signals, SIGTERM);
        pthread_sigmask(SIG_BLOCK, &signals, nullptr);

        bool watching = false;
        if (long_wake > 0) {
            std::string why;
            if (adapting) {
                artifacts.max_wake_seconds = long_wake;
                std::cerr << "[hexecutord] long wakes: up to " << long_wake
                          << " s while serving stock CDSP jobs\n";
            } else if (xrservice_guard(why)) {
                artifacts.max_wake_seconds = long_wake;
                watching = true;
                std::cerr << "[hexecutord] long wakes: up to " << long_wake
                          << " s, XRService journal tripwire armed\n";
            } else
                std::cerr << "[hexecutord] long wakes refused (" << why
                          << "); keeping " << artifacts.max_wake_seconds << " s rotation\n";
        }
        if (reference) {
            if (adapting || long_wake > 0)
                throw std::runtime_error("--reference serves no stock jobs and takes no wake options");
            for (auto &g : graphs)
                if (g.program.backend != hexecutor::Backend::tensor_f32)
                    throw std::runtime_error("--reference serves HXFG graphs only");
        }
        const auto mode = reference              ? broker::Mode::reference
                          : artifacts.guest_mode ? broker::Mode::guest
                                                 : broker::Mode::exclusive;
        if (mode == broker::Mode::guest)
            try {
                // A daemon that was killed may still keep Valve's controller tracking off the DSP.
                detail::GuestTransport::recover(artifacts);
            } catch (const std::exception &e) {
                std::cerr << "[hexecutord] " << e.what() << '\n';
            }
        auto backend_owner = std::make_unique<SessionBackend>(
            std::move(graphs), artifacts, reference ? open_reference_session : open_device_session,
            mode);
        SessionBackend *backend = backend_owner.get();
        backend->hold_session(adapting);
        broker::Server server(std::move(backend_owner), options);
        server.start();
        std::unique_ptr<xrservice::Adapter> stock_adapter;
        if (adapting) {
            stock_adapter = std::make_unique<xrservice::Adapter>(
                options.socket, adapter_options, [&] { server.release_device(); });
            stock_adapter->start();
            std::cerr << "[hexecutord] serving built-in stock CDSP jobs through the broker\n";
        }
        std::atomic<bool> stop_watch{false};
        std::thread watcher;
        if (watching)
            watcher = std::thread([&] {
                watch_xrservice(stop_watch, [&](const std::string &line) {
                    std::cerr << "[hexecutord] tripwire: " << line << '\n';
                    backend->trip();
                    server.release_device();
                });
            });
        if (reference)
            std::cerr << "[hexecutord] portable CPU reference: the device is never opened"
                      << (artifacts.guest_mode ? "; guest limits apply\n" : "\n");
        else if (artifacts.guest_mode)
            std::cerr << "[hexecutord] guest mode: short turns, eye tracking stays on\n";
        std::cerr << "[hexecutord] " HX_VERSION_STRING " listening on " << options.socket.string();
        for (auto &g : server.stats())
            std::cerr << ' ' << g.name;
        std::cerr << '\n';
        int sig = 0;
        sigwait(&signals, &sig);
        std::cerr << "[hexecutord] signal " << sig << ", stopping\n";
        if (stock_adapter)
            stock_adapter->stop();
        backend->hold_session(false);
        auto stats = server.stats();
        server.stop();
        if (watcher.joinable()) {
            // journalctl -f only notices a closed pipe on its next line, so end it directly.
            stop_watch = true;
            std::system("pkill -f 'journalctl -f -n 0 -o cat -t XRService' >/dev/null 2>&1");
            watcher.join();
        }
        for (auto &g : stats)
            std::cerr << "[hexecutord] " << g.name << ": runs " << g.runs << " mean run "
                      << g.mean_run_ms << " ms, dsp " << g.mean_dsp_ms << " ms\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "hexecutord: " << e.what() << '\n';
        return 1;
    }
}
