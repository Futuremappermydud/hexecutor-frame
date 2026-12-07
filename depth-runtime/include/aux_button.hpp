#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifdef __linux__
#include <dirent.h>
#include <fcntl.h>
#include <linux/input.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace frame_input {

// On Steam Frame (SteamOS ARM64), the physical auxiliary button on the right side of the
// headset is exposed via the Linux gpio-keys evdev driver as KEY_SELECT (0x161 = 353).
inline constexpr uint16_t kEventTypeKey = 0x01;       // EV_KEY
inline constexpr uint16_t kDefaultAuxKeyCode = 0x161; // KEY_SELECT (353)
inline constexpr uint64_t kDefaultDebounceNs = 250000000ull;

// Portable key-press edge detector and debouncer (unit-testable on any host OS).
class AuxButtonDebouncer {
public:
    explicit AuxButtonDebouncer(uint16_t target_code = kDefaultAuxKeyCode,
                                uint64_t debounce_ns = kDefaultDebounceNs)
        : target_code_(target_code), debounce_ns_(debounce_ns) {}

    // Returns true once on a debounced key-down edge (EV_KEY, matching code, value == 1).
    // Ignores key releases (value == 0), key auto-repeats (value == 2), and other events.
    bool feed(uint16_t type, uint16_t code, int32_t value, uint64_t now_ns) {
        if (type != kEventTypeKey || code != target_code_ || value != 1) return false;
        if (has_last_ && now_ns >= last_trigger_ns_ && (now_ns - last_trigger_ns_) < debounce_ns_) {
            return false;
        }
        has_last_ = true;
        last_trigger_ns_ = now_ns;
        return true;
    }

    uint16_t targetCode() const { return target_code_; }

private:
    uint16_t target_code_ = kDefaultAuxKeyCode;
    uint64_t debounce_ns_ = kDefaultDebounceNs;
    bool has_last_ = false;
    uint64_t last_trigger_ns_ = 0;
};

struct AuxButtonConfig {
    bool enabled = true;
    std::string device_path;  // Empty = auto-detect gpio-keys / KEY_SELECT evdev device
    uint16_t key_code = kDefaultAuxKeyCode;
    uint64_t debounce_ns = kDefaultDebounceNs;
};

// Non-blocking read-only evdev listener for the Steam Frame auxiliary button.
// Opens matching /dev/input/event* nodes with O_RDONLY | O_NONBLOCK (never calls EVIOCGRAB
// and never modifies kernel keymaps, so Volume/Power controls remain untouched).
class AuxButtonMonitor {
public:
    explicit AuxButtonMonitor(const AuxButtonConfig& cfg = {})
        : cfg_(cfg), debouncer_(cfg.key_code, cfg.debounce_ns) {
        if (cfg_.enabled) openDevices();
    }

    ~AuxButtonMonitor() { closeDevices(); }

    AuxButtonMonitor(const AuxButtonMonitor&) = delete;
    AuxButtonMonitor& operator=(const AuxButtonMonitor&) = delete;

    bool available() const { return !fds_.empty(); }

    // Non-blocking poll; returns true if the auxiliary button triggered a toggle.
    bool pollToggle(uint64_t now_ns) {
        if (!cfg_.enabled) return false;
#ifdef __linux__
        bool triggered = false;
        for (size_t i = 0; i < fds_.size();) {
            int fd = fds_[i];
            bool broken = false;
            for (;;) {
                input_event ev{};
                const ssize_t got = ::read(fd, &ev, sizeof(ev));
                if (got == ssize_t(sizeof(ev))) {
                    if (debouncer_.feed(ev.type, ev.code, ev.value, now_ns)) triggered = true;
                    continue;
                }
                if (got < 0 && errno == EINTR) continue;
                if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                // EOF or ENODEV: device disappeared.
                broken = true;
                break;
            }
            if (broken) {
                ::close(fd);
                fds_.erase(fds_.begin() + std::ptrdiff_t(i));
            } else {
                ++i;
            }
        }
        return triggered;
#else
        (void)now_ns;
        return false;
#endif
    }

private:
    void closeDevices() {
#ifdef __linux__
        for (int fd : fds_) ::close(fd);
#endif
        fds_.clear();
    }

    void openDevices() {
#ifdef __linux__
        auto test_bit = [](const uint8_t* bits, size_t bytes, uint32_t bit) -> bool {
            const size_t idx = bit / 8;
            return idx < bytes && ((bits[idx] & (1u << (bit % 8))) != 0);
        };
        auto to_lower = [](std::string s) {
            for (char& ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
            return s;
        };

        if (!cfg_.device_path.empty()) {
            const int fd = ::open(cfg_.device_path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0) {
                std::cerr << "[aux-button] warning: cannot open " << cfg_.device_path << ": "
                          << std::strerror(errno) << '\n';
                return;
            }
            char name[256] = "unknown";
            (void)::ioctl(fd, EVIOCGNAME(sizeof(name)), name);
            fds_.push_back(fd);
            std::cout << "[aux-button] listening on " << cfg_.device_path << " (\"" << name
                      << "\") keycode=" << cfg_.key_code << '\n';
            return;
        }

        DIR* dir = ::opendir("/dev/input");
        if (!dir) {
            std::cerr << "[aux-button] warning: cannot scan /dev/input: " << std::strerror(errno) << '\n';
            return;
        }

        struct Candidate {
            int fd = -1;
            int score = 0;
            bool is_gpio = false;
            std::string path;
            std::string name;
        };
        std::vector<Candidate> candidates;
        bool saw_permission_denied = false;

        while (dirent* ent = ::readdir(dir)) {
            if (std::strncmp(ent->d_name, "event", 5) != 0) continue;
            const std::string path = std::string("/dev/input/") + ent->d_name;
            const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0) {
                if (errno == EACCES || errno == EPERM) saw_permission_denied = true;
                continue;
            }
            std::array<uint8_t, (EV_MAX + 7) / 8 + 1> ev_bits{};
            std::array<uint8_t, (KEY_MAX + 7) / 8 + 1> key_bits{};
            const bool has_ev = ::ioctl(fd, EVIOCGBIT(0, ev_bits.size()), ev_bits.data()) >= 0;
            const bool has_key = has_ev && test_bit(ev_bits.data(), ev_bits.size(), EV_KEY) &&
                                 ::ioctl(fd, EVIOCGBIT(EV_KEY, key_bits.size()), key_bits.data()) >= 0;
            if (!has_key || !test_bit(key_bits.data(), key_bits.size(), cfg_.key_code)) {
                ::close(fd);
                continue;
            }
            // Skip pointer/mouse devices unless explicitly specified via --aux-button-device.
            if (test_bit(ev_bits.data(), ev_bits.size(), EV_REL)) {
                ::close(fd);
                continue;
            }
            char raw_name[256] = "unknown";
            (void)::ioctl(fd, EVIOCGNAME(sizeof(raw_name)), raw_name);
            const std::string name(raw_name);
            const std::string lower = to_lower(name);
            const bool is_gpio = lower.find("gpio") != std::string::npos;
            int score = 0;
            if (is_gpio) score += 100;
            if (lower.find("frame") != std::string::npos || lower.find("aux") != std::string::npos ||
                lower.find("button") != std::string::npos) score += 40;
            if (lower.find("key") != std::string::npos) score += 20;
            candidates.push_back({fd, score, is_gpio, path, name});
        }
        ::closedir(dir);

        if (candidates.empty()) {
            std::cerr << "[aux-button] no evdev device advertising keycode " << cfg_.key_code
                      << (saw_permission_denied ? " (some /dev/input/event* nodes denied permission)" : "")
                      << "; SIGUSR1 can still toggle mesh mode\n";
            return;
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
        const bool have_gpio = std::any_of(candidates.begin(), candidates.end(),
                                           [](const Candidate& c) { return c.is_gpio; });

        constexpr size_t kMaxWatched = 4;
        for (auto& c : candidates) {
            const bool keep = (!have_gpio || c.is_gpio) && fds_.size() < kMaxWatched;
            if (keep) {
                fds_.push_back(c.fd);
                std::cout << "[aux-button] listening on " << c.path << " (\"" << c.name
                          << "\") keycode=" << cfg_.key_code << '\n';
            } else {
                ::close(c.fd);
            }
        }
#endif
    }

    AuxButtonConfig cfg_;
    AuxButtonDebouncer debouncer_;
    std::vector<int> fds_;
};

}  // namespace frame_input
