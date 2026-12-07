#include "raw_color_capture.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <thread>

namespace FrameSpatial {
namespace {
constexpr long kPidfdOpen = 434, kPidfdGetfd = 438;
constexpr int kW = RawColorCapture::Width, kH = RawColorCapture::Height;
constexpr size_t kStride = 3328, kRows = 3712;
constexpr int64_t kMaxAgeNs = 120000000;  // a buffer is rewritten no sooner than ~13 frames (~220 ms) later

int64_t rawNow() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return int64_t(t.tv_sec) * 1000000000ll + t.tv_nsec;
}

bool queryBuf(int fd, uint32_t index, v4l2_buffer& b, v4l2_plane* pl) {
    memset(&b, 0, sizeof b);
    memset(pl, 0, sizeof(v4l2_plane) * VIDEO_MAX_PLANES);
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    b.memory = V4L2_MEMORY_DMABUF;
    b.index = index;
    b.m.planes = pl;
    b.length = VIDEO_MAX_PLANES;
    return ioctl(fd, VIDIOC_QUERYBUF, &b) == 0;
}
}  // namespace

struct RawColorCapture::Impl {
    struct Seen {
        uint32_t seq = 0, index = 0;
        int64_t ts = 0;
    };
    struct Mapping {
        const uint8_t* data = nullptr;
        size_t size = 0;
        int fd = -1;
    };
    struct Eye {
        int fd = -1;
        uint32_t lastSeq = 0;
        std::deque<Seen> recent;            // completed frames, oldest first
        std::map<ino_t, Mapping> maps;      // by dma-buf identity (fd numbers can be reused)
        std::vector<uint8_t> y, uv;
    };
    int pid = 0, pidfd = -1;
    Eye left, right;
    uint32_t lastReturnedSeq = 0;
    uint64_t torn = 0;
    std::string error;

    void reset(Eye& e) {
        for (auto& m : e.maps) {
            munmap(const_cast<uint8_t*>(m.second.data), m.second.size);
            close(m.second.fd);
        }
        e.maps.clear();
        if (e.fd >= 0) close(e.fd);
        e.fd = -1;
        e.recent.clear();
        e.lastSeq = 0;
    }
    ~Impl() {
        reset(left);
        reset(right);
        if (pidfd >= 0) close(pidfd);
    }

    static int holdsNode(int pidfd, int pid, const char* node) {
        const std::string dir = "/proc/" + std::to_string(pid) + "/fd";
        DIR* d = opendir(dir.c_str());
        int found = -1;
        while (d && found < 0) {
            dirent* e = readdir(d);
            if (!e) break;
            char target[256] = {};
            if (readlink((dir + "/" + e->d_name).c_str(), target, sizeof target - 1) <= 0 || strcmp(target, node)) continue;
            const int fd = int(syscall(kPidfdGetfd, pidfd, std::atoi(e->d_name), 0));
            if (fd < 0) continue;
            v4l2_format f{};
            f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
            if (ioctl(fd, VIDIOC_G_FMT, &f) == 0 && f.fmt.pix_mp.width == kW && f.fmt.pix_mp.height == kH &&
                f.fmt.pix_mp.pixelformat == V4L2_PIX_FMT_NV12)
                found = fd;
            else
                close(fd);
        }
        if (d) closedir(d);
        return found;
    }

    bool mapBuffer(Eye& e, int ownerFd, Mapping& out) {
        const int bfd = int(syscall(kPidfdGetfd, pidfd, ownerFd, 0));
        if (bfd < 0) return false;
        struct stat st {};
        if (fstat(bfd, &st) != 0) { close(bfd); return false; }
        auto it = e.maps.find(st.st_ino);
        if (it != e.maps.end()) { close(bfd); out = it->second; return true; }
        if (e.maps.size() >= 2 * VIDEO_MAX_FRAME) {  // the stream was restarted repeatedly: drop old mappings
            for (auto& old : e.maps) {
                munmap(const_cast<uint8_t*>(old.second.data), old.second.size);
                close(old.second.fd);
            }
            e.maps.clear();
        }
        const off_t end = lseek(bfd, 0, SEEK_END);
        if (end < off_t(kStride * (kRows - 16))) { close(bfd); error = "colour buffer smaller than the measured layout"; return false; }
        void* m = mmap(nullptr, size_t(end), PROT_READ, MAP_SHARED, bfd, 0);
        if (m == MAP_FAILED) { close(bfd); return false; }
        out = Mapping{static_cast<const uint8_t*>(m), size_t(end), bfd};  // keep bfd for DMA_BUF_IOCTL_SYNC
        e.maps.emplace(st.st_ino, out);
        return true;
    }

    void poll(Eye& e) {
        for (uint32_t i = 0; i < VIDEO_MAX_FRAME; ++i) {
            v4l2_buffer b;
            v4l2_plane pl[VIDEO_MAX_PLANES];
            if (!queryBuf(e.fd, i, b, pl)) break;
            if (!b.timestamp.tv_sec || (b.flags & V4L2_BUF_FLAG_QUEUED) || b.sequence <= e.lastSeq) continue;
            Seen s{b.sequence, i, int64_t(b.timestamp.tv_sec) * 1000000000ll + int64_t(b.timestamp.tv_usec) * 1000ll};
            auto where = e.recent.begin();
            while (where != e.recent.end() && where->seq < s.seq) ++where;
            e.recent.insert(where, s);
            if (s.seq > e.lastSeq) e.lastSeq = s.seq;
        }
        const int64_t keepAfter = rawNow() - kMaxAgeNs;
        while (!e.recent.empty() && e.recent.front().ts < keepAfter) e.recent.pop_front();
    }

    const Seen* find(const Eye& e, uint32_t seq) const {
        for (const auto& s : e.recent) if (s.seq == seq) return &s;
        return nullptr;
    }

    // Copies one eye's frame; false if it was rewritten (or too old to be sure it was not) during the copy.
    bool copy(Eye& e, const Seen& s) {
        v4l2_buffer b;
        v4l2_plane pl[VIDEO_MAX_PLANES];
        if (!queryBuf(e.fd, s.index, b, pl)) return false;
        // A re-queued buffer reports sequence 0; its pixels survive until the driver reaches it again.
        if (!(b.flags & V4L2_BUF_FLAG_QUEUED) && b.sequence != s.seq) return false;
        Mapping m;
        if (!mapBuffer(e, pl[0].m.fd, m)) return false;
        // FRAME_RAW_COLOR_NO_SYNC=1 skips the CPU cache maintenance around the copy (experiment).
        static const bool doSync = !std::getenv("FRAME_RAW_COLOR_NO_SYNC");
        dma_buf_sync sync{DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ};
        if (doSync) ioctl(m.fd, DMA_BUF_IOCTL_SYNC, &sync);
        e.y.resize(size_t(kW) * kH);
        e.uv.resize(size_t(kW) * (kH / 2));
        const uint8_t* src = m.data + pl[0].data_offset;
        for (int r = 0; r < kH; ++r) std::memcpy(e.y.data() + size_t(r) * kW, src + kStride * r, kW);
        for (int r = 0; r < kH / 2; ++r)
            std::memcpy(e.uv.data() + size_t(r) * kW, src + kStride * (kH + r), kW);
        sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
        if (doSync) ioctl(m.fd, DMA_BUF_IOCTL_SYNC, &sync);
        if (!queryBuf(e.fd, s.index, b, pl)) return false;
        if (b.flags & V4L2_BUF_FLAG_QUEUED) return rawNow() - s.ts < kMaxAgeNs;
        return b.sequence == s.seq;
    }

    bool deliver(uint32_t seq, RawColorPair& out) {
        const Seen* l = find(left, seq);
        const Seen* r = find(right, seq);
        if (!l || !r) return false;
        if (!copy(left, *l) || !copy(right, *r)) {
            ++torn;
            return false;
        }
        out.leftSeq = l->seq;
        out.rightSeq = r->seq;
        out.leftRawNs = l->ts;
        out.rightRawNs = r->ts;
        out.skippedSequences = lastReturnedSeq && seq > lastReturnedSeq ? seq - lastReturnedSeq - 1 : 0;
        lastReturnedSeq = seq;
        return true;
    }
};

RawColorCapture::RawColorCapture() : impl_(std::make_unique<Impl>()) {}
RawColorCapture::~RawColorCapture() = default;
const std::vector<uint8_t>& RawColorCapture::leftY() const { return impl_->left.y; }
const std::vector<uint8_t>& RawColorCapture::leftUV() const { return impl_->left.uv; }
const std::vector<uint8_t>& RawColorCapture::rightY() const { return impl_->right.y; }
const std::vector<uint8_t>& RawColorCapture::rightUV() const { return impl_->right.uv; }
int RawColorCapture::ownerPid() const { return impl_->pid; }
const std::string& RawColorCapture::lastError() const { return impl_->error; }
uint64_t RawColorCapture::tornCopies() const { return impl_->torn; }

bool RawColorCapture::initialize() {
    // The colour module's owner: the Arcturus provider (CameraControl) on current images, XRService on older ones.
    DIR* proc = opendir("/proc");
    if (!proc) { impl_->error = "cannot list /proc"; return false; }
    while (dirent* e = readdir(proc)) {
        const int pid = std::atoi(e->d_name);
        if (pid <= 0 || pid == getpid()) continue;
        const int pidfd = int(syscall(kPidfdOpen, pid, 0));
        if (pidfd < 0) continue;
        const int l = Impl::holdsNode(pidfd, pid, "/dev/video0");
        const int r = l >= 0 ? Impl::holdsNode(pidfd, pid, "/dev/video3") : -1;
        if (l >= 0 && r >= 0) {
            impl_->pid = pid;
            impl_->pidfd = pidfd;
            impl_->left.fd = l;
            impl_->right.fd = r;
            break;
        }
        if (l >= 0) close(l);
        close(pidfd);
    }
    closedir(proc);
    if (impl_->pid == 0) {
        impl_->error = "no process holds /dev/video0 and /dev/video3 at 2464x2464 NV12 (passthrough off, or ptrace_scope != 0)";
        return false;
    }
    // Check the measured layout on a completed buffer: the stride padding must be blank.
    for (int attempt = 0; attempt < 200; ++attempt) {
        impl_->poll(impl_->left);
        if (!impl_->left.recent.empty()) {
            const auto s = impl_->left.recent.back();
            v4l2_buffer b;
            v4l2_plane pl[VIDEO_MAX_PLANES];
            Impl::Mapping m;
            if (queryBuf(impl_->left.fd, s.index, b, pl) && impl_->mapBuffer(impl_->left, pl[0].m.fd, m)) {
                const uint8_t* src = m.data + pl[0].data_offset;
                size_t nonzero = 0;
                for (int r = 0; r < kH; r += 61)
                    for (size_t x = kW; x < kStride; ++x) nonzero += src[kStride * r + x] != 0;
                if (nonzero) {
                    impl_->error = "colour buffer layout differs from the measured 3328-byte stride";
                    return false;
                }
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    impl_->error = "colour cameras are not streaming";
    return false;
}

bool RawColorCapture::newest(RawColorPair& out, int timeoutMs) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (std::chrono::steady_clock::now() < deadline) {
        impl_->poll(impl_->left);
        impl_->poll(impl_->right);
        for (auto it = impl_->left.recent.rbegin(); it != impl_->left.recent.rend(); ++it) {
            if (it->seq <= impl_->lastReturnedSeq) break;
            if (impl_->find(impl_->right, it->seq)) {
                if (impl_->deliver(it->seq, out)) return true;
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(1000));
    }
    impl_->error = "no new colour pair";
    return false;
}

bool RawColorCapture::nearest(RawColorPair& out, int64_t targetRawNs, int64_t settleNs, int timeoutMs) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (std::chrono::steady_clock::now() < deadline) {
        impl_->poll(impl_->left);
        impl_->poll(impl_->right);
        uint32_t best = 0;
        int64_t bestErr = INT64_MAX;
        bool reached = false;
        for (const auto& l : impl_->left.recent) {
            if (l.seq <= impl_->lastReturnedSeq || !impl_->find(impl_->right, l.seq)) continue;
            if (l.ts >= targetRawNs) reached = true;
            const int64_t err = std::llabs(l.ts - targetRawNs);
            if (err < bestErr) { bestErr = err; best = l.seq; }
        }
        if (best && (reached || rawNow() > targetRawNs + settleNs)) {
            if (impl_->deliver(best, out)) return true;
            impl_->lastReturnedSeq = best;  // never retry a frame that was being rewritten
            continue;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(1000));
    }
    impl_->error = "no colour pair near the target";
    return false;
}

}  // namespace FrameSpatial
