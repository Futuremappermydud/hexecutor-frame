// frame_capture: one process for the Frame's NIR slam pair and colour passthrough pair.
//
//   record (default)  NIR pair + colour pair at the NIR long-exposure rate (30 Hz). Each NIR exposure gets the
//                     colour pair whose exposure is closest to it, so the timing gap between all four views is
//                     as small as the free-running sensors allow (colour runs at 60 Hz: |gap| <= ~8 ms).
//   --hand-feed FIFO  also writes every NIR pair to the frame_nir_hands driver FIFO (FRNIR001, the format of
//                     stream_nir_pairs --raw), straight after the grab and before any recording work.
//   --no-record       with --hand-feed: exactly the old stream_nir_pairs --raw capture helper.
//   --no-rgb          NIR only (record_ir_pairs without pulses).   --no-ir  colour only, paced to --rgb-fps.
//
// NIR comes from XRService's V4L2 buffers (IrPairCapture, read-only pidfd). Colour comes from the colour module's
// own V4L2 buffers (RawColorCapture: ISP NV12, before the Arcturus provider's GPU look), read on the CPU only;
// passthrough must be on. Both clocks are V4L2
// end-of-readout stamps. Disk writes and JPEG encoding run in a low-priority pool off the capture threads.
#include "raw_color_capture.hpp"
#include "ir_pair_capture.hpp"
#include "v4l2_capture_clock.hpp"

#include <cstddef>
#include <cstdio>  // jpeglib.h needs size_t and FILE first
#include <jpeglib.h>
#include <poll.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace FrameSpatial;
namespace fs = std::filesystem;

static std::atomic<bool> running{true};
static std::atomic<int> ownerExited{0};  // pid of a camera owner that exited (0 = none)
static void stopSignal(int) { running = false; }

static int64_t rawNs() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return int64_t(t.tv_sec) * 1000000000ll + t.tv_nsec;
}

static int64_t monoNs() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return int64_t(t.tv_sec) * 1000000000ll + t.tv_nsec;
}

struct Options {
    fs::path out;
    bool record = true, rgb = true, ir = true, continuous = false;
    int seconds = 0, maxFrames = 0;
    int rgbScale = 1;             // 1 = 2464x2464, 2 = 1232x1232 (2x2 box)
    std::string rgbCodec = "jpeg"; // jpeg | nv12
    std::string irCodec = "pgm";   // pgm | jpeg
    int rgbQuality = 90, irQuality = 95;
    double irMidOffsetMs = 12.0;  // NIR end of readout -> mid exposure (yaw-viewer sweep, 2026-11-22)
    double rgbMidOffsetMs = 0.0;  // colour end of readout -> mid exposure (NOT measured)
    double settleMs = 30.0, rgbFps = 30.0;
    bool rgbAll = false;          // --rgb-all: every colour frame (60 Hz); best match per NIR frame chosen afterwards
    bool threadsSet = false, queueSet = false;
    double maxSkewMs = 10.0;      // |NIR-colour| above this marks the frame rgb_in_sync=false (colour stream hiccup)
    int encoderThreads = 3, queueFrames = 12;
    double minFreeGb = 8.0, statsEvery = 5.0;
    std::string handFeed;
    // Camera/UFS/GPU IRQs are all on CPU0 and vrcompositor's RT threads on 4-7 (2026-12-03). Encoding there
    // preceded vrcompositor SIGXCPU kills (RLIMIT_RTTIME) and late camera ISRs, so stay on 1-3 by default.
    std::string cpus = "1-3";
};

static void usage() {
    std::cerr <<
        "usage: frame_capture --out DIR [options]\n"
        "  --seconds N --max-frames N      stop after N seconds / frames (0 = until Ctrl-C)\n"
        "  --no-rgb | --no-ir              one camera pair only\n"
        "  --continuous                    every NIR exposure (60 Hz alternating long/short) instead of long only\n"
        "  --rgb-scale 1|2                 colour at 2464^2 or 2x2-binned 1232^2 (default 1)\n"
        "  --rgb-codec jpeg|nv12           (default jpeg)   --jpeg-quality Q (default 90)\n"
        "  --ir-codec pgm|jpeg             (default pgm, lossless)   --ir-jpeg-quality Q (default 95)\n"
        "  --ir-mid-offset-ms MS           NIR end-of-readout to mid-exposure (default 12, measured)\n"
        "  --rgb-mid-offset-ms MS          colour end-of-readout to mid-exposure (default 0, unmeasured)\n"
        "  --settle-ms MS                  longest wait for a colour frame after the NIR target (default 30)\n"
        "  --rgb-fps F                     colour pacing with --no-ir (default 30)\n"
        "  --max-skew-ms MS                frames with a larger NIR-colour gap get rgb_in_sync=false (default 10)\n"
        "  --rgb-all                       record every colour frame (60 Hz); matches.jsonl gives each NIR frame's\n"
        "                                  best colour frame by exposure time\n"
        "  --rgb-matched (default)         record only the colour pair closest to each NIR frame, chosen live (30 Hz)\n"
        "  --encoder-threads N --queue-frames N --min-free-gb G --stats-every S\n"
        "  --hand-feed FIFO|-              also stream NIR pairs to the frame_nir_hands driver (FRNIR001)\n"
        "  --cpus LIST                     CPUs for all capture/encode threads (default 1-3; \"all\" = no pinning)\n"
        "  --no-record                     with --hand-feed: capture helper only, nothing written to disk\n"
        "  --raw [--continuous] [--max-pairs N]   stream_nir_pairs --raw drop-in (FRNIR001 on stdout;\n"
        "                                  add --out DIR to record at the same time)\n";
}

static bool parse(int argc, char** argv, Options& o) {
    bool raw = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--out") o.out = value();
        else if (a == "--no-record") o.record = false;
        else if (a == "--no-rgb") o.rgb = false;
        else if (a == "--no-ir") o.ir = false;
        else if (a == "--continuous") o.continuous = true;
        else if (a == "--seconds") o.seconds = std::stoi(value());
        else if (a == "--max-frames") o.maxFrames = std::stoi(value());
        else if (a == "--rgb-scale") o.rgbScale = std::stoi(value());
        else if (a == "--rgb-codec") o.rgbCodec = value();
        else if (a == "--ir-codec") o.irCodec = value();
        else if (a == "--jpeg-quality") o.rgbQuality = std::stoi(value());
        else if (a == "--ir-jpeg-quality") o.irQuality = std::stoi(value());
        else if (a == "--ir-mid-offset-ms") o.irMidOffsetMs = std::stod(value());
        else if (a == "--rgb-mid-offset-ms") o.rgbMidOffsetMs = std::stod(value());
        else if (a == "--settle-ms") o.settleMs = std::stod(value());
        else if (a == "--rgb-fps") o.rgbFps = std::stod(value());
        else if (a == "--max-skew-ms") o.maxSkewMs = std::stod(value());
        else if (a == "--rgb-all") o.rgbAll = true;
        else if (a == "--rgb-matched") o.rgbAll = false;
        else if (a == "--encoder-threads") { o.encoderThreads = std::stoi(value()); o.threadsSet = true; }
        else if (a == "--queue-frames") { o.queueFrames = std::stoi(value()); o.queueSet = true; }
        else if (a == "--min-free-gb") o.minFreeGb = std::stod(value());
        else if (a == "--stats-every") o.statsEvery = std::stod(value());
        else if (a == "--hand-feed") o.handFeed = value();
        else if (a == "--cpus") o.cpus = value();
        // stream_nir_pairs compatibility: --raw streams FRNIR001 to stdout; without --out nothing is recorded.
        else if (a == "--raw") raw = true;
        else if (a == "--alternating") o.continuous = false;
        else if (a == "--max-pairs") o.maxFrames = std::stoi(value());
        else if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown option " + a);
    }
    if (raw) {
        o.handFeed = "-";
        if (o.out.empty()) o.record = false;
    }
    if (!o.record) {
        if (o.handFeed.empty()) throw std::runtime_error("--no-record needs --hand-feed");
        o.rgb = false;
    }
    if (!o.ir && !o.handFeed.empty()) throw std::runtime_error("--hand-feed needs the NIR pair");
    if (!o.ir && !o.rgb) throw std::runtime_error("nothing to capture");
    if (o.record && o.out.empty()) throw std::runtime_error("--out is required when recording");
    if (o.rgbScale != 1 && o.rgbScale != 2) throw std::runtime_error("--rgb-scale must be 1 or 2");
    if (o.rgbCodec != "jpeg" && o.rgbCodec != "nv12") throw std::runtime_error("--rgb-codec must be jpeg or nv12");
    if (o.irCodec != "pgm" && o.irCodec != "jpeg") throw std::runtime_error("--ir-codec must be pgm or jpeg");
    if (o.rgbAll && o.rgb) {  // twice the colour images, and frames are per stream
        if (!o.threadsSet) o.encoderThreads = 5;
        if (!o.queueSet) o.queueFrames = 24;
    }
    if (o.encoderThreads < 1 || o.queueFrames < 2 || o.rgbFps <= 0 || o.settleMs < 0)
        throw std::runtime_error("bad thread, queue, fps or settle value");
    return true;
}

// ---------- encoding ----------

static bool writeFile(const fs::path& path, const uint8_t* a, size_t na, const uint8_t* b = nullptr, size_t nb = 0,
                      const std::string& header = {}) {
    std::ofstream f(path, std::ios::binary);
    if (!header.empty()) f.write(header.data(), std::streamsize(header.size()));
    f.write(reinterpret_cast<const char*>(a), std::streamsize(na));
    if (b) f.write(reinterpret_cast<const char*>(b), std::streamsize(nb));
    return bool(f);
}

struct JpegOut {
    unsigned char* data = nullptr;
    unsigned long size = 0;
    ~JpegOut() { std::free(data); }
};

static bool jpegGray(const uint8_t* px, int w, int h, int quality, JpegOut& out) {
    jpeg_compress_struct c{};
    jpeg_error_mgr err{};
    c.err = jpeg_std_error(&err);
    jpeg_create_compress(&c);
    jpeg_mem_dest(&c, &out.data, &out.size);
    c.image_width = JDIMENSION(w); c.image_height = JDIMENSION(h);
    c.input_components = 1; c.in_color_space = JCS_GRAYSCALE;
    jpeg_set_defaults(&c);
    jpeg_set_quality(&c, quality, TRUE);
    jpeg_start_compress(&c, TRUE);
    while (c.next_scanline < c.image_height) {
        JSAMPROW row = const_cast<JSAMPROW>(px + size_t(c.next_scanline) * size_t(w));
        jpeg_write_scanlines(&c, &row, 1);
    }
    jpeg_finish_compress(&c);
    jpeg_destroy_compress(&c);
    return out.size > 0;
}

// NV12 straight into 4:2:0 YCbCr JPEG (raw data path, no RGB conversion). w and h must be multiples of 16.
static bool jpegNv12(const uint8_t* y, const uint8_t* uv, int w, int h, int quality, JpegOut& out) {
    if (w % 16 || h % 16) return false;
    jpeg_compress_struct c{};
    jpeg_error_mgr err{};
    c.err = jpeg_std_error(&err);
    jpeg_create_compress(&c);
    jpeg_mem_dest(&c, &out.data, &out.size);
    c.image_width = JDIMENSION(w); c.image_height = JDIMENSION(h);
    c.input_components = 3; c.in_color_space = JCS_YCbCr;
    jpeg_set_defaults(&c);
    jpeg_set_colorspace(&c, JCS_YCbCr);
    jpeg_set_quality(&c, quality, TRUE);
    c.raw_data_in = TRUE;
    c.dct_method = JDCT_IFAST;
    c.comp_info[0].h_samp_factor = 2; c.comp_info[0].v_samp_factor = 2;
    c.comp_info[1].h_samp_factor = 1; c.comp_info[1].v_samp_factor = 1;
    c.comp_info[2].h_samp_factor = 1; c.comp_info[2].v_samp_factor = 1;
    jpeg_start_compress(&c, TRUE);
    const int cw = w / 2;
    std::vector<uint8_t> cb(size_t(cw) * 8), cr(size_t(cw) * 8);
    JSAMPROW yRows[16], cbRows[8], crRows[8];
    JSAMPARRAY planes[3] = {yRows, cbRows, crRows};
    for (int row = 0; row < h; row += 16) {
        for (int i = 0; i < 16; ++i) yRows[i] = const_cast<JSAMPROW>(y + size_t(row + i) * size_t(w));
        for (int i = 0; i < 8; ++i) {
            const uint8_t* src = uv + size_t(row / 2 + i) * size_t(w);
            uint8_t* b = cb.data() + size_t(i) * cw;
            uint8_t* r = cr.data() + size_t(i) * cw;
            for (int x = 0; x < cw; ++x) { b[x] = src[2 * x]; r[x] = src[2 * x + 1]; }
            cbRows[i] = b; crRows[i] = r;
        }
        jpeg_write_raw_data(&c, planes, 16);
    }
    jpeg_finish_compress(&c);
    jpeg_destroy_compress(&c);
    return out.size > 0;
}

// 2x2 box binning of an NV12 image (w x h luma, w x h/2 interleaved chroma).
static void binNv12(const uint8_t* y, const uint8_t* uv, int w, int h, std::vector<uint8_t>& oy, std::vector<uint8_t>& ouv) {
    const int ow = w / 2, oh = h / 2;
    oy.resize(size_t(ow) * oh);
    ouv.resize(size_t(ow) * (oh / 2));
    for (int r = 0; r < oh; ++r) {
        const uint8_t* a = y + size_t(2 * r) * w;
        const uint8_t* b = a + w;
        uint8_t* d = oy.data() + size_t(r) * ow;
        for (int x = 0; x < ow; ++x) d[x] = uint8_t((a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) >> 2);
    }
    for (int r = 0; r < oh / 2; ++r) {
        const uint8_t* a = uv + size_t(2 * r) * w;
        const uint8_t* b = a + w;
        uint8_t* d = ouv.data() + size_t(r) * ow;
        for (int p = 0; p < ow / 2; ++p)
            for (int k = 0; k < 2; ++k)
                d[2 * p + k] = uint8_t((a[4 * p + k] + a[4 * p + 2 + k] + b[4 * p + k] + b[4 * p + 2 + k] + 2) >> 2);
    }
}

// ---------- frames and the writer pool ----------

struct Frame {
    int index = 0;
    bool hasIr = false, hasRgb = false;
    IrPairCapture::Pair ir;
    int64_t irLeftMonoNs = 0, irRightMonoNs = 0, irMidNs = 0;
    struct {
        uint32_t sequence = 0, skippedSequences = 0;
        int64_t leftEndOfReadoutNs = 0, rightEndOfReadoutNs = 0;  // CLOCK_MONOTONIC_RAW, like the NIR stamps
        int64_t rawToMonoNs = 0, copyEndNs = 0;
    } rgb;
    int64_t rgbTargetEofNs = 0, rgbDoneNs = 0;
    int rgbW = 0, rgbH = 0;
    std::vector<uint8_t> ly, luv, ry, ruv;
};

struct Stats {
    std::mutex mutex;
    std::vector<double> exposureSkewMs, rgbLrMs, irLrMs, irPeriodMs;
    std::vector<std::pair<int, int64_t>> irMids, rgbEofs;  // (index, CLOCK_MONOTONIC ns) for --rgb-all matching
    uint64_t rgbFrames = 0;
    uint64_t frames = 0, written = 0, droppedQueue = 0, rgbMissing = 0, writeFailures = 0, rgbSkipped = 0, rgbOutOfSync = 0, irReattach = 0;
    uint64_t bytes = 0;
};

static double pct(std::vector<double> v, double q) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(q * double(v.size() - 1) + 0.5))];
}
static std::vector<double> absValues(const std::vector<double>& v) {
    std::vector<double> a(v.size());
    std::transform(v.begin(), v.end(), a.begin(), [](double x) { return std::fabs(x); });
    return a;
}

class Writer {
public:
    Writer(const Options& o, Stats& stats) : o_(o), stats_(stats), index_(o.out / "frames.jsonl") {
        fs::create_directories(o.out / "ir");
        fs::create_directories(o.out / "rgb");
        for (int i = 0; i < o.encoderThreads; ++i) threads_.emplace_back([this] { run(); });
    }
    ~Writer() { finish(); }
    bool add(Frame&& f) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (int(jobs_.size()) >= o_.queueFrames) return false;
            jobs_.push_back(std::move(f));
        }
        ready_.notify_one();
        return true;
    }
    size_t pending() {
        std::lock_guard<std::mutex> lock(mutex_);
        return jobs_.size() + busy_;
    }
    void finish() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (done_) return;
            done_ = true;
        }
        ready_.notify_all();
        for (auto& t : threads_) t.join();
    }

private:
    void run() {
        setpriority(PRIO_PROCESS, pid_t(syscall(SYS_gettid)), 10);  // keep capture threads ahead of encoding
        while (true) {
            Frame f;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [this] { return done_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                f = std::move(jobs_.front());
                jobs_.pop_front();
                ++busy_;
            }
            write(f);
            std::lock_guard<std::mutex> lock(mutex_);
            --busy_;
        }
    }
    void write(Frame& f) {
        char stem[32];
        std::snprintf(stem, sizeof stem, "%06d", f.index);
        bool ok = true;
        uint64_t bytes = 0;
        std::string irL, irR, rgbL, rgbR;
        if (f.hasIr) {
            const int w = IrPairCapture::Width, h = IrPairCapture::Height;
            const std::string ext = o_.irCodec == "pgm" ? ".pgm" : ".jpg";
            irL = std::string("ir/") + stem + "-left" + ext;
            irR = std::string("ir/") + stem + "-right" + ext;
            for (int e = 0; e < 2 && ok; ++e) {
                const auto& px = e ? f.ir.right : f.ir.left;
                const fs::path path = o_.out / (e ? irR : irL);
                if (o_.irCodec == "pgm") {
                    ok = writeFile(path, px.data(), px.size(), nullptr, 0, "P5\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n");
                    bytes += px.size();
                } else {
                    JpegOut j;
                    ok = jpegGray(px.data(), w, h, o_.irQuality, j) && writeFile(path, j.data, j.size);
                    bytes += j.size;
                }
            }
        }
        if (ok && f.hasRgb) {
            const std::string ext = o_.rgbCodec == "jpeg" ? ".jpg" : ".nv12";
            rgbL = std::string("rgb/") + stem + "-left" + ext;
            rgbR = std::string("rgb/") + stem + "-right" + ext;
            for (int e = 0; e < 2 && ok; ++e) {
                const auto& y = e ? f.ry : f.ly;
                const auto& uv = e ? f.ruv : f.luv;
                const fs::path path = o_.out / (e ? rgbR : rgbL);
                if (o_.rgbCodec == "nv12") {
                    ok = writeFile(path, y.data(), y.size(), uv.data(), uv.size());
                    bytes += y.size() + uv.size();
                } else {
                    JpegOut j;
                    ok = jpegNv12(y.data(), uv.data(), f.rgbW, f.rgbH, o_.rgbQuality, j) && writeFile(path, j.data, j.size);
                    bytes += j.size;
                }
            }
        }
        std::ostringstream line;
        line << std::fixed << std::setprecision(3) << (f.hasIr ? "{\"frame\":" : "{\"rgb_frame\":") << f.index
             << ",\"stream\":\"" << (f.hasIr && f.hasRgb ? "ir+rgb" : f.hasIr ? "ir" : "rgb") << "\"";
        if (f.hasIr) {
            line << ",\"ir_left_seq\":" << f.ir.leftSeq << ",\"ir_right_seq\":" << f.ir.rightSeq
                 << ",\"ir_left_eof_raw_ns\":" << f.ir.leftTsNs << ",\"ir_right_eof_raw_ns\":" << f.ir.rightTsNs
                 << ",\"ir_left_eof_mono_ns\":" << f.irLeftMonoNs << ",\"ir_right_eof_mono_ns\":" << f.irRightMonoNs
                 << ",\"ir_lr_skew_ms\":" << (f.ir.rightTsNs - f.ir.leftTsNs) * 1e-6
                 << ",\"ir_left_file\":\"" << irL << "\",\"ir_right_file\":\"" << irR << "\"";
        }
        line << ",\"rgb\":" << (f.hasRgb ? "true" : "false");
        if (f.hasRgb) {
            line << ",\"rgb_sequence\":" << f.rgb.sequence << ",\"rgb_left_eof_raw_ns\":" << f.rgb.leftEndOfReadoutNs
                 << ",\"rgb_right_eof_raw_ns\":" << f.rgb.rightEndOfReadoutNs
                 << ",\"rgb_left_eof_mono_ns\":" << f.rgb.leftEndOfReadoutNs + f.rgb.rawToMonoNs
                 << ",\"rgb_right_eof_mono_ns\":" << f.rgb.rightEndOfReadoutNs + f.rgb.rawToMonoNs
                 << ",\"rgb_lr_skew_ms\":" << (f.rgb.rightEndOfReadoutNs - f.rgb.leftEndOfReadoutNs) * 1e-6
                 << ",\"rgb_skipped_sequences\":" << f.rgb.skippedSequences
                 << ",\"rgb_copy_end_ns\":" << f.rgb.copyEndNs << ",\"rgb_shape\":[" << f.rgbH << "," << f.rgbW << "]"
                 << ",\"rgb_left_file\":\"" << rgbL << "\",\"rgb_right_file\":\"" << rgbR << "\"";
            if (f.hasIr) {
                const double skew = ((f.rgb.leftEndOfReadoutNs - int64_t(o_.rgbMidOffsetMs * 1e6)) - f.irMidNs) * 1e-6;
                line << ",\"exposure_skew_ms\":" << skew << ",\"rgb_in_sync\":"
                     << (std::fabs(skew) <= o_.maxSkewMs ? "true" : "false");
            }
        }
        line << ",\"ok\":" << (ok ? "true" : "false") << "}\n";
        std::lock_guard<std::mutex> lock(stats_.mutex);
        index_ << line.str();
        index_.flush();
        stats_.bytes += bytes;
        if (ok && index_) ++stats_.written;
        else ++stats_.writeFailures;
    }

    const Options& o_;
    Stats& stats_;
    std::ofstream index_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<Frame> jobs_;
    size_t busy_ = 0;
    bool done_ = false;
    std::vector<std::thread> threads_;
};

static void takeColor(const Options& o, const RawColorCapture& cap, const RawColorPair& pair, Frame& f);

// ---------- colour stage ----------

// Serves exposure-matched colour requests from the NIR thread so a slow colour copy never delays the next NIR grab.
class ColorStage {
public:
    ColorStage(const Options& o, RawColorCapture& dma, Writer* writer, Stats& stats)
        : o_(o), dma_(dma), writer_(writer), stats_(stats), thread_([this] { run(); }) {}
    ~ColorStage() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        ready_.notify_all();
        thread_.join();
    }
    bool add(Frame&& f) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (jobs_.size() >= 3) return false;
            jobs_.push_back(std::move(f));
        }
        ready_.notify_one();
        return true;
    }

private:
    void run() {
        while (true) {
            Frame f;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [this] { return done_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                f = std::move(jobs_.front());
                jobs_.pop_front();
            }
            const int64_t settle = int64_t(o_.settleMs * 1e6);
            const int timeout = int(std::max<int64_t>(60, (f.rgbTargetEofNs + settle - rawNs()) / 1000000 + 60));
            RawColorPair pair;
            if (dma_.nearest(pair, f.rgbTargetEofNs, settle, timeout)) {
                takeColor(o_, dma_, pair, f);
            } else {
                std::lock_guard<std::mutex> lock(stats_.mutex);
                ++stats_.rgbMissing;
            }
            submit(o_, writer_, stats_, std::move(f));
        }
    }
public:
    static void submit(const Options& o, Writer* writer, Stats& stats, Frame&& f) {
        {
            std::lock_guard<std::mutex> lock(stats.mutex);
            ++stats.frames;
            if (f.hasRgb) {
                stats.rgbLrMs.push_back((f.rgb.rightEndOfReadoutNs - f.rgb.leftEndOfReadoutNs) * 1e-6);
                stats.rgbSkipped += f.rgb.skippedSequences;
                if (f.hasIr) {
                    const double skew = ((f.rgb.leftEndOfReadoutNs - int64_t(o.rgbMidOffsetMs * 1e6)) - f.irMidNs) * 1e-6;
                    stats.exposureSkewMs.push_back(skew);
                    if (std::fabs(skew) > o.maxSkewMs) ++stats.rgbOutOfSync;
                }
            }
            if (f.hasIr) stats.irLrMs.push_back((f.ir.rightTsNs - f.ir.leftTsNs) * 1e-6);
            if (f.hasRgb) ++stats.rgbFrames;
        }
        // --rgb-all matching may only pick frames that were actually queued for writing.
        const bool irOnly = f.hasIr && !f.hasRgb, rgbOnly = f.hasRgb && !f.hasIr;
        const int index = f.index;
        const int64_t when = irOnly ? f.irMidNs : f.rgb.leftEndOfReadoutNs;
        const bool queued = !writer || writer->add(std::move(f));
        std::lock_guard<std::mutex> lock(stats.mutex);
        if (!queued) ++stats.droppedQueue;
        else if (irOnly) stats.irMids.emplace_back(index, when);
        else if (rgbOnly) stats.rgbEofs.emplace_back(index, when);
    }

private:
    const Options& o_;
    RawColorCapture& dma_;
    Writer* writer_;
    Stats& stats_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<Frame> jobs_;
    bool done_ = false;
    std::thread thread_;
};

// Copies the pair RawColorCapture just delivered into a frame (binned if --rgb-scale 2).
static void takeColor(const Options& o, const RawColorCapture& cap, const RawColorPair& pair, Frame& f) {
    f.rgb.sequence = pair.leftSeq;
    f.rgb.skippedSequences = pair.skippedSequences;
    f.rgb.leftEndOfReadoutNs = pair.leftRawNs;
    f.rgb.rightEndOfReadoutNs = pair.rightRawNs;
    f.rgb.rawToMonoNs = V4l2CaptureClock::monotonicMinusRawNs();
    f.rgb.copyEndNs = rawNs();
    const int w = RawColorCapture::Width, h = RawColorCapture::Height;
    if (o.rgbScale == 2) {
        binNv12(cap.leftY().data(), cap.leftUV().data(), w, h, f.ly, f.luv);
        binNv12(cap.rightY().data(), cap.rightUV().data(), w, h, f.ry, f.ruv);
    } else {
        f.ly = cap.leftY();
        f.luv = cap.leftUV();
        f.ry = cap.rightY();
        f.ruv = cap.rightUV();
    }
    f.rgbW = w / o.rgbScale;
    f.rgbH = h / o.rgbScale;
    f.rgbDoneNs = monoNs();
    f.hasRgb = true;
}

// --rgb-all: records every colour pair the camera delivers, on its own thread, independent of the NIR loop.
class ColorAllStage {
public:
    ColorAllStage(const Options& o, RawColorCapture& dma, Writer* writer, Stats& stats)
        : o_(o), dma_(dma), writer_(writer), stats_(stats), thread_([this] { run(); }) {}
    ~ColorAllStage() {
        stop_ = true;
        thread_.join();
    }

private:
    void run() {
        int index = 0;
        while (!stop_) {
            RawColorPair pair;
            if (!dma_.newest(pair, 200)) continue;
            Frame f;
            takeColor(o_, dma_, pair, f);
            f.index = ++index;
            ColorStage::submit(o_, writer_, stats_, std::move(f));
        }
    }
    const Options& o_;
    RawColorCapture& dma_;
    Writer* writer_;
    Stats& stats_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

// ---------- hand driver feed ----------

static bool feedHand(FILE* out, const IrPairCapture::Pair& p) {
    static const char magic[8] = {'F', 'R', 'N', 'I', 'R', '0', '0', '1'};
    return std::fwrite(magic, 1, 8, out) == 8 && std::fwrite(&p.leftTsNs, 8, 1, out) == 1 &&
           std::fwrite(&p.rightTsNs, 8, 1, out) == 1 && std::fwrite(&p.leftSeq, 4, 1, out) == 1 &&
           std::fwrite(&p.rightSeq, 4, 1, out) == 1 &&
           std::fwrite(p.left.data(), 1, p.left.size(), out) == p.left.size() &&
           std::fwrite(p.right.data(), 1, p.right.size(), out) == p.right.size() && std::fflush(out) == 0;
}

static double freeGb(const fs::path& p) {
    struct statvfs s {};
    if (statvfs(p.c_str(), &s) != 0) return 1e9;
    return double(s.f_bavail) * double(s.f_frsize) / 1e9;
}

static void writeSession(const Options& o, const std::string& extra) {
    std::ofstream f(o.out / "session.json");
    f << std::fixed << std::setprecision(3) << "{\n  \"tool\": \"frame_capture\",\n  \"format_version\": 1,\n"
      << "  \"started_mono_ns\": " << monoNs() << ",\n  \"started_unix\": " << std::time(nullptr) << ",\n"
      << "  \"ir\": " << (o.ir ? "true" : "false") << ",\n  \"rgb\": " << (o.rgb ? "true" : "false") << ",\n"
      << "  \"ir_exposures\": \"" << (o.continuous ? "continuous (every exposure, alternating long/short)" : "long only") << "\",\n"
      << "  \"ir_shape\": [" << IrPairCapture::Height << ", " << IrPairCapture::Width << "],\n"
      << "  \"ir_codec\": \"" << o.irCodec << "\",\n  \"ir_note\": \"left = slam_left (/dev/video13), right = slam_right (/dev/video9); raw sensor orientation\",\n"
      << "  \"rgb_scale\": " << o.rgbScale << ",\n  \"rgb_codec\": \"" << o.rgbCodec << "\",\n"
      << "  \"rgb_source\": \"colour module V4L2 buffers: ISP NV12 output, before the Arcturus provider's GPU look/denoise\",\n"
      << "  \"rgb_note\": \"left = passthrough_left (/dev/video0), right = passthrough_right (/dev/video3); raw sensor orientation (rotate right 90 cw, left 90 ccw to view upright); NV12 full range (driver: sRGB colorspace, full quantization)\",\n"
      << "  \"rgb_scale_intrinsics\": \"scale 2: f' = f/2, c' = (c + 0.5)/2 - 0.5\",\n"
      << "  \"ir_mid_offset_ms\": " << o.irMidOffsetMs << ",\n  \"rgb_mid_offset_ms\": " << o.rgbMidOffsetMs << ",\n"
      << "  \"rgb_mid_offset_measured\": false,\n"
      << "  \"rgb_all\": " << (o.rgbAll ? "true" : "false") << ",\n"
      << "  \"pairing\": \"" << (o.rgbAll ? "every colour frame recorded (rgb_frame numbering); matches.jsonl gives, per NIR frame, the colour frame whose left end of readout - rgb_mid_offset is closest to the NIR mid-exposure"
                                       : "per NIR exposure, the colour pair whose left end of readout is closest to NIR mid-exposure + rgb_mid_offset") << "\",\n"
      << "  \"clocks\": \"*_raw_ns CLOCK_MONOTONIC_RAW, *_mono_ns CLOCK_MONOTONIC; all are V4L2 end of readout; matching uses the raw clock\",\n"
      << "  \"cpus\": \"" << o.cpus << "\",\n"
      << "  \"settle_ms\": " << o.settleMs << ",\n  \"hand_feed\": " << (o.handFeed.empty() ? "false" : "true") << extra << "\n}\n";
}

// Polls pidfds of every process whose camera FDs we duplicated (XRService, vrcompositor, CameraControl).
// When one exits, capture must close its duplicates at once: they keep the dead owner's V4L2 queues
// streaming, so the restarted XRService fails VIDIOC_STREAMON with EBUSY and aborts (seen 2026-12-03).
class OwnerWatch {
public:
    explicit OwnerWatch(const std::vector<int>& pids) {
        for (int pid : pids) {
            if (pid <= 0) continue;
            bool dup = false;
            for (const auto& w : watched_) dup |= w.second == pid;
            if (dup) continue;
            const int fd = int(syscall(434 /* pidfd_open */, pid, 0));
            if (fd >= 0) watched_.emplace_back(fd, pid);
        }
        thread_ = std::thread([this] { run(); });
    }
    ~OwnerWatch() {
        stop_ = true;
        thread_.join();
        for (auto& w : watched_) close(w.first);
    }

private:
    void run() {
        std::vector<pollfd> fds;
        for (auto& w : watched_) fds.push_back({w.first, POLLIN, 0});
        while (!stop_) {
            if (::poll(fds.data(), fds.size(), 10) > 0) {
                for (size_t i = 0; i < fds.size(); ++i)
                    if (fds[i].revents) {
                        ownerExited = watched_[i].second;
                        running = false;
                        return;
                    }
            }
        }
    }
    std::vector<std::pair<int, int>> watched_;  // (pidfd, pid)
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

int main(int argc, char** argv) {
    Options o;
    try {
        parse(argc, argv, o);
    } catch (const std::exception& e) {
        std::cerr << "frame_capture: " << e.what() << "\n";
        usage();
        return 2;
    }
    std::signal(SIGINT, stopSignal);
    std::signal(SIGTERM, stopSignal);
    std::signal(SIGPIPE, SIG_IGN);
    if (o.cpus != "all") {  // set before any thread starts, so every thread inherits it
        cpu_set_t set;
        CPU_ZERO(&set);
        std::stringstream list(o.cpus);
        for (std::string part; std::getline(list, part, ',');) {
            const auto dash = part.find('-');
            const int a = std::stoi(part.substr(0, dash)), b = dash == std::string::npos ? a : std::stoi(part.substr(dash + 1));
            for (int c = a; c <= b; ++c) CPU_SET(c, &set);
        }
        if (sched_setaffinity(0, sizeof set, &set) != 0) std::cerr << "warning: could not pin to CPUs " << o.cpus << "\n";
    }

    FILE* hand = nullptr;
    if (!o.handFeed.empty()) {
        hand = o.handFeed == "-" ? stdout : std::fopen(o.handFeed.c_str(), "wb");
        if (!hand) {
            std::cerr << "cannot open hand feed " << o.handFeed << "\n";
            return 1;
        }
    }
    // Logs go to stderr so stdout can be the hand feed.
    std::ostream& log = std::cerr;

    std::optional<IrPairCapture> ir;
    if (o.ir) {
        ir.emplace(o.continuous ? IrPairCapture::ExposureMode::Continuous : IrPairCapture::ExposureMode::Alternating);
        if (!ir->initialize()) {
            log << "NIR capture: " << ir->lastError() << " (needs XRService and kernel.yama.ptrace_scope=0, or sudo)\n";
            return 1;
        }
    }
    std::optional<RawColorCapture> rgbCap;
    if (o.rgb) {
        rgbCap.emplace();
        if (!rgbCap->initialize()) {
            log << "colour capture: " << rgbCap->lastError() << " (is passthrough on?)\n";
            return 1;
        }
    }
    std::vector<int> owners;
    if (o.ir) owners.push_back(V4l2CaptureClock::findXrServicePid());
    if (o.rgb) owners.push_back(rgbCap->ownerPid());
    if (const char* extra = std::getenv("FRAME_CAPTURE_WATCH_PID")) owners.push_back(std::atoi(extra));  // tests
    auto watch = std::make_unique<OwnerWatch>(owners);
    if (o.record) {
        fs::create_directories(o.out);
        writeSession(o, "");
    }

    Stats stats;
    std::unique_ptr<Writer> writer;
    if (o.record) writer = std::make_unique<Writer>(o, stats);
    std::unique_ptr<ColorStage> color;
    std::unique_ptr<ColorAllStage> colorAll;
    if (o.rgb && o.ir && o.record) {
        if (o.rgbAll) colorAll = std::make_unique<ColorAllStage>(o, *rgbCap, writer.get(), stats);
        else color = std::make_unique<ColorStage>(o, *rgbCap, writer.get(), stats);
    }

    const auto start = std::chrono::steady_clock::now();
    auto lastStats = start, lastDiskCheck = start;
    int index = 0;
    int64_t lastIrTs = 0, lastRgbEof = 0;
    bool streamLost = false;
    auto lostSince = start;
    const bool handOk = hand != nullptr;
    std::string stopReason = "signal";
    log << "[frame_capture] " << (o.ir ? "NIR" : "") << (o.ir && o.rgb ? " + " : "") << (o.rgb ? "colour" : "")
        << (hand ? " + hand feed" : "") << (o.record ? " -> " + o.out.string() : " (not recording)") << std::endl;

    while (running) {
        const auto now = std::chrono::steady_clock::now();
        if (o.seconds && now - start >= std::chrono::seconds(o.seconds)) { stopReason = "duration"; break; }
        if (o.maxFrames && index >= o.maxFrames) { stopReason = "max_frames"; break; }
        if (o.record && now - lastDiskCheck > std::chrono::seconds(1)) {
            lastDiskCheck = now;
            if (freeGb(o.out) < o.minFreeGb) { stopReason = "disk_low"; log << "free space below " << o.minFreeGb << " GB; stopping\n"; break; }
        }
        if (o.statsEvery > 0 && now - lastStats > std::chrono::duration<double>(o.statsEvery)) {
            lastStats = now;
            std::lock_guard<std::mutex> lock(stats.mutex);
            const double secs = std::chrono::duration<double>(now - start).count();
            log << std::fixed << std::setprecision(1) << "[frame_capture] " << secs << " s frames " << stats.frames << " ("
                << stats.frames / std::max(secs, 1e-3) << " fps) written " << stats.written << " dropped "
                << stats.droppedQueue << " rgb " << stats.rgbFrames << " rgb_missing " << stats.rgbMissing << " out_of_sync " << stats.rgbOutOfSync << std::setprecision(2)
                << " |nir-rgb| p50 " << pct(absValues(stats.exposureSkewMs), 0.5) << " p90 "
                << pct(absValues(stats.exposureSkewMs), 0.9) << " ms, queue " << (writer ? writer->pending() : 0)
                << ", " << std::setprecision(0) << stats.bytes / 1e6 << " MB" << std::endl;
        }

        Frame f;
        if (o.ir) {
            if (!ir->grab(f.ir, 300)) {
                if (!streamLost) {
                    log << "NIR stream waiting: " << ir->lastError() << std::endl;
                    lostSince = std::chrono::steady_clock::now();
                }
                streamLost = true;
                // XRService restarts the tracking cameras (standby, recovery) and may reopen the nodes:
                // re-attach every 2 s until frames flow again.
                if (running && std::chrono::steady_clock::now() - lostSince > std::chrono::seconds(2)) {
                    lostSince = std::chrono::steady_clock::now();
                    ir.emplace(o.continuous ? IrPairCapture::ExposureMode::Continuous : IrPairCapture::ExposureMode::Alternating);
                    if (ir->initialize()) log << "NIR re-attached" << std::endl;
                    else log << "NIR re-attach failed: " << ir->lastError() << std::endl;
                    std::lock_guard<std::mutex> lock(stats.mutex);
                    ++stats.irReattach;
                }
                continue;
            }
            if (streamLost) log << "NIR stream back" << std::endl;
            streamLost = false;
            if (handOk && !feedHand(hand, f.ir)) {
                // The driver relay closed (viewer stopped): end the session, as stream_nir_pairs did.
                log << "hand feed closed; stopping\n";
                stopReason = "hand_feed_closed";
                break;
            }
            if (!o.record) continue;
            const int64_t toMono = f.ir.leftMonotonicNs - f.ir.leftTsNs;
            f.irLeftMonoNs = f.ir.leftMonotonicNs;
            f.irRightMonoNs = f.ir.rightTsNs + toMono;
            f.irMidNs = f.ir.leftTsNs - int64_t(o.irMidOffsetMs * 1e6);  // CLOCK_MONOTONIC_RAW, as colour
            if (lastIrTs) {
                std::lock_guard<std::mutex> lock(stats.mutex);
                stats.irPeriodMs.push_back((f.ir.leftTsNs - lastIrTs) * 1e-6);
            }
            lastIrTs = f.ir.leftTsNs;
            f.hasIr = true;
            f.index = ++index;
            if (color) {
                f.rgbTargetEofNs = f.irMidNs + int64_t(o.rgbMidOffsetMs * 1e6);
                if (!color->add(std::move(f))) {
                    std::lock_guard<std::mutex> lock(stats.mutex);
                    ++stats.droppedQueue;
                }
            } else {
                ColorStage::submit(o, writer.get(), stats, std::move(f));
            }
        } else {
            // Colour only: every pair with --rgb-all, else paced to --rgb-fps on the camera clock.
            RawColorPair p;
            if (!rgbCap->newest(p, 200)) continue;
            if (!o.rgbAll && lastRgbEof && p.leftRawNs - lastRgbEof < int64_t(0.75e9 / o.rgbFps)) continue;
            lastRgbEof = p.leftRawNs;
            takeColor(o, *rgbCap, p, f);
            f.index = ++index;
            ColorStage::submit(o, writer.get(), stats, std::move(f));
        }
    }
    if (ownerExited) {
        stopReason = "camera_owner_exited";
        log << "camera owner pid " << ownerExited << " exited; releasing camera handles\n";
    }
    color.reset();   // finishes queued colour requests (bounded by their timeouts)
    colorAll.reset();
    // Close every duplicated camera FD before the (slower) write drain, so a restarting owner can stream.
    ir.reset();
    const uint64_t rgbTorn = rgbCap ? rgbCap->tornCopies() : 0;
    rgbCap.reset();
    watch.reset();
    if (writer) writer->finish();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (hand && hand != stdout) std::fclose(hand);
    if (!o.record) return 0;

    std::lock_guard<std::mutex> lock(stats.mutex);
    if (o.rgbAll && o.ir && o.rgb) {
        // Best colour frame per NIR frame: nearest colour end of readout - offset to the NIR mid-exposure.
        auto rgb = stats.rgbEofs;
        std::sort(rgb.begin(), rgb.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        std::sort(stats.irMids.begin(), stats.irMids.end());
        std::ofstream matches(o.out / "matches.jsonl");
        matches << std::fixed << std::setprecision(3);
        const int64_t off = int64_t(o.rgbMidOffsetMs * 1e6);
        for (const auto& [irIndex, mid] : stats.irMids) {
            if (rgb.empty()) break;
            const size_t at = size_t(std::lower_bound(rgb.begin(), rgb.end(), mid + off,
                                                      [](const auto& a, int64_t t) { return a.second < t; }) - rgb.begin());
            std::vector<std::pair<double, int>> near;  // (skew ms, rgb index) of the frames either side
            for (size_t c = at ? at - 1 : 0; c < rgb.size() && c <= at + 1; ++c)
                near.emplace_back(((rgb[c].second - off) - mid) * 1e-6, rgb[c].first);
            std::sort(near.begin(), near.end(), [](const auto& a, const auto& b) { return std::fabs(a.first) < std::fabs(b.first); });
            const bool sync = std::fabs(near[0].first) <= o.maxSkewMs;
            stats.exposureSkewMs.push_back(near[0].first);
            if (!sync) ++stats.rgbOutOfSync;
            matches << "{\"frame\":" << irIndex << ",\"rgb_frame\":" << near[0].second << ",\"skew_ms\":" << near[0].first
                    << ",\"rgb_in_sync\":" << (sync ? "true" : "false");
            if (near.size() > 1) matches << ",\"second_rgb_frame\":" << near[1].second << ",\"second_skew_ms\":" << near[1].first;
            matches << "}\n";
        }
    }
    const auto absSkew = absValues(stats.exposureSkewMs);
    std::ostringstream s;
    s << std::fixed << std::setprecision(3) << "{\n  \"stop_reason\": \"" << stopReason << "\",\n  \"seconds\": " << secs
      << ",\n  \"frames\": " << stats.frames << ",\n  \"written\": " << stats.written << ",\n  \"ir_frames\": " << index
      << ",\n  \"fps\": " << index / std::max(secs, 1e-3) << ",\n  \"dropped_queue_full\": " << stats.droppedQueue
      << ",\n  \"rgb_mode\": \"" << (o.rgbAll ? "all (60 Hz), best match in matches.jsonl" : "matched per NIR frame") << "\""
      << ",\n  \"rgb_frames\": " << stats.rgbFrames << ",\n  \"rgb_fps\": " << stats.rgbFrames / std::max(secs, 1e-3)
      << ",\n  \"rgb_torn_copies\": " << rgbTorn << ",\n  \"rgb_missing\": " << stats.rgbMissing << ",\n  \"rgb_out_of_sync\": " << stats.rgbOutOfSync
      << ",\n  \"max_skew_ms\": " << o.maxSkewMs << ",\n  \"ir_reattach\": " << stats.irReattach << ",\n  \"write_failures\": " << stats.writeFailures
      << ",\n  \"rgb_skipped_camera_sequences\": " << stats.rgbSkipped << ",\n  \"bytes\": " << stats.bytes
      << ",\n  \"nir_rgb_exposure_skew_ms\": {\"mean\": "
      << (stats.exposureSkewMs.empty() ? NAN : std::accumulate(stats.exposureSkewMs.begin(), stats.exposureSkewMs.end(), 0.0) / double(stats.exposureSkewMs.size()))
      << ", \"abs_p50\": " << pct(absSkew, 0.5) << ", \"abs_p90\": " << pct(absSkew, 0.9) << ", \"abs_max\": " << pct(absSkew, 1.0)
      << "},\n  \"rgb_left_right_ms\": {\"abs_p50\": " << pct(absValues(stats.rgbLrMs), 0.5) << ", \"abs_max\": " << pct(absValues(stats.rgbLrMs), 1.0)
      << "},\n  \"ir_left_right_ms\": {\"abs_p50\": " << pct(absValues(stats.irLrMs), 0.5) << ", \"abs_max\": " << pct(absValues(stats.irLrMs), 1.0)
      << "},\n  \"ir_period_ms\": {\"p50\": " << pct(stats.irPeriodMs, 0.5) << ", \"p99\": " << pct(stats.irPeriodMs, 0.99)
      << "}\n}\n";
    std::ofstream(o.out / "summary.json") << s.str();
    log << s.str();
    return stats.written ? 0 : 1;
}
