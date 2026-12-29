// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace hexecutor {
using Bytes = std::vector<uint8_t>;
// The DSP is stuck, or a session could not show that it left the DSP as it found it. Do not open
// another session: recover by hand first, usually with a reboot (docs/hexecutor/operations.md).
// Any other exception from Session means the DSP was not touched or was verifiably restored.
struct DeviceLost : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// Guest mode only: Valve's firmware held the DSP, so the job did not run. The session is unaffected.
struct BusyError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
enum class ScalarType { u8, i8, u16, i16, i32, f32, f16 };
struct TensorSpec {
    std::string name;
    ScalarType type;
    std::vector<size_t> shape;
    // u16 QNN16 outputs (Q16_IO_RAW_U16): value = (code - zero_point) * scale, as the DSP would compute it.
    float scale = 0.f;
    int32_t zero_point = 0;
    size_t bytes() const;
};
struct Buffer {
    const void *data;
    size_t bytes;
};
enum class Backend { qdrx_v1, tensor_f32, qnn16_f16 };
struct Program {
    std::filesystem::path image, constants;
    std::vector<TensorSpec> inputs, outputs;
    Backend backend = Backend::qdrx_v1;
    void validate() const;
};
struct Artifacts {
    std::filesystem::path loader, engine, bootstrap, chunk_probe;
    std::filesystem::path firmware = "/opt/steamvr/drivers/cv/bin/linuxarm64/cdsp_sm8650.mbn";
    std::string firmware_sha256 =
        "4f9fd567eb582c24f1f960a6525fafb0bd75733223ffa7ce8d6541cfd2a62b1c";
    std::filesystem::path prepared_program;
    double timeout_seconds = 120;
    // Longest time one firmware wake may stay held before the transport lets
    // the workers exit and wakes them again. Sessions up to 2.45 s have always
    // exited cleanly; 17.9 s and 46.5 s holds left the firmware at (2,0,8)
    // until reboot. Values above 2 s are for threshold experiments only.
    double max_wake_seconds = 1.0;
    bool tensor_hmx = true;
    bool tensor_fp16 = true; // Persistent blocked intermediates when the graph is supported.
    // Only the stock Gazenet broker adapter may keep the eye client running.
    bool keep_eye_running = false;
    // Memory reservation for CDSP: 0 = automatic based on workload requirements (min 128 MiB).
    size_t cdsp_memory_mb = 0;
    // Configurable persistent state region (0 = auto-allocated based on graph state tensors)
    size_t persistent_state_bytes = 0;
    uint32_t persistent_state_offset = 0;
    // Guest mode: short single-job turn-taking inside Valve's safe DMA tail
    // (0x1a22000..0x2000000) and VTCM < 0x31700000; needs no cdsp_mem and
    // never pauses eyetracking.
    bool guest_mode = false;
    double guest_max_wait_ms = 2.0;        // for Valve's jobs to finish, else BusyError
    double guest_job_timeout_ms = 40.0;    // for one job; a longer one is stopped and fails
    double guest_stop_timeout_ms = 5000.0; // for it to stop, else DeviceLost
};
// Read and preflight an HXFG image; the external I/O is compact float32 or int32, or uint8 for an
// integer graph (HX_CONV_U8 in native/tensor/graph.h).
Program load_tensor_program(const std::filesystem::path &image,
                            const std::filesystem::path &constants);
// Read and preflight a Q16P image (a lowered QNN FP16 run list) and its
// constant pool; external I/O is compact float32 NHWC. Runs on the tensor
// bootstrap with the qnn16 engine (Artifacts::engine).
Program load_qnn16_program(const std::filesystem::path &image,
                           const std::filesystem::path &constants);
// The limits of guest mode, checkable without a device or DSP artifacts: HXFG programs without
// persistent state, at most guest_vtcm_bytes of activations each, and images, constants and packed I/O
// that together fit guest_pool_bytes. Throws, naming the limit. Returns the pool bytes the set uses.
constexpr uint32_t guest_vtcm_bytes = 0x600000; // 6 MiB, below eye tracking's VTCM
constexpr uint32_t guest_pool_bytes = 0x558000; // 5.34 MiB, shared by every graph of the session
size_t check_guest_programs(const std::vector<Program> &programs);

// Why these HXFG programs cannot share one session, or an empty string when their images, arenas,
// constants and state fit where Session::open places them. Does not touch the device.
std::string tensor_capacity_problem(const std::vector<Program> &programs);
Bytes read_file(const std::filesystem::path &path);
// Bytes of persistent state (conv rings, KV caches) an HXFG image needs: the end of its furthest
// persistent tensor, zero when it has none. Bounds-checks the image's tensor table; throws on a
// malformed one. The state region is the host's to provide and keep between runs.
size_t persistent_state_extent(const Bytes &image);
std::string sha256(const Bytes &bytes);
Bytes load_elf(const Bytes &elf, uint32_t base, size_t capacity);
void verify_file(const std::filesystem::path &path, const std::string &expected);

// CPU reference execution of a tensor_f32 program (validation and `HexecutorBackend` reference mode;
// Session never falls back to it). Persistent tensors (conv rings, KV caches) live in a zero-initialised
// state region that is kept between run() calls and cleared by reset_state(), exactly as the device
// session keeps its state region.
class TensorReference {
  public:
    explicit TensorReference(const Program &program);
    ~TensorReference();
    TensorReference(const TensorReference &) = delete;
    TensorReference &operator=(const TensorReference &) = delete;
    std::vector<Bytes> run(const std::vector<Buffer> &inputs);
    void reset_state();
    size_t state_bytes() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// QDRX retains its four-input/two-output ABI. The tensor backend supports
// multiple graphs under one device lease, with graph-specific I/O contracts.
struct ExecutionProfile {
    uint64_t cycles = 0;
    uint64_t timer_ticks = 0; // Frame architectural timer: 19.2 MHz.
    uint32_t matrix_ops = 0;
    bool blocked_fp16 = false;
    std::vector<uint64_t> op_cycles;
};
class Session {
  public:
    // Everything the constructor checks about programs and artifacts, without touching the device.
    static void preflight(const std::vector<Program> &programs, const Artifacts &artifacts);

    // Constructors, run() and close() throw DeviceLost when the DSP needs recovery. After any other
    // exception from run(), call close(): it verifies the DSP and throws if that fails.
    Session(Program program, Artifacts artifacts);
    Session(std::vector<Program> programs, Artifacts artifacts);
    ~Session();
    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;
    std::vector<Bytes> run(const std::vector<Buffer> &inputs, size_t program_index = 0);
    // As run(), without copying the outputs: consume() gets read-only views of the outputs in the DSP exchange
    // memory, valid only during the call (the session stays locked). That memory is mapped write-combine, so
    // CPU reads are uncached: read each byte once, with wide loads, rather than copying it first. QNN16
    // sessions only; other backends pass views of copies.
    void run_view(const std::vector<Buffer> &inputs, size_t program_index,
                  const std::function<void(const std::vector<Buffer> &outputs)> &consume);
    const ExecutionProfile &profile() const;
    void reset_state();
    size_t state_bytes() const;
    void close();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace hexecutor
