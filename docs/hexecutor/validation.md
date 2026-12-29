# Hexecutor validation and device evidence

The portable CTest suite checks graph validation and arithmetic, the broker socket and scheduler, the XRService conversion and shim ABIs, and memory growth and rollback with injected backends. The Hexagon simulator exercises actual HVX/HMX instructions and compares selected kernels and whole graphs with portable or recorded oracles. Device tests additionally cover firmware ownership, actual clock and DMA behavior, and cleanup. Use the [development commands](../development.md#practical-local-checks) and [measurement guide](performance.md#measuring-changes).

| Check | Source |
| --- | --- |
| HXFG structure, allocation and numerical cases | [Graph tests](../../hexecutor/tests/test_tensor_graph.cpp), [tensor simulator](../../hexecutor/build-scripts/test_tensor_sim.sh) |
| RoPE, quantized matvec and staged decode | [LFM simulator](../../hexecutor/build-scripts/test_lfm_sim.sh) |
| Broker admission, expiry, replacement, persistent state and release | [Broker tests](../../hexecutor/tests/test_broker.cpp) |
| Model slots, failed jobs, lost devices and per-boot loader history | [Backend tests](../../hexecutor/tests/test_session_backend.cpp) |
| Guest mode with slow, failed and stuck jobs and killed sessions on a simulated `dsp_service` (Linux) | [Guest session tests](../../hexecutor/tests/test_guest_session.cpp) |
| What the guest images link, and that the third-party runtime files are unmodified | [Image check](../../hexecutor/native/runtime/check_images.py), run by `build_guest.sh` |
| Guest runtime math: edge cases, and DSP results against the host build | [Math test](../../hexecutor/tests/test_guest_math.c), `hexecutor/build-scripts/test_guest_runtime_sim.sh` |
| Release inputs, link audit, license texts and the installer | [Release test](../../hexecutor/packaging/test_release.sh), [container test](../../hexecutor/packaging/test_guest_install.sh) |
| FeatureNN/Gazenet mailbox conversion and shim dispatch | [Mailbox test](../../hexecutor/tests/test_xrservice_featurenn.cpp), [shim test](../../hexecutor/tests/test_xrservice_broker_shim.cpp) |
| Allocation rollback and dynamic leases | [Kernel core test](../../hexecutor/tests/test_cdsp_mem_core.cpp), [host manager test](../../hexecutor/tests/test_dynamic_cdsp_mem.cpp), [device checklist](dynamic-memory.md#verification) |

## Guest recovery tests

Run `ctest --test-dir build -R '^guest_session$' --output-on-failure` on Linux. The test uses a simulated `dsp_service` and skips if the abstract socket is occupied. It kills a child process with a real guest session, checks cleanup before the next client and on session open, and verifies that another app can run. It also checks that an unmarked lock, unknown payload or worker still running prevents cleanup. The backend tests cover changing loaders within and across boots, including records without a boot ID.

On 2026-12-29 a separate Linux ARM64 simulation ran `hexecutord --guest` with two HXB1 clients. After a mid-job kill the replacement daemon returned the mailbox from `(3,1,4)` with a callback to `(1,0,1)` without one before the first client connected. The next job succeeded. This tests the host and socket protocol. The simulated workers do not execute the guest image.

## Guest runtime

The guest images no longer link the Hexagon Tools' libraries. [Their own runtime](../../hexecutor/native/runtime/README.md) replaces them. The [unworn Frame tests](#guest-runtime-on-frame) cover arithmetic, job limits and recovery. The kernel-module images still use the toolchain's libraries.

Measured on the simulator against the previous library:

- Rounding, square root, minimum, maximum and division are bit-identical.
- `expf`, `logf`, `sinf` and `cosf` differ by about 1 ulp on some inputs. `powf` differs by a few ulp.
- Double `sin`, `cos` and `pow`, used by RoPE, differ by up to 2 ulp and are identical after conversion to `float` in the tested ranges.
- These differences are intended:

| Input | Previous library | Now |
| --- | --- | --- |
| `expf` on overflow or +inf | about 1.70 | +inf |
| `expf(NaN)` | 0 | NaN |
| `logf(+inf)` | 88.72 | +inf |
| `sinf(-0)` | +0 | -0 |
| `cosf` near its zeros above about 10,000 | up to millions of ulp off | within 1.6 ulp |
| `sinf` and `cosf` of finite arguments of 2^31 and above | infinity | correct value |
| `powf` with a power-of-two base | could depend on leftover stack contents | depends only on the arguments |

Float outputs can therefore differ in the last bits from those of the previous images. Compare them with the CPU reference using the usual tolerance, not with old output files byte for byte.

### Headset checklist for new guest images

Run this on the exact files that will be released, and record the hashes with the results.

1. Compare `sha256sum` of `engine_guest.elf` and `bootstrap_guest.elf` on the headset with `GUEST_LINK_AUDIT`. Confirm that the loader is the validated one and that the firmware is the supported version.
2. Restart the headset if it has run another loader. Before the first job and after the service stops, check the DSP with the read-only `hexecutor/benchmarks/dsp_state.py`. Control must read `(1,0,1)`, the callback must be clear, and the loader, payload and arena regions must be zero.
3. Compare outputs with the CPU reference for float32, FP16 and INT8 models. INT8 must match byte for byte. Include graphs that use exp, log, sin, cos, pow, RoPE and softmax, since those call the new code.
4. Compare the DSP time per job with the previous guest images on the same models, clocks and headset state.
5. Wear the headset with eye tracking active while jobs run. Check that eye tracking keeps its rate and that the controllers still track, with the stock controller FeatureNN enabled.
6. Kill a client in the middle of a job, then the daemon, and check that the next job succeeds. Repeat the DSP state check.

## Recorded Frame results

### Guest runtime on Frame

On 2026-12-29 the Frame ran the guest build from `069d9bb` on Linux `7.2.0-g72c2485b7cd2`, unworn, with controller FeatureNN disabled. The host verified the SteamVR CDSP firmware. These are the SHA-256 digests of the tested files.

| File | SHA-256 |
| --- | --- |
| SteamVR `cdsp_sm8650.mbn` | `4f9fd567eb582c24f1f960a6525fafb0bd75733223ffa7ce8d6541cfd2a62b1c` |
| `hexecutord` | `3f47046e40e1770a331b62491480bf9c7602b83b22effcd623caa4ea61363dd2` |
| `qd_loader.elf` | `828ca0638750a6d8b69b3aaa536cb6c23508ce821b2333e270b455c321414572` |
| `bootstrap_guest.elf` | `828130771ca4dd398edaa8802eb7fafeee6a082936bb92bbaa46fb3735dc7f9f` |
| `engine_guest.elf` | `f0cc90cdd3fb3683dc4c7261d480aeb3d57e42ed21df6e85ff641c22ae88c141` |
| Previous engine | `9afb65b5c1e8154452cd18100cd878985cc144ab3cb36358f8055ea77fbb900d` |

The same host ran the new, previous, previous and new engines in that order. Each batch repeated one seeded input 12 times per graph. The table gives maximum absolute error against the CPU reference and median DSP milliseconds per batch excluding the first job. Clocks were uncontrolled. These samples do not establish a speedup.

| Graph | Error on both engines | New (ms) | Previous (ms) |
| --- | --- | --- | --- |
| FP16 exp, log, sin, cos, pow, RoPE and softmax | 0.002013 | 0.604, 0.606 | 0.701, 0.701 |
| FP16 small graph | 0.002302 | 0.592, 0.595 | 0.591, 0.591 |
| INT8 EVPR, nine layers | Byte-exact | 10.308, 10.300 | 10.222, 10.220 |

Both engines exceeded the initial `1e-5` threshold on the FP16 math graph. The table uses the small graph's `0.005` tolerance for both FP16 cases. With `--precise --f32`, both engines completed 12 math jobs within `4.77e-7` of the reference and stopped the first small-graph job at the 40 ms guest limit. FP32 small-graph accuracy remains unverified.

**Recovery.** Separate runs sent SIGKILL to a client mid-job, to the idle daemon with a session installed and to the daemon mid-job. The mid-job tests observed control `(3,1,4)`, callback `0x87606000` and a worker signed in for the current sequence. The surviving daemon handled the next client. After each daemon kill, a fresh daemon cleaned up before any client connected. All three next INT8 jobs matched the CPU byte for byte. Before and after each run and before reconnecting to each replacement daemon, control was `(1,0,1)`, callback zero, and the loader, payload and arena were zero.

### Earlier Frame results

The following guest-mode results belong to the previous guest images.

- **2026-11-17.** CPU readback across the 512 MiB lease had zero mismatches. Read-only chunk-map probes covered 128, 256 and 512 MiB on the recorded firmware. This established visibility for those probe windows. [Memory validation](dynamic-memory.md#verification)
- **2026-11-18.** Portable tests on a Frame passed for graph arithmetic, the memory core, dynamic host sizing, the broker and XRService shim/adapter. On the CDSP the palm regression ran at 2.24 ms and the tested attention block took 2.85 ms FP16 and 3.58 ms FP32. Standalone RMSNorm, RoPE and quantized linear matched the reference bit for bit on the recorded F32 path. A failure during persistent-state testing left the firmware at `(2,1,4)` and ended that run before the remaining ops, large-constant fixture, module reload and live XRService checks completed. Treat that as a past incident with a specific artifact set.
- **2026-11-19.** Staged tensor decode exercised a 1,280 MiB lease with a matched 80-slot engine. This provides large-window evidence for that firmware and workload. Verify the configured maximum separately. [Dynamic memory checks](dynamic-memory.md#recorded-evidence-and-release-checks)
- **2026-12-29.** Guest mode ran about 9,700 jobs from two float32 models and an INT8 one, including with the headset worn and eye tracking active. Outputs matched the CPU reference and the DSP was clean after every run. A separate slow-job test at `0d15c12` stopped nine jobs and the other client returned 249 correct results. [Results and limits](broker.md#frame-results-2026-12-29)

## Coverage to establish on Frame

- Repeat the [headset checklist](#headset-checklist-for-new-guest-images) if the release binaries change.
- Verify recovery after sleep during a job and test the installer’s privileged step. Check the mailbox, callback and guest buffer before reconnecting. Repeat with stock controller FeatureNN enabled and check controller and eye tracking.
- Confirm the exact kernel, firmware identity, window, model artifacts, client state and matching engine/bootstrap/probe before each run.
- Recheck operand layout and output agreement on representative captures. For broker workloads measure mixed jobs, queue deadlines, idle release/reset and device recovery. For stock XRService jobs verify real tracking quality and the firmware/VTCM handoff. [XRService bridge](xrservice-broker-bridge.md)
- Check state and ownership after normal close, signal exit and failure. For dynamic leases confirm rollback and shrink to the baseline on the target kernel. For stateful graphs check reset and loss/recovery separately from first-token accuracy. [Session recovery](operations.md#failure-handling)
