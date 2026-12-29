# CDSP broker

`hexecutord` is the native C++ daemon for sharing one HXFG tensor session or one Q16P session. It serves frame hand trackers, dynamically registered graphs such as ExecuTorch delegates, and optional XRService adapters. The application depth worker uses its own prepared QDRX/NPRG engine. A combined prepared-depth and tensor engine would require a shared dispatch and private-memory layout. [Native API](api.md), [XRService bridge](xrservice-broker-bridge.md)

## Client and scheduling contract

- Clients connect on a Unix stream socket and send length-prefixed messages with inline input/output bytes. A client can check protocol compatibility with `hello()`, inspect availability/mode/load with `status()`, open a `StreamSpec` against a registered graph, and use `submit`/`wait`/`wait_for` or synchronous `run`. The public API is in [broker.hpp](../../hexecutor/include/hexecutor/broker.hpp).
- Server socket I/O is non-blocking with bounded per-connection outbound queues and read/write stall timeouts (`ServerOptions::client_io_timeout_ms`, `max_client_outbox_frames`, `max_client_outbox_bytes`), so a stalled or unreading client is dropped rather than blocking other clients or `release_device()`.
- The daemon preflights startup `--graph NAME=IMAGE,CONSTANTS` programs and supports HXFG runtime registration. At most eight active graphs share one session. Dynamic registrations are deduplicated by SHA-256 of `(image, constants)` without closing an open session, and dynamic slots are reclaimed when the last owning/streaming client disconnects. [Daemon](../../hexecutor/host/cpp/hexecutord.cpp)
- One executor runs jobs by earliest deadline, with tracking, interactive and bulk priority used as a tie-breaker. It expires queued jobs before dispatch and can replace an older queued job for a latest-only stream. Queue depth is bounded per stream, per client, and globally; overflow replies immediately with `Status::busy`.
- Admission uses measured steady-state execution time (excluding one-off session-open setup time) or the client's `cost_hint_ms`, against the configured utilization limit (default `0.7`). Periodic streams (`period_ms > 0`) on an unmeasured graph require a positive `cost_hint_ms`. [Scheduler](../../hexecutor/host/cpp/broker.cpp)
- `hexecutord --socket PATH --reference` serves every job from the portable CPU reference (`tensor_reference.cpp`) and never opens the device; it takes no loader, engine or wake options and refuses the XRService adapters. Use it to develop and check clients away from a headset. It is slow (the EVPR graph takes about 0.8 s a job) and says nothing about DSP numerics or timing.
- `--idle-close-ms` defaults to 2000. Idle close can release an ordinary tensor session. Adapter holds and persistent-state graphs keep it open. A disconnect drops that client's queued work, streams, and dynamic graph ownership. Isolated per-job failures where `Session::close()` verifies a clean device restore fail only that job; unrecovered device/transport faults lock out the daemon until recovery and report `available = false` in `STATUS`. [Failure handling](operations.md#failure-handling)

## Wire protocol (`HXB1`)

Clients that do not link the C++ library can speak the Unix stream socket protocol directly. All integers and IEEE-754 `double` fields are little-endian. Every message is a 32-byte header followed by `count` length-prefixed parts (`count <= 16`, each part `<= 64 MiB`, total payload `<= 128 MiB`):

```text
Header (32 bytes):
  uint32 magic   = 0x31425848 ("HXB1")
  uint32 type    (message type below)
  uint32 stream  (stream id, or 0 for connection-level messages)
  uint32 count   (number of parts that follow)
  uint64 ticket  (client-chosen request id echoed in replies)
  uint64 value   (type-specific scalar value)

Part[i] (repeated `count` times):
  uint64 length
  uint8  bytes[length]
```

| Type | ID | Direction | `stream` / `value` | Parts |
| --- | ---: | --- | --- | --- |
| `OPEN` | 1 | C → S | `0` / `0` | `[0]` UTF-8 graph name; `[1]` `uint32 cls`, `uint32 latest_only`, `double period_ms`, `double deadline_ms`, `double cost_hint_ms` |
| `OPENED` | 2 | S → C | assigned `stream` / `0` | `[0]` `uint32 n_in`, `uint32 n_out`, `uint64 in_bytes[n_in]`, `uint64 out_bytes[n_out]` |
| `ERROR` | 3 | S → C | `stream` or `0` / `0` | `[0]` UTF-8 error message |
| `SUBMIT` | 4 | C → S | `stream` / `0` | `[0..n_in-1]` raw input tensor buffers |
| `RESULT` | 5 | S → C | `stream` / `Status` (`0` ok, `1` replaced, `2` expired, `3` error, `4` busy) | `[0]` `double queue_ms`, `double run_ms`, `double dsp_ms`; `[1]` UTF-8 error text; `[2..]` raw output buffers |
| `CLOSE` | 6 | C → S | `stream` / `0` | none |
| `RESET` | 7 | C → S | `0` / `0` | none |
| `RESET_DONE` | 8 | S → C | `0` / `0` | none |
| `REGISTER` | 9 | C → S | `0` / `0` | `[0]` HXFG image bytes; `[1]` constants bytes |
| `REGISTERED` | 10 | S → C | `0` / `0` | `[0]` assigned UTF-8 graph name |
| `HELLO` | 11 | C → S | `0` / `protocol_version` (`1`) | optional `[0]` UTF-8 client name (max 128 bytes) |
| `WELCOME` | 12 | S → C | `0` / server `protocol_version` (`1`) | `[0]` `uint32 protocol_version`, `uint32 mode` (`0` exclusive, `1` guest, `2` reference), `uint32 features` (`bit 0` status, `bit 1` busy) |
| `STATUS` | 13 | C → S | `0` / `0` | none (answered immediately on the I/O thread without waiting for running jobs) |
| `STATUS_REPLY` | 14 | S → C | `0` / `available` (`0`/`1`) | `[0]` `uint32 protocol_version`, `uint32 mode`, `uint32 flags` (`bit 0` available, `bit 1` device_held), `uint32 active_clients`, `uint32 active_streams`, `uint32 queued_jobs`, `double utilization`, `double utilization_limit`, `uint32 graph_count`; `[1]` UTF-8 error (empty when available); `[2]` `graph_count` × (`uint32 len` + UTF-8 name) |

`RESULT` frames can arrive asynchronously while waiting for `OPENED`, `REGISTERED`, `RESET_DONE`, `WELCOME`, or `STATUS_REPLY`; clients should demultiplex replies by `type` and `ticket`.

## Guest mode

`hexecutord --guest` runs each job as one short turn inside the DSP buffer that Valve's service already shares. It needs no `cdsp_mem` module, and eye tracking stays running. The protocol is unchanged; `WELCOME` and `STATUS_REPLY` report mode 1.

```sh
hexecutord --guest --socket /run/hexecutor/hexecutord.sock \
  --loader qd_loader.elf --engine engine_guest.elf --bootstrap bootstrap_guest.elf
```

`--socket` is required; the path above is the one the installed service uses. [Build the guest engine and bootstrap](../../hexecutor/build-scripts/build_guest.sh). `--guest` cannot be combined with `--long-wake` or the XRService adapters.

Limits, checked by `check_guest_programs()` ([executor.hpp](../../hexecutor/include/hexecutor/executor.hpp)):

| Resource | Limit |
| --- | --- |
| Programs | HXFG only, no persistent state, up to eight |
| Activation arena in VTCM | 6 MiB (`0x600000`) per graph |
| Images, constants and packed I/O | 5,603,328 bytes (`0x558000`, 5.34 MiB) for all registered graphs together, each part rounded up to 128 bytes |
| One job | 40 ms on the DSP; exceeding it fails the daemon's session |

Constants that several operators name are stored once. `REGISTER` checks the new graph beside every registered one and refuses it if they do not fit together, so a graph that is too large fails its own client only. `--reference --guest` applies the same limits on the CPU, away from a headset; that mode still reports 2.

A model with more weights than the pool has to be split: keep the part with most of the arithmetic on the DSP and run the rest in the client. Several smaller graphs do not help, because they share the pool. [Integer graphs](tensor-backend.md#integer-graphs) take a quarter of the float32 bytes.

## Q16P sessions

Pass `--qnn16-graph NAME=PROGRAM.q16p,CONSTANTS.q16c` for each startup graph and supply the QNN16 engine with the preserving four-worker tensor bootstrap. A Q16P session accepts only startup Q16P graphs. XRService adapters and dynamic registration require an HXFG session.

When the constants exceed the low DDR region, build [the QNN16 engine](../../hexecutor/build-scripts/build_qnn16.sh), [the tensor bootstrap, and its chunk probe](../../hexecutor/build-scripts/build_tensor.sh) with the same `HEXECUTOR_QDO_SLOTS`. Each slot maps 16 MiB. Set `HEXECUTOR_CHUNK_WINDOW_MB` to the matching size at launch. The Q16P session checks the artifact slot counts, requests and pins a lease covering that window, and then runs the probe. It can place constants at or above 128 MiB. The fixed private QNN16 scratch region is just under 8 MiB, and all graphs share just under 16 MiB for float32 exchange buffers. These limits are independent of the DDR window. A Q16P session skips automatic lease shrink when device cleanup cannot be verified.

## Persistent state

The session stores KV and causal convolution history in a dedicated DDR region. Compatible tensors may share storage by nonzero name hash. Routine wake rotation retains the mapped lease. A forced release records state loss and subsequent runs require a fresh state reset. On a shared-state backend, `Client::reset_state()` is refused while another client holds an active stream; a fatal transport error requires recovery of the failed daemon/session. Server stats include per-graph `state_bytes`. [Tensor state contract](tensor-backend.md#persistent-state-and-decode)

## Recorded measurements and wake policy

### Frame results, 2026-11-09

Hand tracker on a two-hand test image through `hexecutord` versus its own `Session`: outputs identical; 5.21 → 6.10 ms mean per frame. `hexecutor_broker_bench` puts the broker's own IPC overhead at 0.11–0.26 ms per job; the rest of the gap is per-job host work inside `Session::run`.

Shared resident records (`hx_fp16_share` in `native/tensor/fp16.c`, staged bitmask in `engine.c`) against the validated planar7 engine, both through the broker with the validated four-worker bootstrap. DSP time per job:

| Mix | Graph | planar7 | Shared records |
| --- | --- | ---: | ---: |
| landmark ↔ FeatureNN | landmark / FeatureNN | 2.36 / 1.48 ms | 1.20 / 0.59 ms |
| palm ↔ landmark | palm / landmark | 3.19 / 2.45 ms | 2.31 / 1.03 ms |
| landmark only, FeatureNN idle | landmark | 0.96 ms | 1.19 ms |

The alternating workload benefited from shared residency. An idle registered graph reduced the residency budget for the only active graph. The three-graph limit reported in that run applied to its old constant layout. For a new mix, preflight the actual pools with the matched engine and lease. [Tensor memory contract](tensor-backend.md#format-and-execution-contract)

### Wake rotation and the XRService tripwire

The once-a-second ~43 ms stall is the 1 s wake rotation. `HEXECUTOR_WAKE_TRACE` on a 1,000-job landmark run showed one rotation: workers exit 16.1 ms (VTCM restore 11.4 M cycles), host check 4.5 ms, re-wake 3.7 ms arrival plus 18.9 ms setup.

`hexecutord --long-wake SECONDS` raises the wake limit only when XRService keeps controller FeatureNN off the CDSP: the settings file must contain `FeatureNN.enableForLogic: false`, and the running XRService must have started after the file was last written. A watcher then follows `journalctl -t XRService`. Any line containing `cDSP`/`CDSP`, or an XRService restart, trips it. The daemon releases the device at once (`Server::release_device()`) and uses 1 s rotation for the rest of its life. On the Frame (2026-11-09), `--long-wake 30` ran 3,000 landmark jobs with no rotation and a 2.13 ms worst case. An injected `logger -t XRService "[CDSPRunner] …"` line released the device within 35 ms, the next job reopened the session in 410 ms, and rotations resumed. The tripwire reacts after XRService has logged; it limits exposure but cannot stop a dispatch that has already happened. A worn soak with a controller in use has not been done.

## Device validation

Measure camera-to-result time, deadline misses, and cleanup with the exact registered graph set. Run a sustained worn-session test with controller/gaze inputs for any enabled stock adapter. Confirm whether repeated graph switches exhaust the chosen VTCM residency budget before proposing admission rates. A combined prepared-depth engine, graph preemption and memfd client buffers remain design work.
