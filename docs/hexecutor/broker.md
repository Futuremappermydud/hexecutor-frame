# CDSP broker

`hexecutord` is the native C++ daemon for sharing one HXFG tensor session or one Q16P session. It serves frame hand trackers, dynamically registered graphs such as ExecuTorch delegates, and optional XRService adapters. The application depth worker uses its own prepared QDRX/NPRG engine. A combined prepared-depth and tensor engine would require a shared dispatch and private-memory layout. [Native API](api.md), [XRService bridge](xrservice-broker-bridge.md)

## Client and scheduling contract

- Clients connect on a Unix stream socket and send [length-prefixed messages](#wire-protocol-hxb1) with inline input/output bytes. A client opens a `StreamSpec` against a registered graph and can use `submit` with `wait` or `wait_for`, or synchronous `run`. `hello()` returns the daemon's protocol, mode and version; `status()` returns its availability, load and graphs, even while a job runs. The public API is in [broker.hpp](../../hexecutor/include/hexecutor/broker.hpp).
- The daemon preflights startup `--graph NAME=IMAGE,CONSTANTS` programs, and clients can register HXFG graphs while it runs. [Model slots](#model-slots), [daemon backend](../../hexecutor/host/cpp/session_backend.cpp)
- One executor runs jobs by earliest deadline, with tracking, interactive and bulk priority used as a tie-breaker. It expires queued jobs before dispatch and can replace an older queued job for a latest-only stream. A queue deadline does not interrupt a running job. Guest mode has a separate execution limit. [Scheduler](../../hexecutor/host/cpp/broker.cpp)
- A submit is answered at once with `Status::busy` when 64 jobs are queued, 32 from the same client, or 8 on a stream without `latest_only`. A job also ends as `busy` in [guest mode](#guest-mode) when Valve's firmware holds the DSP. Either way it did not run and can be sent again.
- Admission uses the graph's measured run time, without the time spent opening a session, or the client's `cost_hint_ms`, against the configured utilization limit (default 0.7). A stream with a `period_ms` needs a positive `cost_hint_ms` until its graph has been measured.
- `hexecutord --socket PATH --reference` serves every job from the portable CPU reference (`tensor_reference.cpp`) and never opens the device; it takes no loader, engine or wake options and refuses the XRService adapters. Use it to develop and check clients away from a headset. It is slow (the EVPR graph takes about 0.8 s a job) and says nothing about DSP numerics or timing.
- `--idle-close-ms` defaults to 2000. An idle daemon closes the device session. In exclusive mode this lets eye tracking resume. Adapter holds keep it open, and so does saved state while a client still uses the graph it belongs to. A disconnect drops that client's queued work, streams and graphs.
- The server never waits for one client. A client that stops half way through a message, or does not read its replies, delays only itself; it is disconnected once 256 MiB of replies are waiting. At most 64 clients can connect.
- A second daemon on the same socket exits with an error and leaves the first one running.

## Model slots

One session holds at most eight graphs, all resident together. Their programs must fit in 15 MiB, their working memory in 16 MiB, and their weights plus saved state in 64 MiB, or more with [a larger device window](dynamic-memory.md). `tensor_capacity_problem()` checks this without a device. Guest mode has [smaller limits](#guest-mode).

- Clients that register the same graph share one slot. Graphs with saved state are never shared.
- A registered graph is in use until every client that registered it, or has a stream on it, has unregistered, closed or disconnected. Startup graphs are always in use.
- Unused graphs stay loaded, so an app that restarts finds its model ready. They are replaced, least recently used first, when a new graph needs the room.
- A graph that does not fit beside those in use is refused with `ErrorCode::capacity`, and nothing else changes. One that could never fit, or that the installed engine cannot run, gets `ErrorCode::model`.
- Adding a graph closes the device session. The next job opens it again, which takes about 0.4 s on the Frame, or 0.2 s in guest mode. Other clients' jobs wait for that.

## Failures

A job that fails closes the device session, and closing verifies that the DSP is as the session found it. What happens next depends on that check:

- **The DSP is in order.** The client gets `ErrorCode::device`, and the next job opens a new session. A graph that fails three times in a row is refused until a client registers it again, so one bad model cannot keep interrupting the others.
- **The DSP could not be verified, or its firmware is stuck.** The daemon refuses all further work with `ErrorCode::device_lost`, and `status()` reports `available = false` with the reason. That process never reopens the device. A new guest daemon can [recover an abandoned session](operations.md#guest-session-recovery) once the workers finish. Stuck firmware requires a headset restart.

`Session` reports the second case by throwing `DeviceLost`, and a job that did not run because the DSP was busy by throwing `BusyError`. A busy job does not close the session or count as a failure.

## Wire protocol (`HXB1`)

Clients that do not link the C++ library can speak the Unix stream socket protocol directly. All integers and IEEE-754 `double` fields are little-endian. Every message is a 32-byte header followed by `count` length-prefixed parts (`count <= 18`, each part `<= 64 MiB`, total payload `<= 128 MiB`):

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
| `ERROR` | 3 | S → C | `0` / [error code](#error-codes) | `[0]` UTF-8 error message |
| `SUBMIT` | 4 | C → S | `stream` / `0` | `[0..n_in-1]` raw input tensor buffers |
| `RESULT` | 5 | S → C | `stream` / `Status` (`0` ok, `1` replaced, `2` expired, `3` error, `4` busy) | `[0]` `double queue_ms`, `double run_ms`, `double dsp_ms`, `uint32` [error code](#error-codes), `uint32` reserved; `[1]` UTF-8 error text; `[2..]` raw output buffers |
| `CLOSE` | 6 | C → S | `stream` / `0` | none; no reply |
| `RESET` | 7 | C → S | `0` / `0` | none |
| `RESET_DONE` | 8 | S → C | `0` / `0` | none |
| `REGISTER` | 9 | C → S | `0` / `0` | `[0]` HXFG image bytes; `[1]` constants bytes |
| `REGISTERED` | 10 | S → C | `0` / `0` | `[0]` assigned UTF-8 graph name |
| `HELLO` | 11 | C → S | `0` / protocol version (`1`) | optional `[0]` UTF-8 client name, not used yet |
| `WELCOME` | 12 | S → C | `0` / protocol version (`1`) | `[0]` `uint32 protocol_version`, `uint32 mode` (`0` exclusive, `1` guest, `2` reference), `uint32 features` (`bit 0` status, `bit 1` busy, `bit 2` unregister); `[1]` UTF-8 daemon version |
| `STATUS` | 13 | C → S | `0` / `0` | none; answered at once, even while a job runs |
| `STATUS_REPLY` | 14 | S → C | `0` / `available` (`0`/`1`) | `[0]` `uint32 protocol_version`, `uint32 mode`, `uint32 flags` (`bit 0` available, `bit 1` device_held), `uint32 active_clients`, `uint32 active_streams`, `uint32 queued_jobs`, `double utilization`, `double utilization_limit`, `uint32 graph_count`; `[1]` UTF-8 reason (empty when available); `[2]` `graph_count` × (`uint32 len` + UTF-8 name) |
| `UNREGISTER` | 15 | C → S | `0` / `0` | `[0]` UTF-8 graph name; no reply |

`RESULT` frames can arrive while a client waits for `OPENED`, `REGISTERED`, `RESET_DONE`, `WELCOME` or `STATUS_REPLY`, so match replies by `type` and `ticket`. Accept longer records and extra parts than listed: later daemons may append fields.

Send `HELLO` first. A daemon that does not speak the client's protocol answers it with `ERROR`; one from before `HELLO` existed closes the connection, as any daemon does for a message it does not know.

### Error codes

| Code | Name | Meaning |
| ---: | --- | --- |
| 0 | `general` | See the message |
| 1 | `model` | This daemon cannot run the model |
| 2 | `capacity` | Other clients' models leave no room; it may work once they unload |
| 3 | `device` | The job failed and the DSP was put back in order; later jobs may work |
| 4 | `device_lost` | The DSP needs recovery, usually a reboot; nothing runs until then |
| 5 | `state_lost` | The model's saved state is gone; `RESET` starts it afresh |

## Guest mode

`hexecutord --guest` runs each job as one short turn inside the DSP buffer that Valve's service already shares. It needs no `cdsp_mem` module, and eye tracking stays running. The protocol is unchanged; `WELCOME` and `STATUS_REPLY` report mode 1. This is what [the installer](install.md) sets up.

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
| Images, constants and packed I/O | 5,603,328 bytes (`0x558000`, 5.34 MiB) for all loaded graphs together, each part rounded up to 128 bytes |
| One job | 40 ms, including the 3.4 ms [Valve's firmware takes](#sharing-the-dsp-with-valves-firmware). A longer one is stopped and fails with `ErrorCode::device`; other clients carry on |

Constants that several operators name are stored once. `REGISTER` checks the new graph beside those in use and refuses it if they do not fit together, so a graph that is too large fails its own client only. `--reference --guest` applies the same size limits on the CPU, away from a headset; that mode still reports 2.

A model with more weights than the pool has to be split: keep the part with most of the arithmetic on the DSP and run the rest in the client. Several smaller graphs do not help, because they share the pool. [Integer graphs](tensor-backend.md#integer-graphs) take a quarter of the float32 bytes.

### Sharing the DSP with Valve's firmware

Guest jobs and the jobs XRService posts to the same mailbox take turns through one ownership lock. A job waits up to 2 ms for it (`Artifacts::guest_max_wait_ms`) and otherwise ends as `busy`. The host hands the DSP back after the workers exit, including after an operator error. The eye tracker has [its own mailbox and hardware thread](memory-layout.md#stock-eye-tracking-thread-and-vtcm) and runs alongside.

About 3.4 ms of every job is [a benchmark loop in Valve's firmware](operations.md#firmware-dispatch-finding-2026-11-09) that runs before the engine does, so prefer one larger graph to several small ones.

At 40 ms (`guest_job_timeout_ms`) the host asks the engine to stop. The engine checks before every eighth operator. A single long operator can run past the limit. The host keeps the mailbox lock until all three workers exit, even when the firmware reports idle. If they take more than another 5 s (`guest_stop_timeout_ms`) or the firmware stays busy, the daemon reports `device_lost` and leaves the buffer in place.

If the daemon dies, the next guest daemon [checks for an abandoned session](operations.md#guest-session-recovery) before listening for clients. Reconnect, register the graphs again and open new streams. A service restart loses all previous registrations and model state.

### Frame results, 2026-12-29

Measured with guest engine `9afb65b5…`. The worn run preceded the slow-job fix. The other checks in the first table used a daemon with that fix. Control was `(1,0,1)`, the callback clear and the buffer zero before and after each run. About 9,700 jobs ran and none failed.

| Check | Result |
| --- | --- |
| Two float32 apps, 1,204 jobs | within 0.0044 of the CPU reference; about 5 ms round trip for 0.6 ms of DSP time |
| EVPR INT8 graph, 9 layers on the DSP | byte-identical to the CPU reference; 18.7 ms a frame against 63.2 ms on four CPU threads |
| 30 Hz and 60 Hz streams together, 20 s | nothing dropped |
| Ten apps killed in the middle of a job | the daemon and the other apps carried on |

With the headset worn, Valve's eye tracker kept its 90 jobs a second throughout. Its own jobs took longer under load, but stayed inside the 11.1 ms frame:

| Load beside eye tracking | Eye job p50 | p95 | Max |
| --- | ---: | ---: | ---: |
| None | 5.97 ms | 6.49 ms | 7.52 ms |
| Small model at 30 Hz | 6.07 ms | 6.75 ms | 7.79 ms |
| 15 ms model at 30 Hz | 6.04 ms | 7.27 ms | 8.08 ms |
| Both a 15 ms model at 30 Hz and a small one at 60 Hz | 6.67 ms | 7.33 ms | 8.56 ms |

A separate unworn run at `0d15c12` deliberately exceeded the 40 ms job limit nine times. A transpose job took up to 118.9 ms to stop. The daemon refused the graph after three consecutive failures. The second app got 249 of 249 correct results. Its longest wait rose from 5.5 ms to 365.9 ms during the test, including model loading, then fell to 6.2 ms. After shutdown the control words read `(1,0,1)`, the callback was clear and the checked regions were zero.

The [new guest runtime](validation.md#guest-runtime-on-frame) also recovered from idle and mid-job daemon kills on an unworn Frame. Stock controller tracking remains untested. XRService's controller FeatureNN was switched off for every run here, and [it shares the ownership lock](operations.md#xrservice-controller-featurenn-and-continuous-wakes).

## Q16P sessions

Pass `--qnn16-graph NAME=PROGRAM.q16p,CONSTANTS.q16c` for each startup graph and supply the QNN16 engine with the preserving four-worker tensor bootstrap. A Q16P session accepts only startup Q16P graphs. XRService adapters and dynamic registration require an HXFG session.

When the constants exceed the low DDR region, build [the QNN16 engine](../../hexecutor/build-scripts/build_qnn16.sh), [the tensor bootstrap, and its chunk probe](../../hexecutor/build-scripts/build_tensor.sh) with the same `HEXECUTOR_QDO_SLOTS`. Each slot maps 16 MiB. Set `HEXECUTOR_CHUNK_WINDOW_MB` to the matching size at launch. The Q16P session checks the artifact slot counts, requests and pins a lease covering that window, and then runs the probe. It can place constants at or above 128 MiB. The fixed private QNN16 scratch region is just under 8 MiB, and all graphs share just under 16 MiB for float32 exchange buffers. These limits are independent of the DDR window. A Q16P session skips automatic lease shrink when device cleanup cannot be verified.

## Persistent state

The session stores KV and causal convolution history in a dedicated DDR region. Compatible tensors may share storage by nonzero name hash. Because of that, only one client at a time can use graphs with saved state; a second one is refused with `ErrorCode::capacity`.

Routine wake rotation retains the mapped lease. Closing the session loses the state: a forced release, a failed job, or another client adding a graph. Runs of the graphs it belonged to then fail with `ErrorCode::state_lost` until `Client::reset_state()`; other graphs are unaffected. `reset_state()` clears the state of every graph, is refused while another client has a stream on one, and does nothing for a client that uses no graph with state. Server stats include per-graph `state_bytes`. [Tensor state contract](tensor-backend.md#persistent-state-and-decode)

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
