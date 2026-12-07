# frame_capture: synchronized NIR + colour recording

`depth-runtime/bin/frame_capture` is one process that grabs the NIR slam pair and the colour passthrough pair.

- It records them at the NIR long-exposure rate (30 fps), matched by exposure time.
- It can also be the hand driver's capture helper (it replaces `stream_nir_pairs --raw`).

`depth-runtime/scripts/frame_capture.sh` is the single launcher for it and for the older capture flows.

Status (2026-12-03):

- `record` was verified on the Frame (build tree `~/frame-capture/depth-runtime`). See "Measured on the Frame" below.
- `hands` / `hands-record` are not yet tested. They need the user's sudo and the frame_nir_hands driver FIFO.

## Build and run (on the Frame)

```sh
cd ~/frame-spatial-runtime/depth-runtime
make frame-capture            # needs libjpeg headers (already used by stream_nir_pairs)
scripts/frame_capture.sh record                     # record only; Ctrl-C to stop
scripts/frame_capture.sh record --seconds 60 --rgb-scale 2
scripts/frame_capture.sh hands                      # old NIR hand viewer, unchanged behaviour
FRAME_CAPTURE_ARGS="--rgb-scale 2" scripts/frame_capture.sh hands-record   # viewer + recording
scripts/frame_capture.sh room                       # old room dataset capture, unchanged
```

| Mode | Replaces | Processes |
| --- | --- | --- |
| `record` | `record_ir_pairs` (no pulses) + a raw colour recorder | `frame_capture` only |
| `hands` | `run_nir_hand_viewer.sh` with `stream_nir_pairs --raw` | `frame_capture --raw` → driver FIFO, viewer |
| `hands-record` | (new) | the same helper, which also records the frames it feeds |
| `room` | `launch_room_dataset.sh` | unchanged: room dataset viewer, IR pulses, poses, marks |

Prerequisites:

- SteamVR must be running.
- Colour capture needs passthrough on, because the frames come from vrcompositor's camera ring.
- `kernel.yama.ptrace_scope=0` must be set (`scripts/setup_frame.sh`). Without it the launcher uses sudo, chowns the session back to you afterwards, and never deletes a recording.
- `room` mode keeps its own colour recorder. Don't run it next to `record`: two colour readers have caused missed pairs before.

`frame_capture` options can be used directly:

- `--no-rgb` / `--no-ir`: record one camera pair only.
- `--continuous`: record every NIR exposure (60 Hz, alternating long and short) instead of long exposures only.
- `--rgb-scale 1|2`: full-resolution or 2×2-binned colour.
- `--rgb-codec jpeg|nv12`, `--ir-codec pgm|jpeg`: file formats.
- Run `--help` for the rest.

## Keeping the four views close in time

1. **NIR left/right.** The pair is matched to within 1 ms by V4L2 timestamp. The sensors are hardware-paired.
2. **Colour left/right.** The two eyes share one V4L2 sequence. They expose within about 0.2 ms of each other.
3. **NIR vs colour.** These sensors are free-running, so the gap cannot be closed in hardware. Colour runs at 60 Hz, and vrcompositor's ring holds the last ~4 frames per eye, so for each NIR long exposure the recorder picks the colour pair closest in time:
   - **Target:** the NIR mid-exposure. That is the NIR end of readout minus 12 ms, measured in the 2026-11-22 sweep (`--ir-mid-offset-ms`).
   - **Selection:** `TimedStereoCapture::acquireNearest` waits until a colour frame at or after the target has completed, because no later frame can be closer. It gives up after `--settle-ms` (30).
   - **Expected gap:** at most half a colour period, about 8 ms.
4. **No blocking between stages.** NIR grabbing, the colour match and copy, and encoding/disk run on separate threads. Encoding runs at nice +10. The hand driver feed is written straight after each NIR grab, before any recording work, so hand-tracking latency is unchanged.

Every frame logs both clocks and the gaps in `frames.jsonl`; `summary.json` gives p50/p90/max.

**Caveat:** the colour end-of-readout → mid-exposure offset (`--rgb-mid-offset-ms`, default 0) is **not measured**. Until it is, `exposure_skew_ms` is biased by that unknown constant, and pairing is matched on colour end-of-readout. To measure it, record a sharp event visible to both camera types (a moving or flashing object) and fit the offset.

## Colour from the camera driver, CPU only (since 2026-12-03 09:12)

Colour is no longer read from vrcompositor's processed ring on the GPU. That path got vrcompositor killed with `SIGXCPU` several times.

`RawColorCapture` (`depth-runtime/src/raw_color_capture.cpp`) reads the colour module's own V4L2 buffers on the CPU:

- **Source:** the buffers held by the Arcturus `CameraControl` process for `/dev/video0` (left) and `/dev/video3` (right).
- **Access:** read-only `pidfd_getfd`, `mmap` and `DMA_BUF_IOCTL_SYNC`, with no queue or dequeue.
- **Content:** ISP NV12 output, full range, *before* the provider's GPU look and denoise. The recorded colour therefore looks different from what the headset displays.
- **Layout:** each 12,353,536-byte buffer is 3712 rows × 3328-byte stride:
  - Y rows 0–2463
  - interleaved UV rows 2464–3695
  - 16 padding rows
  - The driver's `bytesperline` of 2464 is the payload width, not the stride.
  - The second 1 MB plane is metadata and is ignored.
  - `initialize()` checks that the stride padding is blank, and refuses to run if the layout changes.
- **Buffering:** the driver cycles 16 buffers per eye, so a frame stays intact for about 13 frames after completion. The closest frame to each NIR exposure is copied directly. A copy counts as torn if the buffer was refilled during it (`rgb_torn_copies`; 0 so far).
- **Clock:** both camera types are matched on CLOCK_MONOTONIC_RAW; JSON carries `*_raw_ns` and `*_mono_ns`.

**Load and CPUs.** All camera interrupts (CSID0–4), UFS and the GPU interrupt are handled on CPU0. vrcompositor's real-time threads are pinned to 4–7.

- Even with no GPU use, an unpinned full-resolution `--rgb-all` run (~2.7 cores of JPEG) got vrcompositor `SIGXCPU`-killed after 39 s.
- `frame_capture` therefore pins itself to CPUs **1–3** by default (`--cpus`).

| 60 s run, pinned 1–3 | Result |
| --- | --- |
| `--rgb-all` full resolution | Capture perfect (59.6 fps, 0 torn, max gap 9.3 ms), but encoding can't keep up: 36% of frames dropped at the queue. No crash. |
| `--rgb-all --rgb-scale 2` | Colour 60.0 fps, NIR 29.9, 0 dropped, 0 out of sync, gap 1.4 ms p50 / 5.4 max, ~6.5 GB/min. No crash. |

**Late camera interrupts.** XRService's `Late WM_DONE ISR` lines per 30 s:

| Condition | Lines |
| --- | --- |
| Idle | ~2 |
| NIR-only recording | 29 |
| Half-res `--rgb-all` | ~93 (67 without the cache sync) |

Most of the increase comes from disk writes. UFS completions are on CPU0 with the camera interrupts, and moving that IRQ needs root. `FRAME_RAW_COLOR_NO_SYNC=1` disables the cache sync. It is an experiment only, because the mapping is cached and frames could be stale.

**Recommended for 60 Hz colour:** `scripts/frame_capture.sh record --rgb-all --rgb-scale 2`.

**Full resolution at 60 Hz** needs more encode capacity. Options:
- the hardware encoder (`qcom-iris-encoder`, `/dev/video23`)
- more CPUs (risk to vrcompositor)
- raw NV12 output at a much higher disk rate

## 60 Hz colour (`--rgb-all`)

With `--rgb-all`, `record` saves every colour frame (about 60 fps) alongside NIR at 30 fps. When recording stops, `matches.jsonl` gives each NIR `frame` its best `rgb_frame`: the one whose left end of readout minus `--rgb-mid-offset-ms` is closest to the NIR mid-exposure. It also gives the second-best frame on the other side (`second_rgb_frame`, `second_skew_ms`), so the colour can be interpolated between the two. The default, `--rgb-matched`, picks the closest colour pair live and writes only that one (30 fps).

- In `frames.jsonl`, NIR lines have `"frame"` and colour lines have `"rgb_frame"`; `stream` says which.
- The defaults are 5 encoder threads and a 24-frame queue.

Measured in a 40 s run (2026-12-03):

| | |
| --- | --- |
| Colour rate | 59.6 fps, 21 skipped camera frames in 33 s, 0 dropped |
| NIR rate | 30 fps, 0 dropped |
| Data rate | ~290 MB/s (~17 GB/min) |
| Encoder queue | ≤ 4 |
| Crashes | none |
| Stop | standby at 33 s (headset taken off); the recorder re-attached |
| Best-match gap | 7.5 ms p50, max 8.2 in sync |

**Why the best-match gap is 7.5 ms here.** In this session the NIR mid-exposure fell almost halfway between two colour frames: the best was about ±7.5 ms away and the second about ∓9 ms. The phase between the free-running sensors drifts by about 2 ms per 30 s and changes on every stream restart; another session measured 0.8 ms p50.

- **What 60 Hz colour guarantees:** the best match is never more than half a colour period (8.3 ms) away.
- **Getting below that** would need phase-locking the sensors (owned by XRService / Arcturus) or interpolating between the two bracketing colour frames.

## Measured on the Frame (2026-12-03, 40 s run, `--rgb-matched`)

| | |
| --- | --- |
| Rate | 29.6 fps, 1186 frames: 0 dropped, 0 colour missing, 0 write failures |
| NIR L/R | 0.04 ms p50 (max 0.9); NIR period 33.33 ms p50 |
| Colour L/R | 0.26 ms p50 (max 3.7) |
| NIR to colour | 0.8 ms p50 / 1.8 ms p90 in this run; 3.6 and 6.4 ms p50 in others |
| Out of sync | 14/1186 (1.2%) above 10 ms, flagged `rgb_in_sync=false`; mostly a missing colour frame, giving ±16 ms |
| Disk | 7.4 GB in 40 s (~186 MB/s, ~11 GB/min): colour JPEG ~2 MB/eye, NIR PGM 1.1 MB/eye |
| Encoding | 3 threads kept up (queue ≤ 2) |

**NIR to colour.** The colour and NIR sensors are free-running, so this gap drifts between runs. It stays bounded by about half a colour period.

**SteamVR crashes, now fixed.** The first IR + colour runs killed vrcompositor with `SIGXCPU`. Its `SCHED_RR` render thread exceeded RLIMIT_RTTIME (100 ms) roughly 10–22 s into recording, and XRService then crashed.

- **Cause:** the capture's GPU queue was competing with the compositor, which matters at 30 Hz full-frame copies plus a 0.5 ms strip probe.
- **Fix:** `frame_capture` sets `FRAME_CAPTURE_GPU_PRIORITY=low` (`VK_EXT_global_priority` LOW queue) and `FRAME_CAPTURE_PROBE_US=2000`.
- **Result:** no crash in later runs. Keep both settings if you change the capture.

**Colour ownership.** On the current image the Arcturus `CameraControl` (CameraSwitch) process owns the colour nodes. After a standby, vrcompositor can hold two 8-buffer colour pools that both have content. `DMACapture` now picks the pool whose pixels change.

**Camera handles and SteamVR restarts.** The recorder reads cameras through `pidfd_getfd` duplicates. A duplicate keeps a dead owner's V4L2 queue streaming. On 2026-12-03 a SteamVR Quit happened during a recording; the restarted XRService then failed `VIDIOC_STREAMON` on camera 0 with EBUSY and aborted twice, until the recorder exited.

`frame_capture` now watches the pidfds of every camera owner: XRService, vrcompositor and the CameraControl that owns the colour nodes. When one exits, it stops at once with `stop_reason: camera_owner_exited`. It closes all camera FDs first and then drains the write queue.

- Tested with `FRAME_CAPTURE_WATCH_PID` pointed at a short-lived process: it stopped within 10 ms and the frames already captured were kept.
- Not yet observed: a real SteamVR restart during recording.

**NIR stream restarts.** The NIR stream stops in standby and when XRService restarts; the recorder re-attaches every 2 s. Keep the headset awake: wear it, or cover the proximity sensor.

## Output

```
~/frame-recordings/<UTC>-rgbir/
  session.json      configuration, clock and orientation notes
  summary.json      fps, drops, |NIR-colour| skew p50/p90/max, L/R skews, NIR period
  frames.jsonl      one line per frame (unordered; sort by "frame"): sequences, end-of-readout stamps
                    (CLOCK_MONOTONIC and RAW), exposure_skew_ms, file names
  ir/NNNNNN-{left,right}.pgm     1056x1024 8-bit, raw sensor orientation (left = video13 slam_left)
  rgb/NNNNNN-{left,right}.jpg    2464^2 (or 1232^2) YCbCr 4:2:0 from NV12, raw sensor orientation
  calibration/      colour stereo + passthrough alignment history, /persist rig files, colour EEPROM dump
  capture.log
```

**Orientation.** Rotate the right colour image 90° clockwise and the left one 90° counter-clockwise to view them upright. The calibration (`stereo_nir_hands/config/steam_frame_color_passthrough.yaml` in cowfish) is in the raw orientation. Binned intrinsics: f' = f/2, c' = (c + 0.5)/2 − 0.5.

**Data rate (estimates).**
- NIR PGM is 2.2 MB per frame, about 65 MB/s.
- Full-resolution colour JPEG at q90 is about 1–2.4 MB per image, about 60–145 MB/s.
- `--rgb-scale 2` cuts the colour rate by about 4×.
- `--ir-codec jpeg` cuts the NIR rate by about 5×.
- Recording stops itself below `--min-free-gb` (8). Frame `/home` has filled up before.
- Pull recordings over USB: about 40 MB/s, versus about 2 MB/s over Wi-Fi.

## Open

- **Colour offset.** Measure `--rgb-mid-offset-ms`.
- **Hand-viewer modes.** Test `hands` / `hands-record` live (sudo). Check that GPU import works as root.
- **First frame.** Frame 1 can still be ~20 ms out of sync. It is flagged.
