# OpenXR hand joint viewer

## Stereo NIR viewer (development build)

`frame_nir_hand_viewer` consumes the local `FRNIR001` raw tracking-camera stream and draws the native NIR pipeline's 21 joints per hand in the same transparent OpenXR layer. A reader keeps the newest complete pair, inference runs on a worker, and results expire 500 ms after capture, including inference time. The viewer exits when the stream ends. Capture timestamps are converted from `CLOCK_MONOTONIC_RAW` for capture-time world locking.

Velocity reprojection is enabled by default with `--predict-reproj`. The worker updates an adaptive rigid-palm and finger predictor for each track using raw joints in OpenXR LOCAL space. Each rendered frame evaluates the predictor at OpenXR's predicted display time and preserves the tracked bone lengths. `--predict-max-ms` limits extrapolation to 0–75 ms (default 75). Extrapolation fades between 80 and 160 ms without an accepted measurement, and an update gap over 80 ms resets the track's predictor. Use `--no-predict-reproj` to compare with the pipeline's smoothed joints. The viewer also uses those joints when the capture pose is unavailable.

Build on Frame from `depth-runtime/` with `make nir-hand-viewer NIR_ORT=/home/steamos/nirhands-viewer/ort OPENXR_INCLUDE=/path/to/openxr-sdk/include`. Then run `./scripts/run_nir_hand_viewer.sh --models /home/steamos/nirhands-viewer/models` in an SSH terminal with a TTY; the launcher asks for sudo credentials to run the read-only capture helper. `FRAME_NIR_CAPTURE` overrides its default path `/tmp/nirhands-live/stream_nir_pairs`. `--threads N` and `--seconds N` are available for bounded checks. Inference threads use available CPUs 2–7 when affinity can be set. Ctrl-C stops the viewer and closes the capture pipe.

### NIR capture, inference and display timing (2026-11-22)

- **Inference starts when a pair arrives.** The reader wakes the worker through a condition variable. Stdin gets a 1 MB pipe, and pair buffers are reused. If a pair arrives while the worker is busy and is then replaced by a newer one, it is counted as `not inferred`.
- **The scene is latched late.** `HandViewerXr::render(SceneSource)` takes the newest result after `xrWaitFrame`, `xrBeginFrame` and the swapchain waits. Before this change it was taken ahead of `xrWaitFrame`, so a result could wait almost a full display period for nothing.
- **`--latch-wait-ms` (2 ms) holds a frame for a due result.** When the running step is due within the wait, the render thread holds the frame for it.
- **The async DSP detector runs after the step publishes.** On the pure-DSP path with `--async-detect`, the detector and keypoint programs share one session. The pipeline launches the detector first, so on detector frames the keypoints used to queue behind it (step p90 32 ms vs p50 21 ms). Its seeds are still used by the next step. `--no-defer-detector` restores the old order.
- **The head pose is taken at mid-exposure.** The `FRNIR001` timestamps are V4L2 end-of-readout times. `--exposure-offset-ms` (12) moves the head pose for world locking to mid-exposure, from the IR yaw viewer's 12.5 ms pose-offset optimum on the same cameras.
- **SteamVR sets the display rate, not the app.** An app without a per-app setting runs at `steamvr.defaultPerAppRefreshRate`, which is 72 Hz on Frame. At 72 Hz, 30 Hz results are held for 2 or 3 frames in turn. SteamVR also refuses `XR_FB_display_refresh_rate` requests for any rate but the current one, and lists only that one. `run_nir_hand_viewer.sh` therefore sets the binary's per-app `preferredRefreshRate` with `vrcmd`: `NIR_REFRESH`, default 120, which is 4 display frames per camera frame. The viewer still asks through the extension, with `--refresh-rate` (120; 0 = no request).
- **A `[timing]` line every 60 results** gives:
  - the result rate, camera gaps and pairs not inferred;
  - display rate and dropped (late) display frames;
  - p50/p90 for stamp→arrival, queue and step (head-pose lookup and `Pipeline::step`);
  - publish→latch, with held/gave-up latch waits;
  - latch→predicted display, and exposure→display.

  Exposure→display assumes the 12 ms offset. The existing `latency=` log line is unchanged: V4L2 stamp to publish.

`depth-runtime/scripts/pace_nir_pairs.py` replays a raw recording at its recorded 30 Hz, restamped as live, so the timing can be measured in the headset without the capture helper or sudo. `--render-hidden` renders while the session is not visible, which is the case when nobody wears the headset. `--early-latch` restores the old latch point for A/B comparison.

Paced replay of `full-v2-20261116-0459` (full_v3 QNN16, pure DSP, `--async-detect`), median of 13 two-second windows:

| Configuration | Step p50/p90 | Publish→latch | Latch→display | Exposure→display p50/p90 |
| --- | --- | --- | --- | --- |
| Before: 72 Hz, early latch, detector alongside (run without the offset; 12 ms added) | 17.7 / 26.9 ms | 6.5 ms | 47.5 ms | 88 / 99 ms |
| 72 Hz, late latch, 2 ms latch wait | 20.6 / 31.8 | 6.9 | 35.4 | 81 / 95 |
| 120 Hz, early latch | 18.1 / 27.5 | 3.8 | 33.3 | 70 / 78 |
| 120 Hz, late latch | 20.6 / 30.3 | 5.1 | 25.9 | 66 / 74 |
| 120 Hz, late latch, detector deferred, 2 ms latch wait | 18.1 / 20.2 | 1.9 | 25.7 | 59 / 59 |

- **Phase sets the absolute numbers.** Step times vary by a few ms between runs of the same frames. At 120 Hz the camera-to-display phase is stable, so exposure→display takes one value per run (59–67 ms, set by where the replay starts against vsync) and slips by whole 8.3 ms frames when a step runs long.
- **Deferring the detector removed most slips.** p90 equalled p50 in 11 of 13 windows, against 8–17 ms above p50 without deferral.
- **The latch wait helps a little.** It held 60 results and gave up 43 times out of ~780, and added no late frames.
- **Latch→display is SteamVR's prediction horizon.** It is ~3 display periods, and is now the largest single term.
- **The stamp→arrival figures do not cover live capture.** They come from the pacer's pipe. The live capture helper's 1 ms poll and copy are not covered by this replay.

The default is native tracking with ONNX Runtime on the CPU. Pass `--qnn16-dir DIR` to run both networks on the CDSP with `nirhands_detector.{q16p,q16c}` and `nirhands_keypoints.{q16p,q16c}`. Supply matching `--loader`, `--engine`, `--bootstrap` and `--chunk-probe` files, and pass `--models` for model metadata and decoding. This mode reports inference errors to the caller. Both dense heatmap and skeleton programs have Frame evidence. [Model workflow and recorded results](../model-development/nir-hand-tracking.md)

## Color and Mercury viewer

`frame_hand_viewer` is a small standalone OpenXR app on Frame. It draws up to two tracked hands as 3D geometry over alpha-blended passthrough. The default MediaPipe path draws 21 joints per hand; the Mercury mode draws 26. Right hands are blue, left hands orange. It needs no browser or OpenVR overlay.

`--mercury-dir DIR` selects stereo Mercury tracking on the CDSP. The directory contains `mercury_detection.{q16p,q16c}` and `mercury_keypoint.{q16p,q16c}`; use the matching QNN16 engine with explicit `--engine`, `--bootstrap`, `--loader`, and `--chunk-probe` paths. Mercury uses both rectified luma images and the calibrated stereo baseline. Its 616→160 detector input uses an antialiased triangle reduction: point-sampled downscaling suppressed hand confidence on real Frame captures. The MediaPipe path remains the default.

The app uses the existing compositor DMA-BUF discovery and Vulkan NV12 detiling. MediaPipe uses rectified left-camera RGB; Mercury uses rectified luma from both cameras. The native C++17 tracker runs on a separate worker; OpenXR continues its wait/begin/end frame loop while inference runs. Results older than 500 ms are cleared rather than displayed as current.

## Joint geometry

The viewer supports two skeletal topologies:
- **MediaPipe (21 joints):** Wrist at joint 0, radiating 4 joints per finger (metacarpophalangeal to tip) and palm outline connections (21 bones total). Hand depth is estimated monocularly from hand size in the pinhole camera model (clamped to 0.12–1.5 m).
- **OpenXR standard / Mercury (26 joints):** Conforms to `XR_EXT_hand_tracking` (`0` = Palm, `1` = Wrist, `2..5` = Thumb metacarpal to tip, `6..10` = Index, `11..15` = Middle, `16..20` = Ring, `21..25` = Little). In standard OpenXR skeletal anatomy, metacarpal bones (`{1,2}`, `{1,6}`, `{1,11}`, `{1,16}`, `{1,21}`) and the palm (`{1,0}`) articulate from Wrist joint 1 rather than radiating from the palm center, ensuring correct finger articulation.

Each hand's model-relative metric landmarks are translated so they project onto its image landmarks (least squares in the rectified pinhole camera). Joints then go through the calibrated rectified-camera-to-head transform. In Mercury, joint positions are provided in left rectified camera coordinates and calibrated stereo baseline.

The worker locates OpenXR VIEW space in LOCAL at the capture timestamp via `XR_KHR_convert_timespec_time` and transforms joints into world space using quaternion rotations (`rotate(q, v)`). Head motion during capture, inference, and display therefore does not drag or swim the hands. If the extension or pose is unavailable, joints fall back to head space and follow the display pose. The `[Hands]` log reports `world_locked` and `capture_to_publish_ms`. `frame_nir_hand_viewer` passes that capture-time pose to `Pipeline::step`, so the One-Euro joint filter runs in LOCAL space; filtering in the head frame made the skeleton lag the hand by centimetres when the head turned (simulated 20 mm at 90°/s, 0 mm in LOCAL). `--head-frame-smoothing` restores the old filter for comparison.

The renderer draws into one transparent per-eye projection layer at the runtime's recommended size, with depth testing. It keeps two frames in flight and does not wait on the CPU for the frame it just submitted. Precompiled SPIR-V shaders are loaded from `depth-runtime/shaders/hand_joints.{vert,frag}.spv`.

The tracker drops a hand when its landmark bounds overlap a higher-presence hand by more than `Options::duplicate_iou` (0.5). This applies to existing tracks and to new detections. Without it, two tracks could converge on one hand and fill both slots, so the second hand was never detected again.

## Build

### Using Make (on Frame)

From `depth-runtime/`:

```sh
# MediaPipe / Mercury hand viewer:
make hand-viewer OPENXR_INCLUDE=/path/to/openxr-sdk/include -j4

# Stereo NIR hand viewer:
make nir-hand-viewer NIR_ORT=/home/steamos/nirhands-viewer/ort OPENXR_INCLUDE=/path/to/openxr-sdk/include -j4

# Or build only the host dependency for NIR viewer:
make nir-hand-viewer-host
```

The color viewer requires Eigen 3.3 or newer for Mercury. If CMake cannot find an installed Eigen package, pass `MERCURY_EIGEN_INCLUDE=/path/to/eigen` to Make or `-DMERCURY_EIGEN_INCLUDE=/path/to/eigen` to CMake.

`make hand-viewer-host` builds `libhand_tracking_host.a`, `libmercury_executor_networks.a`, `libmercury_hand_tracking.a`, and `libhexecutor_host.a`. `make nir-hand-viewer-host` builds `libhexecutor_host.a`. Hand shaders are compiled with `glslc` if available, or fall back to precompiled `.spv` shaders if `glslc` is absent.

### Using CMake

From repository root:

```sh
cmake -S depth-runtime -B build-runtime -DOPENXR_INCLUDE=/path/to/openxr-sdk/include
cmake --build build-runtime --target frame_hand_viewer --parallel
```

When `NIR_ORT` is set (or detected at `samples/hand-tracking/.work/ort/...`), `frame_nir_hand_viewer` is also enabled:

```sh
cmake -S depth-runtime -B build-runtime -DOPENXR_INCLUDE=/path/to/openxr-sdk/include -DNIR_ORT=/home/steamos/nirhands-viewer/ort
cmake --build build-runtime --target frame_nir_hand_viewer --parallel
```

OpenXR headers are auto-detected from `samples/hand-tracking/.work/openxr-sdk/include` or `$OPENXR_INCLUDE`. The OpenXR loader is supplied by SteamVR at `/opt/steamvr/bin/linuxarm64`.

## Run

SteamVR must be awake and publishing compositor color buffers. After a Frame reboot, run `scripts/setup_frame.sh` from the Mac to prepare compositor camera access. Follow [camera prerequisites](cameras.md) and the [hand model/session prerequisites](../model-development/hand-tracking.md). Do not open claimed physical sensor devices.

### Launching locally on Frame

For MediaPipe / color camera viewer, run from `depth-runtime/`:

```sh
./scripts/run_hand_viewer.sh \
  --models /absolute/path/to/deployment \
  --loader /absolute/path/to/qd_loader.elf \
  --engine /absolute/path/to/tensor/engine.elf \
  --bootstrap /absolute/path/to/tensor/bootstrap.elf \
  --chunk-probe /absolute/path/to/tensor/chunk_probe.elf
```

The launcher temporarily disables compositor camera downscaling and restores the previous setting on exit. This keeps the existing 2464 × 2464 DMA camera buffers producing frames when the OpenXR app takes focus. The app itself links OpenXR and Vulkan, not OpenVR.

The app starts an OpenXR session named **Frame Hand Joints** and appears in the headset. Put your hands in front of the headset to see the joints and bones on them. MediaPipe alignment depends on its monocular depth estimate. Tracking covers only the rectified left-camera field of view.

For Mercury stereo tracking on the CDSP, run from `depth-runtime/` with the QNN16 deployment paths:

```sh
./scripts/run_hand_viewer.sh --mercury-dir /absolute/path/to/qnn16-programs \
  --loader /absolute/path/to/qd_loader.elf \
  --engine /absolute/path/to/qnn16/engine.elf \
  --bootstrap /absolute/path/to/bootstrap4.elf \
  --chunk-probe /absolute/path/to/chunk_probe.elf
```

Mercury's joint positions are in left rectified camera axes (+Y up, −Z forward). The viewer converts them to the rectifier's camera axes, then uses the existing camera-to-head and capture-time world transforms. Its depth comes from Mercury's stereo optimization, not the MediaPipe size fit. See [Mercury hand tracking](../model-development/mercury-hand-tracking.md) for model provenance and validation limits.

For the stereo NIR tracking camera viewer, run from `depth-runtime/` in an SSH terminal with a TTY:

```sh
./scripts/run_nir_hand_viewer.sh
```

`run_nir_hand_viewer.sh` automatically discovers models at `FRAME_NIR_MODELS` or `/home/steamos/nirhands-viewer/models` if `--models` is omitted. The launcher prompts for sudo credentials to read the `FRNIR001` stream from `FRAME_NIR_CAPTURE` (default `/tmp/nirhands-live/stream_nir_pairs`).

### Launching remotely over SSH

[view_hands.sh](../../depth-runtime/scripts/view_hands.sh) launches the installed viewer over SSH:

```sh
# Color / MediaPipe / Mercury viewer:
./scripts/view_hands.sh

# Stereo NIR tracking-camera viewer:
./scripts/view_hands.sh --nir
```

The `--nir` flag switches the remote target to `run_nir_hand_viewer.sh` and automatically directs `FRAME_REMOTE_DIR` to `/home/steamos/nirhands-npu` (or `/home/steamos/frame-spatial-runtime`). The color launcher prefers the current `depth-runtime/` installation and can use older installed layouts. Set `FRAME_HOST` (default `frame`) or `FRAME_REMOTE_DIR` as needed. Ctrl-C requests an orderly stop through the SSH terminal. SIGTERM also drains current inference and explicitly closes the DSP session.

`--fps N` caps capture/tracking at 1–60 Hz (default 60), independently of OpenXR cadence; unchanged camera frames are skipped. `--precise` selects DSP float32 comparison arithmetic. `--seconds N` bounds process lifetime and `--max-frames N` bounds processed camera frames for validation.

When the OpenXR session is no longer visible, the worker releases its DSP session and camera references. New visibility and fresh camera pixels reacquire tracking. Camera stalls close the session after 500 ms without a changed left-image hash. Compositor restart triggers descriptor rediscovery and tracker reset. A fatal inference or cleanup error exits instead of retrying automatically; use [executor recovery guidance](../hexecutor/operations.md) before restarting after failed restoration.

Capture timestamps are the midpoint of the monotonic DMA-read interval, not measured exposure time. The capture-time head pose therefore lags exposure by the read delay plus up to one 5 ms poll. A hash change is the available freshness heuristic; it does not prove sensor exposure timing.

## Checks

`make check` includes portable tests for the camera-space joint fit, bone topology (both 21-joint MediaPipe and 26-joint Mercury/OpenXR hierarchies), degenerate and nonfinite inputs, quaternion rotations, world-locking transforms, two-hand tracking, and duplicate-track suppression. Device validation additionally needs real 3D joint alignment on both hands, world locking under head motion, ongoing OpenXR submissions, visible/hidden session transitions, close/reopen, signal exit and eye-client restoration when an eye client is present. Host tests alone do not prove device inference or restoration.
