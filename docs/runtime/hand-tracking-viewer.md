# OpenXR hand joint viewer

## Stereo NIR hands through SteamVR (development build)

Since 2026-11-30 the stereo NIR pipeline runs in a SteamVR driver, `frame_nir_hands`, and reaches applications through the standard OpenXR hand API, `XR_EXT_hand_tracking`. `frame_nir_hand_viewer` is now an ordinary OpenXR client of that API.

| Part | Source | Does |
| --- | --- | --- |
| Driver `frame_nir_hands` (inside `vrserver`) | `depth-runtime/src/steamvr_nir_hands_driver.cpp` | Two hand-role controller devices with `/input/skeleton/{left,right}` components, an HMD pose history, and a publisher that writes a predicted pose and 31-bone skeleton per hand at 250 Hz |
| Engine | `depth-runtime/src/nir_hand_engine.cpp` | The former viewer's reader and worker: `FRNIR001` pairs from a FIFO, CDSP QNN16 programs or ONNX Runtime, `nirhands::Pipeline`, capture-time world locking, one predictor per track |
| Joint conversion | `depth-runtime/include/openxr_hand_joints.hpp` | 21 tracker joints → 26 OpenXR joint poses → SteamVR device pose and bones |
| Viewer | `depth-runtime/tools/frame_nir_hand_viewer.cpp` | Locates both hands with `xrLocateHandJointsEXT` at each frame's predicted display time and draws them |
| Package | `depth-runtime/steamvr/frame_nir_hands/` | Driver manifest, input profile, an invisible render model and default settings; the build adds `bin/linuxarm64/driver_frame_nir_hands.so` |

**Stream and session.** The driver creates the FIFO `/tmp/frame-nir-hands/pairs.fifo` when SteamVR starts. The root capture helper (`stream_nir_pairs --raw`) or `scripts/pace_nir_pairs.py` writes into it. The engine keeps the newest complete pair, as the viewer did. It opens the inference session, including the CDSP session in QNN16 mode, when pairs start arriving. It closes it 3 s after the last pair (`--idle-close-seconds`). Opening the session leaves a few seconds without results. When a writer closes the FIFO, the reader reopens it and resynchronises on the next header. An inference error stops the engine until SteamVR restarts, as the viewer used to exit. Check the DSP first ([executor recovery](../hexecutor/operations.md)). The driver runs the executor inside `vrserver`, so a `vrserver` crash during a DSP run can leave the CDSP in the state described under [launching](#launching-locally-on-frame).

**Devices and controllers.** A connected hand device takes that hand's role from the headset's controller (hand-selection priority 100, `--hand-priority`), and SteamVR has one device per hand role. On the first live run (2026-11-30) both devices stayed connected for the whole stream, so the controllers stopped working while the viewer ran. Now each device is connected only while all of these hold:

- pairs arrive;
- the tracker has reported that hand in the last second (`--hand-lost-ms`, 0 keeps the role while the stream runs);
- no other connected controller is within 0.15 m of the palm (`--controller-handoff-m`, 0 turns this check off).

A controller that came within 0.15 m keeps the role until every controller has been more than 0.25 m from the palm for 0.3 s. The tracker keeps running while a device is disconnected. The rest of the time the headset's controllers hold the roles, and Frame's `driver_cv` also creates `/skeleton/hand/*` components. So while the NIR hand is lost, an OpenXR app may get `driver_cv`'s controller-based hand at a controller that is not in a hand. A hand the tracker does not report briefly has an invalid pose while its device stays connected, and results older than 500 ms count as missing (`--result-timeout-ms`). The devices use the render model `frame_nir_hand_empty`, a single 0.1 mm triangle. Without one, SteamVR drew its generic controller at each palm (seen 2026-11-30). Apps draw the hands from the skeleton.

**World locking.** A 500 Hz thread records the HMD pose from `IVRServerDriverHost::GetRawTrackedDevicePoses`. The engine interpolates it at each pair's mid-exposure (`--exposure-offset-ms`, 12) and filters and predicts the joints in that raw tracking space, as the viewer did in OpenXR LOCAL. Without a head pose the joints stay in the head frame and follow the current head.

**Prediction.** `--predict-reproj` (default) keeps the adaptive rigid-palm and finger predictor per track. The old viewer evaluated it at OpenXR's predicted display time. SteamVR extrapolates only a device's root pose, not its skeleton. So the publisher evaluates each hand at its update time plus a horizon (`--predict-ahead-ms`). The default horizon is three display periods of the HMD's `Prop_DisplayFrequency_Float`, 25 ms at 120 Hz. That is about the measured xrWaitFrame→display time (latch→display 25.7 ms below). It sends no velocities, so SteamVR does not extrapolate the hand again. `--predict-max-ms` (100), the 120–200 ms fade, the 80 ms reset gap and the 20 ms jump smoothing (`--predict-smooth-ms`) are unchanged. They now run at the publisher's 250 Hz (`--update-hz`) rather than per display frame. `--no-predict-reproj` publishes the pipeline's smoothed joints. An application that locates hands at a time other than the next display time gets the same prediction.

**Finger response.** In powered and interpolated motion modes, `--finger-cutoff-scale` (1–3, default 1) scales the finger rotation filter cutoff. Higher values reduce finger lag and can make jitter more visible. Wrist filtering uses its own preset parameters.

**Skeleton convention.** The tracker has no palm or carpometacarpal joints. The OpenXR palm is placed at the centre of the middle metacarpal. Each finger metacarpal joint sits 30–36% of the way from the wrist to its knuckle, an anatomical estimate. OpenXR joint frames point −Z at the child joint and +Y out of the back of the hand. Finger joints keep +X on the palm's lateral axis, and the thumb's +Y lies between the back of the hand and the thumb side. The SteamVR device pose is the palm. Bone 0 is identity, and the bone frames follow ALVR's OpenXR→SteamVR conversion (`alvr/server_openvr/src/tracking.rs`, MIT). `test_openxr_hand_joints` checks the bones against a literal port of ALVR's quaternion code and round-trips them back to the OpenXR joints. Joint positions do not depend on the convention. Whether SteamVR's own skeleton→`XR_EXT_hand_tracking` conversion gives back these orientations has not been checked on the headset. The viewer uses only positions; it draws with its own joint sizes, not the runtime's radii.

**Checks so far (2026-11-30).** The host test passes. The driver and viewer build on Frame against SteamVR's `openvr_driver.h`, and the library exports only `HmdDriverFactory`. `bin/nir_hands_driver_harness` loads the library with fake OpenVR host interfaces and feeds a recording through the FIFO on ONNX Runtime; results are under [Checks](#checks). The driver has not been loaded by SteamVR yet, and nothing has been seen in the headset.

The prediction was tuned in the old in-process viewer (2026-11-30, e0a3403 and the jitter fix after it). The first version drew each jump in one frame. It also capped extrapolation at 75 ms and began the fade 80 ms after capture, so the hand stalled or moved back late in each result. An offline replay ran recorded tracks (`gen-use-0449`, V9-Opt v2) through that display path at 120 Hz, with results first shown 55–63 ms after capture and 15% one frame late. Shake is the RMS second difference of the shown joints per display frame. It was 6.4 mm for the first version and 4.0 mm for the smoothed joints. With the jump smoothing it was 1.9 mm. On a still hand the values are 4.8, 2.4 and 1.5 mm. Mean error against the hand at display time was 8.0 mm with smoothing, against 6.8 mm for the first version and 9.9 mm for the smoothed joints. While the hand moves faster than 0.15 m/s, the values are 19.2, 15.3 and 27.8 mm. These figures predate the move into the driver.

### Smooth hand mesh, outline, finger collision and auxiliary button switching

`frame_nir_hand_viewer` supports both the **smooth hand mesh** (`--mesh smooth`, default) and the **skeletal mesh** (`--mesh skeleton`), switched live with the Steam Frame's physical auxiliary button (above the power button on the right side of the headset):

- **Smooth hand mesh (WebXR `generic-hand`, MANO, or built-in procedural):**
  - **Recommended zero-signup sculpted hand (MIT):** Run `./scripts/fetch_hand_mesh.sh` from `depth-runtime/` (wraps `samples/hand-tracking/tools/export_glb_hand.py --fetch`) to download and convert the MIT-licensed WebXR `generic-hand` meshes (`immersive-web/webxr-input-profiles`, 1,159 welded watertight vertices / 2,314 triangles per hand; `--source babylon` also supports BabylonJS CC-BY-4.0 hands) into `hand_left.hmesh` and `hand_right.hmesh`.
  - **Official MANO (optional, non-commercial research license):** Convert local `MANO_LEFT.pkl` / `MANO_RIGHT.pkl` files with `samples/hand-tracking/tools/export_mano_mesh.py` (caps the open wrist loop for watertight outline rendering, supports optional `--subdiv 1` Loop subdivision, and keeps assets local per MPI-IS redistribution terms and repository artifact policy).
  - **Auto-discovery & fallback:** Pass `--hand-mesh-dir DIR` (alias `--mano-dir DIR`) or place `hand_{left,right}.hmesh` / `mano_{left,right}.hmesh` in `models/hand-mesh` or `models/mano` under the working directory. `run_nir_hand_viewer.sh` also looks in `FRAME_NIR_HAND_MESH_DIR`, `FRAME_NIR_MANO_DIR` and `/home/steamos/nirhands-skel/run/mano`. When no `.hmesh` files are present, `HandViewerXr` falls back to built-in watertight Catmull-Clark subdivided procedural left/right hand meshes (3,426 vertices / 6,848 triangles per hand) on the same bone-length-adapted Dual-Quaternion Skinning path (`depth-runtime/include/hand_mesh.hpp`).
- **Translucent fill + lesser-translucent outline:** Smooth meshes render in three Vulkan subpasses inside the existing stereo render pass using `depth-runtime/shaders/hand_mesh.{vert,frag}.spv`: (1) front-face depth prepass so backfaces and overlapping fingers do not stack alpha, (2) premultiplied-alpha translucent front surface (`--mesh-alpha`, default `0.28`) with a less-translucent Fresnel silhouette rim (`--outline-alpha`, default `0.85`), and (3) a distance-scaled inverted-hull outer silhouette outline (`--outline-width-mm`, default `1.2`).
- **Finger collision resolution:** Enabled by default (`--finger-collision`; `--no-finger-collision` for A/B comparison). Before skinning each display frame, `depth-runtime/include/hand_collision.hpp` runs a bone-length-preserving Position-Based Dynamics solver on tapered finger and palm capsules matching the mesh radii, resolving intra-hand finger-vs-finger, curled-finger-vs-palm (always pushing back onto the palmar side), and two-hand inter-hand collisions with an immediate zero-cost exit when no fingers overlap.
- **Auxiliary button toggle:** `depth-runtime/include/aux_button.hpp` listens read-only (`O_RDONLY | O_NONBLOCK`, never grabbing or modifying kernel keymaps) on Steam Frame's `gpio-keys` evdev node for `KEY_SELECT` (keycode `353`, 250 ms debounce) and switches immediately between smooth and skeletal modes with a brief HUD confirmation. Override with `--aux-button-device PATH`, `--aux-button-code N`, or `--no-aux-button`; sending `SIGUSR1` also toggles modes over SSH.

The viewer converts the 26 located OpenXR joints to the 21-joint order for the mesh and collision paths (`hand_mesh::map26To21`). The skeleton mode draws all 26.

Build, install and run on Frame from `depth-runtime/`; [Build](#build) and [Run](#run) give the details. The viewer ignores SIGPIPE: a `| tee` on its output also gets the Ctrl-C. Before the move, the next log line killed the viewer before it closed its DSP session. That left the CDSP at control `(1,1,1)` with the callback set until a reboot (2026-11-30). The DSP session now belongs to the driver, which closes it when SteamVR shuts down or pairs stop.

### NIR capture, inference and display timing (2026-11-22, in-process viewer)

These measurements and options come from the viewer before the tracking moved into the driver. The engine keeps the arrival-triggered inference, the 1 MB pipe, reused pair buffers, the deferred async detector, the exposure offset and the `not inferred` count. The FIFO reader drains available bytes directly and reuses replaced pairs when inference falls behind. The worker sleeps until a pair arrives or the session reaches its idle-close deadline. Its `[timing]` line in `vrserver.txt` comes every 300 results (`--timing-every`) and covers queue, step (pose, pipeline) and exposure→publish. Set `--timing-every 0` to disable sample collection and reporting. The viewer prints a `[display]` line every 10 s (`--report-seconds`) with the display rate, late frames and how often each hand was located. The late latch is still in `HandViewerXr`. `--latch-wait-ms` and `--early-latch` are gone: the viewer no longer sees results arrive, and the publisher updates at 250 Hz. Exposure→display is not measured end to end any more.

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

The default is native tracking with ONNX Runtime on the CPU. Pass `--qnn16-dir DIR` to run both networks on the CDSP with `nirhands_detector.{q16p,q16c}` and `nirhands_keypoints.{q16p,q16c}`. Supply matching `--loader`, `--engine`, `--bootstrap` and `--chunk-probe` files, and pass `--models` for model metadata and decoding. With `--async-detect --cpu-detector-threads 3`, the driver runs `detector.onnx` from the model package on the CPU and loads only the QNN16 keypoint program. An existing track can keep updating while the independent detector finishes. Both dense heatmap and skeleton programs have Frame evidence. [Model workflow and recorded results](../model-development/nir-hand-tracking.md)

### Tracking throughput with paced replay

`pace_nir_pairs.py --rate-hz 90` supplies a pair every 11.11 ms using recorded pixels and restamped timestamps. `nir_hands_driver_harness --harness-rate-hz 90` applies the same cadence on Frame using a simulated OpenVR host. Neither sets the sensor rate. The driver's `ready->publish` p50/p90/p99 starts when the FIFO reader has a complete stereo pair and ends when the tracker publishes its result. It includes queueing, preprocessing, inference, decoding and result preparation. The `step` timings exclude queueing. Use the logged result rate and `not inferred` count alongside the latency percentiles to see whether the tracker kept up. The first timing window includes session startup in its throughput calculation.

`--prefer-fresh-pairs` is an opt-in driver setting for high-rate input. After a tracking step exceeds 14 ms, the driver can skip the next pair if it has been queued for more than 0.5 ms. This limits the queue delay that can persist after a DSP wake rotation. `stale` reports those skips within `not inferred`.

## Color and Mercury viewer

`frame_hand_viewer` is a small standalone OpenXR app on Frame. It draws up to two tracked hands as 3D geometry over alpha-blended passthrough. The default MediaPipe path draws 21 joints per hand; the Mercury mode draws 26. Right hands are blue, left hands orange. It needs no browser or OpenVR overlay.

`--mercury-dir DIR` selects stereo Mercury tracking on the CDSP. The directory contains `mercury_detection.{q16p,q16c}` and `mercury_keypoint.{q16p,q16c}`; use the matching QNN16 engine with explicit `--engine`, `--bootstrap`, `--loader`, and `--chunk-probe` paths. Mercury uses both rectified luma images and the calibrated stereo baseline. Its 616→160 detector input uses an antialiased triangle reduction: point-sampled downscaling suppressed hand confidence on real Frame captures. The MediaPipe path remains the default.

The app uses the existing compositor DMA-BUF discovery and Vulkan NV12 detiling. MediaPipe uses rectified left-camera RGB; Mercury uses rectified luma from both cameras. The native C++17 tracker runs on a separate worker; OpenXR continues its wait/begin/end frame loop while inference runs. Results older than 500 ms are cleared rather than displayed as current.

## Joint geometry

The viewer supports two skeletal topologies:
- **MediaPipe (21 joints):** Wrist at joint 0, radiating 4 joints per finger (metacarpophalangeal to tip) and palm outline connections (21 bones total). Hand depth is estimated monocularly from hand size in the pinhole camera model (clamped to 0.12–1.5 m).
- **OpenXR standard / Mercury (26 joints):** Conforms to `XR_EXT_hand_tracking` (`0` = Palm, `1` = Wrist, `2..5` = Thumb metacarpal to tip, `6..10` = Index, `11..15` = Middle, `16..20` = Ring, `21..25` = Little). In standard OpenXR skeletal anatomy, metacarpal bones (`{1,2}`, `{1,6}`, `{1,11}`, `{1,16}`, `{1,21}`) and the palm (`{1,0}`) articulate from Wrist joint 1 rather than radiating from the palm center, ensuring correct finger articulation.

Each hand's model-relative metric landmarks are translated so they project onto its image landmarks (least squares in the rectified pinhole camera). Joints then go through the calibrated rectified-camera-to-head transform. In Mercury, joint positions are provided in left rectified camera coordinates and calibrated stereo baseline.

The worker locates OpenXR VIEW space in LOCAL at the capture timestamp via `XR_KHR_convert_timespec_time` and transforms joints into world space using quaternion rotations (`rotate(q, v)`). Head motion during capture, inference, and display therefore does not drag or swim the hands. If the extension or pose is unavailable, joints fall back to head space and follow the display pose. The `[Hands]` log reports `world_locked` and `capture_to_publish_ms`. The NIR engine (formerly `frame_nir_hand_viewer`) passes its capture-time head pose to `Pipeline::step`, so the One-Euro joint filter runs in world space; filtering in the head frame made the skeleton lag the hand by centimetres when the head turned (simulated 20 mm at 90°/s, 0 mm in LOCAL). The driver option `--head-frame-smoothing` restores the old filter for comparison. The NIR engine takes the head pose from SteamVR's raw HMD pose rather than OpenXR (see [above](#stereo-nir-hands-through-steamvr-development-build)).

The renderer draws into one transparent per-eye projection layer at the runtime's recommended size, with depth testing. It keeps two frames in flight and does not wait on the CPU for the frame it just submitted. Precompiled SPIR-V shaders are loaded from `depth-runtime/shaders/hand_joints.{vert,frag}.spv` and `depth-runtime/shaders/hand_mesh.{vert,frag}.spv`.

The tracker drops a hand when its landmark bounds overlap a higher-presence hand by more than `Options::duplicate_iou` (0.5). This applies to existing tracks and to new detections. Without it, two tracks could converge on one hand and fill both slots, so the second hand was never detected again.

## Build

### Using Make (on Frame)

From `depth-runtime/`:

```sh
# MediaPipe / Mercury hand viewer:
make hand-viewer OPENXR_INCLUDE=/path/to/openxr-sdk/include -j4

# Stereo NIR: SteamVR driver (tracking) and viewer (OpenXR client):
make nir-hand-driver NIR_ORT=/home/steamos/nirhands-viewer/ort -j4
make nir-hand-viewer OPENXR_INCLUDE=/path/to/openxr-sdk/include -j4

# Headless check of the driver library (fake OpenVR host, recording through the FIFO):
make bin/nir_hands_driver_harness
```

`make nir-hand-driver` builds a position-independent `libhexecutor_host.a` in `../build-hand-driver` (`nir-hand-driver-host`). It links it, the `nirhands` sources and the engine into `steamvr/frame_nir_hands/bin/linuxarm64/driver_frame_nir_hands.so`, with ONNX Runtime found through an rpath to `NIR_ORT`. Only `HmdDriverFactory` is exported. `openvr_driver.h` comes from `OPENVR_INCLUDE`, `samples/hand-tracking/.work/openvr/headers` (ValveSoftware/openvr, BSD-3-Clause), or the copy SteamVR ships in `/opt/steamvr/tools/hellovr_vulkan_linux/src/openvr/headers`. The viewer no longer links ONNX Runtime or the executor.

The color viewer requires Eigen 3.3 or newer for Mercury. If CMake cannot find an installed Eigen package, pass `MERCURY_EIGEN_INCLUDE=/path/to/eigen` to Make or `-DMERCURY_EIGEN_INCLUDE=/path/to/eigen` to CMake.

`make hand-viewer-host` builds `libhand_tracking_host.a`, `libmercury_executor_networks.a`, `libmercury_hand_tracking.a`, and `libhexecutor_host.a`. Hand shaders are compiled with `glslc` (or `glslangValidator -V`) if available, or fall back to precompiled `.spv` shaders if neither compiler is present.

### Using CMake

From repository root:

```sh
cmake -S depth-runtime -B build-runtime -DOPENXR_INCLUDE=/path/to/openxr-sdk/include
cmake --build build-runtime --target frame_hand_viewer --parallel
```

`frame_nir_hand_viewer` is always enabled. When `NIR_ORT` is set (or detected at `samples/hand-tracking/.work/ort/...`) and `openvr_driver.h` is found (`OPENVR_INCLUDE` or the locations above), the driver target is also enabled. It writes a complete driver folder to `build-runtime/steamvr/frame_nir_hands`:

```sh
cmake -S depth-runtime -B build-runtime -DOPENXR_INCLUDE=/path/to/openxr-sdk/include -DNIR_ORT=/home/steamos/nirhands-viewer/ort
cmake --build build-runtime --target frame_nir_hand_viewer driver_frame_nir_hands --parallel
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

For stereo NIR hands, install the driver once, restart SteamVR, then run the viewer. Run from `depth-runtime/` in an SSH terminal with a TTY:

```sh
./scripts/install_nir_hand_driver.sh          # CDSP (QNN16); --cpu for ONNX Runtime; --force rewrites the options
# restart SteamVR; vrserver.txt then shows "[frame_nir_hands] waiting for FRNIR001 pairs on /tmp/frame-nir-hands/pairs.fifo"
./scripts/run_nir_hand_viewer.sh              # capture helper -> driver FIFO, plus the viewer
```

`install_nir_hand_driver.sh` registers `steamvr/frame_nir_hands` with `vrpathreg adddriver` and writes the driver options to `~/.config/frame-nir-hands/driver.args`. It uses the same `FRAME_NIR_MODELS`, `FRAME_NIR_QNN16_DIR`, `FRAME_NIR_LOADER`, `FRAME_NIR_ENGINE`, `FRAME_NIR_BOOTSTRAP` and `FRAME_NIR_CHUNK_PROBE` defaults as the former launcher. Words after `--` are appended, for example `-- --async-detect`. Edit the file and restart SteamVR to change backend, model or tracker options. The driver setting `driver_frame_nir_hands.arguments`, when not empty, replaces the file. `driver_frame_nir_hands.argumentsFile` names a different file, and `driver_frame_nir_hands.enable false` turns the driver off. `--uninstall` unregisters it. A rejected option is logged to `vrserver.txt` with the full option list, and the driver then does not load.

The development Frame uses `--max-wake-seconds 60` in its driver arguments and `steamvr.allowEyeTracking=false`. XRService on that headset uses GripNet and keeps controller FeatureNN off the DSP. On 2026-12-02, an 80 s V9 Opt v2 replay of two loops of `gen-use-0449` at 30 Hz crossed a wake rotation, passed the driver harness and restored DSP state. Estimated mid-exposure to host DSP submission was 17.0 / 19.7 / 29.4 ms at p50 / p90 / p99. Those estimates include the replay's synthetic camera timestamps. [Wake lifecycle and XRService configuration](../hexecutor/operations.md#xrservice-controller-featurenn-and-continuous-wakes)

The Frame's ARM64 GCC build uses integer area resize for 1056 × 1024 camera images at the 224 and 256 detector sizes. The original and optimized versions produced identical output bytes for 720 camera images at each size. In separate 1,198-pair V9 Opt v2 runs with the 60 s setting, the resize reduced the median from completed stereo pair to DSP submission from 2.79 to 1.67 ms. Estimated mid-exposure to DSP submission fell from 17.00 to 15.97 ms. The full-v3-split package started with keypoints on 1,137 of 1,154 timed pairs and saw no median improvement from the detector change. [Detector resize implementation](../../samples/hand-tracking/nirhands/src/geometry_ops.cpp)

Live full-v3-split capture on the development Frame on 2026-12-02 timed 500 steady-state pairs, with the detector first on every pair. The V4L2 readout stamp to first DSP submission was 3.90 / 5.07 / 8.54 ms at p50 / p90 / p99. With the 12 ms mid-exposure offset, the estimate was 15.90 / 17.07 / 20.54 ms. Median camera polling and final-eye discovery took 0.62 ms, pixel copy 0.13 ms, FIFO delivery 1.15 ms, and the engine took 1.82 ms from FIFO completion to submission. The timing build streamed camera pixels directly to its private FIFO and logged timestamps only.

The XRService `captureSessionSettings.trackingCameras` settings `streamingMode: 0` and `slamFrameFPSMode: 4` produced 1,080 continuous-exposure stereo pairs at 89.64 Hz, with no interval above 1.5 times the 11.16 ms median. Run the capture helper with `--continuous` or set `FRAME_NIR_CONTINUOUS=1` for either launcher. The full-v3-split detector measured readout to DSP submission at 18.39 / 21.79 ms p50 / p90 when fed all pairs and 3.81 / 4.53 ms when fed alternate pairs. Both are detector-first measurements. The 30 Hz exposure offset has yet to be calibrated for continuous mode.

`run_nir_hand_viewer.sh` asks for sudo credentials and runs the capture helper from `FRAME_NIR_CAPTURE` (default `/tmp/nirhands-live/stream_nir_pairs`) into the driver's FIFO (`FRAME_NIR_FIFO`) through an unprivileged `cat`. On exit it stops that relay, and the helper ends on SIGPIPE. Viewer options pass through. The former pipeline options (`--models`, `--qnn16-dir`, `--async-detect`, `--cpu` and the rest) now fail with a pointer to the options file. `scripts/run_nir_hand_capture.sh` runs only the capture, so any OpenXR application gets NIR hands while it runs. For paced replay without sudo, write `pace_nir_pairs.py` output into the FIFO and run the viewer with `FRAME_NIR_SOURCE=none`.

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

`make check` includes portable tests for the camera-space joint fit, bone topology (both 21-joint MediaPipe and 26-joint Mercury/OpenXR hierarchies), degenerate and nonfinite inputs, quaternion rotations, world-locking transforms, two-hand tracking, duplicate-track suppression, smooth hand mesh topology/skinning/MANO binary loading, intra-hand and inter-hand finger collision resolution, and auxiliary button debouncing. Device validation additionally needs real 3D joint alignment on both hands, world locking under head motion, ongoing OpenXR submissions, visible/hidden session transitions, close/reopen, signal exit, live auxiliary button toggling, translucent/outline visual checks on passthrough, and eye-client restoration when an eye client is present. Host tests alone do not prove device inference, rendering, or restoration.

`test_openxr_hand_joints` (in `make check`) checks the NIR joint conversion: OpenXR joint frames are rotations with −Z toward the child joint and +Y dorsal on both hands, positions survive 21→26→21, and the SteamVR bones match ALVR's conversion to 1e-12. The skeleton also composes back to the same OpenXR joints.

On Frame, `bin/nir_hands_driver_harness DRIVER.so RECORDING.raw [--harness-loops N] DRIVER-OPTIONS...` loads the driver library outside `vrserver`. It uses fake settings, properties, log, host and input interfaces and a fixed HMD pose (1.6 m up, 20° yaw). It feeds the recording through the FIFO, restamped as live. It plays the recording N times (4 by default). It checks device properties, skeleton components, connection before, during and after the stream, the controller handoff (a fake controller 3 cm from a tracked palm, then 5 m away), plausible hand size and position through the published skeleton, session close and `Cleanup`. Use `--models` without `--qnn16-dir` to keep the CDSP out of it. When using the CDSP, the harness allows extra time for the stock eye client to restart before the session close completes. It does not show what SteamVR's OpenXR runtime makes of the skeleton.

On 2026-11-30, all checks passed with `models-full-v3-split` on ONNX Runtime (2 threads) and 53 pairs of `live-1414.raw`. The step was 48–49 ms p50 and 67–73 ms p90 on the CPU, so 5 of 53 pairs were not inferred. The publisher sent about 250 valid updates per second per hand while hands were tracked. Through the published skeleton, wrist→middle knuckle was 9.8 cm p50 (9.3–10.2 cm p5–p95), and the palm was 0.40 m p50 in front of the head. After the stream ended the devices disconnected and the session closed. `Cleanup` took 88 ms.

On 2026-12-02, all harness checks passed on the Frame V9 build with both W8A16 programs loaded. The 106-pair run published valid left-hand poses, passed controller handoff and closed after the stream. The DSP control, callback and memory hashes returned to their idle values, and the stock eye client was running after close.
