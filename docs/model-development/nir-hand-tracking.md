# Stereo NIR hand tracking

The native NIR viewer consumes stereo tracking-camera frames, detects and updates hand tracks, and publishes 21 joints per hand to OpenXR. Use the ONNX Runtime CPU path as a reference or supply an explicit QNN16 program directory to run both networks on the CDSP. The runtime viewer guide covers capture permissions, calibration, build targets, launcher flags and visibility/cleanup. [OpenXR hand viewer](../runtime/hand-tracking-viewer.md)

## Capture, replay and model contract

- `stream_nir_pairs` uses the existing XRService tracking-camera buffers. `FRNIR001` carries raw stereo grayscale pairs and is required by the native viewer. The Python host viewer also accepts compressed `FRNIR002` JPEG pairs, and can record and replay them with timestamps and sequences. Capture and transport latency matter independently of inference. [Capture helper](../../samples/hand-tracking/tools/stream_nir_pairs.cpp), [host viewer](../../samples/hand-tracking/tools/nirhands_live.py)
- Use the matching rig YAML or measured session calibration. Reject low-confidence or high-reprojection-error labels in profile/evaluation runs and compare configurations on the same recording. Keep Frametop recordings and derived results local under the dataset terms. Python tools support offline replay, peer-pipeline comparison, and per-user bone profiles from two-view labels. [Replay](../../samples/hand-tracking/tools/nirhands_replay.py), [Evaluation](../../samples/hand-tracking/tools/nirhands_take.py), [Profile builder](../../samples/hand-tracking/tools/nirhands_profile.py)
- A model package contains `detector.onnx`, `keypoints.onnx` and `manifest.json`. A skeleton export supplies heatmaps, visibility, palm, angles and scale to the host decoder. Its manifest carries the 33-value mean profile and may enable tight crops from prior tracked joints. The viewer supports `--output skeleton|heatmap|combined` and `--heatmap-weight`. Tracking continues to use the skeleton when the display uses auxiliary heatmap or mixed angles. [Native pipeline](../../samples/hand-tracking/nirhands/src/pipeline.cpp), [Skeleton fit](../../samples/hand-tracking/nirhands/src/skeleton.cpp)
- The RepDet and V9 Opt v2 QNN16 package uses detector `arch: repdet_v4` and keypoint `npu_graph: split_v9_opt_v2` in the manifest. The DSP accepts RepDet's pixel-unshuffled crops and calibration maps directly in NHWC order. Keypoints use view-major crop and glare-mask inputs, then the named `heads_onnx` file decodes the outputs on the CPU. The program's first dimension is twice the hand batch. This package uses the pure QNN16 path and runs the CPU heads with four threads by default. Set `NIRHANDS_V9_HEAD_THREADS` to override that count.
- `nirhands_replay --qnn16-dir ... --check-cpu` compares decoded outputs with ORT on the same crops when built with `NIRHANDS_QNN16`. Compare track identity, metric joint error, jitter and capture-to-result timing separately. [Native replay](../../samples/hand-tracking/nirhands/tools/nirhands_replay.cpp)

## QNN16 build and validation

1. Export the detector and selected development checkpoint with `export_nirhands_onnx.py --project PROJECT --checkpoint CHECKPOINT --output DIR`. Compare decoded ONNX outputs with evaluation-mode PyTorch on nondegenerate crops. [Exporter](../../samples/hand-tracking/tools/export_nirhands_onnx.py)
2. Compile the ONNX with the provisioned QAIRT toolchain for the v75 target. Record versions, hashes and input shapes. The recorded 96 px skeleton export uses `--input-dim crops=1,2,96,96 --input-dim second_valid=1`. Decode the context with `htp_graph.py --no-source-names`. [Compiler wrapper](../../hexecutor/offline/compile_qnn.py), [context decoder](../../samples/depth-model/tools/htp_graph.py)
3. Capture the graph trace using the matching trace hook, generate tensor-log config with `qnn16_lower.py --write-tensor-config`, then capture the tensors. Per-model `trace.sh` helpers and their logs live in the local work directories. Pass the matching QAIRT function map to the lowerer and program builder. [Trace hook](../../samples/depth-model/sim/qnn_trace_hook.cpp), [lowerer](../../hexecutor/offline/qnn16_lower.py)
4. Use `qnn16_program.py --tensors trace/tensors.bin` and pass `--context-binary` when the context cannot be resolved by hash. Assign staging with `qnn16_scratch.py IN.q16p OUT.q16p [CONSTANTS.q16c]`. Q16P inputs use NHWC. Keep the matching constants and model manifest with each program. [Program builder](../../hexecutor/offline/qnn16_program.py), [scratch planner](../../hexecutor/offline/qnn16_scratch.py)
5. Run the ISS and compare its exported outputs against ORT independently. For a kernel change run `--fuzz KIND --all` for the affected op kinds, the scratch poison test where relevant, and both real-crop references. Record per-op cycles with `QNN16_SIM_CFLAGS=-DQ16_SIM_PER_OP`. [Simulator driver](../../hexecutor/build-scripts/test_qnn16_program_sim.sh), [scratch poison test](../../hexecutor/tests/test_qnn16_scratch_poison.py)
6. Run each program alone on the Frame and compare outputs with the same ISS run. Then check two-hand native replay and a bounded headset session. Record DSP and wall latency separately, including wake rotations, and verify cleanup. [Device validation](../hexecutor/validation.md#coverage-to-establish-on-frame), [launch commands](../runtime/hand-tracking-viewer.md#run)

### Reproducibility details

- Files named `trace/crops.raw` in earlier tight96 work were zero-filled. The full_v2 real-crop comparison used `real/nhwc20.raw` and `real/nhwc50.raw` with fresh simulator outputs. Check hashes before comparing any old result. `--compare` checks the no-tile float reference and can flag local differences even when the final outputs agree.
- When layouts change, inspect the Q16P scratch total and partial-tile write footprints. The widened QNN16 scratch range resolved the earlier 768-byte shortfall. The full_v2 program used 4,031,360 bytes. Preserve neighboring views when an HMX store spans a partial tile.
- QAIRT 2.50 places some indirect constants and a fused tanh table in pool 2. The program builder can recover the scale head's table from the matching context when capture validation fails. Keep context and function-map versions paired. Some architectures still require a stride-2 convolution where the context would otherwise emit an unsupported MaxPool variant.

## Recorded evidence and follow-up

### Tracking throughput at 90 Hz replay (2026-12-02)

On Frame, the driver harness paced all 1,198 pairs of `gen-use-0449` at 90 Hz. It used the installed full-v3-split keypoint program (`0c6cde5ecd55`) and engine (`2b5ce2c58d8c`). Timings below are medians of 150-result windows after the startup window. Pair-ready latency runs from the last FIFO byte to publication of a tracker result. The simulated OpenVR host received both hands in the steady portions of the recording.

| Configuration | Results/s | Pair ready → result p50 / p90 / p99 |
| --- | ---: | ---: |
| Both networks on CDSP, 1 s wake rotation | 59.9 | 21.0 / 30.3 / 67.6 ms |
| Optimized crops, CPU detector with 3 threads, CDSP keypoints, 1 s rotation | 84.8 | 10.6 / 17.0 / 56.7 ms |
| Same CPU/CDSP split, 2 s rotation for the experiment | 87.1 | 10.5 / 12.6 / 28.6 ms |

The paired crop experiment produced identical tensors for 240 pairs. The CPU-detector configuration uses `detector.onnx` (`2a702f76f2e0`) and can consume detections on a later frame when a confirmed hand is already tracking. The harness passed controller handoff, skeleton publication and idle shutdown. DSP control, callback, memory hashes and stock eye tracking recovered after the runs. The driver still defaults to a 1 s wake rotation. The CPU-detector result covers replay through tracker publication on the headset and still misses sustained 90 Hz and an 11 ms p90.

At 94 Hz replay with the experimental bootstrap `d7dda0a4a31a` and 2 s rotation, the six warm windows each produced more than 90 results/s (90.3–92.8). The median of the window medians was 10.9 ms, and window p90 ranged from 13.6 to 20.5 ms. The window medians ranged from 10.6 to 13.5 ms. This stress run demonstrates throughput headroom under replay while wake rotations and queueing still affect latency.

The follow-up build (`3d07eabbfd90`) used ARM64 round-to-nearest-even for crop pixels and `--prefer-fresh-pairs` to clear a stale queued pair after a stall. With the same bootstrap and 2 s rotation, three loops at 96 Hz supplied 3,594 pairs. Across 21 warm windows the build sustained 92.0 results/s, with window medians of 10.2–10.5 ms and window p90 of 10.6–11.2 ms. A repeat with aggregate instrumentation measured **92.0 results/s** and **10.33 / 10.81 / 20.75 ms p50/p90/p99** over 3,242 warm results. Warm throughput excludes the first 150 results. The optimized driver was exercised through the on-device harness and passed the handoff and shutdown checks.

Two further 3,594-pair runs measured the Frame's VPH rail with the headset plugged in and the display off. VPH averaged **7.52–7.69 W** during warm replay versus **3.61–3.62 W** before replay. Peak reported values were **8.58 W** and **8.86 W**. The MAX34417 sysfs values were read every 25 ms and refreshed about every 2 s, so shorter peaks can fall between updates. The VPH figure is a board-rail reading, and the idle comparison includes the cost of replay itself. The on-device harness passed and DSP state was restored. [Linux hwmon interface](https://docs.kernel.org/hwmon/sysfs-interface.html)

At 30 Hz, four 1,198-pair runs in CPU, DSP, DSP, CPU order used the same keypoint program, bootstrap, 2 s wake rotation and replay settings. The CPU detector used three ONNX Runtime threads. The Frame was plugged in with its display off. Power values cover warm replay after the first 150 results.

| Detector backend | Mean VPH by run | Peak reported VPH by run | Warm result rate |
| --- | ---: | ---: | ---: |
| CPU | 5.00 / 4.97 W | 5.41 / 5.78 W | 29.4–29.6 results/s |
| DSP | 4.49 / 4.45 W | 4.62 / 4.74 W | 29.4–29.6 results/s |

The DSP detector reduced average VPH by **0.52 W (10%)**. The summed CPU rails averaged 0.87 W with the CPU detector and 0.36 W with the DSP detector. The summed NSP rails moved from 0.36 W to 0.44 W. All four runs passed the driver harness checks and restored DSP state.

### Host preprocessing on Frame (2026-12-02)

The detector area resize specializes the common four- to six-tap horizontal spans while preserving the accumulation order. The keypoint crop projects camera-space rays directly and uses the same optical cone and zero-border bilinear sampling.

On Frame with GCC `-O3` and CPU 2 affinity, alternating runs over the same 240 pairs of `gen-use-0449` took about 0.85 ms per RepDet view and 2.75 ms per 160-pixel stereo crop before these changes. The candidate took about 0.79 ms and 2.25 ms. The detector tensors, keypoint crop tensors and stereo-valid flags matched byte-for-byte. The crop benchmark varied anchor, radius and handedness across the recorded images.

The Frame V9 replay build ran both W8A16 programs on engine `0a4d93f52452`, with detector `b4a0aa433cae` and keypoints `4f8cd77ae11d`. Across four 240-pair runs, detector seeds and published track outputs matched the baseline. This slice exercised detector recovery more heavily than steady tracking, with only 17 published hand results per run. The preprocessing comparison used the Frame V9 source tree with the shared geometry changes applied to it.

A second alternating comparison lowered the track-start scores for diagnostic coverage and kept them fixed across both builds. All 240 frames matched, including 12 two-hand frames per run. Median step time was about 14 ms in both builds. A thread-count sweep on the candidate measured the CPU keypoint heads at 5.25, 4.45, 3.81 and 3.72–3.74 ms p50 with one through four threads respectively. Three and four threads had overlapping whole-step means in this sweep.

### RepDet and V9 Opt v2 host work on Frame (2026-12-02)

The in-tree adapter reproduced the Frame V9 replay with the same W8A16 artifacts listed above. Over all 1,198 pairs of `gen-use-0449`, detector seeds and tracks matched, including 149 two-hand frames with the same diagnostic track-start scores. In the 240-pair detector benchmark on CPUs 2 and 3, direct NHWC preprocessing reduced two-view host work from 1.38–1.39 ms to 0.96–0.97 ms p50 with a mocked DSP call.

Tentative tracks reuse their projected crops when they retry with the opposite handedness. On 240 recorded pairs and varied anchors, producing both handedness inputs fell from 4.28 to 2.16 ms p50 on CPU 2. Both input tensors matched the independent crop calls. The 1,198-pair diagnostic replay kept its 14.08 ms whole-step median.

### QNN16 cold open on Frame (2026-12-02)

Keeping the chunk-map probe and the inference bootstrap in one transport eliminated an eye-client restart during startup. On a paced loop of a recorded left-hand segment, the Frame V9 driver opened in 1.97–2.02 s versus 3.71–3.82 s across alternating runs with the same W8A16 artifacts above. All four harness runs passed controller handoff, publication and idle close. Four independent 240-pair replays reproduced the same seeds and tracks. DSP control, callback, memory hashes and stock eye-client recovery were checked after each replay and after a malformed bootstrap was rejected following a successful probe.

| Run | Result |
| --- | --- |
| Original detector and heatmap keypoints | About 8.8 ms per detector call and 14.3 ms per keypoint call on Frame in the 2026-11-13 tile-kernel comparison. |
| `skeleton_tight96_full_v2` on two real crops, 2026-11-16 | Layout-aware L2 normalization and transpose reduced ISS cycles from 72.70M to 50.76M and device keypoints from 33.0 to 18.2 ms per hand. Outputs matched the paired ISS references bit for bit. |
| Same recording, two-hand native replay | Combined output mode improved p50 from 72.3 to 41.5 ms and p90 from 122 to 76 ms. The optimized run's p99 was 129 ms, with roughly 50 ms wake-rotation stalls. ORT CPU replay measured p50 26 ms with three threads on cores that overlap the compositor. |
| Auxiliary heatmap versus skeleton on the full_v2 recording | Against a two-view FAH-L reference for 298 hands, skeleton MPJPE / fingertip error was 15.2 / 26.0 mm and auxiliary heatmap error was 11.3 / 19.1 mm. These figures describe that recording and reference. |

Verify worn tracking and perf with the exact optimized engine on a current deployment. The highest remaining ISS costs in the recorded full_v2 profile were CONV3X3 (11.2M cycles) and weight-staging COPY (6.9M). Reestablish the baseline before tuning them. For the alternative UmeTrack trunk, compare disparity and visibility outputs on a trained checkpoint and real crops before drawing accuracy conclusions.

## Temporal skeleton at 30+ fps with two hands (2026-11-21)

Model: cowfish `temporal_tight96_v1` (full_v2 fine-tuned with a ConvGRU memory, previous-output prior and dt input).
Export: `samples/hand-tracking/tools/export_nirhands_onnx.py` (`TemporalSkeletonKeypointExport`, arch
`temporal_skeleton`; state as explicit tensors, `prior_to_root` and the running scale on the host). The graph is
written for QAIRT + the QNN16 engine: prior through a 1x1 conv on a tiled map, `1 - u` from negated gate weights,
GRU convs split per input, pre-activation means exposed as `gru_logits` (blocks activation fusion into 3x3 convs),
hidden state output as 32-channel pieces, and `fast_corr`: the epipolar correlation as one-hot depthwise shift
convs plus a block-diagonal mean conv, the fuse conv split over f0 / f1 / a 32-channel [corr, valid] map
(`--slow-corr` keeps the original ops). Export check: 5-step rollout vs `model.step`, < 2e-6.

Engine / lowering changes (hexecutor): `Q16_TANH` (kind 64) and HVX tiles for SIGMOID and TANH (SiLU core;
tanh = 2 sigmoid(2x) - 1 in qf32), L2NORM HVX path for partial channel groups (masked stores; the old bit-exact
scalar form under `-DQ16_L2NORM_SCALAR_PARTIAL`), `qnn16_program.py`: `Tanh.fp16`, `Mul.fp16_special` (equal
shapes), pool-3 / missing fused-tanh tables (QAIRT 2.50 constant). The tile forms are approximations: the program
fuzz (`--fuzz 17/64`) reports them like the existing SWISH tile (max abs ~0.004-0.008 on random inputs).

| Program (one hand, real crops with state) | Simulator | DSP |
| --- | --- | --- |
| first temporal lowering (identity-conv tanh, scalar sigmoid) | 74.1M pcycles | 40 ms |
| + TANH op, SIGMOID tile | 58.0M | 22.0 ms |
| + fast_corr, split fuse conv, L2NORM tile (`temporal-v4`) | 47.0M | 20.6 ms |

DSP vs ORT on two real crops: keypoints 0.004, disparity 0.001, visibility 0.013, hidden 0.0015.

Native pipeline (`samples/hand-tracking/nirhands`): per-track `TemporalState` (hidden NCHW on every backend);
`Models` hybrid constructor (hand 0 on the CDSP, hand 1 and a third track on ORT sessions, ORT detector);
`set_npu_fallback` (the DSP hand reruns on ORT after a budget or while an NPU call is stalled, with a wake-rotation
predictor for the 1 s wake limit); `TrackerConfig::async_detect` (detector on a worker thread, seeds used on the
next frame against the tracks' centres at detection time); `TrackerConfig::tentative_when_full`;
`NIRHANDS_TRACE_TRACKS=1` prints per-track keypoint times of slow frames. Viewer and `nirhands_replay` flags:
`--hybrid --npu-budget MS --fallback-threads N --async-detect --no-tentative-when-full --max-wake-seconds S`.

Replay of the first 600 pairs of `full-v2-20261116-0459` on the Frame (pairs >= 10):

| Configuration | Step mean | p90 | max | > 33 ms |
| --- | --- | --- | --- | --- |
| both hands on the CDSP (v4) | 56.7 ms | 67.5 | | 100% |
| ORT only, 3 threads per hand | 31.3 ms | 36.8 | | 36% |
| hybrid + async detect, 1 s wake | 27.1 ms | 27.6 | ~75 | 7% (wake rotations, third tracks) |
| hybrid + async + 60 s wake + no tentatives when full | 24.4 ms (41 fps) | 26.5 | 27.4 | 0% |

Same hand-frames in all runs; hybrid outputs 0.17 mm median (p90 0.62) from the ORT temporal path; raw-joint
acceleration 1.29 mm vs 1.96 for full_v2. The 60 s wake relies on XRService keeping its controller FeatureNN off
the CDSP (see the hexecutor operations notes).

Redeployed after the 2026-11-30 factory reset as `~/nirhands-skel/run/{models,q16,in}-temporal-v4` with the
deployed engine (de126aa1, shared with the full_v3 and V9 packages) and the full_v3 detector program (same
`detector.onnx`). The keypoint program's 15 outputs on both real crops are byte-identical to the simulator. It
takes 14.5 ms on the DSP per hand, against 20.6 ms with the 2026-11-21 engine. A replay of 300 pairs of
`gen-use-0449` gave step p50 32.1 / p90 43.3 ms with everything on the CDSP. With `--hybrid --threads 3` it gave
24.0 / 41.4 ms. Both runs had 212 two-hand frames and the same track ids. Launch with
`MODEL=temporal ~/nirhands-skel/run_viewer.sh` (all on the CDSP) or `MODEL=temporal-hybrid`. It has not yet run
live in the headset.

## Capture → inference → display alignment (2026-11-22)

The in-headset viewer now starts inference when a pair arrives and latches the scene after `xrWaitFrame`. It runs the async DSP detector after the step publishes, so on detector frames the keypoints no longer wait behind it. It takes the head pose at mid-exposure (V4L2 stamp − 12 ms). SteamVR also gave the viewer 72 Hz, which holds 30 Hz results unevenly; the launcher now sets the per-app rate to 120 Hz with `vrcmd`.

In a paced replay at 120 Hz, exposure→display was 59–67 ms p50, with p90 within one display frame of it. Under the old timing it was 88 / 99 ms. Step p90 fell from ~30 to ~21–25 ms with the same keypoint programs. The largest remaining term is SteamVR's ~26 ms latch→display horizon. Measurements, flags and the replay method: [viewer timing](../runtime/hand-tracking-viewer.md#nir-capture-inference-and-display-timing-2026-11-22). Frame build: `~/nirhands-sync` → `~/nirhands-skel/main-viewer/bin/frame_nir_hand_viewer-sync1122`. Launchers: `~/nirhands-skel/run_viewer_full_v3_sync.sh` (live) and `check_sync_timing.sh` (paced replay, no sudo). Not yet run live with the camera.

## Split NPU graph for umetrack-trunk models (2026-11-22)

The deployed full_v3 program lost most of its CDSP time outside the convolutions:
- the `[2B,C] → [B,2C]` view reshape and a 513-channel concat became transposes;
- the soft-argmax softmax ran on the DSP;
- the small MLPs ran on the DSP too.

`export_nirhands_onnx.py --npu-split-hands N` writes the same weights in two parts. `keypoints_npu.onnx` is the
CDSP graph:
- the inputs are `mono16`, `crops_vm` (view-major crops), `mono8` and `off_axis_map`;
- the views are joined by batch slices and a channel concat;
- the valid flag is a gate, a bias-free 1×1 conv with the features as its residual;
- the graph stops at the heatmap and disparity maps and the pooled features.

`heads.onnx` holds the soft-argmax and the MLPs. The manifest marks this with `npu_graph: split_v1`.
`Models` (`pipeline.cpp`, `Models::npu_split`) packs and unpacks the NPU tensors and runs `heads.onnx` on one ORT
thread, about 0.3 MMAC per hand. ORT sessions keep using `keypoints.onnx`. The viewer needs no changes: the
program's first input is `[B,…]`, so `npu_batch` is detected as before.

Lower `keypoints_npu.onnx` with the usual steps; the cowfish harness `stereo_nir_hands/scripts/dsp_arch/`
(`prepare_split.py`, then `lower_sim.sh`) does them. Accuracy:
- ONNX vs PyTorch: 3e-6.
- `test_npu_layout` covers the split packing (third argument).
- `nirhands_replay --check-cpu` with a 1-hand split program gives DSP vs CPU keypoints 0.00085 mean-of-max
  (old program 0.00089).

| full_v3, both hands per call | old program | split |
| --- | --- | --- |
| DSP alone (`check_full_v3_split.sh`, bit-identical to ISS) | 15.7 ms | 9.0 ms |
| Replay, 600 pairs of `full-v2-20261116-0459`, pure DSP, async detect: keypoints p50 / step mean | 18.8 / 21.9 ms | 11.8 / 15.0 ms |
| Same replay, joints vs ORT fp32 (mean per hand) | 1.04 mm | 0.91 mm |
| Paced headset replay (`check_*_timing.sh`, 120 Hz): step p50, exposure→display p50/p90 | 18.3–19.0 ms, 58.5/58.5–66.8 | 12.1–12.7 ms, 56.3/56.3 |

On the Frame:
- **Build tree:** `~/nirhands-split` (the worldsmooth tree plus this change). Its `nirhands_replay` and
  `build-hand-viewer/bin/hexecutor_qnn16_run` are persistent current runners. The Nov 13 runner in
  `~/nirhands-skel/build` rejects current programs.
- **Binary:** `main-viewer/bin/frame_nir_hand_viewer-split1122`.
- **Package:** `run/models-full-v3-split` and `run/q16-full-v3-split`.
- **Launchers:** `run_viewer_full_v3_split.sh` (live, the sync1122 launcher with this package) and
  `check_split_timing.sh` (paced, no sudo).
- **Not yet run live with the camera.**

Measurements and other candidate trunks are in cowfish `stereo_nir_hands/docs/dsp_architecture_search_2026-11-22.md`.
