# Performance and evidence

There are multiple execution generations in this repository. State the engine, generated schedule, arithmetic oracle, input set, and timing boundary before comparing numbers.

## Distinct baselines

| Path or build | Recorded warm time | Meaning |
| --- | ---: | --- |
| Pinned runtime `prepared-qnn` package | about 23 ms | Primary run list selected by the ordinary bridge's pinned artifact identities |
| Older `prepared` reference package | about 15.5 s | Full exact prepared execution; useful for reference, unsuitable for live updates |
| Accurate primary candidate before later scheduling | 42.014 ms | Starting point of the later accuracy-preserving optimization work |
| Exact-plane/replay candidate | 14.598 ms | Later native arithmetic/staging improvements; superseded as the fastest measured recipe |
| Final recorded `l8` primary recipe | 9.681 ms | Active-block scheduling; 54/54 runs over 27 synthetic cases, plus jitter/adversarial-order evidence |

The `l8` paired smoke measurements were roughly 9.65 ms. The full-case median is the more complete headline. These are depth-engine measurements, not camera-to-display latency or proof of real-scene metric accuracy. The alternate model was not automatically covered by the optimized primary schedule.

## What produced the durable gains

Exact u8 conversion planes, compact staging, reduced pool/cache traffic, and per-command plan replay improved native execution substantially. Splitting worker work into dependency-aware lanes and tightening active memory footprints improved it further. Waiting-thread behavior and unnecessary barriers mattered alongside kernel arithmetic. Read [scheduling](scheduling.md) for mechanisms and rejected changes.

Older peak-GEMM measurements establish HMX capability. Early AXI measurements establish a DDR bottleneck in specific firmware/session states. Neither justifies assuming that the current model is limited by a low clock. The later live probes found both AXI and HMX configured correctly.

## Oracle and accuracy

“Exact” must identify its reference. The tree has used a simulator oracle, native-hardware rounding oracles, and a mixed-rounding accurate candidate. Matching an older hardware oracle did not necessarily meet the later f32 error goal.

The final primary work retained byte identity with its selected accurate oracle over the synthetic case set. Those cases include shifts, flat patterns, ramps, and noise. They do not establish accuracy on real stereo pairs, calibrated uncertainty, room-scale stability, or generalization of a future distilled model.

Standalone legacy-device Conv/Add/Convert and tested MatMul graphs matched their compatible simulator on exercised inputs. Full-model textured-input differences remained unexplained. Do not use the superseded blanket midpoint-rounding explanation as an established result.

## Measuring changes

Use paired alternating control/candidate runs, distinguish first-call setup from warm inference, and retain input/output and binary identities. Profiling can add material overhead. Caller wall time, summed worker cycles, lane busy time, and per-op overlap totals are different quantities and cannot be added indiscriminately.

A schedule model is useful for prioritizing work, not a timing oracle. Active-block scheduling predicted the direction of a measured gain; the later split-merge design predicted a large gain but actually regressed. New synchronization and workspace structures need device timing even after numerical checks pass.

Raw reports, engine binaries, captures, and source snapshots remain local under the ignored build/report locations. The former dated performance diary is recoverable in prior Git history and the external documentation recovery copy. The current recipe and analysis code are [here](../../samples/depth-model/deployment/lanes/).

## Q16P NIR hand keypoints, 2026-12-01

Both integer convolution handlers now walk packed weights by stride and use a hardware loop for HMX tile pairs. W8A8 space-to-depth shuffles four pixels per HVX vector for eligible Crouton layouts. W8A16 output conversion rounds the exact product to nearest even and avoids scanning all 65,536 codes when an output scale is first seen.

On Steam Frame with kernel `7.2.0-g72c2485b7cd2`, `hexecutor_qnn16_run` ran the V9-Opt v2 keypoint programs in round-robin order with the same two crop/mask pairs (`c0` and `c1`). Three pairs of baseline and optimized sessions ran 12 rounds per session. The table uses the DSP timer and separates the first inference in each session from the remaining rounds. AXI and HMX clock frequencies were not sampled during these runs.

| Precision | Baseline warm median | Optimized warm median | Optimized first-call median | Warm reduction vs. FP16 |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 12.89 ms | 12.87 ms | 13.20 ms | — |
| W8A8 | 9.52 ms | 8.43 ms | 8.56 ms | 34% |
| W8A16 | 9.94 ms | 9.73 ms | 9.65 ms | 24% |

The baseline W8A16 first-call median was 24.19 ms. Every paired output matched byte-for-byte within its precision. The DSP control words, callback, and loader, payload, and arena regions matched their idle snapshots after the benchmark. These timings cover the DSP keypoint program on those inputs.

The Q16P image SHA-256 prefixes were `f4faa9e67a34` for FP16, `4da65b5d344d` for W8A8, and `4f8cd77ae11d` for W8A16. The baseline engine was built from `e0a340395cc7` and the baseline and optimized engine SHA-256 prefixes were `2eba26f38451` and `3de62229d22f`. The crop/mask SHA-256 prefixes were `400e89a2ee27` / `648949bdea2a` for `c0` and `ce7dce656f10` / `525d4d834525` for `c1`.

### Input preparation and convolution phases

W8A16 input quantization now rounds in centered code space before adding the zero point. The vector error margin scales with the centered value, and the scalar correction still handles half-step ties. On the same artifacts and inputs, the warm W8A16 median fell from 9.58 to 9.04 ms across 44 samples per build. The engine order was baseline, optimized, optimized, baseline, with one session per input at each position and the first inference excluded. Outputs matched byte-for-byte. The optimized engine SHA-256 prefix was `3f0e498f32f6`.

A separate instrumented run split convolution into activation staging and output-pointer setup, HMX issue, completion, and partial-output copies. The first phase accounted for 67% of measured W8A8 convolution cycles and 74% of W8A16 convolution cycles on both inputs. Stride-1 3×3 layers dominated that phase. The live AXI and HMX clock register snapshots matched the 750 MHz and 979.2 MHz configurations, respectively.

Distributing stride-1 3×3 staging across spatial tiles and input channel groups cut the warm median from 8.32 to 8.17 ms for W8A8 and from 8.99 to 8.60 ms for W8A16. The FP16 control was 12.85 ms in the same optimized sessions. The two-input pairing and sample count matched the input preparation test. Output bytes and the Frame's idle DSP snapshots matched across the two builds. The optimized engine SHA-256 prefix was `bb7e35be64a8`.

Keeping W8A16 staging pairs in HVX registers and reusing the shared shuffled pair reduced its warm median from 8.56 to 8.24 ms in a four-input comparison with 56 samples per build. W8A8 measured 8.13 and 8.24 ms in the same sessions. A two-input repeat with W8A8 running first measured 8.12 and 8.20 ms for W8A8 and 8.72 and 8.34 ms for W8A16. The W8A8 source was identical between the two builds. All paired outputs matched byte-for-byte. The optimized engine SHA-256 prefix was `d99689874a04`.

### Sliding W8A8 convolution and sparse input correction

For eligible W8A8 stride-1 3×3 layers, the prepared engine's sliding HMX kernel reuses staged rows across taps. Its activation addressing requires contiguous triples of VTCM blocks. The generic nine-window path covers other placements. This schedule took 140 of 156 stride-1 3×3 layers on the keypoint image. W8A8 output conversion also reuses an aligned Crouton vector load across four adjacent pixels. Together the changes cut the warm median from 8.22 to 7.99 ms. The optimized engine SHA-256 prefix was `02cba76dc44f`.

Both input converters now carry uncertain lanes in a bit mask and correct only the indicated codes. W8A16 dropped from 8.32 to 7.70 ms in its paired trial. Adding the W8A8 correction changed its median from 7.99 to 7.86 ms, with W8A16 at 7.68 ms in the same optimized sessions. Each trial used 56 warm samples per build across four input pairs, in baseline/optimized/optimized/baseline engine order. Paired outputs and idle DSP snapshots matched. The final input-correction engine SHA-256 prefix was `2db381004c13`.

Using the HVX register lookup instruction for W8A8 linear clipping reduced its warm median from 7.85 to 7.74 ms in the same paired design. The scalar reference still builds the table. In a separate round-robin run with 72 warm samples per precision on the same four inputs, FP16 measured 12.85 ms, W8A8 7.61 ms, and W8A16 7.72 ms. Repeated outputs matched and the DSP returned to its idle state after the run. The engine SHA-256 prefix was `6e91efba63aa`.

### Reusing W8A16 block addresses and correcting sparse W8A8 arithmetic lanes

The W8A16 staging loop now resolves input block addresses once per run of rows in the same block. In its paired trial the warm median fell from 7.69 to 7.56 ms, with matching outputs. W8A8 add and multiply now use the same word-lane masks as the input converters to revisit only uncertain results. In a separate paired trial W8A8 fell from 7.70 to 7.61 ms. The simulator checked all 65,536 operand pairs for each of the seven add and multiply parameter sets in the keypoint image.

Packing contiguous W8A16 activation and weight tiles into deep HMX loads cut the number of loads issued for the 3×3 layers from 92,952 to 5,880 per inference. The prototype reproduced the output bytes but raised the Frame median from 7.56 to 7.74 ms, so the engine retains the per-pair issue loop.

Restricting deep loads to fully contiguous tiles still raised the W8A16 median, from 7.55 to 7.69 ms. Reading the aligned center tap in place raised it from 7.54 to 7.89 ms. Reordering the staged row stores shifted W8A16 from 7.55 to 7.50 ms while the unchanged W8A8 control shifted from 7.67 to 7.60 ms. These trial kernels reproduced the output bytes.

The build with row-address reuse and sparse arithmetic had warm medians of 12.86 ms for FP16, 7.54 ms for W8A8, and 7.57 ms for W8A16 in the same round-robin comparison. Each precision had 72 warm samples across four input pairs. Its outputs matched the prior engine byte-for-byte and the Frame returned to the same idle DSP state. The engine SHA-256 prefix was `ba6e02cb0b62`.

### Vectorizing quantized format conversion and width moves

The W8A8 engine now moves four 32-channel pixels per HVX vector in eligible format conversions and full-width slices. The warm median fell from 7.58 to 7.19 ms. Applying the same approach to two-input width concatenation, including a predicated merge when the seam falls inside a vector, brought the median from 7.23 to 6.93 ms in a separate trial.

W8A16 layout conversion now uses one halfword shuffle or deal per two-pixel vector when moving 32-channel rows between compact NHWC and Crouton. Its warm median fell from 7.58 to 7.15 ms. Each paired trial used 56 warm samples per build across four input pairs. The Frame outputs and idle DSP snapshots matched, and V75 simulator checks covered padded rows, absent blocks, and partial W8A8 vectors.

Reusing source vectors across neighboring W8A16 staging tiles raised the median from 7.58 to 7.71 ms. Overlapping activation staging with HMX raised it from 7.52 to 7.91 ms. The output-pointer binding trial moved W8A16 from 7.59 to 7.52 ms and the unchanged W8A8 control from 7.61 to 7.56 ms.

The engine with both precisions' format improvements measured **12.90 ms FP16, 6.93 ms W8A8, and 7.14 ms W8A16** in a round-robin comparison. Each precision had 72 warm samples across four input pairs. Outputs matched the previous engine byte-for-byte within each precision, and the Frame returned to the same idle DSP state. The engine SHA-256 prefix was `6b56f2590917`.

Eligible W8A16 width concatenations and slices now copy whole pairs and shuffle halfwords when a pair crosses a seam or starts at an odd source column. The paired W8A16 median fell from 7.15 to 7.05 ms. The W8A8 control moved from 6.88 to 6.86 ms. All four input pairs matched byte-for-byte, and the simulator checked 128 combinations of seam or slice alignment, padding, absent blocks, and alias rejection. The engine SHA-256 prefix was `d9ff23b38d4d`.

W8A8 add and multiply now initialize the 128 KiB pair memo only on the scalar path. The vector path computes codes directly and calls the scalar reference for lanes near rounding boundaries. Removing the redundant clear and unused vector memo branches reduced the paired W8A8 median from 6.90 to 6.84 ms. The W8A16 control measured 7.07 and 7.09 ms. The Frame outputs matched, and a simulator check exercised both paths with one, two, four, and eight workers. The engine SHA-256 prefix was `ed04895c50f6`.

The W8A16 input converter now computes its starting coordinates once per worker and advances them as it quantizes. This reduced W8A16 from 7.06 to 6.99 ms in a paired trial. The W8A8 control measured 6.89 and 6.93 ms. The Frame outputs matched, and the simulator checked 250 layouts covering odd vector tails, padding, and multiple batches. The engine SHA-256 prefix was `6636f7008c0e`.

The combined engine measured **12.85 ms FP16, 6.85 ms W8A8, and 6.98 ms W8A16** with 72 warm samples per precision across the four input pairs. That is 47% lower DSP latency for W8A8 and 46% lower for W8A16 relative to FP16. Outputs matched the row-address reuse engine byte-for-byte within each precision, and the Frame returned to its prior idle DSP state. The combined engine SHA-256 prefix was `74e43ad99704`.

Integer convolution accounted for 40% of the summed median operator cycles in W8A8 and 56% in W8A16. Stride-1 3×3 convolution alone accounted for 40% of the W8A16 total. These shares use the final inference profile from each of the eight comparison sessions.

### Staging the common W8A16 convolution alignment

A phase-instrumented build attributed 70% of W8A16 stride-1 3×3 phase cycles to activation staging and output-pointer setup, 24% to the HMX instruction loop, 1% to completion, and 4% to copying partial outputs. The profile covers 156 convolutions across four input pairs. An activation-load simulator probe found that passing row-offset addresses to the current HMX instruction sequence changed hundreds of output codes. The tested window modifiers also changed codes, so the engine continues to stage aligned tiles.

When the first input window starts at row 7 and column 3 of its block, the ten source rows split across three block rows as 1, 8, and 1. The new HVX path uses that fixed schedule and emits the three column windows together. This path covers 140 of the model's 156 W8A16 stride-1 3×3 convolutions. The general staging path handles other alignments. The paired W8A16 median fell from 7.00 to 6.73 ms. The W8A8 control moved from 6.86 to 6.77 ms. The simulator matched the reference staging bytes across 54 layouts that included absent blocks, odd widths, and reversed worker order.

The round-robin comparison measured **12.83 ms FP16, 6.78 ms W8A8, and 6.74 ms W8A16** with 72 warm samples per precision across the four input pairs. Outputs matched byte-for-byte within each precision and the Frame's idle DSP state matched its earlier snapshot. The engine SHA-256 prefix was `b37e58469809`.

Fetching two activation pointers per HMX loop iteration reproduced the output bytes but shifted W8A16 from 6.74 to 6.76 ms. The unchanged W8A8 control moved from 6.77 to 6.78 ms in the same comparison. The current engine uses the original loop.

### Packing 16-channel exports

Two 16-channel pixels fill one HVX vector of FP32 values. The W8A8 exporter gathers both pixels together, and the W8A16 exporter walks complete rows and converts a packed pixel pair at a time. In the respective paired trials, median 16-channel export cycles fell from 641,034 to 310,462 for W8A8 and from 278,677 to 137,740 for W8A16. The simulator checked 144 layouts per precision with shifted origins, absent blocks, and row tails.

The W8A8-only build also raised the standalone W8A16 median from 6.77 to 6.99 ms. The linked HMX leaf moved, and the mixed-precision profiles placed most of the extra cycles in convolution. Two changes to the HMX function and loop alignment failed to recover the difference. A separate W8A16 rounding prototype matched every signed code difference at 32 scales and reduced export cycles by 11–13%. Adding it to the packed export build raised the W8A16 median from 6.76 to 6.80 ms and the FP16 control from 12.87 to 13.01 ms.

The retained build with both packed exporters measured **12.88 ms FP16, 6.72 ms W8A8, and 6.73 ms W8A16**. The same alternating comparison measured 12.89, 6.79, and 6.75 ms on the staging build. Each engine and precision had 72 warm samples across four input pairs. Their outputs matched the existing reference bytes within each precision, and the Frame's idle DSP state matched its prior snapshot. The retained engine SHA-256 prefix was `29857ea0a4bf`.

### Reusing quantized inputs across overlapping tiles

The engine can quantize one frequently read input slot once per inference and copy its quantized tiles from uncached DDR. Reuse requires matching conversion parameters, enough repeated reads to cover the copy, and space disjoint from session state. The keypoint graph uses it for the W8A8 mask input and the W8A16 crop input.

In an alternating comparison with 56 warm samples per build across four input pairs, toggling one data byte in the same linked engine reduced W8A8 from 6.62 to 6.51 ms and W8A16 from 6.67 to 6.59 ms. The median summed cycles for the cached input operators fell from 476,248 to 263,245 in W8A8 and from 1,520,708 to 1,360,744 in W8A16. The outputs matched byte-for-byte. The simulator checked 84 W8A8 and 250 W8A16 layouts, including input changes between cache lifetimes. Separate planner checks covered memory bounds, aliased input and output slots, and mismatched conversion parameters.

The retained engine measured **12.81 ms FP16, 6.45 ms W8A8, and 6.53 ms W8A16** in an alternating comparison with the packed-export build, which measured 12.86, 6.70, and 6.69 ms respectively. Each engine and precision had 72 warm samples across four input pairs. Their outputs matched the reference bytes within each precision, and the Frame returned to its prior idle DSP state. The retained engine SHA-256 prefix was `37e139fde132`.

### Fixed-point multiply and stride-2 activation staging

W8A8 multiply can form the centered byte product and scale it in Q22. Lanes within 1/64 of a rounding boundary use the scalar reference. The simulator checked all 65,536 pairs for every model arithmetic parameter set and 32 additional multiply parameter sets. The Frame's median summed multiply cycles fell from 1,082,848 to 983,128, and its W8A8 median fell from 6.56 to 6.50 ms.

Eligible W8A16 stride-2 3×3 convolutions share aligned and shifted activation windows across taps that read the same space-to-depth phase. The simulator matched 96 staging layouts, including absent blocks and odd widths. The Frame's median summed cycles across the 12 stride-2 convolutions fell from 625,452 to 332,932, and its W8A16 median fell from 6.51 to 6.38 ms. Both trials used 56 warm samples per build, held the linked layout fixed, and reproduced the output bytes.

A W8A8 space-to-depth prototype extracted both adjacent phases with one vector deal. It matched the output bytes and shifted the paired W8A8 median from 6.42 to 6.43 ms. The engine keeps the existing space-to-depth kernel.

Combining the fixed-point multiply and stride-2 staging changes raised the full W8A8 median from 6.46 to 6.52 ms. W8A8 convolution used more cycles in that build even as multiply used fewer. Moving both new kernels into a later text section brought W8A8 back to 6.46 ms and measured 6.39 ms in W8A16. The retained build includes the stride-2 staging change. It measured **12.87 ms FP16, 6.44 ms W8A8, and 6.33 ms W8A16**, against 12.83, 6.44, and 6.55 ms in its paired baseline. Each engine and precision had 72 warm samples across four input pairs. Outputs matched within each precision and the Frame returned to its prior idle DSP state. The retained engine SHA-256 prefix was `b4ca7603ceb2`.

### Sharing pointwise HMX completion waits

The recorded graph already uses existing activation blocks for all 204 pointwise convolutions in each precision. The W8A16 planner found 37 groups of independent pointwise operations covering 136 operators with fully logical output blocks. A placement check split the group when a synthetic physical alias was added. A shared completion wait removed 99 drains. In same-binary comparisons, reusing the existing convolution launcher reduced W8A16 from 6.38 to 6.26 ms. Issuing directly from the validated block tables reduced it from 6.41 to 6.16 ms and cut the median summed pointwise cycles from 1,487,977 to 989,086.

A separate tile loop for two input groups and one output group matched the reference in 48 simulator cases and changed warm median latency by 0.02–0.03 ms. Loading its bias once per operation or replacing masked copies of whole vectors produced similar or slower DSP medians across the two precisions. These trials used 56 warm samples per build across four input pairs and matched the existing output bytes.

The retained engine dispatches the preplanned batches from the resident loop. Its alternating comparison measured **12.82 ms FP16, 6.51 ms W8A8, and 6.11 ms W8A16**, against 12.90, 6.46, and 6.38 ms on the stride-2 build. Each engine and precision had 72 warm samples across four input pairs. Outputs matched the reference bytes and the Frame returned to its prior idle DSP state. The linked change gained 0.28 ms in W8A16 and added 0.05 ms in W8A8. The engine SHA-256 prefix is `438711ee8224`.

### Exact W8A8 mask multiplication

A W8A8 pointwise batching prototype found 43 independent pairs. A placement check split a batch when a partial-output temporary overlapped the following input, and 256 simulator cases preserved output padding across deferred copies. Neither the batches nor a streamlined single-op path improved the graph median by a measurable amount. The engine retains the original W8A8 pointwise path.

For zero-point-free W8A8 multiply with matching input and output scales and an unsigned mask scaled by 1/255, the result is the byte product divided by 255 and rounded to the nearest integer. The quotient stays at least 1/510 of a code away from a rounding boundary, which leaves room for the scalar reference's float32 rounding. The simulator checked all 65,536 byte pairs across ten matched scales. In the same linked engine, W8A8 improved from 6.55 to 6.34 ms. The 16 affected operators fell from 635,824 to 238,168 summed median cycles, and W8A16 measured 6.13 and 6.11 ms. Each engine had 56 warm samples per precision across four input pairs, with byte-identical outputs.

The retained kernel extracts and interleaves the high bytes directly. It measured **12.92 ms FP16, 6.34 ms W8A8, and 6.10 ms W8A16**, against 12.82, 6.49, and 6.09 ms in the paired baseline. Each engine and precision had 72 warm samples across four input pairs. Outputs matched the reference bytes and the Frame returned to its prior idle DSP state. The retained engine SHA-256 prefix was `d8c301864c4b`.

### Reusing W8A8 quantized crop pixels

W8A8 now reserves a second input cache when another slot has enough overlapping tile reads. The planner places the crop data below the existing mask cache and keeps both ranges clear of session state. Crop copies handle horizontal and vertical padding in HVX. The simulator matched 360 cropped layouts across two successive inputs, and a planner check verified that a state overlap disables the second cache while preserving the first.

Enabling the crop cache in the same linked engine reduced W8A8 from 6.30 to 6.22 ms and cut median summed cycles across the 16 crop input operators from 1,080,410 to 935,901. W8A16 measured 6.19 ms in both cases. A prototype using unaligned full-vector stores reduced W8A8 by 0.11 ms and added 0.05 ms to W8A16 relative to its paired baseline. A separate fixed-grid rounding prototype produced identical W8A8 codes in the exercised layouts and left latency flat.

The retained engine measured **12.87 ms FP16, 6.25 ms W8A8, and 6.12 ms W8A16** against 12.95, 6.32, and 6.12 ms in the paired baseline. Each engine and precision had 72 warm samples across four input pairs. Outputs matched the reference bytes and the Frame returned to its prior idle DSP state. The retained engine SHA-256 prefix was `4649c5023828`.

In a separate instrumented run with crop reuse enabled, integer convolution accounted for approximately 44% of summed operator cycles in W8A8 and 52% in W8A16. Stride-1 3×3 layers alone accounted for approximately 28% and 40%, respectively.

### Reusing exact W8A8 clipping tables

The 56 W8A8 linear clipping operators use five distinct quantization parameter sets. The resident engine caches the scalar and packed HVX tables by the four exact parameter words. The simulator checked all 256 byte codes across 42 table lookups, including hits and replacements. The full 872-operator W8A8 simulator run also matched all three prior output tensors byte-for-byte.

In a same-binary comparison across four input pairs, caching cut the W8A8 median from 6.34 to 6.07 ms. The median summed cycles across the clipping operators fell from 890,302 to 463,706. W8A16 stayed at 6.21 ms. Each precision and build had 56 warm samples, and the output bytes matched.

The clipping-cache build measured **12.87 ms FP16, 6.01 ms W8A8, and 6.18 ms W8A16** against 12.87, 6.22, and 6.16 ms in the paired crop-cache baseline. Each engine and precision had 72 warm samples across four input pairs. The outputs matched the reference bytes, and the Frame returned to its prior idle DSP state. The engine SHA-256 prefix was `e74dc86701c4`.

Two W8A16 staging trials also reproduced the reference bytes. Walking tile coordinates incrementally left the summed 3×3 operator cycles effectively flat. Specializing the middle six rows of fully present stride-1 input blocks reduced median summed stride-1 cycles from 4,551,830 to 4,459,195. Linking that specialization into the clipping-cache engine brought W8A16 from 6.18 to 6.13 ms and raised W8A8 from 6.02 to 6.14 ms in the paired three-precision comparison. The clipping-cache build was retained.

### W8A16 input rounding and aligned crop copies

The input converter can check rounding boundaries on a Q14 integer grid. Scaling the clamped positive estimate by a power of two changes only its exponent. The integer margin covers the same reciprocal, product, and bias rounding errors. Uncertain lanes still use the scalar correction. The V75 simulator matched the scalar reference for 1,573,632 values across six scales, including rounding boundaries, saturation, and exceptional inputs.

For even-width quantized source rows with one padded pixel on each side, adjacent source vectors can supply one aligned output vector at a time. The copy retains the previous source vector in a register and fills padded rows with the input zero point. The simulator reproduced all 420 reference layouts, including partial and full padding.

In same-binary trials with 56 warm samples per precision and variant, the rounding check reduced W8A16 from 6.21 to 6.08 ms. Median summed input-operator cycles fell from 1,702,392 to 1,523,165. Testing the aligned copy independently brought W8A16 from 6.14 to 6.09 ms and reduced median summed crop input cycles from 1,366,704 to 1,239,585. Outputs matched across all four input pairs in both trials.

A later placement of the stride-1 staging specialization measured 6.18 ms W8A8 and 6.19 ms W8A16, against 6.03 and 6.16 ms in the same comparison. The staging specialization was discarded.

The rounding-only build measured 12.89 ms FP16, 5.99 ms W8A8, and 6.04 ms W8A16 against 12.89, 6.02, and 6.16 ms on the paired clipping-cache baseline. In the direct comparison with the rounding-only build, the retained rounding-and-copy engine measured **12.87 ms FP16, 5.99 ms W8A8, and 5.88 ms W8A16** against 12.87, 6.01, and 5.99 ms. Each engine and precision had 72 warm samples across four input pairs. The Frame outputs matched the reference bytes and its idle DSP state was restored. The full 728-operator W8A16 simulator run also matched the three prior output tensors byte-for-byte. The retained engine SHA-256 prefix was `cab95156c955`.

### Stride-1 block lookup and W8A8 arithmetic

On the rounding-and-copy engine, convolution accounted for approximately 46% of summed W8A8 operator cycles and 54% of W8A16 operator cycles. The W8A16 stride-1 3×3 layers accounted for about 42% of summed operator cycles.

A W8A16 staging variant resolves the nine spatial source block addresses once per output tile and indexes the channel groups within those ranges. The simulator matched 216 layouts with absent blocks and nonzero tile origins. In a same-binary Frame comparison it reduced the summed stride-1 operator cycles from 4,548,720 to 4,451,658 and shifted the W8A16 median from 6.02 to 5.97 ms.

Testing Q22 multiply only on the 12 W8A8 multiply operators outside the exact 1/255 path left their summed operator cycles essentially flat. The simulator reproduced all byte pairs for the seven model add and multiply parameter sets and 32 additional sets. An unmasked path for wholly logical arithmetic blocks matched 450 simulator layouts and reduced summed arithmetic cycles from 1,599,576 to 1,533,006. Its W8A8 median shifted from 6.22 to 6.18 ms in the same binary. Reusing the masked loop with an all-lanes predicate also matched the simulator layouts and moved the Frame median from 6.11 to 6.13 ms. The retained engine uses the existing arithmetic paths.

The retained W8A16 block lookup build measured **12.92 ms FP16, 6.00 ms W8A8, and 5.86 ms W8A16** against 12.90, 6.04, and 5.91 ms on the paired rounding-and-copy baseline. Each engine and precision had 72 warm samples across four input pairs. All outputs matched the reference bytes and the Frame returned to its prior idle DSP state. The retained engine SHA-256 prefix was `7979983209ea`.

Two same-binary runs also tested the cost of per-operator timing, with the engine order reversed on the second run. Suppressing cycle reads and stores increased the W8A8 median by 0.04–0.10 ms and the W8A16 median by 0.08–0.10 ms across the two trials. The outputs matched and the engine retains operator timing.

### Planning convolution placement once per session

The engine can reuse VTCM placement decisions derived from the validated program image. W8A16 records staging and output pointers for single-chunk 3×3 convolutions, along with the output blocks that need a partial copy. W8A8 records the disjoint contiguous triples and temporary blocks used by its sliding HMX kernel. Both plans occupy bounded resident pools. A convolution that cannot be planned uses its existing placement path.

The planner check covered 168 W8A16 convolutions, 38,472 staging and output pointers, and 128 partial copies. It also checked 140 W8A8 sliding plans, 12,000 record words, and 1,432 temporary block pointers. Both checks exercised insufficient pool capacity.

Full-program V75 simulations enabled the plans and matched all three prior output tensors within each precision. The W8A8 run executed 872 operators and the W8A16 run executed 728.

In same-binary Frame trials across four input pairs, the W8A16 median fell from 6.00 to 5.23 ms. The median summed 3×3 operator cycles fell from 4,771,435 to 3,317,527. W8A8 fell from 6.10 to 5.56 ms and its median summed stride-1 3×3 operator cycles fell from 3,265,316 to 2,255,708. Each variant and precision had 56 warm samples. Outputs matched byte-for-byte.

The retained build shares one per-operator index across both plan types. It measured **13.02 ms FP16, 5.49 ms W8A8, and 5.17 ms W8A16** against 12.95, 6.03, and 5.85 ms on the paired block-lookup baseline. Each engine and precision had 72 warm samples across four input pairs. The Frame outputs matched the reference bytes and its idle DSP state was restored. The engine's loaded memory footprint grew from 307 to 727 KiB, including the bounded plan pools. Its SHA-256 prefix was `a4024f86c0d5`.

The retained engine's profile put convolution at about 41% of summed operator cycles in W8A8 and 47% in W8A16. Stride-1 3×3 convolution remained the largest convolution cost in both precisions.

### Reusing pointwise convolution placement

Pointwise convolution can also reuse activation and output pointers when its input blocks already match the output grid. The planner checked all 204 pointwise convolutions in each keypoint program, including 408 partial output blocks in W8A8 and 264 in W8A16. The plans use the same bounded tile pool as W8A16 3×3 convolution.

In a same-binary Frame trial with 56 warm samples per variant and precision across four input pairs, W8A8 moved from 5.77 to 5.49 ms and W8A16 from 5.21 to 5.03 ms. Their summed pointwise operator cycles fell from 1,484,042 to 1,034,192 and from 1,128,934 to 837,226, respectively. All output bytes matched. A separate trial caching W8A8 sliding-store descriptors moved the W8A8 median from 5.58 to 5.56 ms and the W8A16 control from 5.21 to 5.24 ms.

The retained engine issues planned pointwise convolutions directly, including those in W8A16 batches with a shared completion wait. It measured **12.84 ms FP16, 5.25 ms W8A8, and 5.03 ms W8A16** against 13.02, 5.49, and 5.17 ms on the paired placement baseline. Each engine and precision had 72 warm samples across four input pairs. Outputs matched the reference bytes and the Frame returned to its prior idle DSP state. The loaded engine grew by 3.5 KiB. Its SHA-256 prefix was `2cd97fb2fe28`.

Both full-program V75 simulations enabled the plans and reproduced all three prior output tensors within each precision. In the retained Frame profile, stride-1 3×3 convolution accounted for about 24% of W8A8 operator cycles and 34% of W8A16 operator cycles.

### Reusing stride-1 activation source addresses

The stride-1 staging workers can read the input row and block addresses from the session plan. The plan stores addresses only. Workers still read the current inference's activation data and write the same staging blocks. Address checks covered 140 W8A8 sliding layouts and 140 fixed-phase W8A16 layouts, including 1,320 and 288 absent source blocks, respectively. Both checks exercised capacity fallback.

In separate same-binary Frame trials, W8A8 improved from 5.29 to 5.21 ms and W8A16 from 5.07 to 4.99 ms. Median summed stride-1 3×3 cycles fell from 2,315,827 to 2,243,027 in W8A8 and from 3,064,188 to 2,896,370 in W8A16. Each variant and precision had 56 warm samples across four input pairs. Outputs matched within both precisions.

The full-program simulator trials enabled the tables and reproduced all three output tensors within each precision. The combined build with resident tables measured 5.28 ms W8A8 and 5.03 ms W8A16 against 5.29 and 5.02 ms in its paired baseline. It added 166 KiB to the loaded engine.

The retained W8A8-only build measured **12.97 ms FP16, 5.20 ms W8A8, and 5.04 ms W8A16** against 12.87, 5.30, and 5.05 ms in its paired baseline. Each engine and precision had 72 warm samples across four input pairs. Outputs matched the reference bytes and the Frame returned to its prior idle DSP state. The loaded engine grew by 35 KiB. Its SHA-256 prefix was `15a2f8be8a4f`.

Placing both source tables above the maximum working scratch of the session measured 5.38 ms W8A8 and 5.03 ms W8A16 against 5.20 and 5.06 ms on the retained W8A8-only build. This variant reproduced the output bytes and was discarded.

### W8A16 stride-1 launch setup

With pointwise and tile placement plans enabled, an instrumented run measured the 156 W8A16 stride-1 3×3 convolutions across four input pairs. Summed median cycles were 547,824 for launch setup (18%), 1,514,504 for staging (49%), 891,568 for HMX issue (29%), and 118,264 for completion and copies (4%). The run reproduced all output bytes.

Replacing nullable source-block loads with an aligned read-only zero block matched all 216 simulator layouts and the Frame reference bytes. In the same binary, it moved W8A16 from 5.07 to 5.19 ms.

Adding a fixed tap order to that loop still moved W8A16 from 5.06 to 5.13 ms. A separate all-binary input conversion shortcut matched the Frame outputs and moved W8A8 from 5.20 to 5.18 ms and W8A16 from 5.21 to 5.15 ms in its linked trial. The engine kept the existing staging loads and input converters.

Planning the worker parameters and HMX launch descriptors together covered 156 stride-1 convolutions. In a same-binary comparison across four input pairs, W8A16 went from 5.13 to 5.03 ms and W8A8 from 5.28 to 5.27 ms. Each variant and precision had 56 warm samples, with byte-identical outputs.

The full-program W8A16 simulator run used all 156 launch plans and matched the three prior output tensors. The first production build with launch plans measured 5.25 ms W8A8 and 5.03 ms W8A16 against 5.18 and 5.04 ms in the paired baseline. It added 51 KiB of resident memory. Each engine and precision had 72 warm samples across four input pairs and reproduced the reference bytes.

Moving the launch helpers later in the linked engine measured 5.31 ms W8A8 and 5.06 ms W8A16 against 5.20 and 5.04 ms in its paired baseline. Both launch-plan builds reproduced the reference bytes and restored the Frame's prior idle DSP state. The W8A8 source-address build was retained.

### Constant copies and VTCM fills

The W8A8 and W8A16 programs each copy about 3.4 MB of constants per inference, with 78 of 80 copies aligned to 128 bytes. The aligned four-vector copy loop matched 1,224 V75 simulator cases, including short tails and scalar-only scratch. In a same-binary Frame trial it moved W8A8 from 5.14 to 5.15 ms and W8A16 from 5.09 to 5.10 ms. Outputs matched and the engine kept its existing copy loop.

The copy-schedule planner found 21 reusable runs covering 72 copies in W8A8 and 19 runs covering 68 copies in W8A16. Local checks covered overlapping destinations, worker splits, short tails, and insufficient capacity. A separate contiguous fill also matched 193 V75 simulator cases, including the full 4,095-block span, untouched boundary bytes, and a noncontiguous fallback.

Both full-program copy-schedule simulations reproduced the prior output tensors byte-for-byte. The W8A16 same-binary simulator run reduced copy cycles from 1,983,150 to 1,976,088 while emulating the four workers serially.

The corresponding same-binary W8A8 simulation reduced copy cycles from 1,964,250 to 1,957,374 and matched all three output tensors. A separate V75 microbenchmark of the complete 4,095-block VTCM fill alternated the two loops over four repeats. With the worker partitions emulated serially, the contiguous loop took 197,214 cycles against 245,799 for the indexed loop, a 20% reduction.

The hardware comparisons resumed after SSH connectivity returned. The contiguous fill lowered W8A8 from 5.21 to 5.12 ms and W8A16 from 5.05 to 4.96 ms in the same binary. The copy-schedule cache lowered medians from 5.22 to 5.19 ms and from 5.07 to 5.05 ms, respectively. Each variant and precision had 56 warm samples across four input pairs. Output bytes matched and the DSP state and stock eye client were restored.

Shortening the main thread's wait pause from 255 to 63 cycles moved the W8A8 median from 5.21 to 5.19 ms and the W8A16 median from 5.07 to 5.05 ms. This comparison also used 56 warm samples per variant and precision with matching outputs and restored device state.

Median cycles for the initial fill fell from 183,182 to 38,407 in W8A8 and from 196,927 to 40,208 in W8A16. The contiguous task gives each worker one span and avoids reading a block offset for every 2 KiB. Its first production build measured 13.18 ms FP16, 5.08 ms W8A8, and 4.99 ms W8A16, against 12.95, 5.17, and 5.05 ms in the paired baseline. The FP16 graph has no `Q16_FILL` operators.

The retained build places the fill helpers in the late DSP text section. It measured **12.88 ms FP16, 5.05 ms W8A8, and 5.00 ms W8A16**, against 12.92, 5.18, and 5.02 ms on the paired baseline. Each build and precision had 72 warm samples across four input pairs. All outputs matched the reference bytes, and the DSP state and stock eye-tracking availability were restored. The retained engine SHA-256 prefix was `67942aca9a6c`.

### Partial convolution output copies

An aligned spatial edge with all 32 channels can copy one 128-byte vector per row. The V75 simulator checked 5,760 W8A8 and 2,304 W8A16 clipped copies, including untouched padding. In the same-binary Frame trial the aligned copy moved W8A8 from 5.24 to 5.13 ms and W8A16 from 5.05 to 5.05 ms.

A separate trial stored clipped row and column bounds and the channel count in each planned partial-output record. The placement check covered 408 W8A8 pointwise copies, 264 W8A16 pointwise copies, and 128 W8A16 3×3 copies, including insufficient plan capacity. In the same-binary Frame trial, W8A8 moved from 5.18 to 5.11 ms and W8A16 from 5.08 to 5.05 ms. Each trial used 56 warm samples per variant and precision across four input pairs. Outputs matched byte-for-byte and the Frame returned to its prior DSP and eye-tracking state.

The full-program V75 run with both copy changes reproduced all three reference tensors in each precision. The production builds lost the isolated gains on Frame. Each candidate was paired against the retained contiguous-fill engine with 72 warm samples per engine and precision across four input pairs.

| Candidate | FP16 median | W8A8 median | W8A16 median | Paired control, FP16 / W8A8 / W8A16 |
| --- | ---: | ---: | ---: | --- |
| Aligned copy | 12.86 ms | 5.15 ms | 5.05 ms | 12.85 / 5.05 / 5.02 ms |
| Aligned copy and planned bounds | 12.83 ms | 5.15 ms | 5.07 ms | 12.88 / 5.03 / 5.01 ms |
| Planned bounds | 12.85 ms | 5.17 ms | 5.00 ms | 12.85 / 5.05 / 5.01 ms |

The engine retains the contiguous-fill build and its existing partial copies. The bounds-only change added about 26 KiB of loaded memory and raised W8A8 latency by 0.13 ms in its paired run. All three production comparisons reproduced the reference bytes, and the DSP state and stock eye-tracking availability were restored.

In the retained engine's final paired profile, stride-1 3×3 convolution accounted for 24% of measured W8A8 operator cycles and 34% of W8A16 cycles. Crop quantization accounted for 13% and 15%, respectively. These percentages describe operator timings. The earlier W8A16 phase breakdown put activation staging at about half the stride-1 convolution cost.

## W8A16 NIR hand detector

The RepDet V5 detector export from the V9-Opt v2 package was calibrated with one saved, preprocessed stereo input using QAIRT 2.50.0.260828. The W8A16 Q16P image uses per-channel 8-bit weights and stages all 206 convolutions for HMX. It retains the FP16 package's external float32 NHWC input and output shapes. Constants were 5.28 MB in W8A16 and 10.48 MB in FP16.

On Frame with engine `67942aca9a6c`, 48 warm runs per precision on that same input gave DSP p50/p90 of **6.26/6.33 ms for FP16 and 4.80/4.84 ms for W8A16**. Host inference p50 moved from 6.67 to 5.21 ms. W8A16 convolution accounted for 44% of measured operator cycles, padded input conversion for 24%, and space-to-depth for 11%. The DSP state and stock eye-tracking availability were restored.

The Frame, V75 simulator, and QAIRT produced byte-identical W8A16 outputs. Against FP16, mean absolute raw-output error was 0.196 and the maximum was 1.355 on the saved input. Detection accuracy on held-out stereo pairs remains unverified. The source ONNX hash prefix was `99d3d157ef90`. The staged W8A16 program and constants had SHA-256 prefixes `29ae3277eead` and `2c4ba182421d`.

### Reusing detector input codes and space-to-depth loads

The detector's two views occupy exactly 512 KiB after input conversion. Applying the cache limit to the payload lets the 16 overlapping crops reuse the converted pixels. The allocation still reserves its alignment, vector guard and disjoint session state. The planner check exercised the exact-size payload and an overlapping state range. On Frame the cache-only build moved the DSP median from 4.76 to 4.51 ms. A flat cache-fill loop matched 318 simulator layouts and moved the DSP median from 4.53 to 4.65 ms in its paired comparison. The cache continues to use the existing converter.

For the detector's space-to-depth layout, both horizontal phases draw their values from the same two input vectors. A single worker loads the pair and shuffles both outputs. The V75 check matched the existing kernel on 288 layouts with missing blocks and partial rows. In a separate Frame comparison, space-to-depth cycles fell from 928,808 to 435,946, and the DSP median moved from 4.76 to 4.54 ms.

The first combined engine reduced detector DSP p50/p90 from **4.76/4.85 ms to 4.22/4.26 ms**. Its W8A8 keypoint median rose from 5.05 to 5.14 ms. Moving the geometry dispatch to the late DSP text section restored the earlier addresses of the existing hot kernels. The V75 dispatch check matched the existing kernel across 576 cases, including layouts that selected the fallback.

The late-dispatch build measured detector DSP p50/p90 of **4.22/4.26 ms**, against **4.75/4.83 ms** in its paired baseline. Summed padded-input cycles fell from 2,081,360 to 1,663,491 and space-to-depth cycles fell from 915,528 to 431,738. Each comparison used 48 warm runs per engine on the same saved stereo pair. All Frame outputs matched the previous W8A16 output byte-for-byte. The model program and constants kept the hashes above, and the DSP state and stock eye-tracking availability were restored. The late-dispatch engine SHA-256 prefix was `807cb77e9c10`.

The retained build's keypoint medians were 12.84 ms FP16, 5.06 ms W8A8 and 4.99 ms W8A16, against 12.86, 5.04 and 4.99 ms in the paired baseline. Each engine and precision had 72 warm samples across four input pairs. All keypoint outputs matched the reference bytes, and the DSP state and eye-tracking availability were restored.

### Detector 3×3 convolution phases

The detector phase profile covers 152 3×3 convolutions in four Frame sessions on the saved stereo pair. Summed median cycles were 546,216 for setup, 1,584,784 for staging and pointer binding, 1,187,960 for HMX issue, and 85,920 for completion and partial copies. Staging and pointer binding accounted for 47% of the measured convolution phase cycles. The issue window measures time in the HMX command path. The instrumented engine measured 4.26 ms against 4.20 ms in its paired baseline and reproduced the reference bytes.

An aligned center-tap prototype bound source blocks only when the plan's staging and HMX output writes were disjoint from those blocks. It reproduced the reference bytes and increased the detector DSP median from 4.21 to 4.28 ms across 48 warm samples per engine. The retained engine uses the existing staging path.

The detector schedule contains 97 adjacent 3×3 operator pairs, 65 with independent source and output footprints. The original staging ranges overlap in those 65 pairs. A greedy prototype reassigned dead VTCM blocks for 50 disjoint pairs. The reassigned program reproduced the original output in the V75 simulator with serial convolution dispatch.

The overlap prototype used three HVX workers to stage the second convolution while the main thread issued the first convolution to HMX. It drained HMX once for both outputs. All 50 pairs ran on Frame. The paired operators' summed cycles fell from 2,028,274 to 1,769,058 and the end-to-end DSP median fell from 4.21 to 4.16 ms against the retained engine on the same reassigned program. An independent same-binary comparison, toggled by a single byte, measured 4.34 ms with serial dispatch and 4.16 ms with overlap. Each comparison used 48 warm samples per engine on the saved stereo input.

Serial and overlapping dispatch also matched the original detector byte-for-byte on a second input made by swapping, shifting and scaling the saved views. Frame restored the DSP state and stock eye-tracking availability in both comparisons. A refactor that shared the existing staging setup and VTCM footprint helpers matched the reference bytes and measured 4.23 ms against 4.22 ms on the same reassigned program. The overlap kernel and reassigned program remain experimental.

### Detector scheduling and HMX issue throughput

The late-text pair variants measured 4.11 and 4.08 ms against 4.21 ms in their respective paired baselines. Both ran 50 pairs and reproduced the output bytes. The faster variant kept the ordinary convolution setup in its original hot path and moved the added pair helpers to late text.

A disjoint staging schedule with groups of up to four covered 112 convolutions and ran 61 overlaps. The serial V75 run and overlapping Frame run reproduced the reference output. In the first standalone Frame comparison the grouped engine measured DSP p50/p90 of 4.04/4.36 ms against 4.17/4.48 ms on the same reassigned program. Each standalone comparison used 48 warm runs per engine on the saved stereo input. The grouped program SHA-256 prefix was `fcd4234fcc29`, with the same constants.

A separate diagnostic issued one aligned 8×16, 256-input, 256-output stride-1 3×3 convolution 16 times after staging its activations once. The timed region included the final HMX drain. Four instrumented sessions measured 3,091–3,099 architectural timer ticks, or about 15.0 trillion operations per second when counting a multiply and an accumulate separately. Outputs matched the reference bytes. This is the sustained issue rate for one detector shape with prepared operands. The entire detector issues about 3.88 billion multiply-accumulates and reaches about 1.92 trillion operations per second at 4.04 ms.

In a detector-first session with the W8A16 keypoint graph also loaded, grouped dispatch measured 3.89 ms for the detector and 5.50 ms for keypoints, against 3.99 and 5.42 ms in the paired baseline. The two graphs need 88,344 tile-placement slots together. Raising the pool from 49,152 to 90,112 slots measured 3.82 ms for the detector and 4.59 ms for keypoints, against 3.89 and 5.48 ms with grouped dispatch and the smaller pool. Each mixed comparison used 48 warm runs per model and engine across four input sets. All outputs matched the reference. The larger build used 951,152 bytes of the 1 MiB engine region and had SHA-256 prefix `635d2fb6ddfa`.

The offline `qnn16_scratch.py --overlap-convolutions` option regenerates the grouped program. Only staging offsets change. The engine checks the actual VTCM footprints at session open and can overlap groups with disjoint reads and writes. The grouped engine and larger pool also matched the original detector output on the perturbed stereo input. Frame restored the DSP state and stock eye tracking after all comparisons.

With the retained larger-pool build, standalone detector DSP p50/p90 were 3.87/4.24 ms against 3.95/4.36 ms for the serial engine on the same grouped image. The profile confirmed all 61 overlaps in each of the four retained-build sessions. In a separate standalone keypoint comparison with 72 warm samples per engine and precision, FP16 measured 12.30 ms, W8A8 4.75 ms and W8A16 4.54 ms, against 12.41, 4.70 and 4.54 ms respectively. Every output matched the reference bytes. The offline planner's default regenerated the same serial detector and keypoint images as before.

### Balancing overlap workers and grouping nearby convolutions

The measured HMX issue and HVX staging spans in 61 overlap windows totaled 410,416 and 701,084 core cycles, with 382,640 cycles common to both spans. Staging extended beyond the common span by 318,444 cycles and had the longer span in 56 windows. The spans are the intervals between worker timestamps, including any stalls within the interval.

The HMX-owning thread now stages the final eighth of the next convolution's channel-group items after issuing the current convolution. The other three workers start the remaining items concurrently. Fallback staging still covers geometries outside the channel-group path. The V75 check compared 120 layouts across both strides, absent input blocks and reversed worker order. The first linked trial measured 3.70 ms against 3.94 ms. A one-byte toggle in the same binary measured 3.96 ms instead of 3.99 ms, with summed grouped cycles moving from 1,985,692 to 1,948,042. The workload-estimated split measured 3.93 ms against 3.96 ms for the fixed split in its own trial. The retained fixed-split build shares the channel-group range loop with ordinary staging and measured 3.96 ms against 4.02 ms on the original grouped image. Each Frame comparison used 48 warm runs per engine and matched the detector output bytes.

The `qnn16_scratch.py --schedule-convolutions` option moves nearby independent 3×3 W8A16 operators together before assigning scratch. It checks the VTCM footprints of crossed operations, treats unsupported handlers and scratch-backed tensors as barriers, and recomputes liveness after reordering. The detector image moved 59 operators and ran 99 overlaps on Frame, up from 61. In its first same-engine comparison it measured 3.71 ms against 3.77 ms. The original and reordered images matched in the serial V75 run on both saved and perturbed inputs. The reordered program SHA-256 prefix was `fb1bacc7764a`, with unchanged tensor layout, exchange ABI and constants. Both existing scratch-planner modes regenerated their previous detector images byte-for-byte.

With the retained worker split, the reordered image measured 3.85 ms against 3.95 ms on the adjacent-only image in the same engine. The combined engine and image measured **3.84/3.92 ms p50/p90** against **3.99/4.06 ms** for the preceding engine and image. The profile confirmed 99 overlaps in every candidate session and grouped and standalone convolution cycles fell from 3,397,094 to 3,150,157. Padded input conversion still accounted for about 24% of measured operator cycles. Both comparisons used 48 warm runs per condition and all outputs matched. The DSP state and stock eye tracking were restored after these comparisons. The retained engine SHA-256 prefix was `155f16222e9b` and its loaded size was 951,408 bytes.

The reordered detector also matched the preceding build byte-for-byte on Frame with the shifted stereo input. The V75 simulator executed all 99 overlap windows with forward and reverse worker order and matched the reference output on both input fixtures. The first padded-input operator fills the quantized input cache and copies its own crop. It accounted for about 1.58 million of the 1.66 million padded-input cycles. The other 15 operators copy from the populated cache.

With W8A16 keypoints loaded in the same session, detector median DSP latency fell from 4.04 to 3.90 ms and keypoint latency moved from 4.93 to 4.96 ms. Each engine and model had 48 warm samples across four input sets. In standalone keypoint inference, FP16 moved from 12.79 to 12.80 ms, W8A8 from 5.20 to 5.11 ms, and W8A16 from 4.97 to 4.98 ms. Each standalone precision and engine had 72 warm samples across four input sets. Every output matched the reference bytes, and Frame restored the DSP state and stock eye tracking after each comparison.

### Streaming W8A16 detector input

The freestanding DSP build emitted three `memcpy` calls per input vector for four-byte float bit copies. Explicit compiler bit copies removed the calls. On Frame, the same detector program moved from 3.92/4.38 ms DSP p50/p90 to 3.82/4.24 ms, and the first padded-input operator fell from 1,573,903 to 1,387,406 median cycles.

Cache fills with a 128-byte-aligned source and an even pixel count now stream full vector pairs. The quantizer adds the half-code bias in the integer Q14 grid and checks the adjacent scalar thresholds for lanes near a rounding boundary. The combined build measured **3.77/4.19 ms** against **3.82/4.26 ms** for the bit-copy-only build. The first padded-input operator fell from 1,387,495 to 1,244,372 median cycles, about 18% of the summed operator cycles. Each Frame comparison used 48 warm runs per engine. The saved and shifted detector outputs matched byte-for-byte, and Frame restored its DSP state and stock eye tracking.

The direct comparison of the final build against the preceding engine measured **3.75/4.19 ms** against **3.93/4.20 ms** on the same detector program. The first padded-input operator fell from 1,574,808 to 1,244,531 median cycles. The first HMX dispatch still followed 1,479,460 cycles of input handling and other setup. The V75 simulator checked all 65,536 detector half-code boundaries and adjoining floats, random float bit patterns, and 1,000 padded crop layouts with aligned and unaligned exchange inputs, odd tails and multiple batches. The final source reproduced the profiled engine byte-for-byte with SHA-256 prefix `59a2f582acbf`.

In the keypoint control with all three precisions loaded, FP16 measured 12.86 ms in both engines, W8A8 moved from 5.12 to 5.20 ms, and W8A16 from 4.99 to 4.85 ms. The comparison used 72 warm runs per precision and engine across four inputs and reproduced every output.

With the detector and W8A16 keypoints in the same session, median DSP latency fell from 3.89 to 3.75 ms for the detector and from 4.94 to 4.84 ms for keypoints. This comparison used 48 warm runs per model and engine across four input sets. All outputs matched and Frame restored the DSP state and stock eye tracking.

### Paired input conversion and pointwise convolution overlap

The aligned cache fill now scales the reciprocal into signed Q14, estimates two vectors before correcting uncertain lanes, and writes both vectors as one packed result. The generic crop path is used for odd pixel counts, unaligned inputs and reciprocals whose scaled exponent would overflow. On the preceding detector image, the paired-input prototype measured 3.52/3.90 ms DSP p50/p90 against 3.76/4.11 ms, and the first padded-input operator fell from 1,245,272 to 802,666 median cycles.

The offline `qnn16_scratch.py --lead-pointwise` option lets a fully logical 1×1 convolution lead an independent 3×3 group. HMX issues the 1×1 from its original tiles while the vector workers stage the next convolution. The planner checks the actual VTCM reads and writes, including each staged range. The reordered image ran 105 overlap windows with eight 1×1-led groups. On the same engine it measured 3.75 ms against 3.77 ms for the preceding image. The reordered image SHA-256 prefix was `b4a0aa433cae`. Tensor layout, exchange ABI and constants matched the preceding image.

The final engine and image measured **3.47/3.86 ms p50/p90** against **3.76/4.16 ms** for the preceding engine and image. The first padded-input operator fell from 1,244,913 to 751,319 median cycles. Summed operator cycles before the first HMX dispatch fell from 1,471,890 to 978,546. Each comparison used 48 warm runs per condition, and the saved and shifted outputs matched byte-for-byte. The final engine SHA-256 prefix was `4b95a6235d17`. Frame restored the DSP state and stock eye tracking after the comparisons.

On the same final engine, a paired comparison with the FP16 detector measured 6.28/6.74 ms DSP p50/p90 for FP16 and 3.46/3.91 ms for W8A16. Each precision had 48 warm runs on the saved stereo input and reproduced its own reference output. Frame restored the DSP state and stock eye tracking.

The V75 checks covered all 65,536 detector rounding boundaries, adjoining floats and random float bit patterns. Another 1,000 crop layouts exercised cache fills and fallbacks across alignment, odd tails and multiple batches. The planner checks rejected pointwise self-aliasing and a next-stage range overlapping the pointwise inputs, and preserved the mixed group's boundaries when planning the remaining pointwise batches.

With the detector and W8A16 keypoints loaded together, detector median DSP latency fell from 3.75 to 3.45 ms and keypoint latency from 4.84 to 4.70 ms. This comparison used 48 warm runs per model and engine across four input sets. Every output matched the reference, and the DSP state and stock eye tracking were restored.

In the separate keypoint control, FP16 moved from 12.82 to 12.81 ms, W8A8 from 5.19 to 5.24 ms, and W8A16 from 4.84 to 4.69 ms. Each precision and engine had 72 warm samples across four inputs, and all outputs matched. The final V75 graph runs reproduced both the saved and shifted outputs with forward and reverse worker order.

The instrumented engine timed all 105 overlap windows. HMX issue spans totaled 620,304 core cycles, staging spans 1,246,656 cycles, and the shared portions 607,428 cycles. Staging lasted longer in every window, and the owner spent 463,860 cycles staging after it issued its HMX work. Sixteen windows shared the same source and activation geometry across adjacent convolutions. Those windows accounted for 76,924 staging cycles outside the shared portions. These timestamps capture software issue and staging spans, including stalls inside each interval. The instrumented engine reproduced all outputs and measured 3.45 ms against 3.47 ms in the paired run.

Adjacent 3×3 members with the same input tensor, stride, staging geometry and spatial padding now share the staged activation tiles. Each convolution issues with its own weights and output pointers, and the group drains once. This replaced 16 staging passes across 10 detector groups. Those groups fell from 376,780 to 324,296 summed cycles. On the same image, the engine measured **3.41/3.77 ms** against **3.48/3.90 ms** with 48 warm runs per engine. Every output matched, and Frame restored its DSP state and stock eye tracking. The engine SHA-256 prefix was `0886e861b929`.

With W8A16 keypoints loaded alongside the detector, sharing the tiles moved detector median latency from 3.45 to 3.42 ms and keypoint latency from 4.70 to 4.69 ms. This comparison used 48 warm runs per model and engine across four input sets. The engine also reproduced the shifted detector output on Frame and both detector outputs in the V75 simulator with forward and reverse worker order. Frame restored its DSP state and stock eye tracking after both device comparisons.

### Packing the detector output lanes

An experiment that shared source loads between neighboring 3×3 tiles measured 3.45/3.83 ms DSP p50/p90 against 3.44/3.82 ms. The simulator matched 120 layouts with missing blocks and reversed worker order. A same-binary sweep of owner work shares of 1/16, 1/8, 3/16 and 1/4 measured medians of 3.45, 3.45, 3.47 and 3.55 ms across 32 warm runs per setting. A shape-dependent split measured 3.40/3.79 ms against 3.41/3.77 ms. The retained engine uses the fixed eighth and the existing spatial stager.

For even column origins, the W8A16 output kernel now packs up to 16 channels from two pixels for one IEEE-rounded conversion. The detector has five channels and packs three consecutive pairs into 30 float lanes, with the two-pixel path covering row tails. The two-pixel prototype reduced the detector median from 3.43 to 3.29 ms. On the same image, six-pixel packing reached 3.24 ms against 3.30 ms for the two-pixel build. All device comparisons used 48 warm runs per condition and reproduced the reference output.

In a direct comparison with the preceding retained engine, packed output measured **3.25/3.66 ms DSP p50/p90** against **3.44/3.85 ms**. Summed median output cycles fell from 404,708 to 135,576. The V75 simulator reproduced both detector outputs and passed 2,448 layout checks covering one to 17 channels, row tails, shifted origins and absent blocks. Frame reproduced the shifted input's output byte-for-byte and restored its DSP state and stock eye tracking. The engine SHA-256 prefix is `8e43bccf65f3`.

A comparison on the packed-output engine measured 6.28/6.69 ms for FP16 and 3.27/3.67 ms for W8A16, with 48 warm runs per precision on the same stereo input. Every output matched its precision's reference and Frame restored the DSP state and stock eye tracking.

With the detector and W8A16 keypoints loaded together, packing output moved the medians from 3.41 to 3.23 ms and from 4.69 to 4.67 ms respectively. In the separate keypoint control, FP16 moved from 12.74 to 12.81 ms, W8A8 from 5.23 to 5.17 ms, and W8A16 from 4.69 to 4.68 ms. The mixed and separate comparisons used 48 and 72 warm runs per model and engine respectively. All outputs matched and Frame restored the DSP state and stock eye tracking.

The space-to-depth batching prototype merged 62 worker launches into 12 independent runs. Its summed operator cycles fell from 443,928 to 373,541, and the linked engine measured 3.27/3.70 ms against 3.26/3.67 ms for the packed-output engine. Toggling batching in the same linked binary measured 3.31/3.72 ms with batching and 3.34/3.77 ms with per-op dispatch. V75 checks rejected a cross-operation alias and matched both detector reference outputs with forward and reverse worker order. The retained packed-output engine uses per-op dispatch.

A nearest-neighbor prototype reused one input vector for four output vectors when the source and destination block ranges were disjoint. It passed 1,080 V75 layouts and reproduced both detector reference outputs. Resize cycles fell from 373,634 to 223,152. Its Frame p50/p90 were 3.23/3.69 ms against 3.25/3.64 ms, and the late-text variant measured 3.27/3.68 ms against 3.25/3.58 ms. The retained engine uses the existing resize kernel.

### Combining vector conversion improvements

Linking independent space-to-depth batches and the four-vector nearest-neighbor path together measured **3.24/3.65 ms DSP p50/p90** against **3.26/3.72 ms** for the packed-output engine on the same W8A16 detector image. Summed median space-to-depth cycles fell from 454,090 to 351,506 and resize cycles fell from 381,259 to 232,351. The resize path requires distinct destination blocks and a source address range disjoint from the destination range. The engine SHA-256 prefix was `0a4d93f52452`. Both the saved and shifted stereo outputs matched byte-for-byte on Frame and in the V75 simulator, including reverse worker order.

With W8A16 keypoints loaded alongside the detector, the medians fell from 3.23 to 3.20 ms for the detector and from 4.68 to 4.67 ms for keypoints. Both comparisons used 48 warm runs per model and engine. All outputs matched and Frame restored the DSP state and stock eye tracking.

The batched HMX leaf moved invariant parameters out of the call loop and matched both reference outputs, while Frame p50/p90 moved from 3.25/3.68 to 3.27/3.66 ms. A separate static tap-table prototype matched both outputs and had no clear effect on latency at 3.24/3.65 ms compared with 3.24/3.64 ms. The same-engine placement sweep measured 3.26/3.70 ms with the retained scratch layout, 3.25/3.68 ms with higher-address staging blocks, and 3.25/3.66 ms with tap-major staging offsets. Each condition had 48 warm runs and reproduced the reference output.

## V14.1 W8A8 keypoint output conversion on the V75 simulator

For a centered byte, the magnitude of the product with a 24-bit scale significand fits in 32 bits. The HVX row writer now normalizes that single word and rounds the fraction to nearest even. W8A16 keeps its wider product.

The 739-op `v14_1_polish_hmfold` W8A8 image (SHA-256 prefix `826de96cfa47`) ran against source baseline `3ecf66e`. The program simulator ran four worker parts serially with `--residency` and no pinned copies. These first-run simulator cycles isolate the output change. The standalone simulator omits the resident engine’s input cache and placement plans.

| Input and worker order | Baseline pcycles | Optimized pcycles |
| --- | ---: | ---: |
| Trace, forward | 15,654,696 | 14,620,287 |
| Batch 20, forward | 15,646,014 | 14,611,605 |
| Batch 50, reverse | 15,624,291 | 14,589,882 |

The 44 `OUTPUT_U8` operations fell from 3,172,344 to 2,132,964 pcycles (32.8%). The whole program used 6.6% fewer cycles, including a 6,840-cycle increase in nearest-neighbor resize. The W8A16 batch 20 control moved from 19,154,679 to 19,152,600 pcycles.

All four outputs matched the prior engine byte-for-byte in every run. On batches 20 and 50 the baseline itself differed from the saved QAIRT results for `hm_disp` and `pose8`. Kind 70 fuzzing matched the portable implementation on all 44 operators with vectorized test snapshots and comparisons. The product check also covered every centered byte at 1,024 scales. The separate timing builds used `-DQ16_NO_OP_PROFILE` and had SHA-256 prefixes `3f3e86b4eccc` and `27ffeb203a9b` respectively.

## V14.1 W8A8 keypoint input and output on Frame

The output change alone gave mixed results on Frame. The combined build also uses the cache fill's four-pixel HVX loop for aligned, contiguous runs of complete input rows. Partial rows, halo tiles and batches with intervening rows retain the grid path. Aligning that path to 32 bytes preserved the baseline HMX leaf addresses in the timing build.

The rebuilt baseline matched the Frame's W8A8 test engine byte-for-byte (MD5 `87bf954cb6eb5144e51789b7ca0f1f28`). The combined timing engine used `-DQ16_NO_OP_PROFILE` and had SHA-256 prefix `41e1e24c0e74`. Both used identical program images and inputs. The final comparison alternated engine order in short standalone sessions and excluded the first two calls of each session. The V14.1 W8A8 runs used batches 20 and 50. Control runs used one input per model.

| Program | Warm calls per engine | Baseline DSP p50 / p90 (ms) | Combined DSP p50 / p90 (ms) |
| --- | ---: | ---: | ---: |
| V14.1 W8A8 keypoints | 120 | 4.312 / 4.864 | 4.136 / 4.609 |
| V14.1 W8A16 keypoints | 60 | 4.818 / 5.247 | 4.810 / 5.184 |
| C60 wide W8A16 keypoints | 60 | 7.303 / 7.562 | 7.038 / 7.399 |
| V6 W8A16 detector | 60 | 3.407 / 3.879 | 3.397 / 3.757 |

The W8A8 median fell by 4.1%. A separate 120-call comparison measured 4.335 and 4.135 ms. Median first-call DSP time in the final comparison moved from 4.465 to 4.243 ms. The W8A16 controls check for regressions. Their arithmetic was unchanged and session timing varied. Live clocks were not sampled.

Each session's final outputs matched the baseline byte-for-byte. Both V14.1 precisions also matched their simulator outputs. The detector and C60 comparisons used baseline Frame outputs. Before and after each session, control was `(1,0,1)`, the callback was clear, the three checked regions were zero and the eye client list was empty. The installed driver and its engine were left unchanged.

A separate simulator harness enabled the slot 0 crop cache to isolate the input change against the output-only engine. On batch 20, summed `INPUT_U8` cycles fell from 759,591 to 589,554 and total cycles fell from 12,725,877 to 12,556,122. Batch 50 in reverse worker order went from 749,727 to 579,780 input cycles and from 12,703,164 to 12,533,499 total cycles. Both batches matched all four earlier outputs. Fuzz checks of the combined build found zero differing VTCM or exchange bytes on all 40 input and 44 output operations.
