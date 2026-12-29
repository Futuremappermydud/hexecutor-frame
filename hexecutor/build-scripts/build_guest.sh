#!/bin/sh
# SPDX-License-Identifier: LGPL-3.0-or-later
# Build the no-cdsp_mem guest-mode HXFG tensor engine and 3-worker bootstrap.
set -eu
cd "$(dirname "$0")/../.."
: "${HEXECUTOR_SDK_ROOT:?set HEXECUTOR_SDK_ROOT to the Hexagon SDK root}"
: "${HEXECUTOR_TOOLCHAIN_IMAGE:?set HEXECUTOR_TOOLCHAIN_IMAGE to an installed toolchain image}"
mkdir -p hexecutor/native/build/guest
docker run --rm --pull never --platform linux/amd64 \
  -v "$HEXECUTOR_SDK_ROOT:/sdk:ro" -v "$PWD:/workspace" \
  -w /workspace/hexecutor/native "$HEXECUTOR_TOOLCHAIN_IMAGE" sh -eu -c '
cc=/sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin/hexagon-clang
flags="-mv75 -mhmx -mhvx -mhvx-length=128b -O2 -G0 -ffreestanding -fno-builtin -ffp-contract=off -fno-strict-aliasing -Wall -Wextra -DHX_GUEST_MODE=1 -DHX_LINEAR_Q_DMA=0"
$cc $flags -ffunction-sections -fdata-sections -nostdlib -Wl,--gc-sections,-T,qd_guest_dsp.ld \
  tensor/engine.c tensor/graph.c tensor/session.c tensor/hmx.c tensor/fp16.c tensor/u8.c tensor/fp16_depthwise.S tensor/hmx_gemm.S qnn_a8/a8_hmx.S \
  -Wl,--start-group -lhexagon -lgcc -lc -lm -Wl,--end-group -o build/guest/engine_guest.elf
$cc $flags -fno-vectorize -fno-slp-vectorize -nostdlib -Wl,-T,qd_payload.ld \
  qd_guest_boot.c qd_graph_stack.S tensor/session.c \
  -Wl,--start-group -lhexagon -lgcc -lc -lm -Wl,--end-group -o build/guest/bootstrap_guest.elf
'
