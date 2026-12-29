#!/bin/sh
# SPDX-License-Identifier: LGPL-3.0-or-later
# Build the no-cdsp_mem guest-mode HXFG tensor engine and 3-worker bootstrap.
set -eu
cd "$(dirname "$0")/../.."
: "${HEXECUTOR_SDK_ROOT:?set HEXECUTOR_SDK_ROOT to the Hexagon SDK root}"
: "${HEXECUTOR_TOOLCHAIN_IMAGE:?set HEXECUTOR_TOOLCHAIN_IMAGE to an installed toolchain image}"
rm -rf hexecutor/native/build/guest
mkdir -p hexecutor/native/build/guest/obj
# The images link no toolchain library: native/runtime supplies the C library and compiler helpers.
docker run --rm --pull never --platform linux/amd64 \
  -v "$HEXECUTOR_SDK_ROOT:/sdk:ro" -v "$PWD:/workspace" \
  -w /workspace/hexecutor/native "$HEXECUTOR_TOOLCHAIN_IMAGE" sh -eu -c '
bin=/sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
cc=$bin/hexagon-clang
out=build/guest
flags="-mv75 -mhmx -mhvx -mhvx-length=128b -O2 -G0 -ffreestanding -fno-builtin -ffp-contract=off -fno-strict-aliasing -Wall -Wextra -nostdlibinc -Iruntime/include -DHX_GUEST_MODE=1 -DHX_LINEAR_Q_DMA=0"
compile() { # PREFIX "FLAGS" SOURCE...
  prefix=$1 extra=$2
  shift 2
  for file; do $cc $flags $extra -MD -c "$file" -o "$out/obj/${prefix}_$(basename "${file%.*}").o"; done
}
compile engine "-ffunction-sections -fdata-sections" \
  tensor/engine.c tensor/graph.c tensor/session.c tensor/hmx.c tensor/fp16.c tensor/u8.c tensor/fp16_depthwise.S tensor/hmx_gemm.S qnn_a8/a8_hmx.S
runtime/build.sh $cc "$PWD/$out/obj"
compile boot "-fno-vectorize -fno-slp-vectorize" qd_guest_boot.c qd_graph_stack.S tensor/session.c
$cc -mv75 -G0 -nostdlib -Wl,--gc-sections,-T,qd_guest_dsp.ld,-Map=$out/engine_guest.map \
  $out/obj/engine_*.o $out/obj/runtime_*.o -o $out/engine_guest.elf
$cc -mv75 -G0 -nostdlib -Wl,-T,qd_payload.ld,-Map=$out/bootstrap_guest.map $out/obj/boot_*.o -o $out/bootstrap_guest.elf
for image in engine_guest bootstrap_guest; do
  $bin/hexagon-llvm-objdump -d --no-show-raw-insn $out/$image.elf > $out/$image.dis
  $bin/hexagon-nm $out/$image.elf > $out/$image.nm
done
'
python3 hexecutor/native/runtime/check_images.py hexecutor/native/build/guest
