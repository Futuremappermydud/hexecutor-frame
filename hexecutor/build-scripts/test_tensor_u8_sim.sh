#!/bin/sh
# SPDX-License-Identifier: LGPL-3.0-or-later
# Integer HXFG graphs (HX_CONV_U8) on the simulator, HMX against the portable reference.
#   test_tensor_u8_sim.sh                                     random graphs, 96 cases (CASES=N) in 8 parallel shards
#   test_tensor_u8_sim.sh IMAGE CONSTANTS INPUTS OUTPUTS      one graph; paths under the repository
set -eu
cd "$(dirname "$0")/../.."
: "${HEXECUTOR_SDK_ROOT:?set HEXECUTOR_SDK_ROOT}"
: "${HEXECUTOR_TOOLCHAIN_IMAGE:?set HEXECUTOR_TOOLCHAIN_IMAGE}"
mkdir -p hexecutor/native/build/tensor-u8
docker run --rm --pull never --platform linux/amd64 -e CASES="${CASES:-96}" \
  -v "$HEXECUTOR_SDK_ROOT:/sdk:ro" -v "$PWD:/workspace" -w /workspace \
  "$HEXECUTOR_TOOLCHAIN_IMAGE" sh -eu -c '
tools=/sdk/tools/HEXAGON_Tools/19.0.07/Tools
out=hexecutor/native/build/tensor-u8
n=hexecutor/native
$tools/bin/hexagon-clang -mv75 -mhmx -mhvx -mhvx-length=128b -O2 -ffp-contract=off -fno-strict-aliasing \
  hexecutor/tests/test_tensor_u8_sim.c $n/tensor/graph.c $n/tensor/u8.c $n/tensor/hmx_gemm.S $n/qnn_a8/a8_hmx.S \
  -o $out/test_u8.elf
if [ $# -eq 4 ]; then
  exec $tools/bin/hexagon-sim -mv75 --quiet $out/test_u8.elf -- "$@"
fi
rm -f $out/shard-*.log
for i in 0 1 2 3 4 5 6 7; do
  $tools/bin/hexagon-sim -mv75 --quiet $out/test_u8.elf -- $i 8 $CASES > $out/shard-$i.log 2>&1 &
done
wait
cat $out/shard-*.log
[ "$(cat $out/shard-*.log | grep -c "^PASS integer graphs")" = 8 ]
' sh "$@"
