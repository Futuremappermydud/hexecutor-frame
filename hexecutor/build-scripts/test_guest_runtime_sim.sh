#!/bin/sh
# SPDX-License-Identifier: LGPL-3.0-or-later
# The guest runtime (native/runtime) on the simulator: test_guest_math, then the graph tests with the runtime
# in place of the toolchain's math and with the kernels compiled by the guest build's flags.
#   test_guest_runtime_sim.sh            CASES=N sets the number of integer graphs (16)
#   test_guest_runtime_sim.sh --compare  also run the graph tests on the toolchain's math and diff the output
#   test_guest_runtime_sim.sh --timing   also count cycles with the simulator's timing model
set -eu
cd "$(dirname "$0")/../.."
: "${HEXECUTOR_SDK_ROOT:?set HEXECUTOR_SDK_ROOT}"
: "${HEXECUTOR_TOOLCHAIN_IMAGE:?set HEXECUTOR_TOOLCHAIN_IMAGE}"
compare=0 timing=0
for option; do
  case $option in
    --compare) compare=1 ;;
    --timing) timing=1 ;;
    *) echo "unknown option $option" >&2; exit 2 ;;
  esac
done
out=hexecutor/native/build/guest-runtime
rm -rf "$out"
mkdir -p "$out"
python3 hexecutor/examples/llm/lfm/gen_hxfg_decode_golden.py "$out/hxfg_decode"
flags=$(sed -n 's/^flags="\(.*\)"$/\1/p' hexecutor/build-scripts/build_guest.sh)
: "${flags:?build_guest.sh has no flags line}"
docker run --rm --pull never --platform linux/amd64 -e FLAGS="$flags" -e CASES="${CASES:-16}" \
  -e COMPARE=$compare -e TIMING=$timing \
  -v "$HEXECUTOR_SDK_ROOT:/sdk:ro" -v "$PWD:/workspace" -w /workspace/hexecutor/native \
  "$HEXECUTOR_TOOLCHAIN_IMAGE" sh -eu -c '
bin=/sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
cc=$bin/hexagon-clang
sim="$bin/hexagon-sim -mv75 --quiet"
out=build/guest-runtime
tests=../tests
target="-mv75 -mhmx -mhvx -mhvx-length=128b -O2 -G0 -ffp-contract=off"

mkdir $out/renamed $out/runtime $out/kernel $out/test
runtime/build.sh $cc $PWD/$out/runtime
runtime/build.sh $cc $PWD/$out/renamed -include /workspace/hexecutor/tests/guest_math_rename.h
$bin/hexagon-nm $out/runtime/*.o > $out/runtime.nm
$bin/hexagon-nm $out/renamed/*.o > $out/renamed.nm

for file in tensor/graph.c tensor/hmx.c tensor/fp16.c tensor/u8.c \
  tensor/fp16_depthwise.S tensor/hmx_gemm.S qnn_a8/a8_hmx.S; do
  $cc $FLAGS -c $file -o $out/kernel/$(basename ${file%.*}).o
done
$bin/hexagon-nm $out/kernel/*.o > $out/kernel.nm
$cc $target -fno-builtin -Wall -Wextra -c $tests/test_guest_math.c -o $out/test/math.o
$cc $target -c $tests/test_tensor_fp16_sim.c -o $out/test/fp16.o
$cc $target -c $tests/test_tensor_u8_sim.c -o $out/test/u8.o
$cc $target -Itensor -I$out/hxfg_decode -c ../examples/llm/lfm/test_hxfg_decode_sim.c -o $out/test/decode.o
# This test includes hmx.c, so the kernels in it see the toolchain headers that its printf needs.
$cc $target -ffreestanding -fno-builtin -fno-strict-aliasing -DHX_GUEST_MODE=1 \
  -c $tests/test_tensor_hmx_kernels_sim.c -o $out/test/hmx_kernels.o

link() { # NAME RUNTIME_DIR|"" OBJECT... LIBRARY...
  name=$1 runtime=${2:+$out/$2/*.o}
  shift 2
  $bin/hexagon-nm $(for file; do case $file in *.o) echo $file ;; esac; done) > $out/$name.nm
  $cc -mv75 -G0 -Wl,-Map=$out/$name.map -o $out/$name.elf $runtime "$@"
}
graphs() { # SUFFIX RUNTIME_DIR|""
  k=$out/kernel
  link fp16$1 "$2" $out/test/fp16.o $k/graph.o $k/hmx.o $k/fp16.o $k/fp16_depthwise.o $k/hmx_gemm.o
  link hmx_kernels$1 "$2" $out/test/hmx_kernels.o $k/hmx_gemm.o
  link u8$1 "$2" $out/test/u8.o $k/graph.o $k/u8.o $k/hmx_gemm.o $k/a8_hmx.o
  link decode$1 "$2" $out/test/decode.o $k/graph.o
  for test in fp16 hmx_kernels decode; do
    $sim $out/$test$1.elf > $out/$test$1.log 2>&1 &
  done
  for shard in 0 1 2 3 4 5 6 7; do
    $sim $out/u8$1.elf -- $shard 8 $CASES > $out/u8$1-$shard.log 2>&1 &
  done
  wait
  cat $out/u8$1-?.log > $out/u8$1.log
}
link math renamed $out/test/math.o -lhexagon
$sim $out/math.elf > $out/math.log 2>&1 || true
cat $out/math.log
if [ $TIMING = 1 ]; then
  echo "Timing model:"
  $sim --timing $out/math.elf -- --cycles 2>&1 | tee $out/timing.log
fi
graphs "" runtime
[ $COMPARE = 0 ] || graphs -toolchain ""
'
python3 - "$out" "$compare" <<'EOF'
import pathlib
import re
import sys

out, compare = pathlib.Path(sys.argv[1]), sys.argv[2] == "1"
failed = False


def fail(message):
    global failed
    failed = True
    print("FAIL", message)


def names(file, kinds):
    rows = [line.split() for line in (out / file).read_text().splitlines()]
    return {row[-1] for row in rows if len(row) > 1 and row[-2] in kinds}


def check_link(name, runtime_file):
    """Every runtime function that the test's objects call is linked from the runtime."""
    runtime = names(runtime_file, "TDRW")
    where, section = {}, ""
    for line in (out / f"{name}.map").read_text().splitlines():
        cell = line.split("\t")
        if len(cell) > 3 and cell[0] and cell[1].startswith("0x"):
            section = cell[3]
        elif len(cell) > 3 and not cell[0] and cell[1].startswith("0x"):
            where.setdefault(cell[3], set()).add(section)
    called = names(f"{name}.nm", "U")
    used = sorted(called & runtime)
    for symbol in used:
        sources = where.get(symbol, set())
        if len(sources) != 1 or "/runtime_" not in min(sources):
            fail(f"{name}: {symbol} is linked from {sorted(sources)}")
    print(f"  {name}: from the runtime: {' '.join(used)}")
    return used


print("Links:")
used = check_link("math", "renamed.nm")
for symbol in ("divsi3", "udivsi3", "umodsi3", "udivdi3", "divdf3", "memcpy_likely_aligned_min32bytes_mult8bytes"):
    if f"__hexagon_{symbol}" not in used:
        fail(f"math does not call the runtime's __hexagon_{symbol}")
for name in ("fp16", "hmx_kernels", "u8", "decode"):
    check_link(name, "runtime.nm")
# tensor/engine.c supplies these two in the guest image; the tests take the toolchain's.
other = names("kernel.nm", "U") - names("kernel.nm", "TDRW") - names("runtime.nm", "TDRW") - {"memcpy", "memset"}
if other:
    fail(f"the kernels need {sorted(other)}")

passes = {"math": "PASS guest math", "fp16": "PASS blocked FP16", "hmx_kernels": "PASS fp16 conversion",
          "u8": "PASS integer graphs", "decode": "PASS HXFG writer decode"}
for name, text in passes.items():
    for suffix in ("", "-toolchain") if compare and name != "math" else ("",):
        log = (out / f"{name}{suffix}.log").read_text()
        if len(re.findall(f"^{text}", log, re.M)) != (8 if name == "u8" else 1) or re.search("^FAIL", log, re.M):
            print(log)
            fail(f"{name}{suffix}")
        elif name != "math":
            print(f"PASS {name}{suffix}")
    if compare and name != "math":
        plain, other = (re.sub(r"\d+ (p?cycles)", r"\1", (out / f"{name}{s}.log").read_text()).splitlines()
                        for s in ("", "-toolchain"))
        different = [(a, b) for a, b in zip(plain, other) if a != b]
        print(f"  {name}: {len(different)} lines differ with the toolchain's math")
        for a, b in different:
            print(f"    runtime   {a.strip()}\n    toolchain {b.strip()}")
sys.exit(failed)
EOF
echo "PASS guest runtime on the simulator"
