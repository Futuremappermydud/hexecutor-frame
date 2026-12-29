#!/bin/sh
# SPDX-License-Identifier: LGPL-3.0-or-later
# Compile the guest runtime; runs inside the toolchain container.
#   build.sh HEXAGON_CLANG OBJECT_DIR [EXTRA_C_FLAG...]
set -eu
cc=$1 out=$2
shift 2
cd "$(dirname "$0")"
# -nostdlibinc hides the toolchain's C library headers and keeps the compiler's own. Without -fno-builtin the
# compiler could turn memcmp's loop, for example, into a call to memcmp.
for file in *.c musl/*.c; do
    warn=
    case $file in musl/*) warn=-Wno-unused-but-set-variable ;; esac
    $cc -mv75 -mhvx -mhvx-length=128b -O2 -G0 -ffreestanding -fno-builtin -ffp-contract=off -fno-strict-aliasing \
        -Wall -Wextra $warn -nostdlibinc -Iinclude -ffunction-sections -fdata-sections "$@" \
        -MD -c "$file" -o "$out/runtime_$(basename "$file" .c).o"
done
for file in llvm/*.S; do
    $cc -mv75 -G0 -nostdlibinc -MD -c "$file" -o "$out/runtime_$(basename "$file" .S).o"
done
