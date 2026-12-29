#!/usr/bin/env bash
# Build a guest-mode release bundle from explicitly validated Frame artifacts. It holds no kernel
# module, so one bundle serves every Frame kernel. install.sh and get.sh --guest install it.
# HEXECUTOR_VERSION is recorded in the bundle; prepare_guest_release.sh sets it to the release tag.
set -euo pipefail
if (( $# != 7 )); then
    echo "usage: $0 OUT.tar.gz HEXECUTORD LOADER ENGINE_GUEST BOOTSTRAP_GUEST LOADER_LICENSE GUEST_LINK_AUDIT" >&2
    exit 2
fi
case $1 in /*) out=$1 ;; *) out=$PWD/$1 ;; esac
shift
for file in "$@"; do
    [[ -s "$file" ]] || { echo "missing artifact: $file" >&2; exit 1; }
done
# The exclusive-mode engine has the same command line but takes the whole DSP.
for feature in HXGUEST1 HXCNVU81; do
    grep -aq "$feature" "$3" || { echo "$3 is not a current guest engine (no $feature)" >&2; exit 1; }
done
script_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$script_dir/../.." && pwd)
# The licence texts of the runtime code in the images.
runtime=$root/hexecutor/native/runtime
runtime_licenses=(NOTICE musl/COPYRIGHT llvm/LICENSE.TXT)
for file in "${runtime_licenses[@]}"; do
    [[ -s $runtime/$file ]] || { echo "missing runtime licence text: hexecutor/native/runtime/$file" >&2; exit 1; }
done
# The one DSP firmware the broker accepts, read from its own default.
firmware=$(sed -n '/firmware_sha256 =/,/;/p' "$root/hexecutor/include/hexecutor/executor.hpp" | grep -Eo '[0-9a-f]{64}') || firmware=
[[ $firmware =~ ^[0-9a-f]{64}$ ]] || { echo "no firmware hash in executor.hpp" >&2; exit 1; }
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/bin" "$stage/dsp"
install -m 0755 "$1" "$stage/bin/hexecutord"
install -m 0644 "$2" "$stage/dsp/qd_loader.elf"
install -m 0644 "$3" "$stage/dsp/engine_guest.elf"
install -m 0644 "$4" "$stage/dsp/bootstrap_guest.elf"
install -m 0644 "$5" "$stage/LOADER_LICENSE"
bash "$script_dir/check_guest_audit.sh" "$6" "$stage/dsp/engine_guest.elf" "$stage/dsp/bootstrap_guest.elf"
for file in "${runtime_licenses[@]}"; do
    printf '===== hexecutor/native/runtime/%s =====\n\n' "$file"
    cat "$runtime/$file"
    printf '\n'
done > "$stage/RUNTIME_LICENSES"
install -m 0644 "$root/hexecutor/COPYING" "$root/hexecutor/COPYING.LESSER" "$stage/"
install -m 0644 "$script_dir/hexecutord-guest.service" "$stage/hexecutord-guest.service"
install -m 0755 "$root/install.sh" "$stage/install.sh"
printf '%s\n' "${HEXECUTOR_VERSION:-dev}" > "$stage/VERSION"
printf '%s\n' "$firmware" > "$stage/FIRMWARE_SHA256"
cat > "$stage/NOTICE" <<EOT
Hexecutor ${HEXECUTOR_VERSION:-dev}
Hexecutor host and DSP sources: LGPL-3.0-or-later, see COPYING.LESSER, COPYING and the source headers.
Source: https://github.com/Futuremappermydud/hexecutor-frame at the tag above.
dsp/engine_guest.elf and dsp/bootstrap_guest.elf are built from those DSP sources and link no toolchain
library. Their runtime code includes files from musl (MIT and other permissive notices) and LLVM compiler-rt
(Apache-2.0 WITH LLVM-exception). The origins, notices and licence texts are in RUNTIME_LICENSES.
dsp/qd_loader.elf is a separate program. Its distribution terms are in LOADER_LICENSE.
EOT
(cd "$stage" && sha256sum bin/* dsp/* COPYING COPYING.LESSER LOADER_LICENSE RUNTIME_LICENSES NOTICE \
    VERSION FIRMWARE_SHA256 install.sh hexecutord-guest.service > SHA256SUMS)
mkdir -p "$(dirname "$out")"
COPYFILE_DISABLE=1 tar -C "$stage" -czf "$out" .
(cd "$(dirname "$out")" && sha256sum "$(basename "$out")" > "$(basename "$out").sha256")
echo "Bundle: $out (guest mode, any kernel)"
