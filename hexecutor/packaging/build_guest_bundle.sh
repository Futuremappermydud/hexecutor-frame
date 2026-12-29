#!/usr/bin/env bash
# Build a guest-mode release bundle from explicitly validated Frame artifacts. It holds no kernel
# module, so one bundle serves every Frame kernel. install.sh and get.sh --guest install it.
# HEXECUTOR_VERSION is recorded in the bundle; prepare_guest_release.sh sets it to the release tag.
set -euo pipefail
if (( $# != 7 )); then
    echo "usage: $0 OUT.tar.gz HEXECUTORD LOADER ENGINE_GUEST BOOTSTRAP_GUEST LOADER_LICENSE HEXAGON_RUNTIME_LICENSE" >&2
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
install -m 0644 "$6" "$stage/HEXAGON_RUNTIME_LICENSE"
install -m 0644 "$root/hexecutor/COPYING" "$root/hexecutor/COPYING.LESSER" "$stage/"
install -m 0644 "$script_dir/hexecutord-guest.service" "$stage/hexecutord-guest.service"
install -m 0755 "$root/install.sh" "$stage/install.sh"
printf '%s\n' "${HEXECUTOR_VERSION:-dev}" > "$stage/VERSION"
printf '%s\n' "$firmware" > "$stage/FIRMWARE_SHA256"
cat > "$stage/NOTICE" <<EOT
Hexecutor ${HEXECUTOR_VERSION:-dev}
Hexecutor host and DSP sources: LGPL-3.0-or-later, see COPYING.LESSER, COPYING and the source headers.
Source: https://github.com/Futuremappermydud/hexecutor-frame at the tag above.
The verified loader's separate distribution terms are in LOADER_LICENSE.
The DSP images link Hexagon runtime libraries; their terms are in HEXAGON_RUNTIME_LICENSE.
EOT
(cd "$stage" && sha256sum bin/* dsp/* COPYING COPYING.LESSER LOADER_LICENSE HEXAGON_RUNTIME_LICENSE NOTICE \
    VERSION FIRMWARE_SHA256 install.sh hexecutord-guest.service > SHA256SUMS)
mkdir -p "$(dirname "$out")"
COPYFILE_DISABLE=1 tar -C "$stage" -czf "$out" .
(cd "$(dirname "$out")" && sha256sum "$(basename "$out")" > "$(basename "$out").sha256")
echo "Bundle: $out (guest mode, any kernel)"
