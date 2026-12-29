#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Turn a tag, an ARM64 hexecutord and the pinned DSP images into release files. Any missing, stale or
# fake input stops it before OUT_DIR is written.
set -euo pipefail
die() { echo "release blocked: $*" >&2; exit 1; }
script_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$script_dir/../.." && pwd)
lock=$script_dir/guest-dsp.lock
lock_value() { sed -n "s/^$1=//p" "$lock"; }

# Prints the draft release that holds the DSP images, after checking the tag and the lock.
check() {
    [[ $1 =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] || die "tag $1 is not vX.Y.Z or vX.Y.Z-suffix"
    local header=hexecutor/include/hexecutor/version.h version
    version=$(sed -n 's/^#define HX_VERSION_STRING "\(.*\)"$/\1/p' "$root/$header")
    [[ ${1%%-*} == "v$version" ]] || die "tag $1 is not version $version, which the daemon reports; edit $header"
    [[ -f $lock ]] || die "no guest-dsp.lock; run hexecutor/packaging/pack_guest_dsp.sh first"
    [[ $(lock_value release) =~ ^guest-dsp-[0-9a-f]{12}$ && $(lock_value sha256) =~ ^[0-9a-f]{64}$ ]] ||
        die "guest-dsp.lock is malformed"
    [[ $(lock_value native_tree) == "$(git -C "$root" rev-parse --verify HEAD:hexecutor/native)" &&
        $(lock_value hmx_power) == "$(git -C "$root" rev-parse --verify HEAD:hexecutor/benchmarks/hmx_power.h)" &&
        $(lock_value build_script) == "$(git -C "$root" rev-parse --verify HEAD:hexecutor/build-scripts/build_guest.sh)" ]] ||
        die "the DSP sources changed after the images in guest-dsp.lock were built; rebuild and repack them"
}
if [[ ${1:-} == --check && $# == 2 ]]; then
    check "$2"
    lock_value release
    exit
fi
if (( $# != 4 )); then
    echo "usage: $0 TAG HEXECUTORD DSP_INPUTS.tar.gz OUT_DIR" >&2
    echo "       $0 --check TAG" >&2
    exit 2
fi
tag=$1 daemon=$2 inputs=$3 out=$4
check "$tag"
[[ -f $daemon && -f $inputs ]] || die "missing hexecutord or DSP inputs"
[[ $(sha256sum "$inputs" | cut -d' ' -f1) == "$(lock_value sha256)" ]] || die "the DSP inputs do not match guest-dsp.lock"
# Magic, class, byte order and machine of an ELF file: AArch64 is 0xb7, Hexagon is 0xa4.
elf() { echo "$(od -An -tx1 -N6 "$1" | tr -d ' \n')$(od -An -tx1 -j18 -N2 "$1" | tr -d ' \n')"; }
[[ $(elf "$daemon") == 7f454c460201b700 ]] || die "$daemon is not an AArch64 program"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/dsp" "$stage/out"
tar -C "$stage/dsp" -xzf "$inputs" --no-same-owner
[[ -f $stage/dsp/GUEST_LINK_AUDIT ]] ||
    die "the DSP inputs have no GUEST_LINK_AUDIT, so an older pack_guest_dsp.sh made them; rebuild and repack the images"
[[ -s $stage/dsp/LOADER_LICENSE ]] || die "the DSP inputs have no LOADER_LICENSE"
for name in qd_loader engine_guest bootstrap_guest; do
    [[ -f $stage/dsp/$name.elf && $(elf "$stage/dsp/$name.elf") == 7f454c460101a400 ]] || die "$name.elf is not a Hexagon program"
done
bundle=hexecutord-guest-$tag-linux-aarch64.tar.gz
HEXECUTOR_VERSION=$tag "$script_dir/build_guest_bundle.sh" "$stage/out/$bundle" "$daemon" \
    "$stage/dsp/qd_loader.elf" "$stage/dsp/engine_guest.elf" "$stage/dsp/bootstrap_guest.elf" \
    "$stage/dsp/LOADER_LICENSE" "$stage/dsp/GUEST_LINK_AUDIT"
# The fixed name is what get.sh --guest downloads from releases/latest.
alias=hexecutord-guest-linux-aarch64.tar.gz
cp "$stage/out/$bundle" "$stage/out/$alias"
(cd "$stage/out" && sha256sum "$alias" > "$alias.sha256")
install -m 0755 "$root/install.sh" "$stage/out/install.sh"
mkdir -p "$out"
[[ -z $(ls -A "$out") ]] || die "$out is not empty"
cp "$stage"/out/* "$out/"
echo "Release files for $tag are in $out"
