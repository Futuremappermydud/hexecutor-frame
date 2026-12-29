#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Maintainer step before a release: pack the prebuilt guest DSP images and pin them in guest-dsp.lock.
# GitHub cannot build them (the Hexagon SDK is not redistributable), so the release workflow downloads
# this archive from a draft release. The lock ties it to the DSP sources it was built from, and
# GUEST_LINK_AUDIT, which build_guest.sh writes, ties the images to the check that they link no toolchain library.
set -euo pipefail
if (( $# != 6 )); then
    echo "usage: $0 OUT_DIR LOADER ENGINE_GUEST BOOTSTRAP_GUEST LOADER_LICENSE GUEST_LINK_AUDIT" >&2
    exit 2
fi
out=$1
shift
for file in "$@"; do
    [[ -s "$file" ]] || { echo "missing artifact: $file" >&2; exit 1; }
done
script_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$script_dir/../.." && pwd)
sources=(hexecutor/native hexecutor/build-scripts/build_guest.sh hexecutor/benchmarks/hmx_power.h)
[[ -z $(git -C "$root" status --porcelain -- "${sources[@]}") ]] || {
    echo "commit the DSP sources first, then rebuild the images with build_guest.sh:" >&2
    git -C "$root" status --short -- "${sources[@]}" >&2
    exit 1
}
native_tree=$(git -C "$root" rev-parse --verify HEAD:hexecutor/native)
build_script=$(git -C "$root" rev-parse --verify HEAD:hexecutor/build-scripts/build_guest.sh)
hmx_power=$(git -C "$root" rev-parse --verify HEAD:hexecutor/benchmarks/hmx_power.h)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
install -m 0644 "$1" "$stage/qd_loader.elf"
install -m 0644 "$2" "$stage/engine_guest.elf"
install -m 0644 "$3" "$stage/bootstrap_guest.elf"
install -m 0644 "$4" "$stage/LOADER_LICENSE"
install -m 0644 "$5" "$stage/GUEST_LINK_AUDIT"
bash "$script_dir/check_guest_audit.sh" "$stage/GUEST_LINK_AUDIT" "$stage/engine_guest.elf" "$stage/bootstrap_guest.elf"
mkdir -p "$out"
COPYFILE_DISABLE=1 tar -C "$stage" -czf "$stage/inputs.tar.gz" \
    qd_loader.elf engine_guest.elf bootstrap_guest.elf LOADER_LICENSE GUEST_LINK_AUDIT
sha=$(sha256sum "$stage/inputs.tar.gz" | cut -d' ' -f1)
release=guest-dsp-${sha:0:12}
archive=$out/$release.tar.gz
mv "$stage/inputs.tar.gz" "$archive"
cat > "$script_dir/guest-dsp.lock" <<EOT
# Written by pack_guest_dsp.sh. The release workflow takes these DSP images from a draft release.
release=$release
sha256=$sha
native_tree=$native_tree
build_script=$build_script
hmx_power=$hmx_power
EOT
cat <<EOT
Packed $archive and wrote hexecutor/packaging/guest-dsp.lock.

Next:
  1. Upload the archive as a draft (do not publish it):
       gh release create $release --draft --title "$release" --notes "Release inputs; keep as a draft." "$archive"
  2. Commit guest-dsp.lock, then push the version tag.
EOT
