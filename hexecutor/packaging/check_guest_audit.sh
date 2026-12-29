#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Refuses guest DSP images that the link audit does not cover. build_guest.sh writes GUEST_LINK_AUDIT only
# after checking that the images link no toolchain library. The digests here tie it to these exact files.
set -euo pipefail
if (( $# != 3 )); then
    echo "usage: $0 GUEST_LINK_AUDIT ENGINE_GUEST BOOTSTRAP_GUEST" >&2
    exit 2
fi
audit=$1 engine=$2 bootstrap=$3
die() { echo "guest link audit: $*" >&2; exit 1; }
for file in "$@"; do
    [[ -s $file ]] || die "missing or empty file: $file"
done
{ IFS= read -r header && IFS= read -r engine_line && IFS= read -r bootstrap_line; } < "$audit" ||
    die "$audit is malformed"
[[ $header == "guest-link-audit 1" ]] || die "$audit does not start with \"guest-link-audit 1\""
check() { # NAME LINE FILE
    [[ $2 =~ ^$1\ sha256=[0-9a-f]{64}$ && $(grep -c "^$1 sha256=" "$audit") == 1 ]] ||
        die "$audit is malformed: it needs one digest line for $1"
    [[ ${2##*=} == "$(sha256sum < "$3" | cut -d' ' -f1)" ]] ||
        die "$1 is not the file that was audited; rebuild both images with build_guest.sh"
}
check engine_guest.elf "$engine_line" "$engine"
check bootstrap_guest.elf "$bootstrap_line" "$bootstrap"
