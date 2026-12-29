#!/usr/bin/env bash
# Builds a guest bundle from placeholder artifacts and installs it with get.sh --guest. Installs into
# /opt and /etc with systemctl, sudo, curl and uname stubbed, so run it only in a disposable container:
#   docker run --rm -v "$PWD:/repo:ro" IMAGE bash /repo/hexecutor/packaging/test_guest_install.sh
set -euo pipefail
[[ -f /.dockerenv ]] || { echo "run this in a disposable container" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d)
mkdir "$t/stub" "$t/release"
printf '#!/bin/sh\necho "$@" >> %s/systemctl.log\n' "$t" > "$t/stub/systemctl"
printf '#!/bin/sh\nexec "$@"\n' > "$t/stub/sudo"
printf '#!/bin/sh\n[ "$1" = -m ] && echo aarch64 && exit\n[ "$1" = -r ] && echo any-kernel && exit\necho Linux\n' > "$t/stub/uname"
# curl -fL --retry 3 URL -o FILE
printf '#!/bin/sh\ncp "${4#file://}" "$6"\n' > "$t/stub/curl"
for tool in modprobe insmod depmod udevadm; do
    printf '#!/bin/sh\necho %s >> %s/kernel.log\n' "$tool" "$t" > "$t/stub/$tool"
done
chmod +x "$t"/stub/*
for name in hexecutord loader bootstrap license; do echo "$name" > "$t/$name"; done
echo "exclusive HXTENG01" > "$t/exclusive"
echo "HXTENG01 HXGUEST1 HXCNVU81" > "$t/engine"
bundle="$t/release/hexecutord-guest-linux-aarch64.tar.gz"
if "$here/build_guest_bundle.sh" "$bundle" "$t/hexecutord" "$t/loader" "$t/exclusive" "$t/bootstrap" "$t/license" "$t/license" 2>/dev/null; then
    echo "FAIL: bundled an exclusive-mode engine" >&2; exit 1
fi
"$here/build_guest_bundle.sh" "$bundle" "$t/hexecutord" "$t/loader" "$t/engine" "$t/bootstrap" "$t/license" "$t/license"
export PATH="$t/stub:$PATH" HEXECUTOR_RELEASE_BASE="file://$t/release"
mkdir -p /etc/systemd/system
bash -s -- --guest < "$here/get.sh" # as curl | bash runs it
cmp "$t/engine" /opt/hexecutor/dsp/engine_guest.elf
cmp "$here/hexecutord-guest.service" /etc/systemd/system/hexecutord.service
[[ -x /opt/hexecutor/bin/hexecutord ]]
# Every file the unit starts with is installed.
for file in $(grep ^ExecStart= /etc/systemd/system/hexecutord.service | grep -o '/opt/[^ ]*'); do
    [[ -f "$file" ]] || { echo "FAIL: unit needs $file" >&2; exit 1; }
done
grep -q "^restart hexecutord.service" "$t/systemctl.log"
[[ ! -e "$t/kernel.log" ]] || { echo "FAIL: touched kernel modules: $(cat "$t/kernel.log")" >&2; exit 1; }
if bash "$here/get.sh" --other 2>/dev/null; then echo "FAIL: accepted an unknown option" >&2; exit 1; fi
echo x >> "$bundle"
if bash "$here/get.sh" --guest >/dev/null 2>&1; then echo "FAIL: accepted a damaged bundle" >&2; exit 1; fi
echo "guest bundle and installer passed"
