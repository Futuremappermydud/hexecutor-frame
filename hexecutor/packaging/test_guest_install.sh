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
for name in hexecutord loader bootstrap license other; do echo "$name" > "$t/$name"; done
echo "exclusive HXTENG01" > "$t/exclusive"
echo "HXTENG01 HXGUEST1 HXCNVU81" > "$t/engine"
audit() { # ENGINE; a stand-in for the file that build_guest.sh writes
    printf 'guest-link-audit 1\nengine_guest.elf sha256=%s\nbootstrap_guest.elf sha256=%s\ntoolchain test\n' \
        "$(sha256sum < "$1" | cut -d' ' -f1)" "$(sha256sum < "$t/bootstrap" | cut -d' ' -f1)"
}
audit "$t/exclusive" > "$t/exclusive-audit"
audit "$t/other" > "$t/other-audit"
audit "$t/engine" > "$t/audit"
{ echo "guest-link-audit 0"; tail -n +2 "$t/audit"; } > "$t/bad-audit"
bundle="$t/release/hexecutord-guest-linux-aarch64.tar.gz"
build() { "$here/build_guest_bundle.sh" "$bundle" "$t/hexecutord" "$t/loader" "$1" "$t/bootstrap" "$t/license" "$2"; }
refuses() { # DESCRIPTION EXPECTED-MESSAGE ENGINE AUDIT
    if build "$3" "$4" > "$t/output" 2>&1; then echo "FAIL: bundled $1" >&2; exit 1; fi
    grep -q "$2" "$t/output" || { cat "$t/output" >&2; echo "FAIL: $1 failed for another reason" >&2; exit 1; }
    [[ ! -e $bundle ]] || { echo "FAIL: $1 left a bundle" >&2; exit 1; }
}
refuses "an exclusive-mode engine" "not a current guest engine" "$t/exclusive" "$t/exclusive-audit"
refuses "an engine without its audit" "missing artifact" "$t/engine" "$t/none"
refuses "an engine with another engine's audit" "not the file that was audited" "$t/engine" "$t/other-audit"
refuses "a malformed audit" "does not start with" "$t/engine" "$t/bad-audit"
build "$t/engine" "$t/audit"
export PATH="$t/stub:$PATH" HEXECUTOR_RELEASE_BASE="file://$t/release"
mkdir -p /etc/systemd/system /opt/hexecutor
touch /opt/hexecutor/HEXAGON_RUNTIME_LICENSE # an older test bundle left this
bash -s -- --guest < "$here/get.sh" # as curl | bash runs it
cmp "$t/engine" /opt/hexecutor/dsp/engine_guest.elf
cmp "$here/hexecutord-guest.service" /etc/systemd/system/hexecutord.service
[[ -x /opt/hexecutor/bin/hexecutord ]]
# The licence texts of the runtime code reach the headset whole.
for file in NOTICE musl/COPYRIGHT llvm/LICENSE.TXT; do
    text=$(cat "$here/../native/runtime/$file")
    [[ -n $text && $(cat /opt/hexecutor/RUNTIME_LICENSES) == *"$text"* ]] || { echo "FAIL: RUNTIME_LICENSES lacks $file" >&2; exit 1; }
done
[[ ! -e /opt/hexecutor/HEXAGON_RUNTIME_LICENSE ]] || { echo "FAIL: kept the old runtime licence file" >&2; exit 1; }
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
