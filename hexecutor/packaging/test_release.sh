#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Checks release preparation and install.sh with fake artifacts. Everything stays in a temporary
# directory: installed paths go below HEXECUTOR_DESTDIR, and sudo, systemctl and curl are stubs.
#   bash hexecutor/packaging/test_release.sh
set -euo pipefail
src=$(cd "$(dirname "$0")/../.." && pwd)
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
refuses() { # DESCRIPTION EXPECTED-MESSAGE COMMAND...
    local what=$1 message=$2
    shift 2
    if "$@" > "$t/output" 2>&1; then fail "$what was accepted"; fi
    grep -q "$message" "$t/output" || { cat "$t/output" >&2; fail "$what failed for another reason"; }
}
expect() { # EXPECTED-MESSAGE COMMAND...
    local message=$1
    shift
    "$@" > "$t/output" 2>&1 || { cat "$t/output" >&2; fail "$* failed"; }
    grep -q "$message" "$t/output" || { cat "$t/output" >&2; fail "$* did not report: $message"; }
}

# A small committed copy of the repository, since the DSP images are pinned to committed sources.
repo=$t/repo
mkdir -p "$repo/hexecutor/native" "$repo/hexecutor/build-scripts" "$repo/hexecutor/include/hexecutor"
cp "$src/install.sh" "$repo/"
cp -R "$src/hexecutor/packaging" "$repo/hexecutor/packaging"
rm -f "$repo/hexecutor/packaging/guest-dsp.lock"
cp "$src/hexecutor/COPYING" "$src/hexecutor/COPYING.LESSER" "$repo/hexecutor/"
cp "$src/hexecutor/build-scripts/build_guest.sh" "$repo/hexecutor/build-scripts/"
for file in NOTICE musl/COPYRIGHT llvm/LICENSE.TXT; do # the texts that become RUNTIME_LICENSES
    mkdir -p "$(dirname "$repo/hexecutor/native/runtime/$file")"
    cp "$src/hexecutor/native/runtime/$file" "$repo/hexecutor/native/runtime/$file"
done
mkdir -p "$repo/hexecutor/benchmarks"
power=$repo/hexecutor/benchmarks/hmx_power.h
echo '// power' > "$power"
echo 'int engine;' > "$repo/hexecutor/native/engine.c"
root=$t/root
firmware=$root/opt/steamvr/drivers/cv/bin/linuxarm64/cdsp_sm8650.mbn
mkdir -p "${firmware%/*}"
echo firmware > "$firmware"
firmware_sha=$(sha256sum < "$firmware" | cut -d' ' -f1)
sed -E "s/[0-9a-f]{64}/$firmware_sha/" "$src/hexecutor/include/hexecutor/executor.hpp" \
    > "$repo/hexecutor/include/hexecutor/executor.hpp"
source_version() { sed -E "s/[0-9]+\.[0-9]+\.[0-9]+/$1/" "$src/hexecutor/include/hexecutor/version.h" > "$repo/hexecutor/include/hexecutor/version.h"; }
source_version 0.1.0
commit() { git -C "$repo" add -A && git -C "$repo" -c user.name=test -c user.email=test@localhost -c commit.gpgsign=false commit -qm test; }
git -C "$repo" init -q
commit

# ELF headers followed by the text the bundle builder looks for.
elf() { # CLASS MACHINE TEXT
    printf "\\x7fELF\\x$1\\x01\\x01\\0\\0\\0\\0\\0\\0\\0\\0\\0\\x02\\0\\x$2\\0%s" "$3"
}
elf 02 b7 daemon > "$t/daemon"
elf 01 a4 loader > "$t/loader"
elf 01 a4 "HXTENG01 HXGUEST1 HXCNVU81" > "$t/engine"
elf 01 a4 bootstrap > "$t/bootstrap"
echo "loader terms" > "$t/loader-license"
audit() { # what build_guest.sh writes for the current engine and bootstrap
    printf 'guest-link-audit 1\nengine_guest.elf sha256=%s\nbootstrap_guest.elf sha256=%s\ntoolchain test\n' \
        "$(sha256sum < "$t/engine" | cut -d' ' -f1)" "$(sha256sum < "$t/bootstrap" | cut -d' ' -f1)"
}
audit > "$t/audit"
packaging=$repo/hexecutor/packaging
pack() { bash "$packaging/pack_guest_dsp.sh" "$t/inputs" "$1" "$t/engine" "$t/bootstrap" "$t/loader-license" "${2:-$t/audit}"; }
inputs() { echo "$t/inputs/$(sed -n 's/^release=//p' "$packaging/guest-dsp.lock").tar.gz"; }
prepare() { bash "$packaging/prepare_guest_release.sh" "$@"; }

refuses "a release without DSP images" "no guest-dsp.lock" prepare --check v0.1.0
echo '// edit' >> "$repo/hexecutor/native/engine.c"
refuses "packing uncommitted sources" "commit the DSP sources" pack "$t/loader"
commit
: > "$t/empty"
refuses "an empty loader" "missing artifact" pack "$t/empty"
refuses "a missing audit" "missing artifact" pack "$t/loader" "$t/none"
refuses "an empty audit" "missing artifact" pack "$t/loader" "$t/empty"
refuses "a licence text instead of an audit" "malformed" pack "$t/loader" "$t/loader-license"
sed 's/^guest-link-audit 1$/guest-link-audit 2/' "$t/audit" > "$t/bad-audit"
refuses "an audit in another format" "does not start with" pack "$t/loader" "$t/bad-audit"
sed 's/^\(bootstrap_guest.elf sha256=\).*/\1abc/' "$t/audit" > "$t/bad-audit"
refuses "an audit with a short digest" "needs one digest line for bootstrap_guest.elf" pack "$t/loader" "$t/bad-audit"
{ cat "$t/audit"; sed -n 2p "$t/audit"; } > "$t/bad-audit"
refuses "an audit with two engine digests" "needs one digest line for engine_guest.elf" pack "$t/loader" "$t/bad-audit"
sed "s/^\\(bootstrap_guest.elf sha256=\\).*/\\1$(printf '0%.0s' {1..64})/" "$t/audit" > "$t/bad-audit"
refuses "a wrong bootstrap digest" "bootstrap_guest.elf is not the file that was audited" pack "$t/loader" "$t/bad-audit"
cp "$t/engine" "$t/engine.audited"
echo changed >> "$t/engine"
refuses "an engine changed after the audit" "engine_guest.elf is not the file that was audited" pack "$t/loader"
mv "$t/engine.audited" "$t/engine"
[[ ! -e $packaging/guest-dsp.lock && ! -e $t/inputs ]] || fail "a refused pack left files"
pack "$t/loader" > /dev/null
commit
[[ $(prepare --check v0.1.0) == guest-dsp-* ]] || fail "no draft release name"
refuses "a bad tag" "is not vX.Y.Z" prepare --check v1
refuses "a tag for another version" "is not version 0.1.0" prepare --check v0.2.0-beta.1
refuses "a placeholder daemon" "not an AArch64 program" prepare v0.1.0 "$t/loader-license" "$(inputs)" "$t/none"
refuses "the wrong DSP archive" "do not match guest-dsp.lock" prepare v0.1.0 "$t/daemon" "$t/loader" "$t/none"
# Archives with a matching lock but without a usable audit, such as those from the older pack_guest_dsp.sh.
cp "$packaging/guest-dsp.lock" "$t/lock"
mkdir "$t/unpacked"
tar -C "$t/unpacked" -xzf "$(inputs)"
repacked() { # FILE...
    tar -C "$t/unpacked" -czf "$t/repacked.tar.gz" "$@"
    sed "s/^sha256=.*/sha256=$(sha256sum < "$t/repacked.tar.gz" | cut -d' ' -f1)/" "$t/lock" > "$packaging/guest-dsp.lock"
}
images=(qd_loader.elf engine_guest.elf bootstrap_guest.elf)
cp "$t/loader-license" "$t/unpacked/HEXAGON_RUNTIME_LICENSE"
repacked "${images[@]}" LOADER_LICENSE HEXAGON_RUNTIME_LICENSE
refuses "an archive without an audit" "have no GUEST_LINK_AUDIT" prepare v0.1.0 "$t/daemon" "$t/repacked.tar.gz" "$t/none"
repacked "${images[@]}" GUEST_LINK_AUDIT
refuses "an archive without loader terms" "have no LOADER_LICENSE" prepare v0.1.0 "$t/daemon" "$t/repacked.tar.gz" "$t/none"
echo changed >> "$t/unpacked/engine_guest.elf"
repacked "${images[@]}" LOADER_LICENSE GUEST_LINK_AUDIT
refuses "an archive with a changed engine" "not the file that was audited" prepare v0.1.0 "$t/daemon" "$t/repacked.tar.gz" "$t/none"
cp "$t/lock" "$packaging/guest-dsp.lock"
for file in NOTICE musl/COPYRIGHT llvm/LICENSE.TXT; do
    mv "$repo/hexecutor/native/runtime/$file" "$t/licence-text"
    refuses "a release without $file" "missing runtime licence text" prepare v0.1.0 "$t/daemon" "$(inputs)" "$t/none"
    mv "$t/licence-text" "$repo/hexecutor/native/runtime/$file"
done
[[ ! -e $t/none ]] || fail "a blocked release left files"
prepare v0.1.0 "$t/daemon" "$(inputs)" "$t/releases/v0.1.0" > /dev/null
source_version 0.2.0
prepare v0.2.0-beta.1 "$t/daemon" "$(inputs)" "$t/releases/v0.2.0-beta.1" > /dev/null
source_version 0.3.0
pack "$t/loader-license" > /dev/null
refuses "a placeholder loader" "not a Hexagon program" prepare v0.3.0 "$t/daemon" "$(inputs)" "$t/none"
elf 01 a4 "new loader" > "$t/loader2"
pack "$t/loader2" > /dev/null
prepare v0.3.0 "$t/daemon" "$(inputs)" "$t/releases/v0.3.0" > /dev/null
echo '// new power sequence' >> "$power"
refuses "packing an edited HMX header" "commit the DSP sources" pack "$t/loader2"
commit
refuses "stale HMX header" "DSP sources changed" prepare --check v0.3.0
echo '// power' > "$power"
commit
prepare --check v0.3.0 > /dev/null
echo '// later edit' >> "$repo/hexecutor/native/engine.c"
commit
refuses "stale DSP images" "DSP sources changed" prepare --check v0.3.0
for file in hexecutord-guest-v0.1.0-linux-aarch64.tar.gz hexecutord-guest-linux-aarch64.tar.gz; do
    (cd "$t/releases/v0.1.0" && sha256sum -c "$file.sha256" > /dev/null) || fail "bad checksum for $file"
done

mkdir "$t/stub"
export STATE=$t HEXECUTOR_DESTDIR=$root
socket=$root/run/hexecutor/hexecutord.sock
mkdir -p "${socket%/*}"
printf '#!/bin/sh\nexec "$@"\n' > "$t/stub/sudo"
printf '#!/bin/sh\ncase "$1" in -m) echo aarch64 ;; -s) echo Linux ;; *) echo test ;; esac\n' > "$t/stub/uname"
printf '#!/bin/sh\necho 1000\n' > "$t/stub/id"
printf '#!/bin/sh\n' > "$t/stub/sleep"
cat > "$t/stub/systemctl" <<'EOF'
#!/bin/sh
echo "$*" >> "$STATE/systemctl.log"
socket=$HEXECUTOR_DESTDIR/run/hexecutor/hexecutord.sock
case $1 in
    start|restart) if [ -e "$STATE/broken" ]; then rm -f "$socket" "$STATE/broken"; else : > "$socket"; fi ;;
    stop) rm -f "$socket" ;;
    enable) : > "$STATE/enabled" ;;
    disable) rm -f "$STATE/enabled"; if [ "$2" = --now ]; then rm -f "$socket"; fi ;;
    is-enabled) [ -e "$STATE/enabled" ] ;;
    is-active) [ -e "$socket" ] ;;
esac
EOF
cat > "$t/stub/curl" <<'EOF'
#!/usr/bin/env bash
out=
while (( $# )); do
    case $1 in -o) out=$2; shift ;; -w|--retry) shift ;; -*) ;; *) url=$1 ;; esac
    shift
done
case $url in
    https://github.com/*/releases/latest) cat "$STATE/latest" ;;
    https://api.github.com/repos/*/releases*) cat "$STATE/releases.json" ;;
    https://github.com/*/releases/download/*) cp "$STATE/releases/${url#*/releases/download/}" "$out" 2>/dev/null || exit 22 ;;
    *) exit 6 ;;
esac
EOF
for tool in sudo uname id sleep systemctl curl; do install -m 0755 "$t/stub/$tool" "$t/stub/$tool.x"; mv "$t/stub/$tool.x" "$t/stub/$tool"; done
export PATH="$t/stub:$PATH"
page=https://github.com/Futuremappermydud/hexecutor-frame/releases
latest() { printf '%s' "$1" > "$t/latest"; }
hexecutor() { bash -s -- "$@" < "$repo/install.sh"; } # as curl | bash runs it
opt=$root/opt/hexecutor
unit=$root/etc/systemd/system/hexecutord.service
version() { cat "$opt/VERSION"; }

latest "$page"
printf '[\n  {\n    "tag_name": "v0.2.0-beta.1"\n  },\n  {\n    "tag_name": "v0.1.0"\n  }\n]\n' > "$t/releases.json"
refuses "installing with no stable release" "add --prerelease" hexecutor
refuses "updating when not installed" "not installed" hexecutor update
refuses "an unknown option" "Usage" hexecutor --other
refuses "a version that is not a tag" "not a release version" hexecutor --version ../v1
refuses "a missing release" "could not download" hexecutor --version v9.9.9
echo changed >> "$firmware"
refuses "unsupported DSP firmware" "Nothing was changed" hexecutor --version v0.1.0
echo firmware > "$firmware"
: > "$t/broken"
refuses "a service that does not start" "restoring the previous state" hexecutor --version v0.1.0
[[ ! -e $opt && ! -e $unit ]] || fail "a failed first install left files"

latest "$page/tag/v0.1.0"
hexecutor > /dev/null
[[ $(version) == v0.1.0 && -x $opt/bin/hexecutord && -x $opt/install.sh && -e $socket ]] || fail "install is incomplete"
cmp "$t/engine" "$opt/dsp/engine_guest.elf"
for file in NOTICE musl/COPYRIGHT llvm/LICENSE.TXT; do
    text=$(cat "$src/hexecutor/native/runtime/$file")
    [[ -n $text && $(cat "$opt/RUNTIME_LICENSES") == *"$text"* ]] || fail "RUNTIME_LICENSES lacks $file"
done
cmp "$src/hexecutor/packaging/hexecutord-guest.service" "$unit"
while read -r file; do # every file the unit starts with is installed
    [[ -f $root$file ]] || fail "the unit needs $file"
done < <(grep ^ExecStart= "$unit" | grep -Eo '/opt/[^ ]*')
expect "Mode:    guest" hexecutor status
expect "already installed" hexecutor update

: > "$t/broken"
refuses "an update that does not start" "restoring the previous state" hexecutor --version v0.3.0
[[ $(version) == v0.1.0 && -e $socket ]] || fail "a failed update did not restore the old version"
cmp "$t/loader" "$opt/dsp/qd_loader.elf"

systemctl disable --now hexecutord.service
: > "$t/broken"
refuses "updating a disabled service" "restoring the previous state" hexecutor update --version v0.3.0
[[ $(version) == v0.1.0 && ! -e $socket && ! -e $t/enabled ]] || fail "rollback enabled a disabled service"

hexecutor update --prerelease > /dev/null
[[ $(version) == v0.2.0-beta.1 ]] || fail "prerelease update"
printf '[{"tag_name": "v0.3.0"}, {"tag_name": "v0.2.0-beta.1"}]' > "$t/releases.json"
"$opt/install.sh" update > "$t/output" # the installed copy, on a prerelease, sees newer releases
[[ $(version) == v0.3.0 ]] || fail "update from a prerelease"
grep -q "Restart the headset" "$t/output" || fail "no restart notice for a new loader"

echo x >> "$t/releases/v0.1.0/hexecutord-guest-v0.1.0-linux-aarch64.tar.gz"
refuses "a damaged download" "download is damaged" hexecutor --version v0.1.0
[[ $(version) == v0.3.0 ]] || fail "a damaged download changed the install"

echo mine > "$opt/notes"
hexecutor uninstall > /dev/null
[[ ! -e $unit && ! -e $opt/bin && ! -e $opt/dsp && ! -e $socket ]] || fail "uninstall left files"
[[ $(ls "$opt") == notes ]] || fail "uninstall removed another file or left its own"
rm "$opt/notes"
rmdir "$opt"
expect "not installed" hexecutor uninstall

mkdir -p "$opt"
cp "$src/hexecutor/packaging/hexecutord.service" "$unit"
refuses "updating a kernel-module install" "kernel-module install" hexecutor update
echo "release preparation and install.sh passed"
