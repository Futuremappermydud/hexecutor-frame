#!/usr/bin/env bash
# Installs the broker with its kernel module. For guest mode, use install.sh in the repository root: it
# also updates and uninstalls.
# curl -fsSL https://raw.githubusercontent.com/Futuremappermydud/hexecutor-frame/monorepo/hexecutor/hexecutor/packaging/get.sh | bash
# --guest installs the newest stable guest-mode bundle: no kernel module, and eye tracking keeps running.
set -euo pipefail
guest=0
for arg in "$@"; do
    case "$arg" in
        --guest) guest=1 ;;
        *) echo "usage: get.sh [--guest]" >&2; exit 2 ;;
    esac
done
[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || {
    echo "hexecutord installer requires Linux aarch64 (Steam Frame)" >&2; exit 1;
}
command -v sudo >/dev/null && command -v systemctl >/dev/null && command -v sha256sum >/dev/null || {
    echo "sudo, systemctl and sha256sum are required" >&2; exit 1;
}
kernel=$(uname -r)
base=${HEXECUTOR_RELEASE_BASE:-https://github.com/Futuremappermydud/hexecutor-frame/releases/latest/download}
if (( guest )); then
    url="$base/hexecutord-guest-linux-aarch64.tar.gz"
else
    url="$base/hexecutord-linux-aarch64-$kernel.tar.gz"
fi
# The .sha256 names the published file, so keep that name.
bundle=${url##*/}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fL --retry 3 "$url" -o "$tmp/$bundle"
curl -fL --retry 3 "$url.sha256" -o "$tmp/$bundle.sha256"
(cd "$tmp" && sha256sum -c "$bundle.sha256")
mkdir "$tmp/package"
tar -C "$tmp/package" -xzf "$tmp/$bundle" --no-same-owner
(cd "$tmp/package" && sha256sum -c SHA256SUMS)
if (( guest )); then
    for file in bin/hexecutord dsp/qd_loader.elf dsp/engine_guest.elf dsp/bootstrap_guest.elf hexecutord-guest.service COPYING COPYING.LESSER LOADER_LICENSE RUNTIME_LICENSES NOTICE VERSION install.sh; do
        [[ -f "$tmp/package/$file" ]] || { echo "bundle is missing $file" >&2; exit 1; }
    done
    sudo bash -s -- "$tmp/package" <<'ROOT'
set -euo pipefail
src=$1
systemctl stop hexecutord.service 2>/dev/null || true
install -d -m 0755 /opt/hexecutor/bin /opt/hexecutor/dsp
install -m 0755 "$src/bin/hexecutord" /opt/hexecutor/bin/hexecutord
for name in qd_loader.elf engine_guest.elf bootstrap_guest.elf; do
    install -m 0644 "$src/dsp/$name" "/opt/hexecutor/dsp/$name"
done
for name in COPYING COPYING.LESSER LOADER_LICENSE RUNTIME_LICENSES NOTICE VERSION; do
    install -m 0644 "$src/$name" "/opt/hexecutor/$name"
done
rm -f /opt/hexecutor/HEXAGON_RUNTIME_LICENSE # from older test bundles; it does not describe these images
install -m 0755 "$src/install.sh" /opt/hexecutor/install.sh
# The same unit name as the exclusive install: one broker, one socket, and either replaces the other.
install -m 0644 "$src/hexecutord-guest.service" /etc/systemd/system/hexecutord.service
systemctl daemon-reload
systemctl enable hexecutord.service
systemctl restart hexecutord.service
systemctl is-active --quiet hexecutord.service
ROOT
    echo "hexecutord (guest mode) is ready at /run/hexecutor/hexecutord.sock"
    exit 0
fi
[[ $(cat "$tmp/package/kernel-release") == "$kernel" ]] || {
    echo "bundle kernel does not match $kernel" >&2; exit 1;
}
for file in bin/hexecutord dsp/qd_loader.elf dsp/engine.elf dsp/bootstrap.elf dsp/chunk_probe.elf module/cdsp_mem.ko hexecutord.service 99-cdsp-mem.rules COPYING LOADER_LICENSE NOTICE; do
    [[ -f "$tmp/package/$file" ]] || { echo "bundle is missing $file" >&2; exit 1; }
done
sudo bash -s -- "$tmp/package" "$kernel" <<'ROOT'
set -euo pipefail
src=$1
kernel=$2
systemctl stop hexecutord.service 2>/dev/null || true
install -d -m 0755 /opt/hexecutor/bin /opt/hexecutor/dsp "/lib/modules/$kernel/extra"
install -m 0755 "$src/bin/hexecutord" /opt/hexecutor/bin/hexecutord
for name in qd_loader.elf engine.elf bootstrap.elf chunk_probe.elf; do
    install -m 0644 "$src/dsp/$name" "/opt/hexecutor/dsp/$name"
done
install -m 0644 "$src/COPYING" "$src/LOADER_LICENSE" "$src/NOTICE" /opt/hexecutor/
rm -f /opt/hexecutor/VERSION # it names a guest-mode release
install -m 0644 "$src/module/cdsp_mem.ko" "/lib/modules/$kernel/extra/cdsp_mem.ko"
install -d -m 0755 /opt/hexecutor/module-source
for file in "$src"/module/source/*; do
    install -m 0644 "$file" /opt/hexecutor/module-source/
done
install -m 0644 "$src/99-cdsp-mem.rules" /etc/udev/rules.d/99-cdsp-mem.rules
install -m 0644 "$src/hexecutord.service" /etc/systemd/system/hexecutord.service
depmod -a "$kernel"
modprobe cdsp_mem
udevadm control --reload-rules 2>/dev/null || true
udevadm trigger --name-match=cdsp_mem 2>/dev/null || true
if [[ -e /dev/cdsp_mem ]]; then
    chown root:steamos /dev/cdsp_mem
    chmod 0660 /dev/cdsp_mem
fi
systemctl daemon-reload
systemctl enable --now hexecutord.service
systemctl is-active --quiet hexecutord.service
ROOT
echo "hexecutord is ready at /run/hexecutor/hexecutord.sock"
