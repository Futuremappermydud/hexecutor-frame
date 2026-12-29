#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Installs, updates or removes Hexecutor (guest mode) on a Steam Frame.
#   curl -fsSL https://raw.githubusercontent.com/Futuremappermydud/hexecutor-frame/monorepo/hexecutor/install.sh | bash
# Everything runs from main() on the last line, so a cut-off download does nothing.
set -euo pipefail

REPO=Futuremappermydud/hexecutor-frame
SCRIPT_URL=https://raw.githubusercontent.com/$REPO/monorepo/hexecutor/install.sh
# HEXECUTOR_DESTDIR is for tests: every installed path is placed below it.
DEST=${HEXECUTOR_DESTDIR:-}
OPT=$DEST/opt/hexecutor
UNIT=$DEST/etc/systemd/system/hexecutord.service
FIRMWARE=$DEST/opt/steamvr/drivers/cv/bin/linuxarm64/cdsp_sm8650.mbn
TMP=

say() { printf '%s\n' "$*"; }
die() { printf 'hexecutor: %s\n' "$*" >&2; exit 1; }
as_root() { if (( EUID == 0 )); then "$@"; else sudo "$@"; fi; }

usage() {
    cat <<EOF
Usage: install.sh [install|update|uninstall|status] [options]

  install      Install Hexecutor, or reinstall it (default)
  update       Install the newest release if it differs from the installed one
  uninstall    Stop the service and remove Hexecutor
  status       Show the installed version and whether the service is running

  --version vX.Y.Z   Use this release
  --prerelease       Use the newest release, including test releases

With curl, put the command after "bash -s --":
  curl -fsSL $SCRIPT_URL | bash -s -- update
EOF
}

valid_tag() { [[ $1 =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; }

# "guest", "exclusive" (the kernel-module install), or "none".
installed_mode() {
    if [[ ! -f $UNIT ]]; then echo none
    elif grep -q '^ExecStart=.* --guest ' "$UNIT"; then echo guest
    else echo exclusive
    fi
}
installed_version() { if [[ -f $OPT/VERSION ]]; then cat "$OPT/VERSION"; else echo unknown; fi; }

newest_tag() { # stable|prerelease
    local url tag
    if [[ $1 == prerelease ]]; then
        # Drafts are never listed here.
        tag=$(curl -fsSL --retry 3 "https://api.github.com/repos/$REPO/releases?per_page=30" |
            grep -Eo '"tag_name": *"v[0-9][^"]*"' | sed -n '1s/.*"\(v[^"]*\)"/\1/p') || tag=
        [[ -n $tag ]] || die "no release was found on GitHub"
    else
        # GitHub redirects this page to the newest release that is not a prerelease.
        url=$(curl -fsSL --retry 3 -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest") || url=
        tag=${url##*/releases/tag/}
        [[ $url == */releases/tag/* ]] ||
            die "there is no stable release yet. To try a test release, add --prerelease"
    fi
    printf '%s\n' "$tag"
}

check_system() {
    [[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || die "run this on the Steam Frame (Linux ARM64)"
    local tool
    for tool in curl tar sha256sum systemctl; do
        command -v "$tool" >/dev/null || die "$tool is required"
    done
    (( EUID == 0 )) || command -v sudo >/dev/null || die "sudo is required"
    id steamos >/dev/null 2>&1 || die "this system has no steamos user, so it does not look like a Steam Frame"
}

download() { # TAG; leaves the checked files in $TMP/package
    local tag=$1 bundle base file
    bundle=hexecutord-guest-$tag-linux-aarch64.tar.gz
    base=${HEXECUTOR_RELEASE_BASE:-https://github.com/$REPO/releases/download/$tag}
    say "Downloading Hexecutor $tag..."
    curl -fsSL --retry 3 "$base/$bundle" -o "$TMP/$bundle" || die "could not download $bundle"
    curl -fsSL --retry 3 "$base/$bundle.sha256" -o "$TMP/$bundle.sha256" || die "could not download the checksum"
    (cd "$TMP" && sha256sum -c "$bundle.sha256" >/dev/null) || die "the download is damaged; try again"
    mkdir "$TMP/package"
    tar -C "$TMP/package" -xzf "$TMP/$bundle" --no-same-owner
    (cd "$TMP/package" && sha256sum -c SHA256SUMS >/dev/null) || die "the bundle is damaged; try again"
    for file in bin/hexecutord dsp/qd_loader.elf dsp/engine_guest.elf dsp/bootstrap_guest.elf \
        hexecutord-guest.service COPYING COPYING.LESSER LOADER_LICENSE RUNTIME_LICENSES NOTICE \
        VERSION FIRMWARE_SHA256 install.sh; do
        [[ -f $TMP/package/$file ]] || die "the bundle is missing $file"
    done
    [[ $(cat "$TMP/package/VERSION") == "$tag" ]] || die "the bundle is not version $tag"
    # The broker refuses every job on DSP firmware it was not tested with, so stop before changing anything.
    [[ -f $FIRMWARE ]] || die "the Frame's DSP firmware was not found; is SteamVR installed?"
    [[ $(sha256sum < "$FIRMWARE" | cut -d' ' -f1) == "$(cat "$TMP/package/FIRMWARE_SHA256")" ]] ||
        die "Hexecutor $tag does not support this SteamVR version's DSP firmware. Nothing was changed"
}

root_install() {
    as_root bash -s -- "$TMP/package" "$DEST" <<'ROOT'
set -euo pipefail
src=$1 dest=$2
opt=$dest/opt/hexecutor
unit=$dest/etc/systemd/system/hexecutord.service
socket=$dest/run/hexecutor/hexecutord.sock
files=(bin/hexecutord dsp/qd_loader.elf dsp/engine_guest.elf dsp/bootstrap_guest.elf COPYING COPYING.LESSER
    LOADER_LICENSE RUNTIME_LICENSES NOTICE VERSION install.sh)
install -d -m 0755 "$opt/bin" "$opt/dsp" "${unit%/*}" || {
    echo "hexecutor: cannot write to $opt; the system partition may be read-only" >&2; exit 1; }
backup=$(mktemp -d)
mkdir "$backup/bin" "$backup/dsp"
for file in "${files[@]}"; do
    if [[ -f $opt/$file ]]; then cp -p "$opt/$file" "$backup/$file"; fi
done
was_running=0 was_enabled=0
if [[ -f $unit ]]; then
    cp -p "$unit" "$backup/unit"
    if systemctl is-active --quiet hexecutord.service; then was_running=1; fi
    if systemctl is-enabled --quiet hexecutord.service; then was_enabled=1; fi
fi
done=0
finish() {
    if (( ! done )); then
        echo "hexecutor: installation failed; restoring the previous state" >&2
        systemctl stop hexecutord.service 2>/dev/null || true
        for file in "${files[@]}"; do
            rm -f "$opt/$file"
            if [[ -f $backup/$file ]]; then cp -p "$backup/$file" "$opt/$file"; fi
        done
        if [[ -f $backup/unit ]]; then
            cp -p "$backup/unit" "$unit"
            systemctl daemon-reload || true
            if (( ! was_enabled )); then systemctl disable hexecutord.service || true; fi
            if (( was_running )); then systemctl start hexecutord.service || true; fi
        else
            systemctl disable hexecutord.service 2>/dev/null || true
            rm -f "$unit"
            systemctl daemon-reload || true
            rmdir "$opt/bin" "$opt/dsp" "$opt" 2>/dev/null || true
        fi
    fi
    rm -rf "$backup"
}
trap finish EXIT
trap 'exit 1' INT TERM HUP
systemctl stop hexecutord.service 2>/dev/null || true
for file in "${files[@]}"; do
    mode=0644
    case $file in bin/*|install.sh) mode=0755 ;; esac
    install -m "$mode" "$src/$file" "$opt/$file"
done
install -m 0644 "$src/hexecutord-guest.service" "$unit"
systemctl daemon-reload
systemctl enable hexecutord.service
systemctl restart hexecutord.service
for (( i = 0; i < 20; i++ )); do
    if [[ -e $socket ]] && systemctl is-active --quiet hexecutord.service; then done=1; break; fi
    sleep 0.5
done
if (( ! done )); then
    echo "hexecutor: the service did not start; see: journalctl -u hexecutord.service -b" >&2
    exit 1
fi
# The DSP keeps the loader it first ran until the headset restarts.
if [[ -f $backup/dsp/qd_loader.elf ]] && ! cmp -s "$backup/dsp/qd_loader.elf" "$opt/dsp/qd_loader.elf"; then
    echo "Restart the headset before using Hexecutor: this version changes its DSP loader."
fi
ROOT
}

do_install() { # install|update TAG CHANNEL
    local action=$1 tag=$2 channel=$3 mode current
    check_system
    mode=$(installed_mode)
    current=$(installed_version)
    if [[ $action == update ]]; then
        [[ $mode != none ]] || die "Hexecutor is not installed. Run the installer without \"update\""
        [[ $mode == guest ]] || die "this is a kernel-module install; update it with hexecutor/packaging/get.sh"
        # Someone on a test release keeps getting test releases.
        if [[ $current == *-* ]]; then channel=prerelease; fi
    fi
    if [[ -z $tag ]]; then tag=$(newest_tag "$channel"); fi
    valid_tag "$tag" || die "not a release version: $tag"
    if [[ $action == update && $current == "$tag" ]]; then
        say "Hexecutor $tag is already installed."
        return
    fi
    TMP=$(mktemp -d)
    trap 'rm -rf "$TMP"' EXIT
    download "$tag"
    if [[ $mode == exclusive ]]; then
        say "This replaces the kernel-module version of the service. The cdsp_mem module stays installed."
    fi
    say "Installing. You may be asked for your sudo password..."
    root_install
    say "Hexecutor $tag is installed and running."
    say "  Update:     $OPT/install.sh update"
    say "  Uninstall:  $OPT/install.sh uninstall"
}

do_uninstall() {
    if [[ $(installed_mode) == none && ! -d $OPT ]]; then
        say "Hexecutor is not installed."
        return
    fi
    say "Removing Hexecutor. You may be asked for your sudo password..."
    as_root bash -s -- "$DEST" <<'ROOT'
set -euo pipefail
opt=$1/opt/hexecutor
unit=$1/etc/systemd/system/hexecutord.service
if [[ -f $unit ]]; then
    systemctl disable --now hexecutord.service
    rm -f "$unit"
    systemctl daemon-reload
fi
# Only files that an installer put there, so anything else in the directory survives.
for file in bin/hexecutord dsp/qd_loader.elf dsp/engine_guest.elf dsp/bootstrap_guest.elf dsp/engine.elf \
    dsp/bootstrap.elf dsp/chunk_probe.elf module-source/Kbuild module-source/cdsp_mem.c \
    module-source/cdsp_mem_core.c module-source/cdsp_mem_core.h COPYING COPYING.LESSER LOADER_LICENSE \
    RUNTIME_LICENSES HEXAGON_RUNTIME_LICENSE NOTICE VERSION install.sh; do
    rm -f "$opt/$file"
done
for dir in "$opt/bin" "$opt/dsp" "$opt/module-source" "$opt"; do
    if [[ -d $dir ]]; then rmdir "$dir" 2>/dev/null || echo "Kept $dir: it holds other files."; fi
done
ROOT
    say "Hexecutor is removed."
    if [[ -f $DEST/etc/udev/rules.d/99-cdsp-mem.rules ]]; then
        say "The separate cdsp_mem kernel module and its udev rule were left in place."
    fi
}

do_status() {
    local mode
    mode=$(installed_mode)
    if [[ $mode == none ]]; then say "Hexecutor is not installed."; return; fi
    say "Version: $(installed_version)"
    say "Mode:    $mode"
    if systemctl is-active --quiet hexecutord.service; then say "Service: running"
    else say "Service: stopped (see: journalctl -u hexecutord.service -b)"; fi
}

main() {
    local action='' tag='' channel=stable
    while (( $# )); do
        case $1 in
            install|update|uninstall|status)
                [[ -z $action ]] || die "choose one of: install, update, uninstall, status"
                action=$1 ;;
            --version)
                (( $# > 1 )) || die "--version needs a release, such as v0.1.0"
                tag=$2; shift ;;
            --prerelease) channel=prerelease ;;
            -h|--help|help) usage; return ;;
            *) usage >&2; exit 2 ;;
        esac
        shift
    done
    case ${action:=install} in
        install|update) do_install "$action" "$tag" "$channel" ;;
        uninstall) do_uninstall ;;
        status) do_status ;;
    esac
}

main "$@"
