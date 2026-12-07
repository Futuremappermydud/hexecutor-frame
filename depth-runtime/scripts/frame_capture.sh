#!/usr/bin/env bash
# One entry point for Frame camera capture. Run on the Frame from a terminal (sudo may prompt).
#
#   frame_capture.sh record [frame_capture options]   NIR slam pair + colour pair, exposure-matched, ~30 fps.
#                                                     Record only, no viewer. Ctrl-C stops cleanly.
#   frame_capture.sh hands [viewer options]           Old NIR hand viewer (run_nir_hand_viewer.sh), with
#                                                     frame_capture as its capture helper (same FRNIR001 feed).
#   frame_capture.sh hands-record [viewer options]    The hand viewer plus a recording from the SAME NIR grabs
#                                                     (and the colour pair) in that one capture process.
#   frame_capture.sh room                             Old room dataset capture (launch_room_dataset.sh), unchanged.
#
# Environment:
#   FRAME_CAPTURE_ROOT   where sessions go (default ~/frame-recordings)
#   FRAME_CAPTURE_ARGS   extra frame_capture options for hands-record, e.g. "--rgb-scale 2 --no-rgb"
#   FRAME_CAPTURE_SUDO   auto (default) | 1 | 0: run the capture as root
#   FRAME_CAPTURE_MIN_FREE_GB  stop recording below this much free space (default 8)
# A recording is never deleted by this script, whatever way it stops.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
bin="$PWD/bin/frame_capture"
mode="${1:-help}"
[[ $# -gt 0 ]] && shift

usage() { sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

need_bin() {
    if [[ ! -x "$bin" ]]; then echo "build first: make frame-capture (in depth-runtime/)" >&2; exit 1; fi
}

# By executable name: XRService renames its main thread (comm "XRServiceLoopTh"), so pgrep -x misses it.
proc_pid() { pgrep -f "(^|/)$1( |\$)" | head -1 || true; }

# Root is needed when ptrace_scope blocks pidfd_getfd or the camera owners are another user.
want_sudo() {
    case "${FRAME_CAPTURE_SUDO:-auto}" in
        1) return 0 ;;
        0) return 1 ;;
    esac
    [[ $(sysctl -n kernel.yama.ptrace_scope 2>/dev/null || echo 1) != 0 ]] && return 0
    local pid
    for name in XRService vrcompositor; do
        pid=$(proc_pid "$name")
        if [[ -n "$pid" && $(ps -o user= -p "$pid" | tr -d ' ') != "$USER" ]]; then return 0; fi
    done
    return 1
}

preflight() {
    local need_rgb=$1
    if [[ -z "$(proc_pid XRService)" ]]; then echo 'XRService is not running (start SteamVR).' >&2; exit 1; fi
    # Colour is read from the colour module's own V4L2 buffers (CPU only); its owner must be streaming,
    # which needs passthrough on. frame_capture reports it if not.
    : "$need_rgb"
}

new_session() {
    local root="${FRAME_CAPTURE_ROOT:-$HOME/frame-recordings}"
    mkdir -p "$root"
    local session="$root/$(date -u +%Y%m%dT%H%M%SZ)-rgbir"
    mkdir "$session"
    # Calibration as of this session (read only; the EEPROM node is world-writable, so only ever cat it).
    mkdir -p "$session/calibration"
    for f in "$HOME/.local/state/ArcturusVisionCamera/stereo-calibration/stereo-calibrations.json" \
             "$HOME/.config/openvr/config/cv/xrservice/colorPassthroughCalibrationHistory.json" \
             /persist/xrservice.json /persist/device_config.json; do
        [[ -r "$f" ]] && cp "$f" "$session/calibration/" || true
    done
    local eeprom=/sys/devices/platform/soc@0/ac15000.cci/i2c-0/0-0050/eeprom
    [[ -r "$eeprom" ]] && cat "$eeprom" > "$session/calibration/passthrough_eeprom_left3.bin" 2>/dev/null || true
    echo "$session"
}

has_flag() { local f="$1"; shift; for a in "$@"; do [[ "$a" == "$f" ]] && return 0; done; return 1; }

finish_session() {
    local session="$1"
    if [[ -d "$session" ]] && [[ $(stat -c %U "$session") != "$USER" || -n "$(find "$session" -maxdepth 2 ! -user "$USER" -print -quit 2>/dev/null)" ]]; then
        sudo chown -R "$USER:$(id -gn)" "$session" || true
    fi
    if [[ -f "$session/summary.json" ]]; then echo "Summary: $session/summary.json"; fi
    echo "Session: $session"
    echo "Pull from Mac: rsync -a --info=progress2 frame:${session#"$HOME/"}/ ./$(basename "$session")/"
}

case "$mode" in
    record)
        need_bin
        rgb=1; has_flag --no-rgb "$@" && rgb=0
        preflight "$rgb"
        session=$(new_session)
        echo "Recording to $session (Ctrl-C to stop)"
        runner=()
        if want_sudo; then sudo -v; runner=(sudo); fi
        trap 'true' INT   # let frame_capture handle Ctrl-C and drain its queue; keep this script alive to tidy up
        set +e
        "${runner[@]}" "$bin" --out "$session" --min-free-gb "${FRAME_CAPTURE_MIN_FREE_GB:-8}" "$@" 2> >(trap '' INT; exec tee "$session/capture.log" >&2)
        status=$?
        set -e
        trap - INT
        finish_session "$session"
        exit "$status"
        ;;
    hands)
        need_bin
        preflight 0
        FRAME_NIR_CAPTURE="$bin" exec scripts/run_nir_hand_viewer.sh "$@"
        ;;
    hands-record)
        need_bin
        read -ra capture_args <<< "${FRAME_CAPTURE_ARGS:-}"
        rgb=1; has_flag --no-rgb "${capture_args[@]}" && rgb=0
        preflight "$rgb"
        session=$(new_session)
        echo "Viewer + recording to $session"
        set +e
        FRAME_NIR_CAPTURE="$bin" \
        FRAME_NIR_CAPTURE_EXTRA="--out $session --min-free-gb ${FRAME_CAPTURE_MIN_FREE_GB:-8} ${capture_args[*]}" \
            scripts/run_nir_hand_viewer.sh "$@"
        status=$?
        set -e
        # The helper stops when the viewer's relay closes, then drains its write queue and writes summary.json.
        for _ in $(seq 60); do [[ -f "$session/summary.json" ]] && break; sleep 0.5; done
        finish_session "$session"
        exit "$status"
        ;;
    room)
        exec scripts/launch_room_dataset.sh "$@"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        echo "unknown mode: $mode" >&2
        usage >&2
        exit 2
        ;;
esac
