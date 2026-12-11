#!/usr/bin/env bash
# Run on Frame from a terminal with a TTY so sudo can prompt for the capture helper.
#
# NIR hand tracking runs in the frame_nir_hands SteamVR driver (scripts/install_nir_hand_driver.sh). This launcher
# starts the capture helper into the driver's FIFO (as scripts/run_nir_hand_capture.sh does) and the viewer, which reads the
# hands through XR_EXT_hand_tracking. FRAME_NIR_SOURCE=none skips the capture, e.g. while pace_nir_pairs.py feeds the
# FIFO. FRAME_NIR_CONTINUOUS=1 pairs every exposure in XRService's continuous camera mode.
# Viewer options pass through; tracking options live in ~/.config/frame-nir-hands/driver.args.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

if [[ ! -x bin/frame_nir_hand_viewer ]]; then echo 'Build with make nir-hand-viewer first' >&2; exit 1; fi

has_arg() {
    local target="$1"
    shift
    for a in "$@"; do
        if [[ "$a" == "$target" ]]; then return 0; fi
    done
    return 1
}

for arg in "$@"; do
    if [[ "$arg" == "--cdsp" || "$arg" == "--cpu" ]]; then
        echo "$arg now selects the driver backend: ./scripts/install_nir_hand_driver.sh $arg --force, then restart SteamVR" >&2
        exit 2
    fi
done

extra_args=()
DEFAULT_HAND_MESH_DIR="${FRAME_NIR_HAND_MESH_DIR:-${FRAME_NIR_MANO_DIR:-/home/steamos/nirhands-skel/run/mano}}"
if ! has_arg "--hand-mesh-dir" "$@" && ! has_arg "--mano-dir" "$@"; then
    for mesh_dir in "$DEFAULT_HAND_MESH_DIR" "$PWD/models/hand-mesh"; do
        if [[ -f "$mesh_dir/hand_left.hmesh" || -f "$mesh_dir/hand_right.hmesh" || -f "$mesh_dir/mano_left.hmesh" || -f "$mesh_dir/mano_right.hmesh" ]]; then
            extra_args+=(--hand-mesh-dir "$mesh_dir")
            break
        fi
    done
fi

# SteamVR runs an app without its own setting at steamvr.defaultPerAppRefreshRate (72 Hz on Frame) and refuses
# XR_FB_display_refresh_rate requests, so set this binary's per-app rate. NIR_REFRESH=0 leaves SteamVR's setting alone.
refresh="${NIR_REFRESH:-120}"
vrcmd=/opt/steamvr/bin/linuxarm64/vrcmd
if [[ "$refresh" != 0 && -x "$vrcmd" ]]; then
    "$vrcmd" --set-settings-float "system.generated.openxr.frame hand joints.frame_nir_hand_viewer.preferredRefreshRate" "$refresh" >/dev/null 2>&1 ||
        echo "warning: could not set the SteamVR per-app refresh rate" >&2
fi
if ! has_arg "--refresh-rate" "$@"; then extra_args+=(--refresh-rate "$refresh"); fi

relay_pid=""
stop_capture() {
    # Killing the unprivileged relay ends the root helper with SIGPIPE on its next write. (A background sudo in this
    # process group does not relay a kill to its command.)
    if [[ -n "$relay_pid" ]]; then kill -TERM "$relay_pid" 2>/dev/null || true; wait 2>/dev/null || true; fi
}
if [[ "${FRAME_NIR_SOURCE:-capture}" != none ]]; then
    capture="${FRAME_NIR_CAPTURE:-/tmp/nirhands-live/stream_nir_pairs}"
    if [[ ! -x "$capture" && -x bin/stream_nir_pairs ]]; then capture="bin/stream_nir_pairs"; fi
    if [[ ! -x "$capture" ]]; then echo "NIR capture helper missing: $capture" >&2; exit 1; fi
    fifo="${FRAME_NIR_FIFO:-/tmp/frame-nir-hands/pairs.fifo}"
    if [[ ! -p "$fifo" ]]; then
        echo "$fifo is not there: the frame_nir_hands driver is not loaded (scripts/install_nir_hand_driver.sh, then restart SteamVR)" >&2
        exit 1
    fi
    sudo -v
    capture_args=(--raw)
    # FRAME_NIR_CAPTURE_EXTRA: more helper arguments, e.g. frame_capture's --out DIR to record while viewing.
    if [[ -n "${FRAME_NIR_CAPTURE_EXTRA:-}" ]]; then read -ra extra_capture <<< "$FRAME_NIR_CAPTURE_EXTRA"; capture_args+=("${extra_capture[@]}"); fi
    # Auto-detect XRService continuous (45/60/90 Hz) mode when FRAME_NIR_CONTINUOUS is unset.
    continuous="${FRAME_NIR_CONTINUOUS:-}"
    if [[ -z "$continuous" ]]; then
        if python3 -c 'import json,os,sys; p=os.path.expanduser("~/.config/openvr/config/cv/xrservice/XRServiceSettings.json"); sys.exit(0 if os.path.exists(p) and json.load(open(p)).get("captureSessionSettings",{}).get("trackingCameras",{}).get("streamingMode")==0 else 1)' 2>/dev/null; then
            continuous=1
        else
            continuous=0
        fi
    fi
    if [[ "$continuous" == 1 ]]; then capture_args+=(--continuous); fi
    sudo "$capture" "${capture_args[@]}" | cat > "$fifo" &
    relay_pid=$!
    trap stop_capture EXIT
fi

set +e
bin/frame_nir_hand_viewer "${extra_args[@]}" "$@"
status=$?
set -e
exit "$status"
