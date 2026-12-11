#!/usr/bin/env bash
# Feed the frame_nir_hands SteamVR driver: run the root NIR capture helper and write its FRNIR001 stream into the
# driver's FIFO. Run on Frame from a terminal with a TTY so sudo can prompt. Any OpenXR app then gets NIR hands
# through XR_EXT_hand_tracking until this stops (Ctrl-C); the driver closes its DSP session a few seconds later.
#
# FRAME_NIR_CAPTURE: capture helper (default /tmp/nirhands-live/stream_nir_pairs, else bin/stream_nir_pairs).
# FRAME_NIR_FIFO: the driver's FIFO (default /tmp/frame-nir-hands/pairs.fifo; must match the driver's --fifo).
# FRAME_NIR_CONTINUOUS=1 pairs every exposure in XRService's continuous camera mode.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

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
# The redirect runs as this user, who owns the FIFO; a closed reader ends the helper with SIGPIPE (status 141).
set +e
sudo "$capture" "${capture_args[@]}" > "$fifo"
status=$?
set -e
if (( status != 0 && status != 141 && status != 130 )); then exit "$status"; fi
