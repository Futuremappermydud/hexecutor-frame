#!/usr/bin/env bash
# Register the frame_nir_hands SteamVR driver (NIR hand tracking -> XR_EXT_hand_tracking) and write its options.
# Run on Frame from depth-runtime/ after `make nir-hand-driver`. SteamVR loads the driver on its next start.
#
#   ./scripts/install_nir_hand_driver.sh [--cpu] [--force] [-- EXTRA DRIVER OPTIONS...]
#   ./scripts/install_nir_hand_driver.sh --uninstall
#
# --cpu writes ONNX Runtime options instead of the CDSP (QNN16) ones; --force rewrites an existing options file.
# Options go to ~/.config/frame-nir-hands/driver.args (FRAME_NIR_DRIVER_ARGS overrides the path; the driver reads the
# path from its argumentsFile setting). Defaults come from the same FRAME_NIR_* variables as the former viewer launcher
# and match ~/nirhands-skel/run_viewer_full_v3_split.sh (full_v3 split package, --async-detect on the CDSP).
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

driver_dir="$PWD/steamvr/frame_nir_hands"
library="$driver_dir/bin/linuxarm64/driver_frame_nir_hands.so"
vrpathreg=/opt/steamvr/bin/linuxarm64/vrpathreg
args_file="${FRAME_NIR_DRIVER_ARGS:-$HOME/.config/frame-nir-hands/driver.args}"

use_cdsp=true force=false uninstall=false
extra=()
while (( $# )); do
    case "$1" in
        --cpu) use_cdsp=false ;;
        --cdsp) use_cdsp=true ;;
        --force) force=true ;;
        --uninstall) uninstall=true ;;
        --) shift; extra=("$@"); break ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done

if [[ ! -x "$vrpathreg" ]]; then echo "vrpathreg missing: $vrpathreg" >&2; exit 1; fi
if [[ "$uninstall" == true ]]; then
    "$vrpathreg" removedriver "$driver_dir"
    echo "Unregistered $driver_dir; restart SteamVR to unload it. $args_file is kept."
    exit 0
fi
if [[ ! -f "$library" ]]; then echo "Build the driver first: make nir-hand-driver NIR_ORT=..." >&2; exit 1; fi

if [[ -f "$args_file" && "$force" != true ]]; then
    echo "Keeping existing options in $args_file (--force rewrites them)"
else
    models="${FRAME_NIR_MODELS:-/home/steamos/nirhands-skel/run/models-full-v3-split}"
    qnn16="${FRAME_NIR_QNN16_DIR:-/home/steamos/nirhands-skel/run/q16-full-v3-split}"
    loader="${FRAME_NIR_LOADER:-${FRAME_DSP_LOADER:-/home/steamos/hexecutor-hand-viewer/dsp/qd_loader.elf}}"
    engine="${FRAME_NIR_ENGINE:-$qnn16/engine.elf}"
    bootstrap="${FRAME_NIR_BOOTSTRAP:-/home/steamos/hexecutor-hand-viewer/dsp/bootstrap4.elf}"
    chunk_probe="${FRAME_NIR_CHUNK_PROBE:-/home/steamos/hexecutor-hand-viewer/dsp/chunk_probe.elf}"
    missing=()
    [[ -d "$models" ]] || missing+=("$models")
    if [[ "$use_cdsp" == true ]]; then
        for path in "$qnn16" "$loader" "$engine" "$bootstrap" "$chunk_probe"; do [[ -e "$path" ]] || missing+=("$path"); done
    fi
    if (( ${#missing[@]} )); then printf 'missing: %s\n' "${missing[@]}" >&2; exit 1; fi
    mkdir -p "$(dirname "$args_file")"
    {
        echo "# frame_nir_hands SteamVR driver options, written by install_nir_hand_driver.sh on $(date -I)."
        echo "# Read when SteamVR starts; restart SteamVR after editing. Options: nir_hand_engine::usage() and"
        echo "# driver_usage() in depth-runtime/src (also printed to vrserver.txt when an option is rejected)."
        echo "--models \"$models\""
        if [[ "$use_cdsp" == true ]]; then
            echo "--qnn16-dir \"$qnn16\""
            echo "--loader \"$loader\""
            echo "--engine \"$engine\""
            echo "--bootstrap \"$bootstrap\""
            echo "--chunk-probe \"$chunk_probe\""
            echo "--async-detect"
        fi
        for word in "${extra[@]}"; do printf '%s\n' "$word"; done
    } > "$args_file"
    echo "Wrote $args_file"
fi

"$vrpathreg" adddriver "$driver_dir"
echo "Registered $driver_dir. Restart SteamVR to load it; then run ./scripts/run_nir_hand_viewer.sh."
