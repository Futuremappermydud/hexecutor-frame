#!/usr/bin/env bash
# One-command fetch + convert for the MIT-licensed WebXR generic-hand .glb meshes
# (immersive-web/webxr-input-profiles) into FRHMESH1 hand_{left,right}.hmesh binaries.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"

default_out="$repo_root/depth-runtime/models/hand-mesh"
if [[ -d /home/steamos/nirhands-skel/run ]]; then
    default_out="${FRAME_NIR_HAND_MESH_DIR:-${FRAME_NIR_MANO_DIR:-/home/steamos/nirhands-skel/run/mano}}"
fi

out_dir="$default_out"
extra_args=()
while (($# > 0)); do
    case "$1" in
        --source|--subdiv)
            extra_args+=("$1" "${2:?missing value for $1}")
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [OUTPUT_DIR] [--source webxr|babylon] [--subdiv 0|1]"
            echo "Default OUTPUT_DIR: $default_out"
            exit 0
            ;;
        -*)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
        *)
            out_dir="$1"
            shift
            ;;
    esac
done

python3 "$repo_root/samples/hand-tracking/tools/export_glb_hand.py" \
    --fetch \
    --output-dir "$out_dir" \
    ${extra_args[@]+"${extra_args[@]}"}
