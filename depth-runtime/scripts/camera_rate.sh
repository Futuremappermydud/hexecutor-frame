#!/usr/bin/env bash
# Switch Frame's tracking cameras AND frame_nir_hands SteamVR driver between normal 30 Hz
# (alternating scene + controller frames) and fast continuous mode (45 / 60 / 90 Hz; no controller tracking).
#
# Usage:
#   camera_rate.sh 90 [--no-restart|--xrservice-only|--steamvr]   # 90 Hz continuous + driver fast-motion settings
#   camera_rate.sh 60 [--no-restart|--xrservice-only|--steamvr]   # 60 Hz continuous
#   camera_rate.sh 45 [--no-restart|--xrservice-only|--steamvr]   # 45 Hz continuous
#   camera_rate.sh 30 [--no-restart|--xrservice-only|--steamvr]   # normal 30 Hz (controllers work again)
#   camera_rate.sh off [...]                                      # alias for 30
#   camera_rate.sh status                                         # show current camera & driver settings
#
# Default restart mode: --steamvr (restarts SteamVR so both XRService AND driver_frame_nir_hands reload).
# Use --xrservice-only to only restart XRService, or --no-restart to edit config files without restarting.
set -euo pipefail

XRS_FILE="$HOME/.config/openvr/config/cv/xrservice/XRServiceSettings.json"
XRS_BACKUP="$HOME/.config/frame-nir-hands/XRServiceSettings.before-rate.json"
ARGS_FILE="${FRAME_NIR_DRIVER_ARGS:-$HOME/.config/frame-nir-hands/driver.args}"
ARGS_BACKUP="$HOME/.config/frame-nir-hands/driver.args.before-rate.bak"
LOGS="$HOME/.local/share/Steam/logs"

cmd="${1:-status}"
restart_mode="steamvr"
for a in "${@:2}"; do
    case "$a" in
        --no-restart) restart_mode="none" ;;
        --xrservice-only) restart_mode="xrservice" ;;
        --steamvr) restart_mode="steamvr" ;;
        *) echo "unknown option: $a" >&2; exit 2 ;;
    esac
done

latest_xrs_log() { ls -t "$LOGS"/XRService-*.log 2>/dev/null | head -1 || true; }

show_status() {
    echo "== XRServiceSettings ($XRS_FILE):"
    python3 - "$XRS_FILE" <<'PY'
import json, sys, os
p = sys.argv[1]
if not os.path.exists(p):
    print("   (file missing)")
    sys.exit(0)
d = json.load(open(p))
t = d.get("captureSessionSettings", {}).get("trackingCameras", {})
sm = t.get("streamingMode")
fm = t.get("slamFrameFPSMode")
fps_map = {2: "45 Hz", 3: "60 Hz", 4: "90 Hz"}
if sm == 0:
    print(f"   mode: continuous SLAM-only ({fps_map.get(fm, f'slamFrameFPSMode={fm}')}) [controllers disabled]")
else:
    print("   mode: normal 30 Hz alternating [controllers enabled]")
PY
    echo "== Driver args ($ARGS_FILE):"
    if [ -f "$ARGS_FILE" ]; then
        grep -E '^(--prefer-fresh-pairs|--filter-preset|--motion-mode|--interp-)' "$ARGS_FILE" | sed 's/^/   /' || echo "   (defaults)"
    else
        echo "   (file missing)"
    fi
    local log
    log="$(latest_xrs_log)"
    echo "== XRService: pid $(pidof XRService || echo 'not running'), log $([ -n "$log" ] && basename "$log" || echo 'none')"
    if [ -n "$log" ]; then
        grep -hE "streamingMode|streaming mode|camera FPS|SLAM.*Hz|Falling back|invalid setting" "$log" 2>/dev/null | tail -4 | sed 's/^/   /' || true
    fi
}

apply_configs() {
    local target="$1"  # 30 | 45 | 60 | 90
    mkdir -p "$(dirname "$XRS_FILE")" "$(dirname "$XRS_BACKUP")"
    [ -f "$XRS_FILE" ] || echo '{}' > "$XRS_FILE"
    [ ! -f "$XRS_BACKUP" ] && cp -p "$XRS_FILE" "$XRS_BACKUP"

    python3 - "$XRS_FILE" "$target" <<'PY'
import json, sys
p, target = sys.argv[1], int(sys.argv[2])
d = json.load(open(p))
if target == 30:
    c = d.get("captureSessionSettings", {})
    t = c.get("trackingCameras", {})
    t.pop("streamingMode", None)
    t.pop("slamFrameFPSMode", None)
    if not t and "trackingCameras" in c:
        c.pop("trackingCameras")
    if not c and "captureSessionSettings" in d:
        d.pop("captureSessionSettings")
else:
    fps_mode = {45: 2, 60: 3, 90: 4}[target]
    c = d.setdefault("captureSessionSettings", {})
    t = c.setdefault("trackingCameras", {})
    t["streamingMode"] = 0         # SLAM only: continuous exposures, no controller frames
    t["slamFrameFPSMode"] = fps_mode
d.get("xrSessionSettings", {}).pop("streamingMode", None)
with open(p, "w") as f:
    json.dump(d, f, indent=4)
    f.write("\n")
PY

    if [ -f "$ARGS_FILE" ]; then
        [ ! -f "$ARGS_BACKUP" ] && cp -p "$ARGS_FILE" "$ARGS_BACKUP"
        python3 - "$ARGS_FILE" "$target" <<'PY'
import sys
p, target = sys.argv[1], int(sys.argv[2])
lines = open(p).read().splitlines()

# Remove previous rate-managed flags so updates are idempotent.
managed_prefixes = ("--prefer-fresh-pairs", "--filter-preset ")
out = [ln for ln in lines if not any(ln.strip().startswith(pref) or ln.strip() == pref.strip() for pref in managed_prefixes)]

if target > 30:
    out.append("--prefer-fresh-pairs")
    out.append("--filter-preset fmm")
else:
    out.append("--filter-preset vr")

with open(p, "w") as f:
    f.write("\n".join(out) + "\n")
PY
    fi
}

do_switch() {
    local target="$1"
    if [ "$restart_mode" = "none" ]; then
        apply_configs "$target"
        echo "Updated configs for ${target} Hz (--no-restart: restart SteamVR to apply)."
        show_status
        return
    fi

    if [ "$restart_mode" = "xrservice" ]; then
        local pid
        pid="$(pidof XRService || true)"
        if [ -z "$pid" ]; then
            apply_configs "$target"
            echo "XRService is not running; ${target} Hz will apply when SteamVR starts."
            show_status
            return
        fi
        echo "Stopping XRService (pid $pid) before editing XRServiceSettings.json..."
        kill "$pid"
        for _ in $(seq 1 50); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
        apply_configs "$target"
        echo "Waiting for XRService to restart..."
        for _ in $(seq 1 60); do
            sleep 1
            local now; now="$(pidof XRService || true)"
            if [ -n "$now" ] && [ "$now" != "$pid" ]; then
                echo "XRService is back (pid $now)"
                sleep 3
                show_status
                return
            fi
        done
        echo "XRService did not come back within 60 s; restart SteamVR." >&2
        return 1
    fi

    # Default: restart SteamVR so both XRService and driver_frame_nir_hands reload cleanly.
    echo "Restarting SteamVR to switch cameras + driver to ${target} Hz..."
    systemctl --user stop steamvr.service || true
    for _ in $(seq 1 100); do pidof XRService >/dev/null || break; sleep 0.2; done
    apply_configs "$target"
    systemctl --user start steamvr.service || {
        echo "Could not start steamvr.service; start SteamVR manually." >&2
        return 1
    }
    for _ in $(seq 1 60); do
        sleep 1
        local now; now="$(pidof XRService || true)"
        if [ -n "$now" ]; then
            echo "SteamVR + XRService are back (XRService pid $now)"
            sleep 3
            show_status
            return
        fi
    done
    echo "Timed out waiting for XRService after SteamVR start." >&2
    return 1
}

case "$cmd" in
    90|60|45|30) do_switch "$cmd" ;;
    off|normal) do_switch 30 ;;
    on) do_switch 90 ;;
    status) show_status ;;
    -h|--help|help) sed -n '2,15p' "$0" ;;
    *) echo "Unknown command: $cmd (use 90|60|45|30|off|status)" >&2; exit 2 ;;
esac
