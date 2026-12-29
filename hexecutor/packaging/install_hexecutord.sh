#!/usr/bin/env bash
# Install/bundle hexecutord and the XRService broker shim library.
#
# Usage:
#   hexecutor/packaging/install_hexecutord.sh [INSTALL_DIR]
#
# Default INSTALL_DIR is /home/steamos/hexecutor-broker (on Frame)
# or ./dist (if running locally).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"

DEFAULT_DIR="/home/steamos/hexecutor-broker"
if [[ ! -d "/home/steamos" ]]; then
    DEFAULT_DIR="$REPO_ROOT/dist"
fi
INSTALL_DIR="${1:-$DEFAULT_DIR}"

echo "[hexecutor-install] Target install prefix: $INSTALL_DIR"

mkdir -p "$INSTALL_DIR/bin" "$INSTALL_DIR/lib" "$INSTALL_DIR/include" "$INSTALL_DIR/systemd"

# Copy binaries
if [[ -f "$BUILD_DIR/bin/hexecutord" ]]; then
    cp -f "$BUILD_DIR/bin/hexecutord" "$INSTALL_DIR/bin/"
elif [[ -f "$BUILD_DIR/hexecutord" ]]; then
    cp -f "$BUILD_DIR/hexecutord" "$INSTALL_DIR/bin/"
else
    echo "Warning: hexecutord binary not found in $BUILD_DIR. Run cmake --build build first." >&2
fi

# Copy shim library
SHIM_LIB="$(find "$BUILD_DIR" -name "libxrservice_broker_shim.so" -o -name "libxrservice_broker_shim.dylib" | head -n 1 || true)"
if [[ -n "$SHIM_LIB" && -f "$SHIM_LIB" ]]; then
    cp -f "$SHIM_LIB" "$INSTALL_DIR/lib/"
    echo "[hexecutor-install] Bundled shim: $(basename "$SHIM_LIB")"
else
    echo "Warning: libxrservice_broker_shim not found in $BUILD_DIR. Run cmake --build build first." >&2
fi

# Copy C header for direct patching/linking
cp -f "$SCRIPT_DIR/../include/hexecutor/xrservice_broker_shim.h" "$INSTALL_DIR/include/"

# Copy launcher script
cp -f "$SCRIPT_DIR/run_hexecutord.sh" "$INSTALL_DIR/bin/"
chmod +x "$INSTALL_DIR/bin/run_hexecutord.sh" "$INSTALL_DIR/bin/hexecutord" 2>/dev/null || true

# Detect the active XRService systemd unit (on Steam Frame, XRService is commonly
# launched from the user's steamvr.service rather than a standalone xrservice.service)
# and preserve any existing LD_PRELOAD entries (such as other apps' camera hooks).
SHIM_SO="$INSTALL_DIR/lib/libxrservice_broker_shim.so"
UNIT_SCOPE="system"
UNIT_NAME="xrservice.service"
DROPIN_DIR="/etc/systemd/system/xrservice.service.d"
EXISTING_PRELOAD=""

if command -v systemctl >/dev/null 2>&1; then
    if systemctl --user cat steamvr.service >/dev/null 2>&1 && \
       ! systemctl cat xrservice.service >/dev/null 2>&1; then
        UNIT_SCOPE="user"
        UNIT_NAME="steamvr.service"
        DROPIN_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/steamvr.service.d"
        EXISTING_PRELOAD="$(systemctl --user show -p Environment --value steamvr.service 2>/dev/null \
            | tr ' ' '\n' | sed -n 's/^LD_PRELOAD=//p' | tail -n 1 || true)"
    elif systemctl cat xrservice.service >/dev/null 2>&1; then
        EXISTING_PRELOAD="$(systemctl show -p Environment --value xrservice.service 2>/dev/null \
            | tr ' ' '\n' | sed -n 's/^LD_PRELOAD=//p' | tail -n 1 || true)"
    fi
fi

MERGED_PRELOAD="$SHIM_SO"
if [[ -n "$EXISTING_PRELOAD" ]]; then
    case ":$EXISTING_PRELOAD:" in
        *":$SHIM_SO:"*) MERGED_PRELOAD="$EXISTING_PRELOAD" ;;
        *) MERGED_PRELOAD="$EXISTING_PRELOAD:$SHIM_SO" ;;
    esac
fi

# Generate systemd drop-in override (preserving existing LD_PRELOAD entries if present)
cat <<EOF > "$INSTALL_DIR/systemd/10-xrservice-broker.conf"
[Service]
Environment="LD_PRELOAD=$MERGED_PRELOAD"
Environment="HEXECUTORD_SOCKET=${HEXECUTORD_SOCKET:-/run/hexecutor/hexecutord.sock}"
EOF

echo "[hexecutor-install] Installation complete in $INSTALL_DIR"
echo ""
if [[ "$UNIT_SCOPE" == "user" ]]; then
    echo "Detected user unit $UNIT_NAME. To enable the shim via systemd drop-in:"
    echo "  mkdir -p \"$DROPIN_DIR\""
    echo "  cp \"$INSTALL_DIR/systemd/10-xrservice-broker.conf\" \"$DROPIN_DIR/\""
    echo "  systemctl --user daemon-reload"
    echo "  systemctl --user restart $UNIT_NAME"
else
    echo "To enable the shim via systemd drop-in (verify whether your headset uses"
    echo "xrservice.service or the user steamvr.service, and preserve any existing LD_PRELOAD):"
    echo "  sudo mkdir -p \"$DROPIN_DIR\""
    echo "  sudo cp \"$INSTALL_DIR/systemd/10-xrservice-broker.conf\" \"$DROPIN_DIR/\""
    echo "  sudo systemctl daemon-reload"
    echo "  sudo systemctl restart $UNIT_NAME"
fi
echo ""
echo "Or run XRService manually while preserving any existing LD_PRELOAD:"
echo "  LD_PRELOAD=\"\${LD_PRELOAD:+\$LD_PRELOAD:}$SHIM_SO\" XRService"
