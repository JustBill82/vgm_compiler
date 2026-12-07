#!/usr/bin/env bash
# Convenience launcher for the complete 4-Tier Balcony House (Photo UV-PBR + 142 Trees + 3-Tier LiDAR VGM2).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/launch_balcony_vgm_live.sh" "$SCRIPT_DIR/godot_balcony_vgm_live" "$@"
