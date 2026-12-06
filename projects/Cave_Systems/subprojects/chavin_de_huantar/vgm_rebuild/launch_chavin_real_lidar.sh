#!/usr/bin/env bash
set -euo pipefail
GODOT_BIN="${GODOT_BIN:-$(command -v godot4 || command -v godot || echo "$HOME/.local/bin/godot")}"
PROJ_DIR="/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/chavin_de_huantar/vgm_rebuild/godot_chavin_real_lidar"
exec "$GODOT_BIN" --path "$PROJ_DIR" "$@"
