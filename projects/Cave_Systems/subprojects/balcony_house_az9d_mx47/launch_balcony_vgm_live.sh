#!/usr/bin/env bash
# Balcony House az9d-mx47 — Godot 4.7.1 native C++20 VGM2 live walkthrough launcher.
# Keys: 1-5 vistas | M audit mode (0 tactile / 1 raw 1500 nm SWIR / 2 provenance) | P synth mask
#       [/] detail strength | F lamp | L sun preset | WASD+Mouse+QE+Scroll | H HUD
set -euo pipefail
GODOT_BIN="${GODOT_BIN:-$(command -v godot4 || command -v godot || echo "$HOME/.local/bin/godot")}"
PROJ_DIR="${1:-/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/balcony_house_az9d_mx47/godot_balcony_vgm_live}"
mkdir -p /tmp/godot_data /tmp/godot_cfg /tmp/godot_cache
export XDG_DATA_HOME=/tmp/godot_data
export XDG_CONFIG_HOME=/tmp/godot_cfg
export XDG_CACHE_HOME=/tmp/godot_cache
shift || true
exec "$GODOT_BIN" --path "$PROJ_DIR" "$@"
