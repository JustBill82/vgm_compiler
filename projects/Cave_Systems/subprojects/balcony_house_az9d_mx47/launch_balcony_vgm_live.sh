#!/usr/bin/env bash
# Balcony House az9d-mx47 — Full 4-Tier Godot 4.7.1 Live Walkthrough
# (Tier 0 Single-Photo UV-PBR Cliff + 142 Alpha-Scissor Forma Trees + 3 Nested C++20 VGM2 LiDAR Tiers)
#
# Controls:
#   1-6   Camera vistas (1: Soda Canyon Overlook 4-Tier | 2: Rim | 3: Hero | 4: S Kiva | 5: N Kiva | 6: Crawl)
#   T     Toggle Tier 0 Photo Cliff + 142 Botanical Trees ON/OFF
#   M     LiDAR Audit Mode (0: Tactile Sandstone / 1: Pure 1500 nm SWIR / 2: Provenance)
#   L     Sun Preset (Morning / High Noon / Golden Hour Sunset / Night Torch)
#   [/]   Micro-detail strength | P Synthetic closure mask | F Headlamp | H HUD
#   WASD + Mouse + Q/E + Scroll (Shift fast, Alt slow, Esc release mouse)
set -euo pipefail
GODOT_BIN="${GODOT_BIN:-$(command -v godot4 || command -v godot || echo "$HOME/.local/bin/godot")}"
PROJ_DIR="${1:-/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/balcony_house_az9d_mx47/godot_balcony_vgm_live}"
mkdir -p /tmp/godot_data /tmp/godot_cfg /tmp/godot_cache
export XDG_DATA_HOME=/tmp/godot_data
export XDG_CONFIG_HOME=/tmp/godot_cfg
export XDG_CACHE_HOME=/tmp/godot_cache
shift || true
exec "$GODOT_BIN" --path "$PROJ_DIR" "$@"
