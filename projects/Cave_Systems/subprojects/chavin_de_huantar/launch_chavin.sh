#!/usr/bin/env bash
# Chavín de Huántar — Explorable Godot 4 Walksim & LiDAR-to-Text Iteration Launcher
set -euo pipefail

SUB_ROOT="/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/chavin_de_huantar"
VENV_PY="/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/.venv/bin/python"
GODOT_BIN="${GODOT_BIN:-/usr/bin/godot}"
WALKSIM_DIR="${SUB_ROOT}/walkthrough/godot_chavin_walksim"
ITER_PY="${SUB_ROOT}/12_lock_manifest_and_lidar_iterator.py"

case "${1:-walksim}" in
  walksim|--walksim)
    echo "[Chavin] Launching Godot 4 Explorable Walksim & Archaeoacoustic Lab..."
    echo "  Controls: WASD+Click | [1-6] Waypoints | [F] Fly/Walk | [C] Cutaway | [L] 900 BCE Sky | [P] Pututu | [N]/[R] LiDAR Notes"
    exec "${GODOT_BIN}" --path "${WALKSIM_DIR}"
    ;;
  --slice|--query|--add-note|--lock)
    exec "${VENV_PY}" "${ITER_PY}" "$@"
    ;;
  -h|--help|help)
    cat <<EOF
Chavín de Huántar — Master Launcher (${0})

Usage:
  ./launch_chavin.sh                                     Launch Godot 4 explorable walksim (default)
  ./launch_chavin.sh --query "Columnas Vigas lintel"     Query primary Chavín FTS5 literature corpus
  ./launch_chavin.sh --slice 141 -58 0 --label "PM W"    Slice unsmoothed 0.10 m raw LiDAR cross-section
  ./launch_chavin.sh --add-note ID X Y Z CAT TITLE TEXT  Add live spatial LiDAR note (press [R] in Godot)
  ./launch_chavin.sh --lock                              Refresh chavin_locked_master_manifest.json
EOF
    ;;
  *)
    echo "Unknown option: $1 (run with --help)" >&2
    exit 1
    ;;
esac
