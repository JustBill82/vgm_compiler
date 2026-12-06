#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="/home/bill/Documents/Projects/vgm_compiler/projects/lovecraft_cyclopean/godot_walker"
echo "Launching Lovecraft x Godel-Escher Ultra-Cyclopean Walking Simulator..."
echo "Controls: WASD Walk | Shift Sprint | Space Jump | F Fly/Inspect | 1-6 Vistas | H HUD | Esc Mouse"
exec godot --rendering-driver opengl3 --path "${PROJECT_DIR}" "$@"
