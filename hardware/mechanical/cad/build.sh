#!/bin/zsh
# Build everything: board geometry, electrode positions, CAD, checks. Then render.py makes the figures.
# Usage: build.sh <work dir>
set -e
cd "$(dirname "$0")"
work=$1; mkdir -p "$work"
kicad=/Applications/KiCad10.0.7.app/Contents
export UV_PYTHON=cpython-3.12-macos-aarch64
"$kicad/Frameworks/Python.framework/Versions/Current/bin/python3" pcb_geometry.py 2>/dev/null
"$kicad/MacOS/kicad-cli" pcb export step --subst-models -f -o "$work/pcb.step" ../../kicad/eeg_afe8.kicad_pcb
"$kicad/MacOS/kicad-cli" pcb export glb --subst-models -f --include-tracks --include-pads --include-zones --include-silkscreen --include-soldermask \
  -o "$work/pcb.glb" ../../kicad/eeg_afe8.kicad_pcb
uv run electrodes.py ../reference/head_reference.stl
uv run vocoder_cad.py "$work"
