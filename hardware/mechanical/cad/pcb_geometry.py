"""Read the mechanical facts of the board from the KiCad file (read only). Writes ../reference/pcb_geometry.json.

Run with KiCad's own Python. Output axes in mm: origin at the lower left board corner seen from the top,
x right, y up, z = 0 at the underside. This is the frame of the enclosure.
"""
import hashlib
import json
from pathlib import Path

import pcbnew

HERE = Path(__file__).resolve().parent
src = HERE.parents[1] / "kicad/eeg_afe8.kicad_pcb"
board = pcbnew.LoadBoard(str(src))
mm = pcbnew.ToMM
pts = [p for d in board.GetDrawings() if d.GetLayerName() == "Edge.Cuts" for p in (d.GetStart(), d.GetEnd())]
x0, x1 = min(mm(p.x) for p in pts), max(mm(p.x) for p in pts)
y0, y1 = min(mm(p.y) for p in pts), max(mm(p.y) for p in pts)
at = lambda p: [round(mm(p.x) - x0, 3), round(y1 - mm(p.y), 3)]
parts, holes = {}, {}
for f in board.GetFootprints():
    ref = f.GetReference()
    if ref.startswith("H"):
        holes[ref] = at(f.GetPosition()) + [round(mm(list(f.Pads())[0].GetDrillSize().x), 2)]
    elif ref in ("J1", "J2", "J3", "S1", "D4", "U1", "U4", "TP1"):
        parts[ref] = dict(pos=at(f.GetPosition()), rotation=f.GetOrientationDegrees(), value=f.GetValue())
out = dict(source="hardware/kicad/eeg_afe8.kicad_pcb", sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
           size=[round(x1 - x0, 3), round(y1 - y0, 3)], thickness=mm(board.GetDesignSettings().GetBoardThickness()),
           kicad_origin=[round(x0, 3), round(y1, 3)], holes=holes, parts=parts)
(HERE.parent / "reference/pcb_geometry.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
