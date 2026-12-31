"""Agent F: pads on the board equal the stock KiCad library pads. KiCad's python."""
import sys, os, pcbnew
b = pcbnew.LoadBoard(sys.argv[1]); L = '/Applications/KiCad10.0.7.app/Contents/SharedSupport/footprints'; n = bad = 0; miss = set()
key = lambda f, o: sorted((p.GetNumber(), round((p.GetFPRelativePosition()).x / 1e4), round(p.GetFPRelativePosition().y / 1e4), p.GetSize().x // 1000, p.GetSize().y // 1000, p.GetDrillSize().x // 1000, p.GetShape()) for p in f.Pads())
for f in b.GetFootprints():
    lib, name = f.GetFPID().GetLibNickname().c_str() if hasattr(f.GetFPID().GetLibNickname(), 'c_str') else str(f.GetFPID().GetLibNickname()), str(f.GetFPID().GetLibItemName())
    d = f'{L}/{lib}.pretty'
    if not os.path.isdir(d): miss.add(f.GetFPIDAsString()); continue
    g = pcbnew.FootprintLoad(d, name); n += 1
    if key(f, 0) != key(g, 0): bad += 1; print('differs', f.GetReference(), f.GetFPIDAsString())
print(n, 'footprints compared,', bad, 'differ; not stock:', miss)
