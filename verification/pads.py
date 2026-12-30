"""Print pad number, centre and size (mm) for footprints named lib:name. Run with KiCad's own python3."""
import sys, os, pcbnew
base = "/Applications/KiCad10.0.7.app/Contents/SharedSupport/footprints"
for a in sys.argv[1:]:
    lib, name = a.split(":")
    fp = pcbnew.FootprintLoad(os.path.join(base, lib + ".pretty"), name)
    ps = list(fp.Pads())
    print("##", a, len(ps), "pads")
    for p in ps:
        q, s, d = p.GetPosition(), p.GetSize(), p.GetDrillSize()
        print(p.GetNumber() or "-", round(q.x/1e6, 3), round(q.y/1e6, 3), round(s.x/1e6, 3), round(s.y/1e6, 3), "drill %.2f" % (d.x/1e6) if d.x else "", end=" | ")
    print()
