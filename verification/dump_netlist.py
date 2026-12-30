"""Print every part of a kicadxml netlist with its value, MPN, footprint and pin:net list."""
import sys, xml.etree.ElementTree as ET
t = ET.parse(sys.argv[1])
pins = {}
for n in t.iter("net"):
    for x in n.iter("node"):
        pins.setdefault(x.get("ref"), []).append((x.get("pin"), x.get("pinfunction") or "", n.get("name")))
for c in t.iter("comp"):
    r = c.get("ref")
    f = {k.get("name"): k.text for k in c.iter("field")}
    p = sorted(pins.get(r, []), key=lambda a: (len(a[0]), a[0]))
    print(r, "|", c.findtext("value"), "|", f.get("MPN"), "|", c.findtext("footprint"), "|", "; ".join(f"{a}({b})={d}" for a, b, d in p))
