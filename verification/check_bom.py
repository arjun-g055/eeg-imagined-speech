"""Compare BOM refs, quantity, value, MPN and footprint with a kicadxml netlist. Usage: check_bom.py netlist.xml"""
import csv, sys, xml.etree.ElementTree as ET
sch = {}
for c in ET.parse(sys.argv[1]).iter("comp"):
    f = {k.get("name"): k.text for k in c.iter("field")}
    sch[c.get("ref")] = (c.findtext("value"), f.get("MPN"), c.findtext("footprint"))
seen, bad = set(), 0
for r in csv.DictReader(open("/Users/arjun/Documents/mitthink/hardware/BOM.csv")):
    refs = [x for x in r["ref"].split() if x in sch]
    if "off board" in r["footprint"] or not refs: continue
    if len(refs) != int(r["qty"]): bad += 1; print("QTY", r["ref"])
    for x in refs:
        seen.add(x)
        if sch[x] != (r["value"], r["MPN"], r["footprint"]): bad += 1; print("DIFF", x, sch[x], r["value"], r["MPN"])
miss = [x for x in sch if x not in seen and not x.startswith("TP")]
print(len(seen), "refs checked,", bad, "differences, missing from BOM:", miss)
sys.exit(bool(bad or miss))
