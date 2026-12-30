"""Compare KiCad's exported netlist with expected_netlist.csv, pin by pin, and symbol pins with footprint pads.

Run: uv run python hardware/kicad/check_netlist.py [netlist.xml]   (exports the netlist itself when no file is given)
expected_netlist.csv was typed from the datasheets before the schematic was drawn.
"""
import csv
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOOTPRINTS = Path("/Applications/KiCad10.0.7.app/Contents/SharedSupport/footprints")
# Pin names KiCad's stock symbols spell differently from the datasheet. Passives and test points have no names to compare.
ALIAS = {("U2", "9"): "C-", ("U2", "10"): "C+", ("U3", "4"): "NC", ("S1", "1"): "A", ("S1", "2"): "B", ("S1", "3"): "C",
         ("J3", "2"): "SWDIO/TMS", ("J3", "4"): "SWCLK/TCK", ("J3", "6"): "SWO/TDO", ("J3", "8"): "NC/TDI"}  # fmt: skip


def expected():
    return {(r["ref"], r["pin"]): (r["pin_name"], r["net"]) for r in csv.DictReader(open(HERE / "expected_netlist.csv"))}


def compare(exp, root):
    """Return a list of faults."""
    names = {(p.get("part"), q.get("num")): q.get("name") for p in root.iter("libpart") for q in p.iter("pin")}
    parts = {c.get("ref"): c for c in root.iter("comp")}
    drawn, bad = {}, []
    for net in root.iter("net"):
        name = net.get("name")
        for n in net.iter("node"):
            drawn[n.get("ref"), n.get("pin")] = name if name.startswith("unconnected-") else name.rsplit("/", 1)[-1]
    bad += [f"missing pin {k}" for k in exp.keys() - drawn.keys()] + [f"extra pin {k}" for k in drawn.keys() - exp.keys()]
    bad += [f"part list differs: {sorted({r for r, _ in exp} ^ parts.keys())}"] if {r for r, _ in exp} != parts.keys() else []
    for key in exp.keys() & drawn.keys():
        name, net = exp[key]
        got = drawn[key]
        if (got.startswith("unconnected-") if net == "NC" else got == net) is False:
            bad.append(f"{key}: expected net {net}, drawn {got}")
        symbol = (names.get((parts[key[0]].find("libsource").get("part"), key[1])) or "").replace("~{", "").replace("}", "")
        if not name.isdigit() and symbol != ALIAS.get(key, name):
            bad.append(f"{key}: datasheet pin {name}, symbol pin {symbol!r}")
    for ref, comp in parts.items():
        lib, name = comp.findtext("footprint").split(":")
        pads = set(re.findall(r'\(pad "([^"]+)"', (FOOTPRINTS / f"{lib}.pretty/{name}.kicad_mod").read_text()))
        pins = {p for r, p in exp if r == ref}
        if pads != pins:
            bad.append(f"{ref}: footprint pads and pins differ: {sorted(pads ^ pins)}")
        for field in ("MPN", "Manufacturer"):
            if not any(f.get("name") == field and f.text for f in comp.iter("field")):
                bad.append(f"{ref}: field {field} is empty")
        if not comp.findtext("datasheet"):
            bad.append(f"{ref}: field Datasheet is empty")
    return bad


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = sys.argv[1] if len(sys.argv) > 1 else f"{tmp}/net.xml"
        if len(sys.argv) == 1:
            subprocess.run(["kicad-cli", "sch", "export", "netlist", "--format", "kicadxml", "-o", path,
                            str(HERE / "eeg_afe8.kicad_sch")], check=True, capture_output=True)  # fmt: skip
        root = ET.parse(path).getroot()
    exp = expected()
    faults = compare(exp, root)
    swapped = dict(exp)                                  # self-test: swapping two pins must be caught
    a, b = ("U1", "63"), ("U1", "61")
    swapped[a], swapped[b] = (exp[a][0], exp[b][1]), (exp[b][0], exp[a][1])
    assert len(compare(swapped, root)) == len(faults) + 2, "the checker missed a swapped pin"
    print("\n".join(faults))
    print(f"{len(exp)} pins, {len({r for r, _ in exp})} parts, {len({n for _, n in exp.values()} - {'NC'})} nets: {len(faults)} fault(s)")
    return bool(faults)


if __name__ == "__main__":
    sys.exit(main())
