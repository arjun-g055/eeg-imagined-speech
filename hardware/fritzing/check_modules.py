"""Compare the module-level Fritzing sketch with the KiCad netlist, and prove that Fritzing opens the file.

Run: uv run --with fritzing-mcp==0.1.1 python hardware/fritzing/check_modules.py
Exit code 0 only if every check passes.
"""
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
NAME = "eeg_afe8_modules"
FZZ = HERE / f"{NAME}.fzz"
NETLIST = HERE.parent / "kicad" / "expected_netlist.csv"
FRITZING = Path("/Applications/Fritzing.app/Contents/MacOS/Fritzing")
LABEL = ("Module-level wiring picture. The KiCad schematic is authoritative.",
         "Research prototype. Not a medical device. Not evaluated for safety on people.")


def refs(prefix, *spans):
    return {f"{prefix}{n}" for a, b in spans for n in range(a, b + 1)}


# Which parts of the schematic each module stands for. Written by hand from the schematic, not from the sketch.
MODULES = {
    "ELECTRODES": {"J2"},
    "PROTECTION": refs("D", (1, 3)) | refs("R", (11, 21)) | refs("C", (21, 28)),
    "ADC": {"U1", "C12", "TP10", "TP11"} | refs("R", (10, 10), (22, 30), (33, 33), (36, 37)) | refs("C", (31, 47)),
    "RADIO": {"U4", "J3", "D4", "C11", "C48", "C49"} | refs("R", (8, 9), (31, 32), (34, 35)),
    "BATTERY": {"J1", "F1", "Q1", "R1", "S1"},
    "POWER": {"U2", "U3", "D5"} | refs("R", (2, 7)) | refs("C", (1, 10)) | refs("TP", (1, 9)),
}
# (module, net) pairs that the netlist has and the sketch leaves out on purpose.
OMITTED = {("ELECTRODES", "GND"): "J2 pin MP: the connector's two solder tabs. Not a cable contact; drawn as a "
                                  "wire it would look like an eleventh electrode line."}


def netlist_nets():
    """Return {net: modules it reaches} for nets that join two or more modules, and J2's pin order."""
    owner = {ref: m for m, rs in MODULES.items() for ref in rs}
    assert len(owner) == sum(map(len, MODULES.values())), "a part is in two modules"
    nets, seen, j2 = defaultdict(set), set(), {}
    for row in csv.DictReader(NETLIST.open()):
        seen.add(row["ref"])
        if row["net"] != "NC":
            nets[row["net"]].add(owner[row["ref"]])      # KeyError: a part that no module covers
        if row["ref"] == "J2":
            j2[row["pin"]] = row["net"]
    assert seen == set(owner), f"parts not in the netlist: {set(owner) - seen}"
    return {n: ms for n, ms in nets.items() if len(ms) > 1}, j2


def read_fzz():
    """Return the native file's pin names, bus groups, direct wire links and all of its problems found on reading."""
    with zipfile.ZipFile(FZZ) as z:
        assert z.testzip() is None
        sketch = ET.fromstring(z.read(f"{NAME}.fz"))
        fzps = {n: ET.fromstring(z.read(n)) for n in z.namelist() if n.endswith(".fzp")}
        files = set(z.namelist())
    parts = {}
    for name, root in fzps.items():
        for layer in root.iter("layers"):
            assert "svg." + layer.get("image").replace("/", ".") in files, f"{name}: picture not bundled"
        parts[root.get("moduleId")] = root
    names, links, titles, wires = {}, [], {}, 0
    for inst in sketch.iter("instance"):
        idx, mid = inst.get("modelIndex"), inst.get("moduleIdRef")
        titles[idx] = inst.findtext("title")
        if mid == "WireModuleID":
            wires += 1
            links.append(((idx, "connector0"), (idx, "connector1")))
        else:
            for c in parts[mid].iter("connector"):       # KeyError: a custom part that is not bundled
                names[(idx, c.get("id"))] = c.get("name")
            for bus in parts[mid].iter("bus"):
                m = [(idx, x.get("connectorId")) for x in bus.iter("nodeMember")]
                links += list(zip(m, m[1:]))
        for c in inst.findall("./views/breadboardView/connectors/connector"):
            for o in c.iter("connect"):
                links.append(((idx, c.get("connectorId")), (o.get("modelIndex"), o.get("connectorId"))))
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            a = parent[a]
        return a

    for a, b in links:
        parent[find(a)] = find(b)
    groups = defaultdict(set)
    for (idx, con), net in names.items():
        groups[find((idx, con))].add((titles[idx], con, net))
    return groups.values(), wires


def server_groups(pin_net):
    """The same groups as reported by the fritzing server's show_sketch."""
    os.environ.update(FRITZING_EXE=str(FRITZING), FRITZING_PARTS=str(FRITZING.parent / "fritzing-parts"),
                      FRITZING_SKETCHES=str(HERE), FZGEN_GENERATED=str(HERE / "parts"))
    from fritzing_mcp import server
    text = server.show_sketch(NAME)
    ids = {}
    for (title, con), net in pin_net.items():
        ids[f"{title}.{con}"] = ids[f"{title}.{net}"] = (title, net)
    out = set()
    for line in text.split("Nets (", 1)[1].splitlines()[1:]:
        if m := re.fullmatch(r"  (\S+(?: \+ \S+)*)   \[.*\].*", line):
            out.add(frozenset(ids[p] for p in m[1].split(" + ")))
    warnings = []
    for line in text.partition("WARNINGS:")[2].splitlines():
        # A module's pins on one net are joined inside the module; the server calls that "shorted".
        same = re.match(r"  \S+ is shorted: (.+?) are on the same", line)
        if line.strip() and not (same and len({ids[p][1] for p in same[1].split(", ")}) == 1):
            warnings.append(line.strip())
    if "TIDINESS" in text and "WARNINGS:" not in text:
        warnings.append(text.partition("TIDINESS")[2])
    return out, warnings


def fritzing_opens():
    """Let the installed Fritzing load a copy of the .fzz and export it; return the exported breadboard picture."""
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(FZZ, d)
        run = subprocess.run([str(FRITZING), "-svg", d], capture_output=True, text=True, timeout=180)
        svg = Path(d) / f"{NAME}_breadboard.svg"
        return run.returncode, svg.read_text() if svg.exists() else ""


def main():
    problems = []
    expected, j2 = netlist_nets()
    groups, wires = read_fzz()
    drawn, pin_net = defaultdict(set), {}
    for g in groups:
        nets = {net for _, _, net in g}
        if nets == {"unused"}:
            continue
        if len(nets) != 1:
            problems.append(f"different nets joined: {sorted(g)}")
        modules = {t for t, _, _ in g}
        if len(modules) < 2:
            problems.append(f"not connected: {sorted(g)}")
        for net in nets:
            if net in drawn:
                problems.append(f"{net} is split into separate groups")
            drawn[net] |= modules
        pin_net.update({(t, c): net for t, c, net in g})
    have = {(m, n) for n, ms in drawn.items() for m in ms}
    want = {(m, n) for n, ms in expected.items() for m in ms}
    problems += [f"in the sketch, not in the netlist: {x}" for x in sorted(have - want)]
    problems += [f"in the netlist, not in the sketch: {x}" for x in sorted(want - have - set(OMITTED))]
    problems += [f"listed as omitted but drawn or not real: {x}" for x in OMITTED if x in have or x not in want]
    problems += [f"J2 pin {k} is {j2[str(k)]} in the netlist" for k in range(1, 11)
                 if pin_net.get(("ELECTRODES", f"connector{k - 1}")) != j2[str(k)]]

    reported, warnings = server_groups(pin_net)
    from_file = {frozenset((t, net) for t, _, net in g) for g in groups if {n for *_, n in g} != {"unused"}}
    if reported != from_file:
        problems.append(f"show_sketch and the .fzz disagree: {reported ^ from_file}")
    problems += [f"server warning: {w}" for w in warnings]

    code, svg = fritzing_opens()
    missing = [s for s in (*LABEL, *expected) if f">{s}<" not in svg and not re.search(rf">\d+  ?{re.escape(s)}<", svg)]
    if code or not svg or missing:
        problems.append(f"Fritzing export: exit code {code}, {len(svg)} bytes, text missing: {missing}")

    print(f"netlist: {len(expected)} inter-module nets, {len(want)} module-net pairs")
    print(f"sketch:  {len(drawn)} inter-module nets, {len(have)} module-net pairs, {wires} wires")
    print(f"show_sketch: {len(reported)} nets")
    for pair, why in OMITTED.items():
        print(f"omitted on purpose: {pair}: {why}")
    print(f"Fritzing loaded the .fzz and exported {len(svg)} bytes (exit code {code})")
    print("\n".join(["FAIL", *problems]) if problems else "PASS")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
