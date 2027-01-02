"""Checks, fabrication files and pictures for eeg_afe8, from the saved board. Run: uv run python hardware/kicad/export_pcb.py

Nothing here places an order. Research prototype. Not a medical device. Not evaluated for safety on people.
"""
import csv
import re
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HW, NAME, CLI = HERE.parent, "eeg_afe8", "/usr/local/bin/kicad-cli"
KIPY = "/Applications/KiCad10.0.7.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3"
MODELS = Path("/Applications/KiCad10.0.7.app/Contents/SharedSupport/3dmodels")
SCH, PCB = str(HERE / f"{NAME}.kicad_sch"), str(HERE / f"{NAME}.kicad_pcb")
GER, REN, REP = HW / "gerbers", HW / "renders", HW / "reports"
CU = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
LABEL = "Research prototype. Not a medical device. Not evaluated for safety on people."


def run(*cmd, ok=(0,)):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode not in ok:
        raise SystemExit(f"{' '.join(cmd[:5])} exit {r.returncode}\n{r.stdout[-800:]}{r.stderr[-800:]}")
    return r


def checks():
    bad = 0
    for name, cmd in (
            ("erc", (CLI, "sch", "erc", "--severity-all", "--exit-code-violations", "-o", str(REP / "erc.rpt"), SCH)),
            ("drc", (CLI, "pcb", "drc", "--severity-all", "--schematic-parity", "--exit-code-violations", "-o",
                     str(REP / "drc.rpt"), PCB)),
            ("check_pcb", (KIPY, str(HERE / "check_pcb.py"))), ("rule_test", (KIPY, str(HERE / "check_pcb.py"), "--rule-test")),
            ("netlist_same", ("uvx", "kicad-skill==0.13.1", "netlist", "same", SCH, PCB, "--json"))):
        r = subprocess.run(cmd, capture_output=True, text=True)
        text = "\n".join(li for li in (r.stdout + r.stderr).splitlines() if "Debug:" not in li and "wxApp" not in li and "swig" not in li
                         and "Fontconfig" not in li)
        if name not in ("erc", "drc"):
            (REP / (f"{name}.json" if name == "netlist_same" else f"{name}.txt")).write_text(text + "\n")
        print(f"{name}: exit {r.returncode}", *re.findall(r"Found \d+ \w+(?: \w+)?|faults: \d+|\"status\": \"\w+\"", text))
        bad += r.returncode != 0
    return bad


def fabrication():
    for f in GER.glob("*"):
        f.unlink()
    layers = ",".join(CU + ["F.Mask", "B.Mask", "F.Paste", "B.Paste", "F.SilkS", "B.SilkS", "Edge.Cuts"])
    run(CLI, "pcb", "export", "gerbers", "--layers", layers, "--subtract-soldermask", "-o", str(GER) + "/", PCB)
    run(CLI, "pcb", "export", "drill", "--excellon-separate-th", "--generate-map", "--map-format", "gerberx2", "-o", str(GER) + "/", PCB)
    with zipfile.ZipFile(GER / f"{NAME}_gerbers.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(f for f in GER.glob("*") if f.suffix != ".zip" and "drl_map" not in f.name):
            z.write(f, f.name)
    raw = GER / "pos.csv"
    run(CLI, "pcb", "export", "pos", "--format", "csv", "--units", "mm", "--exclude-dnp", "-o", str(raw), PCB)
    parts = [r for r in csv.DictReader(raw.open()) if not r["Ref"].startswith("TP")]
    raw.unlink()
    with (GER / f"{NAME}_cpl.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        w.writerows([r["Ref"], r["PosX"] + "mm", r["PosY"] + "mm", r["Side"].capitalize(), f"{float(r['Rot']) % 360:g}"] for r in parts)
    board = {r["Ref"] for r in parts}
    listed, no_lcsc = set(), []
    with (GER / f"{NAME}_bom_jlcpcb.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Comment", "Designator", "Footprint", "LCSC Part #"])
        for r in csv.DictReader((HW / "BOM.csv").open()):
            refs = r["ref"].split()
            if not set(refs) <= board:
                continue  # cell, cable, bare board
            lcsc = r["supplier part number"] if r["supplier"] == "LCSC" else ""
            no_lcsc += [] if lcsc else refs
            listed |= set(refs)
            w.writerow([r["MPN"], ",".join(refs), r["package"], lcsc])
    assert listed == board, listed ^ board
    print(f"gerbers: {len(list(GER.glob('*.g*')))} gerber, {len(list(GER.glob('*.drl')))} drill; CPL and BOM: {len(board)} parts;"
          f" no LCSC number: {no_lcsc}")


def pictures():
    for f in REN.glob("*"):
        f.unlink()
    for name, args in {"top": ["--side", "top"], "bottom": ["--side", "bottom"],
                       "angled": ["--rotate", "-40,0,25", "--perspective", "--zoom", "0.8"]}.items():
        run(CLI, "pcb", "render", *args, "--quality", "high", "--width", "2800", "--height", "2200", "--background", "opaque",
            "-o", str(REN / f"{NAME}_3d_{name}.png"), PCB)
    for i, (name, layers) in enumerate([(la.replace(".", "_"), la) for la in CU] + [
            ("silk_top", "F.SilkS,F.Mask"), ("silk_bottom", "B.SilkS,B.Mask"), ("assembly_top", "F.Fab,F.Courtyard")]):
        pdf = REN / f"{NAME}_{i + 1}_{name}.pdf"
        run(CLI, "pcb", "export", "pdf", "--mode-single", "--scale", "2.5", "--layers", layers + ",Edge.Cuts", "-o", str(pdf), PCB)
        run("pdftoppm", "-r", "300", "-png", "-singlefile", str(pdf), str(pdf.with_suffix("")))
    names = {m for m in re.findall(r'\(model "\$\{KICAD10_3DMODEL_DIR\}/([^"]+)"', Path(PCB).read_text())}
    print("3D models named:", len(names), "missing:", sorted(n for n in names if not (MODELS / n).exists()
                                                              and not (MODELS / n).with_suffix(".wrl").exists()))


if __name__ == "__main__":
    for d in (GER, REN, REP):
        d.mkdir(exist_ok=True)
    print(LABEL)
    faults = checks()
    if "--checks" not in sys.argv:
        fabrication()
        pictures()
    sys.exit(bool(faults))
