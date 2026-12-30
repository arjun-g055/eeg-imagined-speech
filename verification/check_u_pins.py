"""Check IC pins in a kicadxml netlist against datasheet pin tables typed here independently (SBAS499C p.6-7, SNVSAF7C p.3,
SBVS338H p.4, SLVSBQ8E p.3, AO3401A p.1, MDBT50Q ver.K p.16-19). Usage: check_u_pins.py netlist.xml"""
import re, sys, xml.etree.ElementTree as ET
t = ET.parse(sys.argv[1])
got = {(x.get("ref"), x.get("pin")): (re.sub(r"_[^_]*$", "", x.get("pinfunction") or ""), n.get("name").split("/")[-1]) for n in t.iter("net") for x in n.iter("node")}
exp = {}
def add(ref, name, pins, net):
    for p in str(pins).split(): exp[ref, p] = (name, net)
NC = "unconnected"
E = "F7 FC5 T7 CP5 Fz Cz FC6 CP6".split()
for i in range(8):
    add("U1", f"IN{i+1}N", 15 - 2 * i, "REF_IN"); add("U1", f"IN{i+1}P", 16 - 2 * i, f"IN{i+1}_{E[i]}")
for a in (("AVDD", "19 21 22 56 59", "+2V5"), ("AVDD1", 54, "+2V5"), ("AVSS", "20 23 32 57 58", "-2V5"), ("AVSS1", 53, "-2V5"),
          ("BIASIN", 62, "BIASOUT"), ("BIASINV", 61, "BIASINV"), ("BIASOUT", 63, "BIASOUT"), ("BIASREF", 60, "GND"), ("CS", 39, "nCS"),
          ("CLK", 37, "ADC_CLK"), ("CLKSEL", 52, "CLKSEL"), ("DAISY_IN", 41, "GND"), ("DGND", "33 49 51", "GND"), ("DIN", 34, "ADC_DIN"),
          ("DOUT", 43, "ADC_DOUT"), ("DRDY", 47, "nDRDY"), ("DVDD", "48 50", "+3V0"), ("GPIO1", 42, "GPIO1"), ("GPIO2", 44, "GPIO2"),
          ("GPIO3", 45, "GPIO3"), ("GPIO4", 46, "GPIO4"), ("NC", "27 29", NC), ("RESERVED", 64, NC), ("RESET", 36, "nRST_ADC"),
          ("RESV1", 31, "GND"), ("SCLK", 40, "ADC_SCLK"), ("SRB1", 17, "REF_IN"), ("SRB2", 18, NC), ("START", 38, "START"),
          ("PWDN", 35, "nPWDN"), ("VCAP1", 28, "VCAP1"), ("VCAP2", 30, "VCAP2"), ("VCAP3", 55, "VCAP3"), ("VCAP4", 26, "VCAP4"),
          ("VREFN", 25, "-2V5"), ("VREFP", 24, "VREFP")): add("U1", *a)
for a in (("PGOOD", 1, "GND"), ("FB+", 2, "FB_POS"), ("VIN", 3, "+BATT"), ("GND", 4, "GND"), ("CP", 5, "VNEG_CP"), ("OUT-", 6, "VNEG_RAW"),
          ("FB-", 7, "FB_NEG"), ("EN-", 8, "+BATT"), ("C-", 9, "CFLY_B"), ("C+", 10, "CFLY_A"), ("OUT+", 11, "VPOS_RAW"), ("EN+", 12, "+BATT"),
          ("PAD", 13, "GND")): add("U2", *a)
for a in (("IN", 1, "+BATT"), ("GND", 2, "GND"), ("EN", 3, "VPOS_RAW"), ("NC", 4, NC), ("OUT", 5, "+3V0")): add("U3", *a)
for a in (("G", 1, "Q1_G"), ("S", 2, "VBAT_P"), ("D", 3, "VBAT_F")): add("Q1", *a)
for d, n in (("D1", "BIAS CP6 Cz FC6"), ("D2", "Fz CP5 FC5 T7"), ("D3", "F7 REF - -")):
    for k, (pin, e) in enumerate(zip((1, 2, 4, 5), n.split())): add(d, f"IO{k+1}", pin, NC if e == "-" else "ELEC_" + e)
    add(d, "GND", 3, "GND"); add(d, "NC", 6, NC)
M = """GND GND P1.10 P1.11 P1.12 P1.13 P1.14 P1.15 P0.03 P0.29 P0.02 P0.31 P0.28 P0.30 GND P0.27 P0.00 P0.01 P0.26 P0.04 P0.05 P0.06 P0.07 P0.08
P1.08 P1.09 P0.11 VDD P0.12 VDDH DCCH VBUS GND D- D+ P0.14 P0.13 P0.16 P0.15 P0.18 P0.17 P0.19 P0.21 P0.20 P0.23 P0.22 P1.00 P0.24 P0.25 P1.02
SWDIO P0.09 SWDCLK P0.10 GND P1.04 P1.06 P1.07 P1.05 P1.03 P1.01""".split()
use = dict(VDD="+3V0", VDDH="+3V0", VBUS="GND", GND="GND", SWDIO="SWDIO", SWDCLK="SWDCLK") | {"P0.30": "VBAT_SENSE", "P0.27": "nDRDY",
     "P0.26": "SPI_MISO", "P0.04": "SPI_SCK", "P0.06": "nCS", "P0.07": "START", "P0.08": "nRST_ADC", "P1.08": "nPWDN", "P1.09": "SPI_MOSI",
     "P0.13": "LED", "P0.18": "nRESET"}
assert len(M) == 61
for i, n in enumerate(M): add("U4", n, i + 1, use.get(n, NC))
refs = {r for r, _ in exp}; bad = 0
for k in sorted(set(exp) | {g for g in got if g[0] in refs}):
    g, e = got.get(k), exp.get(k)
    name = g and re.sub(r"[~{}]", "", g[0])
    if not g or not e or name != e[0] or not (g[1] == e[1] or (e[1] == NC and g[1].startswith(NC))): bad += 1; print("DIFF", k, "netlist", g, "datasheet", e)
for r in sorted(refs): print(r, sum(1 for a in exp if a[0] == r), "pins checked")
print(len(exp), "pins,", bad, "differences"); sys.exit(bool(bad))
