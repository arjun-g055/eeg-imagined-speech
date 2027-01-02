"""Generate the eeg_afe8 schematic. Run: uv run python hardware/kicad/gen_schematic.py

This script is the only writer of eeg_afe8*.kicad_sch: change the drawing here and regenerate, never edit the sheets.
expected_netlist.csv (typed from the datasheets) is the specification; the last step proves the drawing against it.
Research prototype. Not a medical device. Not evaluated for safety on people.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools/kicad-schematic-layout/scripts"))
sys.dont_write_bytecode = True
from schlib import Design  # noqa: E402

LABEL = "Research prototype. Not a medical device. Not evaluated for safety on people."
SITES = ["F7", "FC5", "T7", "CP5", "Fz", "Cz", "FC6", "CP6"]  # MONTAGES[8], channels 1-8
R06, C06 = "Resistor_SMD:R_0603_1608Metric", "Capacitor_SMD:C_0603_1608Metric"
UNI, SAM = "UNI-ROYAL", "Samsung Electro-Mechanics"
LCSC = "https://www.lcsc.com/product-detail/{}.html"
TI = "https://www.ti.com/lit/ds/symlink/{}.pdf"

# kind: (symbol, value, footprint, manufacturer, MPN, LCSC number, datasheet; passives link their LCSC page)
KIND = {
    "R_4R7": ("Device:R", "4.7", R06, "Vishay", "CRCW06034R70FKEA", "C844794"),
    "R_49R9": ("Device:R", "49.9", R06, UNI, "0603WAF499JT5E", "C23185"),
    "R_1K": ("Device:R", "1k", R06, UNI, "0603WAF1001T5E", "C21190"),
    "R_10K": ("Device:R", "10k", R06, UNI, "0603WAF1002T5E", "C25804"),
    "R_100K": ("Device:R", "100k", R06, UNI, "0603WAF1003T5E", "C25803"),
    "R_110K": ("Device:R", "110k", R06, UNI, "0603WAF1103T5E", "C25805"),
    "R_160K": ("Device:R", "160k 1%", R06, UNI, "0603WAF1603T5E", "C22813"),
    "R_390K": ("Device:R", "390k 1%", R06, UNI, "0603WAF3903T5E", "C23150"),
    "R_1M": ("Device:R", "1M", R06, UNI, "0603WAF1004T5E", "C22935"),
    "C_220P": ("Device:C", "220pF C0G", C06, SAM, "CL10C221JB8NNNC", "C27675"),
    "C_10N": ("Device:C", "10nF C0G", C06, "Murata", "GRM1885C1H103JA01D", "C85973"),
    "C_100N": ("Device:C", "100nF", C06, "YAGEO", "CC0603KRX7R9BB104", "C14663"),
    "C_1U": ("Device:C", "1uF", C06, SAM, "CL10A105KA8NNNC", "C5673"),
    "C_2U2": ("Device:C", "2.2uF", C06, SAM, "CL10A225KO8NNNC", "C23630"),
    "C_4U7": ("Device:C", "4.7uF", C06, SAM, "CL10A475KO8NNNC", "C19666"),
    "C_10U": ("Device:C", "10uF", "Capacitor_SMD:C_0805_2012Metric", SAM, "CL21A106KAYNNNE", "C15850"),
    "C_47U": ("Device:C", "47uF", "Capacitor_SMD:C_1206_3216Metric", SAM, "CL31A476MPHNNNE", "C96123"),
    "C_100U": ("Device:C_Polarized", "100uF tantalum", "Capacitor_Tantalum_SMD:CP_EIA-3528-21_Kemet-B", "Kyocera AVX",
               "TAJB107K006RNJ", "C16133", "https://datasheets.kyocera-avx.com/TAJ.pdf"),
    "SCHOTTKY": ("Device:D_Schottky", "BAT60A", "Diode_SMD:D_SOD-323", "Infineon", "BAT60AE6327", "C513277"),
    "ADC": ("Analog_ADC:ADS1299", "ADS1299IPAGR", "Package_QFP:TQFP-64_10x10mm_P0.5mm", "Texas Instruments",
            "ADS1299IPAGR", "C476817", TI.format("ads1299")),
    "ADC4": ("Analog_ADC:ADS1299", "ADS1299-4PAGR", "Package_QFP:TQFP-64_10x10mm_P0.5mm", "Texas Instruments",
             "ADS1299-4PAGR", "C2877187", TI.format("ads1299")),
    "PUMP": ("Regulator_SwitchedCapacitor:LM27762", "LM27762", "Package_SON:WSON-12-1EP_3x2mm_P0.5mm_EP1x2.65",
             "Texas Instruments", "LM27762DSSR", "C473398", TI.format("lm27762")),
    "LDO": ("Regulator_Linear:TPS7A20xxxDBV", "TPS7A2030", "Package_TO_SOT_SMD:SOT-23-5", "Texas Instruments",
            "TPS7A2030PDBVR", "C963429", TI.format("tps7a20")),
    "ESD": (None, "TPD4E1B06", "Package_TO_SOT_SMD:SOT-363_SC-70-6", "Texas Instruments", "TPD4E1B06DCKR", "C840093",
            TI.format("tpd4e1b06")),
    "MCU": ("RF_Module:MDBT50Q-1MV2", "MDBT50Q-1MV2", "RF_Module:Raytac_MDBT50Q", "Raytac", "MDBT50Q-1MV2", "",
            "https://cdn.sparkfun.com/assets/4/7/4/3/8/_nRF52840__MDBT50Q-1MV2___MDBT50Q-P1MV2_Ver.K_spec.pdf"),
    "PFET": ("Transistor_FET:AO3401A", "AO3401A", "Package_TO_SOT_SMD:SOT-23", "Alpha & Omega Semiconductor", "AO3401A",
             "C15127", "https://www.aosmd.com/res/data_sheets/AO3401A.pdf"),
    "PTC": ("Device:Polyfuse", "0.2A hold", "Fuse:Fuse_1206_3216Metric", "Littelfuse", "1206L020YR", "C207035"),
    "SW": ("Switch:SW_SPDT", "POWER", "Button_Switch_SMD:SW_SPDT_CK_JS102011SAQN", "C&K", "JS102011SAQN", "C221660"),
    "LED": ("Device:LED", "STATUS", "LED_SMD:LED_0603_1608Metric", "Everlight", "19-217/G7C-AN1P2/6T", "C2986030",
            "https://www.everlighteurope.com/custom/files/datasheets/DSE-0014851.pdf"),
    "J_BAT": ("Connector_Generic:Conn_01x02", "1S LiPo", "Connector_JST:JST_PH_S2B-PH-K_1x02_P2.00mm_Horizontal", "JST",
              "S2B-PH-K-S(LF)(SN)", "C173752", "https://www.jst-mfg.com/product/pdf/eng/ePH.pdf"),
    "J_ELEC": ("Connector_Generic_MountingPin:Conn_01x10_MountingPin", "ELECTRODES",
               "Connector_JST:JST_GH_SM10B-GHS-TB_1x10-1MP_P1.25mm_Horizontal", "JST", "SM10B-GHS-TB(LF)(SN)", "C2683602",
               "https://www.jst-mfg.com/product/pdf/eng/eGH.pdf"),
    "J_AUX": ("Connector_Generic_MountingPin:Conn_01x08_MountingPin", "EOG EMG",
              "Connector_JST:JST_GH_SM08B-GHS-TB_1x08-1MP_P1.25mm_Horizontal", "JST", "SM08B-GHS-TB(LF)(SN)", "C265111",
              "https://www.jst-mfg.com/product/pdf/eng/eGH.pdf"),
    "J_SWD": ("Connector:Conn_ARM_JTAG_SWD_10", "SWD", "Connector_PinHeader_1.27mm:PinHeader_2x05_P1.27mm_Vertical_SMD",
              "Samtec", "FTSH-105-01-L-DV-K", "C5155080", "https://suddendocs.samtec.com/catalog_english/ftsh_smt.pdf"),
}
PARTS = {
    "J1": "J_BAT", "F1": "PTC", "Q1": "PFET", "S1": "SW", "R1": "R_100K", "C1": "C_10U",
    "U2": "PUMP", "C2": "C_4U7", "C3": "C_1U", "C4": "C_4U7", "C5": "C_2U2", "C6": "C_2U2",
    "R2": "R_110K", "R3": "R_100K", "R4": "R_110K", "R5": "R_100K", "R6": "R_4R7", "R7": "R_4R7", "C7": "C_10U", "C8": "C_47U", "D5": "SCHOTTKY", "D8": "SCHOTTKY",
    "U3": "LDO", "C9": "C_1U", "C10": "C_10U",
    "J2": "J_ELEC", "D1": "ESD", "D2": "ESD", "D3": "ESD", "R20": "R_160K", "R21": "R_160K",
    **{f"R{n}": "R_160K" for n in range(11, 20)}, **{f"C{n}": "C_220P" for n in range(21, 29)},
    "U1": "ADC", "R10": "R_1M", "C12": "C_10N", **{f"R{n}": "R_10K" for n in range(22, 31)},
    "R31": "R_49R9", "R32": "R_49R9", "R33": "R_49R9", "R35": "R_100K", "R36": "R_100K", "R37": "R_100K",
    "C31": "C_100U", "C32": "C_1U", "C33": "C_1U", "C34": "C_100N", "C35": "C_1U", "C36": "C_10U", "C37": "C_100N",
    "C38": "C_1U", "C39": "C_100N", "C40": "C_1U", "C41": "C_100N", "C42": "C_1U", "C43": "C_100N", "C44": "C_100N",
    "C45": "C_1U", "C46": "C_100N", "C47": "C_100N",
    "U4": "MCU", "C48": "C_10U", "C49": "C_100N", "R8": "R_1M", "R9": "R_1M", "C11": "C_100N", "R34": "R_1K", "D4": "LED",
    "J3": "J_SWD",
    # EOG and EMG front end: the ADC capacitors are C31-C47 plus 20
    "J4": "J_AUX", "U5": "ADC4", "D6": "ESD", "D7": "ESD", **{f"R{n}": "R_390K" for n in range(51, 59)},
    **{f"C{n}": "C_220P" for n in range(71, 75)}, **{f"R{n}": "R_10K" for n in range(38, 43)}, "R43": "R_100K", "R44": "R_49R9",
    "R45": "R_49R9", "C75": "C_47U", "C51": "C_100U", "C56": "C_10U", **{f"C{n}": "C_1U" for n in (52, 53, 55, 58, 60, 62, 65)},
    **{f"C{n}": "C_100N" for n in (54, 57, 59, 61, 63, 64, 66, 67)},
}  # fmt: skip
TEST_POINTS = {"TP1": "+BATT", "TP2": "VPOS_RAW", "TP3": "VNEG_RAW", "TP4": "VNEG_CP", "TP5": "+2V5", "TP6": "-2V5",
               "TP7": "+3V0", "TP8": "GND", "TP9": "GND", "TP10": "BIASOUT", "TP11": "VREFP"}  # fmt: skip
RAILS = {"+BATT", "+2V5", "-2V5", "+3V0", "GND"}


def spec():
    nets, open_pins = {}, []
    for row in csv.DictReader(open(HERE / "expected_netlist.csv")):
        pin = (row["ref"], row["pin"])
        open_pins.append(pin) if row["net"] == "NC" else nets.setdefault(row["net"], []).append(pin)
    return nets, open_pins


def put(s, ref, x, y, rot=0, mirror=None):
    if ref in TEST_POINTS:
        return s.place(ref, "Connector:TestPoint", TEST_POINTS[ref], x, y, rot, mirror, in_bom=False, props={
            "Footprint": "TestPoint:TestPoint_Pad_D1.5mm", "MPN": "none (copper pad)", "Manufacturer": "none",
            "Datasheet": "none"})  # fmt: skip
    lib, value, footprint, maker, mpn, lcsc, *sheet = KIND[PARTS[ref]]
    return s.place(ref, lib, value, x, y, rot, mirror, props={
        "Footprint": footprint, "Datasheet": sheet[0] if sheet else LCSC.format(lcsc), "MPN": mpn, "Manufacturer": maker,
        "LCSC": lcsc})  # fmt: skip


def tee(s, ref, net, kind="power"):
    """Vertical two-pin part: pin 1 (top) to a labelled stub or port, pin 2 (bottom) likewise in the caller."""
    x, y = s.pin(ref, "1")
    s.wire((x, y), (x, y - 2.54))
    s.power(net, x, y - 2.54) if kind == "power" else (s.wire((x, y - 2.54), (x + 2.54, y - 2.54)), s.label(net, x + 2.54, y - 2.54))


def power_sheet(d):
    s = d.sheet("eeg_afe8_power.kicad_sch", "Power", "auto", LABEL)
    with s.block("BATTERY INPUT, FUSE, REVERSE PROTECTION, SWITCH"):
        put(s, "J1", 25.4, 50.8, mirror="y")
        x, y = s.pin("J1", 1)
        s.wire(s.pin("J1", 2), (x + 2.54, y + 2.54), (x + 2.54, y + 7.62)), s.power("GND", x + 2.54, y + 7.62)
        put(s, "F1", 48.26, y, rot=90)
        put(s, "Q1", 73.66, y + 2.54, rot=90)
        put(s, "S1", 99.06, y)
        s.wire((x, y), s.pin("F1", 1)), s.wire(s.pin("F1", 2), s.pin("Q1", "D")), s.wire(s.pin("Q1", "S"), s.pin("S1", 2))
        s.label("VBAT_IN", x + 2.54, y), s.label("VBAT_F", s.pin("F1", 2)[0] + 2.54, y), s.label("VBAT_P", s.pin("Q1", "S")[0] + 1.27, y)
        gx, gy = s.pin("Q1", "G")
        put(s, "R1", gx, gy + 7.62)
        s.wire((gx, gy), s.pin("R1", 1)), s.label("Q1_G", gx, gy + 2.54, 0)
        s.stub("R1", 2, 2.54, power="GND")
        s.nc("S1", 3)
        ax, ay = s.pin("S1", 1)
        s.wire((ax, ay), (ax + 25.4, ay)), s.power("+BATT", ax + 25.4, ay), s.power("PWR_FLAG", ax + 12.7, ay)
        put(s, "C1", ax + 12.7, ay + 7.62), s.wire(s.pin("C1", 1), (ax + 12.7, ay)), s.stub("C1", 2, 2.54, power="GND")
        s.power("GND", ax + 25.4, ay + 11.43), s.power("PWR_FLAG", ax + 25.4, ay + 11.43)
        s.note("One protected 1S Li-ion/LiPo cell. Take the cell off the board to charge it: there is no charger, USB or\n"
               "other connector that can reach the mains. Meter the plug polarity first: makers differ (pin 1 = +).\n"
               "Q1 blocks a reversed cell. F1 trips at 0.42 A. +BATT is 3.0 to 4.2 V.", 25.4, 78.74, 1.0)  # fmt: skip
    with s.block("+2.5 V AND -2.5 V ANALOGUE RAILS"):
        put(s, "U2", 58.42, 125.73)
        vx, vy = s.pin("U2", "VIN")
        s.wire((vx, vy), (vx - 35.56, vy)), s.power("+BATT", vx - 35.56, vy)
        put(s, "C2", vx - 27.94, vy + 6.35), s.wire(s.pin("C2", 1), (vx - 27.94, vy)), s.stub("C2", 2, 2.54, power="GND")
        s.stub("U2", "PGOOD", 2.54, power="GND")
        (ex, e1), (_, e2) = s.pin("U2", "EN-"), s.pin("U2", "EN+")
        s.wire((ex, e1), (ex - 12.7, e1)), s.wire((ex, e2), (ex - 12.7, e2), (ex - 12.7, e1)), s.power("+BATT", ex - 12.7, e1)
        (px, py), (nx, ny) = s.pin("U2", "10"), s.pin("U2", "9")
        put(s, "C3", px - 12.7, (py + ny) / 2)
        a, b = s.pin("C3", 1), s.pin("C3", 2)
        for (qx, qy), pin, out, net in (((px, py), a, -1.27, "CFLY_A"), ((nx, ny), b, 1.27, "CFLY_B")):
            s.wire((qx, qy), (a[0] + 3.81, qy), (a[0] + 3.81, pin[1] + out), (pin[0], pin[1] + out), pin)
            s.wire((pin[0], pin[1] + out), (pin[0] - 2.54, pin[1] + out)), s.label(net, pin[0] - 2.54, pin[1] + out, 180)
        g, p = s.pin("U2", "4"), s.pin("U2", "13")
        s.wire(g, (g[0], g[1] + 2.54)), s.wire(p, (p[0], g[1] + 2.54), (g[0], g[1] + 2.54)), s.power("GND", g[0], g[1] + 2.54)
        s.stub("U2", "FB+", 5.08, label="FB_POS"), s.stub("U2", "FB-", 5.08, label="FB_NEG")
        ox, oy = s.pin("U2", "OUT+")
        put(s, "R6", ox + 50.8, oy, rot=90)
        s.wire((ox, oy), s.pin("R6", 1)), s.label("VPOS_RAW", ox + 5.08, oy)
        put(s, "C5", ox + 33.02, oy + 6.35), s.wire(s.pin("C5", 1), (ox + 33.02, oy)), s.stub("C5", 2, 2.54, power="GND")
        e = s.pin("R6", 2)
        s.wire(e, (e[0] + 27.94, oy)), s.power("+2V5", e[0] + 27.94, oy), s.power("PWR_FLAG", e[0] + 17.78, oy)
        put(s, "C7", e[0] + 7.62, oy + 6.35), s.wire(s.pin("C7", 1), (e[0] + 7.62, oy)), s.stub("C7", 2, 2.54, power="GND")
        ox, oy = s.pin("U2", "OUT-")
        yn = oy + 20.32                                     # the negative rail runs below the charge-pump output row
        s.wire((ox, oy), (ox + 27.94, oy), (ox + 27.94, yn))
        put(s, "R7", ox + 50.8, yn, rot=90)
        s.wire((ox + 27.94, yn), s.pin("R7", 1)), s.label("VNEG_RAW", ox + 5.08, oy)
        put(s, "C6", ox + 33.02, yn - 6.35), s.wire(s.pin("C6", 2), (ox + 33.02, yn))
        cx, cy = s.pin("C6", 1)
        s.wire((cx, cy), (cx, cy - 1.27), (cx + 10.16, cy - 1.27)), s.power("GND", cx + 10.16, cy - 1.27)
        e = s.pin("R7", 2)
        s.wire(e, (e[0] + 55.88, yn)), s.power("-2V5", e[0] + 55.88, yn), s.power("PWR_FLAG", e[0] + 45.72, yn)
        put(s, "D5", e[0] + 30.48, yn - 6.35, rot=270), s.wire(s.pin("D5", "A"), (e[0] + 30.48, yn))
        cx, cy = s.pin("D5", "K")
        s.wire((cx, cy), (cx, cy - 1.27), (cx + 10.16, cy - 1.27)), s.power("GND", cx + 10.16, cy - 1.27)
        put(s, "C8", e[0] + 7.62, yn - 6.35), s.wire(s.pin("C8", 2), (e[0] + 7.62, yn))
        cx, cy = s.pin("C8", 1)
        s.wire((cx, cy), (cx, cy - 1.27), (cx + 10.16, cy - 1.27)), s.power("GND", cx + 10.16, cy - 1.27)
        cx, cy = s.pin("U2", "CP")
        put(s, "C4", cx + 17.78, cy + 10.16, rot=180)
        s.wire((cx, cy), (cx + 17.78, cy), s.pin("C4", 2)), s.label("VNEG_CP", cx + 2.54, cy)
        s.stub("C4", 1, 2.54, power="GND")
        s.note("Vout+ = 1.2 V x (1 + 110k/100k) = +2.52 V.  Vout- = -1.22 V x (1 + 110k/100k) = -2.56 V.\n"
               "R6, R7 with C7, C8 filter charge-pump ripple and give a place to measure rail current (4.7 mV per mA).\n"
               "Body, ground and ESD clamps sit at 0 V, midway between the rails.\n"
               "-2V5 starts after +2V5. C8 and D5 stop it rising more than 0.2 V above GND (SBAS499C section 7.1).", 27.94, 165.1, 1.0)  # fmt: skip
    with s.block("FEEDBACK DIVIDERS (at U2)"):
        put(s, "R2", 30.48, 200.66), put(s, "R3", 30.48, 213.36)
        tee(s, "R2", "VPOS_RAW", "label")
        put(s, "R5", 60.96, 200.66), put(s, "R4", 60.96, 213.36)
        x, y = s.pin("R5", 1)
        s.wire((x, y), (x, y - 2.54), (x + 7.62, y - 2.54)), s.power("GND", x + 7.62, y - 2.54)
        for top, bottom, net in (("R2", "R3", "FB_POS"), ("R5", "R4", "FB_NEG")):
            a, b = s.pin(top, 2), s.pin(bottom, 1)
            m = (a[0], a[1] + 2.54)
            s.wire(a, b), s.wire(m, (m[0] + 5.08, m[1])), s.label(net, m[0] + 5.08, m[1])
        s.stub("R3", 2, 2.54, power="GND")
        x, y = s.pin("R4", 2)
        s.wire((x, y), (x, y + 2.54), (x + 2.54, y + 2.54)), s.label("VNEG_RAW", x + 2.54, y + 2.54)
    with s.block("+3.0 V DIGITAL RAIL"):
        put(s, "U3", 120.65 + 0.63 + 0.64, 205.74)
        x, y = s.pin("U3", "IN")
        s.wire((x, y), (x - 22.86, y)), s.power("+BATT", x - 22.86, y)
        put(s, "C9", x - 15.24, y + 6.35), s.wire(s.pin("C9", 1), (x - 15.24, y)), s.stub("C9", 2, 2.54, power="GND")
        ex, ey = s.pin("U3", "EN")
        s.wire((ex, ey), (ex - 2.54, ey), (ex - 2.54, ey + 15.24), (ex, ey + 15.24)), s.label("VPOS_RAW", ex, ey + 15.24)
        s.stub("U3", "GND", 2.54, power="GND"), s.nc("U3", 4)
        x, y = s.pin("U3", "OUT")
        s.wire((x, y), (x + 20.32, y)), s.power("+3V0", x + 20.32, y)
        put(s, "C10", x + 10.16, y + 6.35), s.wire(s.pin("C10", 1), (x + 10.16, y)), s.stub("C10", 2, 2.54, power="GND")
        s.note("EN waits for the +2.5 V rail, so AVDD - DVDD stays inside -2.1 to 3.6 V (ADS1299 section 7.3).", 96.52, 228.6, 1.0)
    with s.block("TEST POINTS"):
        for i, (ref, net) in enumerate(list(TEST_POINTS.items())[:9]):
            put(s, ref, 180.34 + 17.78 * (i % 5), 200.66 + 17.78 * (i // 5))
            x, y = s.pin(ref, 1)
            if net == "GND":
                s.wire((x, y), (x, y + 2.54)), s.power("GND", x, y + 2.54)
            elif net in RAILS:
                s.wire((x, y), (x, y + 2.54), (x + 5.08, y + 2.54)), s.power(net, x + 5.08, y + 2.54)
            else:
                s.wire((x, y), (x, y + 2.54), (x + 2.54, y + 2.54)), s.label(net, x + 2.54, y + 2.54)
    s.arrange()
    return s


def electrode_sheet(d):
    s = d.sheet("eeg_afe8_electrodes.kicad_sch", "Electrode inputs", "auto", LABEL)
    order = ["BIAS"] + SITES[::-1] + ["REF"]
    with s.block("ELECTRODE CONNECTOR AND ESD CLAMPS"):
        put(s, "J2", 25.4, 101.6, mirror="y")
        s.stub("J2", "MP", 2.54, power="GND")
        groups = {"D1": (0, "1254", -25.4), "D2": (4, "1254", 0), "D3": (8, "12", 25.4)}
        for ref, (first, pins, shift) in groups.items():
            put(s, ref, 88.9, 0)
            mid = s.pin("J2", first + 1)[1] + shift
            s.symbols[-1]["y"] = round(mid - s.pin(ref, 1)[1], 4)
            for i, pin in enumerate(pins):
                (x, y), (px, py) = s.pin("J2", first + 1 + i), s.pin(ref, pin)
                turn = x + (20.32 + 2.54 * (i if shift < 0 else len(pins) - 1 - i))
                s.wire((x, y), (px, py)) if y == py else s.wire((x, y), (turn, y), (turn, py), (px, py))
                s.label(f"ELEC_{order[first + i]}", x + 2.54, y)
            s.stub(ref, "GND", 2.54, power="GND"), s.nc(ref, "6")
        s.nc("D3", "4", "5")
        s.note("Pin 1 = BIAS (Fpz), 2 = CP6, 3 = FC6, 4 = Cz, 5 = Fz, 6 = CP5, 7 = T7, 8 = FC5, 9 = F7, 10 = REF (right earlobe).\n"
               "Only electrode lines on this connector. The cable ends in touchproof (DIN 42802) sockets.\n"
               "No supply net may run on any layer near the ELEC_ nets: a short there bypasses the series resistors.", 25.4, 154.94, 1.0)  # fmt: skip
    with s.block("SERIES RESISTORS AND INPUT FILTER"):
        x0, y0, step, bar = 160.02, 40.64, 15.24, 38.1
        for i, site in enumerate(SITES):
            n, y = i + 1, y0 + i * step
            put(s, f"R{10 + n}", x0, y, rot=90)
            a, b = s.pin(f"R{10 + n}", 1), s.pin(f"R{10 + n}", 2)
            s.wire(a, (a[0] - 2.54, y)), s.label(f"ELEC_{site}", a[0] - 2.54, y, 180)
            s.wire(b, (b[0] + 5.08, y)), s.hlabel(f"IN{n}_{site}", b[0] + 5.08, y, shape="output")
            put(s, f"C{20 + n}", x0 + 19.05, y + 7.62, rot=90)
            c = s.pin(f"C{20 + n}", 1)
            s.wire((b[0] + 2.54, y), (b[0] + 2.54, y + 7.62), c), s.wire(s.pin(f"C{20 + n}", 2), (x0 + bar, y + 7.62))
        y = y0 + 8 * step + 2.54
        put(s, "R19", x0, y, rot=90)
        a, b = s.pin("R19", 1), s.pin("R19", 2)
        s.wire(a, (a[0] - 2.54, y)), s.label("ELEC_REF", a[0] - 2.54, y, 180)
        s.wire((x0 + bar, y0 + 7.62), (x0 + bar, y)), s.wire(b, (x0 + bar + 5.08, y)), s.hlabel("REF_IN", x0 + bar + 5.08, y, shape="output")
        s.note("160k limits d.c. fault current and, with 220 pF, forms the anti-alias filter (2.3 kHz per channel).\n"
               "Every single fault behind these resistors stays below 50 uA: see hardware/calculations.py.", 144.78, y + 10.16, 1.0)  # fmt: skip
    with s.block("BIAS DRIVE OUTPUT"):
        y = 190.5
        put(s, "R20", 172.72, y, rot=90), put(s, "R21", 195.58, y, rot=90)
        a = s.pin("R20", 1)
        s.wire(a, (a[0] - 5.08, y)), s.hlabel("BIASOUT", a[0] - 5.08, y, 180, shape="input")
        s.wire(s.pin("R20", 2), s.pin("R21", 1)), s.label("BIAS_MID", s.pin("R20", 2)[0] + 1.27, y)
        b = s.pin("R21", 2)
        s.wire(b, (b[0] + 2.54, y)), s.label("ELEC_BIAS", b[0] + 2.54, y)
        s.note("Two resistors in series: the bias line is the return path of most faults,\nso one shorted resistor must not remove its protection.", 152.4, y + 10.16, 1.0)  # fmt: skip
    s.arrange()
    return s


DIGITAL = ["ADC_SCLK", "ADC_DIN", "SPI_MISO", "nCS", "nDRDY", "START", "nPWDN", "nRST_ADC"]


def adc_core(s, u, k, sfx):
    """Bypass capacitors and supply pins of one ADS1299. k is added to the capacitor numbers of U1."""
    def cap(n):
        return f"C{n + k}"
    # bypass capacitors: a staircase, so no wire crosses another
    base = s.pin(u, "VREFN")[1] + 12.7
    x_pin = s.pin(u, "VCAP1")[0]
    cols = {"VCAP1": [cap(31)], "VCAP2": [cap(32)], "VCAP3": [cap(33), cap(34)], "VCAP4": [cap(35)], "VREFP": [cap(36), cap(37)]}
    x, xs = x_pin - 99.06, []
    for pin, caps in cols.items():
        px, py = s.pin(u, pin)
        for j, ref in enumerate(caps):
            put(s, ref, x, base)
            top = s.pin(ref, 1)
            s.wire((px, py), (x, py), top) if j == 0 else s.wire((x, py), top)
            xs.append(x)
            x += 12.7 if pin != "VCAP1" else 15.24
        s.label(pin + sfx, px - (10.16 if sfx else 7.62), py, 0)
    bar = s.pin(cap(31), 2)[1] + 2.54
    for ref in sum(cols.values(), []):
        s.wire(s.pin(ref, 2), (s.pin(ref, 2)[0], bar))
    vx, vy = s.pin(u, "VREFN")
    s.wire((vx, vy), (vx - 2.54, vy), (vx - 2.54, bar), (xs[0], bar)), s.power("-2V5", vx - 5.08, bar)
    # power pins
    a, a1, dv = s.pin(u, "19"), s.pin(u, "54"), s.pin(u, "48")
    s.wire(a, (a[0], a[1] - 5.08)), s.wire(a1, (a1[0], a1[1] - 5.08), (a[0], a[1] - 5.08)), s.power("+2V5", a[0], a[1] - 5.08)
    s.wire(dv, (dv[0], dv[1] - 2.54), (dv[0] + 7.62, dv[1] - 2.54)), s.power("+3V0", dv[0] + 7.62, dv[1] - 2.54)
    a, a1, dg = s.pin(u, "20"), s.pin(u, "53"), s.pin(u, "33")
    s.wire(a, (a[0], a[1] + 7.62)), s.wire(a1, (a1[0], a1[1] + 7.62), (a[0] - 10.16, a[1] + 7.62)), s.power("-2V5", a[0] - 10.16, a[1] + 7.62)
    s.wire(dg, (dg[0], dg[1] + 2.54), (dg[0] + 7.62, dg[1] + 2.54)), s.power("GND", dg[0] + 7.62, dg[1] + 2.54)


def adc_decoupling(s, k):
    refs = [f"C{n + k}" for n in range(38, 45)]
    s.rail_bank(refs, 60.96, 218.44, "+2V5", place=lambda r, x, y: put(s, r, x, y), gnd=None)
    ends = [s.pin(r, 2) for r in refs]
    low = max(y for seg in s.segments for x, y in (seg[:2], seg[2:]) if x == ends[-1][0])    # rail_bank's lower bar
    s.wire((ends[-1][0], low), (ends[-1][0] + 12.7, low)), s.power("-2V5", ends[-1][0] + 12.7, low)
    s.rail_bank([f"C{n + k}" for n in (45, 46, 47)], 177.8, 218.44, "+3V0", place=lambda r, x, y: put(s, r, x, y))


def adc_sheet(d):
    s = d.sheet("eeg_afe8_adc.kicad_sch", "ADS1299 analogue front end", "auto", LABEL)
    with s.block("ADS1299, REFERENTIAL MONTAGE, REFERENCE ON SRB1"):
        put(s, "U1", 127.0, 101.6)
        for n, site in enumerate(SITES, 1):
            s.stub("U1", f"IN{n}P", 7.62, hlabel=f"IN{n}_{site}", shape="input"), s.stub("U1", f"IN{n}N", 2.54, label="REF_IN")
        adc_core(s, "U1", 0, "")
        # bias amplifier feedback
        (ox, oy), (ix, iy), (bx, by) = s.pin("U1", "BIASOUT"), s.pin("U1", "BIASINV"), s.pin("U1", "BIASIN")
        right, up = ox + 45.72, oy - 15.24
        s.wire((ox, oy), (ox + 2.54, oy), (ox + 2.54, up), (right + 5.08, up)), s.hlabel("BIASOUT", right + 5.08, up, shape="output")
        put(s, "C12", ox + 33.02, oy - 7.62, rot=90), put(s, "R10", ox + 33.02, iy, rot=90)
        node = ox + 22.86
        s.wire((ix, iy), s.pin("R10", 1)), s.wire((node, iy), (node, oy - 7.62), s.pin("C12", 1)), s.label("BIASINV", ix + 3.81, iy)
        s.wire(s.pin("C12", 2), (right, oy - 7.62)), s.wire(s.pin("R10", 2), (right, iy))
        s.wire((bx, by), (node, by), (node, by + 3.81), (right, by + 3.81), (right, up))
        put(s, "TP10", ox + 10.16, up), s.wire(s.pin("U1", "BIASREF"), (ox + 15.24, by + 2.54), (ox + 15.24, by + 3.81))
        s.power("GND", ox + 15.24, by + 3.81)
        s.stub("U1", "SRB1", 2.54, hlabel="REF_IN", shape="input"), s.nc("U1", "18", "64", "27", "29")
        for i in range(1, 5):
            s.stub("U1", f"GPIO{i}", 2.54, label=f"GPIO{i}")
        shapes = {"SCLK": "ADC_SCLK", "DIN": "ADC_DIN", "39": "nCS", "START": "START", "35": "nPWDN", "36": "nRST_ADC"}
        for pin, net in shapes.items():
            s.stub("U1", pin, 7.62, hlabel=net, shape="input")
        s.stub("U1", "47", 7.62, hlabel="nDRDY", shape="output"), s.stub("U1", "DOUT", 22.86, label="ADC_DOUT")
        s.stub("U1", "DAISY_IN", 2.54, power="GND"), s.stub("U1", "CLK", 2.54, label="ADC_CLK"), s.stub("U1", "CLKSEL", 2.54, label="CLKSEL")
        s.stub("U1", "RESV1", 2.54, power="GND")
        s.note("SRB2 is unused and left open (SBAS499C section 10.1.1). NC and RESERVED pins stay open.\n"
               "IN1N to IN8N share the reference, so every pin beside an input has the same potential.\n"
               "BIASREF is tied to GND, midway between the rails.", 152.4, 160.02, 1.0)  # fmt: skip
    with s.block("VREFP TEST POINT"):
        put(s, "TP11", 40.64, 210.82)
        x, y = s.pin("TP11", 1)
        s.wire((x, y), (x, y + 2.54), (x + 2.54, y + 2.54)), s.label("VREFP", x + 2.54, y + 2.54)
    with s.block("SUPPLY DECOUPLING (place at the pins named)"):
        adc_decoupling(s, 0)
        s.note("C38, C39: pins 54-53.  C40: 59-58.  C41: 56-57.  C42, C43: 21, 22-23.  C44: 19-20.  C45, C46: 48-49.  C47: 50-51.", 60.96, 236.22, 1.0)
    with s.block("LOGIC DEFAULTS AND DOUT SERIES RESISTOR"):
        put(s, "R22", 40.64, 256.54)
        tee(s, "R22", "+3V0")
        x, y = s.pin("R22", 2)
        s.wire((x, y), (x, y + 2.54), (x + 2.54, y + 2.54)), s.label("CLKSEL", x + 2.54, y + 2.54)
        low = {"R23": "ADC_CLK", "R24": "GPIO1", "R25": "GPIO2", "R26": "GPIO3", "R27": "GPIO4", "R28": "nPWDN", "R29": "nRST_ADC", "R30": "START"}
        for i, (ref, net) in enumerate(low.items(), 1):
            put(s, ref, 40.64 + 17.78 * i, 256.54), tee(s, ref, net, "label"), s.stub(ref, 2, 2.54, power="GND")
        put(s, "R33", 215.9, 256.54, rot=90)
        a, b = s.pin("R33", 1), s.pin("R33", 2)
        s.wire(a, (a[0] - 2.54, a[1])), s.label("ADC_DOUT", a[0] - 2.54, a[1], 180)
        s.wire(b, (b[0] + 2.54, b[1])), s.hlabel("SPI_MISO", b[0] + 2.54, b[1], shape="output")
        put(s, "R45", 215.9, 269.24, rot=90)
        a, b = s.pin("R45", 1), s.pin("R45", 2)
        s.wire(a, (a[0] - 2.54, a[1])), s.label("ADC_CLK", a[0] - 2.54, a[1], 180)
        s.wire(b, (b[0] + 2.54, b[1])), s.hlabel("ADC_CLK2", b[0] + 2.54, b[1], shape="output")
        s.note("CLKSEL high selects the internal 2.048 MHz clock. With CONFIG1.CLK_EN = 1 U1 also clocks U5 through R45.\n"
               "PWDN, RESET and START are held low until the MCU drives them\n"
               "(power-up sequence, SBAS499C section 11.1).", 40.64, 274.32, 1.0)  # fmt: skip
    with s.block("SPI IDLE LEVELS UNTIL FIRMWARE RUNS"):
        put(s, "R35", 40.64, 299.72), tee(s, "R35", "+3V0")
        x, y = s.pin("R35", 2)
        s.wire((x, y), (x, y + 2.54), (x + 2.54, y + 2.54)), s.label("nCS", x + 2.54, y + 2.54)
        for ref, net, x in (("R36", "ADC_SCLK", 60.96), ("R37", "ADC_DIN", 81.28)):
            put(s, ref, x, 299.72), tee(s, ref, net, "label"), s.stub(ref, 2, 2.54, power="GND")
    s.arrange(layout=[["ADS1299", ["VREFP", "SPI IDLE"]], ["SUPPLY", "LOGIC"]])
    return s


AUX = ["EMG2_N", "EMG2_P", "EMG1_N", "EMG1_P", "VEOG_N", "VEOG_P", "HEOG_N", "HEOG_P"]     # J4 pins 1 to 8, R51 to R58
AUX_IN = [f"IN{4 - i // 2}{x[-1]}_{x[:4]}" for i, x in enumerate(AUX)]                     # U5 pins 9 to 16
AUX_SIG = ["ADC_SCLK", "ADC_DIN", "SPI_MISO", "nCS2", "nDRDY2", "START", "nPWDN", "nRST_ADC", "ADC_CLK2"]


def aux_sheet(d):
    s = d.sheet("eeg_afe8_aux.kicad_sch", "EOG and EMG front end", "auto", LABEL)
    with s.block("EOG AND EMG CONNECTOR AND ESD CLAMPS"):
        put(s, "J4", 25.4, 101.6, mirror="y")
        s.stub("J4", "MP", 2.54, power="GND")
        for ref, first, shift in (("D6", 0, -12.7), ("D7", 4, 12.7)):
            put(s, ref, 88.9, 0)
            s.symbols[-1]["y"] = round(s.pin("J4", first + 1)[1] + shift - s.pin(ref, 1)[1], 4)
            for i, pin in enumerate("1254"):
                (x, y), (px, py) = s.pin("J4", first + 1 + i), s.pin(ref, pin)
                turn = x + (20.32 + 2.54 * (i if shift < 0 else 3 - i))
                s.wire((x, y), (turn, y), (turn, py), (px, py)), s.label(f"ELEC_{AUX[first + i]}", x + 2.54, y)
            s.stub(ref, "GND", 2.54, power="GND"), s.nc(ref, "6")
        s.note("Two EOG pairs and two facial EMG pairs, for artifact monitoring only.\n"
               "These channels must never be an input of the speech decoder.\n"
               "The body reference and bias electrodes stay on J2: J4 does not work alone.", 25.4, 139.7, 1.0)
    with s.block("SERIES RESISTORS AND DIFFERENTIAL INPUT FILTER"):
        x0, y = 160.02, 40.64
        for i in (6, 4, 2, 0):                              # channel 1 first; i is the negative line, i + 1 the positive line
            cap = f"C{71 + i // 2}"
            put(s, cap, x0 + 19.05, y + 7.62)
            for k, yy, pin in ((i + 1, y, 1), (i, y + 15.24, 2)):
                put(s, f"R{51 + k}", x0, yy, rot=90)
                a, b, c = s.pin(f"R{51 + k}", 1), s.pin(f"R{51 + k}", 2), s.pin(cap, pin)
                s.wire(a, (a[0] - 2.54, yy)), s.label(f"ELEC_{AUX[k]}", a[0] - 2.54, yy, 180)
                s.wire(b, (c[0] + 7.62, yy)), s.label(AUX_IN[k], c[0] + 7.62, yy), s.wire(c, (c[0], yy))
            y += 27.94
        s.note("390k in each line, 220 pF across each pair: 0.93 kHz corner. 390k and not 160k, because these lines add\n"
               "return paths to the worst fault of an EEG electrode: see hardware/calculations.py.", 144.78, y, 1.0)
    with s.block("ADS1299-4, FOUR BIPOLAR CHANNELS"):
        put(s, "U5", 127.0, 101.6)
        for n in range(1, 5):
            for side in "PN":
                s.stub("U5", f"IN{n}{side}", 7.62, label=next(x for x in AUX_IN if x.startswith(f"IN{n}{side}")))
        tied = sorted((s.pin("U5", str(n)) for n in range(1, 9)), key=lambda p: p[1])
        bar = tied[0][0] - 5.08
        for p in tied:
            s.wire(p, (bar, p[1]))
        s.wire((bar, tied[0][1]), (bar, tied[-1][1]), (bar - 10.16, tied[-1][1])), s.power("+2V5", bar - 10.16, tied[-1][1])
        adc_core(s, "U5", 20, "_B")
        s.nc("U5", "17", "18", "61", "62", "63", "64", "27", "29"), s.stub("U5", "BIASREF", 5.08, power="-2V5")
        for i in range(1, 5):
            s.stub("U5", f"GPIO{i}", 2.54, label=f"GPIO{i}_B")
        for pin, net in {"SCLK": "ADC_SCLK", "DIN": "ADC_DIN", "39": "nCS2", "START": "START", "35": "nPWDN", "36": "nRST_ADC",
                         "CLK": "ADC_CLK2"}.items():
            s.stub("U5", pin, 7.62, hlabel=net, shape="input")
        s.stub("U5", "47", 7.62, hlabel="nDRDY2", shape="output"), s.stub("U5", "DOUT", 22.86, label="ADC_DOUT_B")
        s.stub("U5", "DAISY_IN", 2.54, power="GND"), s.stub("U5", "CLKSEL", 2.54, label="CLKSEL_B"), s.stub("U5", "RESV1", 2.54, power="GND")
        s.note("The ADS1299-4 has channels 1 to 4 only: pins 1 to 8 go to AVDD (SBAS499C section 6, note 2).\n"
               "The bias amplifier, SRB1 and SRB2 of U5 are unused (section 10.1.1). U1 drives the one bias electrode.\n"
               "U5 takes its clock from U1 and shares START, so both converters sample together (section 10.1.4).", 152.4, 160.02, 1.0)
    with s.block("SUPPLY DECOUPLING (place at the pins named)"):
        adc_decoupling(s, 20)
        s.note("C58, C59: pins 54-53.  C60: 59-58.  C61: 56-57.  C62, C63: 21, 22-23.  C64: 19-20.  C65, C66: 48-49.  C67: 50-51.", 60.96, 236.22, 1.0)
    with s.block("LOGIC DEFAULTS AND DOUT SERIES RESISTOR"):
        for i, (ref, net) in enumerate({"R38": "CLKSEL_B", "R39": "GPIO4_B", "R40": "GPIO3_B", "R41": "GPIO2_B", "R42": "GPIO1_B"}.items()):
            put(s, ref, 40.64 + 17.78 * i, 256.54), tee(s, ref, net, "label"), s.stub(ref, 2, 2.54, power="GND")
        put(s, "R43", 137.16, 256.54), tee(s, "R43", "+3V0")
        x, y = s.pin("R43", 2)
        s.wire((x, y), (x, y + 2.54), (x + 2.54, y + 2.54)), s.label("nCS2", x + 2.54, y + 2.54)
        put(s, "R44", 177.8, 256.54, rot=90)
        a, b = s.pin("R44", 1), s.pin("R44", 2)
        s.wire(a, (a[0] - 2.54, a[1])), s.label("ADC_DOUT_B", a[0] - 2.54, a[1], 180)
        s.wire(b, (b[0] + 2.54, b[1])), s.hlabel("SPI_MISO", b[0] + 2.54, b[1], shape="output")
        s.note("CLKSEL low selects the external clock. DOUT is high impedance while nCS2 is high, so U1 and U5 share SPI_MISO.", 40.64, 274.32, 1.0)
    with s.block("NEGATIVE RAIL BULK AT U5"):
        put(s, "C75", 30.48, 299.72)
        x, y = s.pin("C75", 1)
        s.wire((x, y), (x, y - 2.54), (x + 7.62, y - 2.54)), s.power("GND", x + 7.62, y - 2.54), s.stub("C75", 2, 2.54, power="-2V5")
        put(s, "D8", 45.72, 299.72, rot=270), s.stub("D8", "A", 2.54, power="-2V5")
        kx, ky = s.pin("D8", "K")
        s.wire((kx, ky), (kx, ky - 2.54), (kx + 7.62, ky - 2.54)), s.power("GND", kx + 7.62, ky - 2.54)
        s.note("With C8 and D5 these keep -2V5 less than 0.2 V above GND\nat start-up with two converters (hardware/calculations.py).", 60.96, 299.72, 1.0)
    s.arrange(layout=[["ADS1299-4", ["EOG AND", "SERIES"]], ["SUPPLY", "LOGIC"], ["NEGATIVE"]])
    return s


def mcu_sheet(d):
    s = d.sheet("eeg_afe8_mcu.kicad_sch", "Microcontroller and radio", "auto", LABEL)
    used = {"20": ("SPI_SCK", None), "14": ("VBAT_SENSE", None), "25": ("nPWDN", "output"), "22": ("nCS", "output"),
            "24": ("nRST_ADC", "output"), "37": ("LED", None), "40": ("nRESET", None), "19": ("SPI_MISO", "input"),
            "16": ("nDRDY", "input"), "26": ("SPI_MOSI", None), "23": ("START", "output"), "51": ("SWDIO", None),
            "53": ("SWDCLK", None), "39": ("nCS2", "output"), "41": ("nDRDY2", "input")}  # fmt: skip
    with s.block("nRF52840 MODULE"):
        put(s, "U4", 101.6, 101.6)
        for pin, (net, shape) in used.items():
            s.stub("U4", pin, 5.08, **({"hlabel": net, "shape": shape} if shape else {"label": net}))
        _, open_pins = spec()
        s.nc("U4", *[p for r, p in open_pins if r == "U4"])
        s.stub("U4", "1", 2.54, power="GND")
        a, b, u = s.pin("U4", "28"), s.pin("U4", "30"), s.pin("U4", "32")
        s.wire(a, (a[0], a[1] - 5.08)), s.wire(b, (b[0], b[1] - 5.08), (a[0], a[1] - 5.08)), s.power("+3V0", a[0], a[1] - 5.08)
        s.wire(u, (u[0], u[1] - 2.54), (u[0] + 10.16, u[1] - 2.54)), s.power("GND", u[0] + 10.16, u[1] - 2.54)
        s.note("VDD and VDDH both on +3V0 (module spec section 8.3). USB is unused: VBUS to GND, D+ and D- open (section 8.5).\n"
               "Keep all copper out of the antenna area on every layer (section 2.2).", 73.66, 160.02, 1.0)  # fmt: skip
    with s.block("MODULE DECOUPLING"):
        s.rail_bank(["C48", "C49"], 160.02, 50.8, "+3V0", place=lambda r, x, y: put(s, r, x, y))
    with s.block("SPI SERIES RESISTORS (at U4)"):
        for ref, a_net, b_net, y in (("R31", "SPI_SCK", "ADC_SCLK", 81.28), ("R32", "SPI_MOSI", "ADC_DIN", 91.44)):
            put(s, ref, 175.26, y, rot=90)
            a, b = s.pin(ref, 1), s.pin(ref, 2)
            s.wire(a, (a[0] - 2.54, y)), s.label(a_net, a[0] - 2.54, y, 180)
            s.wire(b, (b[0] + 2.54, y)), s.hlabel(b_net, b[0] + 2.54, y, shape="output")
    with s.block("BATTERY SENSE"):
        put(s, "R8", 160.02, 119.38), put(s, "R9", 160.02, 132.08)
        tee(s, "R8", "+BATT"), s.stub("R9", 2, 2.54, power="GND")
        a, b = s.pin("R8", 2), s.pin("R9", 1)
        m = (a[0], a[1] + 2.54)
        put(s, "C11", a[0] + 15.24, b[1] + 3.81)
        s.wire(a, b), s.wire(m, (m[0] + 17.78, m[1])), s.wire(s.pin("C11", 1), (a[0] + 15.24, m[1]))
        s.label("VBAT_SENSE", m[0] + 17.78, m[1]), s.stub("C11", 2, 2.54, power="GND")
        s.note("Half of +BATT. Firmware stops at 3.3 V.", 152.4, 147.32, 1.0)
    with s.block("STATUS LED"):
        put(s, "R34", 228.6, 81.28, rot=90), put(s, "D4", 246.38, 81.28, rot=180)
        a = s.pin("R34", 1)
        s.wire(a, (a[0] - 2.54, a[1])), s.label("LED", a[0] - 2.54, a[1], 180)
        s.wire(s.pin("R34", 2), s.pin("D4", "A")), s.label("LED_A", s.pin("R34", 2)[0], a[1])
        k = s.pin("D4", "K")
        s.wire(k, (k[0] + 2.54, k[1]), (k[0] + 2.54, k[1] + 2.54)), s.power("GND", k[0] + 2.54, k[1] + 2.54)
        s.note("Mark the cathode (pad 1) on the silkscreen:\nEverlight numbers the anode as terminal 1.", 215.9, 93.98, 1.0)
    with s.block("SWD: BENCH USE ONLY, NEVER WHILE WORN"):
        put(s, "J3", 228.6, 124.46)
        s.stub("J3", 1, 2.54, power="+3V0")
        s.stub("J3", 10, 5.08, label="nRESET"), s.stub("J3", 4, 5.08, label="SWDCLK"), s.stub("J3", 2, 5.08, label="SWDIO")
        s.nc("J3", "6", "7", "8")
        a, b = s.pin("J3", 3), s.pin("J3", 9)
        s.wire(a, (a[0], a[1] + 2.54)), s.wire(b, (b[0], b[1] + 2.54), (a[0], a[1] + 2.54)), s.power("GND", a[0], a[1] + 2.54)
        s.note("A debugger links the board to a mains-powered computer.\nTake every electrode off the person first.", 213.36, 152.4, 1.0)
    s.arrange()
    return s


def build(outdir=HERE):
    if not (outdir / "eeg_afe8.kicad_pro").exists():        # the netclass default is all the schematic needs
        wire = {"name": "Default", "wire_width": 6, "bus_width": 12, "track_width": 0.2, "clearance": 0.15, "via_diameter": 0.6,
                "via_drill": 0.3, "microvia_diameter": 0.3, "microvia_drill": 0.1, "diff_pair_width": 0.2, "diff_pair_gap": 0.25,
                "line_style": 0, "priority": 2147483647, "pcb_color": "rgba(0, 0, 0, 0.000)", "schematic_color": "rgba(0, 0, 0, 0.000)"}  # fmt: skip
        (outdir / "eeg_afe8.kicad_pro").write_text(json.dumps(
            {"meta": {"filename": "eeg_afe8.kicad_pro", "version": 3}, "net_settings": {"classes": [wire], "meta": {"version": 5}}}, indent=2))
    d = Design(str(outdir), "eeg_afe8", title="Wireless board: 8 EEG, 2 EOG, 2 EMG channels", rev="B", date="2027-01-01", company="eeg_afe8")
    esd = d.functional_symbol("TPD4E1B06DCK", ref="D", left=[("1", "IO1"), ("2", "IO2"), ("5", "IO4"), ("4", "IO3")],
                              right=[("6", "NC", "nc")], bottom=[("3", "GND")], datasheet=KIND["ESD"][6],
                              footprint=KIND["ESD"][2], description="Four-line bidirectional ESD clamp, SC-70 (SLVSBQ8E table 4-1)")  # fmt: skip
    KIND["ESD"] = (esd, *KIND["ESD"][1:])
    nets, open_pins = spec()
    parts = {r: KIND[k][:2] for r, k in PARTS.items()} | {r: ("Connector:TestPoint", n) for r, n in TEST_POINTS.items()}
    d.lint(parts, nets, open_pins)
    power, elec, adc, aux, mcu = power_sheet(d), electrode_sheet(d), adc_sheet(d), aux_sheet(d), mcu_sheet(d)

    root = d.root_sheet(paper="A4", comment=LABEL)
    analogue = [f"IN{n}_{x}" for n, x in enumerate(SITES, 1)] + ["REF_IN", "BIASOUT"]
    ys = [50.8 + 5.08 * i for i in range(len(analogue))]
    flip = lambda n: "input" if n == "BIASOUT" else "output"  # noqa: E731
    d.link(elec, 25.4, 43.18, 50.8, 60.96, [(n, "right", y, flip(n)) for n, y in zip(analogue, ys)])
    back = {"SPI_MISO", "nDRDY", "nDRDY2"}
    d.link(adc, 109.22, 43.18, 53.34, 60.96,
           [(n, "left", y, "output" if n == "BIASOUT" else "input") for n, y in zip(analogue, ys)]
           + [(n, "right", y, "output" if n in back else "input") for n, y in zip(DIGITAL, ys)] + [("ADC_CLK2", "right", ys[-1], "output")])  # fmt: skip
    d.link(mcu, 195.58, 43.18, 50.8, 60.96, [(n, "left", y, "input" if n in back else "output") for n, y in zip(DIGITAL + ["nCS2", "nDRDY2"], ys)])
    low = [127.0 + 5.08 * i for i in range(len(AUX_SIG))]
    d.link(aux, 109.22, 119.38, 53.34, 53.34, [(n, "right", y, "output" if n in back else "input") for n, y in zip(AUX_SIG, low)])
    for n, y in [*zip(AUX_SIG, low), ("ADC_CLK2", ys[-1])]:
        root.wire((162.56, y), (170.18, y)), root.label(n, 170.18, y)
    for n, y in zip(("nCS2", "nDRDY2"), ys[len(DIGITAL):]):
        root.wire((195.58, y), (190.5, y)), root.label(n, 190.5, y, 180)
    d.link(power, 25.4, 124.46, 50.8, 25.4, [])
    for y in ys:
        root.wire((76.2, y), (109.22, y))
    for n, y in zip(DIGITAL, ys):
        root.wire((162.56, y), (195.58, y)), root.label(n, 167.64, y)
    root.note(LABEL, 25.4, 22.86, 2.5, bold=True)
    root.note("Eight electrodes, reference (right earlobe) and bias (Fpz) enter on J2: U1, ADS1299, 24 bit, gain 12.\n"
              "Two EOG and two EMG pairs enter on J4: U5, ADS1299-4, same clock and START. They monitor artifacts only.\n"
              "Data leaves by Bluetooth Low Energy only.", 25.4, 30.48, 1.27)  # fmt: skip
    root.note("Supplies: one removable 1S cell -> +BATT (3.0 to 4.2 V)\n+BATT -> U2 -> +2V5 and -2V5: U1 and U5 analogue\n"
              "+BATT -> U3 -> +3V0: U1 and U5 digital, radio module\nThe rails are global power symbols, so they have no sheet pins.", 195.58, 124.46, 1.27)  # fmt: skip
    d.write()
    return d, d.verify(nets, open_pins)


if __name__ == "__main__":
    design, matches = build()
    design.erc()
    design.check_text()
    sys.exit(0 if matches else 1)
