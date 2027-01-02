"""Put the renders on white and draw the labels. Run: uv run python hardware/mechanical/cad/figures.py <work dir>"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

WORK, OUT = Path(sys.argv[1]), Path(__file__).resolve().parent.parent / "renders"
plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
INK, GREY = "#1E2326", "#5E666C"
EEG, REF, AUX = "#2F5F8F", "#2F7A64", "#A86F14"
NOTE = "CAD render of a proposed design. Not built, not tested, not evaluated for safety on people."


def image(name):
    """Render on white, cropped to the object, and the label anchors in pixels."""
    i = Image.open(WORK / f"render_{name}.png")
    white = Image.new("RGB", i.size, "white")
    white.paste(i, mask=i.split()[3])
    j = json.loads((WORK / f"render_{name}.json").read_text())
    f, m = i.size[0] / j["size"][0], i.size[0] // 60
    l, t, r, b = i.split()[3].point(lambda a: 255 * (a > 8)).getbbox()
    box = (max(0, l - m), max(0, t - m), min(i.size[0], r + m), min(i.size[1], b + m) if b < i.size[1] - 2 else b)
    return white.crop(box), {k: (x * f - box[0], y * f - box[1]) for k, (x, y) in j["anchors"].items()}


def electrode_map(ax):
    """All positions on a flat head, seen from above: angle from the centre of the head and direction, from electrodes.json."""
    E = json.loads((Path(__file__).resolve().parent.parent / "reference/electrodes.json").read_text())["electrodes"]
    def flat(p):
        x, y, z = p[0], p[1] + 10, p[2] - 15
        h = math.hypot(x, y)
        a = math.atan2(h, z) / (math.pi / 2)
        return (a * x / h, a * y / h) if h else (0, 0)
    ax.add_patch(matplotlib.patches.Circle((0, 0), 1.06, fc="white", ec=GREY, lw=1))
    ax.plot([-0.1, 0, 0.1], [1.055, 1.18, 1.055], color=GREY, lw=1)
    for s in (-1, 1):
        ax.add_patch(matplotlib.patches.Arc((s * 1.07, 0), 0.14, 0.4, color=GREY, lw=1, theta1=-90 if s > 0 else 90, theta2=90 if s > 0 else 270))
    for k in ("F7", "FC5", "T7", "CP5", "Fz", "Cz", "FC6", "CP6", "Fpz"):
        x, y = flat(E[k]["pos"])
        ax.add_patch(matplotlib.patches.Circle((x, y), 0.13, fc=REF if k == "Fpz" else EEG, ec="none"))
        ax.text(x, y - 0.005, k, ha="center", va="center", color="white", fontsize=6.6, weight="bold")
    ax.add_patch(matplotlib.patches.Circle((1.16, -0.33), 0.13, fc=REF, ec="none"))
    ax.text(1.16, -0.335, "A2", ha="center", va="center", color="white", fontsize=6.6, weight="bold")
    ax.set_xlim(-1.35, 1.35), ax.set_ylim(-1.15, 1.25)
    ax.set_aspect("equal"), ax.axis("off")


def draw(ax, name, labels, pad=(0.0, 0.0), size=9.0, tags=()):
    """labels: (anchor, text, side, height 0..1 from the top, colour). tags: (anchor, text, dx, dy, colour) beside an electrode."""
    im, at = image(name)
    w, h = im.size
    ax.imshow(im, interpolation="lanczos")
    ax.set_xlim(-pad[0] * w, w * (1 + pad[1]))
    ax.set_ylim(h, 0)
    ax.axis("off")
    for key, text, side, y, colour in labels:
        px, py = at[key]
        x = -pad[0] * w if side == "l" else w * (1 + pad[1])
        ty = y * h
        ha = "left" if side == "l" else "right"
        t = ax.text(x, ty, text, ha=ha, va="center", fontsize=size, color=colour, linespacing=1.2)
        ax.figure.canvas.draw()
        box = t.get_window_extent().transformed(ax.transData.inverted())
        sx = box.x1 + 0.01 * w if side == "l" else box.x0 - 0.01 * w
        ax.plot([sx, px], [ty, py], color=GREY, lw=0.7, solid_capstyle="round", clip_on=False)
        ax.plot([px], [py], "o", ms=2.6, color=GREY, mec="white", mew=0.5)
    for key, text, dx, dy, colour in tags:
        px, py = at[key]
        ax.text(px + dx * w, py + dy * h, text, ha="center", va="center", fontsize=size, color=colour, weight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82))


def save(fig, name, dpi=400):
    fig.savefig(OUT / f"{name}.png", dpi=dpi, facecolor="white")
    plt.close(fig)


def single(name, out, width, labels=(), pad=(0, 0), tags=(), size=9.0):
    im, _ = image(name)
    fig = plt.figure(figsize=(width, width * im.size[1] / im.size[0] / (1 + sum(pad)) + 0.3))
    ax = fig.add_axes([0.01, 0.3 / fig.get_figheight(), 0.98, 1 - 0.3 / fig.get_figheight()])
    draw(ax, name, labels, pad, size, tags)
    fig.text(0.5, 0.12 / fig.get_figheight(), NOTE, ha="center", va="center", fontsize=7.5, color=GREY)
    save(fig, out)


OUT.mkdir(exist_ok=True)
single("worn", "1_worn", 9, pad=(0.05, 0.05))
TOP = [("Fz", "Fz", 0.0, -0.045, EEG), ("Cz", "Cz", 0.0, -0.062, EEG), ("FC5", "FC5", -0.035, -0.03, EEG), ("CP5", "CP5", -0.045, 0.0, EEG), ("FC6", "FC6", 0.055, 0.0, EEG), ("CP6", "CP6", 0.03, 0.055, EEG),
       ("Fpz", "Fpz (bias)", 0.06, -0.025, REF), ("A2", "A2 (reference)", 0.035, 0.085, REF)]
im, _ = image("elevated")
fig = plt.figure(figsize=(11, 7.4))
draw(fig.add_axes([0.01, 0.05, 0.70, 0.94]), "elevated", [], (0.03, 0.05), 10, TOP)
electrode_map(fig.add_axes([0.72, 0.30, 0.27, 0.42]))
fig.text(0.855, 0.745, "All ten positions, seen from above", ha="center", fontsize=9, color=INK)
for k, (c, t) in enumerate(((EEG, "EEG, used for speech decoding (8)"), (REF, "Reference (A2) and bias (Fpz)"))):
    fig.patches.append(matplotlib.patches.Circle((0.745 * 11, (0.25 - 0.04 * k) * 7.4), 0.055, transform=fig.dpi_scale_trans, fc=c, ec="none"))
    fig.text(0.757, 0.25 - 0.04 * k, t, fontsize=9, color=INK, va="center")
fig.text(0.5, 0.018, NOTE, ha="center", va="center", fontsize=7.5, color=GREY)
save(fig, "2_electrodes_and_wires")
PARTS = [
    ("lid_screw", "Lid screws, M2.5 (2)", "r", 0.07, INK), ("lid", "Lid", "r", 0.20, INK), ("cell", "Battery: one 500 mAh LiPo cell,\nremoved for charging", "r", 0.335, INK),
    ("tray", "Insulating tray between\nbattery and board", "r", 0.46, INK), ("radio", "Bluetooth module\nnRF52840", "r", 0.585, INK), ("pcb", "Earlier circuit board,\n62 × 47 mm", "r", 0.69, INK), ("base", "Base", "r", 0.82, INK),
    ("light_pipe", "Light pipe for\nstatus LED", "l", 0.14, INK), ("screw", "Nylon board screws (4)", "l", 0.47, INK), ("adc", "EEG converter\nADS1299, 8 channels", "l", 0.555, INK), ("plug_J2", "Electrode plug,\n10 lines", "l", 0.645, INK),
    ("grommet", "Cable grommet", "l", 0.735, INK), ("S1", "Power switch", "l", 0.82, INK), ("slider", "Power slider", "l", 0.93, INK),
]
single("exploded", "3_enclosure_exploded", 9, PARTS, (0.34, 0.36), size=10)

fig = plt.figure(figsize=(13.5, 11.4))
axes = [fig.add_axes(r) for r in ([0.01, 0.515, 0.50, 0.44], [0.53, 0.515, 0.46, 0.44], [0.01, 0.07, 0.50, 0.385], [0.53, 0.10, 0.46, 0.33])]
draw(axes[0], "worn", [
    ("Fpz", "Bias electrode, Fpz", "l", 0.20, REF), ("VEOG_U", "Eye electrodes\n(EOG)", "l", 0.42, AUX), ("EMG1_A", "Muscle electrodes\n(EMG)", "l", 0.72, AUX),
    ("cap_mid", "Stretch cap", "r", 0.03, INK), ("box", "Enclosure with\nboard and battery", "r", 0.14, INK), ("switch", "Power slider", "r", 0.27, INK), ("pad", "Foam pad", "r", 0.36, INK),
    ("webbing", "Straps sewn to the cap", "r", 0.45, INK), ("nape", "Size strap", "r", 0.56, INK), ("aux_leads", "EOG and EMG leads go\nto the same board", "r", 0.74, AUX)], (0.36, 0.48), 9.5,
    [("F7", "F7", 0.0, 0.085, EEG), ("FC5", "FC5", -0.085, -0.04, EEG), ("T7", "T7", 0.0, 0.085, EEG), ("CP5", "CP5", 0.06, 0.07, EEG)])
draw(axes[1], "elevated", [("plugs", "Ten touch-proof plugs", "l", 0.12, INK), ("grommet", "10-line cable\nto the board", "l", 0.42, INK), ("lid", "Enclosure", "l", 0.95, INK)], (0.42, 0.08), 9.5,
     [(k, t.split(" (")[0] if k != "A2" else "Reference, A2", dx, dy, c) for k, t, dx, dy, c in TOP if k not in ("FC5", "CP5")])
draw(axes[2], "exploded", [(k, t, s, y, c) for k, t, s, y, c in PARTS if k not in ("lid_screw", "light_pipe", "screw")], (0.95, 1.05), 9.5)
draw(axes[3], "section", [
    ("cap", "Cap with gel hole", "l", -0.12, INK), ("spring", "Foam spring ring", "l", 0.08, INK), ("base", "Holder base", "l", 0.28, INK), ("clamp", "Clamp ring", "l", 0.46, INK), ("fabric", "Cap fabric", "l", 0.64, INK),
    ("lead", "Lead", "r", -0.10, EEG), ("carrier", "Carrier, moves\n1.5 mm up or down", "r", 0.17, INK), ("gel", "Gel", "r", 0.42, INK), ("cup", "10 mm cup\nelectrode", "r", 0.65, EEG), ("scalp", "Scalp", "r", 0.88, INK)], (0.30, 0.34), 9.5)
TITLES = (("a", 0.015, 0.975, "Worn on the reference head"), ("b", 0.53, 0.975, "From above and behind"),
          ("c", 0.015, 0.480, "Enclosure with the earlier 62 × 47 mm board. The new 62 × 76 mm board does not fit yet"), ("d", 0.53, 0.480, "Section of one electrode holder"))
for letter, x, yt, title in TITLES:
    fig.text(x, yt, letter, fontsize=14, weight="bold", color=INK, va="center")
    fig.text(x + 0.02, yt, title, fontsize=11, color=INK, va="center")
y = 0.036
for x, c, t in ((0.03, EEG, "EEG, used for speech decoding (8)"), (0.30, REF, "Reference and bias (2)"), (0.50, AUX, "EOG and EMG, used only to find artifacts in validation (8), never for decoding")):
    fig.patches.append(matplotlib.patches.Circle((x * fig.get_figwidth(), y * fig.get_figheight()), 0.07, transform=fig.dpi_scale_trans, fc=c, ec="none"))
    fig.text(x + 0.012, y, t, fontsize=10.5, color=INK, va="center")
fig.text(0.5, 0.012, NOTE, ha="center", va="center", fontsize=9, color=GREY)
save(fig, "4_labeled_components")
