"""Render the figures with Blender Cycles. Needs the output of build.sh.

  Blender -b -P render.py -- <work dir> <figure> [scale] [samples]
Figures: worn, elevated, exploded, section. Output: <work dir>/render_<figure>.png (transparent) and .json (label anchors).
"""
import json
import math
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1:]
WORK, FIG = Path(args[0]), args[1]
SCALE = float(args[2]) if len(args) > 2 else 1.0
SAMPLES = int(args[3]) if len(args) > 3 else 192
ROOT = Path(__file__).resolve().parent.parent
M = json.loads((WORK / "scene/manifest.json").read_text())
ENC = Matrix(M["enclosure_matrix"])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def rgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c] + [1]


ROUGH = {"fabric": 0.95, "band": 0.9, "strap": 0.85, "foam": 0.95, "rubber": 0.7, "silver": 0.28, "metal": 0.3, "cell": 0.38, "skin": 0.6, "adhesive": 0.7, "gel": 0.15, "clear": 0.05}
METAL = {"silver": 1.0, "metal": 1.0, "cell": 0.6}
cache = {}


def material(g):
    if g in cache:
        return cache[g]
    m = bpy.data.materials.new(g)
    m.use_nodes = True
    nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = rgb(M["colour"][g])
    b.inputs["Roughness"].default_value = ROUGH.get(g, 0.45)
    b.inputs["Metallic"].default_value = METAL.get(g, 0)
    b.inputs["Specular"].default_value = 0.35
    bump = nt.nodes.new("ShaderNodeBump")
    geo = nt.nodes.new("ShaderNodeTexCoord")
    if g in ("fabric", "band", "strap", "foam"):  # knit, or the cells of the foam
        if g == "foam":
            t = nt.nodes.new("ShaderNodeTexNoise")
            t.inputs["Scale"].default_value = 1.1
            out = t.outputs["Fac"]
            bump.inputs["Distance"].default_value = 0.35
            nt.links.new(geo.outputs["Object"], t.inputs["Vector"])
        else:
            waves = []
            for axis in ("Z", "DIAGONAL"):
                t = nt.nodes.new("ShaderNodeTexWave")
                t.bands_direction = axis
                t.inputs["Scale"].default_value = 0.42
                t.inputs["Distortion"].default_value = 0.4
                nt.links.new(geo.outputs["Object"], t.inputs["Vector"])
                waves.append(t.outputs["Fac"])
            mul = nt.nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            nt.links.new(waves[0], mul.inputs[0])
            nt.links.new(waves[1], mul.inputs[1])
            out = mul.outputs[0]
            bump.inputs["Distance"].default_value = 0.25
            b.inputs["Sheen"].default_value = 0.4
        bump.inputs["Strength"].default_value = 0.5
        nt.links.new(out, bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    elif g in ("shell", "tray", "holder", "eeg", "bias", "plug", "dark"):  # soft edges, as on a real moulded or printed part
        bev = nt.nodes.new("ShaderNodeBevel")
        bev.inputs["Radius"].default_value = 0.25
        nt.links.new(bev.outputs["Normal"], b.inputs["Normal"])
    if g in ("clear", "gel"):
        b.inputs["Transmission"].default_value = 0.85 if g == "clear" else 0.5
    if g == "skin":
        b.inputs["Specular"].default_value = 0.25
    cache[g] = m
    return m


def load(path, group, matrix=None):
    bpy.ops.import_mesh.stl(filepath=str(path))
    o = bpy.context.object
    bpy.ops.object.shade_smooth()
    o.data.use_auto_smooth = True
    o.data.auto_smooth_angle = math.radians(180 if group in ("skin_head", "fabric") else 32)
    o.data.materials.append(material("skin" if group == "skin_head" else group))
    if matrix:
        o.matrix_world = matrix
    return o


def load_board(matrix):
    bpy.ops.import_scene.gltf(filepath=str(WORK / "pcb.glb"))
    ox, oy = M["pcb_origin"]
    place = matrix @ Matrix.Translation((-ox, oy, 0)) @ Matrix.Scale(1000, 4)
    for o in [o for o in bpy.context.selected_objects if o.parent is None]:
        o.matrix_world = place @ o.matrix_world


def area(loc, size, power, target):
    lamp = bpy.data.lights.new("a", "AREA")
    lamp.size, lamp.energy = size, power
    o = bpy.data.objects.new("a", lamp)
    scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def camera(direction, target, dist, lens, up="Y", roll=0.0):
    c = bpy.data.cameras.new("c")
    c.lens, c.clip_end, c.clip_start = lens, 20000, 1
    o = bpy.data.objects.new("c", c)
    scene.collection.objects.link(o)
    d = Vector(direction).normalized()
    o.location = Vector(target) + d * dist
    o.rotation_euler = (-d).to_track_quat("-Z", up).to_euler()
    o.rotation_euler.rotate_axis("Z", math.radians(roll))
    scene.camera = o


anchors = {}
size = (3600, 3000)
if FIG in ("worn", "elevated"):
    load(ROOT / "reference/head_reference.stl", "skin_head")
    for n, g in M["parts"].items():
        if n.startswith("wear.") or n in ("enc.base", "enc.lid", "enc.slider", "enc.grommet", "enc.light_pipe", "enc.lid_screw_1", "enc.lid_screw_2"):
            load(WORK / f"scene/{n}.stl", g, ENC if n.startswith("enc.") else None)
    E = json.loads((ROOT / "reference/electrodes.json").read_text())["electrodes"]
    anchors = {k: Vector(v["pos"]) + 9.5 * Vector(v["normal"]) * (1 if v["group"] in ("eeg", "bias") else 0.25) for k, v in E.items()}
    anchors |= {"A2": Vector((86, 0, -38)), "enclosure": ENC @ Vector((40, -11, 12)), "lid": ENC @ Vector((45, 30, 16)), "switch": ENC @ Vector((31, -12, 4)), "pad": ENC @ Vector((30, -7, -9)), "grommet": ENC @ Vector((-13, 32, 4)),
                "cap_mid": Vector((-52, 10, 91)), "nape": Vector((-32, -75, -26)), "box": ENC @ Vector((-6, -11, 12)), "webbing": ENC @ Vector((48, -17, -6)), "aux_leads": Vector((-55, -30, -57))}
    clip = [o for o in scene.objects if o.name.startswith("wear.T7.plug")]
    anchors["plugs"] = sum((Vector(v) for v in clip[0].bound_box), Vector()) / 8
    if FIG == "worn":
        size = (3600, 3300)
        camera((-0.90, 0.46, 0.13), (0, -8, 4), 1450, 172)
        area((-900, 900, 900), 900, 2.6e7, (0, 0, 0)), area((-1100, -700, 500), 900, 1.2e7, (0, 0, 0)), area((700, 900, 300), 900, 0.7e7, (0, 0, 0))
    else:
        size = (3600, 3300)
        camera((0.40, -0.58, 0.95), (4, -24, 48), 1450, 185)
        area((-900, -400, 1300), 900, 2.6e7, (0, 0, 40)), area((800, -900, 700), 900, 1.0e7, (0, 0, 40)), area((-200, 1100, 700), 900, 0.8e7, (0, 0, 40))
elif FIG == "exploded":
    size = (3000, 3900)
    LIFT = {"base": 0, "pcb": 34, "switch_S1": 34, "plug_J2": 34, "plug_J1": 34, "screw": 50, "tray": 68, "cell": 92, "lid_screw": 148, "lid": 122, "light_pipe": 122, "slider": 0, "grommet": 0, "cable_tie": 20}
    SIDE = {"slider": (0, -22, 0), "grommet": (-24, 0, 0), "grommet_top": (-24, 0, 9), "plug_J1": (0, -16, 0), "plug_J2": (-16, 0, 0)}
    for n, g in M["parts"].items():
        if n.startswith("enc.") and "cell_lead" not in n:
            k = n[4:]
            key = next(q for q in sorted(LIFT, key=len, reverse=True) if k.startswith(q))
            off = Vector((0, 0, LIFT[key])) + Vector(SIDE.get(k, (0, 0, 0)))
            load(WORK / f"scene/{n}.stl", g, Matrix.Translation(off))
    load_board(Matrix.Translation((0, 0, LIFT["pcb"])))
    P = lambda x, y, z, k: Vector((x, y, z + LIFT[k])) + Vector(SIDE.get(k, (0, 0, 0)))
    anchors = {"lid": P(64, 20, 13, "lid"), "lid_screw": P(59.5, -5.2, 15, "lid_screw"), "cell": P(44, 25, 11, "cell"), "tray": P(62.5, 30, 8, "tray"), "pcb": P(62, 20, 1, "pcb"),
               "adc": P(33, 30, 2.7, "pcb"), "radio": P(55, 32, 3.6, "pcb"), "J2": P(2, 27, 5, "pcb"), "plug_J2": P(-1, 27, 4, "plug_J2"), "plug_J1": P(54, 0, 4, "plug_J1"), "S1": P(28, 4, 5, "pcb"), "base": P(64.5, 25, 2, "base"),
               "slider": P(31, -11, 4, "slider"), "grommet": P(-12, 26, 4, "grommet"), "post": P(59, 3, 0, "base"), "screw": P(3, 3, 3, "screw"), "light_pipe": P(56.5, 18.8, 16.6, "lid"), "J1": P(55, 4, 5, "pcb")}
    camera((0.62, -1.0, 0.72), (25, 17, 73), 1500, 262)
    area((500, -900, 900), 700, 1.5e7, (26, 20, 80)), area((-900, -300, 600), 700, 0.8e7, (26, 20, 80)), area((400, 900, 700), 700, 0.7e7, (26, 20, 80))
else:
    size = (3600, 2100)
    for n, g in M["parts"].items():
        if n.startswith("sec."):
            load(WORK / f"scene/{n}.stl", g)
    anchors = {"cap": (-10.3, 0, 7.9), "spring": (-7.3, 0, 6.9), "base": (-8.7, 0, 4.9), "clamp": (-10.2, 0, 3.8), "fabric": (-16, 0, 2.6), "carrier": (4.2, 0, 4.3), "cup": (4.4, 0, 1.2), "gel": (0, 0, 4.6),
               "scalp": (16, 0, -2.5), "lead": (14, 0, 5.2)}
    anchors = {k: Vector(v) for k, v in anchors.items()}
    camera((0.0, -1.0, 0.30), (0.6, 0, 3.0), 420, 300)
    area((-120, -300, 260), 220, 9e5, (0, 0, 0)), area((260, -260, 200), 220, 5e5, (0, 0, 0)), area((0, 200, 300), 220, 4e5, (0, 0, 0))

w = bpy.data.worlds.new("w")
scene.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.42
r = scene.render
r.engine, r.film_transparent = "CYCLES", True
r.resolution_x, r.resolution_y, r.resolution_percentage = *size, int(100 * SCALE)
c = scene.cycles
c.samples, c.use_denoising, c.max_bounces = SAMPLES, True, 6
scene.view_settings.view_transform, scene.view_settings.look = "Filmic", "Medium High Contrast"
scene.view_settings.exposure = -0.12
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
c.device = "GPU"
r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGBA"
r.filepath = str(WORK / f"render_{FIG}.png")
bpy.context.view_layer.update()
pix = {}
for k, p in anchors.items():
    q = world_to_camera_view(scene, scene.camera, p)
    pix[k] = [round(q.x * size[0]), round((1 - q.y) * size[1])]
(WORK / f"render_{FIG}.json").write_text(json.dumps({"size": size, "anchors": pix}))
bpy.ops.render.render(write_still=True)
