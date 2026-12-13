"""Paint pass: turn every character part into a FLAT painted image (the people in his style are flat pictures painted to
look 3D). The 3D shapes from build2 are only the painting reference: each part is rendered alone, front-on, orthographic,
under a fixed 'paint light' (soft key from the upper left, a narrow white strip light on the right for the shine line, a
cool rim from behind), onto a transparent background. Output: kit2/flat/<char>_<part>.png + flat.json with each image's
rectangle in character space (metres, x right, z up, root at the feet).
blender -b -P kit2/bake2.py -- [--chars taro,kenji] [--ppm 1600]"""
import bpy, sys, os, math, json
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build2 as B
import cast2 as C2
argv = B.argv; arg = B.arg; sc = B.sc
OUT = os.path.join(HERE, "flat"); os.makedirs(OUT, exist_ok=True)
PPM = float(arg("--ppm", "1600"))

for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
w = bpy.data.worlds.new("paintroom"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
w.node_tree.nodes["Background"].inputs["Strength"].default_value = float(arg("--amb", "0.55"))


def area(name, loc, aim, size, energy, color=(1, 1, 1), shape="SQUARE", sy=None):
    L = bpy.data.lights.new(name, "AREA"); L.energy = energy; L.color = color; L.shape = shape; L.size = size
    if sy is not None: L.size_y = sy
    o = B.link(bpy.data.objects.new(name, L)); o.location = loc
    o.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o


def lights(c):
    cx, cz = c
    area("key", (cx - 1.6, -2.2, cz + 1.8), (cx, 0, cz), 2.2, float(arg("--key", "90")), (1.0, 0.97, 0.92))
    area("shine", (cx + 1.25, -1.6, cz + 0.2), (cx, 0, cz), 0.06, float(arg("--shine", "25")), (1, 1, 1), "RECTANGLE", 2.4)
    area("rim", (cx + 1.0, 1.4, cz + 0.8), (cx, 0, cz), 0.8, float(arg("--rim", "30")), (0.75, 0.85, 1.0))


cd = bpy.data.cameras.new("cam"); cd.type = "ORTHO"; cam = B.link(bpy.data.objects.new("cam", cd)); sc.camera = cam
cam.rotation_euler = (math.radians(90), 0, 0)
sc.render.engine = "CYCLES"; sc.cycles.device = "GPU"; sc.cycles.samples = int(arg("--samples", "96")); sc.cycles.use_denoising = True
prefs = bpy.context.preferences.addons["cycles"].preferences
for t in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = t; prefs.get_devices()
        if any(d.type == t for d in prefs.devices):
            for d in prefs.devices: d.use = True
            break
    except Exception: pass
sc.render.film_transparent = True; sc.view_settings.view_transform = "Standard"; sc.render.resolution_percentage = 100
sc.render.image_settings.color_mode = "RGBA"


def world_bbox(objs):
    dg = bpy.context.evaluated_depsgraph_get(); lo = Vector((1e9,) * 3); hi = Vector((-1e9,) * 3)
    for o in objs:
        oe = o.evaluated_get(dg)
        for c in oe.bound_box:
            p = oe.matrix_world @ Vector(c); lo = Vector(map(min, lo, p)); hi = Vector(map(max, hi, p))
    return lo, hi


def shoot(objs, path, pad=0.02):
    keep = set()
    for o in objs:
        keep.add(o); keep.update(o.children_recursive)
    for o in bpy.data.objects:
        if o.type in ("MESH", "CURVE"): o.hide_render = o not in keep
    vis = [o for o in keep if o.type in ("MESH", "CURVE")]
    lo, hi = world_bbox(vis); lo -= Vector((pad, 0, pad)); hi += Vector((pad, 0, pad))
    wdt, hgt = hi.x - lo.x, hi.z - lo.z
    cam.location = ((lo.x + hi.x) / 2, -6.0, (lo.z + hi.z) / 2); cd.ortho_scale = max(wdt, hgt)
    sc.render.resolution_x = max(8, int(round(wdt * PPM))); sc.render.resolution_y = max(8, int(round(hgt * PPM)))
    for o in [x for x in bpy.data.objects if x.type == "LIGHT"]: bpy.data.objects.remove(o, do_unlink=True)
    lights(((lo.x + hi.x) / 2, (lo.z + hi.z) / 2))
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    return dict(png=os.path.basename(path), x0=lo.x, z0=lo.z, w=wdt, h=hgt)


meta = json.load(open(os.path.join(OUT, "flat.json"))) if os.path.exists(os.path.join(OUT, "flat.json")) else {}
names = arg("--chars", ",".join(C2.CAST.keys())).split(",")
for nm in names:
    for o in list(bpy.data.objects):
        if o.type != "CAMERA": bpy.data.objects.remove(o, do_unlink=True)
    B.character(nm, (0, 0, 0), "calm")
    P = B.PARTS[nm]; ob = bpy.data.objects
    m = {}
    m["body"] = shoot([ob[nm + "_body"], ob[nm + "_body_ink"]], os.path.join(OUT, f"{nm}_body.png"))
    m["head"] = shoot([ob[nm + "_head"]], os.path.join(OUT, f"{nm}_head_lit.png"), pad=0.0)   # rect only; the head image itself is painted by head_paint.py
    m["head"]["png"] = f"{nm}_head.png"
    for extra in ("_hat", "_topknot", "_bun"):
        if (nm + extra) in ob:
            o_ = ob[nm + extra]
            if extra == "_hat": o_.rotation_euler.x = math.radians(float(arg("--hattilt", "-24")))   # painted a little from above so the crown reads
            wb = w.node_tree.nodes["Background"].inputs["Strength"]; keep_amb = wb.default_value; wb.default_value = keep_amb * 0.3
            m[extra[1:]] = shoot([o_], os.path.join(OUT, f"{nm}{extra}.png"), pad=0.01); wb.default_value = keep_amb
    # face stickers are flat drawings already: record where the head card sits so they line up with the painted head
    hd = ob[nm + "_head"]; bpy.context.view_layer.update(); hw = hd.matrix_world.translation
    S = C2.CAST[nm]; H = B.META[nm]["head"]
    m["face_box"] = dict(cx=hw.x, cz=hw.z, w=H["w"], h=H["hgt"])
    m["faces"] = B.META[nm]["faces"]
    m["rig"] = dict(legs=S["legs"], H=S["H"], R=S["R"], D=S["D"], zs=P["zs"], neck_z=P["neck"].matrix_world.translation.z,
                    arms={str(sx): [list(v) for v in P["arms"][sx]["rest"]] for sx in (-1, 1)},
                    legs_rest={str(sx): [list(v) for v in P["legs"][sx]["rest"]] for sx in (-1, 1)})
    meta[nm] = m; print("baked", nm, {k: v["png"] for k, v in m.items() if isinstance(v, dict) and "png" in v})
# shared painted ball (hand) and flattened ball (foot)
for o in list(bpy.data.objects):
    if o.type != "CAMERA": bpy.data.objects.remove(o, do_unlink=True)
limb = B.principled("limb_black_p", "#1b1920", rough=0.3, coat=0.5, coat_rough=0.08)
hb = B.ball("hand", (0, 0, 0), 0.042, limb); meta["_hand"] = shoot([hb], os.path.join(OUT, "_hand.png"), pad=0.004)
fb = B.ball("foot", (0, 0, 0), 0.035, limb, 0.6); fb.scale = (1.25, 1, 0.6); meta["_foot"] = shoot([fb], os.path.join(OUT, "_foot.png"), pad=0.004)
json.dump(meta, open(os.path.join(OUT, "flat.json"), "w"), indent=1)
print("flat parts ->", OUT)
