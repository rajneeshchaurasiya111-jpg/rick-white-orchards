"""Render a baked shot (2026-12-02): no solving, no herd, no rebuild. Opens <shot>/shot.blend, applies state.pkl per frame,
optionally swaps in a camera from a cam.json (FlowCamL keys), renders only --frames and copies every other frame from
--base (the previous version's frame folder) so the new folder is a complete clip. Never writes into an existing folder.
blender -b -y --factory-startup -P shot_render.py -- --shot DIR --out NEWDIR [--frames 80-107] [--cam cam.json]
                                                     [--base OLDDIR] [--pct 50] [--samples 8]"""
import bpy, os, sys, time, json, shutil
t00 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(ROOT, "kit2"), os.path.join(HERE, "rig")):
    if p not in sys.path: sys.path.insert(0, p)
a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
def arg(k, d=None): return a[a.index(k) + 1] if k in a else d
SHOT = os.path.abspath(arg("--shot")); OUT = os.path.abspath(arg("--out"))
assert not os.path.exists(OUT) or not os.listdir(OUT), "out folder exists and is not empty (never overwrite): %s" % OUT
os.makedirs(OUT, exist_ok=True)
META = json.load(open(os.path.join(SHOT, "meta.json")))
NF = META["nf"]
# guard 1: the shot must be baked from the scripts as they are now (an acting fix without a re-bake would render old motion)
import hashlib
_stale = [rel for rel, h in META.get("sources", {}).items()
          if not os.path.exists(os.path.join(ROOT, rel)) or hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest() != h]
if not META.get("sources"): _stale = ["(shot has no source fingerprints: re-bake it)"]
if _stale and "--stale-ok" not in a:
    print("SHOTR STALE: these files changed after the bake, re-bake first (or pass --stale-ok for camera-only tests):", _stale, flush=True); sys.exit(2)
fr = arg("--frames", "1-%d" % NF)
FRAMES = [f for part in fr.split(",") for f in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])]

bpy.ops.wm.open_mainfile(filepath=os.path.join(SHOT, "shot.blend"))
from mathutils import Vector
import shotlib as SL, r4lib as R4
sc = bpy.context.scene; cam = sc.camera
try:
    pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices()
    for d in pr.devices: d.use = True
except Exception as e: print("gpu", e)
sc.cycles.device = "GPU"
sc.render.resolution_percentage = int(arg("--pct", META["pct"])); sc.cycles.samples = int(arg("--samples", META["spp"]))
sc.render.use_persistent_data = True
ST = SL.State(os.path.join(SHOT, "state.pkl"))
for _xf in [x for i, x in enumerate(a) if i > 0 and a[i - 1] == "--extra"]:   # scene additions for this render (e.g. clip A's mounds)
    _xg = dict(globals()); exec(compile(open(_xf, encoding="utf-8").read(), _xf, "exec"), _xg); print("SHOTR extra", _xf, flush=True)
PATH = None; CFROM = 1; FSTOP = 4.0
if arg("--cam"):
    CJ = json.load(open(arg("--cam"))); FSTOP = CJ.get("fstop", 4.0); CFROM = int(CJ.get("from", 1))
    _K = [(k[0], Vector(k[1]), Vector(k[2]), k[3]) for k in CJ["keys"]]
    import camlib as _CL
    PATH = SL.EaseCam(_K) if CJ.get("flow") == "ease" else _CL.EaseTurn(_K) if CJ.get("flow") == "ease_turn" else R4.FlowCamL(_K)
    cam.rotation_mode = "QUATERNION"   # keyed camera stays for frames before CFROM; from CFROM the override is set after each frame_set
# a keyed camera (the bake keys it every frame) would be re-applied by Blender at render time over the override, so with an
# override its actions come off the camera and the keyed values are evaluated by hand for frames before CFROM
def _fcs(idb):
    ad = getattr(idb, "animation_data", None); act = ad.action if ad else None
    if not act: return []
    if hasattr(act, "fcurves"): return list(act.fcurves)
    return [fc for l in act.layers for st in l.strips for cb in st.channelbags for fc in cb.fcurves]
_KEYED = []
if PATH:
    _KEYED = [(cam, fc) for fc in _fcs(cam)] + [(cam.data, fc) for fc in _fcs(cam.data)]
    for _idb in (cam, cam.data):
        if _idb.animation_data: _idb.animation_data.action = None
    print("SHOTR camera override: %d keyed camera channels now evaluated by hand before f%d" % (len(_KEYED), CFROM), flush=True)
def cam_to(ff):   # camera at a (fractional) frame: the override from CFROM on, else what the bake recorded / keyed
    if PATH and ff >= CFROM - 0.5:
        l_, a_, n_ = PATH.at(ff); cam.location = l_; cam.rotation_quaternion = (a_ - l_).to_track_quat("-Z", "Y")
        cam.data.lens = n_; cam.data.dof.aperture_fstop = FSTOP; cam.data.dof.focus_distance = max(0.3, (a_ - l_).length)
        return True
    for _idb, _fc in _KEYED:
        _v = _fc.evaluate(ff)
        if _fc.data_path in ("lens",): setattr(_idb, _fc.data_path, _v)
        else: getattr(_idb, _fc.data_path)[_fc.array_index] = _v
    return False
# guard 2: camera clearance on every frame to be rendered, before any render (the full run's checks, for the fast route)
from mathutils import Vector as _V
_CAMOBJ = None
def _cam_set(f):
    global _CAMOBJ
    sc.frame_set(f); ST.apply(f)
    cam_to(f)
    bpy.context.view_layer.update()
HEADS = [o for o in bpy.data.objects if o.type == "ARMATURE" and "Head" in o.pose.bones and not o.hide_render]
MIN_HEAD = float(arg("--min-head", "0.9")); worst = (9e9, None, None); inside = []
for f in FRAMES:
    _cam_set(f); cl = cam.matrix_world.translation
    for o in HEADS:
        if o.hide_render: continue
        d = (o.matrix_world @ o.pose.bones["Head"].head - cl).length
        if d < worst[0]: worst = (d, o.name, f)
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render or not o.visible_get(): continue
        bb = [o.matrix_world @ _V(c) for c in o.bound_box]; lo = _V([min(v[i] for v in bb) for i in range(3)]); hi = _V([max(v[i] for v in bb) for i in range(3)])
        if (hi - lo).length > 12 or (hi - lo).length < 0.3: continue
        if all(lo[i] - 0.1 <= cl[i] <= hi[i] + 0.1 for i in range(3)): inside.append((f, o.name))
print("SHOTR CHK camera nearest cow head %.2f m (%s, f%s); camera inside %d object boxes %s" % (worst[0], worst[1], worst[2], len(inside), inside[:6]), flush=True)
if (worst[0] < MIN_HEAD or inside) and "--clip-ok" not in a:
    print("SHOTR CAMERA CLIPS: fix cam.json (or --clip-ok to render anyway)", flush=True); sys.exit(3)
print("SHOTR ready in %.1fs (%d frames to render, camera %s)" % (time.time() - t00, len(FRAMES), "from " + arg("--cam") if PATH else "baked"), flush=True)

# motion blur (--mblur): the same real shutter as the clip scripts (toonrig.render_mblur, 0.4-frame shutter, adaptive
# instants), with every instant's scene blended from the recorded frames and the camera taken at the fractional frame
import toonrig as TR
MB = arg("--mblur", "0") != "0"
MB_SUBS = (-0.2, 0.0, 0.2) if MB else (0.0,)
MB_SPP = max(8, int(round(sc.cycles.samples * 0.45))) if MB else None
_VAR = [bpy.data.objects.get(n) for n in list(ST.frames[min(ST.frames)]["obj"].keys())[:60]]
_VAR = [o for o in _VAR if o is not None]
def trk():
    pts = [o.matrix_world.translation.copy() for o in _VAR]
    l_ = cam.matrix_world.translation; fw = cam.matrix_world.to_3x3() @ Vector((0, 0, -1)); d_ = max(1.0, cam.data.dof.focus_distance)
    c_ = l_ + fw * d_; rx = cam.matrix_world.to_3x3() @ Vector((1, 0, 0)); uy = cam.matrix_world.to_3x3() @ Vector((0, 1, 0))
    return pts + [c_ + rx * sx * d_ * 0.4 + uy * sy * d_ * 0.6 for sx in (-1, 0, 1) for sy in (-1, 0, 1)]
def pose_fn(f_, sub):
    ff = f_ + sub; SL.apply_at(ST, ff); cam_to(ff)
for f in FRAMES:
    t1 = time.time()
    TR.render_mblur(sc, os.path.join(OUT, "f%04d.png" % f), f, pose_fn, MB_SUBS, MB_SPP, trk if MB else None, step=0.01, n_max=5)
    print("SHOTR frame %d  %.1fs" % (f, time.time() - t1), flush=True)

BASE = arg("--base")
if BASE:
    n = 0
    for f in range(1, NF + 1):
        if f in FRAMES: continue
        src_ = os.path.join(BASE, "f%04d.png" % f)
        if os.path.exists(src_): shutil.copy2(src_, os.path.join(OUT, "f%04d.png" % f)); n += 1
    print("SHOTR copied %d unchanged frames from %s" % (n, BASE), flush=True)
print("SHOTR DONE %.1fs total" % (time.time() - t00), flush=True)
