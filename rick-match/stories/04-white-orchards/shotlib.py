"""Shot cache (2026-12-02): bake a clip once, re-render it many times.

The clip scripts set some of the scene in Python every frame: toon cards, limbs, face images, the hat, the sky rotation,
lights and DOF. Keyframed things (cows, herd, camera) already live in the .blend. A recorder steps through the frames
after the clip script has solved everything. It stores every value that Python changed, per frame, in a pickle next to a
saved .blend. The render run opens that .blend, applies the stored values each frame and renders. No solving, no herd.

    rec = Recorder(); for f in frames: <pose f>; rec.grab(f)     ->  rec.save(path_pkl)
    st = State(path_pkl); st.apply(f)                            ->  the scene as it was at frame f
"""
import bpy, pickle, os
import numpy as np

MESH_MAX_V = 4000      # meshes bigger than this are never posed in python (grass, terrain)


def _rot(o):
    if o.rotation_mode == "QUATERNION": return ("Q", tuple(o.rotation_quaternion))
    if o.rotation_mode == "AXIS_ANGLE": return ("A", tuple(o.rotation_axis_angle))
    return ("E", tuple(o.rotation_euler), o.rotation_mode)


def _set_rot(o, r):
    if r[0] == "Q": o.rotation_mode = "QUATERNION"; o.rotation_quaternion = r[1]
    elif r[0] == "A": o.rotation_mode = "AXIS_ANGLE"; o.rotation_axis_angle = r[1]
    else: o.rotation_mode = r[2]; o.rotation_euler = r[1]


def _socket_vals(nt):
    out = {}
    for n in nt.nodes:
        for i, s in enumerate(n.inputs):
            if s.is_linked or not hasattr(s, "default_value"): continue
            v = s.default_value
            try: v = tuple(v)
            except TypeError: pass
            if isinstance(v, (float, int, tuple)): out[(n.name, i)] = v
    return out


def snapshot():
    """everything python posing can touch, as plain values"""
    S = {"obj": {}, "curve": {}, "mesh": {}, "img": {}, "world": {}, "light": {}, "cam": {}}
    # 2026-12-02 fix: data shared by several objects (the r5 shadow twins share their part's curve/mesh) is recorded ONCE,
    # under the first object that owns it - "users == 1" silently dropped every limb curve, so the limbs froze in the render
    # while the hands and feet moved (user: "their hands need to be attached to their arms")
    seen = set()
    def _first(o):
        if o.data is None or o.data.library is not None: return False
        k = o.data.as_pointer()
        if k in seen: return False
        seen.add(k); return True
    for o in sorted(bpy.data.objects, key=lambda o: (o.name.endswith("_shd"), o.name)):
        S["obj"][o.name] = (tuple(o.location), _rot(o), tuple(o.scale), o.hide_render, o.hide_viewport)
        if o.type in ("CURVE", "MESH") and not _first(o): continue
        if o.type == "CURVE":
            pts = []
            for sp in o.data.splines:
                for b in sp.bezier_points:
                    pts.append((tuple(b.co), tuple(b.handle_left), tuple(b.handle_right), b.handle_left_type, b.handle_right_type))
            S["curve"][o.name] = (tuple(pts), o.data.bevel_depth)
        elif o.type == "MESH" and len(o.data.vertices) <= MESH_MAX_V:
            a = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", a)
            S["mesh"][o.name] = a
        elif o.type == "LIGHT":
            S["light"][o.name] = (o.data.energy, tuple(o.data.color))
        elif o.type == "CAMERA":
            d = o.data; S["cam"][o.name] = (d.lens, d.dof.use_dof, d.dof.focus_distance, d.dof.aperture_fstop)
    for m in bpy.data.materials:
        if m.node_tree:
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE":
                    S["img"][(m.name, n.name)] = (n.image.filepath if n.image else None, n.image.name if n.image else None)
    w = bpy.context.scene.world
    if w and w.node_tree: S["world"] = _socket_vals(w.node_tree)
    return S


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b)
    return a == b


class Recorder:
    """frame 1 is kept whole; every later frame keeps only what differs from it (memory stays small)"""
    def __init__(self):
        self.f0 = None; self.diff = {}

    def grab(self, f):
        bpy.context.view_layer.update(); S = snapshot()
        if self.f0 is None: self.fs0 = f; self.f0 = S; self.diff[f] = {c: {} for c in S}; return
        self.diff[f] = {c: {k: v for k, v in S[c].items() if k not in self.f0[c] or not _same(v, self.f0[c][k])} for c in S}

    def save(self, path):
        var = {c: sorted(set().union(*[set(d[c]) for d in self.diff.values()]), key=str) for c in self.f0}
        frames = {f: {c: {k: d[c].get(k, self.f0[c].get(k)) for k in var[c]} for c in var} for f, d in self.diff.items()}
        with open(path, "wb") as fh: pickle.dump({"frames": frames}, fh, protocol=4)
        n = {c: len(v) for c, v in var.items()}
        print("SHOT recorded %d frames, varying %s -> %s" % (len(frames), n, path), flush=True)
        return n


class State:
    def __init__(self, path):
        with open(path, "rb") as fh: self.data = pickle.load(fh)
        self.frames = self.data["frames"]

    def apply(self, f):
        S = self.frames[f]; D = bpy.data
        for nm, (loc, rot, scl, hr, hv) in S["obj"].items():
            o = D.objects.get(nm)
            if o is None: continue
            o.location = loc; _set_rot(o, rot); o.scale = scl; o.hide_render = hr; o.hide_viewport = hv
        for nm, (pts, bev) in S["curve"].items():
            o = D.objects.get(nm)
            if o is None: continue
            bp = [b for sp in o.data.splines for b in sp.bezier_points]
            for b, (co, hl, hr_, tl, tr) in zip(bp, pts):
                b.handle_left_type = tl; b.handle_right_type = tr; b.co = co; b.handle_left = hl; b.handle_right = hr_
            o.data.bevel_depth = bev
        for nm, a in S["mesh"].items():
            o = D.objects.get(nm)
            if o is None or a is None: continue
            o.data.vertices.foreach_set("co", a); o.data.update()
        for (mn, nn), (fp, inm) in S["img"].items():
            m = D.materials.get(mn); n = m.node_tree.nodes.get(nn) if m and m.node_tree else None
            if n is None: continue
            img = D.images.load(bpy.path.abspath(fp), check_existing=True) if fp else (D.images.get(inm) if inm else None)
            n.image = img
        w = bpy.context.scene.world
        for (nn, i), v in S["world"].items():
            n = w.node_tree.nodes.get(nn)
            if n is not None: n.inputs[i].default_value = v
        for nm, (e, col) in S["light"].items():
            o = D.objects.get(nm)
            if o is not None: o.data.energy = e; o.data.color = col
        for nm, (lens, ud, fd, fs) in S["cam"].items():
            o = D.objects.get(nm)
            if o is not None: d = o.data; d.lens = lens; d.dof.use_dof = ud; d.dof.focus_distance = fd; d.dof.aperture_fstop = fs
        bpy.context.view_layer.update()


# ---------------------------------------------------------------- 2026-12-02 clip A: camera that lands, and sub-frame states
def _smoother(t): t = max(0.0, min(1.0, t)); return t * t * t * (t * (t * 6 - 15) + 10)


class EaseCam:
    """Rick's 'move, land, hold': every segment between two keys eases out of the first and INTO the second (zero speed at
    each key), so a push lands composed and holds. keys: (frame, loc, look_at, lens). A key repeated = a hold."""
    def __init__(self, keys):
        from mathutils import Vector
        self.k = [(float(f), Vector(l), Vector(a_), float(n)) for f, l, a_, n, *_ in keys]

    def at(self, f):
        K = self.k
        if f <= K[0][0]: return K[0][1].copy(), K[0][2].copy(), K[0][3]
        if f >= K[-1][0]: return K[-1][1].copy(), K[-1][2].copy(), K[-1][3]
        i = max(j for j in range(len(K) - 1) if K[j][0] <= f)
        u = _smoother((f - K[i][0]) / (K[i + 1][0] - K[i][0]))
        return K[i][1].lerp(K[i + 1][1], u), K[i][2].lerp(K[i + 1][2], u), K[i][3] + (K[i + 1][3] - K[i][3]) * u


def _lerp_v(a, b, w):
    if a is None or b is None: return a if w < 0.5 else b
    if isinstance(a, np.ndarray): return a + (b - a) * w if a.shape == b.shape else (a if w < 0.5 else b)
    if isinstance(a, (int, float)) and not isinstance(a, bool): return a + (b - a) * w
    if isinstance(a, tuple) and a and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a) and len(a) == len(b):
        return tuple(x + (y - x) * w for x, y in zip(a, b))
    return a if w < 0.5 else b


def _lerp_state(A, B, w):
    """frame-to-frame blend for motion-blur instants: numbers and vectors lerp, flags and images take the nearer frame.
    Rotations: quaternions lerp componentwise (normalised by Blender), fine for the small per-frame steps of a shutter."""
    if w <= 0: return A
    if w >= 1: return B
    out = {}
    for cat, d in A.items():
        db = B.get(cat, {}); o = {}
        for k, va in d.items():
            vb = db.get(k)
            if cat == "obj" and va is not None and vb is not None:
                (l0, r0, s0, h0, v0), (l1, r1, s1, h1, v1) = va, vb
                r_ = (r0[0], _lerp_v(r0[1], r1[1], w)) + tuple(r0[2:]) if r0[0] == r1[0] else (r0 if w < 0.5 else r1)
                o[k] = (_lerp_v(l0, l1, w), r_, _lerp_v(s0, s1, w), h0 if w < 0.5 else h1, v0 if w < 0.5 else v1)
            elif cat == "curve" and va is not None and vb is not None:
                pts = tuple((_lerp_v(p[0], q[0], w), _lerp_v(p[1], q[1], w), _lerp_v(p[2], q[2], w), p[3], p[4]) for p, q in zip(va[0], vb[0]))
                o[k] = (pts, _lerp_v(va[1], vb[1], w))
            elif cat == "light" and va is not None and vb is not None:
                o[k] = (_lerp_v(va[0], vb[0], w), _lerp_v(va[1], vb[1], w))
            elif cat in ("cam", "world") and va is not None and vb is not None:
                o[k] = tuple(_lerp_v(x, y, w) for x, y in zip(va, vb)) if isinstance(va, tuple) else _lerp_v(va, vb, w)
            else:
                o[k] = _lerp_v(va, vb, w)
        out[cat] = o
    return out


def apply_at(state, ff):
    """apply the recorded scene at a fractional frame (motion-blur instants)"""
    f0 = int(np.floor(ff)); w = ff - f0; fs = state.frames
    if f0 not in fs: f0 = min(fs, key=lambda f: abs(f - ff)); w = 0.0
    f1 = f0 + 1 if (f0 + 1) in fs else f0
    S0 = fs[f0]; S = _lerp_state(S0, fs[f1], w) if f1 != f0 else S0
    state.frames[-999] = S; state.apply(-999); del state.frames[-999]


def _ease_key_camera(self, cam, frames):
    cam.rotation_mode = "QUATERNION"
    for f in frames:
        l, a_, n = self.at(f); cam.location = l; cam.rotation_quaternion = (a_ - l).to_track_quat("-Z", "Y"); cam.data.lens = n
        cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f); cam.data.keyframe_insert("lens", frame=f)
EaseCam.key_camera = _ease_key_camera
