"""The character rig (Blender side). ONE rig for every person; their outfit (rig/parts/<role>) hangs on its bones.

Skeleton (head units, painter y-down converted to rig y-up, feet at 0): root -> hips -> spine/body -> neck -> head -> hat,
shoulders -> upper arm -> forearm -> hand (2-bone IK, elbow pole), hips -> thigh -> shin -> foot (2-bone IK, knee pole).
Everything lives in the card plane, which faces the camera exactly (cards-face-camera rule); world-attached hands and feet
(grips, the ground) are solved on the camera's view of them and placed at their true depth, so they really hold the thing.

Controls (key them per shot with Toon.key(frame, **channels)); interpolation is monotone cubic (no accidental wobble), so
overshoots and settles are keyed on purpose:
  body:  lean (deg, + = top to screen right), squash (1 rest, >1 stretch), hop (up, head units), dx (sideways shift),
         turn (0 front .. 1 side: narrows the body)
  head:  tilt (deg), hdx, hdy (offset from the neck), hsq (head squash)
  hat:   hat_lift, hat_tilt (on top of the automatic lag)
  arms:  aLx aLy / aRx aRy  hand targets (rig plane, relative to the root), gL / gR blend 0..1 to the world grab target
         eL / eR elbow pole side (+1 out/down, -1 in/up), front arms: fL / fR (>0.5 = in front of the body)
  legs:  lLx lLy / lRx lRy  foot targets, pL / pR blend to the world plant target, kL / kR knee pole (+1 = toward dir)
  dir:   which way he faces on screen for feet/knees (+1 right, -1 left)
  face:  eo ew arc look brow brow_lift mo_open mo_smile mo_wide mo_asym mo_teeth red sweat vein
Automatic life on top (never a still frame): breathing, a slow sway, blinks, the hat lagging the head on a spring."""
import bpy, os, json, math, random, subprocess, sys
from mathutils import Vector, Quaternion, Matrix
HERE = os.path.dirname(os.path.abspath(__file__)); STORY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import flatshade

INK = (0.0103, 0.0075, 0.0144, 1.0)   # #1b1622 linear
LW = 0.09                              # (old) noodle limb width (head units)
# r3d (user: "their limbs are just way too thin, you can't really see what they're doing... thicken that out"):
# limbs are sleeve/trouser-coloured tubes with an ink outline, so they read against the body, the ground and each other
ARM_R, LEG_R, OUT_R = 0.105, 0.125, 0.04      # (r3d first pass: coloured sleeves - user: "too thick... still supposed to be black stick figures")
ARM_R, LEG_R, OUT_R = 0.068, 0.078, 0.0       # r3d: black ink sticks, ~1.6x the old noodle (0.09 wide), not clothed
ACROSS = 0.4      # r3e: no arm point more than 40% of the body's width in from its home edge (user)
ARM_REACH = 0.8   # r3e: how far (head units) a side-on hand may reach from the body's middle before it is reined in
ARM = (0.78, 0.72); LEG = (1.17, 1.12); STRETCH = 1.12   # bone lengths; max stretch (user: moderate)
FACE_KEYS = ("eo", "ew", "arc", "look", "brow", "brow_lift", "mo_open", "mo_smile", "mo_wide", "mo_asym", "mo_teeth", "red", "sweat", "vein")
DEF = dict(lean=0.0, squash=1.0, hop=0.0, dx=0.0, turn=0.0, tilt=0.0, hdx=0.0, hdy=0.0, hsq=1.0, hat_lift=0.0, hat_tilt=0.0,
           gL=0.0, gR=0.0, eL=1.0, eR=1.0, fL=0.0, fR=0.0, pL=0.0, pR=0.0, kL=1.0, kR=1.0, dir=1.0,
           eo=0.8, ew=0.0, arc=0.0, look=0.0, brow=0.0, brow_lift=0.0, mo_open=0.0, mo_smile=0.1, mo_wide=0.95, mo_asym=0.3, mo_teeth=0.0,
           red=0.0, sweat=0.0, vein=0.0)


FACE_T = 2.0   # r5 (user 2026-12-02: faces "choppy and rigid"; Rick's expressions swap in 1-2 frames): 3 -> 2 frames.
               # earlier: r3e (user: "face animations quick and smooth... looks weird when they close their eyes... the mouth could be a bit
               # quicker"): a face change happens in the last FACE_T frames before its key, on a smootherstep - no 8-frame
               # half-closed squint, no slow melt; between changes the face holds (breathing/blinks keep it alive)
FAST_T = {k: FACE_T for k in ("eo", "ew", "arc", "brow", "brow_lift", "mo_open", "mo_smile", "mo_wide", "mo_asym", "mo_teeth")}
FAST_T["look"] = 4.0
SHADOW_PROXY = True   # r5 (user 2026-12-02: "the shadows aren't there for the cowhands"): see Toon._shadows
MOUTH_V = "rk4"       # r5: face cache version (the Rick-style mouth in chars/cast.py) - bump when the face drawing changes


def snap_interp(keys, f, T):
    """hold each key, then glide to the next over its last T frames (smootherstep, zero speed at both ends)"""
    if f <= keys[0][0]: return keys[0][1]
    if f >= keys[-1][0]: return keys[-1][1]
    i = max(j for j in range(len(keys) - 1) if keys[j][0] <= f)
    (x0, y0), (x1, y1) = keys[i], keys[i + 1]
    t0 = max(x0, x1 - T)
    if f <= t0: return y0
    t = (f - t0) / (x1 - t0); t = t * t * t * (t * (t * 6 - 15) + 10)
    return y0 + (y1 - y0) * t


def mono_cubic(keys, f):
    """monotone cubic Hermite (Fritsch-Carlson) through (frame, value) keys: smooth, never overshoots its keys"""
    if f <= keys[0][0]: return keys[0][1]
    if f >= keys[-1][0]: return keys[-1][1]
    xs = [k[0] for k in keys]; ys = [k[1] for k in keys]; n = len(keys)
    d = [(ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) for i in range(n - 1)]
    m = [d[0]] + [0.0 if d[i - 1] * d[i] <= 0 else (d[i - 1] + d[i]) / 2 for i in range(1, n - 1)] + [d[-1]]
    m[0] = 0.0; m[-1] = 0.0
    for i in range(n - 1):
        if d[i] == 0: m[i] = m[i + 1] = 0.0; continue
        a, b = m[i] / d[i], m[i + 1] / d[i]; s = a * a + b * b
        if s > 9: t = 3 / math.sqrt(s); m[i] = t * a * d[i]; m[i + 1] = t * b * d[i]
    i = max(j for j in range(n - 1) if xs[j] <= f)
    h = xs[i + 1] - xs[i]; t = (f - xs[i]) / h
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return h00 * ys[i] + h10 * h * m[i] + h01 * ys[i + 1] + h11 * h * m[i + 1]


def ik2(base, tgt, a, b, pole):
    """2-bone IK in the plane: returns (elbow, end). Stretches up to STRETCH, then the end falls short of the target."""
    d = tgt - base; L = d.length
    if L < 1e-6: return base + Vector((0, -a)), base + Vector((0, -a + b))
    k = min(max(1.0, L / (a + b)), STRETCH); a, b = a * k, b * k
    if L > a + b: tgt = base + d.normalized() * (a + b); L = a + b
    u = d.normalized(); ca = max(-1.0, min(1.0, (a * a + L * L - b * b) / (2 * a * L))); al = math.acos(ca)
    c1 = base + Vector((u.x * math.cos(al) - u.y * math.sin(al), u.x * math.sin(al) + u.y * math.cos(al))) * a
    c2 = base + Vector((u.x * math.cos(-al) - u.y * math.sin(-al), u.x * math.sin(-al) + u.y * math.cos(-al))) * a
    return (c1 if (c1 - pole).length < (c2 - pole).length else c2), tgt


def human_pole(base, tgt, dir_, sign):
    """r3d (user: "his leg is bent the wrong way... he should still move like a human"): a knee always bends toward where he
    faces (sign +1), an elbow always away from it (sign -1), whatever direction the limb points"""
    d = tgt - base
    if d.length < 1e-6: d = Vector((0, -1))
    a = math.radians(90.0 * dir_ * sign); n = Vector((d.x * math.cos(a) - d.y * math.sin(a), d.x * math.sin(a) + d.y * math.cos(a))).normalized()
    return (base + tgt) / 2 + n * 2.0


def hexlin(h):
    h = h.lstrip("#"); c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c) + (1.0,)


def limb_mat(name, hexcol):
    """r3d: ONE tube per limb, outlined in the shader: where the tube turns away from the lens it goes to ink (a clean
    outline at any angle, even when the arm reaches deep into the scene); the sleeve colour is pushed richer (the cards'
    own look: sat up, value down) and darkens a little toward the edge so it reads round"""
    import colorsys
    m = bpy.data.materials.get(name)
    if m: return m
    h_ = hexcol.lstrip("#"); r, g, b = [int(h_[k:k + 2], 16) / 255 for k in (0, 2, 4)]
    hh, ss, vv = colorsys.rgb_to_hsv(r, g, b); r, g, b = colorsys.hsv_to_rgb(hh, min(1.0, ss * 1.35), vv * 0.8)
    c = hexlin("#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255)))
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; N = nt.nodes; L = nt.links.new
    for n in list(N): N.remove(n)
    geo = N.new("ShaderNodeNewGeometry")
    dot = N.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"; L(geo.outputs["Normal"], dot.inputs[0]); L(geo.outputs["Incoming"], dot.inputs[1])
    ab = N.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"; L(dot.outputs["Value"], ab.inputs[0])
    edge = N.new("ShaderNodeMath"); edge.operation = "LESS_THAN"; edge.inputs[1].default_value = 0.42; L(ab.outputs[0], edge.inputs[0])
    shade = N.new("ShaderNodeMix"); shade.data_type = "RGBA"; L(ab.outputs[0], shade.inputs[0])
    shade.inputs[6].default_value = tuple(v * 0.62 for v in c[:3]) + (1.0,); shade.inputs[7].default_value = tuple(min(1.0, v * 1.08) for v in c[:3]) + (1.0,)
    ink = N.new("ShaderNodeMix"); ink.data_type = "RGBA"; L(edge.outputs[0], ink.inputs[0]); L(shade.outputs[2], ink.inputs[6]); ink.inputs[7].default_value = INK
    e = N.new("ShaderNodeEmission"); e.inputs["Strength"].default_value = 1.0; L(ink.outputs[2], e.inputs["Color"])
    o = N.new("ShaderNodeOutputMaterial"); L(e.outputs[0], o.inputs["Surface"]); return m


def rot2(v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); return Vector((v.x * c - v.y * s, v.x * s + v.y * c))


def _plane_mesh(name, x0, x1, y0, y1):
    me = bpy.data.meshes.new(name); me.from_pydata([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))): uv.data[i].uv = c
    return me


def ink_mat():
    m = bpy.data.materials.get("rig_ink")
    if m: return m
    m = bpy.data.materials.new("rig_ink"); m.use_nodes = True; nt = m.node_tree; N = nt.nodes
    for n in list(N): N.remove(n)
    e = N.new("ShaderNodeEmission"); e.inputs["Color"].default_value = INK; e.inputs["Strength"].default_value = 1.0
    o = N.new("ShaderNodeOutputMaterial"); nt.links.new(e.outputs[0], o.inputs["Surface"]); return m


class Toon:
    def __init__(self, name, role, h, key, cam, seed=0, root=None, card_kw=None):
        self.name, self.role, self.cam, self.seed = name, role, cam, seed
        d = os.path.join(HERE, "parts", role); self.meta = json.load(open(os.path.join(d, "meta.json"))); g = self.meta["geom"]
        self.u = h / 6.02; self.G = g; self.R = self.meta["R"]
        F = g["feet"]; self.up = lambda p: Vector((p[0], F - p[1]))   # painter (y down, head centre 0) -> rig (y up, feet 0)
        self.hips = self.up(g["hips"]); self.neck = self.up(g["neck"]); self.hc = self.up((0.0, 0.0)); self.htop = self.up((0.0, -1.05 * g["headk"]))
        self.sh = dict(L=self.up(g["shL"]), R=self.up(g["shR"])); self.hp = dict(L=self.up(g["hipL"]), R=self.up(g["hipR"]))
        self.ch = {}; self.grab = {}; self.plant = {}; self.root_fn = root
        kw = dict(emit=1.05, lo=0.42, hi=1.25, lit=0.5, sat=1.3, val=1.04); kw.update(card_kw or {})
        col = bpy.context.scene.collection
        def plane(nm, png, nrm, xr, yr):
            me = _plane_mesh(name + "_" + nm, xr[0], xr[1], yr[0], yr[1])
            me.materials.append(flatshade.card_material(name + "_" + nm, png, nrm, key, **kw))
            o = bpy.data.objects.new(name + "_" + nm, me); col.objects.link(o); o.rotation_mode = "QUATERNION"; o.visible_glossy = True; return o
        bm = self.meta["body"]; Hy = g["hips"][1]; Hx = g["hips"][0]   # body canvas spans painter x [-W/2, W/2], y [-oy, H - oy]
        self.o_body = plane("body", os.path.join(d, "body.png"), os.path.join(d, "body_n.png"),
                            (-bm["w"] / 2 - Hx, bm["w"] / 2 - Hx), (-(bm["h"] - bm["oy"] - Hy), -(-bm["oy"] - Hy)))
        hc = self.meta["head_c"] / 2; nk = g["neck"]   # head canvas centred on the head centre; pivot at the neck
        hx0, hx1 = -hc - nk[0], hc - nk[0]; hy0, hy1 = -(hc - nk[1]), -(-hc - nk[1])
        self.o_head = plane("head", os.path.join(d, "head.png"), os.path.join(d, "head_n.png"), (hx0, hx1), (hy0, hy1))
        self.o_face = plane("face", os.path.join(d, "head.png"), os.path.join(d, "head_n.png"), (hx0, hx1), (hy0, hy1))
        self.face_node = [n for n in self.o_face.active_material.node_tree.nodes if n.type == "TEX_IMAGE" and n.image and n.image.filepath.endswith("head.png")][0]
        self.o_tails = None; self.tails_rest = None
        if self.meta.get("has_tails"):   # r3d: the coat tails hang BEHIND the legs on their own grid, so they can swing
            xr_ = (-bm["w"] / 2 - Hx, bm["w"] / 2 - Hx); yr_ = (-(bm["h"] - bm["oy"] - Hy), -(-bm["oy"] - Hy)); nx, ny = 6, 14
            me = bpy.data.meshes.new(name + "_tails"); vs = []; fs = []
            for j in range(ny + 1):
                for i in range(nx + 1):
                    vs.append((xr_[0] + (xr_[1] - xr_[0]) * i / nx, yr_[0] + (yr_[1] - yr_[0]) * j / ny, 0.0))
            for j in range(ny):
                for i in range(nx):
                    a_ = j * (nx + 1) + i; fs.append((a_, a_ + 1, a_ + nx + 2, a_ + nx + 1))
            me.from_pydata(vs, [], fs); uv = me.uv_layers.new()
            for poly in me.polygons:
                for li in poly.loop_indices:
                    v = vs[me.loops[li].vertex_index]; uv.data[li].uv = ((v[0] - xr_[0]) / (xr_[1] - xr_[0]), (v[1] - yr_[0]) / (yr_[1] - yr_[0]))
            me.materials.append(flatshade.card_material(name + "_tails", os.path.join(d, "tails.png"), os.path.join(d, "tails_n.png"), key, **kw))
            o = bpy.data.objects.new(name + "_tails", me); col.objects.link(o); o.rotation_mode = "QUATERNION"; o.visible_glossy = True
            self.o_tails = o; self.tails_rest = [Vector(v) for v in vs]
        cols = self.meta.get("colors", {}); self.col_sleeve = cols.get("sleeve", "#a8865a"); self.col_legs = cols.get("legs", "#3a3240")
        self.o_hat = None
        if self.meta["has_hat"]:   # hat canvas: head centre at (W/2, cy); pivot at the head top
            ht = self.meta["hat"]; tp = (0.0, -1.05 * g["headk"])
            self.o_hat = plane("hat", os.path.join(d, "hat.png"), os.path.join(d, "hat_n.png"),
                               (-ht["w"] / 2 - tp[0], ht["w"] / 2 - tp[0]), (-(ht["h"] - ht["cy"] - tp[1]), -(-ht["cy"] - tp[1])))
        self.limbs = {}
        for nm in ("armL", "armR", "legL", "legR"):
            rad = ARM_R if nm.startswith("arm") else LEG_R
            fill = ink_mat()
            for layer, r_, mat in (("fill", rad + OUT_R, fill),):
                cu = bpy.data.curves.new(name + "_" + nm + "_" + layer, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = r_ * self.u; cu.bevel_resolution = 4
                sp = cu.splines.new("BEZIER"); sp.bezier_points.add(2); cu.materials.append(mat); cu.use_fill_caps = True
                o = bpy.data.objects.new(name + "_" + nm + "_" + layer, cu); col.objects.link(o); self.limbs[nm + "_" + layer] = o
        def blob(nm, rx, ry):
            n = 20; vs = [(rx * math.cos(2 * math.pi * i / n), ry * math.sin(2 * math.pi * i / n), 0) for i in range(n)]
            me = bpy.data.meshes.new(name + "_" + nm); me.from_pydata(vs, [], [tuple(range(n))]); me.materials.append(ink_mat())
            o = bpy.data.objects.new(name + "_" + nm, me); col.objects.link(o); o.rotation_mode = "QUATERNION"; return o
        self.hands = dict(L=blob("handL", 0.14, 0.14), R=blob("handR", 0.14, 0.14))
        self.feet = dict(L=blob("footL", 0.22, 0.085), R=blob("footR", 0.22, 0.085))
        self.solved = {}
        self.talk = {}; self._shadow = None; self._sun = False

    def speak(self, spans, t_offset, words_path, audio_path=None, fps=24, gain=1.0, nf=400):
        """r5 lip sync: the mouth follows the VO words this character says (spans = [(t0, t1)] seconds on the VO; t_offset =
        VO time of frame 1). Overrides the keyed mouth on those frames only; the keyed smile/brows/eyes still act."""
        import lipsync
        self.talk.update(lipsync.mouth_track(json.load(open(words_path)), spans, t_offset, fps, audio_path, nf=nf, gain=gain))

    # ------------------------------------------------------------------ keying
    def key(self, f, **vals):
        for k, v in vals.items():   # one value per channel per frame (a later key on the same frame replaces it)
            self.ch.setdefault(k, {})[float(f)] = float(v)

    def val(self, k, f):
        ks = self.ch.get(k)
        if not ks: return DEF.get(k, 0.0)
        ks = sorted(ks.items())
        if len(ks) < 2: return ks[0][1]
        return snap_interp(ks, f, FAST_T[k]) if k in FAST_T else mono_cubic(ks, f)

    # ------------------------------------------------------------------ the camera-facing frame
    def frame_axes(self, f):
        q = self.cam.matrix_world.to_quaternion(); X = q @ Vector((1, 0, 0)); Y = q @ Vector((0, 1, 0)); Z = q @ Vector((0, 0, 1))
        return q, X, Y, Z

    def to_plane(self, O, X, Y, Z, P):
        """world point -> (rig plane x, y in head units, depth ratio along the camera ray)"""
        C = self.cam.matrix_world.translation; r = P - C; t = Z.dot(O - C) / Z.dot(r) if abs(Z.dot(r)) > 1e-9 else 1.0
        Q = C + r * t; return Vector(((Q - O).dot(X) / self.u, (Q - O).dot(Y) / self.u)), 1.0 / t

    def from_plane(self, O, X, Y, Z, p, k=1.0, dz=0.0):
        """rig plane point (head units) at depth ratio k along its camera ray (1 = on the plane), dz = layer offset to the lens"""
        Q = O + X * (p.x * self.u) + Y * (p.y * self.u) + Z * (dz * self.u)
        if abs(k - 1.0) < 1e-6: return Q
        C = self.cam.matrix_world.translation; return C + (Q - C) * k

    # ------------------------------------------------------------------ solve every frame in order (springs need history)
    def solve(self, frames):
        rng = random.Random(self.seed * 977 + 5)
        blinks = []; t = rng.uniform(8, 40)
        while t < max(frames) + 10: blinks.append(t); t += rng.uniform(46, 96)
        hat_a = hat_v = 0.0; hat_l = hat_lv = 0.0; prev_tilt = None; prev_hc = None
        # r3d (user: "their clothes should move when they move, especially the coattails... don't go crazy"): the tails trail
        # the body's motion on a damped spring (world velocity of the root + its own sideways shifts and lean), then settle
        tw = Vector((0, 0, 0)); twv = Vector((0, 0, 0)); tx = txv = 0.0; ty = tyv = 0.0; prev_root = None; prev_dx = prev_lean = prev_hop = None
        hd_a = hd_v = 0.0; hd_y = hd_yv = 0.0; prev_bl = prev_bh = None
        for f in sorted(frames):
            V = {k: self.val(k, f) for k in DEF}
            for k in self.ch:
                if k not in V: V[k] = self.val(k, f)
            ph = self.seed * 1.37
            V["squash"] += 0.014 * math.sin(2 * math.pi * f / 46.0 + ph)          # breathing
            V["lean"] += 1.1 * math.sin(2 * math.pi * f / 71.0 + ph * 2.1)         # a slow sway, never quite still
            V["tilt"] += 1.6 * math.sin(2 * math.pi * f / 57.0 + ph * 0.7)
            # r5 (user 2026-12-02: "nothing is choppy and slow" in Rick's; measured: no held frame, the head never stops): a
            # livelier layer of small, uneven motion on top of the slow breath/sway - a few incommensurate sines per channel
            V["lean"] += 0.7 * math.sin(2 * math.pi * f / 23.0 + ph * 1.3) + 0.35 * math.sin(2 * math.pi * f / 13.0 + ph * 3.1)
            V["tilt"] += 1.1 * math.sin(2 * math.pi * f / 19.0 + ph * 0.4) + 0.5 * math.sin(2 * math.pi * f / 11.0 + ph * 2.3)
            V["hdy"] += 0.012 * math.sin(2 * math.pi * f / 17.0 + ph * 1.9)
            # overlap: the head trails the body - lean and hop changes kick a damped spring on the head (2-3 frames behind)
            if prev_bl is not None:
                hd_v = hd_v * 0.66 + (V["lean"] - prev_bl) * 0.55 - hd_a * 0.24; hd_a += hd_v
                hd_yv = hd_yv * 0.62 + (V["hop"] - prev_bh) * 0.6 - hd_y * 0.26; hd_y += hd_yv
            prev_bl, prev_bh = V["lean"], V["hop"]
            V["tilt"] += max(-9.0, min(9.0, hd_a)); V["hdy"] -= max(-0.08, min(0.08, hd_y * 0.5))
            # lip sync: the line's mouth on every frame it speaks, a nod on each word's stress, the head bobbing with the jaw
            tk = self.talk.get(int(round(f)))
            if tk:
                V["mo_open"] = tk["o"]; V["mo_wide"] = tk["w"]; V["mo_teeth"] = max(V.get("mo_teeth", 0.0) * 0.5, tk["t"])
                V["mo_smile"] = max(0.55, V["mo_smile"]) * (1.0 - 0.3 * tk["o"])   # rk4: Rick talks through the crescent the whole line   # r5 v3: Rick talks through a crescent grin; only the loudest syllables round into a yell
                V["hdy"] += 0.05 * tk["o"] - 0.03 * tk["acc"]; V["tilt"] += 2.5 * tk["acc"]; V["hsq"] *= 1.0 + 0.04 * tk["o"]
            bl = max([max(0.0, 1 - abs(f - b) / 1.6) for b in blinks] + [0.0]); bl = min(1.0, bl * 1.6)   # r3e: quicker, fully shut at the middle
            if bl > 0 and V["eo"] > 0.2: V["eo"] *= (1 - bl); V["arc"] = min(V["arc"], -0.6 * bl)
            # hat on a spring: it lags the head's rotation and its vertical jolts, then settles
            tilt_now = V["tilt"] + V["lean"] * 0.5
            if prev_tilt is not None:
                acc_t = -(tilt_now - prev_tilt) * 0.55
                hat_v = hat_v * 0.72 + acc_t - hat_a * 0.22; hat_a += hat_v
            hy_now = V["hop"] + V["hdy"]
            if prev_hc is not None:
                acc_y = -(hy_now - prev_hc) * 0.6
                hat_lv = hat_lv * 0.7 + acc_y - hat_l * 0.25; hat_l += hat_lv
            prev_tilt, prev_hc = tilt_now, hy_now
            V["_hat_a"] = max(-14.0, min(14.0, hat_a)); V["_hat_l"] = max(-0.08, min(0.2, -hat_l * 0.6))
            rw = Vector(self.root_fn(f)) if self.root_fn else Vector((0, 0, 0))
            if prev_root is not None:
                vel = (rw - prev_root) / self.u; tgt = -vel * 1.3
                twv = twv * 0.74 + (tgt - tw) * 0.2; tw = tw + twv
                vx = (V["dx"] - prev_dx) + (V["lean"] - prev_lean) * 0.035; txv = txv * 0.74 + (-vx * 1.6 - tx) * 0.2; tx += txv
                vy = V["hop"] - prev_hop; tyv = tyv * 0.7 + (-vy * 1.2 - ty) * 0.22; ty += tyv
            prev_root, prev_dx, prev_lean, prev_hop = rw.copy(), V["dx"], V["lean"], V["hop"]
            V["_tw"] = tw.copy(); V["_tx"] = tx; V["_ty"] = ty
            self.solved[f] = V

    def face_fp(self, f):
        V = self.solved[f]; fp = {k: V[k] for k in FACE_KEYS if k in V}
        fp["sweat"] = V["sweat"] > 0.5; fp["vein"] = V["vein"] > 0.5
        if V["red"] < 0.02: fp.pop("red")
        return fp

    # ------------------------------------------------------------------ pose the objects for frame f
    def pose(self, f, face_png=None, sub=0.0):
        """sub: shutter offset in frames (-0.5..0.5) for motion-blur sub-renders - the pose and every world track are blended
        toward the neighbouring frame (the camera is set by scene.frame_set(f, subframe) before this)"""
        fb = (f + 1 if sub > 0 else f - 1) if sub else f; w = abs(sub) if fb in self.solved else 0.0
        V = self.solved[f]
        if w > 0:
            B = self.solved[fb]; V = dict(V)
            for k_, a_ in list(V.items()):
                b_ = B.get(k_, a_)
                if isinstance(a_, (int, float)) and not isinstance(a_, bool): V[k_] = a_ + (b_ - a_) * w
                elif hasattr(a_, "lerp"): V[k_] = a_.lerp(b_, w)
        def T(fn):
            a_ = Vector(fn(f))
            return a_.lerp(Vector(fn(fb)), w) if w > 0 else a_
        q, X, Y, Z = self.frame_axes(f)
        O = T(self.root_fn) if self.root_fn else Vector((0, 0, 0))
        root = Vector((V["dx"], V["hop"]))
        sy = V["squash"]; sx = (1.0 / math.sqrt(max(0.3, sy))) * (1 - 0.2 * V["turn"])
        def body_xf(p):   # rest point -> posed (rides the body: lean + squash about the hips)
            r = p - self.hips; r = Vector((r.x * sx, r.y * sy)); return self.hips + root + rot2(r, -V["lean"])
        neck = body_xf(self.neck)
        def head_xf(p):
            r = p - self.neck; r = Vector((r.x / math.sqrt(V["hsq"]), r.y * V["hsq"])); return neck + Vector((V["hdx"], V["hdy"])) + rot2(r, -(V["lean"] * 0.5 + V["tilt"]))
        def place(o, piv, ang, scl, dz):
            o.location = self.from_plane(O, X, Y, Z, piv, 1.0, dz)
            o.rotation_quaternion = q @ Quaternion((0, 0, 1), math.radians(-ang)); o.scale = (scl[0] * self.u, scl[1] * self.u, 1)
        place(self.o_body, self.hips + root, V["lean"], (sx, sy), 0.0)
        if self.o_tails:   # hangs from the hips, half-following the lean (gravity), swinging on its spring, behind the legs
            sw = max(-0.75, min(0.75, V["_tw"].dot(X) + V["_tx"] + 0.035 * math.sin(2 * math.pi * f / 37.0 + self.seed)))
            fl = max(-0.25, min(0.25, V["_tw"].dot(Y) * 0.5 + V["_ty"]))
            place(self.o_tails, self.hips + root, V["lean"] * 0.55, (sx, 1.0), -0.36)
            me = self.o_tails.data; Lt = 1.25
            for i, v0 in enumerate(self.tails_rest):
                w = min(1.0, max(0.0, -v0.y / Lt)) ** 1.5
                me.vertices[i].co = (v0.x + sw * w, v0.y * (1.0 + fl * w), 0.0)
            me.update()
        hang = V["lean"] * 0.5 + V["tilt"]; hpiv = neck + Vector((V["hdx"], V["hdy"]))
        place(self.o_head, hpiv, hang, (1 / math.sqrt(V["hsq"]), V["hsq"]), 0.012)
        place(self.o_face, hpiv, hang, (1 / math.sqrt(V["hsq"]), V["hsq"]), 0.02)
        if face_png:
            self.face_node.image = bpy.data.images.load(face_png, check_existing=True)
        if self.o_hat:
            top = head_xf(self.htop) + Vector((0, V["hat_lift"] + V["_hat_l"]))
            place(self.o_hat, top, hang + V["hat_tilt"] + V["_hat_a"], (1, 1), 0.028)
        # ---- arms
        # r3d (user: "if we are looking at his right side his left arm should be behind his body and right in front, and vice
        # versa"): the face stays front-on, so the shoulder on the screen side OPPOSITE where he faces reads as the near
        # shoulder. Side-on, the front (near) arm hangs from that shoulder and the back arm from the other; blended in by turn.
        fronts = {s_: V["f" + s_] > 0.5 for s_ in ("L", "R")}
        wsw = max(0.0, min(1.0, (V["turn"] - 0.3) / 0.3)); wsw = wsw * wsw * (3 - 2 * wsw)
        near = "L" if V["dir"] > 0 else "R"; far = "R" if near == "L" else "L"
        # r3d v3 (user: "the arms went across his body... move the arms up a little... they should be on one side at all
        # times"): side-on, BOTH arms hang from one raised shoulder point toward the side he faces - the near arm in front
        # of the body, the far arm behind it - so an arm never sweeps across his chest. Blended in by turn (no pop).
        # r3e (user: "the arms go too far across the body, don't let it go more than 40% across the body"): every arm point -
        # shoulder, elbow, hand - stays within ACROSS of the body's width from the arm's home edge (side-on: the edge he faces,
        # for both arms; front-on: each arm's own side). The side shoulder sits a quarter in from the facing edge.
        bx0, bx1 = self.G["x0"], self.G["x1"]; BW = bx1 - bx0
        home_side = bx1 if V["dir"] > 0 else bx0
        side_sh = Vector((home_side - V["dir"] * 0.25 * BW, self.sh["L"].y + 0.22))
        def inv_xf(P):
            r = rot2(P - self.hips - root, V["lean"]); return self.hips + Vector((r.x / sx, r.y / sy))
        def keep_side(P, s_, sg_):
            if P.y > neck.y + 0.1: return P   # raised above the neck: it is behind the head (see below)
            if getattr(self, "free_grab", False) and V["g" + s_] > 0.5: return P   # s1b v3: opt-in - a hand planted on the ground behind him (sitting, propped on his arms)
            lim = (bx0 if s_ == "L" else bx1) - sg_ * ACROSS * BW; lim_s = home_side - V["dir"] * ACROSS * BW
            lim = lim + (lim_s - lim) * wsw; sgn = V["dir"] if wsw > 0.5 else sg_
            rp = inv_xf(P)
            if sgn * (rp.x - lim) >= 0: return P
            return body_xf(Vector((lim, rp.y)))
        def shoulder_of(s_):
            own = body_xf(self.sh[s_] + Vector((0, 0.08)))
            if wsw <= 0: return own
            return own.lerp(body_xf(side_sh), wsw)
        for s, sg in (("L", -1), ("R", 1)):
            sh = shoulder_of(s); hang_ = sh + Vector((sg * 0.35, -1.3)) - root
            loc_t = Vector((V.get("a%sx" % s, hang_.x), V.get("a%sy" % s, hang_.y)))
            # r3e (user: "the arms thing, it's just too much... keep it in the area, not straight in front of the body... you can't
            # tell where it is"): side-on, a hand stays close to his body - reaching past ARM_REACH from the body's middle is
            # compressed hard (soft limit, so keyed moves still read, just smaller); grabs on real props are exempt
            if wsw > 0:
                cx_ = (self.sh["L"].x + self.sh["R"].x) / 2; d_ = loc_t.x - cx_
                if abs(d_) > ARM_REACH:
                    d2 = ARM_REACH + (abs(d_) - ARM_REACH) * 0.25
                    loc_t = Vector((cx_ + math.copysign(d2, d_) * wsw + d_ * (1 - wsw), loc_t.y))
            tgt, k_end = loc_t + root, 1.0
            g = V["g" + s]
            if g > 1e-3 and s in self.grab:
                gw, kw_ = self.to_plane(O, X, Y, Z, T(self.grab[s])); kw_ = max(0.05, kw_); tgt = tgt.lerp(gw, g); k_end = 1.0 + (kw_ - 1.0) * g   # 1a v6 f92: a grip behind the lens gave kw < 0 (complex hand scale)
            tgt = keep_side(tgt, s, sg)
            pole = sh + Vector((sg * 1.0 * V["e" + s], -0.7 * V["e" + s]))
            if V["turn"] > 0.3: pole = human_pole(sh, tgt, V["dir"], -1.0 if V["e" + s] >= 0 else 1.0)
            el, hd = ik2(sh, tgt, ARM[0], ARM[1], pole)
            el = keep_side(el, s, sg); hd = keep_side(hd, s, sg)   # the elbow too (a backward-bent elbow must not cut across him)
            front_ = V["f" + s] > 0.5
            # r3d v3 (user: arms must never go across him): side-on the shoulder sits under the head, so a hand raised above the
            # neck would drag the near arm across his face - a raised arm goes BEHIND the head instead; only its hand shows
            if wsw > 0.5 and hd.y > neck.y + 0.1:
                front_ = False
                # a hand letting go of a prop nearer the lens kept that depth and floated in front of the face: a raised arm sits
                # back on the card plane (k only slides along the camera ray, so nothing moves on screen)
                k_end = max(k_end, 1.0)
            dz = 0.12 if front_ else -0.15   # far arm behind the body, near arm in front (layers spaced wider than the tube radius)
            P0 = self.from_plane(O, X, Y, Z, sh, 1.0, dz); P1 = self.from_plane(O, X, Y, Z, el, (1 + k_end) / 2, dz); P2 = self.from_plane(O, X, Y, Z, hd, k_end, dz)
            self._limb("arm" + s, P0, P1, P2, q)
            hb = self.hands[s]; hb.location = P2 + (self.cam.matrix_world.translation - P2).normalized() * ((ARM_R + OUT_R + 0.03) * self.u)   # r3d: in front of the sleeve
            hb.rotation_quaternion = q; hb.scale = (self.u * (k_end ** 0.5 if k_end < 1 else 1),) * 3
        # ---- legs
        for s, sg in (("L", -1), ("R", 1)):
            hp_ = body_xf(self.hp[s]); rest = Vector((self.hp[s].x + sg * 0.06, 0.0)) + Vector((V["dx"], 0))
            loc_t = Vector((V.get("l%sx" % s, rest.x), V.get("l%sy" % s, rest.y)))
            tgt, k_end = loc_t, 1.0
            pw = V["p" + s]
            if pw > 1e-3 and s in self.plant:
                gw, kw_ = self.to_plane(O, X, Y, Z, T(self.plant[s])); kw_ = max(0.05, kw_); tgt = tgt.lerp(gw, pw); k_end = 1.0 + (kw_ - 1.0) * pw
                if getattr(self, "plant_flat", False):   # r5 v7 (user: "their bodies cannot be going through the fence"): the leg
                    # stays on the body's own plane (behind the rails) - the boot sits where the rail top shows on screen, its sole
                    # on the rail line, instead of the shin being pulled forward through the middle rail
                    k_end = 1.0; tgt = tgt + Vector((0.0, 0.05 * pw))
            pole = hp_ + Vector((V["dir"] * 1.2 * V["k" + s] + sg * 0.25, -1.1))
            if V["turn"] > 0.3: pole = human_pole(hp_, tgt, V["dir"], 1.0 if V["k" + s] >= 0 else -1.0)
            kn, ft = ik2(hp_, tgt, LEG[0], LEG[1], pole)
            P0 = self.from_plane(O, X, Y, Z, hp_, 1.0, -0.15); P1 = self.from_plane(O, X, Y, Z, kn, (1 + k_end) / 2, -0.15); P2 = self.from_plane(O, X, Y, Z, ft, k_end, -0.15)
            self._limb("leg" + s, P0, P1, P2, q)
            fb = self.feet[s]; d_ = V["dir"] if abs(V["turn"]) > 0.3 else sg
            fb.location = self.from_plane(O, X, Y, Z, ft + Vector((d_ * 0.1, 0.03)), k_end, -0.06)
            fb.rotation_quaternion = q; fb.scale = (self.u * (1 if d_ > 0 else -1), self.u, self.u)
        self._shadows(O, q)

    # ------------------------------------------------------------------ r5: real shadows from flat cards
    def _shadows(self, O, q):
        """A card faces the lens, so the sun saw it edge-on and it cast a sliver (user: no shadows on the cowhands). Each part
        gets a shadow-only twin (same mesh/curve, invisible to the camera and to bounces) turned about the vertical through the
        root until it faces the sun, stood upright - so the person casts his full silhouette from his feet, as a 3D person
        would. The visible cards stop casting their sliver."""
        if not SHADOW_PROXY: return
        if self._sun is False:
            suns = [o for o in bpy.data.objects if o.type == "LIGHT" and o.data.type == "SUN"]
            self._sun = max(suns, key=lambda o: o.data.energy) if suns else None
        if self._sun is None: return
        if self._shadow is None:
            col = bpy.context.scene.collection; self._shadow = []
            parts = [self.o_body, self.o_head, self.o_hat, self.o_tails] + list(self.limbs.values()) + list(self.hands.values()) + list(self.feet.values())
            for p in [p for p in parts if p is not None]:
                sh = bpy.data.objects.new(p.name + "_shd", p.data); col.objects.link(sh)
                sh.visible_camera = False; sh.visible_diffuse = False; sh.visible_glossy = False
                sh.visible_transmission = False; sh.visible_volume_scatter = False; sh.visible_shadow = True
                p.visible_shadow = False; self._shadow.append((p, sh))
            self.o_face.visible_shadow = False
        d = (self._sun.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()       # toward the sun
        n = q @ Vector((0, 0, 1)); X = q @ Vector((1, 0, 0))                            # card normal (toward the lens), card right
        pit = math.asin(max(-1.0, min(1.0, n.z)))
        qa, qb = Quaternion(X, pit), Quaternion(X, -pit)
        qp = qa if abs((qa @ n).z) < abs((qb @ n).z) else qb                            # stand the card upright
        nh = qp @ n; yaw = math.atan2(d.y, d.x) - math.atan2(nh.y, nh.x)
        R = Matrix.Translation(O) @ (Quaternion((0, 0, 1), yaw) @ qp).to_matrix().to_4x4() @ Matrix.Translation(-O)
        for p, sh in self._shadow:
            rq = p.rotation_quaternion if p.rotation_mode == "QUATERNION" else p.rotation_euler.to_quaternion()
            sh.matrix_world = R @ Matrix.LocRotScale(p.location, rq, p.scale)

    def _limb(self, nm, P0, P1, P2, q):
        """ink tube behind, coloured tube in front of it (toward the lens) -> a sleeve with a clean outline"""
        rf = ARM_R if nm.startswith("arm") else LEG_R
        self._noodle(self.limbs[nm + "_fill"], P0, P1, P2, rf + OUT_R)

    def _noodle(self, o, P0, P1, P2, r=None):
        """shoulder -> elbow -> hand as one ink stroke: straight-ish bones with a clear, rounded bend at the joint"""
        bp = o.data.splines[0].bezier_points; L0 = (P1 - P0).length; L1 = (P2 - P1).length
        t1 = (P2 - P0).normalized() if (P2 - P0).length > 1e-6 else Vector((0, 0, -1))
        for i, (p, hl, hr) in enumerate(((P0, P0, P0 + (P1 - P0) * 0.33), (P1, P1 - t1 * min(L0, L1) * 0.22, P1 + t1 * min(L0, L1) * 0.22), (P2, P2 + (P1 - P2) * 0.33, P2))):
            bp[i].co = p; bp[i].handle_left_type = bp[i].handle_right_type = "FREE"; bp[i].handle_left = hl; bp[i].handle_right = hr
        o.data.bevel_depth = (r if r is not None else LW * 0.5) * self.u


def paint_faces(toons, frames, python="python"):
    """collect every frame's face for every toon, paint the new ones (parallel, outside Blender), return {(name, f): png}"""
    sys.path.insert(0, HERE); import importlib
    jobs = []; out = {}
    import hashlib
    for t in toons:
        for f in frames:
            fp = t.face_fp(f); q = {k: (round(v / 0.02) * 0.02 if isinstance(v, float) else v) for k, v in sorted(fp.items())}
            q["_v"] = MOUTH_V
            key = hashlib.md5(json.dumps(q, sort_keys=True).encode()).hexdigest()[:14]
            jobs.append(dict(role=t.role, key=key, fp=q, R=t.R)); out[(t.name, f)] = os.path.join(HERE, "faces", t.role, key + ".png")
    jp = os.path.join(HERE, "faces", "_jobs_%d.json" % os.getpid()); os.makedirs(os.path.dirname(jp), exist_ok=True); json.dump(jobs, open(jp, "w"))
    subprocess.run([python, "-I", os.path.join(HERE, "toonparts.py"), "faces", jp, "-j", "10"], check=True)
    return out


def toon_track(toons):
    """world points whose on-screen travel sets how many shutter instants a frame needs (heads, hats, hands, feet)"""
    def fn():
        ps = []
        for t in toons:
            for o in [t.o_head, t.o_hat, t.hands["L"], t.hands["R"], t.feet["L"], t.feet["R"]]:
                if o is not None: ps.append(o.matrix_world.translation.copy())
        return ps
    return fn


def render_mblur(sc, path, f, pose_fn, subs=(-0.2, 0.0, 0.2), spp=None, track=None, step=0.005, n_max=8):
    """r3e (user: "make sure you're adding realistic motion blur... don't be crazy with it"): a real shutter. The frame is
    rendered at several instants inside a ~0.4-frame (144 deg) shutter and the images are averaged in linear light, so
    everything that moves - rigs posed in python, the camera, props - smears exactly as far as it moved, nothing more.
    pose_fn(f, sub) must set the whole scene for that instant (it is called after scene.frame_set(f, subframe)).
    r3e v7: with track (a fn returning world points), the instants are spaced so nothing jumps more than `step` of the frame
    width between them - 3 fixed instants left fast moves as 3 separate ghost copies (s13 v6 f9), not a smear."""
    import numpy as np
    from bpy_extras.object_utils import world_to_camera_view
    def at(sub):
        fi = f if sub >= 0 else f - 1; fr = sub if sub >= 0 else 1.0 + sub
        sc.frame_set(fi, subframe=fr) if fr else sc.frame_set(fi)
        pose_fn(f, sub); bpy.context.view_layer.update()
    if len(subs) == 1:
        at(0.0); sc.render.filepath = path; bpy.ops.render.render(write_still=True); return
    base = sc.cycles.samples
    sc.render.use_persistent_data = True   # keep the static set's BVH between the instants (each re-sync cost ~15 s)
    if track is not None:
        cam = sc.camera; W_ = sc.render.resolution_x * sc.render.resolution_percentage / 100.0
        H_ = sc.render.resolution_y * sc.render.resolution_percentage / 100.0
        def scr():
            return [(v.x * W_, v.y * H_) for v in (world_to_camera_view(sc, cam, p) for p in track()) if v.z > 0]
        at(subs[0]); a0 = scr(); at(subs[-1]); a1 = scr()
        d = max([math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(a0, a1)] + [0.0])
        n = 1 if d < 0.8 * step * W_ else int(min(n_max, max(2, 1 + math.ceil(d / (step * W_)))))   # nothing moving: no blur needed
        if n == 1: subs = (0.0,)
        elif n != len(subs):
            subs = tuple(subs[0] + (subs[-1] - subs[0]) * i / (n - 1) for i in range(n))
        print("  mblur f%d travel %.1fpx -> %d instants" % (f, d, n), flush=True)
    sc.cycles.samples = spp or base   # never fewer samples per instant: low-spp denoised instants left blotches in the sky
    acc = None; tmp = path[:-4] + "_sub.png"
    for sub in subs:
        at(sub)
        sc.render.filepath = tmp; bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(tmp); im.colorspace_settings.name = "Non-Color"; im.reload()   # raw sRGB code values, no conversion
        a = np.array(im.pixels[:], dtype=np.float32).reshape(-1, 4)
        W, H = im.size; bpy.data.images.remove(im)
        lin_ = np.where(a[:, :3] <= 0.04045, a[:, :3] / 12.92, ((a[:, :3] + 0.055) / 1.055) ** 2.4)
        acc = lin_ if acc is None else acc + lin_
    acc /= len(subs)
    srgb = np.where(acc <= 0.0031308, acc * 12.92, 1.055 * np.power(np.clip(acc, 0, None), 1 / 2.4) - 0.055)
    out = np.concatenate([np.clip(srgb, 0, 1), np.ones((srgb.shape[0], 1), np.float32)], 1)
    img = bpy.data.images.new("mb_out", W, H, alpha=False); img.colorspace_settings.name = "Non-Color"; img.pixels.foreach_set(out.ravel()); img.filepath_raw = path; img.file_format = "PNG"; img.save()
    bpy.data.images.remove(img); os.remove(tmp); sc.cycles.samples = base
    sc.frame_set(f)


def smear_x(path, L):
    """a whip-pan smear: the frame averaged over a sideways slide of L px (box filter in linear light), saved in place"""
    import numpy as np
    L = int(round(L))
    if L < 2: return
    im = bpy.data.images.load(path); im.colorspace_settings.name = "Non-Color"; im.reload()
    W, H = im.size; a = np.array(im.pixels[:], dtype=np.float32).reshape(H, W, 4)[:, :, :3]; bpy.data.images.remove(im)
    lin_ = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    pad = np.concatenate([np.repeat(lin_[:, :1], L, 1), lin_, np.repeat(lin_[:, -1:], L, 1)], 1)
    cs = np.cumsum(pad, 1, dtype=np.float64); cs = np.concatenate([np.zeros((H, 1, 3)), cs], 1)
    h = L // 2; out = (cs[:, L - h + L: L - h + L + W] - cs[:, L - h: L - h + W]) / L   # centred box of width L
    out = out.astype(np.float32)
    srgb = np.where(out <= 0.0031308, out * 12.92, 1.055 * np.power(np.clip(out, 0, None), 1 / 2.4) - 0.055)
    o4 = np.concatenate([np.clip(srgb, 0, 1), np.ones((H, W, 1), np.float32)], 2)
    img = bpy.data.images.new("smear", W, H, alpha=False); img.colorspace_settings.name = "Non-Color"; img.pixels.foreach_set(o4.ravel())
    img.filepath_raw = path; img.file_format = "PNG"; img.save(); bpy.data.images.remove(img)
