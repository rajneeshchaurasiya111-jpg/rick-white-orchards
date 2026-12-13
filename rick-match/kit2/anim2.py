"""Smooth procedural animation for kit2 characters (build2.PARTS). Everything is keyed every frame from continuous
functions (eased curves, sines, planted-foot gait), so nothing pops or steps.

Tracks per character (a list of (start_frame, end_frame, kind, params)):
  idle   breathing bob, slow head drift, tiny arm sway (always layered underneath)
  wave   one arm raises and waves (side, speed)
  talk   mouth flaps between the open/closed faces, small hand gesture, head nods
  walk   from x0 to x1 (root-local x of the stage), planted feet, bob, counter-swinging arms
  look   head turn/tilt toward a side
  expr   switch expression (constant)
Blinks are automatic for ring-eyed expressions."""
import math, random
from mathutils import Vector

FPS = 24


def smooth(t): t = max(0.0, min(1.0, t)); return t * t * (3 - 2 * t)


def smoother(t): t = max(0.0, min(1.0, t)); return t * t * t * (t * (6 * t - 15) + 10)


def env(f, f0, f1, ramp=8):
    """0 -> 1 -> 0 envelope over [f0, f1] with eased ramps"""
    if f < f0 or f > f1: return 0.0
    return smoother(min((f - f0) / ramp, (f1 - f) / ramp, 1.0))


def noise1(t, seed):
    """cheap smooth 1D noise: sum of incommensurate sines"""
    r = random.Random(seed); a = [r.uniform(0, 6.28) for _ in range(3)]
    return (math.sin(t * 0.9 + a[0]) * 0.5 + math.sin(t * 1.7 + a[1]) * 0.3 + math.sin(t * 2.9 + a[2]) * 0.2)


def key_loc(o, v, f): o.location = v; o.keyframe_insert("location", frame=f)


def key_rot(o, v, f): o.rotation_euler = v; o.keyframe_insert("rotation_euler", frame=f)


def linear_all(objs):
    for o in objs:
        ad = o.animation_data
        if ad and ad.action:
            for fc in _fcurves(ad.action):
                for k in fc.keyframe_points: k.interpolation = "LINEAR"


def _fcurves(action):
    if hasattr(action, "fcurves") and action.fcurves is not None:
        try: return list(action.fcurves)
        except Exception: pass
    out = []   # Blender 5 layered actions
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for cb in getattr(strip, "channelbags", []): out += list(cb.fcurves)
    return out


def arm_target(P, sx, f, tracks, t):
    """hand + elbow positions (torso space) for frame f"""
    sh, el, hd = [Vector(v) for v in P["arms"][sx]["rest"]]
    hand = hd.copy(); elbow = el.copy()
    seed = hash(P["root"].name) % 1000 + (7 if sx > 0 else 0)
    hand += Vector((sx * 0.012 * noise1(t * 0.8, seed), 0.01 * noise1(t * 0.6, seed + 1), 0.01 * noise1(t * 0.7, seed + 2)))   # idle drift
    for (f0, f1, kind, prm) in tracks:
        w = env(f, f0, f1, prm.get("ramp", 9))
        if w <= 0: continue
        if kind == "wave" and prm.get("side", 1) == sx:
            up = sh + Vector((sx * 0.20, -0.08, 0.30)) + Vector((sx * 0.07 * math.sin((f - f0) / FPS * 2 * math.pi * prm.get("speed", 2.2)), 0, 0))
            el_up = sh + Vector((sx * 0.25, -0.06, 0.05))
            hand = hand.lerp(up, w); elbow = elbow.lerp(el_up, w)
        if kind == "talk" and prm.get("side", sx) == sx:
            ph = (f - f0) / FPS
            g = sh + Vector((sx * 0.12, -0.22, -0.18 + 0.05 * math.sin(ph * 2 * math.pi * 0.7)))
            hand = hand.lerp(g, w * 0.8); elbow = elbow.lerp(sh + Vector((sx * 0.17, -0.06, -0.17)), w * 0.8)
        if kind == "walk":
            ph = P.get("_gait", {}).get(f, 0.0)
            swing = math.sin(2 * math.pi * ph + (math.pi if sx > 0 else 0))
            hand = hand + Vector((0.07 * swing * prm.get("dir", 1), -0.02 * swing, 0.01 * abs(swing))) * w
            elbow = elbow + Vector((0.035 * swing * prm.get("dir", 1), 0, 0)) * w
        if kind == "point" and prm.get("side", 1) == sx:
            tgt = sh + Vector((sx * 0.38, -0.12, 0.08))
            hand = hand.lerp(tgt, w); elbow = elbow.lerp(sh + Vector((sx * 0.2, -0.06, 0.02)), w)
        if kind == "hips" :   # hands on hips
            hand = hand.lerp(Vector((sx * (P["R"] + 0.02), -0.04, 0.18)), w); elbow = elbow.lerp(Vector((sx * (P["R"] + 0.17), 0.0, 0.32)), w)
    return elbow, hand


def animate(name, P, tracks, f_start, f_end, root_x0=None):
    """bake all keys for one character over [f_start, f_end]"""
    root, torso, neck = P["root"], P["torso"], P["neck"]
    base_root = root.location.copy(); base_torso = torso.location.copy(); base_neck_rot = neck.rotation_euler.copy()
    seed = hash(name) % 997
    # ---- walk: precompute root x and gait phase per frame
    gait = {}; rootx = {}
    stride = 0.34; step_len = stride / 2
    walks = [tr for tr in tracks if tr[2] == "walk"]
    for f in range(f_start, f_end + 1):
        x = base_root.x
        for (f0, f1, k, prm) in walks:
            x0, x1 = prm["x0"], prm["x1"]
            if f <= f0: x = x0 if f0 == min(w[0] for w in walks) else x
            elif f >= f1: x = x1
            else:
                # constant speed with eased start/stop (distance = integral of an eased velocity)
                n = f1 - f0; u = (f - f0) / n; ease = prm.get("ease", 0.18)
                def pos(u):
                    if u < ease: return 0.5 * u * u / ease
                    if u < 1 - ease: return 0.5 * ease + (u - ease)
                    v = u - (1 - ease); return 0.5 * ease + (1 - 2 * ease) + v - 0.5 * v * v / ease
                total = pos(1.0)
                x = x0 + (x1 - x0) * pos(u) / total
        rootx[f] = x
    for f in range(f_start, f_end + 1):
        gait[f] = abs(rootx[f] - rootx[f_start]) / stride
    P["_gait"] = gait
    feet = {sx: None for sx in (-1, 1)}
    walking = lambda f: any(f0 <= f <= f1 for (f0, f1, k, p) in walks)
    for f in range(f_start, f_end + 1):
        t = f / FPS
        # ---- root
        if walks:
            key_loc(root, Vector((rootx[f], base_root.y, base_root.z)), f)
        # ---- torso: breathing + walk bob + sway
        bob = 0.004 * math.sin(2 * math.pi * t / 3.2 + seed)
        sway = math.radians(1.2) * noise1(t * 0.5, seed + 3)
        wk = max([env(f, f0, f1, 6) for (f0, f1, k, p) in walks] + [0.0])
        ph = gait[f]
        if wk > 0:
            bob += wk * 0.018 * (1 - abs(math.cos(2 * math.pi * ph)))
            sway += wk * math.radians(4.0) * math.sin(2 * math.pi * ph)
        key_loc(torso, base_torso + Vector((0, 0, bob)), f)
        key_rot(torso, Vector((0, sway, 0)), f)
        # ---- head: drift, nods while talking, looks
        rx = math.radians(1.5) * noise1(t * 0.4, seed + 5); ry = math.radians(2.5) * noise1(t * 0.35, seed + 6); rz = 0.0
        for (f0, f1, kind, prm) in tracks:
            w = env(f, f0, f1, prm.get("ramp", 9))
            if w <= 0: continue
            if kind == "talk": rx += w * math.radians(3.0) * math.sin((f - f0) / FPS * 2 * math.pi * 1.6)
            if kind == "look": ry += w * math.radians(prm.get("tilt", 8.0)) * prm.get("side", 1); rz += w * math.radians(prm.get("turn", 10.0)) * prm.get("side", 1)
            if kind == "wave": ry += w * math.radians(5.0) * prm.get("side", 1)
        key_rot(neck, Vector((base_neck_rot.x + rx, base_neck_rot.y + ry, base_neck_rot.z + rz)), f)
        # ---- arms
        for sx in (-1, 1):
            hk = P["arms"][sx]["hooks"]; elbow, hand = arm_target(P, sx, f, tracks, t)
            key_loc(hk[1], elbow, f); key_loc(hk[2], hand, f)
        # ---- legs: planted feet while walking, rest pose otherwise (root-local)
        for sx in (-1, 1):
            hk = P["legs"][sx]["hooks"]; hip, kn, ft = [Vector(v) for v in P["legs"][sx]["rest"]]
            hip_now = hip + Vector((0, 0, bob))
            foot = ft.copy()
            if wk > 0 and P["seat"] is None:
                dirn = 1 if (walks and walks[0][3]["x1"] > walks[0][3]["x0"]) else -1
                p = (ph + (0.5 if sx > 0 else 0.0)) % 1.0
                # stance (p < 0.5): the foot slides back in root space exactly as fast as the root moves -> planted on the ground
                if p < 0.5: fx = step_len * (0.5 - 2 * p) * 0.5 * 2; lift = 0.0
                else:
                    q = (p - 0.5) * 2; fx = -step_len * 0.5 + step_len * smooth(q); lift = 0.07 * math.sin(math.pi * q)
                foot = ft + Vector((dirn * fx * wk, 0, lift * wk))
            d = (foot - hip_now).length; L = (Vector(kn) - hip).length + (ft - Vector(kn)).length
            mid = (hip_now + foot) / 2
            bend = math.sqrt(max(0.0, (L / 2) ** 2 - (d / 2) ** 2))
            knee = mid + Vector((sx * 0.02, -bend * 0.9, 0)) if P["seat"] is None else Vector(kn)
            key_loc(hk[0], hip_now if P["seat"] is None else hip, f); key_loc(hk[1], knee, f); key_loc(hk[2], foot, f)
    # ---- faces: expression track + auto blinks + talk flaps (constant keys)
    faces = P["faces"]
    cur = P["expr"]; sched = []
    rnd = random.Random(seed)
    exprs = sorted([(f0, prm["to"]) for (f0, f1, k, prm) in tracks if k == "expr"])
    talks = [(f0, f1) for (f0, f1, k, prm) in tracks if k == "talk"]
    next_blink = f_start + rnd.randint(30, 70)
    for f in range(f_start, f_end + 1):
        for (fe, to) in exprs:
            if fe == f: cur = to
        show = cur
        if any(a <= f <= b for a, b in talks) and cur in ("neutral", "talk", "calm", "surprised"):
            show = "talk" if ((f // 3) + rnd.random() * 0.3) % 2 < 1 and rnd.random() > 0.15 else "neutral"
        elif cur in ("neutral", "surprised", "sad", "angry", "scared") and next_blink <= f < next_blink + 3:
            show = "blink"
        if f >= next_blink + 3: next_blink = f + rnd.randint(55, 100)
        sched.append((f, show))
    last = None
    for f, show in sched:
        if show != last:
            for e, o in faces.items():
                o.hide_render = (e != show); o.keyframe_insert("hide_render", frame=f)
            last = show
    objs = [root, torso, neck] + [h for sx in (-1, 1) for h in P["arms"][sx]["hooks"] + P["legs"][sx]["hooks"]]
    linear_all(objs)
    for o in faces.values():
        ad = o.animation_data
        if ad and ad.action:
            for fc in _fcurves(ad.action):
                for k in fc.keyframe_points: k.interpolation = "CONSTANT"
