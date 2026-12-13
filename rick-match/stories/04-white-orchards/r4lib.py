"""01 salted cows r4 (after the full_v1 rejection, 2026-11-30): shared pieces for the rebuild.
- cow_act(name): the cow action by short name (Gallop, Walk, Idle, Idle_Headlow, Eating, Jump, ...)
- cow_speed(arm, act): metres per frame the body travels with the feet planted (from the IK foot targets)
- cow_run(arm, pts, f_start, act, ...): ROOT MOTION - the cow really travels along a path (yaw follows it), accelerates,
  arrives, and blends into an end action (licking / eating). No walking in place.
- tongue_rig(arm, seed): the cartoon tongue re-pivoted at the mouth so it can shoot out, sweep up (a lick) and pull back.
- lick(tg, f0, f1, period, reach): keyed licks.
- CamPath: camera keys (frame, loc, at, lens) -> smooth Catmull-Rom path with eased timing; cam_at(f) for fractional f.
Camera grammar (rick-match/study_camera/WHAT_WENT_WRONG.md): travel 0.04-0.08 frame widths/s median, pull-outs ~20% of the
time, cut on actions, never a smear transition."""
import bpy, math
from mathutils import Vector, Quaternion, Matrix


def ease(t): t = max(0.0, min(1.0, t)); return t * t * (3 - 2 * t)


def cow_act(name):
    for a in bpy.data.actions:
        base = a.name.split("|")[-1].split(".")[0]
        if base == name: return a
    return None


def top_of(arm):
    t = arm
    while t.parent: t = t.parent
    return t


def cow_speed(arm, act_name):
    sc = bpy.context.scene; act = cow_act(act_name); ad = arm.animation_data
    keep = (ad.action, [(t, t.mute) for t in ad.nla_tracks])
    for t in ad.nla_tracks: t.mute = True
    ad.action = act
    if getattr(ad, "action_slot", None) is None and len(getattr(act, "slots", [])): ad.action_slot = act.slots[0]
    f0, f1 = int(act.frame_range[0]), int(act.frame_range[1]); best = 0.0
    for fb in ("FF.L", "FFB.L", "BF.L"):
        if fb not in arm.pose.bones: continue
        pts = []
        for f in range(f0, f1 + 1):
            sc.frame_set(f); bpy.context.view_layer.update(); pts.append(arm.matrix_world @ arm.pose.bones[fb].head)
        zmin = min(p.z for p in pts)
        for i in range(len(pts) - 1):
            if pts[i].z < zmin + 0.03 and pts[i + 1].z < zmin + 0.03:
                d = pts[i] - pts[i + 1]; d.z = 0; best = max(best, d.length)
    ad.action = keep[0]
    for t, m in keep[1]: t.mute = m
    return best, (f1 - f0)


def fix_front_knees(arm, act, sign=1.0):
    """user 2026-11-30 "make sure the cow moves like a cow" (front legs): the stock gallop folds the FRONT legs like hind
    legs (knee back, hoof flicked forward). A cow's front knee (carpus) points forward and the hoof tucks back under.
    Joints are the (tiny, unconnected) bone HEADS: elbow = FrontUpperLeg.head, carpus = FrontLowerLeg.head, hoof = a point
    fixed in the lower-leg frame (where IKFrontLeg sits). Per frame, a carpus on the wrong side of the elbow->hoof line is
    mirrored across it: the hoof stays put (feet planted), lengths stay, knee forward. Baked once into the shared action."""
    if act is None or act.get("knees_fixed"): return
    sc = bpy.context.scene; ad = arm.animation_data
    keep = (ad.action, [(t, t.mute) for t in ad.nla_tracks])
    for t in ad.nla_tracks: t.mute = True
    ad.action = act
    if getattr(ad, "action_slot", None) is None and len(getattr(act, "slots", [])): ad.action_slot = act.slots[0]
    B = arm.data.bones; Fw = (B["Head"].tail_local - B["Tail1"].head_local).normalized() * sign
    f0, f1 = int(act.frame_range[0]), int(act.frame_range[1]); n = 0
    def rot_about(pb, piv, a, b):
        R = (a - piv).normalized().rotation_difference((b - piv).normalized()).to_matrix().to_4x4()
        pb.matrix = Matrix.Translation(piv) @ R @ Matrix.Translation(-piv) @ pb.matrix; bpy.context.view_layer.update()
    for side in ("L", "R"):
        U, Lw = arm.pose.bones["FrontUpperLeg." + side], arm.pose.bones["FrontLowerLeg." + side]
        for pb in (U, Lw): pb.rotation_mode = "QUATERNION"
        sc.frame_set(f0); bpy.context.view_layer.update()
        hloc = Lw.matrix.inverted() @ arm.pose.bones["IKFrontLeg." + side].head
        for f in range(f0, f1 + 1):
            sc.frame_set(f); bpy.context.view_layer.update()
            E, K, H = U.head.copy(), Lw.head.copy(), Lw.matrix @ hloc
            u = (H - E).normalized(); foot = E + u * (K - E).dot(u); off = K - foot
            if off.dot(Fw) < 0 and off.length > 1e-6:
                K2 = foot - off
                rot_about(U, E, K, K2)                       # the carpus swings to the front of the line
                rot_about(Lw, Lw.head.copy(), Lw.matrix @ hloc, H)   # the cannon re-aims at the planted hoof
                n += 1
            U.keyframe_insert("rotation_quaternion", frame=f); Lw.keyframe_insert("rotation_quaternion", frame=f)
    act["knees_fixed"] = True
    ad.action = keep[0]
    for t, m in keep[1]: t.mute = m
    print("fix_front_knees %s: %d leg-frames mirrored" % (act.name, n), flush=True)


def _strip(ad, act, f0, f1, blend=4, name="s"):
    tr = ad.nla_tracks.new(); L = max(1.0, act.frame_range[1] - act.frame_range[0])
    st = tr.strips.new(name, int(f0), act); st.repeat = max(1.0, (f1 - f0) / L); st.blend_in = min(blend, (f1 - f0) / 3); st.blend_out = 0
    return st


def cow_run(arm, pts, f_start, gz, yaw_now, act="Gallop", end_act="Idle_Headlow", base_act="Idle", accel=6, decel=10, NF=400, speed_mul=1.0):
    """pts: 2D waypoints. The cow stands (base_act) until f_start, then gallops along the polyline with its feet planted
    (speed measured from the gait), decelerates into the last point and blends into end_act. yaw_now = the yaw (radians,
    world) make_cow gave it. Returns the arrival frame."""
    ad = arm.animation_data or arm.animation_data_create(); ad.action = None
    for t in list(ad.nla_tracks): ad.nla_tracks.remove(t)
    v, cyc = cow_speed(arm, act); v = max(0.02, v) * speed_mul
    P = [Vector((p[0], p[1], 0)) for p in pts]
    segs = [max(1e-4, (P[i + 1] - P[i]).length) for i in range(len(P) - 1)]; total = sum(segs)
    cruise = max(0.0, total - v * accel / 2 - v * decel / 2) / v
    f_arr = f_start + accel + cruise + decel
    def dist(f):
        t = f - f_start
        if t <= 0: return 0.0
        if t < accel: return v * t * t / (2 * accel)
        d = v * accel / 2; t -= accel
        if t < cruise: return d + v * t
        d += v * cruise; t -= cruise
        if t < decel: return min(total, d + v * (t - t * t / (2 * decel)))
        return total
    def at_d(d):
        for i, L in enumerate(segs):
            if d <= L or i == len(segs) - 1:
                u = min(1.0, d / L); return P[i].lerp(P[i + 1], u), (P[i + 1] - P[i]).normalized()
            d -= L
    top = top_of(arm); R0 = top.rotation_euler.z
    for f in range(1, NF + 1):
        p, dv = at_d(dist(f))
        top.location = Vector((p.x, p.y, gz(p.x, p.y))); top.keyframe_insert("location", frame=f)
        want = math.atan2(dv.y, dv.x); dy = (want - yaw_now + math.pi) % (2 * math.pi) - math.pi
        top.rotation_euler.z = R0 + dy * ease((f - (f_start - 5)) / 7.0); top.keyframe_insert("rotation_euler", index=2, frame=f)
    ab = cow_act(base_act); ag = cow_act(act); ae = cow_act(end_act) if end_act else None
    # fix_front_knees(arm, ag)   # user 2026-11-30: front legs are fine as they are - stock gallop untouched
    if ab: _strip(ad, ab, 1, NF, 0, "base")
    if ag:
        st = _strip(ad, ag, f_start - 2, f_arr + 2, 4, "run")
        if speed_mul != 1.0: st.scale = 1.0 / speed_mul; st.repeat = max(1.0, st.repeat * speed_mul)   # faster gait = feet stay planted
    if ae: _strip(ad, ae, int(f_arr - 2), NF, 6, "end")
    return f_arr


def tongue_rig(arm, seed):
    """the cartoon tongue on a pivot at the mouth, axes in cow terms (X = the cow's side, Y = forward, Z = up), parented to
    the Head bone. Pivot scale = how far it shoots out, pivot rotation X = the lick sweep (- = down/back, + = up/forward)."""
    tg = bpy.data.objects.get("cow%d_tongue" % seed)
    if tg is None: return None
    bpy.context.view_layer.update()
    mw = tg.matrix_world; W = [mw @ v.co for v in tg.data.vertices]
    mth = bpy.data.objects.get("cow%d_mouth" % seed)
    ref = mth.matrix_world.translation if mth else max(W, key=lambda p: p.z)
    root = min(W, key=lambda p: (p - ref).length)
    hd = arm.matrix_world @ arm.pose.bones["Head"].tail; tl = arm.matrix_world @ arm.pose.bones["Tail1"].head
    F = Vector((hd.x - tl.x, hd.y - tl.y, 0)).normalized(); Z = Vector((0, 0, 1)); X = F.cross(Z).normalized()
    M = Matrix((X, F, Z)).transposed().to_4x4(); M.translation = root
    piv = bpy.data.objects.new("cow%d_tpiv" % seed, None); bpy.context.scene.collection.objects.link(piv); piv.matrix_world = M
    piv.parent = arm; piv.parent_type = "BONE"; piv.parent_bone = "Head"; piv.matrix_world = M
    bpy.context.view_layer.update()
    keep = tg.matrix_world.copy(); tg.parent = piv; tg.parent_type = "OBJECT"; tg.parent_bone = ""; tg.matrix_world = keep   # r4 v4: was still BONE-typed -> 'Bone Parent' on an empty, tongue lost its head
    piv.rotation_mode = "XYZ"; piv["r0"] = tuple(piv.rotation_euler); piv["s0"] = tuple(piv.scale)
    tg["piv"] = piv.name
    return piv


def lick(piv, f0, f1, period=10, reach=1.6, sweep=60.0, tg=None, seed=0, contact=None):
    """keyed licks between f0 and f1 on a tongue pivot (r4 t8, user: tongues only out while licking, animate out, look
    normal): the mouth opens, the tongue slides OUT of it low against the surface, drags UP, slides back IN; two or three
    strokes, then a pause with the mouth shut. Stretching makes it longer and a little thinner, never wider."""
    import random as _r
    rr = _r.Random(seed * 31 + int(f0)); r0 = Vector(piv["r0"]); S0 = Vector(piv["s0"])
    mouth = bpy.data.objects.get(piv.name.replace("_tpiv", "_mouth"))
    show = [o for o in ([tg] if tg else []) + ([mouth] if mouth else []) + (list(tg.children) if tg else [])]
    def put(ff, k, ang):
        piv.scale = Vector((S0.x * (1.0 - 0.1 * max(0.0, k - 1.0)), S0.y * (1.0 + 0.12 * max(0.0, k - 1.0)), S0.z * k)); piv.keyframe_insert("scale", frame=ff)
        e = r0.copy(); e.x = r0.x + math.radians(ang); piv.rotation_euler = e; piv.keyframe_insert("rotation_euler", frame=ff)
    def vis(ff, on):
        for o in show: o.hide_render = not on; o.keyframe_insert("hide_render", frame=ff)
    # r4 v4 (director: "the tongue is out the whole time and never touches"): ONE stroke per lick - out over 2 frames low
    # against the surface, dragged up over 4, back in over 2, hidden again; every ~period frames, a longer rest now and then
    f = int(f0)
    if f > 2: vis(1, False)
    n_ = 0
    while f + 8 < f1:
        # r4 v5 (director v4 note 3: tongues out in the air): a stroke is only keyed while the mouth is ON the thing it licks
        if contact is not None and not all(contact(ff) for ff in (f + 1, f + 3, f + 5, f + 7)):
            f += 2; continue
        vis(f - 1, True); put(f - 1, 0.05, 0.0)
        put(f + 2, reach, -sweep * 0.25)                      # out, flat on the salt
        put(f + 6, reach * 0.95, sweep * 0.75)               # dragged up
        put(f + 8, 0.05, sweep * 0.1); vis(f + 9, False)     # back in, mouth shut
        n_ += 1
        f += max(10, period + rr.randint(-1, 2)) + (rr.randint(6, 12) if n_ % rr.choice((3, 4)) == 0 else 0)


class CamPath:
    """keys: [(frame, loc, at, lens)]. Position and target follow centripetal Catmull-Rom through the keys; time between two
    keys is eased (slow in / slow out) unless ease=False for that key (a move that carries through)."""
    def __init__(self, keys):
        self.k = [(float(f), Vector(l), Vector(a), float(n), e) for (f, l, a, n, *rest) in keys for e in [rest[0] if rest else True]]
    def _cr(self, P, i, u):
        p0 = P[max(0, i - 1)]; p1 = P[i]; p2 = P[min(len(P) - 1, i + 1)]; p3 = P[min(len(P) - 1, i + 2)]
        u2, u3 = u * u, u * u * u
        return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3)
    def at(self, f):
        K = self.k
        if f <= K[0][0]: return K[0][1].copy(), K[0][2].copy(), K[0][3]
        if f >= K[-1][0]: return K[-1][1].copy(), K[-1][2].copy(), K[-1][3]
        for i in range(len(K) - 1):
            if K[i][0] <= f <= K[i + 1][0]:
                u = (f - K[i][0]) / (K[i + 1][0] - K[i][0])
                ue = ease(u) if K[i + 1][4] else u
                L = self._cr([k[1] for k in K], i, ue); A = self._cr([k[2] for k in K], i, ue)
                n = K[i][3] + (K[i + 1][3] - K[i][3]) * ue
                return L, A, n
    def key_camera(self, cam, frames):
        cam.rotation_mode = "QUATERNION"
        for f in frames:
            l, a, n = self.at(f); cam.location = l; cam.rotation_quaternion = (a - l).to_track_quat("-Z", "Y"); cam.data.lens = n
            cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f); cam.data.keyframe_insert("lens", frame=f)


# ================================================================ speedups (user 2026-11-30: "do all of those speedups")
def set_cache_path(here, tag, *parts):
    """dbg/cache/<tag>_<hash>.blend - the hash covers the shot options AND the source of every set/prop module, so any
    edit to the set code rebuilds the cache by itself"""
    import hashlib, os
    h = hashlib.md5(repr(parts).encode())
    for f in ("sets.py", "props.py", "props2.py", "kit.py"):
        for d in (here, os.path.join(here, "..", "..", "kit2")):
            fp = os.path.join(d, f)
            if os.path.exists(fp): h.update(open(fp, "rb").read())
    os.makedirs(os.path.join(here, "dbg", "cache"), exist_ok=True)
    return os.path.join(here, "dbg", "cache", "%s_%s.blend" % (tag, h.hexdigest()[:12]))


def save_set_cache(path, key_obj):
    sc = bpy.context.scene; sc["r4_key"] = key_obj.name if key_obj else ""
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True, compress=False)


def use_eevee(samples=24):
    """fast motion previews (~1-2 s/frame); finals stay on Cycles"""
    sc = bpy.context.scene
    for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try: sc.render.engine = eng; break
        except Exception: pass
    try: sc.eevee.taa_render_samples = samples
    except Exception: pass
    for k_, v_ in (("use_shadows", True), ("use_raytracing", False), ("use_gtao", True)):
        try: setattr(sc.eevee, k_, v_)
        except Exception: pass


class FlowCam:
    """r4 v2 (user 2026-11-30: "it moves to a stop every time... everything should be one smooth motion"): ONE continuous
    move. Cubic Hermite through the keys with time-scaled tangents, so velocity is continuous through every key - it never
    eases to a stop. v0 = (dloc/df, dat/df) at the first key, to pick up the incoming shot's exact motion."""
    def __init__(self, keys, v0=None):
        self.k = [(float(f), Vector(l), Vector(a), float(n)) for f, l, a, n, *_ in keys]; self.v0 = v0
    def _tan(self, j, comp):
        K = self.k; t = [k[0] for k in K]; P = [k[comp] for k in K]
        if j == 0:
            if self.v0 is not None and comp in (1, 2): return Vector(self.v0[comp - 1])
            return (P[1] - P[0]) / (t[1] - t[0])
        if j == len(K) - 1: return (P[j] - P[j - 1]) / (t[j] - t[j - 1])
        return (P[j + 1] - P[j - 1]) / (t[j + 1] - t[j - 1])
    def at(self, f):
        K = self.k
        if f <= K[0][0]: return K[0][1].copy(), K[0][2].copy(), K[0][3]
        if f >= K[-1][0]: return K[-1][1].copy(), K[-1][2].copy(), K[-1][3]
        i = max(j for j in range(len(K) - 1) if K[j][0] <= f)
        t0, t1 = K[i][0], K[i + 1][0]; h = t1 - t0; u = (f - t0) / h
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        out = []
        for comp in (1, 2):
            out.append(K[i][comp] * h00 + self._tan(i, comp) * (h10 * h) + K[i + 1][comp] * h01 + self._tan(i + 1, comp) * (h11 * h))
        n = K[i][3] + (K[i + 1][3] - K[i][3]) * (3 * u * u - 2 * u ** 3)
        return out[0], out[1], n


# ================================================================ s1b additions (2026-12-01). Nothing above is changed: 1a uses it.
class FlowCamL(FlowCam):
    """FlowCam with the LENS on the same cubic Hermite (Catmull-Rom tangents) as the position, so the zoom never eases to
    zero speed at a key either (FlowCam smoothsteps the lens per segment: a zoom stop-start at every key)."""
    def at(self, f):
        K = self.k
        if f <= K[0][0] or f >= K[-1][0]: return FlowCam.at(self, f)
        L, A, _ = FlowCam.at(self, f)
        i = max(j for j in range(len(K) - 1) if K[j][0] <= f)
        t = [k[0] for k in K]; n = [k[3] for k in K]
        def tan(j):
            if j == 0: return (n[1] - n[0]) / (t[1] - t[0])
            if j == len(K) - 1: return (n[j] - n[j - 1]) / (t[j] - t[j - 1])
            return (n[j + 1] - n[j - 1]) / (t[j + 1] - t[j - 1])
        h = t[i + 1] - t[i]; u = (f - t[i]) / h
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        return L, A, n[i] * h00 + tan(i) * h * h10 + n[i + 1] * h01 + tan(i + 1) * h * h11

    def key_camera(self, cam, frames):
        cam.rotation_mode = "QUATERNION"
        for f in frames:
            l, a, n = self.at(f); cam.location = l; cam.rotation_quaternion = (a - l).to_track_quat("-Z", "Y"); cam.data.lens = n
            cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f); cam.data.keyframe_insert("lens", frame=f)


def tongue_rig2(arm, seed):
    """tongue_rig + the tongue's ink hull. make_cow's add_ink copies the tongue as a SIBLING on the Head bone, so after
    tongue_rig re-parents the tongue to its pivot the hull stays behind at rest (a dark tongue shape hanging out of the
    mouth even while the tongue is hidden). Here the hull rides the tongue and hides/shows with it (lick() shows children)."""
    piv = tongue_rig(arm, seed)
    if piv is None: return None
    tg = bpy.data.objects.get("cow%d_tongue" % seed); ink = bpy.data.objects.get("cow%d_tongue_ink" % seed)
    if tg and ink and ink.parent is not tg:
        bpy.context.view_layer.update(); mw = ink.matrix_world.copy()
        ink.parent = tg; ink.parent_type = "OBJECT"; ink.parent_bone = ""; ink.matrix_parent_inverse = Matrix.Identity(4)
        ink.matrix_world = mw; ink.hide_render = tg.hide_render
    return piv


def _rig_axes(arm, bone):
    R = arm.matrix_world.to_3x3() @ arm.data.bones[bone].matrix_local.to_3x3()
    return [Vector(R.col[i]).normalized() for i in range(3)]


def head_ctl(arm, seed):
    """per-cow ACTING control on top of whatever action plays (Transform constraints, local space, mixed AFTER):
      ctl.location.x  = head PITCH, 1.0 = 90 deg, + = up (split: the neck pivot 74 %, the head 26 %)
      ctl.location.y  = head ROLL (tilt), 1.0 = 90 deg
      ctl.location.z  = neck YAW, 1.0 = 90 deg, + = to the cow's left
      ctl.scale.x     = neck stretch along the bone (throat pump), 1 = rest
      ctl.rotation_euler.x = ear flap (radians) on any bone named *ear* (if the rig has them)
    Axes come from the rest bones (pitch = the local axis nearest the cow's side axis, signed so + lifts the muzzle)."""
    ctl = bpy.data.objects.new("cow%d_hctl" % seed, None); bpy.context.scene.collection.objects.link(ctl)
    B = arm.data.bones; hb = B["Head"]
    nb = hb.parent if hb.parent is not None and not hb.parent.name.lower().startswith(("torso", "body", "back", "spine", "hip", "root")) else None
    mw = arm.matrix_world; hd = mw @ hb.tail_local; tl = mw @ B["Tail1"].head_local
    F = Vector((hd.x - tl.x, hd.y - tl.y, 0)).normalized(); Z = Vector((0, 0, 1)); S = F.cross(Z).normalized()
    L = "xyz"
    def pick(bn, want):
        ax = _rig_axes(arm, bn); i = max(range(3), key=lambda k: abs(ax[k].dot(want))); return i, ax[i]
    def tcon(bn, name, dest, src, amt, frm="LOCATION"):
        pb = arm.pose.bones[bn]; c = pb.constraints.new("TRANSFORM"); c.name = name; c.target = ctl
        c.target_space = "LOCAL"; c.owner_space = "LOCAL"; c.map_from = frm; c.map_to = "ROTATION"; c.mix_mode_rot = "AFTER"
        c.use_motion_extrapolate = True
        for k in range(3):
            if frm == "LOCATION": setattr(c, "from_min_%s" % L[k], -1.0); setattr(c, "from_max_%s" % L[k], 1.0)
            else: setattr(c, "from_min_%s_rot" % L[k], -math.pi / 2); setattr(c, "from_max_%s_rot" % L[k], math.pi / 2)
            setattr(c, "map_to_%s_from" % L[k], "XYZ"[src])
            a = amt if k == dest else 0.0
            setattr(c, "to_min_%s_rot" % L[k], -a); setattr(c, "to_max_%s_rot" % L[k], a)
        return c
    piv_b = nb.name if nb else "Head"
    v = hd - (mw @ B[piv_b].head_local)
    ip, ap = pick(piv_b, S); sp = 1.0 if ap.cross(v).z > 0 else -1.0
    if nb:   # the quaternius cow: Neck1 <- Neck2 <- Neck3 <- Head; the pitch is spread down the whole neck chain
        chain = []; b_ = nb
        while b_ is not None and b_.name.lower().startswith("neck"): chain.append(b_); b_ = b_.parent
        share = 0.74 / max(1, len(chain))
        for nbk in chain:
            vk = hd - (mw @ nbk.head_local); ik, ak = pick(nbk.name, S); sk = 1.0 if ak.cross(vk).z > 0 else -1.0
            tcon(nbk.name, "act_pitch", ik, 0, sk * math.radians(90) * share)
        vh = hd - (mw @ hb.head_local); iph, aph = pick("Head", S); sph = 1.0 if aph.cross(vh).z > 0 else -1.0
        tcon("Head", "act_pitch_h", iph, 0, sph * math.radians(90) * 0.26)
    else:
        tcon("Head", "act_pitch", ip, 0, sp * math.radians(90))
    iy, ay = pick(piv_b, Z); tcon(piv_b, "act_yaw", iy, 2, (1.0 if ay.dot(Z) > 0 else -1.0) * math.radians(90))
    ir, ar = pick("Head", F); tcon("Head", "act_roll", ir, 1, math.radians(90))
    if nb:   # throat pump: the neck stretches along its length
        pb = arm.pose.bones[nb.name]; c = pb.constraints.new("TRANSFORM"); c.name = "act_pump"; c.target = ctl
        c.target_space = "LOCAL"; c.owner_space = "LOCAL"; c.map_from = "SCALE"; c.map_to = "SCALE"; c.mix_mode_scale = "MULTIPLY"
        for k in range(3):
            setattr(c, "from_min_%s_scale" % L[k], 0.0); setattr(c, "from_max_%s_scale" % L[k], 2.0); setattr(c, "map_to_%s_from" % L[k], "X")
            lo, hi = (0.0, 2.0) if k == 1 else (1.0, 1.0)
            setattr(c, "to_min_%s_scale" % L[k], lo); setattr(c, "to_max_%s_scale" % L[k], hi)
    ears = [b.name for b in B if "ear" in b.name.lower()]
    for en in ears:
        ie, ae = pick(en, S); tcon(en, "act_ear", ie, 0, math.radians(90), frm="ROTATION")
    arm["hctl"] = ctl.name; ctl["info"] = str(dict(neck=nb.name if nb else None, ears=ears, pitch_axis=ip, pitch_sign=sp))
    return ctl


def tongue_tip_rest(piv, tg):
    """the tongue tip (the vertex farthest from the pivot) in the pivot's REST frame (r0, s0) - constant"""
    from mathutils import Euler
    keep = (piv.rotation_euler.copy(), piv.scale.copy())
    piv.rotation_euler = Euler(piv["r0"]); piv.scale = Vector(piv["s0"]); bpy.context.view_layer.update()
    Wi = piv.matrix_world.inverted(); mw = tg.matrix_world
    tip = max((Wi @ (mw @ v.co) for v in tg.data.vertices), key=lambda p: p.length)
    piv.rotation_euler, piv.scale = keep; bpy.context.view_layer.update()
    return tip


KZMAX = 2.3   # s1b v2: the stage sets 1.5 (director: a tongue never stretches past 1.5x)
def aim_key(piv, f, target, k=1.0, tip=None, prev=None):
    """key the tongue pivot at frame f so the tip lands ON world point target (k < 1: the same aim, only partly out).
    The tongue stretches along its own length (pivot Z), a little thinner when stretched - never wider. Returns kz."""
    from mathutils import Euler
    sc = bpy.context.scene; sc.frame_set(int(f))
    r0 = Euler(piv["r0"]); S0 = Vector(piv["s0"])
    P = piv.matrix_world @ piv.matrix_basis.inverted()
    W0 = P @ Matrix.LocRotScale(piv.location, r0, S0)
    t = W0.inverted() @ Vector(target)
    side2 = tip.x * tip.x + tip.y * tip.y
    kz = math.sqrt(max(0.0, t.length_squared - side2)) / max(1e-6, abs(tip.z))
    kz = max(0.25, min(KZMAX, kz))   # (s1b test 7: c1's 3x tongue next to the lens read as a pink slab - cap 2.3x) a target at the tongue root must not collapse the pivot
    if k < 1.0: kz = max(0.05, kz * k)
    tipS = Vector((tip.x, tip.y, tip.z * kz))
    Q = tipS.rotation_difference(t)
    R = r0.to_matrix() @ Q.to_matrix()
    piv.rotation_euler = R.to_euler("XYZ", prev if prev is not None else r0)
    piv.scale = Vector((S0.x * (1.0 - 0.08 * max(0.0, kz - 1.0)), S0.y, S0.z * kz))
    piv.keyframe_insert("rotation_euler", frame=f); piv.keyframe_insert("scale", frame=f)
    return kz


def aim_stroke(piv, tg, fa, fb, target_fn, start_full=False, tip=None):
    """ONE scripted lick (lick()'s grammar: out over 2 frames, drag, back in over 2, hidden between strokes), the tip riding
    target_fn(f) -> world point the whole way. start_full: already out at fa (a cut lands mid-lick). Returns [(f, stretch)]."""
    mouth = bpy.data.objects.get(piv.name.replace("_tpiv", "_mouth"))
    show = [tg] + ([mouth] if mouth else []) + list(tg.children)
    def vis(ff, on):
        for o in show: o.hide_render = not on; o.keyframe_insert("hide_render", frame=ff)
    tip = tip or tongue_tip_rest(piv, tg); prev = None; out = []
    if start_full: vis(max(1, fa - 1), True)
    else: vis(fa - 1, True); aim_key(piv, fa - 1, target_fn(fa), 0.05, tip)
    for f in range(fa, fb + 1):
        k = 1.0
        if not start_full and f - fa < 2: k = (0.45, 0.85)[f - fa]
        if fb - f < 2: k = (0.12, 0.55)[fb - f]
        kz = aim_key(piv, f, target_fn(f), k, tip, prev); prev = piv.rotation_euler.copy(); out.append((f, round(kz, 2)))
    vis(fb + 1, False); aim_key(piv, fb + 1, target_fn(fb), 0.05, tip, prev)
    return out


def bvh_world(objs):
    """one BVH of the evaluated meshes of objs in world space (normals out) -> signed nearest distances"""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get(); V, P = [], []
    for o in objs:
        if o is None or o.type != "MESH": continue
        oe = o.evaluated_get(dg); me = oe.to_mesh(); mw = o.matrix_world; b = len(V)
        V += [mw @ v.co for v in me.vertices]; P += [[b + i for i in p.vertices] for p in me.polygons]; oe.to_mesh_clear()
    if not P: return None
    return BVHTree.FromPolygons(V, P, epsilon=0.0)


def signed_near(bvh, p, maxd=0.6):
    """signed distance from p to the BVH surface (- = inside), None if farther than maxd"""
    hit = bvh.find_nearest(p, maxd)
    if hit is None or hit[0] is None: return None
    loc, nrm, _, d = hit
    return -d if (p - loc).dot(nrm) < 0 else d


def cow_points(arm, seed=None, step=1, horns=True):
    """world points of the cow's evaluated body (armature, shape keys, viewport subsurf) + its horns, for gap checks"""
    dg = bpy.context.evaluated_depsgraph_get(); out = []
    body = next((o for o in bpy.data.objects if o.type == "MESH" and not o.name.endswith("_ink") and any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)), None)
    objs = [body] if body else []
    if horns and seed is not None: objs += [bpy.data.objects.get("cow%d_horn%d" % (seed, s)) for s in (1, -1)]
    for o in objs:
        if o is None: continue
        import numpy as np
        oe = o.evaluated_get(dg); me = oe.to_mesh(); mw = o.matrix_world
        co = np.empty(len(me.vertices) * 3, dtype=np.float64); me.vertices.foreach_get("co", co); oe.to_mesh_clear()
        co = co.reshape(-1, 3)[::step]; M = np.array(mw)
        W = co @ M[:3, :3].T + M[:3, 3]
        out += [Vector(p) for p in W]
    return out


def head_nod(arm, seed):
    """s1b v2 (director: no nose-up lickers): a HEAD-ONLY pitch on top of head_ctl's neck-chain pitch, so the neck can lift
    while the head bends DOWN at the poll - a cow reaching over a rail, nose down onto what it licks.
    nod.location.x = head pitch, 1.0 = 90 deg, + = muzzle up (same axis and sign rule as head_ctl's act_pitch_h)."""
    nod = bpy.data.objects.new("cow%d_hnod" % seed, None); bpy.context.scene.collection.objects.link(nod)
    B = arm.data.bones; hb = B["Head"]; mw = arm.matrix_world
    hd = mw @ hb.tail_local; tl = mw @ B["Tail1"].head_local
    F = Vector((hd.x - tl.x, hd.y - tl.y, 0)).normalized(); S = F.cross(Vector((0, 0, 1))).normalized()
    ax = _rig_axes(arm, "Head"); i = max(range(3), key=lambda k: abs(ax[k].dot(S)))
    vh = hd - (mw @ hb.head_local); sg = 1.0 if ax[i].cross(vh).z > 0 else -1.0
    c = arm.pose.bones["Head"].constraints.new("TRANSFORM"); c.name = "act_nod"; c.target = nod
    c.target_space = "LOCAL"; c.owner_space = "LOCAL"; c.map_from = "LOCATION"; c.map_to = "ROTATION"; c.mix_mode_rot = "AFTER"
    c.use_motion_extrapolate = True
    L = "xyz"
    for k in range(3):
        setattr(c, "from_min_%s" % L[k], -1.0); setattr(c, "from_max_%s" % L[k], 1.0)
        setattr(c, "map_to_%s_from" % L[k], "X")
        a = sg * math.radians(90) if k == i else 0.0
        setattr(c, "to_min_%s_rot" % L[k], -a); setattr(c, "to_max_%s_rot" % L[k], a)
    arm["hnod"] = nod.name
    return nod


def head_fwd(piv):
    """the cow's muzzle direction in world space (the tongue pivot's +Y, built along the cow's forward at rest)"""
    return Vector(piv.matrix_world.col[1][:3]).normalized()
