"""w7: shot poses for the flat puppets (character space: x = screen right, z up, feet at 0; units = character metres,
the root scales them by --kit2h). Each pose returns:
  arms/legs : 4-point noodle paths per side (sx -1 = screen-left, +1 = screen-right), painted by puppet2d.paint_limbs
  props     : held props painted on the arms card (sword / stick / spear), p0 = grip, p1 = tip
  roll      : degrees the UPPER body (body, head, face, hat) turns in the image plane about the hips (+ = top to the left)
  hold      : a point where a 3D prop (the bomb) sits in the hand
Arms are painted already in the rolled positions, so they meet the rolled shoulders."""
import math, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
META = json.load(open(os.path.join(HERE, os.environ.get("KIT_FLAT", "flat2"), "parts.json")))
# w8b: his people never stand dead straight: a small lean of the body, the head tilted back the other way
SH_IN, SH_DZ = float(os.environ.get("RICK_SH_IN", "0.6")), float(os.environ.get("RICK_SH_DZ", "0.04"))   # shoulder socket: arm-widths in from the body outline, height from zs
LEAN = dict(hachi=-3.0, yumi=2.5, takeda=1.5, taro=-2.5, kenji=2.0, goro=-2.0, bonsho=1.5)


_EDGE = {}


def body_edge(nm, z, seat=None):
    """w10: the torso's real side at height z (character metres), read from the body card's alpha (left, right x).
    The arms card sits IN FRONT of the body (hands go in front of it), so a socket must sit on the outline itself,
    not inside the torso (the arm would show across it) and not outside it (the arm floats off the body)."""
    m = META[nm]; S = m["S"]; b = m["body"]; legs = S["legs"] if seat is None else seat; ztop = legs + S["H"]
    if nm not in _EDGE:
        import numpy as np
        fp = os.path.join(HERE, os.environ.get("KIT_FLAT", "flat2"), b["png"])
        try:
            from PIL import Image
            _EDGE[nm] = np.asarray(Image.open(fp).getchannel("A")) > 128
        except ImportError:   # inside Blender (no PIL): read the alpha through bpy, flipped to top-down rows
            import bpy
            im = bpy.data.images.load(fp, check_existing=True); w_, h_ = im.size
            px = np.empty(w_ * h_ * 4, np.float32); im.pixels.foreach_get(px)
            _EDGE[nm] = px.reshape(h_, w_, 4)[::-1, :, 3] > 0.5
    A = _EDGE[nm]; Hp, Wp = A.shape
    r = int(round((ztop - b["y0"] - z) / b["h"] * Hp)); r = max(0, min(Hp - 1, r))
    cols = __import__("numpy").nonzero(A[r])[0]
    if not len(cols): return -S["R"], S["R"]
    return b["x0"] + cols[0] / Wp * b["w"], b["x0"] + (cols[-1] + 1) / Wp * b["w"]


def body_R(S, m=None):
    """shoulder half-width: the w8 vector torsos are 0.84 of the head width (his proportions)"""
    return S["head"][0] / 2 * 0.84 * 0.9 if (m or {}).get("v") == 8 else S["R"]


def dims(nm, seat=None):
    S = META[nm]["S"]; legs = S["legs"] if seat is None else seat
    import puppet2d as _p2; kh = _p2.HEAD_K.get(nm, 1.0); nz = _p2.neck_z(S, legs); top = legs + S["H"] + S["head"][1] * 0.9
    return dict(R=body_R(S, META[nm]), legs=legs, zs=legs + S["H"] - 0.12, H=S["H"], head=S["head"][1] * kh, top=nz + (top - nz) * kh)


def _rot(p, ang, piv):
    a = math.radians(ang); x, z = p[0] - piv[0], p[1] - piv[1]
    return (piv[0] + x * math.cos(a) - z * math.sin(a), piv[1] + x * math.sin(a) + z * math.cos(a))


def _leg(x_hip, legs, x_knee, z_knee, x_foot, z_foot=0.02):
    return [(x_hip, legs + 0.05), (x_knee, z_knee + (legs - z_knee) * 0.4), (x_knee, z_knee), (x_foot, z_foot)]


def stand_legs(d, side=1):
    """w8b his easy stance: feet apart in an A, the weight on one straight leg, the other knee a little bent"""
    L = d["legs"]; s, o = side, -side
    return {s: [(s * 0.055, L + 0.06), (s * 0.075, L * 0.66), (s * 0.095, L * 0.33), (s * 0.11, 0.02)],
            o: [(o * 0.055, L + 0.06), (o * 0.085, L * 0.62), (o * 0.105, L * 0.42), (o * 0.08, 0.02)]}


def stride_legs(d, fwd=1, w=0.16):
    """mid-step: the front leg (fwd side) bent out, the back leg straight and angled."""
    L = d["legs"]; f, b = fwd, -fwd
    return {f: _leg(f * 0.05, L, f * (0.05 + w * 0.8), L * 0.48, f * (0.04 + w * 0.6)),
            b: [(b * 0.05, L + 0.05), (b * 0.07, L * 0.66), (b * (0.05 + w * 0.45), L * 0.3), (b * (0.06 + w * 0.8), 0.03)]}


def side_legs(d, fwd=1, step=0.5):
    """w8 (user: side-on people walk with one leg in front of the other): both hips under the body centre, the front leg
    reaching forward (knee bent), the back leg trailing; step 0..1 scales the stride"""
    L = d["legs"]; f, b = fwd, -fwd; s = 0.05 + 0.1 * step
    return {f: _leg(f * 0.012, L, f * (0.02 + s * 0.7), L * 0.5, f * (0.02 + s)),
            b: [(b * 0.005, L + 0.05), (b * (0.01 + s * 0.15), L * 0.66), (b * (0.02 + s * 0.5), L * 0.3), (b * (0.03 + s * 0.85), 0.03)]}


def arm(sh, elbow, hand):
    (sx_, sz), (ex, ez), (hx, hz) = sh, elbow, hand
    return [sh, ((sx_ + ex) / 2, (sz + ez) / 2), ((ex + hx) / 2, (ez + hz) / 2), hand]


def grip2(sh, top, tip, roll, piv, R, zs, gap=0.075):
    """w9e (user: "the guys with the swords aren't actually holding swords. One hand should be on top of the sword"):
    both fists stacked on the hilt - the back hand at the pommel end, the front hand just below it toward the blade -
    and the sword's grip point (p0) just past the lower fist, so the handle runs back through both hands"""
    dx, dz = tip[0] - top[0], tip[1] - top[1]; n = math.hypot(dx, dz) or 1.0; ux, uz = dx / n, dz / n
    low = (top[0] + ux * gap, top[1] + uz * gap); p0 = (low[0] + ux * 0.045, low[1] + uz * 0.045)
    arms = {-1: arm(sh[-1], _rot((-(R + 0.02), zs - 0.24), roll, piv), top), 1: arm(sh[1], _rot((R + 0.06, zs - 0.2), roll, piv), low)}
    return arms, dict(kind="sword", p0=[p0[0], p0[1]], p1=list(tip))


def pose(name, nm, seat=None, **kw):
    d = dims(nm, seat); R, zs, L = d["R"], d["zs"], d["legs"]; piv = (0.0, L)
    roll = kw.get("roll", LEAN.get(nm, 0.0) if seat is None else 0.0)
    # w10 (user 2026-11-27: "the arms are off the body ... all the limbs should always be attached to the body in the same spot"):
    # ONE shoulder socket for every pose, inside the torso silhouette below the head, so the arm (drawn behind the body) grows out of its side
    _el, _er = body_edge(nm, zs + SH_DZ, seat); _in = 0.032 * SH_IN
    sh = {-1: _rot((_el + _in, zs + SH_DZ), roll, piv), 1: _rot((_er - _in, zs + SH_DZ), roll, piv)}
    rest = {sx: arm(sh[sx], (sx * (R + 0.08), zs - 0.2), (sx * (R + 0.07), zs - 0.42)) for sx in (-1, 1)}
    out = dict(arms=rest, legs=stand_legs(d, 1 if LEAN.get(nm, 0) >= 0 else -1), props=[], roll=roll, hold=None, piv=piv, head_roll=kw.get("head_roll", -max(-6.0, min(6.0, roll)) * 1.4), neck=(0.0, L + d["H"]))
    if name == "stand":
        pass
    elif name == "clasp":   # hands together low in front (the lord watching)
        out["arms"] = {sx: arm(sh[sx], (sx * (R + 0.05), zs - 0.2), (sx * 0.035, L + 0.14)) for sx in (-1, 1)}
    elif name == "strike_low":   # S10: bent over, both hands on the hilt at the belly, the blade down to the ball at kw['tip']
        top = _rot((0.05, L - 0.08), roll, piv)   # w9e: the fists below the body, on the hilt
        out["arms"], sw = grip2(sh, top, kw.get("tip", (0.9, 0.12)), roll, piv, R, zs); out["props"] = [sw]
        hip = _rot((0.0, L), roll * 0.35, (0.0, 0.0))   # his stance: the back leg a long diagonal, the front knee bent
        out["legs"] = {-1: [(-0.03, L + 0.05), (-0.12, L * 0.62), (-0.16, L * 0.45), (-0.07, 0.02)],   # his: one knee bent out to the left
                       1: [(0.04, L + 0.05), (0.02, L * 0.66), (-0.01, L * 0.33), (0.0, 0.02)]}
    elif name == "scratch_head":   # S10 goro: one hand up at the side of the head (nervous), the other hangs
        out["arms"][1] = arm(sh[1], (R + 0.14, zs + 0.02), (R * 0.85, zs + 0.24))
    elif name == "overhead":   # S09: shakes the bomb above his head with both hands
        top = d["top"]; hold = (0.0, top + 0.12)
        out["arms"] = {sx: arm(sh[sx], (sx * (R + 0.15), zs + 0.18), (sx * 0.07, top + 0.06)) for sx in (-1, 1)}
        out["hold"] = hold
    elif name == "bowl":   # S01: walking, the bomb low in the screen-left hand, about to bowl it
        out["legs"] = stride_legs(d, fwd=1, w=0.2)
        hand = (-(R + 0.22), L - 0.02); out["arms"][-1] = arm(sh[-1], (-(R + 0.16), zs - 0.2), hand)
        out["arms"][1] = arm(sh[1], (R + 0.12, zs - 0.12), (R + 0.2, zs - 0.28)); out["hold"] = (hand[0] - 0.02, hand[1] - 0.06)
    elif name == "hip_bomb":   # S04: the bomb held at the hip on the screen-right side
        hand = (R + 0.07, L + 0.08); out["arms"][1] = arm(sh[1], (R + 0.11, zs - 0.18), hand); out["hold"] = (hand[0] + 0.02, hand[1] - 0.07)
    elif name == "bend_roll":   # S07: leaning down to send the bomb rolling, hand near the ground
        hand = _rot((R + 0.18, L - 0.22), roll, piv)
        out["arms"][1] = arm(sh[1], _rot((R + 0.16, zs - 0.18), roll, piv), (hand[0], max(0.06, hand[1])))
        out["legs"] = stride_legs(d, fwd=1, w=0.18); out["hold"] = (hand[0] + 0.04, max(0.06, hand[1]) - 0.05)
    elif name == "sneak":   # S06: tiptoe, arms bent up in front
        out["legs"] = stride_legs(d, fwd=-1, w=0.2)
        out["arms"] = {sx: arm(sh[sx], (sx * (R + 0.1), zs - 0.16), (sx * (R - 0.02), zs - 0.02)) for sx in (-1, 1)}
    elif name == "chest_bomb":   # S05 captain: the bomb held in both hands at the chest
        yw_ = kw.get("yaw", 0)
        if abs(yw_) >= 40:   # w9g (user: S05 side-on): the bomb is carried out in front of him, the way he faces, both hands under it
            f_ = 1 if yw_ > 0 else -1; hold = (f_ * (R + 0.12), zs - 0.16)
            out["arms"] = {f_: arm(sh[f_], (f_ * (R + 0.02), zs - 0.3), (hold[0] + f_ * 0.06, hold[1] - 0.02)),
                           -f_: arm(sh[-f_], (f_ * 0.02, zs - 0.3), (hold[0] - f_ * 0.08, hold[1] - 0.04))}
        else:
            hold = (0.0, zs - 0.12)
            out["arms"] = {sx: arm(sh[sx], (sx * (R + 0.06), zs - 0.24), (sx * 0.07, zs - 0.14)) for sx in (-1, 1)}
        out["hold"] = hold
    elif name == "stick_low":   # S12: a stick held in both hands, pointing down to the ball
        top = _rot((-0.02, L - 0.07), roll, piv)   # w9e: both fists stacked on the hilt below the body (it is a katana in the shot)
        out["arms"], sw = grip2(sh, top, kw.get("tip", (0.35, 0.05)), roll, piv, R, zs); sw["kind"] = "stick"; out["props"] = [sw]
        if kw.get("wide"):   # his S12 stance: feet planted wide, knees a little bent
            # w9 (user: "his legs are just straight"): knees bent and pushed out, the feet back under them (a ready crouch)
            out["legs"] = {sx: [(sx * 0.05, L + 0.05), (sx * 0.2, L * 0.6), (sx * 0.25, L * 0.42), (sx * 0.19, 0.02)] for sx in (-1, 1)}
    elif name == "hands_hips":   # S14 general: fists on the hips, elbows out
        out["arms"] = {sx: arm(sh[sx], (sx * (R + 0.2), zs - 0.14), (sx * (R - 0.01), L + 0.2)) for sx in (-1, 1)}
    elif name == "spear_seated":   # S06 guard: dozing, one hand on an upright spear
        out["arms"][1] = arm(sh[1], (R + 0.1, zs - 0.12), (R + 0.16, zs - 0.06))
        out["props"] = [dict(kind="spear", p0=[R + 0.16, -0.0], p1=[R + 0.16, zs + 0.9])]
        # w9 (user: "you didn't fix the whole legs thing"): his dozing guard sits knees-out, the shins coming down and out
        # in front of the stool, the feet planted wide, never lost among the stool's legs
        sz_ = L
        out["legs"] = {sx: [(sx * 0.05, sz_ + 0.03), (sx * 0.18, sz_ + 0.06), (sx * 0.25, sz_ * 0.5), (sx * 0.3, 0.02)] for sx in (-1, 1)}
    elif name == "cheer":   # laughing, both hands up beside the head
        out["arms"] = {sx: arm(sh[sx], (sx * (R + 0.16), zs + 0.02), (sx * (R + 0.12), zs + 0.24)) for sx in (-1, 1)}
    elif name == "explain":   # talking: one hand out, palm up, at chest height
        out["arms"][1] = arm(sh[1], (R + 0.12, zs - 0.18), (R + 0.24, zs - 0.08))
    elif name == "hand_mouth":   # one hand up at the chin
        out["arms"][-1] = arm(sh[-1], (-(R + 0.1), zs - 0.16), (-(R * 0.35), zs + 0.06))
    elif name == "shake_up":   # S09: the bomb held up beside the head in the screen-left hand (shaking it), the other hand on the hip
        top = d["top"]; hand = (-(R + float(os.environ.get("RICK_SHAKE_HX", "0.20"))), top - d["head"] * float(os.environ.get("RICK_SHAKE_HY", "0.55")))   # w10: S09 tunes the hand to his frame
        # w10 S09 (user, 2026-11-27: "the bomb arm comes out from under the head", "the right arm is glued to the body"):
        # both arms leave the body's SIDE below the head; the bomb arm drops to a low elbow then bends up to the ball,
        # the other is akimbo: elbow well out, fist on the hip, a clear gap of background between arm and body
        shL, shR = sh[-1], sh[1]   # the shared socket (see SH_IN)
        out["arms"][-1] = arm(shL, (-(R + 0.07), zs - 0.08), hand); out["hold"] = (hand[0] - 0.01, hand[1] + 0.09)
        out["arms"][1] = arm(shR, (R + 0.11, zs - 0.12), (R + 0.05, zs - 0.33))   # his: elbow out, the hand hangs by the hip, clear of the body
        out["legs"] = {sx: [(sx * 0.05, L + 0.05), (sx * 0.07, L * 0.66), (sx * 0.10, L * 0.33), (sx * 0.12, 0.02)] for sx in (-1, 1)}
    elif name in ("reach_r", "reach_l"):   # S11: one hand reaching out toward the urn (sx side), elbow bent, the other hangs
        sx = 1 if name == "reach_r" else -1
        out["arms"][sx] = arm(sh[sx], (sx * (R + 0.16), zs - 0.14), (sx * (R + 0.36), zs - 0.06))
    elif name == "sit_ground":   # S14 soldiers: sitting on the dirt, knees up and out, feet planted in front; hands on the knees
        sz_ = L   # L = the seat height here
        out["legs"] = {sx: [(sx * 0.05, sz_ + 0.03), (sx * 0.17, sz_ + 0.16), (sx * 0.24, sz_ + 0.2), (sx * 0.21, 0.02)] for sx in (-1, 1)}
        out["arms"] = {sx: arm(sh[sx], (sx * (R + 0.1), zs - 0.16), (sx * 0.22, L + 0.2)) for sx in (-1, 1)}
    elif name == "sneak_bowl":   # w9d S01 (user: "make it exactly like it"): his bomber creeping forward in a crouch - hips
        # dropped, the body leaning over to the right, both knees bent forward with the feet trailing behind, the back arm
        # down and back with the bomb at hip level, the front fist out at chest height
        D = kw.get("drop", 0.05); out["drop"] = D
        shb = (sh[-1][0], sh[-1][1] - D); shf = (sh[1][0], sh[1][1] - D)
        hb = (-0.34, 0.57); out["arms"][-1] = arm(shb, (-0.13, 0.73), hb); out["hold"] = (hb[0] - 0.07, hb[1] - 0.06)
        out["arms"][1] = arm(shf, (0.47, 0.70), (0.57, 0.75))
        hz = L - D + 0.05
        out["legs"] = {1: [(0.06, hz), (0.16, hz - 0.14), (0.19, 0.24), (0.03, 0.09)],
                       -1: [(-0.02, hz), (0.04, hz - 0.15), (0.06, 0.20), (-0.19, 0.01)]}
        out["toes"] = 1
    elif name == "hand_on_head":   # w10 S15 (his left guy): the back arm up, elbow high and out, the hand on top of the head (stunned)
        b_ = -1 if kw.get("yaw", 0) >= 0 else 1; top = d["top"]
        out["arms"][b_] = arm(sh[b_], (b_ * (R + kw.get("elb", 0.4)), zs + kw.get("elbz", 0.45)), (b_ * d["head"] * kw.get("hx", 0.42), top + kw.get("hz", -0.24)))
        f_ = -b_; out["arms"][f_] = arm(sh[f_], (f_ * (R + 0.1), zs - 0.18), (f_ * (R + 0.14), zs - 0.36))
    elif name == "chest_clasp":   # w10 S15 (his right guy): both hands clasped at the chest, held toward the way he faces
        f_ = 1 if kw.get("yaw", 0) >= 0 else -1; hc_ = (f_ * R * 0.45, zs - 0.08)
        out["arms"] = {f_: arm(sh[f_], (f_ * (R + 0.06), zs - 0.26), (hc_[0] + f_ * 0.03, hc_[1])),
                       -f_: arm(sh[-f_], (f_ * 0.0, zs - 0.28), (hc_[0] - f_ * 0.03, hc_[1] - 0.01))}
    elif name == "point":   # pointing at something on screen-right
        out["arms"][1] = arm(sh[1], (R + 0.2, zs - 0.02), (R + 0.42, zs + 0.06))
    yw = kw.get("yaw", 0)
    if abs(yw) >= 40 and seat is None and not name.startswith("sit_"):   # w8: turned side-on -> legs one in front of the other
        if name != "sneak_bowl": out["legs"] = side_legs(d, fwd=1 if yw > 0 else -1, step=kw.get("step", 0.6))
        out.setdefault("toes", 1 if yw > 0 else -1)   # w9b: side-on, both feet point the way he faces (not splayed out)
    return out
