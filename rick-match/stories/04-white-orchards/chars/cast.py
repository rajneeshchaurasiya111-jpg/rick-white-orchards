"""01 salted cows: the 1860s cast, hand-drawn with the passed w10 kit (kit2/rick10.py: brush ink, bean bodies with the
black back-shape off centre, white not-quite-round heads, tweenable lidded eyes, heavy wedge brows, noodle limbs BEHIND
the body unless a hand crosses in front). No names in the video - roles only.
  person(cv, ox, oy, R, spec, pose) draws one full card. spec = outfit/face (ROLES below or extra(seed)); pose = arms,
  legs, face (eo/ew/arc/mouth/brow/look), props, lean. Units: head radius 1, head centre (0, 0), y down.
python -I cast.py sheet.png   -> every role + 8 extras"""
import os, sys, math, random
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "kit2")))
import vec
from vec import Canvas, smooth, ellipse, INK, mix
from rick10 import Pen, part, head, eye_t, brow, mouth_laugh, underrobe, bow, noodle, hand, foot, GOLD, GOLD_D, GOLD_L

LW = 0.09


def hband(pn, clip, x0, x1, ya, yb, fill, a=0.04, opacity=1.0):
    pn.blob(bow(x0, x1, ya, a) + bow(x0, x1, yb, a, seed=1.3)[::-1], fill, clip=clip, n=0, opacity=opacity)


def reink(pn, lw=0.055):
    pn.cv.stroke(pn.body_outline + [pn.body_outline[0]], INK, pn.w(lw))


def shade(pn, m, x, y, rx, ry, op=0.3):
    pn.eblob(x, y, rx, ry, "#000000", clip=m, opacity=op, blur=0.14)


# ------------------------------------------------------------------ clothes (all clipped inside the one body outline)
def coat(pn, mb, sp, x0, x1, y0, y1):
    """a long coat over the body: two front panels meeting at an off-centre opening, lapels at the top, a fold line,
    the shirt/vest showing in the V. kind: duster | frock | jacket"""
    col = sp["coat"]; cx = (x0 + x1) / 2 + sp.get("open_dx", 0.08)
    pn.blob([(x0 - 0.3, y0 - 0.2), (x1 + 0.3, y0 - 0.2), (x1 + 0.3, y1 + 0.3), (x0 - 0.3, y1 + 0.3)], pn.grad(mix(col, "#ffffff", 0.12), mix(col, "#000000", 0.18), (0, y0), (0, y1)), clip=mb, n=0)
    vy = y0 + (0.75 if sp.get("deepv") else 0.55)
    inner = sp.get("shirt", "#efe6d2")
    pn.blob([(cx - 0.3, y0 - 0.05), (cx + 0.3, y0 - 0.05), (cx + 0.04, vy), (cx, vy + 0.02), (cx - 0.04, vy)], pn.grad(inner, mix(inner, "#000000", 0.15), (0, y0), (0, vy)), clip=mb, n=0)
    if sp.get("tie"):   # a modern necktie down the V: a knot, then a blade that widens and tucks under the coat
        t = sp["tie"]
        pn.shape([(cx - 0.07, y0 + 0.02), (cx + 0.08, y0 + 0.02), (cx + 0.05, y0 + 0.14), (cx - 0.04, y0 + 0.14)], mix(t, "#000000", 0.15), lw=0.022, clip=mb, n=6)
        pn.shape([(cx - 0.04, y0 + 0.14), (cx + 0.05, y0 + 0.14), (cx + 0.1, vy + 0.25), (cx + 0.01, vy + 0.36), (cx - 0.08, vy + 0.25)],
                 pn.grad(mix(t, "#ffffff", 0.12), mix(t, "#000000", 0.2), (0, y0), (0, vy + 0.36)), lw=0.022, clip=mb, n=6)
        if sp.get("tie_stripe"):
            for k in range(4): pn.line([(cx - 0.06, y0 + 0.2 + k * 0.12), (cx + 0.08, y0 + 0.26 + k * 0.12)], 0.02, sp["tie_stripe"], clip=mb, opacity=0.8)
    if sp.get("badge"):   # r3: an 80s trader's lapel badge (a bold block of colour with a code on it)
        bx_, by_ = cx - 0.34, y0 + 0.42
        pn.shape([(bx_ - 0.11, by_ - 0.07), (bx_ + 0.11, by_ - 0.08), (bx_ + 0.11, by_ + 0.07), (bx_ - 0.11, by_ + 0.08)], sp["badge"], lw=0.022, clip=mb, n=0)
        for k in range(3): pn.line([(bx_ - 0.07 + k * 0.05, by_ - 0.03), (bx_ - 0.05 + k * 0.05, by_ + 0.03)], 0.022, INK, clip=mb)
    if sp.get("vest"):
        v = sp["vest"]
        pn.blob([(cx - 0.3, y0 + 0.05), (cx - 0.08, vy), (cx - 0.05, y1 - 0.4), (cx - 0.32, y1 - 0.5)], mix(v, "#000000", 0.08), clip=mb, n=0)
        pn.blob([(cx + 0.3, y0 + 0.05), (cx + 0.08, vy), (cx + 0.05, y1 - 0.4), (cx + 0.32, y1 - 0.5)], v, clip=mb, n=0)
        if sp.get("vest_stripes"):
            for k in np.arange(-0.3, 0.32, 0.075):
                pn.line([(cx + k, y0 + 0.1), (cx + k * 0.6, y1 - 0.45)], 0.025, sp["vest_stripes"], clip=mb, opacity=0.85)
        for yy in np.arange(vy + 0.1, y1 - 0.5, 0.22): pn.ell(cx, yy, 0.035, 0.035, pn.radial(GOLD_L, GOLD_D, (cx - 0.01, yy - 0.01), 0.04), lw=0.015)
    # the two coat panels: lapels fold back, a dark edge line down the opening
    for sd in (-1, 1):
        lap = [(cx + sd * 0.32, y0 - 0.05), (cx + sd * 0.05, vy + 0.05), (cx + sd * 0.07, vy + 0.12), (cx + sd * 0.42, y0 + 0.4), (cx + sd * 0.48, y0 + 0.05)]
        pn.shape(lap, mix(col, "#ffffff" if sd < 0 else "#000000", 0.1), lw=0.03, clip=mb, n=10)
    pn.line([(cx + 0.05, vy + 0.08), (cx + 0.07, (vy + y1) / 2), (cx + 0.04, y1 + 0.2)], 0.035, INK, clip=mb, opacity=0.85)
    if sp.get("coat_kind") == "duster":   # dust and patches on the working coat
        r = random.Random(sp.get("seed", 1))
        for _ in range(7):
            pn.eblob(r.uniform(x0, x1), r.uniform(y0 + 0.6, y1), r.uniform(0.08, 0.18), r.uniform(0.05, 0.1), "#e8d8b8", clip=mb, opacity=0.18, blur=0.05, rot=r.uniform(0, 3))
        pn.shape([(x1 - 0.5, y1 - 0.9), (x1 - 0.18, y1 - 0.92), (x1 - 0.16, y1 - 0.62), (x1 - 0.5, y1 - 0.6)], mix(col, "#6a4a2a", 0.4), lw=0.025, clip=mb, n=0)   # a sewn patch
        for t in np.linspace(0.1, 0.9, 6):
            pn.line([(x1 - 0.5 + 0.34 * t, y1 - 0.93), (x1 - 0.5 + 0.34 * t, y1 - 0.88)], 0.012, "#e8d8b8", clip=mb, opacity=0.8)
    for sd in (-1, 1):   # pockets
        px = cx + sd * 0.55
        pn.line(bow(px - 0.2, px + 0.2, y1 - 0.75, 0.02), 0.025, INK, clip=mb, opacity=0.6)


def overalls_shirt(pn, mb, sp, x0, x1, y0, y1):
    """working shirt (plain / plaid) with suspenders or a leather vest"""
    col = sp["shirt"]
    pn.blob([(x0 - 0.3, y0 - 0.2), (x1 + 0.3, y0 - 0.2), (x1 + 0.3, y1 + 0.3), (x0 - 0.3, y1 + 0.3)], pn.grad(mix(col, "#ffffff", 0.1), mix(col, "#000000", 0.15), (0, y0), (0, y1)), clip=mb, n=0)
    if sp.get("plaid"):
        c2 = sp["plaid"]
        for xx in np.arange(x0 - 0.2, x1 + 0.2, 0.22):
            pn.line([(xx, y0 - 0.1), (xx + 0.02, y1 + 0.2)], 0.07, c2, clip=mb, opacity=0.55)
        for yy in np.arange(y0, y1 + 0.2, 0.22):
            pn.line(bow(x0 - 0.3, x1 + 0.3, yy, 0.04), 0.07, c2, clip=mb, opacity=0.55)
        for xx in np.arange(x0 - 0.2, x1 + 0.2, 0.22):
            pn.line([(xx + 0.09, y0 - 0.1), (xx + 0.11, y1 + 0.2)], 0.015, "#ffffff", clip=mb, opacity=0.35)
    cx = (x0 + x1) / 2 + 0.05
    pn.line([(cx, y0 + 0.05), (cx + 0.02, y1 - 0.3)], 0.025, INK, clip=mb, opacity=0.6)   # button placket
    for yy in np.arange(y0 + 0.3, y1 - 0.4, 0.3): pn.ell(cx + 0.06, yy, 0.03, 0.03, "#f4ecd8", lw=0.012)
    if sp.get("suspenders"):
        for sd in (-1, 1):
            pts = [(cx + sd * 0.45, y0 - 0.1), (cx + sd * 0.38, (y0 + y1) / 2), (cx + sd * 0.33, y1 + 0.2)]
            pn.line(pts, 0.11, INK, clip=mb); pn.line(pts, 0.075, sp["suspenders"], clip=mb)
            pn.ell(cx + sd * 0.38, y0 + 0.75, 0.045, 0.045, pn.radial(GOLD_L, GOLD_D, (cx + sd * 0.38, y0 + 0.73), 0.05), lw=0.015)
    if sp.get("leather_vest"):
        v = sp["leather_vest"]
        for sd in (-1, 1):
            pn.shape([(cx + sd * 0.12, y0 - 0.05), (cx + sd * 1.2, y0 - 0.05), (cx + sd * 1.2, y1 - 0.3), (cx + sd * 0.15, y1 - 0.5), (cx + sd * 0.1, y0 + 0.6)],
                     pn.grad(mix(v, "#ffd8a0", 0.15), mix(v, "#000000", 0.25), (cx, y0), (cx + sd, y1)), lw=0.035, clip=mb, n=12)
            for t in np.linspace(0.15, 0.85, 7):   # stitching down the vest edge
                yy = y0 + (y1 - y0 - 0.5) * t; pn.line([(cx + sd * 0.17, yy), (cx + sd * 0.17, yy + 0.05)], 0.012, "#f0d8a8", clip=mb, opacity=0.8)
    if sp.get("belt"):
        hband(pn, mb, x0 - 0.3, x1 + 0.3, y1 - 0.45, y1 - 0.3, pn.grad("#5a3a22", "#2a1a10", (0, y1 - 0.45), (0, y1 - 0.3)), a=0.06)
        pn.shape([(cx - 0.12, y1 - 0.47), (cx + 0.14, y1 - 0.47), (cx + 0.14, y1 - 0.26), (cx - 0.12, y1 - 0.26)], pn.grad(GOLD_L, GOLD_D, (cx, y1 - 0.47), (cx, y1 - 0.26)), lw=0.025, n=0, clip=mb)


def bandana(pn, sp, y0):
    """neckerchief: a knotted triangle at the throat, over the body top"""
    c = sp["bandana"]
    pn.shape([(-0.42, y0 - 0.06), (0.48, y0 - 0.08), (0.1, y0 + 0.42)], pn.grad(c, mix(c, "#000000", 0.3), (0, y0), (0, y0 + 0.4)), lw=0.035, n=10)
    for k in range(5):   # little white paisley dots
        pn.eblob(-0.2 + k * 0.12, y0 + 0.03 + 0.04 * (k % 2), 0.022, 0.022, "#ffffff", opacity=0.85)
    pn.ell(0.32, y0 - 0.04, 0.07, 0.06, c, lw=0.03)


def bowtie(pn, y0, col="#141018"):
    pn.shape([(0.05, y0 + 0.02), (-0.22, y0 - 0.08), (-0.24, y0 + 0.14)], col, lw=0.025, n=8)
    pn.shape([(0.05, y0 + 0.02), (0.32, y0 - 0.1), (0.34, y0 + 0.13)], col, lw=0.025, n=8)
    pn.ell(0.05, y0 + 0.02, 0.05, 0.05, col, lw=0.02)


def watch_chain(pn, mb, cx, y):
    pts = [(cx - 0.35, y), (cx - 0.1, y + 0.16), (cx + 0.25, y + 0.05)]
    pn.line(pts, 0.05, INK, clip=mb); pn.line(pts, 0.028, GOLD, clip=mb)
    for t in np.linspace(0.05, 0.95, 9):
        q = smooth(pts, closed=False, n=8)[int(t * 15)]; pn.eblob(q[0], q[1], 0.012, 0.012, GOLD_L, clip=mb)
    pn.ell(cx + 0.3, y + 0.06, 0.08, 0.08, pn.radial(GOLD_L, GOLD_D, (cx + 0.28, y + 0.03), 0.09), lw=0.02)


# ------------------------------------------------------------------ face
def face(pn, m, sp, fp):
    """fp: eo (1 open .. 0 shut), ew (0 lidded .. 1 wide-round), arc (+ laugh-squeeze, - blink), look (-1..1 pupils),
    mouth: smirk | laugh | open | shout | shut | grin | buck | gasp | frown | sleep, brow: angle (+ = inner ends up, worried/joy)"""
    eo, ew, arc = fp.get("eo", 1.0), fp.get("ew", 0.0), fp.get("arc", 0.0)
    bt = fp.get("brow", 0.0) * 1.7; bl = fp.get("brow_lift", 0.0) * 1.5   # r3 (user: more expressive): brows act harder
    ex = sp.get("eye_dx", 0.0)
    def L(a, b): return a + (b - a) * ew
    if fp.get("red"):   # r3: red-faced with rage
        pn.eblob(ex, 0.0, 0.95, 0.9, "#e8402a", clip=m, opacity=fp["red"], blur=0.3)
    for (sx, sy, sw, sh, st), (wx, wy, ww, wh) in (((-0.27 + ex, -0.02, 0.105, 0.14, -0.1), (-0.27 + ex, -0.05, 0.12, 0.17)), ((0.25 + ex, -0.04, 0.1, 0.14, -0.05), (0.25 + ex, -0.06, 0.115, 0.17))):
        eye_t(pn, L(sx, wx) + fp.get("look", 0.0) * 0.03, L(sy, wy), L(sw, ww), L(sh, wh), L(st, 0.0), L(0.38, 0.02), L(0.35, 0.0), eo, arc, clip=m)
    if sp.get("monocle"):
        pn.cv.stroke(ellipse(pn.ox + (0.25 + ex) * pn.R, pn.oy - 0.05 * pn.R, 0.2 * pn.R, 0.21 * pn.R), GOLD_D, pn.w(0.04))
        pn.eblob(0.18 + ex, -0.14, 0.06, 0.035, "#ffffff", opacity=0.6, rot=-0.6)
        pn.line([(0.42 + ex, 0.05), (0.6, 0.45), (0.75, 0.9)], 0.018, GOLD_D)
    by = -0.4 - bl
    brow(pn, -0.52 + ex, by + 0.02 - 0.0, -0.14 + ex, by - 0.04 - bt, th=0.09, clip=m, bend=0.03)
    brow(pn, 0.07 + ex, by - 0.05 - bt, 0.44 + ex, by - 0.0, th=0.09, clip=m, bend=0.03)
    if sp.get("freckles"):
        for (x, y) in ((-0.5, 0.18), (-0.42, 0.25), (-0.55, 0.28), (0.42, 0.16), (0.5, 0.24), (0.38, 0.26)):
            pn.eblob(x + ex, y, 0.022, 0.02, "#c87a4a", clip=m, opacity=0.8)
    if (fp.get("mouth") in ("laugh", "grin", "buck", "shout") or fp.get("mo_open", 0) > 0.35 or fp.get("mo_smile", 0) > 0.6) and not sp.get("blush"):   # r3: flushed cheeks when they're laughing or yelling
        for x in (-0.52, 0.5): pn.eblob(x + ex, 0.2, 0.13, 0.07, "#f08a8a", clip=m, opacity=0.4, blur=0.04)
    if sp.get("blush"):
        for x in (-0.5, 0.5): pn.eblob(x + ex, 0.22, 0.13, 0.07, "#f0a0a0", clip=m, opacity=0.35, blur=0.04)
    if sp.get("stubble"):
        r = random.Random(3)
        for _ in range(70):
            a = r.uniform(0.25, 2.9); rr = r.uniform(0.72, 0.97)
            x, y = math.cos(a) * rr, 0.05 + math.sin(a) * rr * 0.95
            if y > 0.3: pn.eblob(x, y, 0.012, 0.012, "#6a6070", clip=m, opacity=0.6)
    mo = fp.get("mouth", "smirk"); mx = 0.03 + ex; my = 0.36
    if "mo_open" in fp:   # rig: the continuous mouth (every in-between drawable, so faces melt instead of switching)
        mouth_param(pn, mx, my, fp, m); mo = "param"
    elif mo == "smirk":   # one corner up, closed
        pn.line([(mx - 0.22, my + 0.02), (mx, my + 0.05), (mx + 0.18, my - 0.02), (mx + 0.24, my - 0.08)], 0.045, clip=m)
        pn.line([(mx + 0.2, my - 0.1), (mx + 0.27, my - 0.03)], 0.03, clip=m)
    elif mo == "laugh":
        mouth_laugh(pn, mx, my - 0.07, 0.37, 0.4 * fp.get("mh", 1.0), tilt=-0.08, clip=m)
    elif mo == "grin":
        mouth_laugh(pn, mx, my - 0.05, 0.36, 0.25, tilt=-0.05, clip=m)
    elif mo in ("open", "shout", "gasp"):
        rx, ry = {"open": (0.14, 0.12), "shout": (0.25, 0.29), "gasp": (0.13, 0.22)}[mo]
        mm = pn.cv.shape(ellipse(pn.ox + mx * pn.R, pn.oy + (my + 0.02) * pn.R, rx * pn.R, ry * pn.R), "#6a1c24", INK, pn.w(0.045), clip=m)
        pn.eblob(mx + 0.01, my + 0.02 + ry * 0.55, rx * 0.7, ry * 0.45, "#ec7a82", clip=mm)
    elif mo == "buck":   # big grin with two buck teeth hanging over the lower lip
        mm = pn.cv.shape(pn.P([(mx - 0.25, my - 0.02), (mx + 0.25, my - 0.04), (mx + 0.2, my + 0.12), (mx, my + 0.18), (mx - 0.2, my + 0.12)]), "#6a1c24", INK, pn.w(0.045), clip=m)
        for dx in (-0.075, 0.005):
            pn.shape([(mx + dx, my - 0.03), (mx + dx + 0.075, my - 0.035), (mx + dx + 0.07, my + 0.12), (mx + dx + 0.005, my + 0.125)], "#fffdf6", lw=0.025, n=0)
        pn.eblob(mx, my + 0.13, 0.12, 0.04, "#ec7a82", clip=mm)
    elif mo == "frown":
        pn.line([(mx - 0.2, my + 0.08), (mx, my), (mx + 0.2, my + 0.08)], 0.045, clip=m)
    elif mo == "sleep":
        pn.ell(mx, my + 0.02, 0.06, 0.05, "#6a1c24", lw=0.035, clip=m)
    else:
        pn.line([(mx - 0.15, my), (mx + 0.15, my)], 0.045, clip=m)
    if sp.get("moustache") == "droopy":
        for sd in (-1, 1):
            pn.shape([(mx, my - 0.13), (mx + sd * 0.25, my - 0.12), (mx + sd * 0.36, my + 0.05), (mx + sd * 0.33, my + 0.25), (mx + sd * 0.25, my + 0.05), (mx + sd * 0.05, my - 0.03)], sp.get("hair", "#3a2a22"), lw=0.03, n=12)
    elif sp.get("moustache") == "handlebar":
        for sd in (-1, 1):
            pts = [(mx, my - 0.12), (mx + sd * 0.3, my - 0.1), (mx + sd * 0.5, my - 0.16), (mx + sd * 0.58, my - 0.3), (mx + sd * 0.5, my - 0.36), (mx + sd * 0.46, my - 0.28),
                   (mx + sd * 0.5, my - 0.22), (mx + sd * 0.38, my - 0.02), (mx + sd * 0.05, my - 0.02)]
            pn.shape(pts, pn.grad(sp.get("hair", "#2a2024"), mix(sp.get("hair", "#2a2024"), "#ffffff", 0.2), (mx, my - 0.1), (mx + sd * 0.5, my - 0.3)), lw=0.03, n=14)
    if fp.get("toothpick", sp.get("toothpick")) and (mo in ("smirk", "shut", "grin", "frown") or (mo == "param" and fp.get("mo_open", 0) < 0.22)):
        pn.line([(mx + 0.18, my - 0.04), (mx + 0.48, my - 0.14)], 0.05, INK); pn.line([(mx + 0.18, my - 0.04), (mx + 0.48, my - 0.14)], 0.025, "#f2deb0")
    if fp.get("vein"):   # r3: a popping cartoon anger vein on the forehead
        vx, vy = -0.55 + ex, -0.68
        for qx in (-1, 1):
            for qy in (-1, 1):
                pn.line([(vx + qx * 0.03, vy + qy * 0.12), (vx + qx * 0.07, vy + qy * 0.06), (vx + qx * 0.12, vy + qy * 0.03)], 0.04, "#d0202a", clip=m)
    if fp.get("sweat"):   # r3: flying sweat drops
        for (x, y, k) in ((0.86 + ex, -0.4, 1.0), (-0.95 + ex, -0.15, 0.8)):
            pn.shape([(x, y - 0.14 * k), (x + 0.07 * k, y), (x + 0.045 * k, y + 0.07 * k), (x - 0.045 * k, y + 0.07 * k), (x - 0.07 * k, y)], "#a8dcf8", lw=0.025, n=10)
            pn.eblob(x - 0.02 * k, y - 0.01, 0.018 * k, 0.03 * k, "#ffffff", opacity=0.9)


def _qbez(a, c, b, n=14):
    return [((1 - t) ** 2 * a[0] + 2 * (1 - t) * t * c[0] + t * t * b[0], (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * c[1] + t * t * b[1]) for t in np.linspace(0, 1, n)]


def mouth_param(pn, mx, my, fp, clip):
    """rig mouth: mo_open 0..1, mo_smile -1..1, mo_wide ~0.4..1.4, mo_asym -1..1, mo_teeth 0..1.
    rk4 (2026-12-02, after Rick's talking mouth close up): a wide crescent (~68% of the face at mo_wide 1), corners lifted by
    the smile, the top lip a shallow smile curve and the bottom a deep U; a dark ink-navy inside; a row of big separate
    white tooth tiles always along the top lip; a lower row when it opens wide; a tongue once the gap is deep."""
    o = max(0.0, fp.get("mo_open", 0.0)); s_ = fp.get("mo_smile", 0.0); w = fp.get("mo_wide", 1.0); a = fp.get("mo_asym", 0.0)
    sp_ = max(s_, 0.0)
    hw = 0.3 + 0.38 * w + 0.06 * sp_
    L = (mx - hw, my - 0.16 * s_ + 0.03 * a); R = (mx + hw, my - 0.16 * s_ - 0.09 * a)
    ym = (L[1] + R[1]) / 2
    top_mid = ym + 0.06 * sp_ - 0.13 * o * (1 - 0.5 * sp_)
    bot_mid = min(my + 0.5, ym + 0.05 + 0.24 * sp_ + 0.36 * o)
    tc = (mx + 0.02 * a, 2 * top_mid - ym); bc = (mx + 0.02 * a, 2 * bot_mid - ym)
    if bot_mid - top_mid < 0.06:
        pn.line(_qbez(L, (mx, 2 * (ym + 0.09 * s_) - ym), R), 0.055, clip=clip)
        if a > 0.4: pn.line([(R[0] - 0.03, R[1] - 0.03), (R[0] + 0.05, R[1] + 0.04)], 0.035 * min(1.0, (a - 0.4) / 0.3), clip=clip)
        return
    def q(a_, c_, b_, t): return ((1 - t) ** 2 * a_[0] + 2 * (1 - t) * t * c_[0] + t * t * b_[0], (1 - t) ** 2 * a_[1] + 2 * (1 - t) * t * c_[1] + t * t * b_[1])
    pts = _qbez(L, tc, R, 28) + _qbez(R, bc, L, 28)[1:-1]
    mm = pn.cv.shape(pn.P(pts), "#1f1a2c", INK, pn.w(0.05), clip=clip)
    gap = bot_mid - top_mid
    teeth = fp.get("mo_teeth", max(0.0, min(1.0, (s_ - 0.15) * 1.6)))
    teeth = max(teeth, 0.6)   # Rick's talking mouth always shows its top tiles
    n = 5 if hw > 0.55 else 4; th = min(0.16, 0.085 + 0.05 * teeth, gap * 0.5); g = 0.024
    for i in range(n):
        u0 = 0.12 + 0.76 * i / n + g; u1 = 0.12 + 0.76 * (i + 1) / n - g
        top = [q(L, tc, R, u0 + (u1 - u0) * k / 4) for k in range(5)]
        tile = top + [(x, y + th) for (x, y) in reversed(top)]
        pn.cv.blob(pn.P(tile), "#fbf8f0", clip=mm, opacity=min(1.0, teeth * 3.0))
    if o > 0.5:
        for i in range(3):
            u0 = 0.25 + 0.5 * i / 3 + 0.015; u1 = 0.25 + 0.5 * (i + 1) / 3 - 0.015
            bot = [q(R, bc, L, 1 - (u0 + (u1 - u0) * k / 4)) for k in range(5)]
            tile = bot + [(x, y - 0.055) for (x, y) in reversed(bot)]
            pn.cv.blob(pn.P(tile), "#fbf8f0", clip=mm, opacity=min(1.0, (o - 0.5) * 4))
    if gap > 0.22:
        pn.eblob(mx + 0.02 + 0.02 * a, bot_mid - 0.04, hw * 0.45, 0.05 + 0.08 * o, "#d84a5c", clip=mm, opacity=min(1.0, (gap - 0.22) * 6))
    pn.cv.stroke(pn.P(pts) + [pn.P(pts)[0]], INK, pn.w(0.055))


# string presets -> rig mouth params (so the old expressions blend with the new rig)
MOUTH_P = dict(smirk=dict(mo_open=0.0, mo_smile=0.15, mo_wide=0.95, mo_asym=0.9), laugh=dict(mo_open=0.62, mo_smile=0.95, mo_wide=1.15, mo_asym=0.0),
               grin=dict(mo_open=0.2, mo_smile=1.0, mo_wide=1.2, mo_asym=0.0, mo_teeth=1.0), shout=dict(mo_open=0.85, mo_smile=-0.25, mo_wide=1.05, mo_asym=0.0),
               gasp=dict(mo_open=0.62, mo_smile=0.0, mo_wide=0.5, mo_asym=0.0), frown=dict(mo_open=0.0, mo_smile=-0.8, mo_wide=0.9, mo_asym=0.0),
               shut=dict(mo_open=0.0, mo_smile=0.0, mo_wide=0.8, mo_asym=0.0), open=dict(mo_open=0.35, mo_smile=0.0, mo_wide=0.7, mo_asym=0.0),
               buck=dict(mo_open=0.3, mo_smile=1.0, mo_wide=1.15, mo_asym=0.0, mo_teeth=1.0), sleep=dict(mo_open=0.12, mo_smile=0.0, mo_wide=0.35, mo_asym=0.0))


# ------------------------------------------------------------------ hats (worn: brim behind the head's top, crown over it)
def hat(pn, sp, tilt=0.0):
    k = sp.get("hat"); c = sp.get("hat_col", "#6a4426"); ca, sa = math.cos(tilt), math.sin(tilt)
    def T(x, y): return (x * ca - y * sa, x * sa + y * ca)
    if k is None: return
    if k in ("cowboy", "straw", "flat"):
        wide = {"cowboy": 1.62, "straw": 1.75, "flat": 1.4}[k]
        by = -0.72
        brim = [T(wide * math.cos(a), by + 0.26 * math.sin(a) - (0.12 * math.cos(a) ** 2 if k == "cowboy" else 0)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
        bm = pn.shape(brim, pn.grad(mix(c, "#ffffff", 0.12), mix(c, "#000000", 0.2), T(0, by - 0.25), T(0, by + 0.25)), lw=0.05, n=0)
        if k == "straw":   # weave + frayed edge
            for a in np.linspace(0, 2 * math.pi, 40, endpoint=False):
                pn.line([T(wide * 0.6 * math.cos(a), by + 0.16 * math.sin(a)), T(wide * 1.02 * math.cos(a), by + 0.27 * math.sin(a))], 0.012, mix(c, "#000000", 0.25), clip=bm, opacity=0.7)
            for a in np.linspace(0.1, math.pi - 0.1, 14):
                x, y = T(wide * math.cos(a), by + 0.26 * math.sin(a)); pn.line([(x, y), (x + 0.02, y + 0.09)], 0.018, mix(c, "#000000", 0.3))
        crown_h = {"cowboy": 0.62, "straw": 0.5, "flat": 0.36}[k]
        cw = 0.82
        crown = [T(-cw, by), T(-cw * 0.98, by - crown_h * 0.6), T(-cw * 0.8, by - crown_h), T(-0.2, by - crown_h * (0.84 if k == "cowboy" else 1.0)), T(0, by - crown_h * (0.75 if k == "cowboy" else 1.0)),
                 T(0.2, by - crown_h * (0.84 if k == "cowboy" else 1.0)), T(cw * 0.8, by - crown_h), T(cw * 0.98, by - crown_h * 0.6), T(cw, by)]
        cm = pn.shape(crown + [T(cw * 0.6, by + 0.08), T(0, by + 0.1), T(-cw * 0.6, by + 0.08)], pn.grad(mix(c, "#ffffff", 0.15), mix(c, "#000000", 0.25), T(-0.5, by - crown_h), T(0.6, by)), lw=0.05, n=16)
        if k == "cowboy":
            pn.line([T(0, by - crown_h * 0.74), T(0.02, by - crown_h * 0.35)], 0.03, INK, clip=cm, opacity=0.6)   # the pinch
        bc = sp.get("band", mix(c, "#000000", 0.5))
        pn.blob([T(-cw * 1.01, by - 0.04), T(cw * 1.01, by - 0.04), T(cw * 1.01, by - 0.19), T(-cw * 1.01, by - 0.19)], bc, clip=cm, n=0)
        if k == "straw":
            for x in np.linspace(-cw, cw, 12): pn.line([T(x, by - 0.2), T(x * 0.9, by - crown_h)], 0.012, mix(c, "#000000", 0.25), clip=cm, opacity=0.6)
        # the brim's near edge passes in front of the head: redraw its lower arc over the crown base
        arc = [T(wide * math.cos(a), by + 0.26 * math.sin(a) - (0.12 * math.cos(a) ** 2 if k == "cowboy" else 0)) for a in np.linspace(0.05, math.pi - 0.05, 30)]
        pn.line(arc, 0.05, INK, n=0)
    elif k == "bowler":
        by = -0.7
        pn.shape([T(1.05 * math.cos(a), by + 0.17 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)], pn.grad(mix(c, "#ffffff", 0.1), mix(c, "#000000", 0.3), T(0, by - 0.1), T(0, by + 0.15)), lw=0.045, n=0)
        dm = pn.shape([T(-0.78, by), T(-0.75, by - 0.45), T(-0.4, by - 0.82), T(0, by - 0.9), T(0.4, by - 0.82), T(0.75, by - 0.45), T(0.78, by), T(0, by + 0.06)], pn.radial(mix(c, "#ffffff", 0.25), mix(c, "#000000", 0.3), T(-0.3, by - 0.6), 1.0), lw=0.05, n=20)
        pn.blob([T(-0.8, by - 0.04), T(0.8, by - 0.04), T(0.8, by - 0.16), T(-0.8, by - 0.16)], mix(c, "#000000", 0.55), clip=dm, n=0)
        pn.eblob(*T(-0.35, by - 0.6), 0.15, 0.07, "#ffffff", clip=dm, opacity=0.35, rot=-0.5 + tilt)
    elif k == "top":
        by = -0.7; th = sp.get("top_h", 1.45)
        pn.shape([T(1.12 * math.cos(a), by + 0.19 * math.sin(a) - 0.06 * math.cos(a) ** 2) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)], pn.grad("#3a3640", "#0e0c12", T(0, by - 0.1), T(0, by + 0.15)), lw=0.045, n=0)
        tm = pn.shape([T(-0.72, by), T(-0.76, by - th * 0.5), T(-0.8, by - th), T(0.8, by - th), T(0.76, by - th * 0.5), T(0.72, by), T(0, by + 0.05)], pn.grad("#3e3a46", "#121016", T(-0.7, 0), T(0.8, 0)), lw=0.05, n=0)
        pn.ell(*T(0, by - th), 0.8, 0.13, "#2a2630", lw=0.045, rot=tilt)
        pn.blob([T(-0.8, by - 0.04), T(0.8, by - 0.04), T(0.8, by - 0.24), T(-0.8, by - 0.24)], sp.get("band", "#5a1a24"), clip=tm, n=0)
        pn.blob([T(-0.5, by - 0.3), T(-0.38, by - 0.3), T(-0.42, by - th + 0.1), T(-0.55, by - th + 0.1)], "#ffffff", clip=tm, n=0, opacity=0.18)
    elif k == "cap":
        by = -0.72
        cm = pn.shape([T(-0.98, by + 0.05), T(-0.9, by - 0.4), T(-0.2, by - 0.62), T(0.6, by - 0.5), T(1.0, by - 0.1), T(0.98, by + 0.05)], pn.grad(mix(c, "#ffffff", 0.15), mix(c, "#000000", 0.25), T(0, by - 0.6), T(0, by)), lw=0.045, n=16)
        pn.shape([T(0.3, by + 0.02), T(1.4, by - 0.02), T(1.42, by + 0.14), T(0.3, by + 0.14)], mix(c, "#000000", 0.35), lw=0.04, n=8)
        pn.ell(*T(-0.2, by - 0.6), 0.07, 0.05, mix(c, "#000000", 0.3), lw=0.02)
    elif k == "crown":
        by = -0.74
        pts = [T(-0.78, by + 0.05), T(-0.88, by - 0.68), T(-0.42, by - 0.32), T(0.0, by - 0.85),
               T(0.42, by - 0.32), T(0.88, by - 0.68), T(0.78, by + 0.05), T(0.0, by + 0.12)]
        cm = pn.shape(pts, pn.grad(GOLD_L, GOLD_D, T(-0.5, by - 0.8), T(0.5, by + 0.1)), lw=0.05, n=0)
        pn.blob([T(-0.8, by + 0.04), T(0.8, by + 0.04), T(0.8, by - 0.14), T(-0.8, by - 0.14)], sp.get("band", "#7a1428"), clip=cm, n=0)
        for jx, jy, jc in ((-0.42, by - 0.05, "#e02a38"), (0.0, by - 0.06, "#2a78e0"), (0.42, by - 0.05, "#28a84a")):
            pn.ell(*T(jx, jy), 0.07, 0.07, jc, lw=0.02)


# ------------------------------------------------------------------ props held in a hand
def prop(pn, kind, x, y, rot=0.0, s=1.0):
    ca, sa = math.cos(rot), math.sin(rot)
    def T(u, v): return (x + (u * ca - v * sa) * s, y + (u * sa + v * ca) * s)
    if kind == "beancan":
        cm = pn.shape([T(-0.2, -0.3), T(0.2, -0.3), T(0.2, 0.3), T(-0.2, 0.3)], pn.grad("#d8dce4", "#8a909a", T(-0.2, 0), T(0.2, 0)), lw=0.04, n=0)
        pn.blob([T(-0.2, -0.15), T(0.2, -0.15), T(0.2, 0.17), T(-0.2, 0.17)], "#c8302a", clip=cm, n=0)
        pn.blob([T(-0.08, -0.08), T(0.08, -0.08), T(0.08, 0.1), T(-0.08, 0.1)], "#f2deb0", clip=cm, n=0)
        pn.ell(*T(0, -0.3), 0.2 * s, 0.05 * s, "#eef0f4", lw=0.03, rot=rot)
    elif kind == "coinbag":
        bm = pn.shape([T(-0.1, -0.4), T(0.1, -0.4), T(0.12, -0.28), T(0.38, -0.05), T(0.42, 0.25), T(0.2, 0.42), T(-0.2, 0.42), T(-0.42, 0.25), T(-0.38, -0.05), T(-0.12, -0.28)],
                      pn.grad("#d8b884", "#8a6a3a", T(0, -0.3), T(0, 0.4)), lw=0.045, n=16)
        pn.line([T(-0.14, -0.28), T(0.14, -0.28)], 0.05, "#5a3a1a")
        pn.line([T(-0.05, -0.05), T(0.05, 0.25)], 0.05, "#3a5a2a", clip=bm); pn.line([T(0.12, 0.0), T(-0.1, 0.05), T(0.08, 0.15), T(-0.12, 0.22)], 0.04, "#3a5a2a", clip=bm)
    elif kind == "coin":
        pn.ell(*T(0, 0), 0.13 * s, 0.13 * s, pn.radial(GOLD_L, GOLD_D, T(-0.04, -0.04), 0.15 * s), lw=0.03)
        pn.ell(*T(0, 0), 0.08 * s, 0.08 * s, GOLD, lw=0.015)
    elif kind == "can":   # watering can
        bm = pn.shape([T(-0.35, -0.25), T(0.3, -0.25), T(0.32, 0.3), T(-0.37, 0.3)], pn.grad("#9aa4a8", "#4a5458", T(-0.3, -0.2), T(0.3, 0.3)), lw=0.045, n=0)
        pn.line([T(0.3, 0.1), T(0.8, -0.3)], 0.12, INK); pn.line([T(0.3, 0.1), T(0.8, -0.3)], 0.07, "#7a8488")
        pn.shape([T(0.75, -0.38), T(0.95, -0.42), T(0.9, -0.22), T(0.75, -0.25)], "#7a8488", lw=0.03, n=0)
        pn.line([T(-0.3, -0.25), T(-0.05, -0.6), T(0.25, -0.25)], 0.06, INK, n=8)


# ------------------------------------------------------------------ the person
def person(cv, ox, oy, R, sp, pose=None):
    pose = pose or {}; pn = Pen(cv, ox, oy, R)
    fp = pose.get("face", {}); lean = pose.get("lean", 0.0)
    bw = sp.get("bodyw", 0.62); y0, y1 = 0.78, 0.78 + sp.get("bodyh", 2.05)
    bx = sp.get("bodyx", 0.08)
    x0, x1 = bx - bw, bx + bw
    # limbs behind the body: legs then arms (arms in front only when pose says so)
    part(pn, "tails")   # r3d: tails are their own rig part (hung behind the legs, they swing)
    if sp.get("coat_kind") in ("duster", "frock"):   # coat tails: ONE panel hanging BEHIND the legs, a centre vent, straight sides
        L = 1.05 if sp["coat_kind"] == "duster" else 0.62; c = sp["coat"]; sw = pose.get("tail_swing", 0.0)
        xl, xr = bx - bw * 0.92, bx + bw * 0.92; yb = y1 + L
        pts = [(xl, y1 - 0.6), (xr, y1 - 0.6), (xr + 0.12 + sw, yb - 0.04), (bx + 0.1 + sw, yb), (bx + 0.02 + sw * 0.8, yb - 0.32), (bx - 0.06 + sw, yb + 0.01), (xl - 0.12 + sw, yb - 0.03)]
        tm = pn.shape(pts, pn.grad(mix(c, "#000000", 0.18), mix(c, "#000000", 0.4), (0, y1 - 0.4), (0, yb)), lw=0.05, n=0)
        for xx in (xl + 0.2, xr - 0.25): pn.line([(xx, y1), (xx + (0.06 if xx > bx else -0.06) + sw, yb - 0.05)], 0.02, INK, clip=tm, opacity=0.4)
    part(pn, "limbs")
    legs = pose.get("legs") or [[(bx - 0.28, y1 - 0.2), (bx - 0.36, y1 + 1.0), (bx - 0.42, y1 + 2.05)], [(bx + 0.3, y1 - 0.2), (bx + 0.4, y1 + 1.0), (bx + 0.5, y1 + 2.05)]]
    for lg in legs:
        noodle(pn, lg, LW); foot(pn, lg[-1][0], lg[-1][1] + 0.02, 1 if lg[-1][0] > bx else -1)
    arms = pose.get("arms") or [[(x0 + 0.15, y0 + 0.4), (x0 - 0.25, y0 + 1.0), (x0 - 0.28, y0 + 1.6)], [(x1 - 0.15, y0 + 0.4), (x1 + 0.25, y0 + 1.0), (x1 + 0.28, y0 + 1.6)]]
    front = pose.get("front", [False, False])
    for a, fr in zip(arms, front):
        if not fr: noodle(pn, a, LW); hand(pn, a[-1][0], a[-1][1], 0.12)
    for pr in pose.get("props_back", []): prop(pn, *pr)
    part(pn, "body")
    mb = underrobe(pn, x0, x1, y0, y1, col=sp.get("base", "#3a3240"), back=(-0.1, 0.04, 1.03))
    if sp.get("coat"): coat(pn, mb, sp, x0, x1, y0, y1)
    else: overalls_shirt(pn, mb, sp, x0, x1, y0, y1)
    if sp.get("watch"): watch_chain(pn, mb, bx, y0 + 1.05)
    shade(pn, mb, x0 + 0.05, (y0 + y1) / 2, 0.25, 1.2, 0.3); shade(pn, mb, x1 - 0.02, (y0 + y1) / 2, 0.2, 1.1, 0.25)
    reink(pn)
    if sp.get("bandana"): bandana(pn, sp, y0)
    if sp.get("bowtie"): bowtie(pn, y0 + 0.05, sp["bowtie"])
    part(pn, "limbs")
    for a, fr in zip(arms, front):
        if fr: noodle(pn, a, LW); hand(pn, a[-1][0], a[-1][1], 0.12)
    for pr in pose.get("props", []): prop(pn, *pr)
    part(pn, "head")
    hp = Pen(cv, ox + lean * R * 0.15, oy, R * sp.get("headk", 1.0))
    if (sp.get("hat") in ("top", "bowler", "cowboy", "straw", "flat", "cap") or sp.get("big_hair")) and sp.get("hair_back"):
        hp.blob(sp["hair_back"], sp.get("hair", "#2a2024"))
    m = head(hp)
    if sp.get("hair_front"): hp.blob(sp["hair_front"], sp.get("hair", "#2a2024"), clip=m, n=10)
    part(hp, "face"); face(hp, m, sp, fp)
    if sp.get("beard"):
        c = sp.get("hair", "#2a2024")
        hp.shape([(-0.95, 0.2), (-0.7, 0.55), (-0.3, 0.62), (0.3, 0.6), (0.7, 0.52), (0.95, 0.2), (0.88, 0.6), (0.6, 0.92), (0.0, 1.05), (-0.6, 0.92), (-0.88, 0.6)], c, lw=0.035, n=10)
    part(hp, "hat"); hat(hp, sp, pose.get("hat_tilt", sp.get("hat_tilt", 0.0)))
    return pn


# ------------------------------------------------------------------ the roles
ROLES = {
    # HE: the cattle dealer. Brown wide-brim hat, long dusty duster coat, toothpick, sly smirk, stubble.
    "he": dict(hat="cowboy", hat_col="#7a5230", band="#3a2414", coat="#a8865a", coat_kind="duster", shirt="#d8c8a8", vest="#5a3a26",
               base="#4a3a2a", toothpick=True, stubble=True, hair="#3a2a20", hair_front=[(-1.1, -0.6), (-0.6, -0.72), (-0.75, -0.4), (-1.05, -0.2)], seed=11),
    # HE at Wall Street, years later: black frock coat, white shirt, black bow tie, top hat - still the toothpick and stubble
    "he_suit": dict(hat="top", coat="#26222c", coat_kind="frock", shirt="#f6f2ea", vest="#3a3440", bowtie="#101014", base="#18161c",
                    toothpick=True, stubble=True, hair="#3a2a20", hair_front=[(-1.1, -0.6), (-0.6, -0.72), (-0.75, -0.4), (-1.05, -0.2)], band="#2a2630"),
    # cowhand 1: red bandana, freckles, flat hat pushed back, blue work shirt with suspenders
    "hand1": dict(hat="flat", hat_col="#c8a46a", band="#6a4a2a", hat_tilt=-0.12, shirt="#6a8ab0", suspenders="#5a3a22", belt=True, bandana="#d8322a", freckles=True,
                  hair="#c8642a", hair_front=[(-1.1, -0.65), (0.5, -0.75), (0.1, -0.45), (-0.4, -0.55), (-1.0, -0.2)], base="#3a4a5a", bodyw=0.58),
    # cowhand 2: straw hat, buck teeth, red/cream plaid shirt, belt
    "hand2": dict(hat="straw", hat_col="#e2c470", band="#a83a2a", shirt="#c83a30", plaid="#f2dcc0", belt=True, hair="#6a4a2a", base="#5a2a24",
                  bodyw=0.56, bodyh=2.2, blush=True),
    # cowhand 3: brown bowler, droopy moustache, cream shirt + leather vest
    "hand3": dict(hat="bowler", hat_col="#5a3e2a", shirt="#ece2cc", leather_vest="#8a5a32", belt=True, moustache="droopy", hair="#4a3424", base="#3a2a20",
                  bodyw=0.68, hair_front=[(0.6, -0.55), (1.1, -0.6), (1.1, 0.0), (0.92, -0.1)]),
    # the BUYER: top hat, green frock coat, purple/cream striped waistcoat, gold watch chain, monocle, handlebar moustache, round
    "buyer": dict(hat="top", top_h=1.7, band="#6a1a3a", coat="#2e5a44", coat_kind="frock", shirt="#fbf6ec", vest="#e8dcc0", vest_stripes="#7a3a6a",
                  watch=True, monocle=True, moustache="handlebar", hair="#5a5258", base="#1e3a2c", bodyw=0.95, bodyh=2.15, bowtie="#6a1a3a", deepv=True, blush=True),
    # 02-window-tax cast (1696 England): distinct silhouettes, hats, coats & faces
    "he_wt": dict(hat="flat", hat_col="#5a3822", band="#2a1a10", coat="#9a522c", coat_kind="frock", shirt="#f4ead6", vest="#4a5a3a",
                  base="#2d2622", hair="#3a281c", hair_front=[(-1.05, -0.6), (-0.5, -0.7), (-0.75, -0.35), (-1.05, -0.15)],
                  stubble=True, bodyw=0.62, bodyh=2.05, seed=21),
    "inspector": dict(hat="top", top_h=1.72, band="#8c1e28", coat="#781c26", coat_kind="frock", shirt="#f8f4ea", vest="#1e2438",
                      vest_stripes="#d8b858", watch=True, monocle=True, moustache="handlebar", hair="#4a444c", base="#1c1c24",
                      bodyw=0.68, bodyh=2.18, bowtie="#181822", deepv=True, seed=22),
    "king": dict(hat="crown", band="#8c1428", coat="#581a42", coat_kind="duster", shirt="#fbf6ea", vest="#c89a2c",
                 watch=True, moustache="handlebar", beard=True, hair="#5e4c3a",
                 hair_back=[(-1.35, 0.35), (-1.45, -0.45), (-1.1, -1.2), (0.0, -1.4), (1.1, -1.2), (1.45, -0.45), (1.35, 0.35)],
                 base="#2c1224", bodyw=0.88, bodyh=2.15, bowtie="#c89a2c", deepv=True, seed=23),
    "neighbor1": dict(hat="bowler", hat_col="#4a4e5a", coat="#2f5a4a", coat_kind="jacket", shirt="#efe6d2", vest="#7a5a2c",
                      base="#24302a", hair="#7a4424", freckles=True, bodyw=0.58, bodyh=1.98, seed=24),
    "neighbor2": dict(hat="cap", hat_col="#6a5a3a", shirt="#c8783a", plaid="#5a3822", suspenders="#3a2618", belt=True,
                      moustache="droopy", hair="#8a7a6a", base="#3a3228", bodyw=0.72, bodyh=2.12, seed=25),
    "mason": dict(hat="flat", hat_col="#c8b89a", band="#6a5a40", shirt="#dcd4c2", leather_vest="#7a5234", belt=True,
                  bandana="#c8382a", hair="#3a2a20", base="#3a3028", bodyw=0.64, bodyh=2.06, seed=26),
    # 03-chain-boats cast (1866 Elbe River, Magdeburg): 5 unique locked character silhouettes
    "eng": dict(hat="flat", hat_col="#1e2d44", band="#c89a2c", coat="#223652", coat_kind="frock", shirt="#f4ede0",
                vest="#c89a2c", vest_stripes="#182438", bowtie="#7a1c26", deepv=True,
                moustache="handlebar", hair="#34261e", base="#18202c", bodyw=0.62, bodyh=2.08, seed=31),
    "capt1": dict(hat="bowler", hat_col="#2a221e", band="#c89a2c", coat="#982a24", coat_kind="frock", shirt="#f6f0e4",
                  vest="#d8b24c", vest_stripes="#5a1c18", watch=True, beard=True, moustache="handlebar",
                  hair="#5a4638", base="#241c18", bodyw=0.76, bodyh=2.14, seed=32),
    "capt2": dict(hat="straw", hat_col="#cca85c", band="#22344a", coat="#405a3c", coat_kind="jacket", shirt="#ebe2cc",
                  vest="#b8882e", freckles=True, moustache="droopy", hair="#704a2c", base="#283226",
                  bodyw=0.66, bodyh=2.04, seed=33),
    "smith": dict(hat="cap", hat_col="#34241a", shirt="#e0d4bc", leather_vest="#6e3e22", suspenders="#3a2214",
                  belt=True, beard=True, stubble=True, hair="#261e1a", base="#2c221c",
                  bodyw=0.74, bodyh=2.10, seed=34),
    "crew1": dict(hat="cap", hat_col="#283d58", band="#d8b858", shirt="#3c6692", suspenders="#2a2018",
                  belt=True, bandana="#c83028", stubble=True, hair="#3a2c22",
                  hair_front=[(-1.05, -0.58), (-0.45, -0.7), (-0.75, -0.35), (-1.05, -0.15)],
                  base="#1e2a38", bodyw=0.58, bodyh=2.00, seed=35),
    # 04-white-orchards cast (US Apple Orchards): 4 distinct farm roles
    "wfarmer": dict(hat="straw", hat_col="#e0c068", band="#7a321e", shirt="#446d96", plaid="#264260",
                    suspenders="#5a361a", belt=True, bandana="#c83228", stubble=True,
                    hair="#3a2a1e", hair_front=[(-1.05, -0.62), (-0.45, -0.72), (-0.75, -0.38), (-1.05, -0.18)],
                    base="#26384a", bodyw=0.62, bodyh=2.06, seed=41),
    "orch_n1": dict(hat="cap", hat_col="#8a6842", band="#4a2e1a", shirt="#f0e8d4", leather_vest="#8a5426",
                    belt=True, freckles=True, moustache="droopy",
                    hair="#7a4e2c", base="#382c22", bodyw=0.72, bodyh=2.12, blush=True, seed=42),
    "orch_n2": dict(hat="flat", hat_col="#5e4632", band="#244028", shirt="#be4832", plaid="#ead2ac",
                    suspenders="#3a2818", belt=True,
                    hair="#523622", base="#283624", bodyw=0.58, bodyh=2.02, seed=43),
    "orch_g3": dict(hat="bowler", hat_col="#26382c", band="#8c2020", coat="#3c424a", coat_kind="jacket",
                    shirt="#ece4d2", vest="#7a5828", bowtie="#8a2020", deepv=True,
                    moustache="handlebar", hair="#443e3e", base="#1e2024", bodyw=0.78, bodyh=2.16, seed=44),
}

EXTRA_HATS = ["top", "bowler", "cap", "flat", "cowboy", "straw", None]
EXTRA_COATS = ["#3a3a4a", "#5a3a2a", "#2a4a5a", "#6a5a3a", "#4a2a3a", "#2a3a2a", "#7a6a5a", "#3a2a1a"]


def extra(seed):
    """crowd / traders: every one a different mix of hat, coat, shirt, hair and face"""
    r = random.Random(seed * 101 + 7)
    sp = dict(hat=EXTRA_HATS[seed % len(EXTRA_HATS)], hat_col=r.choice(["#3a3040", "#5a4030", "#6a6a6a", "#8a6a3a", "#2a2a2a", "#c8a46a"]),
              base="#2a2630", bodyw=r.uniform(0.5, 0.9), bodyh=r.uniform(1.9, 2.3), hair=r.choice(["#2a2024", "#5a3a2a", "#8a8a8a", "#c8642a", "#3a2a1a"]),
              band=r.choice(["#2a1a1a", "#6a1a2a", "#1a2a4a"]))
    if r.random() < 0.6:
        sp.update(coat=EXTRA_COATS[(seed * 3) % len(EXTRA_COATS)], coat_kind="frock", shirt=r.choice(["#f4eee2", "#e8e0d0", "#dfe6ee"]),
                  vest=r.choice([None, "#5a2a2a", "#2a3a5a", "#6a5a2a"]), bowtie=r.choice([None, "#101014", "#6a1a2a"]))
    else:
        sp.update(shirt=r.choice(["#6a8ab0", "#b0864a", "#8a4a4a", "#d8c8a8", "#5a7a5a"]), plaid=r.choice([None, "#f2dcc0", "#2a2a3a"]),
                  suspenders=r.choice([None, "#3a2a1a", "#6a1a1a"]), belt=r.random() < 0.5, bandana=r.choice([None, "#2a5aa8", "#d8a82a"]))
    sp["moustache"] = r.choice([None, None, "droopy", "handlebar"]); sp["beard"] = r.random() < 0.2; sp["freckles"] = r.random() < 0.2
    sp["eye_dx"] = r.uniform(-0.06, 0.06); sp["headk"] = r.uniform(0.92, 1.06)
    return sp


def trader(seed):
    """r3 (user: "a normal 1980s trading floor... people screaming... getting angry"): 1980s pit traders - loud coloured
    trading jackets (red, kelly green, royal blue, gold, orange, purple) or a pinstripe suit, a big lapel badge, a loose
    wide tie, big feathered hair or a mullet, lots of moustaches"""
    r = random.Random(seed * 131 + 11)
    jacket = r.random() < 0.72
    coat = r.choice(["#d8282a", "#1f8a3c", "#2a4ad0", "#e2ae1a", "#e8661c", "#7a2c9c", "#1aa0b0", "#e8e0c4"]) if jacket else r.choice(["#2a3048", "#3a3a40", "#4a3a2a"])
    shirtsleeves = r.random() < 0.3   # the user's note: "ties loose, jackets off" - some are down to a rumpled shirt
    hair = r.choice(["#2a2024", "#5a3a2a", "#8a6a4a", "#c8642a", "#3a2a1a", "#d8b878", "#7a7478"])
    style = r.choice(["feather", "mullet", "poof", "slick"])
    back = {"feather": [(-1.42, 0.05), (-1.55, -0.7), (-1.2, -1.42), (-0.3, -1.7), (0.6, -1.66), (1.3, -1.35), (1.55, -0.65), (1.42, 0.05), (1.0, 0.2), (-1.0, 0.2)],
            "mullet": [(-1.3, 0.7), (-1.45, -0.6), (-1.1, -1.38), (0.0, -1.58), (1.1, -1.38), (1.45, -0.6), (1.3, 0.7), (1.0, 0.95), (-1.0, 0.95)],
            "poof": [(-1.5, -0.1), (-1.68, -0.9), (-1.25, -1.62), (-0.2, -1.88), (0.9, -1.78), (1.6, -1.2), (1.62, -0.3), (1.2, 0.1), (-1.2, 0.1)],
            "slick": None}[style]
    front = {"feather": [(-1.3, -1.4), (1.3, -1.4), (1.25, -0.35), (0.8, -0.62), (0.2, -0.5), (-0.4, -0.66), (-0.9, -0.5), (-1.25, -0.3)],
             "mullet": [(-1.3, -1.4), (1.3, -1.4), (1.2, -0.45), (0.6, -0.72), (0.0, -0.6), (-0.6, -0.72), (-1.2, -0.45)],
             "poof": [(-1.3, -1.4), (1.3, -1.4), (1.25, -0.4), (0.7, -0.66), (0.1, -0.56), (-0.5, -0.7), (-1.25, -0.4)],
             "slick": [(-1.3, -1.4), (1.3, -1.4), (1.2, -0.45), (0.6, -0.78), (-0.6, -0.8), (-1.2, -0.45)]}[style]
    if shirtsleeves: coat = r.choice(["#f4f2ea", "#dce6f2", "#f2e6cc"])
    return dict(hat=None, coat=coat, coat_kind="jacket", deepv=True, big_hair=back is not None, hair_back=back, hair_front=front,
                shirt=r.choice(["#f6f6f2", "#dce8f4", "#f4e8d0", "#f0d8e0"]), tie=r.choice(["#b01a2a", "#1a3a8a", "#d8a82a", "#2a6a4a", "#6a1a4a", "#c84a1a", "#e8e0c8"]),
                tie_stripe=r.choice([None, "#f2e6c8", "#101418", "#d8a82a"]), open_dx=r.uniform(0.05, 0.2),
                badge=r.choice(["#f2e8c8", "#f8d020", "#ffffff", "#8ad0f8"]), base="#1c1c22", bodyw=r.uniform(0.55, 0.95), bodyh=r.uniform(1.9, 2.25),
                hair=hair, moustache=r.choice([None, "droopy", "droopy", "handlebar"]), beard=False, freckles=r.random() < 0.15,
                eye_dx=r.uniform(-0.06, 0.06), headk=r.uniform(0.94, 1.08), seed=seed) | (dict(badge=None, open_dx=0.02) if shirtsleeves else {})


EXPR = {   # face presets the shots use (tweenable: every value can be blended)
    "smirk": dict(eo=0.75, ew=0.0, mouth="smirk", brow=-0.03), "sly": dict(eo=0.55, ew=0.0, mouth="smirk", brow=-0.05, look=0.6),
    "laugh": dict(eo=0.0, arc=1.0, mouth="laugh", brow=0.05), "shout": dict(eo=1.0, ew=0.6, mouth="shout", brow=-0.08),
    "shock": dict(eo=1.0, ew=1.0, mouth="gasp", brow=0.12, brow_lift=0.08), "horror": dict(eo=1.0, ew=1.0, mouth="shout", brow=0.15, brow_lift=0.1),
    "sleep": dict(eo=0.0, arc=-1.0, mouth="sleep"), "grin": dict(eo=0.0, arc=1.0, mouth="grin"), "buckgrin": dict(eo=0.0, arc=1.0, mouth="buck"),
    "rage": dict(eo=1.0, ew=0.25, mouth="shout", brow=-0.2, red=0.38, vein=True, sweat=True),
    "panic": dict(eo=1.0, ew=1.0, mouth="gasp", brow=0.16, brow_lift=0.1, sweat=True),
    "proud": dict(eo=0.45, ew=0.0, mouth="grin", brow=0.0), "wink": dict(eo=0.6, mouth="smirk", brow=-0.03), "sad": dict(eo=0.8, ew=0.3, mouth="frown", brow=0.14),
}


if __name__ == "__main__":
    vec.SS = 2
    from PIL import Image
    R = 70; W, H = 2400, 1500
    cv = Canvas(W, H)
    show = [("he", "sly"), ("hand1", "laugh"), ("hand2", "buckgrin"), ("hand3", "laugh"), ("buyer", "proud"), ("he_suit", "smirk")]
    for k, (nm, ex) in enumerate(show):
        person(cv, 200 + k * 400, 210, R, ROLES[nm], dict(face=EXPR[ex]))
    for k in range(8):
        person(cv, 150 + k * 300, 1000, R * 0.8, extra(k), dict(face=EXPR[["smirk", "shout", "shock", "laugh", "proud", "sad", "grin", "horror"][k]]))
    im = cv.out(); bg = Image.new("RGBA", im.size, (196, 186, 170, 255)); bg.alpha_composite(im); bg.convert("RGB").save(sys.argv[1]); print("wrote", sys.argv[1])
