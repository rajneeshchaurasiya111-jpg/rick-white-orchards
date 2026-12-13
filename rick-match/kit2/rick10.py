"""w10 (user 2026-11-22: "they are shaped weird, their faces look like shit, their clothes are so lazily made").
Hand-built illustrations, part by part the way his characters are built (measured on ref_S09 at full size):
  - head: a clean round shape (a touch taller than wide), soft warm gradient, one soft shade crescent, thick ink line
  - eyes: a thick slanted lid line with a black half-oval hanging under it; brows: short thick round-ended bars
  - mouth: a D - near-straight top, round bottom, dark red inside, a white tooth band along the top with gaps, pink tongue
  - body: a NARROW dark under-robe; clothes are flat panels hung on the front (an armour apron), not patterns wrapped
    round a ball; every piece outlined; studs are gold rings with dark centres
  - limbs: thin ink noodles, ball hands
Units: head radius R = 1, origin at the head centre, y down.
python kit2/rick10.py out.png"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vec
from vec import Canvas, smooth, ellipse, INK, mix

GOLD, GOLD_D, GOLD_L = "#f2b630", "#a8670e", "#ffe28a"


class Pen:
    """draw in head units on a canvas: P(x, y) -> pixels"""
    def __init__(self, cv, ox, oy, R):
        self.cv, self.ox, self.oy, self.R = cv, ox, oy, R

    def P(self, pts): return [(self.ox + x * self.R, self.oy + y * self.R) for x, y in pts]
    def w(self, v): return v * self.R

    def shape(self, pts, fill, lw=0.045, clip=None, closed=True, n=24, ink=INK):
        p = smooth(self.P(pts), closed=closed, n=n) if n else self.P(pts)
        return self.cv.shape(p, fill, ink, self.w(lw), clip=clip)

    def poly(self, pts, fill, lw=0.045, clip=None):
        return self.cv.shape(self.P(pts), fill, INK, self.w(lw), clip=clip)

    def ell(self, x, y, rx, ry, fill, lw=0.045, clip=None, rot=0.0):
        return self.cv.shape(ellipse(self.ox + x * self.R, self.oy + y * self.R, rx * self.R, ry * self.R, rot=rot), fill, INK, self.w(lw), clip=clip)

    def blob(self, pts, color, clip=None, opacity=1.0, blur=0.0, n=24):
        p = smooth(self.P(pts), closed=True, n=n) if n else self.P(pts)
        self.cv.blob(p, color, clip=clip, opacity=opacity, blur=self.w(blur))

    def eblob(self, x, y, rx, ry, color, clip=None, opacity=1.0, blur=0.0, rot=0.0):
        self.cv.blob(ellipse(self.ox + x * self.R, self.oy + y * self.R, rx * self.R, ry * self.R, rot=rot), color, clip=clip, opacity=opacity, blur=self.w(blur))

    def line(self, pts, lw, color=INK, clip=None, opacity=1.0, n=16):
        p = smooth(self.P(pts), closed=False, n=n) if (n and len(pts) > 2) else self.P(pts)
        self.cv.stroke(p, color, self.w(lw), clip=clip, opacity=opacity)

    def grad(self, c0, c1, p0, p1):
        return self.cv.grad(c0, c1, self.P([p0])[0], self.P([p1])[0])

    def radial(self, c0, c1, ctr, r):
        return self.cv.radial(c0, c1, self.P([ctr])[0], r * self.R)


def part(pn, name):
    """w10 export: the drawing is cut into the puppet's cards (limbs / body / head / face / hat / prop). When a canvas asks for
    some parts (cv.want), every other part still builds its masks but paints nothing."""
    w = getattr(pn.cv, "want", None); pn.cv.on = (w is None or name in w)


# ---------------- head ----------------
HEAD_WOB = [(4, 0.028, 3.1416), (3, 0.02, 1.5708), (5, 0.006, 0.9)]   # w10: not a perfect circle (variant E, 2026-11-27)


def head(pn, ry=1.04):
    """w10 (user: "heads have angles", not a perfect circle): a hand-drawn oval - soft corners (4th harmonic), a little
    fuller at the jaw than the crown, a touch lopsided. RICK_BRUSH=0 -> the old perfect ellipse"""
    wob = [tuple(float(v) for v in w_.split(":")) for w_ in os.environ["RICK_HEADWOB"].split(",")] if os.environ.get("RICK_HEADWOB") else HEAD_WOB
    sil = ellipse(pn.ox, pn.oy, pn.R, pn.R * ry, n=160, wob=wob if vec.BRUSH else None)
    m = pn.cv.shape(sil, pn.radial("#fdf7f1", "#efe1d8", (-0.3, -0.35), 1.5), INK, pn.w(0.065))
    # his one soft shade: a crescent on the shadow side, low and right
    pn.eblob(0.42, 0.22, 0.75, 0.95, "#e4d3cb", clip=m, opacity=0.55, blur=0.25)
    pn.eblob(-0.05, 0.05, 0.8, 0.85, "#fdf7f1", clip=m, opacity=0.6, blur=0.3)
    pn.cv.stroke(sil + [sil[0]], INK, pn.w(0.065))
    return m


def stubble(pn, m, x, y, s, side):
    """his ragged temple hair on a shaved head: a dark torn patch with a grey fringe"""
    pts = [(x, y - 0.22 * s), (x + side * 0.1 * s, y - 0.12 * s), (x + side * 0.04 * s, y - 0.02 * s), (x + side * 0.14 * s, y + 0.06 * s),
           (x + side * 0.05 * s, y + 0.14 * s), (x + side * 0.1 * s, y + 0.24 * s), (x - side * 0.12 * s, y + 0.3 * s), (x - side * 0.15 * s, y - 0.2 * s)]
    pn.blob(pts, "#2a2228", clip=m, n=8)
    pn.line([(x + side * 0.02 * s, y - 0.15 * s), (x + side * 0.07 * s, y + 0.0), (x + side * 0.06 * s, y + 0.18 * s)], 0.018, "#6a6270", clip=m)


def topknot(pn):
    pn.shape([(-0.12, -0.9), (-0.14, -1.03), (-0.1, -1.13), (0.0, -1.145), (0.11, -1.13), (0.14, -1.02), (0.12, -0.9)], "#1e1a20", lw=0.04, n=28)
    pn.line([(-0.1, -1.04), (0.0, -1.055), (0.1, -1.04)], 0.035, "#7a7480")


# ---------------- face ----------------
def eye(pn, x, y, w, h, tilt, clip=None, lid_ext=0.35, cut=0.35):
    """his eye: a black oval, taller than wide, its top cut off by a thick slanted lid line that runs past it outward
    (tilt in radians, + = outer end up; cut = fraction of the oval above the lid)"""
    c, s_ = math.cos(tilt), math.sin(tilt)
    def T(u, v): return (x + u * c - v * s_, y + u * s_ + v * c)
    lv = -h + 2 * h * cut
    pts = [(w * math.cos(a), h * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)]
    keep = [(u, v) for (u, v) in pts if v >= lv]
    keep.sort(key=lambda q: math.atan2(q[1] - lv, q[0]))
    ends = [(math.sqrt(max(0, 1 - (lv / h) ** 2)) * w, lv), (-math.sqrt(max(0, 1 - (lv / h) ** 2)) * w, lv)]
    poly = [ends[0]] + [q for q in keep] + [ends[1]]
    pn.blob([T(u, v) for (u, v) in poly], INK, clip=clip, n=0)
    lw_ = math.sqrt(max(0, 1 - (lv / h) ** 2)) * w
    pn.line([T(-lw_ - w * lid_ext * 0.25, lv + 0.01), T(0, lv - 0.012), T(lw_ + w * lid_ext, lv - 0.005)], 0.05, clip=clip)   # a curved lid



def eye_t(pn, x, y, w, h, tilt, cut, lid_ext, eo, arc, clip=None):
    """w10 tween eye: his lidded oval whose upper lid slides down as eo -> 0; when shut only the lid line is left,
    bowed up (arc > 0, the laughing squeeze) or down (arc < 0, a blink). Every in-between is drawable, so faces can
    be animated frame by frame instead of switching cards."""
    c, s_ = math.cos(tilt), math.sin(tilt)
    def T(u, v): return (x + u * c - v * s_, y + u * s_ + v * c)
    lv0 = -h + 2 * h * cut; lv = lv0 + (0.8 * h - lv0) * (1 - eo)          # the lid line drops toward the bottom of the eye
    sq = max(0.0, 1 - lv / h) if lv < h else 0.0
    if eo > 0.04 and lv < 0.97 * h:
        pts = [(w * math.cos(a), h * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)]
        keep = [(u, v) for (u, v) in pts if v >= lv]; keep.sort(key=lambda q: math.atan2(q[1] - lv, q[0]))
        hw = math.sqrt(max(0, 1 - (lv / h) ** 2)) * w
        poly = [(hw, lv)] + keep + [(-hw, lv)]
        if len(poly) > 3: pn.blob([T(u, v) for (u, v) in poly], INK, clip=clip, n=0)
    shut = 1 - eo
    lw_ = max(math.sqrt(max(0, 1 - (lv / h) ** 2)) * w, w * 1.05 * shut)   # a shut lid spans the full eye width
    bow = -0.09 * arc * shut                                                   # + arc: the middle rises (laughing arc)
    ext = lid_ext * eo
    th = 0.05 + 0.015 * shut
    if eo > 0.97 and lid_ext == 0.0 and cut < 0.05: return   # wide-open: no lid line
    pn.line([T(-lw_ - w * ext * 0.25, lv + 0.01), T(0, lv - 0.012 + bow), T(lw_ + w * ext, lv - 0.005)], th, clip=clip)

def brow(pn, x0, y0, x1, y1, bend=0.032, th=0.085, clip=None):
    """w10 (his finding): a heavy wedge, thick at the inner end (toward the nose) tapering to a sharp point outside;
    the angle carries the expression. RICK_BRUSH=0 keeps the old even line."""
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2 - bend
    if not vec.BRUSH:
        pn.line([(x0, y0), (mx, my), (x1, y1)], th, clip=clip); return
    if abs(x0) < abs(x1): (x0, y0), (x1, y1) = (x1, y1), (x0, y0)   # walk outer -> inner
    c = np.array(smooth([(x0, y0), (mx, my), (x1, y1)], closed=False, n=16)); n = len(c)
    T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9; N = np.stack([-T[:, 1], T[:, 0]], 1)
    u = np.linspace(0, 1, n); hw = th * (0.06 + 0.72 * u ** 0.85)   # outer point -> inner heavy end
    hw[-3:] *= np.array([0.97, 0.9, 0.75])                          # the heavy end is rounded off, not square
    up = np.where(N[:, 1:2] < 0, N, -N)                             # most of the weight sits below the centre line
    top = c + up * hw[:, None] * 0.8; bot = c - up * hw[:, None] * 1.2
    pn.blob([tuple(q) for q in np.vstack([top, bot[::-1]])], INK, clip=clip, n=0)


def mouth_laugh(pn, x, y, w, h, tilt=-0.08, clip=None, gaps=(-0.05, 0.22)):
    """his big laugh: a D - top edge nearly straight (slightly tilted), round bottom; tooth band with gaps; tongue"""
    c, s_ = math.cos(tilt), math.sin(tilt)
    def T(u, v): return (x + u * c - v * s_, y + u * s_ + v * c)
    top = [T(u, -0.02 * (1 - (u / w) ** 2)) for u in np.linspace(-w, w, 12)]
    bot = [T(w * math.cos(a), h * math.sin(a) ** 0.9) for a in np.linspace(0, math.pi, 30)]
    pts = top + bot[1:-1]
    m = pn.cv.shape(pn.P(pts), "#6a1c24", INK, pn.w(0.05), clip=clip)
    band = [T(u, -0.04) for u in np.linspace(-w, w, 10)] + [T(u, 0.085 - 0.03 * (u / w) ** 2) for u in np.linspace(w, -w, 10)]
    pn.cv.blob(pn.P(band), "#ffffff", clip=m)
    for j, g in enumerate((-0.55, -0.25, 0.05, 0.35, 0.62)):   # his teeth: thin dividers, one tooth missing
        gx = g * w
        if j == 2: pn.cv.blob(pn.P([T(gx - 0.035, -0.04), T(gx + 0.045, -0.04), T(gx + 0.04, 0.08), T(gx - 0.03, 0.08)]), "#6a1c24", clip=m)
        else: pn.cv.stroke(pn.P([T(gx, -0.04), T(gx, 0.075)]), INK, pn.w(0.014), clip=m, opacity=0.7)
    pn.cv.stroke(pn.P([T(u, 0.085 - 0.03 * (u / w) ** 2) for u in np.linspace(-w, w, 10)]), INK, pn.w(0.018), clip=m, opacity=0.6)
    tx, ty = T(0.08 * w, h * 0.78)
    pn.eblob(tx, ty, w * 0.5, h * 0.32, "#ec7a82", clip=m)
    pn.cv.stroke(pn.P(pts) + [pn.P(pts)[0]], INK, pn.w(0.05))


# ---------------- clothes / body ----------------
def underrobe(pn, x0, x1, y0, y1, col="#1e1a22", back=(-0.09, 0.02, 1.03)):
    """the narrow dark body: straight sides, rounded shoulders and bottom"""
    w = x1 - x0; h = y1 - y0; cx = (x0 + x1) / 2
    pts = [(cx, y0 - 0.02), (x1 - w * 0.08, y0 + h * 0.04), (x1 + w * 0.04, y0 + h * 0.3), (x1 + w * 0.07, y0 + h * 0.62), (x1 - w * 0.1, y1 - h * 0.02),
           (cx, y1 + h * 0.01), (x0 + w * 0.1, y1 - h * 0.02), (x0 - w * 0.07, y0 + h * 0.62), (x0 - w * 0.04, y0 + h * 0.3), (x0 + w * 0.08, y0 + h * 0.04)]
    if back:   # his look: the black shape behind the body sits a bit off centre, so the outline goes thick on one side
        dx, dy, sc = back; cy = (y0 + y1) / 2
        pn.blob([(cx + (x - cx) * sc + dx, cy + (y - cy) * sc + dy) for x, y in pts], INK, n=40)
    m = pn.shape(pts, pn.grad(mix(col, "#ffffff", 0.05), mix(col, "#000000", 0.1), (cx, y0), (cx, y1)), lw=0.055, n=40)
    pn.body_outline = smooth(pn.P(pts), closed=True, n=40)
    return m


# w10 rule (user): no straight lines on the characters. Every edge below is a curve: horizontal edges bow round the
# body (deeper toward the bottom, like rings on a barrel seen from a little above), sides bulge, ends wobble a touch.
def bow(x0, x1, y, a, n=28, wob=0.004, seed=0):
    """a horizontal edge bowed round the body: y + a * (1 - u^2), u in -1..1 across, with a faint hand wobble"""
    cx, hw = (x0 + x1) / 2, (x1 - x0) / 2
    return [(x, y + a * (1 - ((x - cx) / hw) ** 2) + wob * math.sin(7.0 * (x - x0) + seed)) for x in np.linspace(x0, x1, n)]


def bow_a(y, y0=1.0, y1=2.8):
    """how far a ring bows at height y: a little at the chest, more toward the round bottom"""
    t = min(1.0, max(0.0, (y - y0) / (y1 - y0)))
    return 0.025 + 0.05 * t * t


def yoke(pn, mb, x0, x1, y0, y1, col="#3a6e62"):
    """the green under-collar above the apron; his V collar is two curved white strokes"""
    pn.blob(bow(x0 - 0.15, x1 + 0.15, y0 - 0.15, 0.0) + bow(x1 + 0.15, x0 - 0.15, y1, bow_a(y1)), pn.grad(mix(col, "#ffffff", 0.12), mix(col, "#000000", 0.18), (0, y0), (0, y1)), clip=mb, n=0)
    cx = (x0 + x1) / 2 + 0.02
    for sd in (-1, 1):
        pts = [(cx + sd * 0.12, y0 - 0.01), (cx + sd * 0.055, y0 + 0.07), (cx, y0 + 0.135)]
        pn.line(pts, 0.055, INK, clip=mb); pn.line(pts, 0.028, "#f6efe0", clip=mb)


def band(pn, mb, X0, X1, ya, yb, fill, opacity=1.0):
    """a curved band between two bowed edges"""
    top = bow(X0, X1, ya, bow_a(ya)); bot = bow(X0, X1, yb, bow_a(yb), seed=1.3)
    pn.blob(top + bot[::-1], fill, clip=mb, n=0, opacity=opacity)


def lame(pn, mb, x0, x1, ya, yb, base):
    """one lacquered plate row: lit edge on top, base colour, shadow at the bottom, all bowed round the body"""
    band(pn, mb, x0, x1, ya, yb, pn.grad(mix(base, "#ffd9a0", 0.22), mix(base, "#000000", 0.2), (0, ya), (0, yb + 0.06)))
    band(pn, mb, x0, x1, ya, ya + 0.025, mix(base, "#ffe0a0", 0.5), opacity=0.8)
    band(pn, mb, x0, x1, yb - 0.02, yb, mix(base, "#000000", 0.45), opacity=0.8)


def studs(pn, mb, x0, x1, y, n=8, r=0.05):
    """his studs: black disks with a small pale centre, set along the bowed ring and narrowing toward the sides"""
    cx = (x0 + x1) / 2; hw = (x1 - x0) / 2; a = bow_a(y)
    for j in range(n + 2):
        t = -1.08 + 2.16 * j / (n + 1)
        f = math.sqrt(max(0.15, 1 - (t * 0.92) ** 2))
        sx = cx + math.sin(t * 1.2) / math.sin(1.2) * hw
        sy = y + a * (1 - ((sx - cx) / hw) ** 2)
        pn.eblob(sx, sy, r * f, r, INK, clip=mb)
        pn.eblob(sx + 0.004, sy + 0.004, r * 0.44 * f, r * 0.44, "#f6d77a", clip=mb)


def apron_do(pn, mb, x0, x1, y0, y1, base="#e04c26", band_c="#3a3034", skirt_dark="#2a2632", skirt_tri="#d8442a"):
    """his ashigaru do (ref S09 close up): a barrel-shaped apron filling the body front, its bottom following the body.
    Bowed plates with soft shading, three stud rings, one dark ring, yellow edge rings top and bottom, a sawtooth skirt."""
    from PIL import ImageChops
    X0, X1 = x0 + 0.015, x1 + 0.08
    # user w10: the armour is just its own loose barrel shape with its own outline; the dark body sits behind it a bit
    # off centre, so the body shows on one side. No hard cut lines - messy and drawn, like his.
    bcx, bhw, bcy, bhh = (X0 + X1) / 2, (X1 - X0) / 2 + 0.02, (y0 + y1) / 2 + 0.03, (y1 - y0) / 2 + 0.04
    bp = []
    for k in range(72):   # a rounded barrel: squarish-soft top, the bottom tucking in like his body bean, a hand wobble
        a = 2 * math.pi * k / 72; c, sn = math.cos(a), math.sin(a)
        v = abs(sn) ** (0.45 if sn < 0 else 0.55) * (1 if sn >= 0 else -1)
        hw = bhw * (1 - 0.05 * max(0.0, v) ** 3) * (1 + 0.03 * math.cos(v * math.pi / 2))
        u = abs(c) ** (0.42 if sn < 0 else 0.5) * (1 if c >= 0 else -1)
        bp.append((bcx + hw * u + 0.006 * math.sin(5 * a), bcy + bhh * v + 0.005 * math.sin(7 * a + 1)))
    barrel = smooth(pn.P(bp), closed=True, n=3)
    am = mb   # user w10: shirt and chestplate are ONE thing - the armour is the body, inside the one body outline
    XL = X0 - 0.08
    band(pn, am, XL, X1, y0 - 0.02, y1 + 0.3, base)
    rows = [(y0 + 0.035, 1.42), (1.42, 1.66), (1.66, 1.9), (1.9, 2.08), (2.2, 2.36), (2.36, 2.62)]
    for ya, yb in rows: lame(pn, am, XL, X1, ya, yb, base)
    band(pn, am, XL, X1, 2.08, 2.2, pn.grad(mix(band_c, "#ffffff", 0.12), mix(band_c, "#000000", 0.3), (0, 2.08), (0, 2.28)))
    for yy in (y0, 2.62): band(pn, am, XL, X1, yy, yy + 0.035, "#f2b640")
    band(pn, am, XL, X1, 2.655, 3.1, skirt_dark)
    cx, hw = (XL + X1) / 2, (X1 - XL) / 2
    def by(x, yy): return yy + bow_a(yy) * (1 - ((x - cx) / hw) ** 2)
    tx = XL + 0.02
    while tx < X1:   # his skirt: small red teeth hanging off the bowed hem, dark between, a pale thread in each gap
        tip = (tx + 0.035, by(tx + 0.035, 2.655) + 0.12)
        pn.blob([(tx, by(tx, 2.655)), (tx + 0.035, by(tx + 0.035, 2.655) - 0.003), (tx + 0.07, by(tx + 0.07, 2.655)),
                 (tip[0] + 0.006, tip[1] - 0.03), tip, (tip[0] - 0.006, tip[1] - 0.03)], skirt_tri, clip=am, n=0)
        pn.line([(tx + 0.095, by(tx + 0.095, 2.655) + 0.01), (tx + 0.1, by(tx + 0.1, 2.655) + 0.06), (tx + 0.096, by(tx + 0.096, 2.655) + 0.1)], 0.012, "#8a8490", clip=am, opacity=0.8)
        tx += 0.12
    for y in (1.42, 1.9, 2.36): studs(pn, am, XL + 0.08, X1 - 0.02, y, n=8, r=0.05)
    for (sx, sy, l) in ((-0.2, 1.55, 0.08), (0.35, 1.78, 0.06), (0.05, 2.47, 0.07), (0.5, 1.3, 0.05)):   # wear scratches
        pn.line([(sx, sy), (sx + l / 2, sy + 0.012), (sx + l, sy + 0.006)], 0.012, mix(base, "#000000", 0.5), clip=am, opacity=0.7)
    pn.eblob(X0 - 0.06, (y0 + y1) / 2, 0.2, 1.3, "#000000", clip=am, opacity=0.32, blur=0.14)   # the side turning away, soft
    pn.eblob(X1 + 0.02, (y0 + y1) / 2, 0.2, 1.2, "#000000", clip=am, opacity=0.3, blur=0.12)
    pn.cv.stroke(pn.body_outline + [pn.body_outline[0]], INK, pn.w(0.055))   # the one outline


def cords(pn, xs, y0, y1, clip=None):
    """his shoulder cords: black braids hanging in a slight curve, gold diagonal stripes, a gold button at the end"""
    for x in xs:
        m = pn.shape([(x - 0.04, y0), (x - 0.048, (y0 + y1) / 2), (x - 0.04, y1), (x + 0.04, y1), (x + 0.032, (y0 + y1) / 2), (x + 0.04, y0)], "#1e1a20", lw=0.015, n=24, clip=clip)
        yy = y0 + 0.01
        while yy < y1:
            pn.line([(x - 0.05, yy + 0.03), (x, yy + 0.016), (x + 0.05, yy - 0.01)], 0.016, GOLD, clip=m); yy += 0.045
        pn.ell(x, y1 + 0.025, 0.045, 0.045, pn.radial(GOLD_L, GOLD_D, (x - 0.015, y1 + 0.01), 0.05), lw=0.018)


# ---------------- limbs ----------------
def noodle(pn, pts, lw=0.065):
    pn.line(pts, lw, INK, n=18)


def hand(pn, x, y, r=0.085):
    pn.eblob(x, y, r, r, INK)


def foot(pn, x, y, d=1):
    pn.eblob(x + d * 0.08, y, 0.16, 0.065, INK)


# ---------------- the S09 soldier ----------------
def soldier_s09(cv, ox, oy, R):
    """laid out from ref_S09 at full size (head R = 170 px there)"""
    pn = Pen(cv, ox, oy, R)
    part(pn, "limbs")
    noodle(pn, [(-0.2, 2.7), (-0.31, 3.62), (-0.28, 4.6)], 0.09); foot(pn, -0.3, 4.62, -1)
    noodle(pn, [(0.34, 2.7), (0.52, 3.6), (0.47, 4.6)], 0.09); foot(pn, 0.49, 4.62, 1)
    noodle(pn, [(-0.2, 1.3), (-1.12, 1.4), (-1.3, 0.62)], 0.095); hand(pn, -1.32, 0.57, 0.12)
    noodle(pn, [(0.35, 1.28), (1.2, 1.85), (1.06, 2.45)], 0.095); hand(pn, 1.07, 2.5, 0.12)
    part(pn, "body")
    mb = underrobe(pn, -0.44, 0.6, 0.98, 2.8)   # the body behind, a bit off centre to his left
    yoke(pn, mb, -0.34, 0.66, 0.98, 1.17)
    apron_do(pn, mb, -0.5, 0.6, 1.17, 2.8)
    cords(pn, (-0.14, 0.44), 0.98, 1.2, clip=mb)
    part(pn, "head")
    m = head(pn)
    stubble(pn, m, -0.92, -0.08, 1.15, 1); stubble(pn, m, 0.8, -0.4, 1.0, -1)
    part(pn, "hat")
    topknot(pn)
    part(pn, "face")
    F = FACE; bd = F.get("brow_dy", 0.0)   # w10 anim: face variants (mouth open amount, blink, brow lift)
    bt = F.get("brow_tilt", 0.0); bb = F.get("brow_bend", 0.032)   # w10 v5 (user: "same face"): inner ends up = joy/surprise; more bend = arched
    brow(pn, -0.53, -0.42 - bd, -0.2, -0.47 - bd - bt, th=0.095, clip=m, bend=bb)
    brow(pn, 0.05, -0.36 - bd - bt, 0.38, -0.38 - bd, th=0.095, clip=m, bend=bb)
    ek = F.get("eyes", "smug")
    if "eo" in F:   # w10 tween (user 2026-11-27: "his eyes should be animated into the next image not just switch"): continuous eyes
        # eo 1 open .. 0 shut (the upper lid slides down), ew 0 smug-lidded .. 1 wide-round, arc +1 shut lid bows up (laugh) .. -1 down (blink)
        eo, ew, arc = max(0.0, min(1.0, F["eo"])), max(0.0, min(1.0, F.get("ew", 0.0))), F.get("arc", 0.0)
        def L(a, b): return a + (b - a) * ew
        for (sx, sy, sw, sh, st), (wx, wy, ww, wh) in (((-0.25, 0.0, 0.11, 0.15, -0.12), (-0.25, -0.02, 0.12, 0.17)), ((0.23, -0.02, 0.1, 0.15, -0.06), (0.23, -0.04, 0.115, 0.17))):
            eye_t(pn, L(sx, wx), L(sy, wy), L(sw, ww), L(sh, wh), L(st, 0.0), L(0.35, 0.02), L(0.35, 0.0), eo, arc, clip=m)
    elif ek == "crinkle":   # laughing hard: eyes squeezed shut into upturned arcs
        pn.line([(-0.38, 0.02), (-0.25, -0.07), (-0.12, 0.02)], 0.065, clip=m)
        pn.line([(0.11, 0.0), (0.23, -0.09), (0.35, 0.0)], 0.065, clip=m)
    elif ek == "wide":   # surprise / delight: full round eyes, no lid cut
        eye(pn, -0.25, -0.02, 0.12, 0.17, 0.0, clip=m, lid_ext=0.0, cut=0.02)
        eye(pn, 0.23, -0.04, 0.115, 0.17, 0.0, clip=m, lid_ext=0.0, cut=0.02)
    elif F.get("blink", 0.0) > 0.5:   # shut: a thick lid curve, bowed down (laughing squint)
        pn.line([(-0.37, -0.03), (-0.25, 0.03), (-0.13, -0.02)], 0.06, clip=m)
        pn.line([(0.12, -0.04), (0.23, 0.02), (0.34, -0.04)], 0.06, clip=m)
    else:
        eye(pn, -0.25, 0.0, 0.11, 0.15, -0.12, clip=m)
        eye(pn, 0.23, -0.02, 0.1, 0.15, -0.06, clip=m)
    mh = F.get("mh", 1.0)
    mouth_laugh(pn, 0.05, 0.28 - 0.02 * (1 - mh), 0.36 * (0.92 + 0.08 * mh), 0.36 * mh, tilt=-0.1, clip=m)
    return pn


FACE = {}


if __name__ == "__main__":
    vec.SS = 3
    R = 170; W, H = int(R * 3.2), int(R * 5.2)
    cv = Canvas(W, H); soldier_s09(cv, W * 0.55, R * 1.2, R)
    from PIL import Image
    im = cv.out(); bg = Image.new("RGBA", im.size, (196, 186, 170, 255)); bg.alpha_composite(im); bg.convert("RGB").save(sys.argv[1]); print("wrote", sys.argv[1])
