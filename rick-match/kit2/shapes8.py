"""w8b shapes (user 2026-11-20: "the people still look like shit, they are too round and perfect, not like the reference").
Measured from his frames (forensics/chars_study/head_*.png, hm_*.png): his heads are NOT eggs. They are soft squarish
shapes: a broad, flattish cranium with square-ish shoulders, sides that slope in towards a broad rounded jaw, the jaw
flatter on one side than the other, the whole thing a few degrees off straight. His torsos are tall soft pills / beans:
straight-ish sides, sloped shoulders, a fuller bottom, often bent and leaning. His outline is thick and brushy: heavier
on the shadow side, lighter on the lit side, never mechanically even.

Form = a Ball whose silhouette is any star-shaped outline. P() and local() follow that outline, so faces, hair, clothes
and patterns wrap the real shape instead of an ellipse."""
import math
import numpy as np
from PIL import Image, ImageDraw
import vec
from chars8 import Ball

NT = 720


def superq(al=1.0, ar=1.0, bt=1.0, bb=1.0, ntl=2.6, ntr=2.6, nbl=2.4, nbr=2.4, taper=0.12, shoulder=0.0, tilt=0.0,
           chin=0.0, bend=0.0, wob=(), n=240):
    """a per-quadrant superellipse in unit coords (x right, y down). taper narrows the bottom (negative widens it, for jowls);
    shoulder narrows the top (sloped shoulders on a torso); chin pushes the bottom sideways; bend bows the whole shape
    sideways (a bean); tilt rotates it (degrees); wob = [(harmonic, amp, phase)] for the faint hand-drawn wonk."""
    pts = []
    for k in range(n):
        t = 2 * math.pi * k / n; c, s = math.cos(t), math.sin(t)
        a = ar if c >= 0 else al; b = bb if s >= 0 else bt
        ne = (nbr if c >= 0 else nbl) if s >= 0 else (ntr if c >= 0 else ntl)
        x = a * math.copysign(abs(c) ** (2 / ne), c); y = b * math.copysign(abs(s) ** (2 / ne), s)
        if y > 0: x *= 1 - taper * y ** 1.6; x += chin * y ** 2
        else: x *= 1 - shoulder * (-y) ** 2.2
        x += bend * (1 - min(1.0, y * y))
        r = 1.0
        for (h, amp, ph) in wob: r += amp * math.cos(h * t + ph)
        x, y = x * r, y * r
        tr = math.radians(tilt); x, y = x * math.cos(tr) - y * math.sin(tr), x * math.sin(tr) + y * math.cos(tr)
        pts.append((x, y))
    P = np.array(pts)
    # normalise so the half-extents are 1 (the Ball's R / Ry keep their meaning for hats and features)
    P[:, 0] /= (P[:, 0].max() - P[:, 0].min()) / 2; P[:, 1] /= (P[:, 1].max() - P[:, 1].min()) / 2
    P[:, 0] -= (P[:, 0].max() + P[:, 0].min()) / 2; P[:, 1] -= (P[:, 1].max() + P[:, 1].min()) / 2
    return P


class Form(Ball):
    """a Ball with an arbitrary star-shaped silhouette (unit coords from superq)"""
    def __init__(self, cx, cy, R, Ry, shape, yaw=0.0):
        super().__init__(cx, cy, R, Ry, yaw=yaw)
        self.shape = np.asarray(shape, float)
        th = np.arctan2(self.shape[:, 1], self.shape[:, 0]); rr = np.hypot(self.shape[:, 0], self.shape[:, 1])
        o = np.argsort(th); th, rr = th[o], rr[o]
        th = np.concatenate([th[-1:] - 2 * math.pi, th, th[:1] + 2 * math.pi]); rr = np.concatenate([rr[-1:], rr, rr[:1]])
        g = np.linspace(-math.pi, math.pi, NT + 1); self._rb = np.interp(g, th, rr)

    def rb(self, theta):
        i = (np.asarray(theta) + math.pi) / (2 * math.pi) * NT
        return np.interp(i, np.arange(NT + 1), self._rb)

    def P(self, u, v):
        lon = math.asin(max(-1, min(1, u))) + self.yaw
        cl = math.sqrt(max(0.0, 1 - v * v))
        ex, ey = cl * math.sin(lon), v
        s = float(self.rb(math.atan2(ey, ex))) if (ex or ey) else 1.0
        return self.cx + self.R * ex * s, self.cy + self.Ry * ey * s, math.cos(lon) * cl

    def local(self, cv):
        nx = (cv.X - self.cx) / self.R; ny = (cv.Y - self.cy) / self.Ry
        s = self.rb(np.arctan2(ny, nx)).astype(np.float32)
        nx, ny = nx / s, ny / s
        r2 = nx * nx + ny * ny; inside = r2 < 1.0; nz = np.sqrt(np.clip(1 - r2, 0, 1))
        c, si = math.cos(-self.yaw), math.sin(-self.yaw)
        lx = nx * c + nz * si; lz = -nx * si + nz * c
        return lx, ny, lz, inside

    def sil(self):
        return [(self.cx + self.R * x, self.cy + self.Ry * y) for x, y in self.shape]


def ink(cv, pts, base, light=(-0.25, -0.97), var=0.5, seed=0, clip=None, color=vec.INK):
    """his brushy outline: a band centred on the edge whose width swells on the shadow side (away from `light`)
    and breathes a little along its length"""
    P = np.array(pts, float); n = len(P)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]); sg = 1 if area > 0 else -1
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0); N = np.stack([T[:, 1], -T[:, 0]], 1) * -sg
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    L = np.array(light, float); L /= np.linalg.norm(L)
    rng = np.random.default_rng(seed); ph = rng.uniform(0, 6.28, 3)
    k = np.arange(n) / n * 2 * math.pi
    breathe = 1 + 0.07 * np.sin(3 * k + ph[0]) + 0.05 * np.sin(7 * k + ph[1]) + 0.03 * np.sin(13 * k + ph[2])
    w = base * (1 + var * -(N @ L)) * breathe
    O = P + N * (w[:, None] / 2); I = P - N * (w[:, None] / 2)
    m = Image.new("L", cv.im.size, 0); d = ImageDraw.Draw(m); S = vec.SS
    for i in range(n):
        j = (i + 1) % n
        d.polygon([tuple(O[i] * S), tuple(O[j] * S), tuple(I[j] * S), tuple(I[i] * S)], fill=255)
    for i in range(0, n, 2):   # round the joints
        r = w[i] / 2 * S; x, y = P[i] * S; d.ellipse((x - r, y - r, x + r, y + r), fill=255)
    cv.paint(m, color, clip)


# ---------------- our cast's shapes (our own people, his way of drawing them) ----------------
HEADS = {
    # the hero: a squarish bean, broad cranium, jaw fuller on his left, a couple of degrees off
    "hachi":  dict(al=1.0, ar=0.96, bt=0.98, bb=1.0, ntl=2.9, ntr=2.6, nbl=2.6, nbr=2.15, taper=0.13, tilt=-2.5, chin=0.03,
                   wob=[(2, 0.012, 0.6), (3, 0.01, 2.1)]),
    "yumi":   dict(al=0.98, ar=1.0, bt=1.0, bb=0.97, ntl=2.5, ntr=2.7, nbl=2.25, nbr=2.4, taper=0.17, tilt=2.0, chin=-0.02,
                   wob=[(3, 0.01, 0.4)]),
    # the general: broad and jowly, the jaw as wide as the cranium
    "takeda": dict(al=1.0, ar=1.0, bt=0.94, bb=1.04, ntl=2.3, ntr=2.45, nbl=2.45, nbr=2.3, taper=0.03, tilt=1.5, chin=0.02,
                   wob=[(2, 0.015, 1.0), (5, 0.006, 0.3)]),
    # the smith: a taller, leaning bean
    "taro":   dict(al=0.95, ar=1.0, bt=1.02, bb=1.0, ntl=2.4, ntr=2.8, nbl=2.3, nbr=2.5, taper=0.1, tilt=4.0, chin=0.04,
                   wob=[(2, 0.014, 2.2), (3, 0.01, 0.9)]),
    # the lord: his captain's shield head, flat wide cranium sloping to a rounded chin
    "kenji":  dict(al=1.0, ar=0.97, bt=0.96, bb=1.02, ntl=2.6, ntr=2.45, nbl=2.35, nbr=2.6, taper=0.09, tilt=1.5, chin=0.02,
                   wob=[(3, 0.008, 1.7)]),
    # the cook: wide, low and jowly
    "goro":   dict(al=1.03, ar=1.0, bt=0.93, bb=1.03, ntl=2.3, ntr=2.45, nbl=2.6, nbr=2.5, taper=-0.03, tilt=-2.5, chin=0.02,
                   wob=[(2, 0.016, 0.2), (3, 0.01, 1.4)]),
    # the monk: a smooth shaved dome, slightly flat-sided
    "bonsho": dict(al=1.0, ar=0.97, bt=1.03, bb=0.98, ntl=2.25, ntr=2.35, nbl=2.5, nbr=2.3, taper=0.12, tilt=2.0, chin=0.0,
                   wob=[(2, 0.01, 0.8)]),
}
BODIES = {
    # his torsos: tall soft pills/beans, sloped shoulders, fuller bottoms, a lean and a bend
    "hachi":  dict(al=1.0, ar=0.97, ntl=2.4, ntr=2.6, nbl=3.0, nbr=2.8, taper=-0.04, shoulder=0.16, bend=0.05, tilt=-3.0),
    "yumi":   dict(al=1.0, ar=1.0, ntl=2.3, ntr=2.4, nbl=2.7, nbr=2.9, taper=-0.08, shoulder=0.2, bend=-0.03, tilt=2.0),
    "takeda": dict(al=1.0, ar=1.0, ntl=2.9, ntr=3.0, nbl=3.2, nbr=3.0, taper=0.02, shoulder=0.08, bend=0.0, tilt=1.0),
    "taro":   dict(al=0.98, ar=1.0, ntl=2.5, ntr=2.6, nbl=2.9, nbr=3.0, taper=-0.02, shoulder=0.14, bend=0.06, tilt=3.0),
    "kenji":  dict(al=1.0, ar=1.0, ntl=2.7, ntr=2.8, nbl=3.2, nbr=3.1, taper=-0.03, shoulder=0.12, bend=0.0, tilt=0.0),
    "goro":   dict(al=1.02, ar=1.0, ntl=2.4, ntr=2.4, nbl=2.6, nbr=2.7, taper=-0.14, shoulder=0.22, bend=-0.04, tilt=-2.0),
    "bonsho": dict(al=1.0, ar=1.0, ntl=2.5, ntr=2.5, nbl=2.9, nbr=2.9, taper=-0.06, shoulder=0.16, bend=0.02, tilt=1.0),
}
_cache = {}


def head_shape(name):
    k = ("h", name)
    if k not in _cache: _cache[k] = superq(**HEADS[name])
    return _cache[k]


def body_shape(name):
    k = ("b", name)
    if k not in _cache:
        d = dict(BODIES[name]); d["shoulder"] = d.get("shoulder", 0) * 0.35   # his torsos keep broad shoulders behind the chin
        # w10: his torsos are straight-sided pills (S05, S09, S14), not eggs: squarer corners, no pot belly
        d["taper"] = d.get("taper", 0) * 0.3; d["bend"] = d.get("bend", 0) * 0.6
        for k_ in ("ntl", "ntr"): d[k_] = 2.45   # his pills: squarish shoulders,
        for k_ in ("nbl", "nbr"): d[k_] = 2.1                          # a soft round bottom
        _cache[k] = superq(wob=[(2, 0.008, 0.5), (3, 0.006, 1.9)], **d)
    return _cache[k]
