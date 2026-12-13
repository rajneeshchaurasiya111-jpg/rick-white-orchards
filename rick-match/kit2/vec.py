"""w8 vector painter (user, 2026-11-20: "find a different way to paint, matching their style").
His people are clean vector illustrations: smooth curves, one thick soft dark-ink outline round every piece, flat colour
with a gentle form gradient, small highlight strokes, fabric patterns clipped inside the piece. This module draws that:
shapes are smooth closed curves (centripetal Catmull-Rom through a few control points), rasterised 4x supersampled and
downscaled, so every edge is anti-aliased like vector art.

Coordinates are in output pixels (floats). Colours are '#rrggbb' or (r,g,b[,a])."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SS = 4
INK = "#1b1622"
import os as _os
# w10 (user 2026-11-27, his line finding: 34 of 38 heads): brush outlines, thick at the bottom-right, thin at the top-left,
# whatever the light. RICK_BRUSH=0 gives the old constant-width ink.
BRUSH = _os.environ.get("RICK_BRUSH", "1") == "1"
BR_DIR = (0.6, 0.8)          # the heavy side (x right, y down): bottom-right, a bit more bottom than right
BR_MIN, BR_MAX = 0.55, 1.9   # width multipliers on the thin / thick side (his circle: about 3x)


def rgba(c, a=255):
    if isinstance(c, (tuple, list)): return tuple(int(v) for v in c) + ((a,) if len(c) == 3 else ())
    c = c.lstrip("#"); return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) + (a,)


def mix(a, b, t):
    a, b = rgba(a), rgba(b); return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(4))


# ---------------- curves ----------------
def smooth(pts, closed=True, n=20, alpha=0.5):
    """centripetal Catmull-Rom through pts -> dense polyline. A point given as ('c', x, y) is a sharp corner."""
    P = [(p[1], p[2], True) if len(p) == 3 and p[0] == "c" else (p[0], p[1], False) for p in pts]
    m = len(P); out = []
    rng = range(m) if closed else range(m - 1)
    for i in rng:
        p1, p2 = P[i], P[(i + 1) % m]
        if p1[2] and p2[2] or (not closed and False):
            pass
        p0 = P[(i - 1) % m] if (closed or i > 0) else p1
        p3 = P[(i + 2) % m] if (closed or i + 2 < m) else p2
        if p1[2]: p0 = p1   # corner: no tangent continuity through it
        if p2[2]: p3 = p2
        a0, a1, a2, a3 = (np.array(p[:2], float) for p in (p0, p1, p2, p3))
        def tj(ti, pi, pj): return ti + max(np.linalg.norm(pj - pi), 1e-6) ** alpha
        t0 = 0.0; t1 = tj(t0, a0, a1); t2 = tj(t1, a1, a2); t3 = tj(t2, a2, a3)
        for k in range(n):
            t = t1 + (t2 - t1) * k / n
            A1 = (t1 - t) / (t1 - t0) * a0 + (t - t0) / (t1 - t0) * a1 if t1 > t0 else a1
            A2 = (t2 - t) / (t2 - t1) * a1 + (t - t1) / (t2 - t1) * a2
            A3 = (t3 - t) / (t3 - t2) * a2 + (t - t2) / (t3 - t2) * a3 if t3 > t2 else a2
            B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
            B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
            C = (t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2
            out.append((float(C[0]), float(C[1])))
    if not closed: out.append(tuple(P[-1][:2]))
    return out


def ellipse(cx, cy, rx, ry, rot=0.0, n=96, wob=None):
    """ellipse; wob = list of (harmonic, amp, phase) radial wobbles (fractions of the radius) for hand-drawn wonkiness"""
    out = []; c, s = math.cos(rot), math.sin(rot)
    for k in range(n):
        a = 2 * math.pi * k / n; r = 1.0
        for (h, amp, ph) in (wob or []): r += amp * math.cos(h * a + ph)
        x, y = rx * r * math.cos(a), ry * r * math.sin(a)
        out.append((cx + x * c - y * s, cy + x * s + y * c))
    return out


def offset(poly, d):
    """push a closed polyline outward by d (approximate, vertex normals)"""
    P = np.array(poly, float); n = len(P); out = []
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]); sgn = 1 if area > 0 else -1
    for i in range(n):
        a, b = P[i - 1], P[(i + 1) % n]; t = b - a; nn = np.array([t[1], -t[0]]) * sgn
        nn /= (np.linalg.norm(nn) + 1e-9); out.append(tuple(P[i] - nn * d))
    return out


# ---------------- canvas ----------------
class Canvas:
    def __init__(self, w, h):
        self.w, self.h = int(w), int(h); self.im = Image.new("RGBA", (self.w * SS, self.h * SS), (0, 0, 0, 0))
        Y, X = np.ogrid[0:self.h * SS, 0:self.w * SS]; self.X, self.Y = (X / SS).astype(np.float32), (Y / SS).astype(np.float32)

    def _p(self, pts): return [(x * SS, y * SS) for x, y in pts]

    def mask(self, pts):
        m = Image.new("L", self.im.size, 0); ImageDraw.Draw(m).polygon(self._p(pts), fill=255); return m

    def line_mask(self, pts, width, closed=False):
        m = Image.new("L", self.im.size, 0); d = ImageDraw.Draw(m); P = self._p(pts); w = max(1, int(round(width * SS)))
        if closed: P = P + [P[0]]
        d.line(P, fill=255, width=w, joint="curve"); r = w / 2
        for (x, y) in (P[0], P[-1]) if not closed else ():
            d.ellipse((x - r, y - r, x + r, y + r), fill=255)
        return m

    def brush_mask(self, pts, width, closed=False):
        """variable-width ink: each vertex gets a width from its outward normal against BR_DIR (thick bottom-right,
        thin top-left); open strokes also taper to soft points at both ends. Built from per-segment quads + round joints."""
        P = np.array(pts, float)
        if closed and len(P) > 2 and np.hypot(*(P[0] - P[-1])) < 1e-6: P = P[:-1]
        n = len(P)
        if n < 2: return self.line_mask(pts, width, closed)
        nxt = np.roll(P, -1, 0) if closed else np.vstack([P[1:], P[-1:]]); prv = np.roll(P, 1, 0) if closed else np.vstack([P[:1], P[:-1]])
        T = nxt - prv; T /= (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9); N = np.stack([T[:, 1], -T[:, 0]], 1)
        if closed:   # outward normals: flip if they point at the centroid on average
            if np.sum((P - P.mean(0)) * N) < 0: N = -N
            s = N @ np.array(BR_DIR)
        else:        # open stroke: the side facing bottom-right carries the weight either way
            s = np.abs(N @ np.array(BR_DIR)) * 0.6
        t = np.clip((s + 0.15) / 1.0, 0, 1); t = t * t * (3 - 2 * t)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); tot = L[-1] or 1
        if closed:
            w = width * (BR_MIN + (BR_MAX - BR_MIN) * t)
            cyc = max(1, round(tot / (width * 25)))   # a slow hand-pressure swell, never shorter than ~25 line widths
            w *= 1 + 0.06 * np.sin(L / tot * 2 * np.pi * cyc + len(P) % 7)
        else:        # open strokes (lids, folds, teeth): a milder swell, soft tapered ends
            w = width * (0.8 + 0.45 * t)
            u = L / tot; w *= np.clip(np.minimum(u, 1 - u) / 0.2, 0.3, 1.0) ** 0.5
        m = Image.new("L", self.im.size, 0); d = ImageDraw.Draw(m); Q = P * SS; R = w * SS / 2
        segs = range(n) if closed else range(n - 1)
        for i in segs:
            j = (i + 1) % n; a, b = Q[i], Q[j]; ab = b - a; ll = np.hypot(*ab)
            if ll < 1e-6: continue
            nn = np.array([-ab[1], ab[0]]) / ll
            d.polygon([tuple(a + nn * R[i]), tuple(b + nn * R[j]), tuple(b - nn * R[j]), tuple(a - nn * R[i])], fill=255)
        for i in range(n):
            x, y = Q[i]; r = R[i]; d.ellipse((x - r, y - r, x + r, y + r), fill=255)
        return m

    def paint(self, m, color, clip=None, opacity=1.0):
        """composite colour (rgba tuple, or an HxWx4 uint8 array) through mask m (optionally intersected with clip)"""
        if not getattr(self, "on", True): return   # w10 export: this part is switched off
        if clip is not None: m = Image.fromarray(np.minimum(np.asarray(m), np.asarray(clip)))
        if opacity < 1: m = m.point(lambda v: int(v * opacity))
        if isinstance(color, np.ndarray): src = Image.fromarray(color, "RGBA")
        else: src = Image.new("RGBA", self.im.size, rgba(color))
        a = np.asarray(src)[..., 3].astype(np.uint16) * np.asarray(m).astype(np.uint16) // 255
        src = Image.fromarray(np.dstack([np.asarray(src)[..., :3], a.astype(np.uint8)]), "RGBA")
        self.im.alpha_composite(src)

    def grad(self, c0, c1, p0, p1):
        """linear gradient array from c0 at p0 to c1 at p1 (output-pixel coords)"""
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]; L2 = dx * dx + dy * dy or 1
        t = np.clip(((self.X - p0[0]) * dx + (self.Y - p0[1]) * dy) / L2, 0, 1)[..., None]
        a, b = np.array(rgba(c0), float), np.array(rgba(c1), float)
        return (a + (b - a) * t).astype(np.uint8)

    def radial(self, c0, c1, ctr, r):
        t = np.clip(np.hypot(self.X - ctr[0], self.Y - ctr[1]) / r, 0, 1)[..., None]
        a, b = np.array(rgba(c0), float), np.array(rgba(c1), float)
        return (a + (b - a) * t).astype(np.uint8)

    # -- the vector-art primitives --
    def shape(self, pts, fill, ink=INK, lw=7.0, clip=None):
        """a filled piece with his thick soft outline (centred on the edge). Returns its fill mask for clipping details."""
        m = self.mask(pts)
        self.paint(m, fill, clip)
        if ink and lw > 0: self.paint(self.brush_mask(pts, lw, closed=True) if BRUSH else self.line_mask(pts, lw, closed=True), ink, clip)
        return m

    def stroke(self, pts, color=INK, lw=6.0, clip=None, opacity=1.0):
        if BRUSH and len(pts) > 2:
            cl = math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6
            self.paint(self.brush_mask(pts, lw, closed=cl), color, clip, opacity)
        else: self.paint(self.line_mask(pts, lw), color, clip, opacity)

    def blob(self, pts, color, clip=None, opacity=1.0, blur=0.0):
        m = self.mask(pts)
        if blur: m = m.filter(ImageFilter.GaussianBlur(blur * SS))
        self.paint(m, color, clip, opacity)

    def out(self):
        return self.im.resize((self.w, self.h), Image.LANCZOS)
