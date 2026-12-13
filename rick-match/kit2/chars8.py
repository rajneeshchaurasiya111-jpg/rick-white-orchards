"""w8 characters in his vector style (user review 2026-11-20). Every piece is drawn on a sphere/ellipsoid that can turn
(yaw), so the same code gives front, three-quarter and side views and every in-between for animated turns:
  head  : a slightly wonky egg, warm-white, soft form gradient, thick soft ink outline
  hair  : per-pixel cap on the turning sphere (hairline, sideburns, strand stripes), ink edge
  face  : eyes / lids / brows / mouth / blush laid on the sphere surface -> they slide and foreshorten as he turns
  hat   : built from pieces (cone, weave, rim band, knob, cord), each outlined
  body  : an egg torso with the clothes wrapped on it (collar V, belt, stripes, crest) turning with the head
python kit2/chars8.py sheet hachi   -> kit2/w8/hachi_sheet.png"""
import os, sys, math
import numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vec import Canvas, smooth, ellipse, rgba, mix, INK, SS

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "w8"); os.makedirs(OUT, exist_ok=True)
SKIN, SKIN_EDGE, SKIN_HI = "#fbf6ee", "#e9ddd0", "#fffdf9"
BLUSH = "#f0a0a0"


# ---------------- sphere mapping ----------------
class Ball:
    """a head/torso ellipsoid at (cx, cy) with half-width R, half-height Ry, turned by yaw (rad, + = turns to his left,
    i.e. the face slides to the image right)"""
    def __init__(self, cx, cy, R, Ry=None, yaw=0.0, tilt=0.0):
        self.cx, self.cy, self.R, self.Ry, self.yaw, self.tilt = cx, cy, R, Ry or R, yaw, tilt

    def P(self, u, v):
        """surface point given face coords u (-1..1 across, as a sine of longitude), v (-1..1 down) -> (x, y, facing)"""
        lon = math.asin(max(-1, min(1, u))) + self.yaw
        cl = math.sqrt(max(0.0, 1 - v * v))
        x = self.cx + self.R * cl * math.sin(lon); y = self.cy + self.Ry * v
        return x, y, math.cos(lon) * cl

    def path(self, uv): return [self.P(u, v)[:2] for (u, v) in uv]

    def local(self, cv):
        """per-pixel local coordinates of the visible surface: lx (right), ly (down), lz (out of the face), inside mask"""
        nx = (cv.X - self.cx) / self.R; ny = (cv.Y - self.cy) / self.Ry
        r2 = nx * nx + ny * ny; inside = r2 < 1.0; nz = np.sqrt(np.clip(1 - r2, 0, 1))
        c, s = math.cos(-self.yaw), math.sin(-self.yaw)
        lx = nx * c + nz * s; lz = -nx * s + nz * c
        return lx, ny, lz, inside


def egg(cx, cy, R, Ry, wob=((2, 0.03, 0.4), (3, 0.018, 1.3), (5, 0.007, 0.2)), top_flat=0.06, jaw=0.04):
    """his head: not a perfect circle; slightly flattened top, a touch fuller jaw, a little hand-drawn wonk"""
    pts = ellipse(cx, cy, R, Ry, n=160, wob=list(wob))
    out = []
    for (x, y) in pts:
        t = (y - cy) / Ry
        if t < 0: y = cy + (y - cy) * (1 - top_flat * (-t) ** 2)
        else: x = cx + (x - cx) * (1 + jaw * t)
        out.append((x, y))
    return out


# ---------------- face library ----------------
def eye(cv, B, u, v, ru=0.13, rv=0.18, lid=None, lid_lw=7.0, look=(0, 0), shape="oval", clip=None):
    """one eye on the sphere. lid=(angle_deg, cut) cuts the top of the oval with a thick lid line (cut: -1 none .. +1 shut).
    shape: oval | arc_up (happy ^) | arc_down (closed u) | line (blink) | dot | wide (white with pupil)"""
    u += look[0] * 0.04; v += look[1] * 0.04
    if shape in ("arc_up", "arc_down", "line"):
        k = {"arc_up": -1, "arc_down": 1, "line": 0}[shape]
        uv = [(u + ru * 1.25 * t, v + k * rv * 0.55 * (1 - t * t) * (-1)) for t in np.linspace(-1, 1, 15)]
        cv.stroke(B.path(uv), INK, lid_lw * 1.15, clip=clip); return
    if shape == "dot": ru, rv = ru * 0.62, rv * 0.55
    uv = [(u + ru * math.cos(a), v + rv * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
    if shape == "wide":
        gr = ru * 2.75; gv = gr * B.R / B.Ry
        m = cv.shape(B.path([(u + gr * math.cos(a), v + gv * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)]), "#ffffff", INK, lid_lw * 1.25, clip=clip)
        pu = [(u + look[0] * gr * 0.35 + gr * 0.3 * math.cos(a), v + look[1] * gv * 0.35 + gv * 0.3 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 32, endpoint=False)]
        cv.blob(B.path(pu), INK, clip=m); return
    if lid is None and shape == "oval": lid = (0.0, -0.62)
    if lid is None:
        cv.blob(B.path(uv), INK, clip=clip)
        hl = [(u - ru * 0.3 + ru * 0.22 * math.cos(a), v - rv * 0.35 + rv * 0.2 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 20, endpoint=False)]
        cv.blob(B.path(hl), "#ffffff", clip=clip, opacity=0.0)   # his eyes carry no catch-light
        return
    ang, cut = math.radians(lid[0]), lid[1]
    # half-plane cut: keep points below the lid line through (u, v + cut*rv) tilted by ang
    n = (-math.sin(ang), math.cos(ang)); c0 = (u, v + cut * rv)
    keep = [(x, y) for (x, y) in uv if (x - c0[0]) * n[0] + (y - c0[1]) * n[1] > 0]
    if len(keep) > 3:
        # close the shape along the lid line
        cv.blob(B.path(keep + [keep[0]]), INK, clip=clip)
    lu = [(c0[0] + t * ru * 1.35 * math.cos(ang), c0[1] + t * ru * 1.35 * math.sin(ang)) for t in np.linspace(-1, 1, 9)]
    cv.stroke(B.path(lu), INK, lid_lw, clip=clip)


def brow(cv, B, u, v, ang=0.0, w=0.235, lw=11.0, curve=0.0, side=1, clip=None, th=0.15):
    """a thick tapered brow: drawn as a filled crescent (thick at the inner end, round tips)"""
    a = math.radians(ang) * side
    pts = []
    for t in np.linspace(-1, 1, 17):
        x = u + side * t * w; y = v + math.tan(a) * t * w - curve * (1 - t * t) * 0.03
        pts.append((x, y))
    top, bot = [], []
    for i, (x, y) in enumerate(pts):
        t = i / (len(pts) - 1); th_ = th * (1 - 0.3 * (t if side > 0 else 1 - t))
        th_ *= (0.55 + 0.45 * math.sin(math.pi * min(1, 0.15 + t * 0.85)))
        top.append((x, y - th_ / 2)); bot.append((x, y + th_ / 2))
    cv.blob(B.path(top + bot[::-1]), INK, clip=clip)


def mouth(cv, B, kind, u=0.0, v=0.42, s=1.85, lw=10.0, clip=None):
    """his mouths: thick soft strokes with round ends, or small filled shapes (dark red inside, tongue)"""
    def arc(w, h, uo=0.0, vo=0.0, n=17):
        return [(u + uo + w * t * s, v + vo + h * (1 - t * t) * s) for t in np.linspace(-1, 1, n)]
    def fill_mouth(top, bot, tongue=True, teeth=False):
        poly = B.path(top + bot[::-1]); m = cv.shape(poly, "#5a1e24", INK, lw * 0.8, clip=clip)
        if teeth: cv.blob(B.path([(u - 0.12 * s, v - 0.06 * s), (u + 0.12 * s, v - 0.06 * s), (u + 0.12 * s, v + 0.0 * s), (u - 0.12 * s, v + 0.0 * s)]), "#ffffff", clip=m)
        if tongue: cv.blob(B.path([(u + 0.07 * s * math.cos(a), v + 0.075 * s + 0.045 * s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]), "#e06a72", clip=m)
        cv.stroke(poly + [poly[0]], INK, lw * 0.8, clip=clip)
    if kind == "flat": cv.stroke(B.path(arc(0.07, 0.0)), INK, lw, clip=clip)
    elif kind == "small": cv.blob(B.path(arc(0.055, -0.012) + arc(0.055, 0.03)[::-1]), INK, clip=clip); cv.stroke(B.path(arc(0.05, 0.0)), INK, lw * 0.7, clip=clip)
    elif kind == "smile": cv.stroke(B.path(arc(0.1, 0.045)), INK, lw, clip=clip)
    elif kind == "frown": cv.stroke(B.path(arc(0.08, -0.035, vo=0.02)), INK, lw, clip=clip)
    elif kind == "smirk":
        cv.stroke(B.path([(u - 0.07 * s, v + 0.01 * s), (u, v + 0.012 * s), (u + 0.06 * s, v - 0.01 * s), (u + 0.09 * s, v - 0.035 * s)]), INK, lw, clip=clip)
    elif kind == "wavy":
        cv.stroke(B.path([(u + 0.1 * s * t, v + 0.018 * s * math.sin(t * 3 * math.pi)) for t in np.linspace(-1, 1, 25)]), INK, lw * 0.9, clip=clip)
    elif kind == "cat":   # the little 'w' with a dip (his smug/pleased mouth)
        cv.stroke(B.path([(u + 0.075 * s * t, v + 0.022 * s * abs(math.sin(t * math.pi))) for t in np.linspace(-1, 1, 25)]), INK, lw * 0.9, clip=clip)
    elif kind == "o":
        cv.shape(B.path([(u + 0.045 * s * math.cos(a), v + 0.03 * s + 0.06 * s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 32, endpoint=False)]), "#5a1e24", INK, lw * 0.8, clip=clip)
    elif kind == "o_small":
        cv.shape(B.path([(u + 0.028 * s * math.cos(a), v + 0.02 * s + 0.032 * s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 32, endpoint=False)]), "#5a1e24", INK, lw * 0.75, clip=clip)
    elif kind == "grin": fill_mouth(arc(0.13, 0.0, vo=-0.02), arc(0.13, 0.13, vo=-0.02), tongue=True, teeth=True)
    elif kind == "laugh":
        top, bot = arc(0.17, -0.012, vo=-0.05), arc(0.15, 0.2, vo=-0.05)
        poly = B.path(top + bot[::-1]); m = cv.shape(poly, "#5a1e24", INK, lw * 0.8, clip=clip)
        tb = B.path(arc(0.17, -0.012, vo=-0.05) + arc(0.16, 0.0, vo=-0.005)[::-1]); cv.blob(tb, "#ffffff", clip=m)
        for k in range(-3, 4):
            x0_ = u + k * 0.042 * s; cv.stroke(B.path([(x0_, v - 0.06 * s), (x0_, v - 0.005 * s)]), INK, lw * 0.3, clip=m)
        cv.blob(B.path([(u + 0.01 * s + 0.09 * s * math.cos(a), v + 0.13 * s + 0.05 * s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]), "#e06a72", clip=m)
        cv.stroke(poly + [poly[0]], INK, lw * 0.8, clip=clip)
    elif kind == "shout": fill_mouth(arc(0.1, -0.02, vo=-0.02), arc(0.09, 0.15, vo=-0.0), tongue=True, teeth=True)
    elif kind == "talk_a": fill_mouth(arc(0.08, 0.0, vo=-0.01), arc(0.08, 0.1, vo=-0.01), tongue=True)
    elif kind == "talk_e": fill_mouth(arc(0.1, 0.01, vo=-0.0), arc(0.1, 0.055, vo=-0.0), tongue=False, teeth=True)
    elif kind == "scared": fill_mouth(arc(0.09, -0.03, vo=0.02), arc(0.09, 0.05, vo=0.01), tongue=False, teeth=True)
    elif kind == "drool":
        cv.shape(B.path([(u + 0.03 * s * math.cos(a), v + 0.02 * s + 0.026 * s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]), "#5a1e24", INK, lw * 0.7, clip=clip)
        cv.shape(B.path([(u + 0.035 * s, v + 0.04 * s), (u + 0.05 * s, v + 0.12 * s), (u + 0.035 * s, v + 0.15 * s), (u + 0.02 * s, v + 0.12 * s)]), "#cfe8ff", INK, lw * 0.45, clip=clip)


def blush(cv, B, op=0.42, clip=None):
    for u in (-0.5, 0.5):
        x, y, f = B.P(u, 0.2)
        if f <= 0.05: continue
        cv.blob(ellipse(x, y, B.R * 0.13 * max(0.35, f), B.R * 0.075), BLUSH, clip=clip, opacity=op * min(1, f * 1.4), blur=B.R * 0.03)


def sweat(cv, B, u=0.62, v=-0.32):
    x, y, f = B.P(u, v); r = B.R * 0.15
    pts = smooth([("c", x, y - r * 1.9), (x + r * 0.9, y - r * 0.2), (x + r * 0.7, y + r * 0.7), (x, y + r), (x - r * 0.7, y + r * 0.7), (x - r * 0.9, y - r * 0.2)])
    m = cv.shape(pts, "#7cc8f4", INK, 6.0)
    cv.blob(ellipse(x - r * 0.3, y + r * 0.1, r * 0.2, r * 0.32), "#ffffff", clip=m, opacity=0.8)


# expression = eyes(shape, lid), brows(angle, height, curve), mouth, extras
EXPR = {
    "neutral":   dict(eye="oval", brow=(0, 0), mouth="small"),
    "calm":      dict(eye="arc_down", brow=(-4, 0.02), mouth="smile"),
    "happy":     dict(eye="arc_up", brow=(-6, -0.02), mouth="grin", blush=0.55),
    "grin":      dict(eye="oval", lid=(0, -0.25), brow=(-8, 0), mouth="grin", blush=0.5),
    "laugh":     dict(eye="arc_up", brow=(-10, -0.04), mouth="laugh", blush=0.6),
    "talk":      dict(eye="oval", brow=(-3, 0), mouth="talk_a"),
    "talk_e":    dict(eye="oval", brow=(-3, 0), mouth="talk_e"),
    "talk_o":    dict(eye="oval", brow=(-3, -0.01), mouth="o_small"),
    "smug":      dict(eye="oval", lid=(-8, -0.45), brow=(10, 0.0), mouth="smirk"),
    "pleased":   dict(eye="oval", lid=(0, -0.1), brow=(-4, 0), mouth="cat", blush=0.5),
    "angry":     dict(eye="oval", lid=(22, -0.2), brow=(26, 0.04), mouth="frown"),
    "furious":   dict(eye="oval", lid=(28, -0.15), brow=(32, 0.05), mouth="shout"),
    "determined": dict(eye="oval", lid=(14, -0.35), brow=(18, 0.03), mouth="flat"),
    "sad":       dict(eye="oval", lid=(-18, -0.3), brow=(-22, -0.02), mouth="frown"),
    "worried":   dict(eye="oval", brow=(-20, -0.04), mouth="wavy", sweat=True),
    "scared":    dict(eye="wide", brow=(-24, -0.07), mouth="scared", sweat=True),
    "surprised": dict(eye="dot", brow=(-6, -0.09), mouth="o"),
    "shocked":   dict(eye="wide", brow=(-8, -0.1), mouth="o", look=(0, 0)),
    "suspicious": dict(eye="oval", lid=(0, -0.05), brow=(14, 0.0), brow_r=(-14, -0.06), mouth="flat", look=(-1, 0)),
    "blink":     dict(eye="line", brow=(0, 0.01), mouth="small"),
    "sleepy":    dict(eye="oval", lid=(0, 0.25), brow=(-6, 0.03), mouth="small"),
    "asleep":    dict(eye="arc_down", brow=(-4, 0.04), mouth="drool"),
    "wince":     dict(eye="arc_up", eye_k="tight", brow=(20, 0.04), mouth="wavy"),
    "wink":      dict(eye="oval", eye_r="arc_up", brow=(-4, -0.02), mouth="smile", blush=0.45),
    # w10: his face set, each measured off one of his frames (world/w10_chars/faces_*.png)
    "deadpan":   dict(eye="oval", lid=(3, -0.5), brow=(0, 0.0), mouth="small", mu=0.04),                 # S12 court man
    "bored":     dict(eye="oval", lid=(-4, -0.2), brow=(-3, 0.03), mouth="small", mu=0.1, look=(0.6, 0.3)),   # S04
    "laugh_smug": dict(eye="oval", lid=(-10, -0.55), brow=(6, -0.02), brow_r=(-12, -0.08), mouth="laugh"),  # S09
    "laugh_shut": dict(eye="arc_up", brow=(-8, -0.03), mouth="laugh"),                                     # S08 / S11
    "goggle":    dict(eye="wide", brow=(-10, -0.07), mouth="o", sweat=True, look=(0.4, 0.2), eye_size=1.0),  # S05 captain
    "goggle_flat": dict(eye="wide", brow=(-6, -0.06), mouth="scared", sweat=True, look=(0.5, 0.0)),         # S10 whacker
    "happy_shut": dict(eye="arc_up", brow=(-4, -0.03), mouth="smile"),                                      # S15 right
    "shout_o":   dict(eye="oval", lid=(-6, -0.3), brow=(-14, -0.04), mouth="o", look=(0.6, 0)),          # S15 left
    "nervous":   dict(eye="oval", lid=(0, -0.5), brow=(-18, -0.04), mouth="small", sweat=True, look=(1, -1)),  # S06 sneaker
    "snore":     dict(eye="arc_down", brow=(-2, 0.03), mouth="o_small"),                                    # S06 guard
    "glare":     dict(eye="oval", lid=(20, -0.55), brow=(24, 0.02), mouth="o_small", look=(0.8, 0), mu=0.08),  # S01 bomber
}


# w10: measured on his heads (spec head boxes): eyes 0.24 of the head width apart each side of the cluster centre,
# 0.45 down the head; brows 0.2 above; mouth 0.4 below the eyes; eyes ~0.08 x 0.10 of the head; little or no blush.
FACE10 = dict(eu=0.3, ev=-0.05, ru=0.11, rv=0.2, bv=-0.28, bw=0.22, bth=0.17, mv=0.34, ms=1.9, fu=0.0, blush=0.0)


def face(cv, B, ex, clip=None, scale=1.0, **kw):
    E = EXPR[ex]; lw = B.R * 0.03 * scale; look = E.get("look", (0, 0)); F = dict(FACE10, **E.get("f10", {}), **kw)
    for side, u in ((-1, F["fu"] - F["eu"]), (1, F["fu"] + F["eu"])):
        x, y, f = B.P(u, F["ev"])
        if f < -0.05: continue
        shape = E.get("eye_r", E["eye"]) if side > 0 else E["eye"]
        lid = E.get("lid")
        if lid is not None and side < 0: lid = (-lid[0], lid[1])   # mirror the lid slant on his right eye
        if E.get("eye_k") == "tight": shape = "arc_up"
        er = E.get("eye_size", 1.0)
        eye(cv, B, u, F["ev"], ru=F["ru"] * er, rv=F["rv"] * er, lid=lid if shape == "oval" else None, lid_lw=lw * 1.9, look=look, shape=shape, clip=clip)
        ba, bh = E.get("brow_r", E["brow"]) if side > 0 else E["brow"]
        if E.get("brow_off") and side < 0: continue
        brow(cv, B, u + side * 0.02, F["bv"] + F["ev"] + bh, ang=ba, w=F["bw"], th=F["bth"], side=side, lw=lw * 1.3, clip=clip)
    mouth(cv, B, E["mouth"], u=F["fu"] + E.get("mu", 0.0), v=F["mv"] + F["ev"] + 0.08, s=F["ms"], lw=lw * 1.75, clip=clip)
    if E.get("blush", F["blush"]): blush(cv, B, op=E.get("blush", F["blush"]), clip=clip)
    if E.get("sweat"): sweat(cv, B, u=F["fu"] - F["eu"] - 0.24, v=F["ev"] + 0.1)   # his: a big drop beside the eye


# ---------------- head + hair ----------------
def head(cv, B, hair="short", hair_col="#262030", clip=None):
    sil = egg(B.cx, B.cy, B.R, B.Ry)
    m = cv.mask(sil)
    cv.paint(m, cv.radial(SKIN_HI, SKIN_EDGE, (B.cx - B.R * 0.25 + B.R * 0.4 * math.sin(B.yaw), B.cy - B.Ry * 0.3), B.R * 1.25))
    lx, ly, lz, inside = B.local(cv)
    if hair == "short":
        # hairline: high on the forehead with a soft dip at the centre, dropping to sideburns at the sides, covering the back
        front = -0.5 + 0.04 * lx * lx
        sd = np.clip((0.55 - lz) / 0.55, 0, 1) ** 0.55   # sideburns: the hairline drops steeply just behind the temples
        hl = np.where(lz > 0, front + sd * 0.64, 0.14 + np.clip(-lz, 0, 1) * 0.45)
        hm = inside & (ly < hl)
        # little fringe teeth along the front hairline
    elif hair == "topknot":
        hl = np.where(lz > 0, -0.55 + (1 - lz) * 0.5, -0.05 + np.clip(-lz, 0, 1) * 0.5); hm = inside & (ly < hl)
    elif hair == "bun":
        hl = np.where(lz > 0, -0.38 + (1 - lz) * 0.4 + 0.12 * np.abs(lx), 0.0 + np.clip(-lz, 0, 1) * 0.6); hm = inside & (ly < hl)
    else: hm = np.zeros_like(inside)
    hm8 = Image.fromarray((hm * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6 * SS))
    hm8 = Image.fromarray(np.minimum(np.asarray(hm8), np.asarray(m)))
    cv.paint(hm8, cv.grad(mix(hair_col, "#ffffff", 0.08), hair_col, (B.cx, B.cy - B.Ry), (B.cx, B.cy)))
    # strand stripes (lighter grey lines combed back from the hairline, like his)
    lon = np.arctan2(lx, lz)
    st = (np.abs(np.sin(lon * 11.0)) < 0.13) & hm & (ly > -0.85) & (ly < hl - 0.04)
    st8 = Image.fromarray((st * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5 * SS))
    cv.paint(st8, mix(hair_col, "#9aa0b0", 0.45), opacity=0.7)
    # ink edge along the hairline on the face
    edge = np.asarray(hm8).astype(np.int16)
    e = (Image.fromarray(edge.astype(np.uint8)).filter(ImageFilter.MaxFilter(int(B.R * 0.03 * SS) | 1)))
    ring = np.clip(np.asarray(e).astype(np.int16) - edge, 0, 255).astype(np.uint8)
    cv.paint(Image.fromarray(np.minimum(ring, np.asarray(m))), INK)
    cv.stroke(sil + [sil[0]], INK, B.R * 0.045)
    return m


# ---------------- hats ----------------
def kasa(cv, B, col="#d8b26a", dark="#8a6430", band="#2a1e1a"):
    """his conical hats are built pieces: underside, cone with weave, rim band, knob, chin cord - each outlined"""
    cx, top = B.cx, B.cy - B.Ry * 1.32; rimy = B.cy - B.Ry * 0.62; W = B.R * 1.55; lw = B.R * 0.04
    # underside (visible dark ellipse of the brim)
    under = ellipse(cx, rimy, W, B.R * 0.16)
    cv.shape(under, mix(dark, "#000000", 0.35), INK, lw)
    cone = smooth([("c", cx - W, rimy), (cx - W * 0.55, rimy - (rimy - top) * 0.42), ("c", cx, top), (cx + W * 0.55, rimy - (rimy - top) * 0.42), ("c", cx + W, rimy),
                   (cx + W * 0.5, rimy + B.R * 0.1), (cx, rimy + B.R * 0.13), (cx - W * 0.5, rimy + B.R * 0.1)], closed=True, n=24)
    m = cv.mask(cone)
    cv.paint(m, cv.grad(mix(col, "#ffffff", 0.18), mix(col, "#000000", 0.12), (cx - W * 0.6, top), (cx + W * 0.7, rimy)))
    # straw weave: radial ribs from the apex + concentric rings, clipped to the cone
    for k in range(-14, 15):
        a = k / 14.0; ex = cx + W * a + B.R * 0.6 * math.sin(B.yaw) * (1 - abs(a)) * 0.3
        cv.stroke([(cx, top + B.R * 0.04), (ex, rimy + B.R * 0.11 * (1 - a * a))], dark, B.R * 0.012, clip=m, opacity=0.55)
    for k in range(1, 7):
        t = k / 7.0; yy = top + (rimy - top) * t
        cv.stroke(smooth([(cx - W * t, yy + B.R * 0.02 * t), (cx, yy + B.R * 0.12 * t), (cx + W * t, yy + B.R * 0.02 * t)], closed=False, n=20), mix(dark, col, 0.3), B.R * 0.01, clip=m, opacity=0.45)
    cv.stroke(cone + [cone[0]], INK, lw)
    # rim band
    rb = smooth([(cx - W * 1.0, rimy), (cx, rimy + B.R * 0.13), (cx + W * 1.0, rimy)], closed=False, n=30)
    cv.stroke(rb, band, B.R * 0.06); cv.stroke(rb, INK, B.R * 0.015)
    # knob on the apex
    cv.shape(ellipse(cx, top + B.R * 0.02, B.R * 0.07, B.R * 0.05), "#3a2a20", INK, lw * 0.8)


# ---------------- body ----------------
def body(cv, Bb, col="#2f6fd0", stripe="#1f55aa", collar="#f6f2ea", belt="#c9a35a", crest=True):
    sil = egg(Bb.cx, Bb.cy, Bb.R, Bb.Ry, wob=((2, 0.01, 0.2), (3, 0.006, 1.0)), top_flat=-0.02, jaw=0.06)
    m = cv.mask(sil)
    lx, ly, lz, inside = Bb.local(cv); lon = np.arctan2(lx, lz)
    cv.paint(m, cv.grad(mix(col, "#ffffff", 0.12), mix(col, "#000000", 0.18), (Bb.cx - Bb.R * 0.6, Bb.cy - Bb.Ry), (Bb.cx + Bb.R * 0.8, Bb.cy + Bb.Ry)))
    # fine vertical pinstripes wrapped on the body (his striped fabric)
    st = (np.abs(np.sin(lon * 22.0)) < 0.22) & inside
    cv.paint(Image.fromarray((st * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.4 * SS)), stripe, clip=m, opacity=0.8)
    # collar V (left over right) with the white under-collar
    v0 = -0.95
    def V(u0, u1, w):
        return [Bb.P(u0 + (u1 - u0) * t, v0 + 0.95 * t)[:2] for t in np.linspace(0, 1, 12)] + [Bb.P(u1 + w, v0 + 0.95)[:2]] + [Bb.P(u0 + (u1 - u0) * t + w, v0 + 0.95 * t)[:2] for t in np.linspace(1, 0, 12)]
    cv.shape(V(-0.42, 0.18, 0.13), collar, INK, Bb.R * 0.035, clip=m)
    cv.shape(V(0.42, -0.05, -0.13), collar, INK, Bb.R * 0.035, clip=m)
    # rope belt (per pixel on the turning body, so the hidden back never shows)
    band = inside & (ly > 0.18) & (ly < 0.36)
    bm = Image.fromarray((band * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.4 * SS))
    cv.paint(bm, belt, clip=m)
    twist = band & (np.abs(np.sin(lon * 30.0 + ly * 40.0)) < 0.28)
    cv.paint(Image.fromarray((twist * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.4 * SS)), mix(belt, "#000000", 0.35), clip=m, opacity=0.8)
    for yb in (0.18, 0.36):
        ed = inside & (np.abs(ly - yb) < 0.012)
        cv.paint(Image.fromarray((ed * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5 * SS)), INK, clip=m)
    if crest:
        x, y, f = Bb.P(0.55, -0.35)
        if f > 0.1:
            cm = cv.shape(ellipse(x, y, Bb.R * 0.15 * f, Bb.R * 0.15), "#f6f2ea", INK, Bb.R * 0.03, clip=m)
            cv.stroke([(x - Bb.R * 0.08 * f, y), (x + Bb.R * 0.08 * f, y)], col, Bb.R * 0.035, clip=cm)
            cv.stroke([(x, y - Bb.R * 0.08), (x, y + Bb.R * 0.08)], col, Bb.R * 0.035, clip=cm)
    cv.stroke(sil + [sil[0]], INK, Bb.R * 0.06)


# ---------------- sheet ----------------
def figure(yaw, ex="neutral", size=520):
    cv = Canvas(size, int(size * 1.6)); R = size * 0.3
    Bb = Ball(size / 2, size * 1.08, R * 0.82, R * 1.15, yaw=yaw)
    body(cv, Bb)
    B = Ball(size / 2, size * 0.62, R, R * 0.93, yaw=yaw)
    head(cv, B); face(cv, B, ex); kasa(cv, B)
    return cv.out()


def head_only(ex, size=300, yaw=0.0):
    cv = Canvas(size, size); B = Ball(size / 2, size * 0.52, size * 0.4, size * 0.372, yaw=yaw)
    head(cv, B); face(cv, B, ex); return cv.out()


if __name__ == "__main__":
    from PIL import ImageDraw
    views = [figure(y) for y in (0.0, math.radians(25), math.radians(50), math.radians(72))]
    exs = list(EXPR)
    heads = [head_only(e) for e in exs]
    W = 4 * 520 + 50; cols = 8; hs = 300; rows = math.ceil(len(exs) / cols)
    sheet = Image.new("RGBA", (max(W, cols * hs), 832 + rows * (hs + 24) + 10), (70, 82, 104, 255))
    for i, v in enumerate(views): sheet.alpha_composite(v, (10 + i * 520, 0))
    d = ImageDraw.Draw(sheet)
    for i, (e, h) in enumerate(zip(exs, heads)):
        x, y = (i % cols) * hs, 840 + (i // cols) * (hs + 24); sheet.alpha_composite(h, (x, y)); d.text((x + 8, y + hs), e, fill=(240, 240, 240))
    p = os.path.join(OUT, sys.argv[1] if len(sys.argv) > 1 else "hachi_sheet_v2.png"); sheet.save(p); print(p)
