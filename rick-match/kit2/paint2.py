"""kit2 painter: crisp, saturated clothing textures for the 3D capsule bodies, plus head cards and face stickers.
Body textures are unwrapped around the capsule: x (metres along the circumference, 0 = front centre), y (metres along the
profile from the top centre down). Pixels are square (PPM px per metre both ways), so rivets stay round.
python kit2/paint2.py [names...]"""
import os, sys, math, json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cast2 as C2

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "tex"); os.makedirs(OUT, exist_ok=True)
SS = 2


def hx(h, a=255):
    if isinstance(h, tuple): return h if len(h) == 4 else h + (a,)
    h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (a,)


def lerp(a, b, t): a, b = hx(a), hx(b); return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(4))


INK = hx("#17121a"); GOLD = hx("#fbb42c"); GOLD_D = hx("#b06a10"); GOLD_L = hx("#ffe08a"); WHITE = hx("#fbf8f2")


class Panel:
    def __init__(self, spec):
        self.R, self.D, self.H = spec["R"], spec["D"], spec["H"]
        self.C = C2.ellipse_circ(self.R, self.R * self.D)
        pts = C2.profile(self.R, self.H); L = C2.arclen(pts); self.L = L[-1]; self.pts, self.Ls = pts, L
        # landmarks along the profile: where the shoulder ends and the bottom curve starts
        n_top = 10; n_side = 16
        self.y_sh = L[n_top]; self.y_bot = L[n_top + n_side - 1]
        self.W = int(self.C * C2.PPM); self.Hp = int(self.L * C2.PPM)
        self.im = Image.new("RGBA", (self.W * SS, self.Hp * SS), (0, 0, 0, 255)); self.d = ImageDraw.Draw(self.im)
        self.k = C2.PPM * SS
    def P(self, x, y): return ((x + self.C / 2) * self.k, y * self.k)
    def wrapx(self, x):   # draw repeated copies so shapes crossing the back seam wrap
        return (x, x - self.C, x + self.C)
    def fill(self, col): self.d.rectangle([0, 0, *self.im.size], fill=hx(col))
    def band(self, y0, y1, col): self.d.rectangle([0, y0 * self.k, self.im.size[0], y1 * self.k], fill=hx(col))
    def vgrad(self, y0, y1, ctop, cbot, x0=None, x1=None):
        Y0, Y1 = int(y0 * self.k), int(y1 * self.k)
        X0 = 0 if x0 is None else int(self.P(x0, 0)[0]); X1 = self.im.size[0] if x1 is None else int(self.P(x1, 0)[0])
        for Y in range(Y0, Y1):
            t = (Y - Y0) / max(1, Y1 - Y0 - 1); self.d.line([(X0, Y), (X1, Y)], fill=lerp(ctop, cbot, t))
    def rect(self, x0, y0, x1, y1, col, r=0):
        for dx in (0, -self.C, self.C):
            a, b = self.P(x0 + dx, y0), self.P(x1 + dx, y1)
            if r: self.d.rounded_rectangle([*a, *b], radius=r * self.k, fill=hx(col))
            else: self.d.rectangle([*a, *b], fill=hx(col))
    def poly(self, pts, col):
        for dx in (0, -self.C, self.C): self.d.polygon([self.P(x + dx, y) for x, y in pts], fill=hx(col))
    def circle(self, x, y, r, col, ry=None):
        ry = r if ry is None else ry
        for dx in (0, -self.C, self.C):
            X, Y = self.P(x + dx, y); self.d.ellipse([X - r * self.k, Y - ry * self.k, X + r * self.k, Y + ry * self.k], fill=hx(col))
    def line(self, pts, w, col, caps=True):
        for dx in (0, -self.C, self.C):
            q = [self.P(x + dx, y) for x, y in pts]; self.d.line(q, fill=hx(col), width=max(1, int(w * self.k)), joint="curve")
            if caps:
                for X, Y in (q[0], q[-1]): self.d.ellipse([X - w * self.k / 2, Y - w * self.k / 2, X + w * self.k / 2, Y + w * self.k / 2], fill=hx(col))
    def around(self, spacing, offset=0.0):
        n = max(1, int(round(self.C / spacing))); s = self.C / n
        return [-self.C / 2 + offset + (i + 0.5) * s for i in range(n)]
    def rivet(self, x, y, r, rim=INK, cen=GOLD):
        self.circle(x, y, r, rim); self.circle(x, y, r * 0.56, cen)
        self.circle(x - r * 0.18, y - r * 0.2, r * 0.2, GOLD_L)
    def scratches(self, y0, y1, n, col, seed, xspan=None):
        rng = np.random.default_rng(seed); xs = xspan or (-self.C / 2, self.C / 2)
        for _ in range(n):
            x = rng.uniform(*xs); y = rng.uniform(y0, y1); L = rng.uniform(0.012, 0.04)
            c = hx(col); c = c[:3] + (int(c[3] * rng.uniform(0.5, 1.0)),)
            lay = Image.new("RGBA", self.im.size, (0, 0, 0, 0)); ImageDraw.Draw(lay).line([self.P(x, y), self.P(x + L, y + rng.uniform(-0.002, 0.002))], fill=c, width=max(1, int(0.0022 * self.k)))
            self.im.alpha_composite(lay)
        self.d = ImageDraw.Draw(self.im)
    def soft_overlay(self, fn, blur_m):
        lay = Image.new("RGBA", self.im.size, (0, 0, 0, 0)); fn(ImageDraw.Draw(lay), self.P)
        lay = lay.filter(ImageFilter.GaussianBlur(blur_m * self.k)); self.im.alpha_composite(lay); self.d = ImageDraw.Draw(self.im)
    def finish(self, name, noise=2.0, seed=0):
        im = self.im.resize((self.W, self.Hp), Image.LANCZOS).convert("RGB")
        a = np.asarray(im, float)
        if noise:
            rng = np.random.default_rng(seed); n = rng.normal(0, 1, a.shape[:2]); n = nd.gaussian_filter(n, 0.7)
            a += (n / (n.std() + 1e-6) * noise)[..., None]
        Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(os.path.join(OUT, f"{name}_body.png"))
        return f"{name}_body.png"


# ======================================================================================== outfits
def lames(p, y0, y1, n, base_t, base_b, hi, lo, rivet_rows=(), lacing=(), rv_r=0.0125, rv_sp=0.036, seed=1):
    lh = (y1 - y0) / n
    for i in range(n):
        a = y0 + i * lh; b = a + lh
        p.vgrad(a, b, base_t, base_b)
        p.band(a, a + 0.0035, hi); p.band(b - 0.0045, b, lo)
        if i in lacing:
            p.band(a + lh * 0.30, a + lh * 0.70, "#4b3229")
            for x in p.around(0.011): p.rect(x - 0.0022, a + lh * 0.32, x + 0.0022, a + lh * 0.68, "#6e4434")
            p.band(a + lh * 0.30, a + lh * 0.30 + 0.002, "#2a1a14"); p.band(a + lh * 0.70 - 0.002, a + lh * 0.70, "#2a1a14")
        if i in rivet_rows:
            for x in p.around(rv_sp, (i % 2) * rv_sp * 0.0): p.rivet(x, a + lh * 0.5, rv_r)
        p.scratches(a + 0.006, b - 0.008, 26, (255, 170, 120, 90), seed + i)


def gold_trim(p, y, h=0.012):
    p.band(y, y + h, GOLD); p.band(y, y + 0.0025, GOLD_L); p.band(y + h - 0.003, y + h, GOLD_D)


def strap(p, x, y0, y1, w=0.03, stripe=GOLD):
    p.rect(x - w / 2, y0, x + w / 2, y1, INK)
    k = 0.0
    while y0 + k < y1 - 0.01:
        yy = y0 + k; p.poly([(x - w / 2 + 0.004, yy + 0.014), (x + w / 2 - 0.004, yy), (x + w / 2 - 0.004, yy + 0.007), (x - w / 2 + 0.004, yy + 0.021)], stripe); k += 0.024
    p.rivet(x, y1, w * 0.55)


def zigzag_hem(p, y0, y1, bg="#262838", fg=WHITE):
    p.band(y0, y1, bg); h = y1 - y0; step = h * 0.9
    for x in p.around(step):
        p.line([(x - step * 0.35, y0 + h * 0.2), (x, y1 - h * 0.18), (x + step * 0.35, y0 + h * 0.2)], h * 0.18, fg)


def v_collar(p, y_top, y_tip, half_w, col=WHITE, w=0.011, under="#2b6e62"):
    p.poly([(-half_w - 0.02, y_top), (half_w + 0.02, y_top), (0, y_tip + 0.02)], under)
    p.line([(-half_w, y_top), (0, y_tip), (half_w, y_top)], w, col, caps=False)


def o_ashigaru(p, S):
    p.fill("#2b6e62")
    v_collar(p, 0.0, p.y_sh + 0.045, 0.06, under="#2b6e62")
    pt = p.y_sh + 0.06; pb = p.y_bot + 0.05
    gold_trim(p, pt - 0.012); lames(p, pt, pb, 4, "#f45a28", "#d23c12", "#ff9a64", "#8a1e06", rivet_rows=(0, 1, 3), lacing=(2,), seed=3)
    gold_trim(p, pb); zigzag_hem(p, pb + 0.012, pb + 0.05)
    p.band(pb + 0.05, p.L, "#262838")
    for sx in (-1, 1): strap(p, sx * 0.075, 0.0, pt + 0.012)


def o_general(p, S):
    p.fill("#3a1218")
    v_collar(p, 0.0, p.y_sh + 0.04, 0.055, col=GOLD, under="#5a1a22")
    pt = p.y_sh + 0.055; pb = p.y_bot + 0.06; n = 5; lh = (pb - pt) / n
    gold_trim(p, pt - 0.012)
    for i in range(n):
        a = pt + i * lh; b = a + lh
        p.vgrad(a, b, "#2c2a36", "#121118"); p.band(a, a + 0.003, "#5c5a70"); p.band(b - 0.004, b, "#07070a")
        for x in p.around(0.016):   # dense crimson lacing (odoshi): vertical cords with a crossing knot
            p.rect(x - 0.0042, a + 0.006, x + 0.0042, b - 0.006, "#d0142e"); p.rect(x - 0.0042, a + 0.006, x - 0.0015, b - 0.006, "#ff4a5a")
            p.rect(x - 0.0042, b - 0.012, x + 0.0042, b - 0.006, "#7a0a18")
        p.scratches(a + 0.004, b - 0.006, 14, (200, 200, 230, 60), 50 + i)
    gold_trim(p, pb)
    p.band(pb + 0.012, p.L, "#d0142e")
    for x in p.around(0.016): p.rect(x - 0.0042, pb + 0.016, x + 0.0042, p.L, "#ff4a5a")
    p.circle(0, pt + lh * 0.5, 0.034, INK); p.circle(0, pt + lh * 0.5, 0.029, GOLD)
    for k in range(3):
        a = -math.pi / 2 + k * 2 * math.pi / 3; p.circle(math.cos(a) * 0.012, pt + lh * 0.5 + math.sin(a) * 0.012, 0.009, INK)
    for sx in (-1, 1): strap(p, sx * 0.08, 0.0, pt + 0.012, stripe="#d0142e")


def o_lord(p, S):
    TEAL = "#14b6cc"; TEAL_D = "#0b8aa0"; TEAL_L = "#7fe6f0"
    p.fill(TEAL)
    for x in p.around(0.09): p.soft_overlay(lambda d, P, x=x: d.line([P(x, p.y_sh), P(x + 0.005, p.L)], fill=(6, 90, 110, 70), width=int(0.008 * p.k)), 0.01)
    # inner kimono strip down the front (between the open coat edges)
    sw = 0.052
    p.rect(-sw, 0, sw, p.L, "#e8461c")
    for yy in np.arange(p.y_sh + 0.08, p.L - 0.03, 0.016):   # small gold diamond weave
        for xx in np.arange(-sw + 0.008, sw - 0.004, 0.016):
            o = 0.008 if int(round((yy - p.y_sh) / 0.016)) % 2 else 0
            if abs(xx + o) < sw - 0.006: p.poly([(xx + o, yy - 0.004), (xx + o + 0.004, yy), (xx + o, yy + 0.004), (xx + o - 0.004, yy)], "#ffb03a")
    p.rect(-sw, p.y_sh - 0.02, sw, p.y_sh + 0.06, "#ff6a2a"); gold_trim(p, 0) if False else None
    p.rect(-sw, p.y_sh + 0.02, sw, p.y_sh + 0.028, GOLD)
    for sx in (-1, 1):   # coat opening edges: darker lapel facing + white piping
        p.rect(sx * sw - (0.022 if sx > 0 else 0), 0, sx * sw + (0.022 if sx < 0 else 0), p.L, TEAL_D)
        p.rect(sx * sw - 0.002, 0, sx * sw + 0.002, p.L, WHITE)
    # braided gold cord: a U from the shoulders, herringbone
    U = []
    for t in np.linspace(0, 1, 60):
        a = math.pi * t; U.append((-0.11 * math.cos(a), 0.0 + (p.y_sh + 0.16) * math.sin(a) ** 1.4))
    p.line(U, 0.016, "#7a4a0c"); p.line(U, 0.012, GOLD)
    for i in range(1, len(U) - 1):
        (x0, y0), (x1, y1) = U[i - 1], U[i + 1]; L = math.hypot(x1 - x0, y1 - y0) or 1; tx, ty = (x1 - x0) / L, (y1 - y0) / L; nx, ny = -ty, tx; x, y = U[i]
        if i % 2: p.line([(x + nx * 0.005, y + ny * 0.005), (x + tx * 0.003, y + ty * 0.003), (x - nx * 0.005, y - ny * 0.005)], 0.0016, "#a8700e", caps=False)
    yb = p.y_sh + 0.16
    p.circle(0, yb, 0.02, INK); p.circle(0, yb, 0.017, "#d4202e"); p.circle(-0.005, yb - 0.005, 0.005, "#ff9aa0")
    for k in range(6):
        a = k * math.pi / 3; p.circle(math.cos(a) * 0.024, yb + math.sin(a) * 0.024, 0.006, GOLD)
    # crest on the left chest + the coat hem band
    cx, cy = -0.12, p.y_sh + 0.10
    p.circle(cx, cy, 0.03, INK); p.circle(cx, cy, 0.026, WHITE); p.circle(cx, cy, 0.017, INK); p.circle(cx, cy, 0.011, WHITE); p.circle(cx, cy, 0.005, INK)
    p.band(p.y_bot + 0.02, p.y_bot + 0.034, TEAL_D); p.band(p.y_bot + 0.034, p.y_bot + 0.038, WHITE)
    p.scratches(p.y_sh, p.L, 40, (190, 250, 255, 70), 9)


def o_cook(p, S):
    RUST = "#ec6a2e"
    p.fill(RUST)
    for x in p.around(0.07): p.soft_overlay(lambda d, P, x=x: d.line([P(x, p.y_sh), P(x, p.L)], fill=(150, 40, 10, 60), width=int(0.006 * p.k)), 0.008)
    v_collar(p, 0.0, p.y_sh + 0.05, 0.06, col=WHITE, under="#c84a1e")
    at = p.y_sh + 0.07; aw = 0.15
    p.rect(-aw - 0.003, at - 0.003, aw + 0.003, p.L, "#3a2a24", r=0.02); p.rect(-aw, at, aw, p.L, "#e6e2dc", r=0.018)
    p.vgrad(at + 0.01, p.L, "#ece8e2", "#d6d0c8", -aw + 0.002, aw - 0.002)
    p.rect(-aw, at, aw, at + 0.012, "#f0dcae"); p.rect(-aw, at + 0.012, aw, at + 0.015, "#c8a870")
    for sx in (-1, 1): p.line([(sx * aw * 0.8, at), (sx * 0.085, 0)], 0.016, WHITE); p.line([(sx * aw * 0.8 + sx * 0.008, at), (sx * 0.085 + sx * 0.008, 0)], 0.002, "#c8b8a0", caps=False)
    wy = p.y_sh + 0.24
    p.band(wy, wy + 0.026, "#fbf8f2"); p.band(wy, wy + 0.003, "#ffffff"); p.band(wy + 0.023, wy + 0.026, "#b8ac9c")
    p.poly([(0.05, wy + 0.013), (0.085, wy - 0.006), (0.09, wy + 0.032)], "#fbf8f2"); p.line([(0.06, wy + 0.026), (0.07, wy + 0.08)], 0.012, "#fbf8f2"); p.line([(0.075, wy + 0.026), (0.095, wy + 0.074)], 0.012, "#f2ede4")
    p.circle(0.068, wy + 0.013, 0.011, "#f2ede4")
    for (x, y, r) in ((0.07, wy + 0.12, 0.016), (0.09, wy + 0.135, 0.008), (-0.06, wy + 0.17, 0.007)):
        p.soft_overlay(lambda d, P, x=x, y=y, r=r: d.ellipse([*P(x - r, y - r * 0.8), *P(x + r, y + r * 0.8)], fill=(150, 60, 50, 90)), 0.003)
    # striped towel over the right shoulder
    tx = 0.12
    p.rect(tx - 0.035, 0, tx + 0.035, p.y_sh + 0.12, "#f4f0e2", r=0.01)
    for yy in (p.y_sh + 0.02, p.y_sh + 0.06, p.y_sh + 0.10): p.rect(tx - 0.035, yy, tx + 0.035, yy + 0.008, "#2c5cc8")
    p.scratches(at, p.L, 20, (220, 200, 180, 70), 11, (-aw, aw))


def o_archer(p, S):
    IND = "#2348b4"; IND_D = "#16307e"
    p.fill(IND)
    for x in p.around(0.08): p.soft_overlay(lambda d, P, x=x: d.line([P(x, p.y_sh), P(x, p.L)], fill=(10, 20, 70, 70), width=int(0.007 * p.k)), 0.009)
    p.poly([(-0.07, 0), (0.07, 0), (0.0, p.y_sh + 0.07)], WHITE)
    p.line([(-0.07, 0), (0.0, p.y_sh + 0.07)], 0.012, IND_D, caps=False); p.line([(0.07, 0), (0.0, p.y_sh + 0.07)], 0.012, IND_D, caps=False)
    hb = p.y_bot - 0.01
    p.band(hb, p.L, IND_D)
    for row in range(4):   # seigaiha waves
        for x in p.around(0.034, 0.017 * (row % 2)):
            y = hb + 0.018 + row * 0.016
            for rr, col in ((0.017, WHITE), (0.0135, IND_D), (0.0105, WHITE), (0.007, IND_D), (0.0035, WHITE)): p.circle(x, y, rr, col)
    p.band(hb - 0.006, hb, GOLD)
    oy = p.y_sh + 0.20
    p.band(oy, oy + 0.032, GOLD); p.band(oy, oy + 0.004, GOLD_L); p.band(oy + 0.028, oy + 0.032, GOLD_D)
    for x in p.around(0.02): p.rect(x - 0.002, oy + 0.008, x + 0.002, oy + 0.024, "#d08a1c")
    # quiver strap: diagonal leather with brass studs
    A, B = (-0.17, p.y_sh + 0.30), (0.15, 0.0)
    p.line([A, B], 0.034, "#2a160c", caps=False); p.line([A, B], 0.028, "#8a4e24", caps=False)
    p.line([(A[0], A[1] - 0.009), (B[0], B[1] - 0.009)], 0.003, "#c88850", caps=False)
    for t in np.linspace(0.1, 0.9, 6): p.rivet(A[0] + (B[0] - A[0]) * t, A[1] + (B[1] - A[1]) * t, 0.007)


def o_monk(p, S):
    SAF = "#f8a020"; SAF_D = "#d06414"
    p.fill(SAF)
    for x in p.around(0.08): p.soft_overlay(lambda d, P, x=x: d.line([P(x, p.y_sh), P(x, p.L)], fill=(160, 70, 0, 60), width=int(0.007 * p.k)), 0.01)
    # kesa: a darker patchwork drape over the left shoulder, diagonal across the front
    k = [(-0.22, 0), (-0.1, 0), (0.24, p.y_sh + 0.30), (0.24, p.y_sh + 0.42), (-0.22, p.y_sh + 0.16)]
    p.poly(k, SAF_D)
    for t in np.linspace(0.15, 0.85, 5):
        x0 = -0.22 + (0.24 + 0.22) * t; p.line([(x0 - 0.06, p.y_sh * t + 0.02 + (p.y_sh + 0.16) * (1 - t) * 0.6), (x0, p.y_sh + 0.30 * t + 0.14 * (1 - t))], 0.004, "#a84808", caps=False)
    p.line([(-0.22, 0), (0.24, p.y_sh + 0.30)], 0.005, "#ffcc6a", caps=False); p.line([(-0.22, p.y_sh + 0.16), (0.24, p.y_sh + 0.42)], 0.005, "#a84808", caps=False)
    for i in range(23):   # prayer beads
        t = i / 22; x = -0.11 + t * 0.22; y = 0.01 + math.sin(t * math.pi) * (p.y_sh + 0.14)
        p.circle(x, y, 0.0085, "#2a1610"); p.circle(x - 0.003, y - 0.003, 0.0028, "#a08068")
    p.circle(0, p.y_sh + 0.165, 0.014, "#2a1610"); p.line([(0, p.y_sh + 0.18), (0, p.y_sh + 0.23)], 0.006, "#d42a1e")
    p.scratches(p.y_sh, p.L, 30, (255, 220, 150, 70), 13)


def o_porter(p, S):
    BLU = "#2a6ad8"; BLU_D = "#174698"
    p.fill(BLU)
    for x in p.around(0.08): p.soft_overlay(lambda d, P, x=x: d.line([P(x, p.y_sh), P(x, p.L)], fill=(10, 30, 90, 70), width=int(0.007 * p.k)), 0.009)
    # happi coat: white collar band down both front edges, a big white crest disc on the back/side, white checker hem
    for sx in (-1, 1): p.line([(sx * 0.07, 0), (sx * 0.012, p.y_sh + 0.12), (sx * 0.012, p.L)], 0.026, WHITE, caps=False)
    p.rect(-0.012, p.y_sh + 0.12, 0.012, p.L, "#f0e6c8")
    hb = p.y_bot
    for i, x in enumerate(p.around(0.022)):
        for j in range(3):
            if (i + j) % 2 == 0: p.rect(x - 0.011, hb + j * 0.022, x + 0.011, hb + (j + 1) * 0.022, WHITE)
    p.band(hb - 0.004, hb, WHITE)
    cx, cy = 0.13, p.y_sh + 0.10
    p.circle(cx, cy, 0.036, WHITE); p.circle(cx, cy, 0.028, BLU); p.rect(cx - 0.018, cy - 0.004, cx + 0.018, cy + 0.004, WHITE); p.rect(cx - 0.004, cy - 0.018, cx + 0.004, cy + 0.018, WHITE)
    by = p.y_sh + 0.22   # rope belt
    p.band(by, by + 0.026, "#e2c482")
    for x in p.around(0.012): p.line([(x - 0.005, by + 0.002), (x + 0.005, by + 0.024)], 0.0035, "#a8844a", caps=False)
    p.rect(-0.1, by + 0.05, -0.05, by + 0.1, "#3a78e0"); p.line([(-0.1, by + 0.05), (-0.05, by + 0.05)], 0.002, WHITE, caps=False)
    p.scratches(p.y_sh, p.L, 30, (160, 200, 255, 70), 17)


OUTFITS = dict(ashigaru=o_ashigaru, general=o_general, lord=o_lord, cook=o_cook, archer=o_archer, monk=o_monk, porter=o_porter)


# ======================================================================================== heads + faces
HEAD_PPM = 2400
CREAM = hx("#f7e8dc")


class HeadCanvas:
    """square-ish canvas around the head (metres, x right, y DOWN, origin = head centre)"""
    def __init__(self, W, H, pad=0.08):
        self.W, self.H = W, H; self.x0 = -W / 2 - pad; self.y0 = -H / 2 - pad - 0.06; self.w = W + 2 * pad; self.h = H + 2 * pad + 0.06
        self.k = HEAD_PPM * SS
        self.im = Image.new("RGBA", (int(self.w * self.k), int(self.h * self.k)), (0, 0, 0, 0)); self.d = ImageDraw.Draw(self.im)
    def P(self, x, y): return ((x - self.x0) * self.k, (y - self.y0) * self.k)
    def poly(self, pts, col): self.d.polygon([self.P(*q) for q in pts], fill=hx(col))
    def circle(self, x, y, r, col, ry=None):
        ry = r if ry is None else ry; X, Y = self.P(x, y); self.d.ellipse([X - r * self.k, Y - ry * self.k, X + r * self.k, Y + ry * self.k], fill=hx(col))
    def line(self, pts, w, col, caps=True):
        q = [self.P(*p) for p in pts]; self.d.line(q, fill=hx(col), width=max(1, int(w * self.k)), joint="curve")
        if caps:
            for X, Y in (q[0], q[-1]): self.d.ellipse([X - w * self.k / 2, Y - w * self.k / 2, X + w * self.k / 2, Y + w * self.k / 2], fill=hx(col))
    def lens(self, x0, x1, y, up, down, col, n=40):
        """filled crescent/lens between two arcs from (x0,y) to (x1,y): top arc bulges up by `up`, bottom by `down` (negative = up)"""
        top = [(x0 + (x1 - x0) * t, y - up * math.sin(math.pi * t)) for t in np.linspace(0, 1, n)]
        bot = [(x0 + (x1 - x0) * t, y - down * math.sin(math.pi * t)) for t in np.linspace(1, 0, n)]
        self.poly(top + bot, col)
    def save(self, path, scale_down=True):
        im = self.im.resize((int(self.w * HEAD_PPM), int(self.h * HEAD_PPM)), Image.LANCZOS); im.save(path); return im


def head_outline(W, H, n=180):
    """near-round head: a touch wider across the brow than the chin, a very soft flattening at the top"""
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n; c, s = math.cos(t), math.sin(t)   # s<0 = top (y down)
        e = 2.08   # nearly a circle
        x = math.copysign(abs(c) ** (2 / e), c) * W / 2; y = math.copysign(abs(s) ** (2 / e), s) * H / 2
        x *= 1.0 + 0.03 * (-s) - 0.035 * max(0, s) ** 2
        pts.append((x, y))
    return pts


def head(name, S):
    W, H = S["head"]; hc = HeadCanvas(W, H); out = head_outline(W, H); s_ = W / 0.56
    ink = W * 0.036
    m = Image.new("L", hc.im.size, 0); ImageDraw.Draw(m).polygon([hc.P(*q) for q in out], fill=255)
    a = np.array(m) > 127
    dist_out = nd.distance_transform_edt(~a); dist_in = nd.distance_transform_edt(a)
    r = ink * hc.k / 2
    arr = np.zeros(a.shape + (4,), np.uint8)
    arr[a] = CREAM
    hair = S.get("hair", "topknot")
    # hair cap: the ink rim thickens over the crown (black hair behind the face, seen as a thicker outline on top)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    X = xx / hc.k + hc.x0; Y = yy / hc.k + hc.y0
    ang = np.arctan2(Y, X)   # -pi/2 = straight up
    cap = np.zeros_like(a)
    if hair in ("topknot", "bun", "short"):
        top_w = {"topknot": 0.012, "bun": 0.03, "short": 0.05}[hair] * W / 0.56
        prof = np.clip(np.cos(ang + math.pi / 2), 0, 1) ** 2.0 * top_w * hc.k   # thickest at the crown, fading to nothing at the ears
        cap = a & (dist_in < r * 2 + prof) & (prof > 0.5)
    # p173 (user: hard line around the neck): the rim thins toward the chin, where the head sits on the body
    r_eff = r * (1.0 - 0.55 * np.clip(Y / (H / 2), 0, 1) ** 1.6)
    ring = (~a & (dist_out <= r_eff)) | (a & (dist_in <= r_eff))
    arr[ring] = INK; arr[cap] = INK
    hc.im = Image.fromarray(arr, "RGBA"); hc.d = ImageDraw.Draw(hc.im)
    # p171: short hair = a dark cap clipped INSIDE the head (no corners poking out), a ragged fringe of soft points across the
    # brow, longer at the temples (sideburns), one cool sheen streak. Topknot/bun keep small temple locks.
    if hair == "short":
        xs = X / (W / 2)
        saw = np.abs(((X / (W / 7.0)) % 1.0) - 0.5) * 2          # 0 at a spike tip, 1 between spikes
        yh = -0.150 * s_ + 0.05 * s_ * np.clip(np.abs(xs), 0, 1) ** 4 + 0.020 * s_ * (1 - saw) ** 1.6
        hm = a & (Y < yh)
        hm = nd.binary_opening(hm, iterations=2) & ~ring
        arr[hm] = (42, 40, 48, 255)
        streak = hm & (np.abs((Y + 0.215 * s_) - 0.10 * s_ * xs ** 2 + 0.03 * s_ * xs) < 0.006 * s_) & (xs > -0.55) & (xs < 0.15)
        arr[streak] = (112, 108, 124, 255)
        hc.im = Image.fromarray(arr, "RGBA"); hc.d = ImageDraw.Draw(hc.im)
    if hair in ("topknot", "bun"):   # temple locks: a dark spike rising from the rim at eye level, pointing up and in
        for sx in (-1, 1):
            xb = sx * W * 0.495; yb = -H * 0.02
            spike = [(xb + sx * ink * 0.4, yb + 0.03 * s_), (xb - sx * W * 0.035, yb + 0.02 * s_), (xb - sx * W * 0.10, yb - 0.115 * s_), (xb + sx * ink * 0.2, yb - 0.06 * s_)]
            hc.poly(spike, "#2a2830"); hc.line([spike[1], spike[2]], 0.007, "#77737f", caps=False)
            hc.poly([(xb - sx * W * 0.01, yb - 0.01 * s_), (xb - sx * W * 0.045, yb - 0.02 * s_), (xb - sx * W * 0.035, yb - 0.06 * s_)], "#3e3b46")
    # pale moon/sky rim sheen on the right edge just inside the ink (his heads show a faint cool line there) is left to the lighting
    im = hc.im
    alpha = (np.array(im)[..., 3] > 127)
    big = Image.fromarray(np.array(im)).resize((int(hc.w * HEAD_PPM), int(hc.h * HEAD_PPM)), Image.LANCZOS)
    big.save(os.path.join(OUT, f"{name}_head.png"))
    # inflation height: a gentle pillow (flat-ish centre), 0 at the silhouette
    al = np.array(big)[..., 3] > 127; d = nd.distance_transform_edt(al); R = 0.5 * min(W, H) * HEAD_PPM
    h = np.clip(d / (R * 0.55), 0, 1); h = np.sin(h * math.pi / 2) ** 0.8; h = nd.gaussian_filter(h, 2)
    Image.fromarray((h * 65535).astype(np.uint16)).save(os.path.join(OUT, f"{name}_head_h.png"))
    return dict(png=f"{name}_head.png", h=f"{name}_head_h.png", x0=hc.x0, y0=hc.y0, w=hc.w, hgt=hc.h)


EXPR = ("calm", "neutral", "happy", "talk", "surprised", "angry", "sad", "scared", "smug", "blink")


def face(name, S, expr):
    W, H = S["head"]; hc = HeadCanvas(W, H); s = W / 0.56
    ex, ey = 0.092 * s, 0.022 * s
    BR = 0.032 * s   # brow thickness
    def brow(cx, tilt=0.0, dy=0.0, arch=0.012, L=0.10):
        x0, x1 = cx - L * s / 2, cx + L * s / 2; y = ey - 0.075 * s + dy * s
        n = 30; top = []; bot = []
        for t in np.linspace(0, 1, n):
            x = x0 + (x1 - x0) * t; yy = y - arch * s * math.sin(math.pi * t) + tilt * s * (t - 0.5)
            th = BR * (0.55 + 0.45 * math.sin(math.pi * min(1, max(0, t * 1.1 - 0.05))))
            top.append((x, yy - th / 2)); bot.append((x, yy + th / 2))
        hc.poly(top + bot[::-1], INK)
    def slit(cx, L=0.085, dy=0.0, th=0.022):
        hc.line([(cx - L * s / 2, ey + dy * s), (cx + L * s / 2, ey + dy * s)], th * s, INK)
    def ring(cx, r=0.052, pup=0.021, pdx=0.004, pdy=0.0, open_=1.0):
        hc.circle(cx, ey, r * s, INK, ry=r * s * open_); hc.circle(cx, ey, (r - 0.014) * s, WHITE, ry=(r - 0.014) * s * open_)
        hc.circle(cx + pdx * s, ey + pdy * s, pup * s, INK, ry=pup * s * min(1, open_ * 1.3))
        hc.circle(cx + pdx * s - pup * s * 0.35, ey + pdy * s - pup * s * 0.35, pup * s * 0.3, WHITE)
    def arc_eye(cx, up=True, L=0.09):
        pts = [(cx + L * s * (t - 0.5), ey + (-1 if up else 1) * 0.026 * s * math.sin(math.pi * t) + (0.012 * s if up else -0.004 * s)) for t in np.linspace(0, 1, 24)]
        hc.line(pts, 0.022 * s, INK)
    my = 0.15 * s
    def smile(w=0.075, d=0.03, open_=0.0):
        hc.lens(-w * s / 2, w * s / 2, my - 0.006 * s, -0.004 * s, -(d + open_) * s, INK)
    def o_mouth(rw=0.02, rh=0.024, y=0.0): hc.circle(0, my + y * s, rw * s, INK, ry=rh * s)
    def frown(w=0.07, d=0.022): hc.lens(-w * s / 2, w * s / 2, my + 0.01 * s, d * s, d * s * 0.35, INK)
    def flat(w=0.06): hc.line([(-w * s / 2, my), (w * s / 2, my)], 0.016 * s, INK)
    if expr == "calm":       brow(-ex); brow(ex); slit(-ex); slit(ex); smile(0.07, 0.022)
    elif expr == "neutral":  brow(-ex, arch=0.006); brow(ex, arch=0.006); ring(-ex); ring(ex); o_mouth(0.014, 0.016)
    elif expr == "talk":     brow(-ex, dy=-0.01); brow(ex, dy=-0.01); ring(-ex); ring(ex); o_mouth(0.024, 0.03)
    elif expr == "happy":    brow(-ex, dy=-0.015, arch=0.018); brow(ex, dy=-0.015, arch=0.018); arc_eye(-ex); arc_eye(ex); smile(0.11, 0.035, open_=0.03)
    elif expr == "surprised": brow(-ex, dy=-0.03, arch=0.02); brow(ex, dy=-0.03, arch=0.02); ring(-ex, 0.056, 0.012, 0); ring(ex, 0.056, 0.012, 0); o_mouth(0.022, 0.032, 0.01)
    elif expr == "angry":    brow(-ex, tilt=0.05, dy=0.012, arch=0.0); brow(ex, tilt=-0.05, dy=0.012, arch=0.0); ring(-ex, 0.048, 0.022, 0.0, 0.004, 0.85); ring(ex, 0.048, 0.022, 0.0, 0.004, 0.85); frown(0.08, 0.02)
    elif expr == "sad":      brow(-ex, tilt=-0.045, dy=-0.005); brow(ex, tilt=0.045, dy=-0.005); ring(-ex, 0.05, 0.02, 0, 0.012); ring(ex, 0.05, 0.02, 0, 0.012); frown(0.06, 0.016)
    elif expr == "scared":
        brow(-ex, tilt=-0.05, dy=-0.02); brow(ex, tilt=0.05, dy=-0.02); ring(-ex, 0.056, 0.01, 0, 0.005); ring(ex, 0.056, 0.01, 0, 0.005)
        hc.line([(-0.045 * s + i * 0.018 * s, my + (0.008 if i % 2 else -0.008) * s) for i in range(6)], 0.012 * s, INK)
        dx, dy_ = 0.19 * s, -0.12 * s   # sweat drop: pale blue with a grey rim
        drop = [(dx + 0.032 * s * math.sin(t) * (1 - 0.5 * (1 - math.cos(t)) / 2) * (0.3 + 0.7 * (1 - math.cos(t)) / 2) ** 0.5, dy_ - 0.04 * s * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 50)]
        hc.poly(drop, "#7a8a9a"); hc.poly([(dx + (x - dx) * 0.82, dy_ + (y - dy_) * 0.82 + 0.004 * s) for x, y in drop], "#c4e4f6")
        hc.circle(dx - 0.008 * s, dy_ + 0.005 * s, 0.006 * s, WHITE)
    elif expr == "smug":     brow(-ex, dy=0.01, arch=0.004); brow(ex, dy=-0.012, arch=0.02); slit(-ex, dy=0.004); slit(ex, dy=0.004); hc.lens(-0.02 * s, 0.05 * s, my, 0.0, -0.02 * s, INK)
    elif expr == "blink":    brow(-ex); brow(ex); arc_eye(-ex, up=False); arc_eye(ex, up=False); o_mouth(0.014, 0.016)
    if S.get("mustache"):   # handlebar: two thick curved strokes from under the nose sweeping out and up at the tips
        for sx in (-1, 1):
            top = []; bot = []
            for t in np.linspace(0, 1, 30):
                x = sx * (0.008 + 0.085 * t) * s; yc = my - 0.052 * s + 0.012 * s * math.sin(math.pi * t) - 0.02 * s * t ** 3
                th = 0.024 * s * math.sin(math.pi * (0.15 + 0.85 * t)) ** 0.7 + 0.002 * s
                top.append((x, yc - th / 2)); bot.append((x, yc + th / 2))
            hc.poly(top + bot[::-1], INK)
    if S.get("hat") == "hachimaki":   # p171: a cloth headband that wraps the head (bows down at the front), soft fold shading, knot + tails at the side
        def band_y(x, top=True):
            u = np.clip(x / (W / 2), -1, 1); bow = 0.018 * s * (1 - u * u)
            return (-0.205 * s if top else -0.158 * s) + bow - 0.006 * s * u
        xs_ = np.linspace(-W / 2 - 0.02, W / 2 + 0.02, 60)
        top = [(x, band_y(x)) for x in xs_]; bot = [(x, band_y(x, False)) for x in xs_]
        lay = HeadCanvas(W, H)
        lay.poly(top + bot[::-1], INK)
        th = 0.0075 * s
        lay.poly([(x, y + th) for x, y in top] + [(x, y - th) for x, y in bot[::-1]], "#f6f4ee")
        lay.poly([(x, y - th - 0.012 * s) for x, y in bot] + [(x, y - th) for x, y in bot[::-1]], "#d9d6ce")   # soft fold shadow along the lower edge
        for fx in (-0.30, -0.08, 0.16):   # a few cloth creases
            x = fx * W; lay.line([(x, band_y(x) + th * 1.6), (x + 0.025 * s, band_y(x + 0.025 * s, False) - th * 1.4)], 0.004 * s, "#c9c5bc", caps=False)
        hm = Image.new("L", hc.im.size, 0); ImageDraw.Draw(hm).polygon([hc.P(*q) for q in head_outline(W * 0.985, H * 0.985)], fill=255)
        la = np.array(lay.im); la[..., 3] = np.minimum(la[..., 3], np.array(hm)); hc.im.alpha_composite(Image.fromarray(la)); hc.d = ImageDraw.Draw(hc.im)
        # knot on the right temple + two short tails flicking out past the rim
        kx, ky = W * 0.46, (band_y(W * 0.46) + band_y(W * 0.46, False)) / 2
        for tail in ([(kx, ky - 0.012 * s), (kx + 0.07 * s, ky - 0.075 * s), (kx + 0.11 * s, ky - 0.04 * s), (kx + 0.015 * s, ky + 0.008 * s)],
                     [(kx, ky + 0.0 * s), (kx + 0.10 * s, ky + 0.022 * s), (kx + 0.078 * s, ky + 0.068 * s), (kx - 0.006 * s, ky + 0.02 * s)]):
            c_ = (sum(p[0] for p in tail) / 4, sum(p[1] for p in tail) / 4)
            hc.poly(tail, INK); hc.poly([(c_[0] + (x - c_[0]) * 0.72, c_[1] + (y - c_[1]) * 0.62) for x, y in tail], "#f2efe8")
        hc.circle(kx, ky, 0.03 * s, INK, ry=0.026 * s); hc.circle(kx - 0.002 * s, ky - 0.001 * s, 0.021 * s, "#f6f4ee", ry=0.017 * s)
        hc.line([(kx - 0.012 * s, ky + 0.008 * s), (kx + 0.01 * s, ky - 0.006 * s)], 0.004 * s, "#c9c5bc", caps=False)
    hc.save(os.path.join(OUT, f"{name}_face_{expr}.png"))
    return f"{name}_face_{expr}.png"


def build(names=None):
    meta = {}
    for name, S in C2.CAST.items():
        if names and name not in names: continue
        p = Panel(S); OUTFITS[S["outfit"]](p, S); body = p.finish(name, seed=hash(name) % 1000)
        hd = head(name, S); faces = {e: face(name, S, e) for e in EXPR}
        meta[name] = dict(body=body, head=hd, faces=faces, tex_wh=(p.W, p.Hp), C=p.C, L=p.L)
        print("painted", name, p.W, p.Hp)
    path = os.path.join(OUT, "meta.json"); old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(meta); json.dump(old, open(path, "w"), indent=1)


if __name__ == "__main__":
    build(sys.argv[1:] or None)
