"""2D character painter (his style: every person is a flat picture painted to look a little round).
 - bodies: a hand-drawn silhouette per character (not one rigid pill), the saturated clothing designs from paint2 bent along
   the body's curve (bands sag a touch, patterns squeeze toward the edges), painted shading (light from the upper left,
   a soft dark side, one white shine line)
 - every part sits on a BLACK BACKING LAYER that is a little bigger and shifted down-right, so the ink outline is uneven
   (thin on the lit side, thick on the shadow side), like a sticker on a black sticker
 - heads: warmer cream, glossier (soft top-left sheen + a crisp highlight arc), same backing
 - hats / topknots / buns: painted flat too
Output kit2/flat2/<char>_<part>.png + parts.json (rects in character space: metres, x right, z up, feet at 0).
python kit2/flat_paint.py [names...]"""
import os, sys, math, json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as nd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cast2 as C2
import paint2 as P2
OUT = os.path.join(HERE, "flat2"); os.makedirs(OUT, exist_ok=True)
PPM = 1600                     # px per metre for the flat parts
INK = (20, 15, 24)
OUTLINE = 0.0085               # backing layer grows this much (m) ...
SHIFT = (0.0055, 0.0065)       # ... and shifts this much right/down (m): thin ink upper-left, thick lower-right


def catmull(pts, n=12):
    P = [pts[-1]] + list(pts) + [pts[0], pts[1]]; out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    return out


# p171 (user): bodies shorter and ROUND, no straight lines anywhere. Each body is a soft egg/bean: a superellipse
# (p = roundness, 2 = ellipse) whose widest point sits lower (egg > 0) or higher (egg < 0), drawn by hand (slow wobble).
FLAT_H = 0.88                  # p171b (user: p171 too round; the chef's shape was the best of them): a little taller again
SHAPES = {   # p roundness (2 = ellipse, higher = fuller sides, still all curves), egg, width factor, bean. All built off the chef's barrel.
    "pill":   (2.70, 0.06, 1.00, 0.006),
    "bell":   (2.60, 0.13, 1.04, -0.006),
    "barrel": (2.80, 0.04, 1.05, 0.004),
    "slim":   (2.65, 0.06, 0.97, 0.008),
    "stub":   (2.80, 0.05, 1.06, -0.004),
    "broad":  (2.90, -0.04, 1.07, 0.003),
}
BODY = {"taro": "pill", "kenji": "bell", "goro": "barrel", "yumi": "slim", "bonsho": "bell", "hachi": "stub", "takeda": "broad"}


def outline_pts(name, S, n=120):
    p, egg, wf, bean = SHAPES[BODY[name]]
    hw = S["R"] * wf; H = S["H"] * FLAT_H; rng = np.random.default_rng(abs(hash(name)) % 9999)
    ph = rng.uniform(0, 6.28, 4)
    def half(v, side):
        yy = 2 * v - 1; yy = yy - egg * (1 - yy * yy)
        w = (1 - min(1.0, abs(yy)) ** p) ** (1 / p)
        wob = 1 + 0.018 * math.sin(v * 5.0 + ph[side]) + 0.010 * math.sin(v * 11.0 + ph[side + 2])   # hand-drawn, not ruler-perfect
        return w * hw * wob
    vs = [0.5 - 0.5 * math.cos(math.pi * i / n) for i in range(n + 1)]   # denser at the round top and bottom
    right = [(half(v, 0) + bean * math.sin(math.pi * v), v * H) for v in vs]
    left = [(-half(v, 1) + bean * math.sin(math.pi * v), v * H) for v in vs[::-1]]
    return right + left, hw, H


class Can:
    """canvas in metres: x right, y down; origin given by x0, y0"""
    def __init__(self, x0, y0, w, h):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h; self.W, self.H = int(round(w * PPM)), int(round(h * PPM))
    def P(self, x, y): return ((x - self.x0) * PPM, (y - self.y0) * PPM)
    def mask(self, pts):
        m = Image.new("L", (self.W * 2, self.H * 2), 0); ImageDraw.Draw(m).polygon([(a * 2, b * 2) for a, b in (self.P(*p) for p in pts)], fill=255)
        return np.asarray(m.resize((self.W, self.H), Image.LANCZOS), float) / 255


def backing(alpha, rng_seed=0, shift=None, thin_k=0.38):
    """black layer: the part's silhouette grown by OUTLINE and shifted by SHIFT, with a little wobble in thickness"""
    a = alpha > 0.5
    grow = nd.distance_transform_edt(~a) <= OUTLINE * PPM
    rng = np.random.default_rng(rng_seed)
    wob = nd.gaussian_filter(rng.normal(0, 1, a.shape), 18); wob = wob / (np.abs(wob).max() + 1e-6)
    grow2 = nd.distance_transform_edt(~a) <= (OUTLINE * PPM) * (1 + 0.35 * wob)
    sh_ = SHIFT if shift is None else shift; sx, sy = int(round(sh_[0] * PPM)), int(round(sh_[1] * PPM))
    sh = np.roll(np.roll(grow2, sy, 0), sx, 1)
    thin = nd.distance_transform_edt(~a) <= OUTLINE * PPM * thin_k          # never thinner than this on the lit side
    b = (sh | thin).astype(float)
    return nd.gaussian_filter(b, 0.7)


def compose(rgb, alpha, back):
    """sticker (rgb, alpha) over its black backing -> RGBA uint8"""
    A = np.clip(alpha, 0, 1)[..., None]; Bk = np.clip(back, 0, 1)[..., None]
    out_a = A + Bk * (1 - A)
    col = (rgb * A + np.array(INK, float) * Bk * (1 - A)) / np.maximum(out_a, 1e-6)
    return np.dstack([col, out_a[..., 0] * 255]).clip(0, 255).astype(np.uint8)


def normal_map(alpha, path, rad, depth=1.0, soft=2.0):
    """p171/p172: the flat picture's shading normals: a smooth bump made by blurring its silhouette (no medial-axis creases,
    which showed as a hard line under the heads in p171d). Edges tilt out, the middle faces the lens. Tangent space, OpenGL."""
    m = (alpha > 0.5).astype(float); sig = max(1.0, rad * 0.5)
    h = nd.gaussian_filter(m, sig) * (3.0 * sig * depth)
    gy, gx = np.gradient(h)
    n = np.dstack([-gx, gy, np.ones_like(h)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    rgb = ((n * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(rgb, "RGB").save(path)


def stroke(c, pts, w):
    """soft mask of a drawn line (metres)"""
    m = Image.new("L", (c.W * 2, c.H * 2), 0); ImageDraw.Draw(m).line([(a * 2, b * 2) for a, b in (c.P(*p) for p in pts)], fill=255, width=max(1, int(w * PPM * 2)), joint="curve")
    return np.asarray(m.resize((c.W, c.H), Image.LANCZOS), float) / 255


def pad_box(x0, y0, x1, y1, m=0.03): return x0 - m, y0 - m, (x1 - x0) + 2 * m, (y1 - y0) + 2 * m


# ===================================================================================== body
def body(name, S):
    pts, hw, H = outline_pts(name, S)
    xs = [p[0] for p in pts]; c = Can(*pad_box(min(xs), 0, max(xs), H))
    m = c.mask(pts); inside = m > 0.5
    tex = np.asarray(Image.open(os.path.join(P2.OUT, f"{name}_body.png")).convert("RGB"), float)
    pan = P2.Panel(S); C, L = pan.C, pan.L; tp = C2.PPM
    Y, X = np.mgrid[0:c.H, 0:c.W]; xm = X / PPM + c.x0; ym = Y / PPM + c.y0
    # per row: centre + half width of the silhouette
    rows = inside.any(1); left = np.where(rows, inside.argmax(1), 0); right = np.where(rows, c.W - 1 - inside[:, ::-1].argmax(1), 0)
    cx = ((left + right) / 2)[:, None]; hwr = np.maximum((right - left) / 2, 1)[:, None]
    s = np.clip((X - cx) / hwr, -0.999, 0.999)
    t = np.clip(ym / H, 0, 1)
    u_m = np.arcsin(s) / (math.pi / 2) * C / 4                    # round body: the pattern squeezes toward the sides
    sag = float(S.get("sag", 0.012))
    y_end = min(L * 0.95, pan.y_bot + 0.075)
    y_st = pan.y_sh + 0.004
    y_m = y_st + t * (y_end - y_st) - sag * np.sqrt(1 - s * s)   # bands sag in the middle: the lines curve like they wrap
    tx = (u_m + C / 2) * tp; ty = y_m * tp
    rgb = np.dstack([nd.map_coordinates(tex[..., k], [ty, tx], order=1, mode="nearest") for k in range(3)])
    # painted shading: light from the upper left
    edge_r = np.clip((s - 0.25) / 0.75, 0, 1) ** 1.5
    edge_l = np.clip((-s - 0.55) / 0.45, 0, 1) ** 2
    bot = np.clip((t - 0.78) / 0.22, 0, 1) ** 1.6
    k = 1.0 - 0.06 * (edge_r + np.clip((-s - 0.25) / 0.75, 0, 1) ** 1.5) - 0.08 * bot   # p172: symmetric soft rim only; the direction comes from the live fire light
    rgb = rgb * k[..., None]
    # one white shine line on the right, following the body curve, fading at top and bottom
    line = np.exp(-((s - 0.66) / 0.035) ** 2) * np.clip(np.sin(np.clip((t - 0.06) / 0.86, 0, 1) * math.pi), 0, 1) ** 0.7 * 0.62
    soft = 0.0
    rgb = rgb + (255 - rgb) * (line + soft)[..., None]
    rgb = nd.gaussian_filter(rgb, (0.5, 0.5, 0))
    back = backing(m, abs(hash(name)) % 99)
    im = compose(rgb, m, back)
    Image.fromarray(im, "RGBA").save(os.path.join(OUT, f"{name}_body.png"))
    normal_map(im[..., 3] / 255.0, os.path.join(OUT, f"{name}_body_n.png"), rad=hw * PPM * 0.95)
    return dict(png=f"{name}_body.png", x0=c.x0, y0=c.y0, w=c.w, h=c.h)


# ===================================================================================== head
def head(name, S):
    src = np.asarray(Image.open(os.path.join(P2.OUT, f"{name}_head.png")).convert("RGBA"), float)
    hd = json.load(open(os.path.join(P2.OUT, "meta.json")))[name]["head"]
    k = PPM / P2.HEAD_PPM
    im = Image.fromarray(src.astype(np.uint8), "RGBA").resize((int(round(src.shape[1] * k)), int(round(src.shape[0] * k))), Image.LANCZOS)
    a = np.asarray(im, float); rgb = a[..., :3]; al = a[..., 3] / 255
    filled = nd.binary_fill_holes(al > 0.5)
    cream = (al > 0.8) & (rgb.sum(-1) > 450)
    ys, xs = np.where(filled); cy, cx = ys.mean(), xs.mean(); R = (np.ptp(xs) + np.ptp(ys)) / 4
    Y, X = np.mgrid[0:al.shape[0], 0:al.shape[1]]; dx, dy = (X - cx) / R, (Y - cy) / R
    din = nd.distance_transform_edt(filled) / R
    # warmer, richer cream: light top, a peach blush toward the chin, a gentle shadow band inside the lower-right rim
    top = np.array([252, 243, 233.0]); low = np.array([240, 214, 198.0])
    g = np.clip((dy + 0.9) / 1.8, 0, 1)[..., None]
    base = top * (1 - g) + low * g
    edge = np.clip(1 - din / 0.22, 0, 1) ** 1.5 * 0.5   # p172: symmetric; the fire light gives the direction live
    shade = (1 - 0.16 * edge)[..., None]
    new = base * shade
    # gloss: a soft sheen upper left + a crisp highlight arc just inside the upper-left rim
    sheen = np.exp(-((dx / 0.45) ** 2 + ((dy + 0.50) / 0.20) ** 2)) * 0.25   # a faint top sheen (sky), not a side light
    ang = np.arctan2(dy, dx)
    arc = ((din > 0.045) & (din < 0.075) & (ang < -1.2) & (ang > -1.95)).astype(float) * 0.5
    arc = nd.gaussian_filter(arc, 1.2) * 1.0
    new = new + (255 - new) * np.maximum(sheen, arc)[..., None]
    out = rgb.copy(); out[cream] = new[cream]
    # transition pixels (anti-aliased cream/ink edges) keep their mix: re-blend by cream-ness
    back = backing(al, abs(hash(name)) % 77 + 5, shift=(0.0045, -0.002), thin_k=0.2)   # p173: no thick black lip under the chin (the neck line)
    res = compose(out, al, back)
    # pad: the shifted backing needs room
    Image.fromarray(res, "RGBA").save(os.path.join(OUT, f"{name}_head.png"))
    normal_map(res[..., 3] / 255.0, os.path.join(OUT, f"{name}_head_n.png"), rad=R * 0.9)
    return dict(png=f"{name}_head.png", x0=hd["x0"], y0=hd["y0"], w=im.size[0] / PPM, h=im.size[1] / PPM)


def faces(name, S):
    hd = json.load(open(os.path.join(P2.OUT, "meta.json")))[name]
    out = {}
    for e, png in hd["faces"].items():
        im = Image.open(os.path.join(P2.OUT, png)).convert("RGBA"); k = PPM / P2.HEAD_PPM
        im.resize((int(round(im.size[0] * k)), int(round(im.size[1] * k))), Image.LANCZOS).save(os.path.join(OUT, f"{name}_face_{e}.png"))
        out[e] = f"{name}_face_{e}.png"
    return out


# ===================================================================================== hats & hair pieces (painted flat)
def _part(name, part, c, layers, seed=1):
    """layers: list of (pts|callable, fill rgb or fn) drawn into rgb + alpha; then backing + save"""
    rgb = np.zeros((c.H, c.W, 3)); al = np.zeros((c.H, c.W))
    for pts, fill in layers:
        m = c.mask(pts) if not callable(pts) else pts(c)
        col = fill(c) if callable(fill) else np.broadcast_to(np.array(fill, float), rgb.shape)
        rgb = rgb * (1 - m[..., None]) + col * m[..., None]; al = np.maximum(al, m)
    back = backing(al, seed); im = compose(rgb, al, back)
    Image.fromarray(im, "RGBA").save(os.path.join(OUT, f"{name}_{part}.png"))
    ys, xs = np.where(al > 0.5); rad = 0.5 * min(np.ptp(ys) + 1, np.ptp(xs) + 1) if len(ys) else 10
    normal_map(im[..., 3] / 255.0, os.path.join(OUT, f"{name}_{part}_n.png"), rad=rad * 0.9)
    return dict(png=f"{name}_{part}.png", x0=c.x0, y0=c.y0, w=c.w, h=c.h)


def grad_fill(c, x0, y0, x1, y1, ca, cb, hl=None):
    Y, X = np.mgrid[0:c.H, 0:c.W]; xm = X / PPM + c.x0; ym = Y / PPM + c.y0
    t = np.clip(((xm - x0) * (x1 - x0) + (ym - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2 + 1e-9), 0, 1)[..., None]
    col = np.array(ca, float) * (1 - t) + np.array(cb, float) * t
    if hl:
        hx, hy, rx, ry, a = hl
        g = np.exp(-(((xm - hx) / rx) ** 2 + ((ym - hy) / ry) ** 2))[..., None] * a; col = col + (255 - col) * g
    return col


def flat(col): return lambda c_: np.broadcast_to(np.array(col, float), (c_.H, c_.W, 3)).copy()


# ===================================================================================== hat / prop paint kit
# p171b (user, with his helmet as the bar): hats and props are flat pictures but PAINTED IN DETAIL: a warm near-black (or
# own-colour) base with soft broad sheen panels and faint reflective streaks (low contrast), and small crisp accents that carry
# all the contrast: cream metal bars with a groove and a bright core, rows of little studs, a gold mon with a highlight.
def XY(c):
    Y, X = np.mgrid[0:c.H, 0:c.W]; return X / PPM + c.x0, Y / PPM + c.y0


def blur(m, sig_m): return nd.gaussian_filter(m, max(0.3, sig_m * PPM))


def lacquer(base, x0, x1, y0, y1, lift=0.35, drop=0.30, seed=0):
    """paint fill: base colour lit from the upper left (lighter top + left-centre, darker right edge + bottom), faint grain"""
    def f(c_):
        xm, ym = XY(c_); u = np.clip((xm - x0) / (x1 - x0), 0, 1); v = np.clip((ym - y0) / (y1 - y0), 0, 1)
        k = 1 + lift * (1 - v) ** 1.5 * 0.6 + lift * 0.4 * np.exp(-((u - 0.36) / 0.22) ** 2) - drop * u ** 3 - drop * 0.6 * v ** 2
        g = nd.gaussian_filter(np.random.default_rng(seed).normal(0, 1, k.shape), 1.2) * 0.025
        return np.clip(np.array(base, float) * (k + g)[..., None], 0, 255)
    return f


def soft_poly(pts, sig=0.006, k=1.0): return lambda c_: blur(c_.mask(catmull(pts, 6)), sig) * k


def soft_lines(segs, w, sig, k): return lambda c_: np.clip(blur(sum(stroke(c_, sg, w) for sg in segs), sig), 0, 1) * k


def rounded(c, pts, w):
    m = stroke(c, pts, w)
    for (x, y) in (pts[0], pts[-1]):
        m = np.maximum(m, c.mask([(x + math.cos(a_) * w / 2, y + math.sin(a_) * w / 2) for a_ in np.linspace(0, 2 * math.pi, 20, endpoint=False)]))
    return m


def metal_bar(pts, th, clip=None, light=(240, 230, 206), dark=(170, 154, 130)):
    """his cream metal bar: thin dark edge, cream body shaded top->bottom, a dark groove through the middle (reads as two
    rods), a bright soft core in the upper rod"""
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts]); o = np.argsort(xs)
    def ycen(xm): return np.interp(xm, xs[o], ys[o])
    def cm(m): return (lambda c_: m(c_) * (clip(c_) if clip else 1))
    def fill(c_):
        xm, ym = XY(c_); v = np.clip((ym - ycen(xm)) / th + 0.5, 0, 1)[..., None]
        return np.array(light, float) * (1 - v) + np.array(dark, float) * v
    up = [(x, y - th * 0.24) for x, y in pts]; dn = [(x, y + th * 0.04) for x, y in pts[1:-1]] ; dn = [(pts[0][0] - th * 0.6, pts[0][1] + th * 0.04)] + dn + [(pts[-1][0] + th * 0.6, pts[-1][1] + th * 0.04)]
    return [(cm(lambda c_: rounded(c_, pts, th + 0.006)), flat((22, 18, 24))),
            (cm(lambda c_: rounded(c_, pts, th)), fill),
            (cm(lambda c_: blur(rounded(c_, dn, th * 0.17), th * 0.02)), flat((46, 38, 40))),   # the groove runs right through the rounded ends (two rods)
            (cm(lambda c_: blur(stroke(c_, up[3:-3], th * 0.2), th * 0.06) * 0.95), flat((255, 250, 236)))]


def studs(centres, r, col=(118, 110, 116), hl=(214, 208, 204), clip=None):
    """a row of small soft studs: shadow below-right, muted disc, a pin highlight upper-left (low contrast like his)"""
    def disc(c_, dx=0.0, dy=0.0, rr=r):
        return np.clip(sum(c_.mask([(x + dx + math.cos(a_) * rr, y + dy + math.sin(a_) * rr) for a_ in np.linspace(0, 2 * math.pi, 14, endpoint=False)]) for x, y in centres), 0, 1)
    cl = (lambda c_: clip(c_)) if clip else (lambda c_: 1)
    return [(lambda c_: blur(disc(c_, r * 0.35, r * 0.45), r * 0.3) * 0.7 * cl(c_), flat((10, 8, 12))),
            (lambda c_: disc(c_) * cl(c_), flat(col)),
            (lambda c_: blur(disc(c_, -r * 0.3, -r * 0.3, r * 0.38), r * 0.15) * cl(c_), flat(hl))]


def mon(cx, cy, R):
    """gold family crest: gold disc shaded top-left -> bottom-right, dark ring, three dark dots, a highlight arc"""
    circ = lambda rr, dx=0, dy=0: [(cx + dx + math.cos(a_) * rr, cy + dy + math.sin(a_) * rr * 0.62) for a_ in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    def gold(c_):
        xm, ym = XY(c_); t = np.clip(((xm - cx + R) + (ym - cy + R)) / (4 * R), 0, 1)[..., None]
        return np.array((255, 214, 110), float) * (1 - t) + np.array((190, 124, 34), float) * t
    dots = lambda c_: np.clip(sum(c_.mask(circ(R * 0.24, math.cos(a_) * R * 0.42, math.sin(a_) * R * 0.42 * 0.62)) for a_ in (-math.pi / 2, math.pi / 6, 5 * math.pi / 6)), 0, 1)
    return [(lambda c_: c_.mask(circ(R + 0.004)), flat((26, 20, 22))), (lambda c_: c_.mask(circ(R)), gold), (dots, flat((60, 34, 20))),
            (lambda c_: blur(stroke(c_, [(cx - R * 0.75, cy - R * 0.1), (cx - R * 0.45, cy - R * 0.32), (cx, cy - R * 0.5)], 0.003), 0.0012), flat((255, 246, 210)))]


def hat(name, S):
    kind = S.get("hat"); W = S["head"][0]
    if kind == "jingasa":   # lacquered jingasa: warm near-black, sheen panel + reflective streaks on the lit slope, cream metal brim bar, studs, gold mon
        Rb = W * 0.66; c = Can(-Rb - 0.03, -0.17, 2 * Rb + 0.06, 0.24)
        cone = catmull([(-Rb, 0.006), (-Rb * 0.62, -0.035), (-Rb * 0.25, -0.088), (0, -0.104), (Rb * 0.25, -0.088), (Rb * 0.62, -0.035), (Rb, 0.006), (Rb * 0.55, 0.026), (0, 0.032), (-Rb * 0.55, 0.026)], 10)
        cm = lambda c_: c_.mask(cone)
        brim = [(x, 0.008 + 0.017 * (1 - (x / Rb) ** 2)) for x in np.linspace(-Rb * 0.93, Rb * 0.93, 30)]
        stud_c = [(x, -0.016 + 0.014 * (1 - (x / Rb) ** 2) - 0.036 * (1 - abs(x) / Rb) ** 2) for x in np.linspace(-Rb * 0.62, Rb * 0.62, 9)]
        layers = [(cone, lacquer((40, 34, 44), -Rb, Rb, -0.105, 0.03, seed=3)),
                  (lambda c_: soft_poly([(-Rb * 0.80, -0.006), (-Rb * 0.40, -0.060), (-Rb * 0.12, -0.092), (-Rb * 0.02, -0.084), (-Rb * 0.30, -0.042), (-Rb * 0.62, 0.006)], 0.007, 0.32)(c_) * cm(c_), flat((132, 124, 142))),
                  (lambda c_: soft_lines([[(-Rb * 0.70, -0.004), (-Rb * 0.30, -0.066)], [(-Rb * 0.50, 0.002), (-Rb * 0.16, -0.060)]], 0.0035, 0.0015, 0.5)(c_) * cm(c_), flat((200, 194, 210))),
                  (lambda c_: soft_lines([[(Rb * 0.50, -0.020), (Rb * 0.80, -0.004)]], 0.004, 0.003, 0.25)(c_) * cm(c_), flat((120, 92, 80)))]   # warm bounce on the shadow side
        layers += studs(stud_c, 0.0058, col=(92, 86, 96), hl=(176, 170, 176), clip=cm)
        layers += metal_bar(brim, 0.019)
        layers += mon(0, -0.058, 0.026)
        r = _part(name, "hat", c, layers, 11); r["anchor"] = 0.0; return r
    if kind == "kasa":   # straw kasa: warm straw shaded from the upper left, woven radial lines + rings, dark cord band, sheen
        Rb = W * 0.8; c = Can(-Rb - 0.03, -0.30, 2 * Rb + 0.06, 0.38)
        cone = catmull([(-Rb, 0.0), (-Rb * 0.5, -0.12), (-0.025, -0.25), (0.025, -0.25), (Rb * 0.5, -0.12), (Rb, 0.0), (Rb * 0.5, 0.03), (0, 0.038), (-Rb * 0.5, 0.03)], 10)
        cm = lambda c_: c_.mask(cone)
        def weave(c_):
            xm, ym = XY(c_); ang = np.arctan2(xm, ym + 0.25); rad = np.hypot(xm, ym + 0.25)
            return blur(np.clip((0.5 + 0.5 * np.sin(ang * 64)) ** 4 * 0.38 + (0.5 + 0.5 * np.sin(rad * 110)) ** 8 * 0.22, 0, 1), 0.0008) * cm(c_)
        cord = [(x, -0.026 + 0.03 * abs(x / Rb) ** 1.6) for x in np.linspace(-Rb * 0.9, Rb * 0.9, 30)]
        layers = [(cone, lacquer((226, 178, 92), -Rb, Rb, -0.25, 0.035, lift=0.18, drop=0.28, seed=4)), (weave, flat((150, 100, 44))),
                  (lambda c_: soft_poly([(-Rb * 0.78, -0.02), (-Rb * 0.40, -0.12), (-0.06, -0.23), (-0.01, -0.2), (-Rb * 0.30, -0.08), (-Rb * 0.58, 0.0)], 0.008, 0.35)(c_) * cm(c_), flat((255, 240, 196))),
                  (lambda c_: rounded(c_, cord, 0.012) * cm(c_), flat((70, 44, 30))),
                  (lambda c_: blur(stroke(c_, [(x, y - 0.003) for x, y in cord[4:-4]], 0.003), 0.001) * cm(c_) * 0.7, flat((214, 170, 120)))]
        r = _part(name, "hat", c, layers, 12); r["anchor"] = 0.0; return r
    if kind == "kabuto":   # helmet like his: warm black bowl with soft vertical sheen panels + streaks, cream metal brow bar, studs, gold crescent, laced neck guard
        Rb = W * 0.56; c = Can(-Rb * 1.3 - 0.03, -0.4, Rb * 2.6 + 0.06, 0.5)
        bowl = catmull([(-Rb, 0.02), (-Rb * 0.92, -0.1), (-Rb * 0.55, -0.2), (0, -0.235), (Rb * 0.55, -0.2), (Rb * 0.92, -0.1), (Rb, 0.02), (0, 0.035)], 10)
        guard = catmull([(-Rb * 0.95, -0.01), (-Rb * 1.28, 0.05), (-Rb * 1.22, 0.08), (0, 0.06), (Rb * 1.22, 0.08), (Rb * 1.28, 0.05), (Rb * 0.95, -0.01), (0, 0.02)], 10)
        cres = catmull([(-0.16, -0.36), (-0.06, -0.24), (0, -0.215), (0.06, -0.24), (0.16, -0.36), (0.05, -0.27), (0, -0.25), (-0.05, -0.27)], 8)
        bm = lambda c_: c_.mask(bowl); gm = lambda c_: c_.mask(guard)
        laces = lambda c_: np.clip(sum(stroke(c_, [(-Rb * 1.15, yy), (0, yy - 0.010), (Rb * 1.15, yy)], 0.0035) for yy in (0.036, 0.058)), 0, 1) * gm(c_) * 0.85
        layers = [(guard, lacquer((40, 34, 44), -Rb * 1.3, Rb * 1.3, -0.01, 0.08, seed=5)), (laces, flat((92, 84, 96)))]
        layers += studs([(x, 0.047 - 0.005 * (1 - (x / Rb) ** 2)) for x in np.linspace(-Rb * 1.05, Rb * 1.05, 11)], 0.0035, col=(206, 152, 52), hl=(255, 230, 160), clip=gm)
        layers += [(bowl, lacquer((38, 33, 42), -Rb, Rb, -0.235, 0.03, seed=6)),
                   (lambda c_: soft_poly([(-Rb * 0.42, -0.19), (-Rb * 0.12, -0.21), (-Rb * 0.10, -0.03), (-Rb * 0.40, -0.02)], 0.01, 0.28)(c_) * bm(c_), flat((120, 112, 124))),
                   (lambda c_: soft_lines([[(-Rb * 0.7, -0.17), (-Rb * 0.45, -0.21)], [(-Rb * 0.78, -0.12), (-Rb * 0.52, -0.18)]], 0.003, 0.0015, 0.45)(c_) * bm(c_), flat((200, 194, 212)))]
        layers += studs([(x, -0.135 + 0.06 * (x / Rb) ** 2) for x in np.linspace(-Rb * 0.5, Rb * 0.5, 5)], 0.0075, col=(92, 86, 96), hl=(176, 170, 176), clip=bm)
        layers += metal_bar([(x, -0.08 + 0.02 * (x / Rb) ** 2) for x in np.linspace(-Rb * 0.80, Rb * 0.80, 30)], 0.030, clip=bm)
        layers += studs([(x, -0.040 + 0.02 * (x / Rb) ** 2) for x in np.linspace(-Rb * 0.6, Rb * 0.6, 7)], 0.0055, col=(84, 78, 88), hl=(160, 154, 162), clip=bm)
        gold = lacquer((236, 178, 62), -0.16, 0.16, -0.36, -0.215, lift=0.25, drop=0.35, seed=7)
        layers += [(cres, gold), (lambda c_: blur(stroke(c_, [(-0.15, -0.352), (-0.07, -0.262), (-0.02, -0.242)], 0.0035), 0.0012) * c_.mask(cres), flat((255, 244, 200)))]
        r = _part(name, "hat", c, layers, 13); r["anchor"] = 0.0; return r
    if kind == "welder":   # p172 (user: 'make that guy with the welding mask', his helmet ref): a flipped-up welding mask sitting on the
        # crown, BEHIND the head card. Warm near-black shell, soft top-left streaks, a row of soft rivets, the cream two-rod bar,
        # a second faint rivet row, a dark arched window below the bar, a soft vertical sheen panel on the lower left, flared skirt.
        Wm = W * 0.40; Hm = W * 0.40; c = Can(-Wm * 0.75 - 0.03, -Hm - 0.04, Wm * 1.5 + 0.06, Hm + 0.09)   # p173: a small square on top of the head (his)
        hw = Wm / 2; u = Hm / 0.37   # feature sizes scale with the mask
        shell = catmull([(-hw * 0.80, -Hm), (0, -Hm - 0.006), (hw * 0.80, -Hm), (hw * 0.97, -Hm * 0.90), (hw * 1.0, -Hm * 0.55), (hw * 1.02, -Hm * 0.25),
                         (hw * 1.14, -Hm * 0.06), (hw * 1.16, 0.02), (0, 0.03), (-hw * 1.16, 0.02), (-hw * 1.14, -Hm * 0.06), (-hw * 1.02, -Hm * 0.25),
                         (-hw * 1.0, -Hm * 0.55), (-hw * 0.97, -Hm * 0.90)], 10)
        sm = lambda c_: c_.mask(shell)
        yb = -Hm * 0.50   # the bar
        win = catmull([(-hw * 0.52, yb + 0.03 * u), (hw * 0.52, yb + 0.03 * u), (hw * 0.50, yb + 0.07 * u), (hw * 0.30, yb + 0.105 * u), (0, yb + 0.115 * u), (-hw * 0.30, yb + 0.105 * u), (-hw * 0.50, yb + 0.07 * u)], 8)
        layers = [(shell, lacquer((38, 33, 42), -hw, hw, -Hm, 0.02, lift=0.30, drop=0.30, seed=8)),
                  (lambda c_: soft_lines([[(-hw * 0.82, -Hm * 0.70), (-hw * 0.45, -Hm * 0.94)], [(-hw * 0.66, -Hm * 0.62), (-hw * 0.30, -Hm * 0.88)]], 0.004, 0.002, 0.40)(c_) * sm(c_), flat((188, 182, 198))),
                  (lambda c_: blur(c_.mask(win), 0.002) * 0.6, flat((16, 13, 18))),
                  (lambda c_: blur(c_.mask([(-hw * 0.46, yb + 0.105 * u), (-hw * 0.12, yb + 0.112 * u), (-hw * 0.10, -0.012 * u), (-hw * 0.44, -0.008 * u)]), 0.003) * 0.24 * sm(c_), flat((132, 124, 136))),
                  (lambda c_: soft_lines([[(hw * 0.75, -Hm * 0.40), (hw * 0.80, -Hm * 0.08)]], 0.004, 0.003, 0.22)(c_) * sm(c_), flat((120, 92, 82)))]   # warm bounce, shadow side
        layers += studs([(x, -Hm * 0.70) for x in np.linspace(-hw * 0.55, hw * 0.55, 5)], 0.0065 * u, col=(86, 80, 90), hl=(168, 162, 170), clip=sm)
        layers += metal_bar([(x, yb + 0.002 * u * (x / hw) ** 2) for x in np.linspace(-hw * 0.84, hw * 0.84, 30)], 0.030 * u)
        layers += studs([(x, yb + 0.042 * u) for x in (-hw * 0.72, -hw * 0.60, hw * 0.60, hw * 0.72)], 0.0045 * u, col=(74, 68, 78), hl=(150, 144, 152), clip=sm)
        r = _part(name, "hat", c, layers, 14); r["anchor"] = 0.0; return r
    return None


def hairpiece(name, S):
    hair = S.get("hair"); W, Hh = S["head"]
    if hair == "topknot" and not S.get("hat"):   # lacquered black knot block with a silver tie
        c = Can(-0.06, -0.11, 0.12, 0.13)
        blk = catmull([(-0.036, 0.0), (-0.038, -0.05), (-0.02, -0.075), (0.012, -0.08), (0.03, -0.06), (0.036, -0.02), (0.034, 0.0)], 8)
        tie = [(-0.038, -0.022), (0.037, -0.022), (0.037, -0.034), (-0.038, -0.034)]
        r = _part(name, "knot", c, [(blk, lambda c_: grad_fill(c_, -0.03, -0.07, 0.03, 0, (90, 86, 104), (18, 16, 22), (-0.015, -0.055, 0.012, 0.01, 0.4))),
                                    (tie, lambda c_: grad_fill(c_, -0.03, 0, 0.03, 0, (240, 240, 248), (150, 150, 165)))], 21)
        r["anchor"] = 0.0; return r
    if hair == "bun":
        c = Can(-0.075, -0.13, 0.15, 0.15)
        bun = catmull([(math.cos(a) * 0.055, -0.06 + math.sin(a) * 0.05) for a in np.linspace(0, 2 * math.pi, 14, endpoint=False)], 6)
        r = _part(name, "knot", c, [(bun, lambda c_: grad_fill(c_, -0.04, -0.1, 0.04, -0.02, (96, 90, 112), (16, 14, 22), (-0.02, -0.085, 0.015, 0.01, 0.45)))], 22)
        r["anchor"] = 0.0; return r
    return None


LIMB, SHEEN = (38, 36, 44), (96, 94, 108)   # same paint as the arms/legs (limbs2d)


def hand_part(name, seed=31):
    """p171 (user: hands/feet too round, perfect and colourful): a small charcoal mitten in the limb paint, slightly lumpy,
    one thin sheen line like the arms"""
    r = 0.023; c = Can(-r - 0.02, -r - 0.02, 2 * r + 0.04, 2 * r + 0.04); rng = np.random.default_rng(seed)
    pts = [(math.cos(a_) * r * (1 + 0.07 * math.sin(3 * a_ + 1.3) + rng.uniform(-0.03, 0.03)), math.sin(a_) * r * 0.92 * (1 + 0.05 * math.sin(2 * a_))) for a_ in np.linspace(0, 2 * math.pi, 18, endpoint=False)]
    thumb = [(-r * 0.75 + math.cos(a_) * r * 0.42, -r * 0.35 + math.sin(a_) * r * 0.34) for a_ in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    sh = lambda c_: stroke(c_, [(-r * 0.55, -r * 0.05), (-r * 0.35, -r * 0.55), (r * 0.05, -r * 0.7)], 0.0035) * 0.9
    return _part("_", name, c, [(catmull(pts, 4), flat(LIMB)), (catmull(thumb, 4), flat(LIMB)), (sh, flat(SHEEN))], seed)


def foot_part(name, seed=32):
    """a small charcoal boot/sandal shape: rounded toe pointing out, softer heel, flat-ish sole (still curved), sheen line"""
    L, Hh = 0.072, 0.034; c = Can(-L / 2 - 0.02, -Hh - 0.02, L + 0.04, Hh + 0.04)
    pts = [(-L * 0.42, 0.0), (-L * 0.5, -Hh * 0.45), (-L * 0.3, -Hh * 0.95), (L * 0.05, -Hh * 0.85), (L * 0.32, -Hh * 0.55), (L * 0.5, -Hh * 0.2), (L * 0.45, 0.002), (0, 0.004)]
    sh = lambda c_: stroke(c_, [(-L * 0.28, -Hh * 0.72), (L * 0.02, -Hh * 0.68), (L * 0.28, -Hh * 0.45)], 0.0035) * 0.9
    return _part("_", name, c, [(catmull(pts, 6), flat(LIMB)), (sh, flat(SHEEN))], seed)


def build(names=None):
    path = os.path.join(OUT, "parts.json"); meta = json.load(open(path)) if os.path.exists(path) else {}
    for name, S in C2.CAST.items():
        if names and name not in names: continue
        S2 = dict(S); S2["H"] = S["H"] * FLAT_H; S2["H_cast"] = S["H"]   # the flat body is shorter; layout uses S2
        m = dict(body=body(name, S), head=head(name, S), faces=faces(name, S), hat=hat(name, S), knot=hairpiece(name, S), S=S2)
        meta[name] = m; print("flat-painted", name)
    meta["_hand"] = hand_part("hand"); meta["_foot"] = foot_part("foot")
    json.dump(meta, open(path, "w"), indent=1)


if __name__ == "__main__":
    build(sys.argv[1:] or None)
