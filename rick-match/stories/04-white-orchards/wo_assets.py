"""Generate painted 2D world signs, burlap sack stencils, spray labels, expressive
hand-drawn vec/rick10 insect card sprites (+ normal maps) & build rig parts for 04-white-orchards.
Runs outside Blender before baking:
    python -I wo_assets.py
"""
import math
import os
import random
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
KIT2 = os.path.join(ROOT, "kit2")
if KIT2 not in sys.path:
    sys.path.insert(0, KIT2)

import vec
from vec import Canvas, smooth, ellipse, INK, mix
from rick10 import Pen

TEX = os.path.join(HERE, "tex")
os.makedirs(TEX, exist_ok=True)


def _font(size, bold=True):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/system/fonts/Roboto-Bold.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _centered(draw, box, text, font, fill="#1a1410"):
    x0, y0, x1, y1 = box
    bb = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=10)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    draw.multiline_text(((x0 + x1 - w) / 2, (y0 + y1 - h) / 2), text, font=font, fill=fill, align="center", spacing=10)


def save_normal_from_alpha(rgba_img, out_n_path, rad=16.0, depth=1.0):
    """OpenGL tangent-space shading normal map from sprite alpha (matches kit2/flat_paint.py)."""
    alpha = np.asarray(rgba_img, dtype=np.float32)[..., 3] / 255.0
    m = (alpha > 0.45).astype(np.float32)
    sig = max(1.0, rad * 0.5)
    h = nd.gaussian_filter(m, sig) * (3.0 * sig * depth)
    gy, gx = np.gradient(h)
    n = np.dstack([-gx, gy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-6
    rgb = ((n * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(rgb, "RGB").save(out_n_path)


def save_sprite(cv, name, rad=16.0, depth=0.95):
    img = cv.out()
    img.save(os.path.join(TEX, f"{name}.png"))
    save_normal_from_alpha(img, os.path.join(TEX, f"{name}_n.png"), rad=rad, depth=depth)


def make_orchard_sign():
    im = Image.new("RGBA", (1024, 380), (236, 224, 196, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([14, 14, 1010, 366], outline="#1b1510", width=12)
    d.rectangle([30, 30, 994, 350], outline="#7a5430", width=5)
    _centered(d, (40, 38, 984, 215), "APPLE GROVE", _font(86), "#8a221c")
    _centered(d, (40, 215, 984, 340), "FRESH HARVEST", _font(54), "#1f5a2a")
    im.save(os.path.join(TEX, "orchard_sign.png"))


def make_kaolin_sack():
    W, H = 768, 768
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:H, 0:W]
    # Subtle woven burlap crosshatch grain beneath printed label
    weave = 0.5 + 0.25 * np.sin(xx * 0.85) + 0.25 * np.sin(yy * 0.85)
    speck = rng.normal(0.0, 0.05, (H, W))
    tone = np.clip(0.86 + 0.09 * (weave - 0.5) + speck, 0.68, 1.0)
    base = np.zeros((H, W, 4), dtype=np.uint8)
    base[..., 0] = (tone * 218).clip(0, 255).astype(np.uint8)
    base[..., 1] = (tone * 194).clip(0, 255).astype(np.uint8)
    base[..., 2] = (tone * 158).clip(0, 255).astype(np.uint8)
    base[..., 3] = 255
    im = Image.fromarray(base, "RGBA")
    d = ImageDraw.Draw(im)
    # Stitched burlap seam lines
    for y in range(24, H - 24, 28):
        d.line([(36, y), (36, y + 14)], fill="#5a432b", width=5)
        d.line([(W - 36, y), (W - 36, y + 14)], fill="#5a432b", width=5)
    d.rectangle([20, 20, W - 20, H - 20], outline="#32261a", width=10)
    # Crisp whitewashed cloth label sewn onto front
    d.rectangle([68, 152, 700, 616], fill="#f7f6f0", outline="#285888", width=11)
    d.rectangle([86, 170, 682, 598], outline="#7fa0c0", width=4)
    _centered(d, (88, 190, 680, 410), "POTTERY\nCLAY", _font(96), "#1d385c")
    _centered(d, (88, 430, 680, 580), "KAOLIN POWDER", _font(46), "#7a2620")
    im.save(os.path.join(TEX, "kaolin_bag.png"))


def make_spray_label():
    im = Image.new("RGBA", (640, 480), (222, 198, 128, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([16, 16, 624, 464], outline="#1b1410", width=12)
    d.rectangle([40, 40, 600, 175], fill="#a82020", outline="#1b1410", width=8)
    _centered(d, (40, 40, 600, 175), "SPRAY", _font(88), "#f8f4e8")
    _centered(d, (40, 200, 600, 420), "HARSH BUG\nCHEMICAL", _font(56), "#1b1410")
    im.save(os.path.join(TEX, "spray_label.png"))


def make_crate_sign():
    im = Image.new("RGBA", (720, 260), (156, 108, 62, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([12, 12, 708, 248], outline="#1b1410", width=10)
    _centered(d, (20, 20, 700, 240), "CRISP APPLES", _font(74), "#f8edd4")
    im.save(os.path.join(TEX, "crate_sign.png"))


# ==============================================================================
# Hand-drawn Rick-style insect card sprites (vec.Canvas + rick10.Pen, brush ink)
# ==============================================================================
def _clay_clump(pn, cx, cy, s=1.0, seed=0):
    """Chunky irregular pottery-clay glob stuck onto an insect leg with cool underside shading."""
    rng = random.Random(seed)
    pts = []
    n_pts = 9
    for k in range(n_pts):
        ang = 2 * math.pi * k / n_pts
        rad = s * rng.uniform(0.145, 0.215)
        pts.append((cx + rad * math.cos(ang) * 1.15, cy + rad * math.sin(ang) * 0.90))
    m = pn.shape(pts, pn.grad("#ffffff", "#dce4ee", (cx - 0.14 * s, cy - 0.14 * s), (cx + 0.14 * s, cy + 0.16 * s)), lw=0.042, n=18)
    # Cool blue-grey underside crescent & chalky dust texture
    pn.eblob(cx + 0.04 * s, cy + 0.09 * s, 0.18 * s, 0.09 * s, "#b8c6d8", clip=m, opacity=0.72, blur=0.03)
    pn.eblob(cx - 0.05 * s, cy - 0.07 * s, 0.07 * s, 0.035 * s, "#ffffff", clip=m, opacity=0.95, rot=-0.4)
    # Tiny crack/lump contour line inside clay boot
    pn.line([(cx - 0.08 * s, cy + 0.01 * s), (cx, cy + 0.04 * s), (cx + 0.09 * s, cy - 0.02 * s)], 0.018, "#889ab0", clip=m, opacity=0.65)
    return m


def _dust_flecks(pn, clip_mask, n=28, seed=1, area=(-1.6, 1.6, -0.8, 0.8), size=(0.025, 0.085)):
    rng = random.Random(seed)
    for _ in range(n):
        x = rng.uniform(area[0], area[1])
        y = rng.uniform(area[2], area[3])
        rx = rng.uniform(*size)
        ry = rx * rng.uniform(0.55, 1.0)
        pn.eblob(x, y, rx, ry, "#f5f7fb", clip=clip_mask, opacity=rng.uniform(0.58, 0.92), rot=rng.uniform(0, 3.14))


def _sweat_drop(pn, x, y, s=1.0, rot=0.0):
    c, sn = math.cos(rot), math.sin(rot)
    def T(u, v):
        return (x + (u * c - v * sn) * s, y + (u * sn + v * c) * s)
    pts = [T(0.0, -0.18), T(0.11, 0.04), T(0.0, 0.14), T(-0.11, 0.04)]
    m = pn.shape(pts, pn.grad("#e8f8ff", "#7ac8f5", T(0, -0.14), T(0, 0.12)), lw=0.032, n=16)
    pn.eblob(*T(-0.03, 0.02), 0.032 * s, 0.052 * s, "#ffffff", clip=m, opacity=0.9)


def _feathery_antenna(pn, side, flared=False, dusted=False):
    """Articulated feathery moth antenna with tiny side barbs."""
    if flared:
        pts = [(side * 0.14, -0.34), (side * 0.36, -0.68), (side * 0.56, -0.58), (side * 0.72, -0.92)]
    else:
        pts = [(side * 0.14, -0.36), (side * 0.34, -0.70), (side * 0.62, -0.88), (side * 0.84, -0.78)]
    pn.line(pts, 0.040, INK)
    dense = smooth(pts, closed=False, n=6)
    for k in range(2, len(dense) - 1, 2):
        ax, ay = dense[k]
        tx = dense[k + 1][0] - dense[k - 1][0]
        ty = dense[k + 1][1] - dense[k - 1][1]
        L = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / L * side, tx / L * side
        barb = 0.095 + 0.03 * math.sin(k * 0.7)
        col = "#dce3ec" if dusted and k % 4 == 0 else "#4a382c"
        pn.line([(ax, ay), (ax + nx * barb, ay + ny * barb)], 0.020, col)
        pn.line([(ax, ay), (ax - nx * barb * 0.55, ay - ny * barb * 0.55)], 0.017, col)
    tx, ty = pts[-1]
    pn.ell(tx, ty, 0.045, 0.045, "#f2f5f8" if dusted else "#6c5240", lw=0.025)


def make_moth_sprite(name, mode="hunt"):
    """mode: 'hunt' | 'brake' | 'clay'."""
    cv = Canvas(1024, 768)
    pn = Pen(cv, 512, 396, 232)
    brake = (mode == "brake")
    clay = (mode == "clay")

    # Optional comic wind-brake streaks behind wings!
    if brake:
        for sx in (-1, 1):
            for k in range(4):
                yy = -0.75 + k * 0.30
                pn.line([(sx * (1.28 + 0.1 * k), yy - 0.10), (sx * (1.78 + 0.06 * k), yy + 0.05)], 0.032, "#eaf6ff", opacity=0.9)
                pn.line([(sx * (1.30 + 0.1 * k), yy - 0.04), (sx * (1.68 + 0.04 * k), yy + 0.10)], 0.016, INK, opacity=0.55)

    # 1. Hindwings (pale cream scalloped with fine radial veins)
    for sd in (-1, 1):
        if brake:
            hw = [(sd * 0.22, -0.02), (sd * 0.96, -0.18), (sd * 1.18, 0.24), (sd * 0.88, 0.56), (sd * 0.52, 0.62), (sd * 0.22, 0.36)]
        else:
            hw = [(sd * 0.22, 0.08), (sd * 1.02, 0.12), (sd * 1.24, 0.50), (sd * 0.96, 0.78), (sd * 0.48, 0.72), (sd * 0.18, 0.40)]
        mh = pn.shape(hw, pn.grad("#eadcc2", "#b79e7c", (sd * 0.3, 0.1), (sd * 1.1, 0.68)), lw=0.048, n=18)
        for v in range(4):
            a_end = (sd * (0.68 + 0.14 * v), (0.28 if brake else 0.46) + 0.11 * (3 - v) if v < 3 else 0.62)
            pn.line([(sd * 0.28, 0.18), a_end], 0.018, "#6e5640", clip=mh, opacity=0.65)
        pn.eblob(sd * 0.88, 0.36 if brake else 0.52, 0.20, 0.13, "#6d4e34", clip=mh, opacity=0.45, blur=0.06)
        if clay:
            _dust_flecks(pn, mh, n=16, seed=11 + sd, area=(min(0, sd * 1.2), max(0, sd * 1.2), 0.0, 0.75))

    # 2. Forewings (rich fuzzy tan/umber with bold dark chevron markings + pale fringe!)
    for sd in (-1, 1):
        if brake:
            fw = [(sd * 0.18, -0.14), (sd * 1.18, -0.96), (sd * 1.62, -0.58), (sd * 1.48, -0.05), (sd * 1.02, 0.18), (sd * 0.24, 0.16)]
        elif clay:
            fw = [(sd * 0.20, -0.10), (sd * 1.32, -0.78), (sd * 1.68, -0.34), (sd * 1.44, 0.18), (sd * 0.90, 0.28), (sd * 0.24, 0.20)]
        else:
            fw = [(sd * 0.20, -0.14), (sd * 1.38, -0.72), (sd * 1.72, -0.22), (sd * 1.46, 0.28), (sd * 0.94, 0.34), (sd * 0.24, 0.22)]
        mf = pn.shape(fw, pn.grad("#c9a374", "#7c5838", (sd * 0.25, -0.55), (sd * 1.55, 0.22)), lw=0.052, n=18)
        # Signature codling-moth bronze-tipped wing patch + dark scalloped chevrons
        pn.eblob(sd * 1.28, -0.36 if brake else -0.14, 0.34, 0.26, "#4c3220", clip=mf, opacity=0.72, blur=0.04)
        pn.eblob(sd * 1.34, -0.32 if brake else -0.10, 0.18, 0.14, "#d49844", clip=mf, opacity=0.75, blur=0.03)
        for k in range(3):
            ox = sd * (0.52 + k * 0.26)
            oy_t = -0.34 - k * 0.12 if brake else -0.30 - k * 0.08
            oy_m = 0.0 if brake else 0.05
            oy_b = 0.22 if brake else 0.26
            pn.line([(ox, oy_t), (ox + sd * 0.10, oy_m), (ox - sd * 0.04, oy_b)], 0.032, "#3d281a", clip=mf, opacity=0.82)
        # Wing structural veins
        for ang in (-0.32, -0.14, 0.04):
            pn.line([(sd * 0.24, -0.02), (sd * 1.46, -0.16 + ang * 0.95)], 0.015, "#3a2618", clip=mf, opacity=0.52)
        # Soft bright upper leading-edge highlight
        pn.line([(sd * 0.32, -0.16), (sd * 1.05, -0.66 if brake else -0.56)], 0.045, "#f2d8ae", clip=mf, opacity=0.52)
        if clay:
            _dust_flecks(pn, mf, n=32, seed=40 + sd, area=(min(0, sd * 1.7), max(0, sd * 1.7), -0.82, 0.35), size=(0.03, 0.095))
            pn.eblob(sd * 0.95, -0.25, 0.38, 0.22, "#eef2f7", clip=mf, opacity=0.45, blur=0.08)

    # 3. Legs (6 expressive jointed legs; huge chunky clay clumps when clay=True!)
    leg_defs = [
        (-1, -0.18, 0.18, -0.46, 0.42, -0.68, 0.66),
        (1,  0.18, 0.18,  0.46, 0.42,  0.68, 0.66),
        (-1, -0.22, 0.34, -0.56, 0.56, -0.78, 0.88),
        (1,  0.22, 0.34,  0.56, 0.56,  0.78, 0.88),
        (-1, -0.16, 0.50, -0.42, 0.78, -0.52, 1.06),
        (1,  0.16, 0.50,  0.42, 0.78,  0.52, 1.06),
    ]
    if brake:
        leg_defs = [
            (-1, -0.18, 0.14, -0.58, 0.22, -0.86, 0.52),
            (1,  0.18, 0.14,  0.58, 0.22,  0.86, 0.52),
            (-1, -0.20, 0.32, -0.66, 0.48, -0.92, 0.78),
            (1,  0.20, 0.32,  0.66, 0.48,  0.92, 0.78),
            (-1, -0.14, 0.52, -0.48, 0.76, -0.64, 1.04),
            (1,  0.14, 0.52,  0.48, 0.76,  0.64, 1.04),
        ]
    for i, (sd, x0, y0, x1, y1, x2, y2) in enumerate(leg_defs):
        pn.line([(x0, y0), (x1, y1), (x2, y2)], 0.044, INK)
        if clay:
            _clay_clump(pn, x2, y2 + 0.04, s=1.08 + 0.10 * (i % 2), seed=100 + i)
        else:
            pn.ell(x2, y2, 0.036, 0.036, "#4e3828", lw=0.025)

    # 4. Abdomen (segmented plump fuzzy body)
    mab = pn.shape([(-0.24, 0.16), (0.24, 0.16), (0.28, 0.56), (0.14, 0.90), (0.0, 0.98), (-0.14, 0.90), (-0.28, 0.56)],
                   pn.grad("#7e5d44", "#443022", (-0.16, 0.2), (0.24, 0.92)), lw=0.052, n=18)
    for ry in (0.36, 0.54, 0.72):
        pn.line([(-0.26, ry), (0.0, ry + 0.06), (0.26, ry)], 0.028, "#332218", clip=mab)
        pn.line([(-0.22, ry + 0.045), (0.0, ry + 0.10), (0.22, ry + 0.045)], 0.020, "#c8aa84", clip=mab, opacity=0.58)
    if clay:
        _dust_flecks(pn, mab, n=14, seed=71, area=(-0.28, 0.28, 0.2, 0.92), size=(0.03, 0.07))

    # 5. Fluffy Thorax Collar (classic moth mane!)
    collar = [(-0.34, 0.02), (-0.42, -0.14), (-0.28, -0.22), (0.0, -0.24), (0.28, -0.22), (0.42, -0.14), (0.34, 0.02),
              (0.28, 0.24), (0.14, 0.18), (0.0, 0.30), (-0.14, 0.18), (-0.28, 0.24)]
    mc = pn.shape(collar, pn.radial("#f0e4cc", "#b69c78", (-0.12, -0.10), 0.52), lw=0.050, n=14)
    pn.eblob(0.18, 0.10, 0.22, 0.16, "#8c7252", clip=mc, opacity=0.45, blur=0.05)

    # 6. Head + Feathery Antennae
    _feathery_antenna(pn, -1, flared=brake or clay, dusted=clay)
    _feathery_antenna(pn, 1, flared=brake or clay, dusted=clay)
    mhd = pn.ell(0.0, -0.26, 0.28, 0.24, pn.radial("#866448", "#4e3826", (-0.08, -0.34), 0.42), lw=0.052)
    if clay:
        _dust_flecks(pn, mhd, n=10, seed=91, area=(-0.25, 0.25, -0.46, -0.10), size=(0.03, 0.065))

    # 7. Expressive Comic Eyes, Brows & Mouth
    if mode == "hunt":
        # Fierce focused golden predator moth eyes + cheeky determined smirk
        for sd in (-1, 1):
            pn.ell(sd * 0.135, -0.28, 0.115, 0.118, "#fff7d2", lw=0.040)
            pn.ell(sd * 0.118, -0.265, 0.056, 0.062, "#1c1622", lw=0.01)
            pn.ell(sd * 0.136, -0.295, 0.024, 0.024, "#ffffff", lw=0.0)
            # Slanted determined eyebrows
            pn.line([(sd * 0.26, -0.41), (sd * 0.05, -0.34)], 0.052, INK)
        pn.shape([(-0.08, -0.13), (0.0, -0.09), (0.08, -0.13), (0.04, -0.06), (-0.04, -0.06)], "#3b1c1e", lw=0.024, n=10)
    else:
        # Huge popped shocked saucer eyes + sweat drops!
        r_eye = 0.158 if brake else 0.148
        for sd in (-1, 1):
            pn.ell(sd * 0.155, -0.29, r_eye, r_eye * 1.06, "#ffffff", lw=0.044)
            # Tiny panicked pupils jittering inward
            px = sd * (0.125 if brake else 0.155 + 0.02)
            pn.ell(px, -0.285, 0.038, 0.042, INK, lw=0.0)
            pn.ell(px - 0.014, -0.302, 0.015, 0.015, "#ffffff", lw=0.0)
            # High floating panic brows
            pn.line([(sd * 0.28, -0.47), (sd * 0.14, -0.54), (sd * 0.04, -0.49)], 0.046, INK)
        # Open screaming "O" / grimace mouth
        if brake:
            mm = pn.ell(0.0, -0.09, 0.095, 0.082, "#46141a", lw=0.034)
            pn.eblob(0.0, -0.045, 0.062, 0.038, "#e66e78", clip=mm)
            pn.line([(-0.06, -0.145), (0.06, -0.145)], 0.026, "#ffffff", clip=mm)
        else:
            mm = pn.shape([(-0.11, -0.12), (0.0, -0.15), (0.11, -0.12), (0.09, -0.04), (0.0, -0.07), (-0.09, -0.04)], "#3e1218", lw=0.032, n=12)
            pn.line([(-0.08, -0.10), (0.08, -0.10)], 0.028, "#f8f8f6", clip=mm)
        _sweat_drop(pn, 0.42, -0.48, s=0.95, rot=0.45)
        _sweat_drop(pn, -0.42, -0.44, s=0.78, rot=-0.42)

    save_sprite(cv, name, rad=16.0, depth=0.92)


def make_beetle_sprite(name, mode="hunt"):
    """mode: 'hunt' | 'clay'. Iridescent indigo-copper orchard beetle with fanned amber hindwings."""
    cv = Canvas(1024, 768)
    pn = Pen(cv, 512, 396, 232)
    clay = (mode == "clay")

    # 1. Translucent amber-veined flying hindwings fanned out behind raised wing-cases
    for sd in (-1, 1):
        fw = [(sd * 0.18, -0.08), (sd * 1.18, -0.48), (sd * 1.56, 0.02), (sd * 1.24, 0.44), (sd * 0.44, 0.36)]
        mw = pn.shape(fw, pn.grad("#fff2cc", "#d8a856", (sd * 0.25, -0.3), (sd * 1.4, 0.32)), lw=0.042, n=16)
        for v in range(4):
            pn.line([(sd * 0.25, 0.02), (sd * (0.95 + 0.12 * v), -0.22 + 0.16 * v)], 0.018, "#6a4c22", clip=mw, opacity=0.72)
        if clay:
            _dust_flecks(pn, mw, n=16, seed=130 + sd, area=(min(0, sd * 1.5), max(0, sd * 1.5), -0.42, 0.42), size=(0.03, 0.08))

    # 2. Raised Armored Elytra (Iridescent Indigo -> Emerald-Copper Sheen)
    for sd in (-1, 1):
        el = [(sd * 0.08, -0.04), (sd * 0.68, -0.38), (sd * 0.96, 0.08), (sd * 0.72, 0.68), (sd * 0.24, 0.62)]
        mel = pn.shape(el, pn.grad("#5e4aa8", "#221a44", (sd * 0.18, -0.28), (sd * 0.88, 0.64)), lw=0.052, n=18)
        pn.eblob(sd * 0.48, 0.02, 0.22, 0.34, "#c89642", clip=mel, opacity=0.52, blur=0.08, rot=sd * 0.45)
        pn.eblob(sd * 0.40, -0.10, 0.075, 0.20, "#dce8ff", clip=mel, opacity=0.75, rot=sd * 0.38)
        if clay:
            _dust_flecks(pn, mel, n=22, seed=150 + sd, area=(min(0, sd * 0.95), max(0, sd * 0.95), -0.38, 0.66), size=(0.032, 0.085))

    # 3. 6 Hooked Armored Legs + Clay Boots when clay=True
    legs = [
        (-1, -0.24, 0.04, -0.56, 0.18, -0.82, 0.48),
        (1,  0.24, 0.04,  0.56, 0.18,  0.82, 0.48),
        (-1, -0.28, 0.28, -0.68, 0.46, -0.94, 0.74),
        (1,  0.28, 0.28,  0.68, 0.46,  0.94, 0.74),
        (-1, -0.22, 0.56, -0.52, 0.84, -0.66, 1.08),
        (1,  0.22, 0.56,  0.52, 0.84,  0.66, 1.08),
    ]
    for i, (sd, x0, y0, x1, y1, x2, y2) in enumerate(legs):
        pn.line([(x0, y0), (x1, y1), (x2, y2)], 0.054, INK)
        pn.line([(x0, y0), (x1, y1)], 0.022, "#7462b8")
        if clay:
            _clay_clump(pn, x2, y2 + 0.02, s=1.10 + 0.08 * (i % 2), seed=210 + i)
        else:
            pn.line([(x2, y2), (x2 + sd * 0.08, y2 + 0.09)], 0.032, INK)

    # 4. Chunky Armored Abdomen & Pronotum Shield
    mab = pn.ell(0.0, 0.36, 0.36, 0.48, pn.radial("#423474", "#1b1430", (-0.12, 0.22), 0.58), lw=0.055)
    for ry in (0.28, 0.46, 0.62):
        pn.line([(-0.30, ry), (0.0, ry + 0.05), (0.30, ry)], 0.026, "#161026", clip=mab)
    mpr = pn.shape([(-0.34, 0.02), (-0.30, -0.26), (0.0, -0.34), (0.30, -0.26), (0.34, 0.02), (0.0, 0.14)],
                   pn.grad("#6c54b8", "#2d2252", (-0.20, -0.32), (0.24, 0.12)), lw=0.054, n=16)
    pn.eblob(-0.12, -0.18, 0.12, 0.06, "#fff0c4", clip=mpr, opacity=0.65, rot=-0.3)

    # 5. Knobby Beetle Antennae + Mandibles + Head
    for sd in (-1, 1):
        pn.line([(sd * 0.16, -0.44), (sd * 0.38, -0.74), (sd * 0.56, -0.78)], 0.038, INK)
        pn.ell(sd * 0.60, -0.78, 0.060, 0.044, "#9c6e2c", lw=0.030)
        # Curved brass pincers
        pn.shape([(sd * 0.14, -0.16), (sd * 0.26, -0.02), (sd * 0.12, 0.05), (sd * 0.18, -0.04)], "#d4a448", lw=0.030, n=10)

    mhd = pn.ell(0.0, -0.32, 0.29, 0.23, pn.radial("#524096", "#221840", (-0.1, -0.38), 0.42), lw=0.054)
    if clay:
        _dust_flecks(pn, mhd, n=12, seed=244, area=(-0.26, 0.26, -0.50, -0.15), size=(0.03, 0.068))

    # 6. Eyes & Expression
    if not clay:
        for sd in (-1, 1):
            pn.ell(sd * 0.14, -0.33, 0.11, 0.11, "#fff3be", lw=0.040)
            pn.ell(sd * 0.125, -0.32, 0.054, 0.058, INK, lw=0.0)
            pn.ell(sd * 0.142, -0.345, 0.022, 0.022, "#ffffff", lw=0.0)
            pn.line([(sd * 0.27, -0.46), (sd * 0.04, -0.39)], 0.052, INK)
    else:
        for sd in (-1, 1):
            pn.ell(sd * 0.155, -0.34, 0.148, 0.155, "#ffffff", lw=0.044)
            pn.ell(sd * 0.14, -0.335, 0.036, 0.040, INK, lw=0.0)
            pn.ell(sd * 0.125, -0.355, 0.015, 0.015, "#ffffff", lw=0.0)
            pn.line([(sd * 0.28, -0.51), (sd * 0.14, -0.58), (sd * 0.04, -0.53)], 0.046, INK)
        mm = pn.ell(0.0, -0.17, 0.088, 0.068, "#46141a", lw=0.030)
        pn.line([(-0.06, -0.18), (0.06, -0.18)], 0.024, "#ffffff", clip=mm)
        _sweat_drop(pn, 0.44, -0.50, s=0.92, rot=0.45)
        _sweat_drop(pn, -0.44, -0.48, s=0.78, rot=-0.42)

    save_sprite(cv, name, rad=16.0, depth=0.95)


def build_parts():
    toonparts = os.path.join(HERE, "rig", "toonparts.py")
    roles = ["wfarmer", "orch_n1", "orch_n2", "orch_g3"]
    subprocess.run([sys.executable, "-I", toonparts, "parts"] + roles, check=True)


if __name__ == "__main__":
    make_orchard_sign()
    make_kaolin_sack()
    make_spray_label()
    make_crate_sign()
    make_moth_sprite("moth_hunt", "hunt")
    make_moth_sprite("moth_brake", "brake")
    make_moth_sprite("moth_clay", "clay")
    make_beetle_sprite("beetle_hunt", "hunt")
    make_beetle_sprite("beetle_clay", "clay")
    build_parts()
    print("wo_assets DONE ->", TEX, flush=True)
