"""w8 cast: all seven of our characters in his vector style, built on chars8's turning-sphere primitives.
  python kit2/cast8.py sheet            -> kit2/w8/cast_sheet_vN.png (every character at 4 turn angles + face strip)
  python kit2/cast8.py export <name>..  -> kit2/flat3/<name>_*.png + parts.json (same rect contract as flat2, plus yaws)"""
import os, sys, math, json
import numpy as np
from PIL import Image, ImageFilter, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vec
from vec import Canvas, smooth, ellipse, rgba, mix, INK
from chars8 import Ball, egg, face, EXPR, SKIN_HI, SKIN_EDGE
from shapes8 import Form, ink, head_shape, body_shape

HERE = os.path.dirname(os.path.abspath(__file__)); W8 = os.path.join(HERE, "w8"); F3 = os.path.join(HERE, "flat3")
os.makedirs(W8, exist_ok=True); os.makedirs(F3, exist_ok=True)
GOLD, GOLD_D, GOLD_L = "#f2b630", "#a8670e", "#ffe28a"


def L(cv, cond, blur=0.45):
    """bool array -> soft L mask"""
    return Image.fromarray((cond * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur * vec.SS))


def ring(cv, m, w):
    """ink ring just outside a mask (for per-pixel regions)"""
    a = np.asarray(m).astype(np.int16)
    k = max(3, int(w * vec.SS) | 1)
    d = np.asarray(m.filter(ImageFilter.MaxFilter(k))).astype(np.int16)
    return Image.fromarray(np.clip(d - a, 0, 255).astype(np.uint8))


def region(cv, cond, fill, clip=None, ink_w=0.0, opacity=1.0):
    m = L(cv, cond)
    if clip is not None: m = Image.fromarray(np.minimum(np.asarray(m), np.asarray(clip)))
    cv.paint(m, fill, opacity=opacity)
    if ink_w > 0:
        r = ring(cv, m, ink_w)
        if clip is not None: r = Image.fromarray(np.minimum(np.asarray(r), np.asarray(clip)))
        cv.paint(r, INK)
    return m


# ======================= characters =======================
CAST = {
    "hachi":  dict(hair="short", hair_col="#262030", hat="kasa", fhair=None,
                   body=dict(col="#2f6fd0", pat="pinstripe", pat_col="#1f55aa", collar="#f6f2ea", belt=("rope", "#c9a35a"), over=["strap"], crest=("cross", "#f6f2ea"))),
    "yumi":   dict(hair="bun", hair_col="#241c22", hat=None, fhair=None, lash=True,
                   body=dict(col="#2c7a5c", pat="pinstripe", pat_col="#22634a", collar="#f6f2ea", belt=("sash", "#9c2a2a"), over=["strap_dark"], crest=("cross", "#f6f2ea"))),
    "takeda": dict(hair="topknot", hair_col="#1e1a20", hat="kabuto", fhair="mustache",
                   body=dict(col="#b8302a", pat="lamellar", pat_col="#6e1612", collar=None, belt=None, over=["gold_top"], crest=("mon", GOLD))),
    "taro":   dict(hair="topknot", hair_col="#2a2020", hat="goggles", fhair="stubble",
                   body=dict(col="#7a4c2c", pat="plaid", pat_col="#5c3820", collar="#e8dcc6", belt=("rope", "#b89a5a"), over=["apron"], crest=None)),
    "kenji":  dict(hair="topknot", hair_col="#1c1820", hat=None, fhair="mustache_thin",
                   body=dict(col="#2b4a8a", pat="diamond", pat_col="#c9a64a", collar=None, belt=("sash", "#7a2430"), over=["haori"], crest=None)),
    "goro":   dict(hair="short", hair_col="#2a2224", hat="hachimaki", fhair=None,
                   body=dict(col="#2f3f6e", pat="pinstripe", pat_col="#3a4c80", collar="#f6f2ea", belt=("sash", "#c0392b"), over=["apron_full"], crest=None)),
    "bonsho": dict(hair="bald", hair_col="#2a2224", hat=None, fhair=None, brow_col="#5a5258",
                   body=dict(col="#8c9096", pat="plain", pat_col="#7a7e84", collar="#f6f2ea", belt=None, over=["kesa", "beads"], crest=None)),
}
# w10: his roles, worn by our people. Each role is a costume on a base character's head/body shape and size (base).
ROLES10 = {
    "ashi":    dict(bw=0.6, bh=0.9, lg=1.3, base="goro", hair="bald", hair_col="#2a2224", hat="chonmage", fhair=None,
                    body=dict(col="#24202a", pat="plain", pat_col="#24202a", collar=None, belt=None, over=["do_orange"], crest=None)),
    "ashi_b":  dict(bw=1.05, bh=0.8, lg=1.05, base="taro", hair="bald", hair_col="#2a2020", hat="redband", fhair=None,
                    body=dict(col="#24202a", pat="plain", pat_col="#24202a", collar=None, belt=None, over=["do_brown"], crest=None)),
    "captain": dict(bw=1.04, bh=1.1, lg=1.25, base="kenji", hair="short", hair_col="#1c1820", hat="plume", fhair="goatee",
                    body=dict(col="#7a2a62", pat="dots", pat_col="#b4588e", collar=None, belt=("sash", "#d4302a"), over=["front_cream"], crest=None)),
    "court":   dict(bw=0.56, bh=1.0, lg=1.25, base="hachi", hair="short", hair_col="#262030", hat="eboshi", fhair=None,
                    body=dict(col="#eee4cc", pat="plain", pat_col="#eee4cc", collar=None, belt=None, over=["court_panel"], crest=None)),
    "general": dict(bw=0.85, bh=0.93, lg=1.2, base="takeda", hair="topknot", hair_col="#1e1a20", hat="antler", fhair="beard",
                    body=dict(col="#1c1a22", pat="plain", pat_col="#1c1a22", collar=None, belt=None, over=["do_general"], crest=None)),
    "redcap":  dict(bw=1.0, bh=0.96, lg=1.6, base="hachi", hair="short", hair_col="#262030", hat="redcap", fhair=None,
                    body=dict(col="#2a3042", pat="plain", pat_col="#2a3042", collar=None, belt=None, over=["strap_light"], crest=None)),
}
CAST.update(ROLES10)
import shapes8 as _sh8
for _n, _c in ROLES10.items():
    _sh8.HEADS[_n] = _sh8.HEADS[_c["base"]]; _sh8.BODIES[_n] = _sh8.BODIES[_c["base"]]


def base_of(name): return CAST.get(name, {}).get("base", name)


# ======================= head =======================
def hair_mask(B, cv, style):
    lx, ly, lz, inside = B.local(cv)
    if style == "bald": return None, (lx, ly, lz, inside)
    if style == "short":
        front = -0.5 + 0.05 * lx * lx + 0.1 * np.sin(lx * 2.2); back = 0.1   # w10: his cap comes lower, the fringe sweeps
    elif style == "topknot":   # shaved crown look: a narrower cap swept back
        front = -0.68 + 0.06 * lx * lx; back = 0.06
    else:                      # bun: hair parted, swept back to the bun
        front = -0.56 + 0.16 * np.abs(lx) * (lz > 0); back = 0.18
    sd = np.clip((0.55 - lz) / 0.55, 0, 1) ** 0.55
    hl = np.where(lz > 0, front + sd * (back - front), back + np.clip(-lz, 0, 1) * 0.26)
    hm = inside & (ly < hl)
    if style in ("short", "topknot"):   # his men: a squared-off sideburn block at each temple, cut on a slant
        ax = np.abs(lx)
        hm = hm | (inside & (ax > 0.7) & (lz > -0.3) & (ly < 0.02 - 0.55 * (ax - 0.7)) & (ly > -0.9))
    return hm, (lx, ly, lz, inside)


def draw_head(cv, B, C):
    sil = B.sil() if hasattr(B, 'sil') else egg(B.cx, B.cy, B.R, B.Ry)
    st = C["hair"]
    # bun sits behind the head (drawn first)
    if st == "bun":
        bx, by, bf = B.P(-0.0, -0.98)
        lonb = math.pi + B.yaw  # the bun is at the back-top: it shows past the silhouette as he turns
        ox = B.R * 0.55 * math.sin(-B.yaw)
        bunc = (B.cx + ox, B.cy - B.Ry * 0.95)
        mb = cv.shape(ellipse(*bunc, B.R * 0.36, B.R * 0.3, wob=[(3, 0.04, 0.5)]), C["hair_col"], INK, B.R * 0.045)
        for k in range(5):
            a = -0.9 + k * 0.45
            cv.stroke(smooth([(bunc[0] - B.R * 0.28 * math.cos(a), bunc[1] - B.R * 0.2), (bunc[0], bunc[1] - B.R * 0.05 * k), (bunc[0] + B.R * 0.28 * math.cos(a), bunc[1] + B.R * 0.12)], closed=False, n=10), mix(C["hair_col"], "#9aa0b0", 0.4), B.R * 0.018, clip=mb, opacity=0.7)
        # hairpin (kanzashi) through the bun with a red bead
        cv.stroke([(bunc[0] - B.R * 0.55, bunc[1] + B.R * 0.12), (bunc[0] + B.R * 0.5, bunc[1] - B.R * 0.2)], "#c99a3e", B.R * 0.045)
        cv.stroke([(bunc[0] - B.R * 0.55, bunc[1] + B.R * 0.12), (bunc[0] + B.R * 0.5, bunc[1] - B.R * 0.2)], INK, B.R * 0.012, opacity=0.6)
        cv.shape(ellipse(bunc[0] + B.R * 0.52, bunc[1] - B.R * 0.21, B.R * 0.075, B.R * 0.075), "#d83a34", INK, B.R * 0.03)
    m = cv.mask(sil)
    cv.paint(m, "#fcf8f1")
    hm, (lx, ly, lz, inside) = hair_mask(B, cv, st)
    nx_ = (cv.X - B.cx) / B.R; ny_ = (cv.Y - B.cy) / B.Ry
    cv.paint(L(cv, (nx_ * 0.8 + ny_ * 0.6) > 0.42, B.R * 0.2), "#e0d2c8", clip=m, opacity=0.85)   # his one soft shade on the shadow side
    if st == "bald":   # a shaved head: soft sheen + faint stubble shadow on the crown
        cv.paint(L(cv, inside & (ly < -0.25) & (lz > -0.5), 3.0), "#d8cfc4", clip=m, opacity=0.12)
        cv.blob(ellipse(B.cx - B.R * 0.3 + B.R * 0.5 * math.sin(B.yaw), B.cy - B.Ry * 0.62, B.R * 0.18, B.R * 0.08, rot=-0.4), "#ffffff", clip=m, opacity=0.55, blur=B.R * 0.04)
    else:
        hm8 = Image.fromarray(np.minimum(np.asarray(L(cv, hm, 0.6)), np.asarray(m)))
        cv.paint(hm8, C["hair_col"])
        hx, hy = B.cx - B.R * 0.35, B.cy - B.Ry * 0.78
        cv.stroke(smooth([(hx - B.R * 0.22, hy + B.Ry * 0.12), (hx, hy - B.Ry * 0.02), (hx + B.R * 0.3, hy - B.Ry * 0.06)], closed=False, n=12), mix(C["hair_col"], "#b8bccb", 0.5), B.R * 0.05, clip=hm8, opacity=0.75)
        if st in ("short", "topknot"):   # w10: his grey strand lines combed across the cap
            strands = hm & (np.abs(np.sin(np.arctan2(lx, lz) * 16.0 + ly * 2.5)) < 0.12) & (ly > -0.95)
            cv.paint(Image.fromarray(np.minimum(np.asarray(L(cv, strands, 0.5)), np.asarray(hm8))), mix(C["hair_col"], "#9aa0b0", 0.45), opacity=0.8)
        cv.paint(Image.fromarray(np.minimum(np.asarray(ring(cv, hm8, B.R * 0.028)), np.asarray(m))), INK)
    fh = C.get("fhair")
    if fh == "beard":   # a short full beard round the jaw, like his general's
        bm = inside & (lz > 0.0) & (ly > 0.6 - 0.35 * (1 - np.clip(lz, 0, 1)) ** 1.5)   # a jaw beard: under the mouth, up the jawline
        mm = Image.fromarray(np.minimum(np.asarray(L(cv, bm, 0.8)), np.asarray(m)))
        cv.paint(mm, "#2a2224")
        bstr = bm & (np.abs(np.sin(np.arctan2(lx, lz) * 18 + ly * 6)) < 0.2)
        cv.paint(Image.fromarray(np.minimum(np.asarray(L(cv, bstr, 0.4)), np.asarray(mm))), "#5a5058", opacity=0.6)
        cv.paint(Image.fromarray(np.minimum(np.asarray(ring(cv, mm, B.R * 0.022)), np.asarray(m))), INK)
    elif fh == "stubble":
        sb = inside & (ly > 0.22) & (lz > 0.0)
        dots = sb & (np.sin(cv.X * 1.9) * np.sin(cv.Y * 2.1) > 0.82)
        cv.paint(L(cv, sb, 3.0), "#c8bcb0", clip=m, opacity=0.15)
        cv.paint(L(cv, dots, 0.3), "#5a5058", clip=m, opacity=0.55)
    ink(cv, sil, B.R * 0.085, seed=3)
    # topknot (chonmage): a small oiled rod on the crown, tied with a white cord; it swings into view as he turns
    if st == "topknot":
        tx, ty = B.cx + B.R * 0.08 * math.sin(B.yaw), B.cy - B.Ry * 0.98
        ln = B.R * (0.12 + 0.26 * abs(math.sin(B.yaw))); sgn = 1 if B.yaw >= 0 else -1
        pts = smooth([(tx - ln * 0.4 * sgn, ty + B.R * 0.02), (tx, ty - B.R * 0.13), (tx + ln * sgn, ty - B.R * 0.1), ("c", tx + ln * 1.05 * sgn, ty - B.R * 0.02), (tx + ln * 0.5 * sgn, ty + B.R * 0.03)], closed=True, n=14)
        km = cv.shape(pts, C["hair_col"], INK, B.R * 0.035)
        cv.stroke([(tx + ln * 0.15 * sgn, ty - B.R * 0.14), (tx + ln * 0.15 * sgn, ty + B.R * 0.03)], "#f6f2ea", B.R * 0.05, clip=km)
    return m


def draw_fhair_front(cv, B, C):
    """mustache / goatee go over the face (drawn with the face layer)"""
    fh = C.get("fhair"); lw = B.R * 0.03
    if fh == "mustache":   # a thick mustache whose ends curl UP (ours)
        for side in (-1, 1):
            cl = []
            for t in np.linspace(0, 1, 18):
                u = side * (0.02 + 0.26 * t); v = 0.27 + 0.05 * math.sin(t * math.pi * 0.8) - 0.16 * max(0, t - 0.72) ** 1.2 * 3.2
                cl.append((u, v))
            th = [0.055 * (1 - 0.75 * t) + 0.012 for t in np.linspace(0, 1, 18)]
            top = [(u, v - h) for (u, v), h in zip(cl, th)]; bot = [(u, v + h) for (u, v), h in zip(cl, th)]
            cv.shape(B.path(top + bot[::-1]), "#1e1a20", INK, lw * 0.6)
    elif fh == "mustache_thin":   # a thin mustache that droops past the mouth corners
        for side in (-1, 1):
            cl = [(side * (0.03 + 0.25 * t), 0.29 + 0.035 * math.sin(t * math.pi) - 0.05 * t ** 2.5) for t in np.linspace(0, 1, 18)]
            th = [0.026 * (1 - 0.8 * t) + 0.006 for t in np.linspace(0, 1, 18)]
            top = [(u, v - h) for (u, v), h in zip(cl, th)]; bot = [(u, v + h) for (u, v), h in zip(cl, th)]
            cv.shape(B.path(top + bot[::-1]), "#1c1820", INK, lw * 0.5)
    elif fh == "chinbeard":   # a neat round beard hugging the chin, clear of the mouth
        cp = B.path([(-0.36, 0.56), (-0.18, 0.6), (0.0, 0.63), (0.18, 0.6), (0.36, 0.56), (0.33, 0.76), (0.18, 0.9), (0.0, 0.95), (-0.18, 0.9), (-0.33, 0.76)])
        bm = cv.shape(smooth(cp, closed=True, n=6), "#2a2224", INK, lw * 1.2)
        cv.stroke(B.path([(-0.2, 0.7), (-0.05, 0.75)]), "#6a6270", lw * 0.9, clip=bm, opacity=0.7)
    elif fh == "goatee":
        gp = B.path([(-0.2, 0.6), (-0.06, 0.57), (0.07, 0.58), (0.19, 0.62), (0.11, 0.76), (0.05, 0.88), (0.01, 0.95), (-0.06, 0.85), (-0.14, 0.73)])
        gm = cv.shape(smooth(gp, closed=True, n=6), "#1c1820", INK, lw * 1.2)   # a full pointed tuft
        for t in (-0.06, 0.0, 0.05):
            cv.stroke(B.path([(t * 1.3, 0.62), (t * 0.7 + 0.01, 0.75), (t * 0.3 + 0.01, 0.86)]), "#56505e", lw * 0.55, clip=gm, opacity=0.8)


# ======================= hats =======================
def hat_kasa(cv, B, col="#d8b26a", dark="#8a6430", band="#2a1e1a"):
    from chars8 import kasa; kasa(cv, B, col, dark, band)


def hat_kabuto_back(cv, B):
    """the neck guard (shikoro): three flaring gold-edged tiers BEHIND the head; only their sides show past the cheeks"""
    R, Ry = B.R, B.Ry; lw = R * 0.035; cx, cy = B.cx, B.cy
    iron, iron_hi = "#2a2a32", "#4c4c5a"
    for k, (yy, wd, ht) in enumerate(((-0.55, 1.14, 0.3), (-0.3, 1.24, 0.3), (-0.05, 1.32, 0.28))):
        top = cy + Ry * yy; w = R * wd
        pts = smooth([("c", cx - w * 0.92, top), (cx, top - Ry * 0.12), ("c", cx + w * 0.92, top), ("c", cx + w, top + Ry * ht), (cx, top + Ry * (ht - 0.08)), ("c", cx - w, top + Ry * ht)], closed=True, n=14)
        tm = cv.shape(pts, cv.grad(iron_hi, iron, (cx, top), (cx, top + Ry * ht)), INK, lw)
        cv.stroke(smooth([(cx - w, top + Ry * (ht - 0.03)), (cx, top + Ry * (ht - 0.11)), (cx + w, top + Ry * (ht - 0.03))], closed=False, n=16), GOLD, R * 0.035, clip=tm)
        for j in range(-9, 10):
            x = cx + w * 0.9 * j / 9.5
            cv.stroke([(x, top + Ry * 0.03), (x, top + Ry * (ht - 0.07))], "#b8302a", R * 0.022, clip=tm, opacity=0.9)


def hat_kabuto(cv, B):
    """his helmets are built from many small outlined pieces: a ribbed dome, a gold brow band with rivets, turned-back
    side flaps, a front plate and a gold crest (ours: a crescent moon). Everything turns with the head."""
    R, Ry = B.R, B.Ry; lw = R * 0.035; cx, cy = B.cx, B.cy
    iron, iron_hi = "#2a2a32", "#4c4c5a"
    # dome: covers the head down to the brow, vertical ribs, darker toward the back
    dome_bot = cy - Ry * 0.44
    dome = smooth([("c", cx - R * 1.06, dome_bot), (cx - R * 0.94, cy - Ry * 0.98), (cx, cy - Ry * 1.3), (cx + R * 0.94, cy - Ry * 0.98), ("c", cx + R * 1.06, dome_bot), (cx, dome_bot + Ry * 0.06)], closed=True, n=22)   # w9: a taller bowl
    dm = cv.shape(dome, cv.radial(iron_hi, iron, (cx - R * 0.3, cy - Ry * 0.8), R * 1.3), INK, lw)
    for k in range(-6, 7):   # ribs (suji): longitudes of the dome sphere -> they slide as he turns
        lon = k * 0.24 + B.yaw
        if math.cos(lon) <= 0.02: continue
        pts = [(cx + R * 1.0 * math.sin(lon) * math.sin(t), dome_bot - Ry * 0.66 * math.cos(t) ** 0.9) for t in np.linspace(0.05, math.pi / 2, 12)]
        cv.stroke(pts, "#15151a", R * 0.018, clip=dm, opacity=0.8)
        cv.stroke([(x + R * 0.018, y) for x, y in pts], iron_hi, R * 0.01, clip=dm, opacity=0.6)
    # w9 (user: "you did not make the helmet look very good"): the neck guard (shikoro) flares out wide beside the face in
    # three lacquered tiers, gold-edged with red lacing, like his general's; drawn on the hat card so it can spread past the head
    for side in (-1, 1):
        lon = side * 1.3 + B.yaw
        if math.cos(lon) < -0.45: continue
        xs = cx + R * 0.97 * math.sin(lon)
        for k in range(3):
            yt = dome_bot - Ry * 0.08 + k * Ry * 0.21; ht = Ry * 0.27; e = R * (0.34 + 0.15 * k); x0_ = xs - side * R * 0.06
            pts = smooth([("c", x0_, yt), (x0_ + side * e * 0.55, yt + ht * 0.08), ("c", x0_ + side * e, yt + ht * 0.3), ("c", x0_ + side * e * 1.06, yt + ht * 1.05), (x0_ + side * e * 0.5, yt + ht * 0.95), ("c", x0_, yt + ht * 0.85)], closed=True, n=10)
            tm = cv.shape(pts, cv.grad(iron_hi, iron, (x0_, yt), (x0_, yt + ht)), INK, lw)
            cv.stroke([(x0_, yt + ht * 0.8), (x0_ + side * e * 0.5, yt + ht * 0.9), (x0_ + side * e * 1.04, yt + ht * 1.0)], GOLD, R * 0.04, clip=tm)
            for j in range(1, 6):
                xx = x0_ + side * e * j / 6.0
                cv.stroke([(xx, yt + ht * 0.15), (xx + side * e * 0.04, yt + ht * 0.72)], "#c0322a", R * 0.022, clip=tm, opacity=0.95)
    # gold brow band (koshimaki) with rivets
    band = smooth([("c", cx - R * 1.06, dome_bot - Ry * 0.02), (cx, dome_bot + Ry * 0.1), ("c", cx + R * 1.06, dome_bot - Ry * 0.02), ("c", cx + R * 1.04, dome_bot - Ry * 0.16), (cx, dome_bot - Ry * 0.06), ("c", cx - R * 1.04, dome_bot - Ry * 0.16)], closed=True, n=16)
    bm = cv.shape(band, cv.grad(GOLD_L, GOLD_D, (cx, dome_bot - Ry * 0.16), (cx, dome_bot + Ry * 0.1)), INK, lw)
    for k in range(-7, 8):
        lon = k * 0.21 + B.yaw
        if math.cos(lon) <= 0.1: continue
        x = cx + R * 1.0 * math.sin(lon); y = dome_bot - Ry * 0.04 + Ry * 0.07 * math.cos(lon)
        cv.shape(ellipse(x, y, R * 0.03 * max(0.4, math.cos(lon)), R * 0.03), GOLD_L, INK, R * 0.012)
    # side flaps (fukigaeshi), turned back, gold rimmed
    for side in (-1, 1):
        lon = side * 1.3 + B.yaw
        if math.cos(lon) < -0.3: continue
        x = cx + R * 1.02 * math.sin(lon); y = dome_bot - Ry * 0.02; f = max(0.35, abs(math.cos(lon)))
        pts = smooth([("c", x, y - Ry * 0.16), (x + side * R * 0.42 * f, y - Ry * 0.3), ("c", x + side * R * 0.6 * f, y + Ry * 0.0), (x + side * R * 0.26 * f, y + Ry * 0.16), ("c", x, y + Ry * 0.12)], closed=True, n=10)   # w9: bigger
        fm = cv.shape(pts, iron, INK, lw)
        cv.stroke(pts + [pts[0]], GOLD, R * 0.03, clip=fm)
    # front plate (a gold hexagon mon) + the crest: a gold crescent moon (maedate)
    fx, fy, ff = B.P(0.0, -0.6)
    if ff > 0.05:
        s = R * 0.12
        hexa = [(fx + s * ff * math.cos(a), fy + s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
        hm = cv.shape(hexa, cv.grad(GOLD_L, GOLD_D, (fx, fy - s), (fx, fy + s)), INK, lw * 0.8)
        cv.shape(ellipse(fx, fy, s * 0.42 * ff, s * 0.42), GOLD_D, INK, lw * 0.5, clip=hm)
        # crescent: outer arc minus inner arc, horns up; width foreshortens with the turn
        if getattr(B, "crest", "moon") == "antler": _antlers(cv, B, fx, fy - s * 0.5, ff, lw)
        else:
            # w9: a tall crescent standing up off the front plate, horns high above the bowl (his crests tower over the head)
            V = 1.35; Ro, Ri = R * 1.22, R * 0.98; c0 = fy - s * 0.6 - Ro * V; c1 = c0 - R * 0.24; ff_ = max(0.25, ff)
            cr = [(fx + Ro * ff_ * math.cos(a), c0 + Ro * V * math.sin(a)) for a in np.linspace(math.radians(166), math.radians(14), 40)]
            cr += [(fx + Ri * ff_ * math.cos(a), c1 + Ri * V * math.sin(a)) for a in np.linspace(math.radians(20), math.radians(160), 40)]
            cm = cv.shape(cr, cv.grad(GOLD_L, GOLD_D, (fx - R * 0.8, c0), (fx + R * 0.8, fy)), INK, lw)
            cv.stroke([(fx + (Ro - R * 0.06) * ff_ * math.cos(a), c0 + (Ro - R * 0.06) * V * math.sin(a)) for a in np.linspace(math.radians(150), math.radians(60), 20)], "#fff4c8", R * 0.03, clip=cm, opacity=0.85)
        hm = cv.shape(hexa, cv.grad(GOLD_L, GOLD_D, (fx, fy - s), (fx, fy + s)), INK, lw * 0.8)   # the plate sits over the crescent foot
        cv.shape(ellipse(fx, fy, s * 0.42 * ff, s * 0.42), GOLD_D, INK, lw * 0.5, clip=hm)


def hat_goggles(cv, B):
    """the blacksmith's little square welding mask pushed up on the forehead, on a leather strap round the head"""
    lx, ly, lz, inside = B.local(cv); R = B.R
    strap = inside & (np.abs(ly + 0.42 + 0.05 * lx * lx) < 0.07)
    region(cv, strap, "#5a3a24", ink_w=R * 0.02)
    x, y, f = B.P(0.0, -0.5)
    if f > 0.05:
        w, h = R * 0.36 * f, R * 0.26
        plate = smooth([("c", x - w, y - h), ("c", x + w, y - h), ("c", x + w, y + h), ("c", x - w, y + h)], closed=True, n=4)
        pm = cv.shape(plate, cv.grad("#5c5c66", "#2c2c34", (x, y - h), (x, y + h)), INK, R * 0.035)
        gl = smooth([("c", x - w * 0.7, y - h * 0.55), ("c", x + w * 0.7, y - h * 0.55), ("c", x + w * 0.7, y + h * 0.45), ("c", x - w * 0.7, y + h * 0.45)], closed=True, n=4)
        gm = cv.shape(gl, cv.grad("#3c8a6a", "#14382c", (x - w, y - h), (x + w, y + h)), INK, R * 0.025, clip=pm)
        cv.stroke([(x - w * 0.5, y - h * 0.3), (x - w * 0.1, y - h * 0.3)], "#bff0dc", R * 0.03, clip=gm, opacity=0.8)
        for sx in (-1, 1):
            cv.shape(ellipse(x + sx * w * 0.85, y + h * 0.75, R * 0.03, R * 0.03), "#c0c0c8", INK, R * 0.012)


def hat_hachimaki(cv, B, col="#f6f2ea", dot="#c8302a"):
    """a white headband wrapped round the head with a red sun, knotted at the side; the tails flutter out"""
    lx, ly, lz, inside = B.local(cv); R = B.R
    band = inside & (np.abs(ly + 0.4 + 0.06 * lx) < 0.085)
    bm = region(cv, band, col, ink_w=R * 0.022)
    x, y, f = B.P(0.0, -0.4)
    if f > 0.1: cv.blob(ellipse(x, y, R * 0.07 * f, R * 0.07), dot, clip=bm)
    # knot + tails at his left temple (screen right at yaw 0)
    kx, ky, kf = B.P(0.92, -0.36)
    if kf > -0.4:
        cv.shape(ellipse(kx, ky, R * 0.08, R * 0.07), col, INK, R * 0.025)
        for k, (dx, dy) in enumerate(((0.32, 0.12), (0.26, 0.3))):
            pts = smooth([("c", kx, ky - R * 0.03), (kx + R * dx * 0.6, ky + R * dy * 0.3), ("c", kx + R * dx, ky + R * dy), (kx + R * dx * 0.5, ky + R * dy * 0.6), ("c", kx, ky + R * 0.04)], closed=True, n=8)
            cv.shape(pts, col, INK, R * 0.025)


def hat_jingasa(cv, B):
    """w9 (user: the sleeping guard "doesn't have the hat"): his gate guard's hat, built from pieces like his helmets: a wide
    black-lacquer brim seen a little from above, a low lacquer dome with a gold rim line, a red horsehair tassel fanned out on
    the crown, a gold knob. Everything turns with the head."""
    cx, R, Ry = B.cx, B.R, B.Ry; lw = R * 0.04; sy = math.sin(B.yaw)
    rimy = B.cy - Ry * 0.6; W = R * 1.28; Hb = R * 0.34
    # brim: underside rim (dark), then the top face with a soft sheen
    cv.shape(ellipse(cx + R * 0.05 * sy, rimy + R * 0.05, W, Hb), "#0c0a0e", INK, lw)
    top = ellipse(cx + R * 0.05 * sy, rimy, W * 0.985, Hb * 0.9); m = cv.mask(top)
    cv.paint(m, cv.grad("#3a3640", "#121016", (cx - W * 0.7, rimy - Hb), (cx + W * 0.8, rimy + Hb)))
    cv.blob(ellipse(cx - W * 0.35, rimy - Hb * 0.35, W * 0.38, Hb * 0.16, rot=-0.15), "#ffffff", clip=m, opacity=0.22, blur=R * 0.05)
    for k in range(1, 4):   # lacquer rings on the brim
        cv.stroke(ellipse(cx + R * 0.05 * sy, rimy, W * (1 - k * 0.18), Hb * (0.9 - k * 0.16)) + [ellipse(cx + R * 0.05 * sy, rimy, W * (1 - k * 0.18), Hb * (0.9 - k * 0.16))[0]], "#4a4552", R * 0.012, clip=m, opacity=0.5)
    cv.stroke(top + [top[0]], "#b8903c", R * 0.022, opacity=0.9)   # gold edge
    cv.stroke(top + [top[0]], INK, lw * 0.7)
    # low dome on the brim
    dw, dh = R * 0.66, R * 0.62; dy = rimy - Hb * 0.15
    dome = smooth([("c", cx - dw, dy), (cx - dw * 0.85, dy - dh * 0.75), ("c", cx, dy - dh), (cx + dw * 0.85, dy - dh * 0.75), ("c", cx + dw, dy), (cx, dy + dh * 0.22)], closed=True, n=20)
    md = cv.mask(dome); cv.paint(md, cv.grad("#45404c", "#0e0c12", (cx - dw, dy - dh), (cx + dw, dy)))
    cv.blob(ellipse(cx - dw * 0.35, dy - dh * 0.6, dw * 0.3, dh * 0.14, rot=-0.4), "#ffffff", clip=md, opacity=0.3, blur=R * 0.03)
    cv.stroke(dome + [dome[0]], INK, lw)
    cv.stroke(smooth([(cx - dw * 0.98, dy - dh * 0.05), (cx, dy + dh * 0.2), (cx + dw * 0.98, dy - dh * 0.05)], closed=False, n=16), "#c9a04a", R * 0.03)
    # red tassel fanned on the crown: many fine strokes from a centre, longer toward the sides
    tcx, tcy = cx + R * 0.08 * sy, dy - dh * 0.72
    rng = np.random.default_rng(3)
    for k in range(60):
        a = math.pi * (0.02 + 0.96 * k / 59); L_ = R * (0.6 + 0.14 * rng.random()) * (0.75 + 0.35 * abs(math.cos(a)))
        ex, ey = tcx - math.cos(a) * L_, tcy - math.sin(a) * L_ * 0.5 + R * 0.16
        col = ["#c8261e", "#e0402a", "#9e1a16"][k % 3]
        cv.stroke([(tcx, tcy - R * 0.02), ((tcx + ex) / 2, min(tcy, ey) - R * 0.06), (ex, ey)], col, R * 0.045)
    cv.shape(ellipse(tcx, tcy - R * 0.03, R * 0.09, R * 0.06), "#d8b04a", INK, lw * 0.7)


# ======================= w10 role costumes (his roles, our people) =======================
def _gold_branch(cv, pts, w, lw):
    pts = smooth(pts, closed=False, n=14); cv.stroke(pts, INK, w + lw * 2); cv.stroke(pts, GOLD, w); cv.stroke(pts, GOLD_L, w * 0.35, opacity=0.8)


def _antlers(cv, B, fx, fy, ff, lw):
    """his general's crest (S14): two gold antlers branching up and out off the helmet front, taller than the head"""
    R = B.R; f = max(0.35, ff)
    for sd in (-1, 1):
        x0, y0 = fx + sd * R * 0.12 * f, fy
        main = [(x0, y0), (x0 + sd * R * 0.85 * f, y0 - R * 0.45), (x0 + sd * R * 1.55 * f, y0 - R * 1.35), (x0 + sd * R * 1.5 * f, y0 - R * 2.4)]
        _gold_branch(cv, main, R * 0.07, lw)
        for (t, dx, dy) in ((0.38, -0.25, -0.85), (0.62, -0.3, -0.75), (0.85, -0.35, -0.55)):
            k = int(t * 3); a = main[k]; b = main[k + 1]; fr = t * 3 - k
            px, py = a[0] + (b[0] - a[0]) * fr, a[1] + (b[1] - a[1]) * fr
            _gold_branch(cv, [(px, py), (px + sd * R * dx * 0.5 * f, py + R * dy * 0.6), (px + sd * R * dx * f, py + R * dy)], R * 0.05, lw)


def hat_chonmage(cv, B):
    """S09: his shaved-pate soldier - a small black topknot standing on the crown, dark hair left at the back and sides"""
    lx, ly, lz, inside = B.local(cv); R = B.R
    back = inside & (lz < 0.15) & (ly > -0.55) & (ly < 0.25) & (np.abs(lx) > 0.55)
    region(cv, back, "#2a2224", ink_w=R * 0.025)
    x, y, f = B.P(0.0, -0.97)
    w, h = R * 0.13, R * 0.17
    cv.shape(smooth([("c", x - w, y + h * 0.4), ("c", x - w * 0.9, y - h), ("c", x + w * 0.9, y - h), ("c", x + w, y + h * 0.4)], closed=True, n=6), "#1e1a20", INK, R * 0.035)
    cv.stroke([(x - w * 0.95, y - h * 0.2), (x + w * 0.95, y - h * 0.2)], "#6a6470", R * 0.025)


def hat_redband(cv, B): hat_hachimaki(cv, B, col="#d8342a", dot="#d8342a")


def hat_antler(cv, B):
    B.crest = "antler"; hat_kabuto(cv, B)


def hat_plume(cv, B):
    """his captain's hat (S05): the gate-guard jingasa with a peacock-green plume standing up off the crown"""
    R, Ry = B.R, B.Ry; sy = math.sin(B.yaw); cx = B.cx + R * 0.06 * sy; lw = R * 0.04; rimy = B.cy - Ry * 0.6
    cv.shape(ellipse(cx, rimy + R * 0.05, R * 1.3, R * 0.3, rot=-0.12), "#141218", INK, lw)
    dome = smooth([("c", cx - R * 0.8, rimy), (cx - R * 0.66, rimy - R * 0.36), ("c", cx, rimy - R * 0.46), (cx + R * 0.66, rimy - R * 0.36), ("c", cx + R * 0.8, rimy), (cx, rimy + R * 0.12)], closed=True, n=24)
    dm = cv.shape(dome, cv.grad("#ee4a3a", "#9a1614", (cx - R * 0.6, rimy - R * 0.5), (cx + R * 0.7, rimy)), INK, lw)
    for k in range(-7, 8):   # his pleats fan out from the knob
        cv.stroke([(cx, rimy - R * 0.46), (cx + k * R * 0.12, rimy + R * 0.12)], "#6a0e0c", R * 0.02, clip=dm, opacity=0.75)
    cv.blob(ellipse(cx - R * 0.3, rimy - R * 0.3, R * 0.25, R * 0.06, rot=-0.3), "#ffffff", clip=dm, opacity=0.3, blur=R * 0.03)
    cv.shape(ellipse(cx, rimy - R * 0.46, R * 0.1, R * 0.07), "#d8b04a", INK, lw * 0.7)
    x0, y0 = cx + R * 0.02, rimy - R * 0.5
    # his plume: a broad green feather leaning back, a dark-blue eye near the tip, a spine down the middle
    fx_, fy_ = x0 + R * 0.28, y0 - R * 1.05
    cv.shape(smooth([("c", x0 - R * 0.04, y0), (x0 - R * 0.1, y0 - R * 0.5), (fx_ - R * 0.12, fy_ + R * 0.12), ("c", fx_, fy_), (fx_ + R * 0.1, fy_ + R * 0.2), (x0 + R * 0.16, y0 - R * 0.45), ("c", x0 + R * 0.06, y0)], closed=True, n=30), "#34a070", INK, R * 0.03)
    cv.stroke(smooth([(x0 + R * 0.01, y0), (x0 + R * 0.06, y0 - R * 0.5), (fx_ - R * 0.02, fy_ + R * 0.1)], closed=False, n=10), "#1c5a3c", R * 0.02)
    cv.shape(ellipse(fx_ - R * 0.03, fy_ + R * 0.18, R * 0.07, R * 0.09), "#1e3a8a", INK, R * 0.02)
    cv.blob(ellipse(fx_ - R * 0.03, fy_ + R * 0.18, R * 0.03, R * 0.04), "#6fd0e0")


def hat_redcap(cv, B):
    """S15 left: a flat black-brimmed cap with a red quilted top"""
    R, Ry = B.R, B.Ry; cx = B.cx + R * 0.05 * math.sin(B.yaw); lw = R * 0.04; rimy = B.cy - Ry * 0.62
    cv.shape(ellipse(cx, rimy + R * 0.04, R * 1.18, R * 0.3, rot=-0.08), "#141218", INK, lw)
    dome = smooth([("c", cx - R * 0.8, rimy), (cx - R * 0.7, rimy - R * 0.38), ("c", cx, rimy - R * 0.5), (cx + R * 0.7, rimy - R * 0.38), ("c", cx + R * 0.8, rimy), (cx, rimy + R * 0.12)], closed=True, n=24)
    dm = cv.shape(dome, cv.grad("#e8443a", "#a01a18", (cx - R * 0.6, rimy - R * 0.5), (cx + R * 0.7, rimy)), INK, lw)
    for k in range(-4, 5):
        cv.stroke([(cx + k * R * 0.16, rimy - R * 0.5), (cx + k * R * 0.19, rimy + R * 0.1)], "#7a1010", R * 0.02, clip=dm, opacity=0.7)
    cv.blob(ellipse(cx - R * 0.3, rimy - R * 0.34, R * 0.25, R * 0.06, rot=-0.2), "#ffffff", clip=dm, opacity=0.3, blur=R * 0.03)


def hat_eboshi(cv, B):
    """his court man's tall white conical hat (S12): a tall soft cone on a small brim, grey shading on one side"""
    R, Ry = B.R, B.Ry; cx = B.cx + R * 0.06 * math.sin(B.yaw); lw = R * 0.04; rimy = B.cy - Ry * 0.55
    cv.shape(ellipse(cx, rimy, R * 1.45, R * 0.26), "#d8d6d0", INK, lw)
    top = rimy - R * 2.7
    cone = smooth([("c", cx - R * 0.86, rimy), (cx - R * 0.68, rimy - R * 1.3), (cx - R * 0.42, top + R * 0.22), (cx, top), (cx + R * 0.44, top + R * 0.22), (cx + R * 0.72, rimy - R * 1.3), ("c", cx + R * 0.9, rimy), (cx, rimy + R * 0.1)], closed=True, n=30)
    m = cv.shape(cone, cv.grad("#fbfaf6", "#c9c7c2", (cx - R * 0.5, top), (cx + R * 0.9, rimy)), INK, lw)
    cv.stroke(smooth([(cx - R * 0.86, rimy - R * 0.1), (cx, rimy + R * 0.01), (cx + R * 0.9, rimy - R * 0.1)], closed=False, n=16), GOLD, R * 0.06, clip=m)
    cv.stroke(smooth([(cx - R * 1.45, rimy), (cx, rimy + R * 0.26), (cx + R * 1.45, rimy)], closed=False, n=20), "#b8903c", R * 0.025)
    cv.blob(ellipse(cx - R * 0.3, rimy - R * 1.3, R * 0.12, R * 0.9, rot=0.1), "#ffffff", clip=m, opacity=0.5, blur=R * 0.06)


def body_w10(cv, Bb, S, m, lx, ly, lz, inside):
    """his role costumes painted on the turning torso (per pixel, like the rest of draw_body)"""
    over = S.get("over", []); R = Bb.R; iw = R * 0.03; lon = np.arctan2(lx, lz)
    for key, base_, band_, dot_ in (("do_orange", "#e2622a", "#c8461e", "#f8e6c0"), ("do_brown", "#8a5a2c", "#6e4420", GOLD)):
        if key not in over: continue
        # his ashigaru do (S09/S11): a front plate of laced rows, a dark line and a row of studs on each, zigzag skirt row
        plate = inside & (lz > -0.3) & (np.abs(lx) < 0.88) & (ly > -0.68) & (ly < 0.88)
        pm = region(cv, plate, base_, clip=m, ink_w=iw)
        for r_ in range(6):
            y0 = -0.6 + r_ * 0.25
            if r_ % 2: cv.paint(L(cv, plate & (ly > y0) & (ly < y0 + 0.18), 0.4), band_, clip=pm)
            cv.paint(L(cv, plate & (np.abs(ly - y0) < 0.022), 0.4), "#2a1410", clip=pm)
            if r_ < 5:
                for k in range(-6, 7):
                    ln_ = k * 0.22
                    if math.cos(ln_ + Bb.yaw) <= 0.15 or abs(math.sin(ln_)) > 0.7: continue
                    x, y, f = Bb.P(math.sin(ln_), y0 + 0.125)
                    cv.shape(ellipse(x, y, R * 0.045 * max(0.4, f), R * 0.045), dot_, INK, R * 0.012, clip=pm)
        zz = plate & (ly > 0.66) & (((ly - 0.66) / 0.2) > np.abs(((lon * 4.0) % 1) - 0.5) * 2)
        cv.paint(L(cv, zz, 0.4), "#2a1410", clip=pm, opacity=0.85)
        for sd in (-1, 1):   # shoulder cords
            region(cv, inside & (lz > 0) & (np.abs(lx - sd * 0.5) < 0.06) & (ly < -0.62), GOLD, clip=m, ink_w=iw * 0.7)
        neck = inside & (lz > 0) & (ly < -0.62) & (np.abs(lx) < 0.4)
        region(cv, neck, "#2f8a7a", clip=m, ink_w=iw)
        region(cv, neck & (np.abs(lx) < 0.16 * (-0.62 - ly) / 0.35), "#f4eee0", clip=m, ink_w=iw * 0.7)
    if "do_general" in over:   # S14: black lacquer do, gold row lines and studs, a gold hexagon mon, red yoke
        plate = inside & (ly > -0.7)
        for r_ in range(7):
            y0 = -0.55 + r_ * 0.22
            cv.paint(L(cv, plate & (np.abs(ly - y0) < 0.03), 0.4), GOLD, clip=m)
            for k in range(-6, 7):
                ln_ = k * 0.24
                if math.cos(ln_ + Bb.yaw) <= 0.15: continue
                x, y, f = Bb.P(math.sin(ln_), y0 + 0.1)
                cv.blob(ellipse(x, y, R * 0.028 * max(0.4, f), R * 0.028), GOLD_L, clip=m)
        region(cv, inside & (ly < -0.7), "#b83028", clip=m, ink_w=iw)
        x, y, f = Bb.P(0.0, -0.25)
        if f > 0.1:
            s_ = R * 0.2; hexa = [(x + s_ * f * math.cos(a), y + s_ * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
            hm = cv.shape(hexa, cv.grad(GOLD_L, GOLD_D, (x, y - s_), (x, y + s_)), INK, iw)
            cv.shape(ellipse(x, y, s_ * 0.4 * f, s_ * 0.4), GOLD_D, INK, iw * 0.6, clip=hm)
    if "court_panel" in over:   # S12: cream robe with an orange centre panel striped dark
        pan = inside & (lz > 0) & (np.abs(lx) < 0.26) & (ly > -0.66)
        pm = region(cv, pan, "#e06a2a", clip=m, ink_w=iw)
        for r_ in range(12):
            cv.paint(L(cv, pan & (np.abs(ly - (-0.55 + r_ * 0.14)) < 0.025), 0.4), "#3a1c14", clip=pm)
        cv.paint(L(cv, pan & (np.abs(np.abs(lx) - 0.2) < 0.025), 0.4), "#3a1c14", clip=pm)
        vv = inside & (lz > 0) & (ly < -0.62) & (np.abs(lx) < 0.3 * (-0.62 - ly) / 0.38 + 0.02)
        region(cv, vv, "#f8f4ea", clip=m, ink_w=iw)
    if "front_cream" in over:   # S05 captain: the cream under-robe showing down one side of the front
        region(cv, inside & (lz > 0) & (lx > -0.42) & (lx < -0.12) & (ly > -0.9), "#efe2c4", clip=m, ink_w=iw)
    if "strap_light" in over:   # S15 left: a cream sash over the shoulder, cream belt line
        for sd in (-1, 1):   # his: two cream braces down the front
            region(cv, inside & (lz > 0) & (np.abs(lx - sd * (0.42 + 0.06 * ly)) < 0.06) & (ly > -0.95) & (ly < 0.3), "#e6dcc2", clip=m, ink_w=iw)
        region(cv, inside & (np.abs(ly - 0.3) < 0.045), "#e6dcc2", clip=m, ink_w=iw)


HATS = dict(kasa=hat_kasa, kabuto=hat_kabuto, goggles=hat_goggles, hachimaki=hat_hachimaki, jingasa=hat_jingasa,
            chonmage=hat_chonmage, redband=hat_redband, antler=hat_antler, plume=hat_plume, redcap=hat_redcap, eboshi=hat_eboshi)


def export_hat(name, hat):
    """w9: an extra hat for one shot (S06's guard): flat3/<name>_hat_<hat>_<tag>.png at every yaw, head-relative like HAT_RECT"""
    old = json.load(open(os.path.join(HERE, "flat2", "parts.json")))[name]; S = dict(old["S"]); vec.SS = 3
    R = S["head"][0] / 2 * PPM; tw, th = int(round(HAT_RECT["w"] * PPM)), int(round(HAT_RECT["h"] * PPM)); tcx, tcy = -HAT_RECT["x0"] * PPM, -HAT_RECT["y0"] * PPM
    for yd in YAWS:
        tag = f"y{yd:+d}".replace("+", "p").replace("-", "m")
        cv = Canvas(tw, th); Bh = Form(tcx, tcy, R, R * HEAD_RY, head_shape(name), yaw=math.radians(_clamp(yd, HEAD_MAX))); HATS[hat](cv, Bh)
        _save(cv, os.path.join(F3, f"{name}_hat_{hat}_{tag}.png"), normal_rad=0.04 * PPM)
    print("hat", name, hat)
HAT_ON_HEAD = {"goggles", "hachimaki", "chonmage", "redband"}   # wrap the head: drawn on the head card itself


# ======================= body =======================
def draw_body(cv, Bb, C):
    S = C["body"]; col = S["col"]
    sil = Bb.sil() if hasattr(Bb, 'sil') else egg(Bb.cx, Bb.cy, Bb.R, Bb.Ry, wob=((2, 0.012, 0.2), (3, 0.007, 1.0)), top_flat=-0.02, jaw=0.06)
    m = cv.mask(sil)
    lx, ly, lz, inside = Bb.local(cv); lon = np.arctan2(lx, lz)
    cv.paint(m, col)
    pc = S["pat_col"]; p = S["pat"]
    if p == "pinstripe":
        cv.paint(L(cv, inside & (np.abs(np.sin(lon * 22.0)) < 0.2), 0.4), pc, clip=m, opacity=0.85)
    elif p == "plaid":
        g = inside & ((np.abs(np.sin(lon * 9.0)) < 0.12) | (np.abs(np.sin(ly * 15.0)) < 0.12))
        cv.paint(L(cv, g, 0.4), pc, clip=m, opacity=0.85)
    elif p == "dots":   # w10 captain: small pale dots on the robe
        d = inside & ((((lon * 7.0) % 1) - 0.5) ** 2 + (((ly * 7.0 + 0.5 * (np.floor(lon * 7.0) % 2)) % 1) - 0.5) ** 2 < 0.03)
        cv.paint(L(cv, d, 0.4), pc, clip=m, opacity=0.9)
    elif p == "diamond":   # small gold diamonds on a field (a lord's brocade)
        d = inside & ((np.abs(((lon * 5.0) % 1) - 0.5) + np.abs(((ly * 5.0) % 1) - 0.5)) < 0.13)
        cv.paint(L(cv, d, 0.4), pc, clip=m, opacity=0.9)
    elif p == "lamellar":   # rows of lacquered scales laced with dark cord, gold studs on every row
        rows = 6
        for r_ in range(rows):
            y0 = -0.75 + r_ * 0.3
            row = inside & (ly > y0) & (ly < y0 + 0.27)
            lace = row & (np.abs(np.sin(lon * 26.0)) < 0.3)
            cv.paint(L(cv, lace, 0.4), pc, clip=m, opacity=0.9)
            sep = inside & (np.abs(ly - (y0 + 0.285)) < 0.03)
            cv.paint(L(cv, sep, 0.4), "#2a1414", clip=m)
            for k in range(-8, 9):
                ln_ = k * 0.36
                if math.cos(ln_ + Bb.yaw) <= 0.08: continue
                x, y, f = Bb.P(math.sin(ln_), y0 + 0.05)
                cv.shape(ellipse(x, y, Bb.R * 0.035 * max(0.4, f), Bb.R * 0.035), GOLD, INK, Bb.R * 0.012, clip=m)
    if p == "lamellar":   # w9g (user: S05 "the samurai is not facing to the side"): the sode, a big laced shoulder plate on each
        # side of the do. Painted per pixel in the body's own frame, so at yaw 0 it is a sliver on the silhouette and side-on it
        # fills the turned side: the armour then reads as seen from the side, not the front
        for sd in (-1, 1):
            so = inside & (sd * lx > 0.55) & (ly > -0.74) & (ly < 0.06) & (np.abs(lz + 0.08) < 0.5)
            sm = region(cv, so, mix(col, "#000000", 0.22), clip=m, ink_w=Bb.R * 0.06)
            for r_ in range(4):
                y0 = -0.62 + r_ * 0.17
                cv.paint(L(cv, so & (np.abs(ly - y0) < 0.026), 0.4), "#1a0c10", clip=sm)
                cv.paint(L(cv, so & (ly > y0) & (ly < y0 + 0.15) & (np.abs(np.sin(lz * 34.0)) < 0.3), 0.4), "#4a6cc8", clip=sm, opacity=0.95)
            rim = so & ((sd * lx < 0.62) | (np.abs(lz + 0.08) > 0.42) | (ly > -0.02) | (ly < -0.6))
            cv.paint(L(cv, rim, 0.4), GOLD, clip=sm)
            cv.paint(L(cv, so & (np.abs(ly + 0.6) < 0.018), 0.4), "#1a0c10", clip=sm)
    over = S.get("over", [])
    if "haori" in over:   # an open haori: a cream under-robe panel down the front, gold-edged lapels
        pan = inside & (lz > 0.0) & (np.abs(lx) < 0.24 + 0.06 * (ly + 1))
        pm_ = region(cv, pan, "#efe2c4", clip=m, ink_w=Bb.R * 0.03)
        for sd in (-1, 1):
            ed = inside & (lz > 0.0) & (np.abs(lx - sd * (0.26 + 0.06 * (ly + 1))) < 0.035)
            region(cv, ed, GOLD, clip=m)
        vv = inside & (lz > 0.0) & (ly < -0.45) & (np.abs(lx) < 0.12 * (-0.45 - ly) / 0.5)
        region(cv, vv, "#f8f4ea", clip=pm_, ink_w=Bb.R * 0.02)
    if "apron_full" in over:   # a cook's white apron over the front, tied at the waist
        ap = inside & (lz > 0.25) & (ly > -0.55) & (np.abs(lx) < 0.62 + 0.25 * ly)
        region(cv, ap, "#f4efe6", clip=m, ink_w=Bb.R * 0.03)
    if "apron" in over:        # blacksmith's leather apron with rivets
        ap = inside & (lz > 0.3) & (ly > -0.35) & (np.abs(lx) < 0.55)
        am = region(cv, ap, "#4a2e1c", clip=m, ink_w=Bb.R * 0.03)
        for (u, v) in ((-0.42, -0.25), (0.42, -0.25), (-0.42, 0.3), (0.42, 0.3)):
            x, y, f = Bb.P(u, v)
            if f > 0.1: cv.shape(ellipse(x, y, Bb.R * 0.035 * f, Bb.R * 0.035), "#c8c8d0", INK, Bb.R * 0.012, clip=am)
    body_w10(cv, Bb, S, m, lx, ly, lz, inside)
    if S.get("collar"):   # the crossed kimono collar (left over right) with the white under-collar, per pixel
        for (u0, u1, side) in ((-0.48, 0.2, 1), (0.48, -0.06, -1)):
            t = np.clip((ly + 0.97) / 0.97, 0, 1); cxl = u0 + (u1 - u0) * t
            cl = inside & (lz > 0.05) & (ly > -0.97) & (ly < 0.0) & (np.abs(lx - cxl) < 0.075)
            region(cv, cl, S["collar"], clip=m, ink_w=Bb.R * 0.03)
            if "gold_trim" in over:
                gt = inside & (lz > 0.05) & (ly > -0.97) & (ly < 0.0) & (np.abs(lx - (cxl + side * 0.105)) < 0.03)
                region(cv, gt, GOLD, clip=m)
    if "gold_top" in over:
        gt = inside & (ly < -0.62)
        region(cv, gt, cv.grad(GOLD_L, GOLD_D, (Bb.cx, Bb.cy - Bb.Ry), (Bb.cx, Bb.cy - Bb.Ry * 0.6)), clip=m, ink_w=Bb.R * 0.03)
    if "chest_guard" in over:  # archer's black lacquer chest guard with a gold rim
        cg = inside & (lz > 0.0) & (ly > -0.62) & (ly < -0.05) & (lx > -0.2)
        gm = region(cv, cg, "#1e1e24", clip=m, ink_w=Bb.R * 0.03)
        rim = cg & ~(inside & (lz > 0.0) & (ly > -0.56) & (ly < -0.1) & (lx > -0.14))
        region(cv, rim, GOLD, clip=gm)
    if "strap" in over or "strap_dark" in over:   # a strap across the chest from his right shoulder to his left hip (rope / leather)
        dk = "strap_dark" in over
        d = np.abs(ly - (-lx * 0.95 - 0.1))
        sp = inside & (lz > -0.1) & (d < 0.085) & (ly > -0.9) & (ly < 0.18)
        sm = region(cv, sp, "#3a2418" if dk else "#8a5a30", clip=m, ink_w=Bb.R * 0.03)
        if not dk:
            tw = sp & (np.abs(np.sin((lx + ly) * 38.0)) < 0.35)
            cv.paint(L(cv, tw, 0.4), "#5a361a", clip=sm, opacity=0.8)
        else:
            for u_ in (-0.3, 0.05):
                x, y, f = Bb.P(u_, -u_ * 0.95 - 0.1)
                if f > 0.1: cv.shape(ellipse(x, y, Bb.R * 0.04 * f, Bb.R * 0.04), GOLD, INK, Bb.R * 0.012, clip=m)
    if "kesa" in over:        # monk's saffron kesa over the left shoulder
        d = np.abs(ly - (lx * 1.1 - 0.15))
        kp = inside & (d < 0.24) & (ly > -1)
        km = region(cv, kp, "#e0962a", clip=m, ink_w=Bb.R * 0.03)
        gr = kp & ((np.abs(np.sin(lx * 9.0)) < 0.08) | (np.abs(np.sin(ly * 9.0)) < 0.08))
        cv.paint(L(cv, gr, 0.4), "#a8641a", clip=km, opacity=0.8)
    b = S.get("belt")
    if b:
        kind, bc = b; band = inside & (ly > 0.16) & (ly < 0.36)
        bm = region(cv, band, bc, clip=m, ink_w=Bb.R * 0.03)
        if kind == "rope":
            cv.paint(L(cv, band & (np.abs(np.sin(lon * 30.0 + ly * 40.0)) < 0.28), 0.4), mix(bc, "#000000", 0.35), clip=bm, opacity=0.8)
        else:   # cloth sash: a soft fold line + a knot at the front
            cv.paint(L(cv, band & (np.abs(ly - 0.26) < 0.012), 0.4), mix(bc, "#000000", 0.3), clip=bm, opacity=0.7)
            x, y, f = Bb.P(0.25, 0.26)
            if f > 0.1:
                cv.shape(ellipse(x, y, Bb.R * 0.09 * f, Bb.R * 0.08), mix(bc, "#ffffff", 0.08), INK, Bb.R * 0.025)
                for dx, rot in ((-0.05, 0.3), (0.06, -0.25)):
                    cv.shape(smooth([("c", x + Bb.R * dx * f, y + Bb.R * 0.05), (x + Bb.R * (dx * 1.6) * f, y + Bb.R * 0.22), ("c", x + Bb.R * (dx * 2.0 + 0.02) * f, y + Bb.R * 0.3), (x + Bb.R * dx * 0.5 * f, y + Bb.R * 0.18)], closed=True, n=8), mix(bc, "#ffffff", 0.05), INK, Bb.R * 0.022)
    cr = S.get("crest")
    if cr:
        kind, cc = cr; x, y, f = Bb.P(0.52, -0.4) if kind != "mon" else Bb.P(0.0, -0.1)
        if f > 0.12:
            r = Bb.R * (0.15 if kind != "mon" else 0.19)
            cm = cv.shape(ellipse(x, y, r * f, r), cc, INK, Bb.R * 0.03, clip=m)
            ic = mix(col, "#000000", 0.1) if kind != "mon" else "#6e1612"
            if kind == "cross":
                cv.stroke([(x - r * 0.55 * f, y), (x + r * 0.55 * f, y)], col, r * 0.24, clip=cm); cv.stroke([(x, y - r * 0.55), (x, y + r * 0.55)], col, r * 0.24, clip=cm)
            else:   # three-comma mon (tomoe-like dots) in the disc
                for k in range(3):
                    a = k * 2.094 + 0.3
                    cv.blob(ellipse(x + r * 0.36 * f * math.cos(a), y + r * 0.36 * math.sin(a), r * 0.24 * f, r * 0.24), ic, clip=cm)
    if "beads" in over:   # prayer beads round the neck
        for k in range(-11, 12):
            u = k / 11.5 * 0.85; v = -0.86 + 0.5 * (1 - (k / 11.5) ** 2) ** 0.5 * 0.8
            x, y, f = Bb.P(u, v)
            if f > 0.05: cv.shape(ellipse(x, y, Bb.R * 0.05 * max(0.5, f), Bb.R * 0.05), "#5a2e1c", INK, Bb.R * 0.012)
    nx_ = (cv.X - Bb.cx) / Bb.R; ny_ = (cv.Y - Bb.cy) / Bb.Ry
    # his painted-on shine: one soft light streak down the lit side, a few cloth fold lines (kept subtle)
    rr_ = np.hypot(nx_ + 0.1, ny_ * 0.9)
    cv.paint(L(cv, (rr_ > 0.6) & (rr_ < 0.74) & (nx_ < -0.25) & (ny_ > -0.7) & (ny_ < 0.5), Bb.R * 0.05), "#ffffff", clip=m, opacity=0.22)
    fc = mix(col, "#000000", 0.45)
    for fp in (((0.16, 0.5), (0.24, 0.68), (0.27, 0.88)), ((-0.32, 0.56), (-0.37, 0.72), (-0.38, 0.88)), ((0.6, -0.15), (0.66, 0.08))):
        cv.stroke(smooth(Bb.path(fp), closed=False, n=8), fc, Bb.R * 0.028, clip=m, opacity=0.5)
    cv.paint(L(cv, (nx_ * 0.85 + ny_ * 0.35) > 0.5, Bb.R * 0.14), "#000000", clip=m, opacity=0.16)   # shadow side
    ink(cv, sil, Bb.R * 0.1, seed=5)
    return m


# ======================= assembly =======================
def figure(name, yaw, ex="neutral", size=440):
    C = CAST[name]; cv = Canvas(size, int(size * 1.75)); R = size * 0.27
    Bb = Form(size / 2, size * 1.2, R * 0.78, R * 1.2, body_shape(name), yaw=yaw)
    draw_body(cv, Bb, C)
    B = Form(size / 2, size * 0.72, R, R * HEAD_RY, head_shape(name), yaw=yaw)
    if C["hat"] == "kabuto": hat_kabuto_back(cv, B)   # neck guard tiers go BEHIND the head
    draw_head(cv, B, C)
    if C["hat"] in HAT_ON_HEAD: HATS[C["hat"]](cv, B)
    face(cv, B, ex); draw_fhair_front(cv, B, C)
    if C["hat"] and C["hat"] not in HAT_ON_HEAD: HATS[C["hat"]](cv, B)
    return cv.out()


def sheet(tag):
    names = list(CAST); yaws = [0, 25, 50, 75]; size = 300
    exs = ["neutral", "happy", "smug", "angry", "scared", "surprised", "talk", "asleep"]
    W = len(yaws) * size + 40 + len(exs) // 2 * 170; H = len(names) * int(size * 1.75)
    sh = Image.new("RGBA", (W, H), (70, 82, 104, 255)); d = ImageDraw.Draw(sh)
    for i, n in enumerate(names):
        y0 = i * int(size * 1.75)
        for j, yw in enumerate(yaws):
            sh.alpha_composite(figure(n, math.radians(yw), "neutral", size), (j * size, y0))
        for k, e in enumerate(exs):
            C = CAST[n]; cv = Canvas(170, 170); B = Form(85, 92, 62, 58, head_shape(n), 0.0)
            draw_head(cv, B, C)
            if C["hat"] in HAT_ON_HEAD: HATS[C["hat"]](cv, B)
            face(cv, B, e); draw_fhair_front(cv, B, C)
            sh.alpha_composite(cv.out(), (len(yaws) * size + 40 + (k % 4) * 170, y0 + 60 + (k // 4) * 190))
        d.text((8, y0 + 8), n, fill=(255, 255, 255))
    p = os.path.join(W8, f"cast_sheet_{tag}.png"); sh.save(p); print(p)


# ======================= export to the puppet system =======================
PPM = 1500.0
YAWS = (-90, -75, -50, -25, 0, 25, 50, 75, 90)
# w9 side views (user 2026-11-20: "the person is not facing to the side"): his side views turn the body fully but keep
# the face whole, bunched at the front edge. Head (hair/hat) turns at most HEAD_MAX, the face features at most FACE_MAX.
HEAD_MAX, FACE_MAX = 68.0, 48.0
# w10 proportions measured on his frames (spec_w10.json): heads about round (a touch taller), torsos narrow straight pills
HEAD_RY = float(os.environ.get("HEAD_RY", "1.0")); BODY_W = float(os.environ.get("BODY_W", "0.72"))
def _clamp(yd, mx): return math.copysign(min(abs(yd), mx), yd)
HAT_RECT = dict(x0=-0.66, y0=-1.15, w=1.32, h=1.45)   # w10: taller for the eboshi / antlers   # relative to the head centre (m, y down)


def _save(cv, path, normal_rad=None):
    im = cv.out(); im.save(path)
    if normal_rad:
        from flat_paint import normal_map
        normal_map(np.asarray(im, float)[..., 3] / 255.0, path[:-4] + "_n.png", rad=normal_rad)


def export(name):
    old = json.load(open(os.path.join(HERE, "flat2", "parts.json")))[base_of(name)]; S = dict(old["S"]); C = CAST[name]
    vec.SS = 3
    hr = old["head"]; R = S["head"][0] / 2 * PPM
    hw, hh = int(round(hr["w"] * PPM)), int(round(hr["h"] * PPM)); hcx, hcy = -hr["x0"] * PPM, -hr["y0"] * PPM
    Rb = S["head"][0] / 2 * C.get("bw", BODY_W); S["bodyw"] = C.get("bw", BODY_W)
    if "bh" in C: S["H"] = C["bh"] * S["head"][0]   # w10: his body height and leg length per role, in head widths
    if "lg" in C: S["legs"] = C["lg"] * S["head"][0]
    H = S["H"]   # w10: his torsos measured ~0.7-0.9 of the head's width (spec_w10)
    br = dict(x0=-Rb * 1.22, y0=-0.03, w=Rb * 2.44, h=H + 0.08)
    bw, bh = int(round(br["w"] * PPM)), int(round(br["h"] * PPM)); bcx, bcy = -br["x0"] * PPM, (-br["y0"] + H / 2) * PPM
    tw, th = int(round(HAT_RECT["w"] * PPM)), int(round(HAT_RECT["h"] * PPM)); tcx, tcy = -HAT_RECT["x0"] * PPM, -HAT_RECT["y0"] * PPM
    hat = C["hat"] if C["hat"] and C["hat"] not in HAT_ON_HEAD else None
    meta = dict(S=S, yaws={}, body=None, head=None, hat=None, faces={}, knot=None, v=8)
    S["hat"] = hat; S["hat8"] = C["hat"]
    for yd in YAWS:
        yaw = math.radians(yd); tag = f"y{yd:+d}".replace("+", "p").replace("-", "m")
        rec = {}
        cv = Canvas(bw, bh); Bb = Form(bcx, bcy, Rb * PPM, H / 2 * PPM, body_shape(name), yaw=yaw); draw_body(cv, Bb, C)
        p = f"{name}_body_{tag}.png"; _save(cv, os.path.join(F3, p), normal_rad=0.05 * PPM); rec["body"] = dict(png=p, **br)
        B = Form(hcx, hcy, R, R * HEAD_RY, head_shape(name), yaw=math.radians(_clamp(yd, HEAD_MAX)))
        Bf = Form(hcx, hcy, R, R * HEAD_RY, head_shape(name), yaw=math.radians(_clamp(yd, FACE_MAX)))
        cv = Canvas(hw, hh)
        if C["hat"] == "kabuto": hat_kabuto_back(cv, B)
        draw_head(cv, B, C)
        if C["hat"] in HAT_ON_HEAD: HATS[C["hat"]](cv, B)
        p = f"{name}_head_{tag}.png"; _save(cv, os.path.join(F3, p), normal_rad=0.06 * PPM); rec["head"] = dict(png=p, x0=hr["x0"], y0=hr["y0"], w=hr["w"], h=hr["h"])
        rec["faces"] = {}
        for ex in EXPR:
            cv = Canvas(hw, hh); face(cv, Bf, ex); draw_fhair_front(cv, B, C)
            p = f"{name}_face_{ex}_{tag}.png"; cv.out().save(os.path.join(F3, p)); rec["faces"][ex] = p
        if hat:
            cv = Canvas(tw, th); Bh = Form(tcx, tcy, R, R * HEAD_RY, head_shape(name), yaw=math.radians(_clamp(yd, HEAD_MAX))); HATS[hat](cv, Bh)
            p = f"{name}_hat_{tag}.png"; _save(cv, os.path.join(F3, p), normal_rad=0.04 * PPM); rec["hat"] = dict(png=p, rel="head", **HAT_RECT)
        meta["yaws"][str(yd)] = rec
        print(name, yd, flush=True)
    z = meta["yaws"]["0"]; meta.update(body=z["body"], head=z["head"], faces=z["faces"], hat=z.get("hat"))
    json.dump(meta, open(os.path.join(F3, f"{name}.json"), "w"), indent=1)


def merge_parts():
    allp = {}
    for n in CAST:
        f = os.path.join(F3, f"{n}.json")
        if os.path.exists(f): allp[n] = json.load(open(f))
    old = json.load(open(os.path.join(HERE, "flat2", "parts.json")))
    import shutil
    for k in ("_hand", "_foot"):   # the stick limbs' hands and feet carry over unchanged
        allp[k] = old[k]
        for f in (old[k]["png"], old[k]["png"][:-4] + "_n.png"):
            if os.path.exists(os.path.join(HERE, "flat2", f)): shutil.copy(os.path.join(HERE, "flat2", f), os.path.join(F3, f))
    json.dump(allp, open(os.path.join(F3, "parts.json"), "w"), indent=1); print("parts", list(allp))


if __name__ == "__main__":
    if sys.argv[1] == "sheet": sheet(sys.argv[2] if len(sys.argv) > 2 else "v1")
    elif sys.argv[1] == "export":
        for n in sys.argv[2:]: export(n)
    elif sys.argv[1] == "merge": merge_parts()
    elif sys.argv[1] == "hat": export_hat(sys.argv[2], sys.argv[3])
