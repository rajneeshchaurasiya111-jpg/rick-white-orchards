"""w10: the other five role characters, hand-built the same way as the S09 soldier in rick10.py.
Rules (user, w10): no straight lines; clothes ARE the body (one bean, one outline); a black copy of the body sits a little
off centre behind it so the outline goes thick on one side; arms/legs are thick ink noodles growing out of the body;
loose and drawn, not engineered. Every layout below is measured off his frame (world/w10_chars/_his_<shot>_<id>.png),
in head units (R = 1, origin at the head centre, y down)."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vec import smooth, ellipse, INK, mix
from rick10 import part, Pen, head, eye, brow, underrobe, bow, noodle, hand, foot, GOLD, GOLD_D, GOLD_L, cords

LW = 0.09   # limb thickness (user: arms were too skinny)


def hband(pn, clip, x0, x1, ya, yb, fill, a=0.04, opacity=1.0):
    """a band round the body between two bowed edges"""
    pn.blob(bow(x0, x1, ya, a) + bow(x0, x1, yb, a, seed=1.3)[::-1], fill, clip=clip, n=0, opacity=opacity)


def reink(pn, lw=0.055):
    pn.cv.stroke(pn.body_outline + [pn.body_outline[0]], INK, pn.w(lw))


def side_shade(pn, m, x, y, rx, ry, op=0.3):
    pn.eblob(x, y, rx, ry, "#000000", clip=m, opacity=op, blur=0.14)


def hair(pn, m, pts, col="#2a2530", n=10):
    pn.blob(pts, col, clip=m, n=n)


def lids_eye(pn, x, y, w=0.09, h=0.12, tilt=0.0, m=None, cut=0.45):
    eye(pn, x, y, w, h, tilt, clip=m, lid_ext=0.2, cut=cut)


def open_mouth(pn, x, y, rx, ry, rot=0.0, m=None):
    """small open shout/gasp: dark red oval, pink tongue low in it"""
    mm = pn.cv.shape(ellipse(pn.ox + x * pn.R, pn.oy + y * pn.R, rx * pn.R, ry * pn.R, rot=rot), "#6a1c24", INK, pn.w(0.045), clip=m)
    pn.eblob(x + 0.01, y + ry * 0.55, rx * 0.7, ry * 0.45, "#ec7a82", clip=mm)
    pn.cv.stroke(ellipse(pn.ox + x * pn.R, pn.oy + y * pn.R, rx * pn.R, ry * pn.R, rot=rot) + [ellipse(pn.ox + x * pn.R, pn.oy + y * pn.R, rx * pn.R, ry * pn.R, rot=rot)[0]], INK, pn.w(0.045))


def gold_line(pn, pts, lw=0.12, clip=None):
    """a gold bar with an ink edge and a light streak (antlers, trims)"""
    pn.line(pts, lw, INK, clip=clip); pn.line(pts, lw * 0.62, GOLD, clip=clip)
    pn.line([(x - lw * 0.12, y - lw * 0.12) for x, y in pts], lw * 0.18, GOLD_L, clip=clip, opacity=0.9)


# ================= S05 captain (his head R = 112 px, centre (251, 255) in the 560x896 crop) =================
def captain(cv, ox, oy, R):
    pn = Pen(cv, ox, oy, R)
    part(pn, "limbs")
    noodle(pn, [(0.44, 2.7), (0.1, 3.88), (-0.05, 5.04)], LW); foot(pn, -0.08, 5.06, 1)
    noodle(pn, [(0.84, 2.65), (0.72, 3.97), (1.05, 5.36)], LW); foot(pn, 1.05, 5.38, 1)
    noodle(pn, [(0.05, 1.05), (-0.35, 1.5), (-0.72, 1.66)], LW); hand(pn, -0.76, 1.68, 0.12)   # the far arm, behind the bomb
    part(pn, "body")
    mb = underrobe(pn, -0.2, 1.42, 0.72, 2.84, col="#6e2463", back=(0.1, 0.05, 1.03))
    # his purple robe: a dark dot pattern all over
    for yy in np.arange(0.8, 2.9, 0.16):
        for xx in np.arange(-0.4, 1.7, 0.16):
            pn.eblob(xx + (0.08 if int(yy / 0.16) % 2 else 0), yy, 0.022, 0.022, "#4e1648", clip=mb, opacity=0.85)
    # cream inner robe down his front-left, one fold line
    pn.blob([(-0.45, 0.6), (0.18, 0.66), (0.1, 1.4), (0.16, 2.2), (0.12, 3.0), (-0.45, 3.0)], pn.grad("#f4ead2", "#d8c8a6", (-0.3, 0.7), (0.15, 2.8)), clip=mb, n=10)
    pn.line([(0.16, 0.7), (0.1, 1.5), (0.16, 2.3), (0.12, 2.9)], 0.03, INK, clip=mb)
    pn.line([(-0.05, 1.0), (-0.08, 1.6), (-0.04, 2.4)], 0.015, "#b8a37e", clip=mb, opacity=0.8)
    # red sash, rising a little to the right
    sash = [(-0.5, 1.82), (0.4, 1.76), (1.0, 1.68), (1.7, 1.6), (1.7, 1.83), (1.0, 1.92), (0.4, 2.0), (-0.5, 2.06)]
    pn.blob(sash, pn.grad("#ee4a3a", "#b8231c", (0, 1.62), (0, 2.05)), clip=mb, n=12)
    pn.line([(-0.5, 1.84), (0.4, 1.78), (1.0, 1.7), (1.7, 1.62)], 0.012, "#ff9a80", clip=mb, opacity=0.7)
    side_shade(pn, mb, 1.5, 1.8, 0.3, 1.3, 0.35)
    reink(pn)
    pn.line([(-0.5, 1.82), (0.4, 1.76), (1.0, 1.68), (1.45, 1.62)], 0.022, INK, clip=mb, opacity=0.8)
    pn.line([(-0.5, 2.06), (0.4, 2.0), (1.0, 1.92), (1.45, 1.85)], 0.022, INK, clip=mb, opacity=0.8)
    # the bow knot and its tails hanging off the left of the body
    pn.shape([(-0.23, 1.93), (-0.44, 1.82), (-0.48, 2.05), (-0.25, 2.0)], "#d8332a", lw=0.035, n=16)
    pn.shape([(-0.2, 1.98), (-0.3, 2.3), (-0.26, 2.62), (-0.14, 2.6), (-0.13, 2.3)], "#c42a22", lw=0.035, n=16)
    pn.shape([(-0.12, 1.98), (-0.05, 2.3), (0.0, 2.52), (0.08, 2.48), (0.0, 2.2)], "#d8332a", lw=0.035, n=16)
    pn.ell(-0.18, 1.98, 0.07, 0.065, "#e23a2e", lw=0.035)
    part(pn, "prop")
    # the bomb, held in both hands
    pn.ell(-0.41, 1.38, 0.37, 0.36, pn.radial("#5a5660", "#141218", (-0.55, 1.2), 0.45), lw=0.05)
    pn.eblob(-0.55, 1.22, 0.09, 0.06, "#c9c4d0", opacity=0.75, rot=-0.6, blur=0.02)
    part(pn, "limbs")
    hand(pn, -0.76, 1.68, 0.12)   # the far hand shows at the bomb's lower left
    noodle(pn, [(0.71, 0.94), (0.82, 1.5), (-0.05, 1.88)], LW); hand(pn, -0.05, 1.88, 0.12)   # near arm crosses the robe
    # head
    part(pn, "head")
    m = head(pn)
    hair(pn, m, [(0.0, -1.2), (1.1, -1.1), (1.1, -0.3), (0.95, -0.28), (0.8, -0.45), (0.6, -0.4), (0.4, -0.5), (0.2, -0.45), (0.02, -0.55)])
    part(pn, "face")
    brow(pn, -0.7, -0.16, -0.25, -0.38, bend=0.03, th=0.1, clip=m)
    for (gx, gy, px, py) in ((-0.35, 0.22, -0.3, 0.25), (0.05, -0.03, 0.11, 0.04)):   # round glasses, small pupils
        pn.ell(gx, gy, 0.2, 0.2, "#ffffff", lw=0.06, clip=m); pn.eblob(px, py, 0.055, 0.055, INK)
    pn.line([(-0.16, 0.14), (-0.08, 0.06), (-0.14, 0.02)], 0.05, clip=m)
    open_mouth(pn, 0.08, 0.46, 0.21, 0.14, rot=-0.35, m=m)
    part(pn, "head")
    pn.shape([(0.14, 0.64), (0.4, 0.58), (0.36, 0.72), (0.3, 0.96), (0.2, 0.8)], "#1e1a22", lw=0.02, n=10)   # goatee tuft
    part(pn, "face")
    # sweat drop
    pn.shape([(-0.79, -0.08), (-0.68, 0.12), (-0.66, 0.26), (-0.79, 0.34), (-0.92, 0.26), (-0.9, 0.12)], pn.grad("#cfe9ff", "#5aa8e8", (-0.79, -0.05), (-0.79, 0.34)), lw=0.04, n=24)
    pn.eblob(-0.75, 0.22, 0.03, 0.05, "#ffffff", opacity=0.9)
    for p in (((-1.45, 0.5), (-1.25, 0.5)), ((-1.3, 0.85), (-1.15, 0.72)), ((1.15, -0.65), (1.3, -0.73)), ((1.25, -0.25), (1.45, -0.28))):   # shake lines
        pn.line([p[0], ((p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2 - 0.01), p[1]], 0.045)
    part(pn, "hat")
    # his official's hat: a thin black brim, black crown, red fringed top, gold knob, a peacock plume
    rot = -0.48
    pn.ell(-0.3, -0.6, 1.38, 0.17, pn.grad("#3a3640", "#141218", (-0.3, -0.75), (-0.3, -0.45)), lw=0.045, rot=rot)
    pn.cv.stroke(ellipse(pn.ox - 0.3 * R, pn.oy - 0.6 * R, 1.3 * R, 0.12 * R, rot=rot)[20:60], "#d6a64a", pn.w(0.02))
    pn.ell(-0.33, -0.78, 0.7, 0.24, "#1e1a22", lw=0.045, rot=rot)
    cr = [(-0.33 + 0.7 * math.cos(a) * math.cos(rot) - 0.36 * math.sin(a) * math.sin(rot), -0.92 + 0.7 * math.cos(a) * math.sin(rot) + 0.36 * math.sin(a) * math.cos(rot))
          for a in np.linspace(math.pi, 2 * math.pi, 24)]
    fringe = []
    for k, a in enumerate(np.linspace(0, math.pi, 17)):   # the red fringe's zigzag hem over the black crown
        r = 0.7 if k % 2 == 0 else 0.6
        fringe.append((-0.33 + r * math.cos(a) * math.cos(rot) - 0.1 * math.sin(a) * math.sin(rot) * 0, -0.86 + r * math.cos(a) * math.sin(rot) + (0.1 if k % 2 == 0 else 0.0)))
    rm = pn.shape(cr + fringe, pn.grad("#ff5a3a", "#b81e18", (-0.6, -1.3), (-0.1, -0.7)), lw=0.04, n=0)
    for a in np.linspace(0.3, 2.8, 9):   # fringe threads
        pn.line([(-0.36 + 0.1 * math.cos(a), -1.18), (-0.33 + 0.62 * math.cos(a), -0.86 + 0.62 * math.cos(a) * math.sin(rot))], 0.014, "#ff9a7a", clip=rm, opacity=0.8)
    pn.line([(-0.44, -1.25), (-0.5, -1.55), (-0.57, -1.83)], 0.15, INK)
    pn.line([(-0.44, -1.25), (-0.5, -1.55), (-0.57, -1.83)], 0.09, "#4a9a4a")
    for t in np.linspace(0.1, 0.9, 6):   # plume chevrons
        y = -1.25 - 0.58 * t; x = -0.44 - 0.13 * t
        pn.line([(x - 0.035, y + 0.02), (x, y - 0.02), (x + 0.035, y + 0.02)], 0.014, "#d8e86a")
    pn.ell(-0.58, -1.92, 0.08, 0.12, "#3aa0a8", lw=0.035); pn.eblob(-0.58, -1.92, 0.035, 0.05, "#1a3a70")
    pn.ell(-0.62, -1.17, 0.07, 0.06, pn.radial(GOLD_L, GOLD_D, (-0.64, -1.2), 0.08), lw=0.03)
    pn.ell(-0.66, -1.27, 0.045, 0.045, "#4ab0a0", lw=0.025)
    return pn


# ================= S12 court man (R = 104, centre (314, 358)) =================
def court(cv, ox, oy, R):
    pn = Pen(cv, ox, oy, R)
    part(pn, "limbs")
    noodle(pn, [(-0.4, 2.85), (-0.95, 4.0), (-1.38, 4.8)], LW); foot(pn, -1.4, 4.82, -1)
    noodle(pn, [(0.25, 2.85), (0.62, 3.85), (0.98, 4.82)], LW); foot(pn, 1.0, 4.85, 1)
    part(pn, "prop")
    # cane: hooked top, long shaft, warm glow
    pn.line([(-1.0, 1.15), (-1.3, 1.05), (-1.5, 1.2), (-1.53, 2.2), (-1.5, 4.1)], 0.075, INK)
    pn.line([(-1.0, 1.15), (-1.3, 1.05), (-1.5, 1.2), (-1.53, 2.2), (-1.5, 4.1)], 0.04, "#f4dc9c")
    part(pn, "body")
    mb = underrobe(pn, -0.6, 0.6, 0.86, 2.88, col="#ece2cc", back=(-0.1, 0.03, 1.03))
    side_shade(pn, mb, -0.75, 1.9, 0.3, 1.4, 0.22); side_shade(pn, mb, 0.8, 1.9, 0.25, 1.3, 0.18)
    # the orange front strip with his black/white block pattern
    sx0, sx1 = -0.32, 0.12
    sm = pn.shape([(sx0, 0.95), (sx1, 0.95), (sx1 + 0.01, 1.9), (sx1, 2.95), (sx0, 2.95), (sx0 - 0.01, 1.9)], pn.grad("#f07a3a", "#c84a1e", (0, 1.0), (0, 2.9)), lw=0.035, clip=mb, n=12)
    for yy in np.arange(1.25, 2.9, 0.36):
        hband(pn, sm, sx0, sx1, yy, yy + 0.07, "#2a2024", a=0.015)
        for xx in (sx0 + 0.11, sx1 - 0.11):
            pn.eblob(xx, yy + 0.2, 0.045, 0.045, "#2a2024", clip=sm); pn.eblob(xx, yy + 0.2, 0.016, 0.016, "#f4ead6", clip=sm)
    pn.line([(sx0 + 0.035, 1.0), (sx0 + 0.03, 2.9)], 0.014, "#f4ead6", clip=sm, n=0)
    pn.line([(sx1 - 0.035, 1.0), (sx1 - 0.03, 2.9)], 0.014, "#f4ead6", clip=sm, n=0)
    # dark V collar with red inside
    pn.blob([(-0.34, 0.86), (0.2, 0.86), (0.04, 1.25), (-0.1, 1.25)], "#3a3240", clip=mb, n=10)
    pn.blob([(-0.22, 0.86), (0.1, 0.86), (-0.04, 1.15)], "#c8302a", clip=mb, n=10)
    pn.line([(-0.3, 0.9), (-0.05, 1.22), (0.17, 0.9)], 0.02, "#f4ead6", clip=mb, opacity=0.8)
    reink(pn)
    part(pn, "limbs")
    # both arms come forward to the cane
    noodle(pn, [(-0.45, 1.2), (-0.8, 1.45), (-1.0, 1.2)], LW); hand(pn, -1.0, 1.18, 0.12)
    noodle(pn, [(0.55, 1.25), (0.5, 1.75), (-0.1, 1.66), (-0.55, 1.4)], LW); hand(pn, -0.6, 1.38, 0.12)
    part(pn, "head")
    # his hat sits BEHIND the head: the brim ring and the tall cone, the head drawn over their lower half
    pn.ell(0.03, -0.6, 1.48, 0.24, pn.grad("#f6f4ee", "#c8c4ba", (0, -0.84), (0, -0.36)), lw=0.045, rot=0.08)
    pn.cv.stroke(ellipse(pn.ox + 0.03 * R, pn.oy - 0.6 * R, 1.4 * R, 0.18 * R, rot=0.08)[:40], "#d6a64a", pn.w(0.018))
    m = head(pn)
    hair(pn, m, [(0.7, -0.95), (1.1, -0.9), (1.1, 0.05), (0.95, 0.02), (0.88, -0.25), (0.78, -0.5)])
    hair(pn, m, [(-1.1, -0.9), (-0.85, -0.95), (-0.9, -0.62), (-1.1, -0.55)])
    part(pn, "hat")
    # the cone sits on the brim, over the top of the head (his hat is worn, not floating)
    cone = [(-0.95, -0.8), (-0.62, -1.9), (-0.32, -2.85), (-0.2, -3.02), (0.1, -3.08), (0.4, -3.02), (0.5, -2.85), (0.8, -1.9), (1.02, -0.78), (0.05, -0.74)]
    cm = pn.shape(cone, pn.grad("#fbfaf6", "#bdb9b2", (-0.6, -2.0), (0.9, -1.6)), lw=0.05, n=30)
    pn.eblob(0.75, -1.6, 0.35, 1.4, "#8e8a84", clip=cm, opacity=0.25, blur=0.2)
    hband(pn, cm, -1.0, 1.05, -0.98, -0.88, GOLD, a=0.05); pn.line(bow(-0.95, 1.0, -0.87, 0.05), 0.02, INK, clip=cm)
    part(pn, "face")
    brow(pn, -0.47, -0.6, -0.06, -0.62, bend=0.02, th=0.09, clip=m); brow(pn, 0.06, -0.61, 0.46, -0.6, bend=0.02, th=0.09, clip=m)
    lids_eye(pn, -0.29, -0.28, 0.085, 0.12, 0.03, m, cut=0.42); lids_eye(pn, 0.27, -0.28, 0.085, 0.12, -0.03, m, cut=0.42)
    pn.eblob(-0.02, 0.1, 0.1, 0.04, "#2a1a22", clip=m)
    part(pn, "hat")
    # we look up at him: the near edge of the brim is its UPPER arc, crossing over the top of the head
    c8, s8 = math.cos(0.08), math.sin(0.08)
    arc = [(0.03 + 1.48 * math.cos(a) * c8 - 0.24 * math.sin(a) * s8, -0.6 + 1.48 * math.cos(a) * s8 + 0.24 * math.sin(a) * c8) for a in np.linspace(math.pi * 1.04, math.pi * 1.96, 30)]
    pn.blob(arc + [(x, y + 0.07) for x, y in arc[::-1]], "#f4f2ec", n=0)
    pn.line(arc, 0.045, INK, n=0); pn.line([(x, y + 0.07) for x, y in arc], 0.03, INK, n=0)
    pn.line([(x, y + 0.035) for x, y in arc], 0.012, "#d6a64a", n=0)
    return pn


# ================= S14 general (R = 95, centre (305, 330)) =================
def antler(pn, side):
    s = side
    # his maedate: a big curved beam sweeping out from the crest and up, an outer tine and an inner tine
    main = [(0.1 * s, -0.88), (0.6 * s, -1.02), (1.0 * s, -1.42), (1.22 * s, -2.05), (1.28 * s, -2.7), (1.2 * s, -3.2)]
    gold_line(pn, [(1.2 * s, -2.15), (1.55 * s, -2.42), (1.92 * s, -2.78)], 0.17)
    gold_line(pn, [(1.08 * s, -1.6), (0.92 * s, -2.1), (0.88 * s, -2.62)], 0.16)
    gold_line(pn, main, 0.21)


def general(cv, ox, oy, R):
    pn = Pen(cv, ox, oy, R)
    part(pn, "limbs")
    noodle(pn, [(-0.37, 2.9), (-0.45, 4.1), (-0.6, 5.0)], LW); foot(pn, -0.62, 5.02, -1)
    noodle(pn, [(0.26, 2.9), (0.42, 4.3), (0.68, 5.55)], LW); foot(pn, 0.7, 5.57, 1)
    part(pn, "prop")
    # hammer over his shoulder, behind him
    pn.line([(-0.95, 1.4), (-1.8, 0.4), (-2.45, -0.38)], 0.1, INK); pn.line([(-0.95, 1.4), (-1.8, 0.4), (-2.45, -0.38)], 0.055, "#b88a52")
    # the mallet head: a wooden barrel across the end of the handle
    dx, dy = -0.62, -0.78; px_, py_ = 0.78, -0.62; cx_, cy_ = -2.63, -0.47; L_, r_ = 0.48, 0.22
    body_ = [(cx_ + px_ * u * L_ + dx * v * r_, cy_ + py_ * u * L_ + dy * v * r_) for u, v in ((-1, -1), (-0.3, -1.08), (0.3, -1.08), (1, -1), (1, 1), (0.3, 1.08), (-0.3, 1.08), (-1, 1))]
    mm_ = pn.shape(body_, pn.grad("#a8784a", "#5a3820", (cx_ + dx * r_, cy_ + dy * r_), (cx_ - dx * r_, cy_ - dy * r_)), lw=0.05, n=20)
    for u in (-0.55, 0.55):
        pn.line([(cx_ + px_ * u * L_ + dx * v * r_, cy_ + py_ * u * L_ + dy * v * r_) for v in (-1.05, 0, 1.05)], 0.04, "#3a2414", clip=mm_)
    pn.ell(cx_ + px_ * L_, cy_ + py_ * L_, 0.09, 0.22, "#c89a62", lw=0.045, rot=math.atan2(py_, px_))
    part(pn, "limbs")
    noodle(pn, [(0.7, 1.35), (1.0, 2.1), (1.05, 2.95)], LW); hand(pn, 1.05, 3.0, 0.12)
    part(pn, "body")
    mb = underrobe(pn, -0.76, 0.76, 0.95, 2.92, col="#26232b", back=(-0.1, 0.03, 1.03))
    pn.eblob(0.1, 1.5, 0.5, 0.6, "#5a5660", clip=mb, opacity=0.25, blur=0.2)
    for yy in (1.58, 2.02, 2.27, 2.6, 2.84):   # gold rings round the black armour
        hband(pn, mb, -1.0, 1.0, yy, yy + 0.05, GOLD, a=0.05)
    for yy, n_ in ((1.8, 10), (2.43, 10), (2.72, 10)):   # rows of small gold studs
        for k in range(n_):
            t = -1 + 2 * (k + 0.5) / n_; x = t * 0.8; y = yy + 0.05 * (1 - t * t)
            pn.eblob(x, y, 0.028 * math.sqrt(1 - 0.6 * t * t), 0.028, GOLD, clip=mb)
    # gold hexagon emblem
    hx = [(-0.03 + 0.2 * math.cos(a + math.pi / 6), 1.78 + 0.2 * math.sin(a + math.pi / 6)) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
    pn.shape(hx, pn.radial(GOLD_L, GOLD_D, (-0.08, 1.72), 0.25), lw=0.035, n=0, clip=mb)
    pn.shape([(-0.03 + 0.09 * math.cos(a + math.pi / 6), 1.78 + 0.09 * math.sin(a + math.pi / 6)) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)], GOLD_D, lw=0.02, n=0, clip=mb)
    # red collar with gold trim and a white V
    pn.blob(bow(-0.9, 0.9, 0.9, 0.0) + bow(0.9, -0.9, 1.3, 0.06), pn.grad("#e0392e", "#a8221c", (0, 0.95), (0, 1.3)), clip=mb, n=0)
    hband(pn, mb, -0.9, 0.9, 1.28, 1.34, GOLD, a=0.06)
    for sd in (-1, 1):
        pts = [(sd * 0.14, 1.0), (sd * 0.06, 1.12), (0.0, 1.2)]
        pn.line(pts, 0.05, INK, clip=mb); pn.line(pts, 0.025, "#f6efe0", clip=mb)
        pn.line([(sd * 0.48, 1.0), (sd * 0.5, 1.4)], 0.07, INK, clip=mb); pn.line([(sd * 0.48, 1.0), (sd * 0.5, 1.4)], 0.04, GOLD, clip=mb)
        pn.ell(sd * 0.5, 1.42, 0.045, 0.045, pn.radial(GOLD_L, GOLD_D, (sd * 0.5 - 0.015, 1.4), 0.05), lw=0.018)
    reink(pn)
    part(pn, "limbs")
    noodle(pn, [(-0.55, 1.55), (-0.98, 1.6), (-0.97, 1.4)], LW); hand(pn, -0.95, 1.38, 0.13)
    part(pn, "head")
    # helmet: the flared neck guard behind the head
    for sd in (-1, 1):
        wing = [(sd * 0.6, -0.76), (sd * 1.12, -0.7), (sd * 1.42, -0.45), (sd * 1.64, -0.16), (sd * 1.36, -0.19), (sd * 1.0, -0.27), (sd * 0.6, -0.3)]
        wm = pn.shape(wing, pn.grad("#3a3640", "#141218", (0, -0.75), (0, -0.2)), lw=0.045, n=16)
        for off in (0.0, 0.11, 0.22):   # the lames of the neck guard, each with a gold edge
            pn.line([(sd * 0.7, -0.52 + off * 0.5), (sd * 1.1, -0.42 + off * 0.4), (sd * 1.45, -0.27 + off * 0.12), (sd * 1.62, -0.18)], 0.028, GOLD, clip=wm)
    m = head(pn)
    # beard over the lower face, ragged bottom
    bd = [(-0.99, 0.15), (-0.72, 0.5), (-0.35, 0.64), (0.0, 0.62), (0.38, 0.6), (0.72, 0.48), (0.99, 0.15), (0.92, 0.55), (0.75, 0.78), (0.55, 0.88), (0.42, 0.84), (0.3, 0.95), (0.15, 0.9),
          (0.0, 0.97), (-0.15, 0.9), (-0.3, 0.95), (-0.45, 0.86), (-0.6, 0.9), (-0.78, 0.74), (-0.93, 0.55)]
    bm = pn.shape(bd, pn.grad("#2e282c", "#1a1618", (0, 0.4), (0, 0.95)), lw=0.03, n=6)
    for k in range(14):
        x = -0.8 + 1.6 * k / 13
        pn.line([(x, 0.62), (x + 0.02, 0.75), (x - 0.01, 0.88)], 0.012, "#5a5258", clip=bm, opacity=0.6)
    part(pn, "face")
    brow(pn, -0.5, -0.37, -0.05, -0.32, bend=0.03, th=0.1, clip=m); brow(pn, 0.05, -0.45, 0.53, -0.47, bend=0.03, th=0.1, clip=m)
    lids_eye(pn, -0.29, 0.0, 0.1, 0.12, 0.0, m, cut=0.45); lids_eye(pn, 0.32, 0.0, 0.1, 0.12, -0.03, m, cut=0.45)
    pn.line([(-0.16, 0.36), (0.0, 0.43), (0.16, 0.37), (0.2, 0.33)], 0.045, clip=m)
    part(pn, "hat")
    # helmet dome over the top of the head, gold rim with studs, hexagon crest
    dome = [(-1.08, -0.66), (-1.0, -1.1), (-0.7, -1.42), (0.0, -1.55), (0.7, -1.42), (1.0, -1.1), (1.06, -0.66), (0.0, -0.6)]
    dm = pn.shape(dome, pn.radial("#6a6670", "#1e1a22", (-0.2, -1.4), 1.1), lw=0.05, n=30)
    pn.eblob(-0.35, -1.3, 0.35, 0.1, "#9a96a0", clip=dm, opacity=0.35, blur=0.05, rot=-0.2)
    pn.shape(bow(-1.12, 1.1, -0.86, -0.04) + bow(1.1, -1.12, -0.7, -0.02), pn.grad(GOLD_L, GOLD_D, (0, -0.86), (0, -0.7)), lw=0.035, n=0)
    for k in range(11):
        t = -1 + 2 * k / 10
        pn.ell(t * 1.0, -0.63 + 0.02 * t * t, 0.04, 0.04, pn.radial(GOLD_L, GOLD_D, (t - 0.01, -0.645), 0.04), lw=0.015)
    antler(pn, -1); antler(pn, 1)   # the beams sweep out from the crest across the front of the helmet
    hx = [(0.02 + 0.14 * math.cos(a), -0.86 + 0.14 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
    pn.shape(hx, pn.radial(GOLD_L, GOLD_D, (-0.02, -0.9), 0.16), lw=0.035, n=0)
    return pn


# ================= S15 red-cap man (R = 100, centre (260, 180)) =================
def redcap(cv, ox, oy, R):
    pn = Pen(cv, ox, oy, R)
    part(pn, "limbs")
    noodle(pn, [(0.25, 3.0), (-0.3, 5.1), (-0.7, 6.75)], LW); foot(pn, -0.72, 6.78, -1)
    noodle(pn, [(0.7, 3.0), (0.85, 5.1), (1.5, 6.5)], LW); foot(pn, 1.52, 6.52, 1)
    noodle(pn, [(1.0, 1.1), (1.25, 0.4), (1.2, -0.45)], LW); hand(pn, 1.2, -0.45, 0.13)
    part(pn, "body")
    mb = underrobe(pn, -0.62, 1.15, 0.8, 3.15, col="#3b4250", back=(-0.11, 0.04, 1.03))
    pn.eblob(0.1, 1.7, 0.5, 1.0, "#6a7488", clip=mb, opacity=0.3, blur=0.25)
    pn.line([(0.25, 0.9), (0.24, 2.0), (0.26, 3.1)], 0.02, "#1e222c", clip=mb, opacity=0.8)
    # his cream sash: down the right side, then across the waist
    sash = pn.grad("#efe4c6", "#cbbd98", (0, 1.0), (0, 2.6))
    pn.blob([(0.6, 0.75), (0.85, 0.75), (1.02, 1.4), (1.1, 2.2), (0.92, 2.25), (0.85, 1.5)], sash, clip=mb, n=10)
    pn.blob(bow(-0.8, 1.3, 2.1, -0.05) + bow(1.3, -0.8, 2.3, -0.06), sash, clip=mb, n=0)
    pn.line(bow(-0.8, 1.3, 2.1, -0.05), 0.02, INK, clip=mb, opacity=0.6); pn.line(bow(-0.8, 1.3, 2.3, -0.06), 0.02, INK, clip=mb, opacity=0.6)
    pn.line([(0.62, 0.76), (0.86, 1.5), (0.92, 2.1)], 0.02, INK, clip=mb, opacity=0.6)
    side_shade(pn, mb, -0.75, 2.0, 0.3, 1.5, 0.3)
    reink(pn)
    part(pn, "limbs")
    noodle(pn, [(-0.45, 1.15), (-0.95, 1.9), (-1.25, 2.6)], LW); hand(pn, -1.25, 2.62, 0.12)
    part(pn, "head")
    m = head(pn)
    # his hair: a black fringe under the cap and a long swoop down the left side of the head
    hair(pn, m, [(-1.15, -1.1), (0.4, -1.1), (0.2, -0.78), (-0.05, -0.62), (-0.25, -0.72), (-0.45, -0.55), (-0.55, -0.3), (-0.62, -0.05),
                 (-0.6, 0.2), (-0.72, 0.45), (-0.85, 0.52), (-1.15, 0.6)], col="#1e1a22")
    pn.line([(-0.75, -0.6), (-0.72, -0.2), (-0.78, 0.25)], 0.02, "#4a4450", clip=m, opacity=0.8)
    part(pn, "face")
    lids_eye(pn, -0.15, -0.22, 0.1, 0.1, -0.12, m, cut=0.55); lids_eye(pn, 0.42, -0.32, 0.1, 0.1, -0.15, m, cut=0.55)
    open_mouth(pn, 0.3, 0.27, 0.07, 0.09, m=m)
    part(pn, "hat")
    # cap: black brim tilted up to the right, black band, red top
    rot = -0.35
    pn.ell(-0.3, -0.72, 1.35, 0.2, pn.grad("#3a3640", "#141218", (-0.3, -0.9), (-0.3, -0.52)), lw=0.045, rot=rot)
    pn.ell(-0.4, -0.88, 0.74, 0.26, "#1e1a22", lw=0.045, rot=rot)
    pn.ell(-0.46, -1.02, 0.72, 0.3, pn.radial("#ff6a4a", "#b81e18", (-0.6, -1.15), 0.7), lw=0.045, rot=rot)
    pn.eblob(-0.62, -1.12, 0.25, 0.08, "#ff9a7a", opacity=0.5, rot=rot, blur=0.04)
    return pn


# ================= S11 brown-armour soldier (R = 145, centre (310, 188)) =================
def star_eye(pn, x, y, m):
    pn.eblob(x, y, 0.11, 0.13, INK, clip=m)
    s = [(x + 0.1 * math.cos(a) * (1 if k % 2 == 0 else 0.28), y + 0.1 * math.sin(a) * (1 if k % 2 == 0 else 0.28)) for k, a in enumerate(np.linspace(0, 2 * math.pi, 8, endpoint=False) - math.pi / 2)]
    pn.eblob(x, y, 0.07, 0.07, GOLD, opacity=0.35, blur=0.03)
    pn.blob(s, pn.radial("#fff8c8", GOLD, (x, y), 0.09), n=0)


def ashi_b(cv, ox, oy, R):
    pn = Pen(cv, ox, oy, R)
    part(pn, "limbs")
    noodle(pn, [(-0.82, 2.4), (-0.48, 3.18), (-0.72, 4.45)], LW * 0.8); foot(pn, -0.74, 4.47, -1)
    noodle(pn, [(-0.5, 2.4), (-0.56, 3.6), (-0.25, 4.6)], LW * 0.8); foot(pn, -0.23, 4.62, 1)
    part(pn, "body")
    mb = underrobe(pn, -1.38, 0.32, 0.7, 2.48, col="#8a6a3a", back=(-0.08, 0.05, 1.03))
    # blue collar at the top
    pn.blob(bow(-1.6, 0.6, 0.55, 0.0) + bow(0.6, -1.6, 0.92, 0.06), pn.grad("#5a7aa0", "#34507a", (0, 0.6), (0, 0.92)), clip=mb, n=0)
    # brown leather plates: shaded bands, a dark band, rows of small studs
    base = "#9a7442"
    rows = [(0.92, 1.18), (1.18, 1.46), (1.46, 1.66), (1.75, 2.0), (2.0, 2.26), (2.26, 2.6)]
    for ya, yb in rows:
        hband(pn, mb, -1.6, 0.6, ya, yb, pn.grad(mix(base, "#ffe0a0", 0.25), mix(base, "#000000", 0.25), (0, ya), (0, yb + 0.05)), a=0.05)
        pn.line(bow(-1.6, 0.6, yb, 0.05), 0.02, mix(base, "#000000", 0.55), clip=mb)
    hband(pn, mb, -1.6, 0.6, 1.66, 1.75, "#3a2c22", a=0.05)
    for yy in (1.05, 1.56, 1.88, 2.15):
        for k in range(9):
            t = -1 + 2 * (k + 0.5) / 9; x = -0.53 + t * 0.85; y = yy + 0.05 * (1 - t * t)
            pn.eblob(x, y, 0.035 * math.sqrt(1 - 0.5 * t * t), 0.035, "#2a2220", clip=mb); pn.eblob(x - 0.008, y - 0.008, 0.013, 0.013, "#d8d0c4", clip=mb)
    side_shade(pn, mb, -1.45, 1.7, 0.3, 1.2, 0.35); side_shade(pn, mb, 0.45, 1.7, 0.2, 1.0, 0.25)
    reink(pn)
    part(pn, "limbs")
    noodle(pn, [(-0.65, 0.95), (-0.15, 1.75), (0.3, 1.1), (0.45, 1.05)], LW); hand(pn, 0.48, 1.05, 0.11)   # arm across the chest to the drum
    part(pn, "head")
    m = head(pn)
    # his hair: a big black swoop from under the headband down across the left of the forehead to the eye
    hair(pn, m, [(-1.1, -1.0), (-0.3, -0.85), (-0.25, -0.55), (-0.32, -0.3), (-0.22, -0.05), (-0.35, 0.0), (-0.55, -0.12), (-0.75, -0.05), (-0.95, 0.1), (-1.1, 0.1)], col="#1e1a22")
    pn.line([(-0.7, -0.6), (-0.5, -0.35), (-0.4, -0.12)], 0.02, "#4a4450", clip=m, opacity=0.8)
    part(pn, "hat")
    # thick red headband, tilted down to his left, white edges, an upright knot
    def hb(t, off): return (-0.75 + 1.8 * t, -0.95 + 0.72 * t + 0.1 * math.sin(math.pi * t) * -1 + off)
    top = [hb(t, 0.0) for t in np.linspace(0, 1, 24)]; bot = [hb(t, 0.19) for t in np.linspace(1, 0, 24)]
    hm = pn.shape(top + bot, pn.grad("#ee3a30", "#b01e1a", (0, -0.9), (0, -0.4)), lw=0.04, clip=m, n=0)
    pn.line([hb(t, 0.035) for t in np.linspace(0, 1, 24)], 0.022, "#ffffff", clip=hm, opacity=0.85)
    pn.line([hb(t, 0.155) for t in np.linspace(0, 1, 24)], 0.022, "#ffffff", clip=hm, opacity=0.85)
    kx, ky = hb(0.72, 0.1)
    pn.shape([(kx, ky), (kx - 0.12, ky - 0.2), (kx - 0.03, ky - 0.24)], "#d42a26", lw=0.035, n=10)
    pn.shape([(kx, ky), (kx + 0.1, ky - 0.22), (kx + 0.03, ky - 0.25)], "#d42a26", lw=0.035, n=10)
    pn.ell(kx, ky, 0.08, 0.075, "#e23a2e", lw=0.035)
    part(pn, "face")
    brow(pn, 0.42, -0.12, 0.7, -0.02, bend=0.03, th=0.1, clip=m)
    star_eye(pn, -0.17, 0.12, m); star_eye(pn, 0.34, 0.29, m)
    # grin: a wide D tilted down to his left, white tooth band with gaps, pink tongue
    g0, g1 = (-0.48, 0.42), (0.32, 0.66)
    mm = pn.shape([g0, (-0.1, 0.52), g1, (0.26, 0.76), (0.02, 0.8), (-0.25, 0.7), (-0.42, 0.56)], "#6a1c24", lw=0.045, clip=m, n=16)
    pn.blob([g0, (-0.1, 0.52), g1, (0.3, 0.72), (-0.1, 0.6), (-0.45, 0.5)], "#ffffff", clip=mm, n=10)
    for t in (0.25, 0.45, 0.65, 0.82):
        x = g0[0] + (g1[0] - g0[0]) * t; y = g0[1] + (g1[1] - g0[1]) * t + 0.03
        pn.line([(x, y - 0.03), (x + 0.005, y + 0.06)], 0.014, INK, clip=mm, opacity=0.7)
    pn.eblob(-0.05, 0.74, 0.17, 0.06, "#ec7a82", clip=mm, rot=0.3)
    return pn


ROLES = {"captain": (captain, "S05_captain", (251, 255, 112)), "court": (court, "S12_court_man", (314, 358, 104)),
         "general": (general, "S14_general", (305, 330, 95)), "redcap": (redcap, "S15_left_red_hat", (260, 180, 100)),
         "ashi_b": (ashi_b, "S11_front_left", (310, 188, 145))}
