"""smooth painted 2D limbs in his style: soft charcoal noodles (cubic Bezier, round ends, a faint sheen along one side)"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
LIMB = (38, 36, 44); SHEEN = (96, 94, 108)
import os as _os
JOINT = _os.environ.get("RICK_JOINT", "1") == "1"
JBOW = float(_os.environ.get("RICK_JOINT_BOW", "0.035"))   # each bone bows this much of its length: not rigid, not rubber


def jointed(p0, p1, p2, p3, width, n=160):
    """w10 (user 2026-11-27: "they need to bend around a joint ... one place where they mostly bend, like an elbow"):
    the 4 noodle points become shoulder/hip -> ONE joint -> hand/foot. poses.arm() stores the elbow E as the two
    midpoints P1=(S+E)/2, P2=(E+H)/2, so E = P1 + P2 - (S+H)/2 (exact for arms, a sensible knee for the leg paths).
    Two bones with a slight outward bow, joined by a short round corner the size of the limb's width."""
    S, A, B, H = [np.array(p, float) for p in (p0, p1, p2, p3)]
    E = A + B - (S + H) / 2
    l1, l2 = np.linalg.norm(E - S), np.linalg.norm(H - E)
    if min(l1, l2) < 1e-6: return bezier(p0, p1, p2, p3, n)
    ch = H - S; nrm = np.array([-ch[1], ch[0]]) / (np.linalg.norm(ch) or 1.0)
    side = np.sign((E - (S + H) / 2) @ nrm) or 1.0; out = nrm * side   # bow toward the outside of the bend
    def bone(a, b, m):
        t = np.linspace(0, 1, m)[:, None]; L = np.linalg.norm(b - a); return a + (b - a) * t + out * (JBOW * L) * np.sin(np.pi * t)
    rf = min(width * 0.9, 0.3 * l1, 0.3 * l2)
    m1 = max(8, int(n * l1 / (l1 + l2))); m2 = max(8, n - m1)
    b1 = bone(S, E, m1); b2 = bone(E, H, m2)
    k1 = np.argmin(np.abs(np.linalg.norm(b1 - E, axis=1) - rf) + (np.arange(len(b1)) < len(b1) // 2) * 1e9)
    k2 = np.argmin(np.abs(np.linalg.norm(b2 - E, axis=1) - rf) + (np.arange(len(b2)) > len(b2) // 2) * 1e9)
    P, Q = b1[k1], b2[k2]; t = np.linspace(0, 1, 12)[:, None]
    corner = (1 - t) ** 2 * P + 2 * (1 - t) * t * E + t * t * Q   # the elbow: a round corner, not a kink
    return np.vstack([b1[:k1], corner, b2[k2 + 1:]])


def bezier(p0, p1, p2, p3, n=120):
    t = np.linspace(0, 1, n)[:, None]; P = [np.array(p, float) for p in (p0, p1, p2, p3)]
    return ((1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t * t * P[2] + t ** 3 * P[3])


def noodle(size, pts_px, width_px, ss=3, taper=0.12, sheen_side=-1):
    """RGBA layer (size) with a smooth stroke along a cubic Bezier given in px (4 control points)"""
    W, H = size; im = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    cp = [(x * ss, y * ss) for x, y in pts_px]; nn = max(60, int(width_px * 8))
    c = jointed(*cp, width_px * ss, n=nn) if JOINT and len(cp) == 4 else bezier(*cp, n=nn)
    r0 = width_px * ss / 2
    for i, (x, y) in enumerate(c):
        u = i / (len(c) - 1); r = r0 * (1 - taper * u)
        d.ellipse([x - r, y - r, x + r, y + r], fill=LIMB + (255,))
    # sheen: a thin lighter line offset to one side of the centreline
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); ds = ImageDraw.Draw(sh)
    for i in range(1, len(c) - 1):
        (x0, y0), (x1, y1) = c[i - 1], c[i + 1]; L = math.hypot(x1 - x0, y1 - y0) or 1; nx, ny = -(y1 - y0) / L, (x1 - x0) / L
        u = i / (len(c) - 1); r = r0 * (1 - taper * u); a = int(42 * math.sin(math.pi * min(1, max(0, (u - 0.05) / 0.9))))
        x, y = c[i]; ox, oy = x + sheen_side * nx * r * 0.45, y + sheen_side * ny * r * 0.45; rr = r * 0.16
        ds.ellipse([ox - rr, oy - rr, ox + rr, oy + rr], fill=SHEEN + (a,))
    sh = sh.filter(ImageFilter.GaussianBlur(r0 * 0.12))
    im.alpha_composite(sh)
    return im.resize((W, H), Image.LANCZOS)


def arm_rest(sx, R, zs, length=0.42, out=0.11):
    """his rest arm: leaves the body's top edge, bows outward, hangs down; points in (x, z) metres"""
    sh = (sx * R * 0.80, zs + 0.03)
    hand = (sx * (R + 0.07), zs - length)
    return [sh, (sx * (R + out * 0.55), zs - 0.03), (sx * (R + out * 1.05), zs - length * 0.45), hand]
