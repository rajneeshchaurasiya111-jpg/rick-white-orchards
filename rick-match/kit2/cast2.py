"""Shared character specs for kit2 (painter + Blender builder). Metres. Body = glossy 3D capsule (elliptic cross-section),
head = near-round cream card with a thick ink rim, limbs = thick black sticks with ball hands."""
import math

# body profile: radius R (half width), depth ratio D, height H. Texture px per metre:
PPM = 2200


def ellipse_circ(a, b):
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def profile(R, H, top_r=0.55, bot_r=0.9, n_top=10, n_side=16, n_bot=14, belly=0.03):
    """list of (r, z) from the top centre down to the bottom centre (z up, bottom at 0). Top: low dome (hidden under the head);
    sides straight with a slight belly; bottom: round."""
    pts = []
    ct = R * top_r; cb = R * bot_r
    for i in range(n_top + 1):   # top dome: quarter ellipse from centre to the shoulder
        a = (math.pi / 2) * i / n_top
        pts.append((R * math.sin(a), H - ct * 0.6 * (1 - math.cos(a))))
    z0 = pts[-1][1]; z1 = cb
    for i in range(1, n_side):
        t = i / n_side; z = z0 + (z1 - z0) * t
        pts.append((R * (1 + belly * math.sin(math.pi * t)), z))
    for i in range(n_bot + 1):
        a = (math.pi / 2) * i / n_bot
        pts.append((R * math.cos(a) ** 0.75, cb - cb * math.sin(a)))
    return pts


def arclen(pts):
    L = [0.0]
    for (r0, z0), (r1, z1) in zip(pts, pts[1:]): L.append(L[-1] + math.hypot(r1 - r0, z1 - z0))
    return L


CAST = {
    "taro": dict(role="blacksmith", R=0.165, D=0.82, H=0.66, head=(0.56, 0.56), legs=0.50, outfit="ashigaru", hat="welder", hair="topknot"),
    "kenji": dict(role="lord", R=0.185, D=0.85, H=0.66, head=(0.58, 0.58), legs=0.46, outfit="lord", hat=None, hair="topknot", mustache=True),
    "goro": dict(role="camp cook", R=0.19, D=0.88, H=0.62, head=(0.57, 0.57), legs=0.44, outfit="cook", hat="hachimaki", hair="short"),
    "yumi": dict(role="archer", R=0.155, D=0.80, H=0.68, head=(0.53, 0.53), legs=0.52, outfit="archer", hat=None, hair="bun"),
    "bonsho": dict(role="monk", R=0.18, D=0.85, H=0.68, head=(0.55, 0.55), legs=0.46, outfit="monk", hat=None, hair="bald"),
    "hachi": dict(role="porter", R=0.16, D=0.82, H=0.62, head=(0.54, 0.54), legs=0.50, outfit="porter", hat="kasa", hair="short"),
    "takeda": dict(role="general", R=0.19, D=0.86, H=0.70, head=(0.58, 0.58), legs=0.48, outfit="general", hat="kabuto", hair="topknot", mustache=True),
}
