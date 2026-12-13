"""Flat 2D puppets: layout of the painted cards (kit2/flat2) + per-frame painted limbs.
Character space: metres, x right, z up, feet at 0. Every card is a flat picture; the 3D world only gives them light and
shadow. Limbs are painted per frame (limbs2d.noodle) into a full-character transparent card, so they stay 2D and smooth.
Layers (back -> front): legs, body, head, face, arms(+hands), knot, hat."""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
D = os.path.join(HERE, os.environ.get("KIT_FLAT", "flat2"))   # w8: KIT_FLAT=flat3 -> the vector-style cast (cast8.py)
META = json.load(open(os.path.join(D, "parts.json")))
LPPM = 1100                      # limb card px per metre
LAYER = dict(legs=0.004, body=0.0, head=-0.004, face=-0.0055, arms=0.002, knot=-0.0025, hat=-0.010)   # arms BEHIND the body (user 2026-11-27)
ARMS_FRONT = -0.008   # old in-front arm depth: held props (katana) keep it
ARM_W, LEG_W = 0.032, 0.033
HAT_DROP = dict(jingasa=0.13, kasa=0.15, kabuto=0.10, welder=0.032)
HAT_LAYER = {}   # p173 (user): the welding mask sits on the FRONT of the face, over its top, a small square (his)
HAT_SCALE = dict(kabuto=0.78, welder=0.35)   # p174 (user: the mask is way too big, a quarter of that)


# w10 (user 2026-11-27: "his head is a little too big compared to the reference"): per-character head scale about the
# neck (the head stays seated on the body); RICK_HEADK="w10_ashi:0.88,kenji:1.0" overrides
HEAD_K = dict(w10_ashi=0.86)
for _kv in filter(None, os.environ.get("RICK_HEADK", "").split(",")):
    _n, _k = _kv.split(":"); HEAD_K[_n] = float(_k)


def neck_z(S, legs): return legs + S["H"] - S["head"][1] * 0.05


def dims(name):
    m = META[name]; S = m["S"]; return m, S


def head_z(S, legs): Hh = S["head"][1]; return legs + S["H"] + Hh * 0.5 - Hh * 0.10


def cards(name, seat=None, yaw=0, hat=None, head_yaw=None):
    """static card rectangles: list of dict(part, png, x0, z0, w, h, layer, pivot) in character space (z up).
    head_yaw (w9e, user: "keep the guy's face in the center"): the head, face, knot and hat from another turn angle than the body"""
    m, S = dims(name); legs = S["legs"] if seat is None else seat
    mh = m
    if m.get("v") == 8:   # w8: the vector cast has a card set per turn angle (front .. profile); hats sit relative to the head
        ys = sorted(int(k) for k in m["yaws"]); yk = min(ys, key=lambda v: abs(v - yaw)); m0 = m; m = dict(m0, **m0["yaws"][str(yk)])
        mh = m
        if head_yaw is not None:
            yk = min(ys, key=lambda v: abs(v - head_yaw)); mh = dict(m0, **m0["yaws"][str(yk)])
    out = []
    b = m["body"]; ztop = legs + S["H"]
    out.append(dict(part="body", png=b["png"], x0=b["x0"], z0=ztop - (b["y0"] + b["h"]), w=b["w"], h=b["h"], layer=LAYER["body"]))
    hz = head_z(S, legs); h = mh["head"]
    rect = dict(x0=h["x0"], z0=hz - (h["y0"] + h["h"]), w=h["w"], h=h["h"])
    out.append(dict(part="head", png=h["png"], layer=LAYER["head"], **rect))
    for e, png in mh["faces"].items():
        out.append(dict(part="face_" + e, png=png, layer=LAYER["face"], **rect))
    top = hz + S["head"][1] / 2
    if mh.get("knot"):
        k = mh["knot"]; zc = top - 0.035
        out.append(dict(part="knot", png=k["png"], x0=k["x0"], z0=zc - (k["y0"] + k["h"]), w=k["w"], h=k["h"], layer=LAYER["knot"]))
    if mh.get("hat") and mh["hat"].get("rel") == "head":
        k = mh["hat"]
        out.append(dict(part="hat", png=k["png"], x0=k["x0"], z0=hz - (k["y0"] + k["h"]), w=k["w"], h=k["h"], layer=LAYER["hat"]))
    elif mh.get("hat"):
        k = mh["hat"]; sc_ = HAT_SCALE.get(S.get("hat"), 1.0); zc = top - HAT_DROP.get(S.get("hat"), 0.13)
        out.append(dict(part="hat", png=k["png"], x0=k["x0"] * sc_, z0=zc - (k["y0"] + k["h"]) * sc_, w=k["w"] * sc_, h=k["h"] * sc_, layer=HAT_LAYER.get(S.get("hat"), LAYER["hat"])))
    if hat and m.get("v") == 8:   # w9: a per-shot hat (kit2/cast8.py hat <name> <hat>), head-relative like the w8 hats
        tag = f"y{yk:+d}".replace("+", "p").replace("-", "m"); HR = dict(x0=-0.62, y0=-0.85, w=1.24, h=1.15)
        out = [c for c in out if c["part"] != "hat"]
        out.append(dict(part="hat", png=f"{name}_hat_{hat}_{tag}.png", x0=HR["x0"], z0=hz - (HR["y0"] + HR["h"]), w=HR["w"], h=HR["h"], layer=LAYER["hat"]))
    kh = HEAD_K.get(name, 1.0)
    if kh != 1.0:
        nz = neck_z(S, legs)
        for c in out:
            if c["part"] in ("head", "knot", "hat") or c["part"].startswith("face_"):
                c.update(x0=c["x0"] * kh, w=c["w"] * kh, h=c["h"] * kh, z0=nz + (c["z0"] - nz) * kh)
    R_ = S["head"][0] / 2 * S.get("bodyw", 0.84) * 0.9 if m.get("v") == 8 else S["R"]   # w8b: shoulders at the wider vector torso's edge
    return out, dict(legs=legs, hz=hz, zs=legs + S["H"] - 0.12, R=R_, H=S["H"])


def limb_box(name, seat=None):
    m, S = dims(name); legs = S["legs"] if seat is None else seat
    return dict(x0=-0.75, z0=-0.05, w=1.5, h=legs + S["H"] + 0.25)


def arm_rest(sx, R, zs, length=0.42, out=0.11):
    sh = (sx * R * 0.80, zs + 0.03); hand = (sx * (R + 0.07), zs - length)
    return [sh, (sx * (R + out * 0.55), zs - 0.03), (sx * (R + out * 1.05), zs - length * 0.45), hand]


def rest_pose(name, seat=None, seat_fwd=0.0, thigh=None):
    m, S = dims(name); _, k = cards(name, seat); R, zs, legs = k["R"], k["zs"], k["legs"]
    arms = {sx: arm_rest(sx, R, zs) for sx in (-1, 1)}
    if seat is None:
        lg = {sx: [(sx * 0.06, legs + 0.06), (sx * 0.065, legs * 0.66), (sx * 0.072, legs * 0.33), (sx * 0.076, 0.02)] for sx in (-1, 1)}
    else:   # p171 sitting ON the seat: the body rests on the seat top, the thighs come forward over the front edge (seen end-on),
        # so the knees sit just under the body bottom and the shins hang straight down in front of the seat to the ground
        # p173 (user: centred on the guy, actually bending over the edge): two segments per leg from under the MIDDLE of the body.
        # The thigh runs from the hip (hidden under the body bottom) out and down to the knee at the seat's front edge, the knee is
        # a round bend, the shin drops straight down to the foot. Legs close together, centred.
        # p173b: the legs card hangs from the seat's FRONT-TOP EDGE (its own anchor): the knee sits exactly on that edge, the
        # thigh reaches back up (on screen) to the body bottom, the shin hangs in front of the seat's front face
        hip_z, knee_z = legs + (thigh if thigh is not None else 0.075), legs
        lg = {sx: [[(sx * 0.045, hip_z), (sx * 0.055, hip_z - (hip_z - knee_z) * 0.35), (sx * 0.075, knee_z + (hip_z - knee_z) * 0.25), (sx * 0.086, knee_z)],
                   [(sx * 0.086, knee_z), (sx * 0.090, knee_z - legs * 0.3), (sx * 0.088, legs * 0.35), (sx * 0.086, 0.03)]] for sx in (-1, 1)}
    return dict(arms=arms, legs=lg, dz=0.0)


def limb_normal(im, png_path):
    """p171: limbs are tubes of paint: a normal map across each stroke so the fire light rolls over them"""
    import numpy as np; from flat_paint import normal_map
    a = np.asarray(im, float)[..., 3] / 255.0
    normal_map(a, png_path[:-4] + "_n.png", rad=ARM_W * LPPM * 0.5)


def paint_limbs(name, pose, out_arms, out_legs, seat=None):
    """paint the two limb cards for one frame. pose: arms{sx:[4 pts]}, legs{sx:[4 pts]}, dz (torso bob, applies to arms)"""
    from PIL import Image
    bx = limb_box(name, seat)
    for pr in pose.get("props", []):   # w7: held props (sword, stick) are painted on the arms card: widen the box to hold them
        for q in (pr["p0"], pr["p1"]):
            x0n, x1n = min(bx["x0"], q[0] - 0.1), max(bx["x0"] + bx["w"], q[0] + 0.1); bx["x0"], bx["w"] = x0n, x1n - x0n
            z0n, z1n = min(bx["z0"], q[1] - 0.1), max(bx["z0"] + bx["h"], q[1] + 0.1); bx["z0"], bx["h"] = z0n, z1n - z0n
    for sx_ in (-1, 1):   # w10: an arm raised to the head (S15) reaches above the default box: grow it to every arm point
        for q in pose.get("arms", {}).get(sx_, pose.get("arms", {}).get(str(sx_), [])):
            x0n, x1n = min(bx["x0"], q[0] - 0.1), max(bx["x0"] + bx["w"], q[0] + 0.1); bx["x0"], bx["w"] = x0n, x1n - x0n
            z0n, z1n = min(bx["z0"], q[1] - 0.1), max(bx["z0"] + bx["h"], q[1] + 0.1); bx["z0"], bx["h"] = z0n, z1n - z0n
    W, H = int(bx["w"] * LPPM), int(bx["h"] * LPPM)
    def px(p, dz=0.0): return ((p[0] - bx["x0"]) * LPPM, (bx["z0"] + bx["h"] - (p[1] + dz)) * LPPM)
    hand = Image.open(os.path.join(D, META["_hand"]["png"])).convert("RGBA"); foot = Image.open(os.path.join(D, META["_foot"]["png"])).convert("RGBA")
    k = LPPM / 1600; hand = hand.resize((max(2, int(hand.width * k)), max(2, int(hand.height * k))), Image.LANCZOS); foot = foot.resize((max(2, int(foot.width * k)), max(2, int(foot.height * k))), Image.LANCZOS)
    A = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for pr in pose.get("props", []):
        A.alpha_composite(paint_prop(pr, (W, H), px))
    for sx in (-1, 1):
        pts = [px(p, pose.get("dz", 0.0) if i < 3 else pose.get("dz", 0.0)) for i, p in enumerate(pose["arms"][sx])]
        import limbs2d as L2
        A.alpha_composite(L2.noodle((W, H), pts, ARM_W * LPPM, sheen_side=-sx))
        hx, hy = pts[-1]; A.alpha_composite(hand, (int(hx - hand.width / 2), int(hy - hand.height / 2)))
    A, ra = crop_card(A, bx); A.save(out_arms); limb_normal(A, out_arms); json.dump(ra, open(out_arms + ".json", "w"))
    Lg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for sx in (-1, 1):
        import limbs2d as L2
        segs = pose["legs"][sx] if isinstance(pose["legs"][sx][0][0], (list, tuple)) else [pose["legs"][sx]]
        for si, seg in enumerate(segs):
            pts = [px(p, pose.get("dz", 0.0) if (si == 0 and i == 0) else 0.0) for i, p in enumerate(seg)]
            Lg.alpha_composite(L2.noodle((W, H), pts, LEG_W * LPPM, taper=0.0, sheen_side=sx))
        td = pose.get("toes") or sx   # w9b: side-on people point both feet the way they face
        fx, fy = pts[-1]; ft = foot if td > 0 else foot.transpose(Image.FLIP_LEFT_RIGHT)   # toes point outward
        Lg.alpha_composite(ft, (int(fx - ft.width / 2 + td * 0.012 * LPPM), int(fy - ft.height * 0.62)))
    Lg, rl = crop_card(Lg, bx); Lg.save(out_legs); limb_normal(Lg, out_legs); json.dump(rl, open(out_legs + ".json", "w"))
    return ra, rl


def paint_prop(pr, size, px):
    """w7: a held prop painted in the characters' ink style (plum outline #231B26), from p0 (hand/grip) to p1 (tip)."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", size, (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    (x0, y0), (x1, y1) = px(pr["p0"]), px(pr["p1"]); L = math.hypot(x1 - x0, y1 - y0) or 1; ux, uy = (x1 - x0) / L, (y1 - y0) / L
    ink = (35, 27, 38, 255); k = LPPM / 1100.0
    if pr["kind"] == "sword":
        hx, hy = x0 - ux * 0.10 * LPPM, y0 - uy * 0.10 * LPPM; gx, gy = x0 + ux * 0.05 * LPPM, y0 + uy * 0.05 * LPPM
        d.line((gx, gy, x1, y1), fill=ink, width=int(26 * k)); d.line((gx, gy, x1, y1), fill=(214, 220, 226, 255), width=int(16 * k))
        d.line((gx + uy * 2, gy - ux * 2, x1 + uy * 2, y1 - ux * 2), fill=(250, 252, 255, 255), width=max(1, int(3 * k)))   # edge glint
        for t in range(0, int(L - 0.06 * LPPM), int(14 * k)):   # his blade: a row of small dark notches (hamon)
            cx, cy = gx + ux * t, gy + uy * t; d.ellipse((cx - 1.5 * k, cy - 1.5 * k, cx + 1.5 * k, cy + 1.5 * k), fill=(120, 126, 134, 255))
        d.line((hx, hy, gx, gy), fill=ink, width=int(20 * k)); d.line((hx, hy, gx, gy), fill=(70, 52, 48, 255), width=int(12 * k))
        for t in range(1, 6): cx, cy = hx + (gx - hx) * t / 6, hy + (gy - hy) * t / 6; d.line((cx - uy * 6 * k, cy + ux * 6 * k, cx + uy * 6 * k, cy - ux * 6 * k), fill=(200, 170, 90, 255), width=max(1, int(2 * k)))
        d.ellipse((gx - 13 * k, gy - 13 * k, gx + 13 * k, gy + 13 * k), fill=ink); d.ellipse((gx - 8 * k, gy - 8 * k, gx + 8 * k, gy + 8 * k), fill=(196, 160, 80, 255))
    elif pr["kind"] == "stick":
        d.line((x0, y0, x1, y1), fill=ink, width=int(18 * k)); d.line((x0, y0, x1, y1), fill=(150, 104, 62, 255), width=int(10 * k))
    elif pr["kind"] == "spear":
        d.line((x0, y0, x1, y1), fill=ink, width=int(12 * k)); d.line((x0, y0, x1, y1), fill=(92, 62, 44, 255), width=int(6 * k))
        tx, ty = x1 + ux * 0.12 * LPPM, y1 + uy * 0.12 * LPPM
        d.polygon([(x1 + uy * 6 * k, y1 - ux * 6 * k), (tx, ty), (x1 - uy * 6 * k, y1 + ux * 6 * k)], fill=(200, 206, 212, 255), outline=ink)
    return im


def crop_card(im, bx, pad=8):
    """p173: limb cards cropped tight to what is painted. The old full-figure boxes of two neighbours overlapped at the same
    depth and Cycles dropped one (the cook's missing arm)."""
    l, t, r, b = im.getbbox(); l, t = max(0, l - pad), max(0, t - pad); r, b = min(im.width, r + pad), min(im.height, b + pad)
    rect = dict(x0=bx["x0"] + l / LPPM, w=(r - l) / LPPM, h=(b - t) / LPPM)
    rect["z0"] = bx["z0"] + bx["h"] - b / LPPM
    return im.crop((l, t, r, b)), rect


if __name__ == "__main__":   # python kit2/puppet2d.py paint <name> <seat|none> <out_arms> <out_legs>
    _, cmd, nm, seat, oa, ol = sys.argv[:6]; thigh = float(sys.argv[6]) if len(sys.argv) > 6 else None
    seat = None if seat == "none" else float(seat)
    pose = rest_pose(nm, seat, thigh=thigh)
    if os.environ.get("POSE_JSON"):   # w7: a shot pose (kit2/poses.py writes it): arms/legs points in character space
        pj = json.load(open(os.environ["POSE_JSON"]))
        if "props" in pj: pose["props"] = pj["props"]
        if "toes" in pj: pose["toes"] = pj["toes"]
        for part in ("arms", "legs"):
            if part in pj: pose[part] = {int(k): v for k, v in pj[part].items()}
    paint_limbs(nm, pose, oa, ol, seat)
